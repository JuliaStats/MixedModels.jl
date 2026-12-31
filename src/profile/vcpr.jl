
"""
     profilevc(m::LinearMixedModel{T}, val::T, rowj::AbstractVector{T}) where {T}

Profile an element of the variance components.

!!! note
    This method is called by `profile` and currently considered internal.
    As such, it may change or disappear in a future release without being considered breaking.
"""
function profilevc(m::LinearMixedModel{T}, val::T, rowj::AbstractVector{T}) where {T}
    optsum = m.optsum
    # by giving g a default we can also
    # work with backends which don't have a gradient slot
    function obj(x, g=T[])
        isempty(g) || throw(ArgumentError("g must be empty"))
        setθ!(m, x)                     # rowj is a view of a row of λ
        σ = optsum.sigma = val / norm(rowj)
        # A row of zeros is incompatible with a non-zero variance component and gives an
        # infinite σ. Non-finite values derail the optimizers, so treat this in the same way
        # as a failed factorization.
        isfinite(σ) || return optsum.finitial
        return _profileobjective!(m, x)
    end

    return profilevc(obj, optsum, Val(m.optsum.backend))
end

"""
    _objective_vczero!(m::LinearMixedModel{T}, θ̂::Vector{T}, t::Integer, k::Integer) where {T}

Return the minimum of the objective of `m` when the `k`th variance component of the `t`th
random-effects term is zero, leaving `m` at the minimizer.

The variance component is zero when the `k`th row of `λ` for the term is zero, so those
elements of θ are held at zero and the others, starting from `θ̂`, are optimized.

!!! note
    This method is internal.
"""
function _objective_vczero!(
    m::LinearMixedModel{T}, θ̂::Vector{T}, t::Integer, k::Integer
) where {T}
    (; optsum) = m
    θ = copy(θ̂)
    fixed = _vczeroθ(m, t, k)
    θ[fixed] .= zero(T)
    free = setdiff(eachindex(θ), fixed)
    isempty(free) && return _profileobjective!(m, θ)
    osj = OptSummary(θ̂[free], optsum.optimizer; optsum.backend)
    function obj(x, g=T[])
        isempty(g) || throw(ArgumentError("gradients are not evaluated by this objective"))
        for (i, f) in enumerate(free)
            @inbounds θ[f] = x[i]
        end
        return _profileobjective!(m, θ)
    end
    return profileobj!(obj, m, θ, osj, Val(osj.backend))
end

"""
    _vczeroθ(m::LinearMixedModel, t::Integer, k::Integer)

Return the positions in θ of the parameters that are held at zero to make the `k`th row of
`λ` for the `t`th random-effects term zero.

For structured covariances this may also zero other rows, e.g. all of them for a
[`ScaledIdentity`](@ref) or homogeneous compound-symmetric term with a common variance.

!!! note
    This method is internal.
"""
function _vczeroθ(m::LinearMixedModel, t::Integer, k::Integer)
    (; reterms) = m
    offset = sum(nθ, view(reterms, 1:(t - 1)); init=0)
    trm = reterms[t]
    return offset .+ _vczeroθ(trm.covstruct, trm, k)
end

function _vczeroθ(::Unstructured, trm::ReMat, k::Integer)
    n = LinearAlgebra.checksquare(trm.λ)
    return findall(ind -> rem(ind - 1, n) + 1 == k, trm.inds)
end
_vczeroθ(::ScaledIdentity, ::ReMat, ::Integer) = [1]
_vczeroθ(::HomCS, ::ReMat, ::Integer) = [1, 2]
_vczeroθ(::HetCS, ::ReMat, k::Integer) = [k]
_vczeroθ(::HomAR1, ::ReMat, ::Integer) = [1]
_vczeroθ(::HetAR1, ::ReMat, k::Integer) = [k]
_vczeroθ(::HomToep, ::ReMat, ::Integer) = [1]
_vczeroθ(::HetToep, ::ReMat, k::Integer) = [k]
_vczeroθ(::KroneckerHomCS, ::ReMat, ::Integer) = [1]

"""
     profileσs!(val::NamedTuple, tc::TableColumns{T}; threshold=4) where {T}

Profile the variance components.

If the profile of a variance component has not reached `-threshold` at the lower end of its
grid, the point at which the variance component is zero is added.

!!! note
    This method is called by `profile` and currently considered internal.
    As such, it may change or disappear in a future release without being considered breaking.
"""
function profileσs!(val::NamedTuple, tc::TableColumns{T}; threshold=4) where {T}
    m = val.m
    (; optsum, reterms) = m
    isnothing(optsum.sigma) || throw(ArgumentError("Can't profile vc's when σ is fixed"))
    (; initial, final, fmin) = optsum
    saveinitial = copy(initial)
    θ̂ = copy(final)                          # profilevc overwrites final in place
    zetazero = mkrow!(tc, m, zero(T))         # parameter estimates
    vcnms = filter(keys(first(val.tbl))) do sym
        str = string(sym)
        return startswith(str, 'σ') && (length(str) > 1)
    end
    ind = 0
    for (ti, t) in enumerate(reterms)
        for (k, r) in enumerate(eachrow(t.λ))
            optsum.sigma = nothing            # re-initialize the model
            objective!(m, θ̂)
            copyto!(initial, θ̂)              # start each component from the estimates
            σ̂ = σstart = m.σ
            ind += 1
            sym = vcnms[ind]
            gpsym = getproperty(sym)          # extractor function
            estimate = gpsym(zetazero)
            pnm = (; p=sym)
            tbl = [merge(pnm, zetazero)]
            xtrms = extrema(gpsym, val.tbl)
            lub = log(last(xtrms))
            llb = log(max(first(xtrms), T(0.01) * last(xtrms)))
            row = _vczeroθ(m, ti, k)
            # for an unstructured λ, this is the last nonzero element of the row
            start = t.covstruct isa Unstructured ? row[end:end] : row
            # Add the profile at x to tbl, starting the optimization from initial. For an
            # estimate of zero, the kth row of λ is first set to give the same σ at x as at the
            # previous point: σ would be infinite for a row of zeros, and very small elements
            # of θ are otherwise hard for the optimizer to adjust.
            function vcpoint!(x)
                if iszero(estimate)
                    setθ!(m, initial)
                    nrm = norm(r)      # r is a view of the kth row of λ
                    if iszero(nrm)     # start from the estimated σ
                        initial[start] .= one(T)
                        setθ!(m, initial)
                        initial[start] .*= x / (σ̂ * norm(r))
                    else
                        initial[row] .*= x / (σstart * nrm)
                    end
                end
                obj, xmin = profilevc(m, x, r)
                σstart = m.σ
                copyto!(initial, xmin)
                zeta = _ζ(obj, fmin, x < estimate, sym, x)
                push!(tbl, merge(pnm, mkrow!(tc, m, zeta)))
                return zeta
            end
            # start at the upper bound where things are more stable
            ζgrid = [vcpoint!(exp(lx)) for lx in LinRange(lub, llb, 15)]
            # Extend the grid with the same spacing on the log scale until the profile reaches
            # ±threshold. Going down, stop once the profile is flat, which leaves the rest to
            # the point at zero below, and do not go below 1% of the estimate, where the
            # optimization in profilevc becomes unreliable.
            δgrid = max((lub - llb) / 14, T(1//20))
            if !iszero(estimate)
                lx, ζlast, n = llb, ζgrid[end], 0
                Δζ = ζgrid[end - 1] - ζgrid[end]
                while ζlast > -threshold && Δζ ≥ T(1//10) &&
                          exp(lx - δgrid) > estimate / 100 && n < 30
                    ζnew = vcpoint!(exp(lx -= δgrid))
                    Δζ, ζlast, n = ζlast - ζnew, ζnew, n + 1
                end
            end
            # add the point at zero if the profile has not reached the threshold before it
            if !iszero(estimate) && minimum(getproperty(:ζ), tbl) > -threshold
                optsum.sigma = nothing
                obj = _objective_vczero!(m, θ̂, ti, k)
                push!(tbl, merge(pnm, mkrow!(tc, m, _ζ(obj, fmin, true, sym, zero(T)))))
            end
            copyto!(initial, θ̂)
            lx, ζlast, n = lub, first(ζgrid), 0
            while ζlast < threshold && n < 30
                ζlast = vcpoint!(exp(lx += δgrid))
                n += 1
            end
            sort!(tbl; by=gpsym)
            append!(val.tbl, tbl)
            ζcol = getproperty(:ζ).(tbl)
            symcol = gpsym.(tbl)
            # As for θ, a flat profile clamps ζ to zero at several points, which leaves
            # ties that cannot be interpolated. Skip the spline rather than abort.
            if _splineable(symcol)
                val.fwd[sym] = interpolate(symcol, ζcol, BSplineOrder(4), Natural())
            else
                @warn "The values of $sym in its profile are not strictly increasing, " *
                    "so no forward spline was constructed."
            end
            if _splineable(ζcol)
                val.rev[sym] = interpolate(ζcol, symcol, BSplineOrder(4), Natural())
            else
                @warn "ζ is not strictly increasing in the profile of $sym, " *
                    "so no reverse spline was constructed."
            end
        end
    end
    copyto!(final, θ̂)
    copyto!(initial, saveinitial)
    optsum.sigma = nothing
    updateL!(setθ!(m, θ̂))
    return val
end
