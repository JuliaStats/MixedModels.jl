
"""
    optsumj(os::OptSummary, j::Integer)

Return an `OptSummary` with the `j`'th component of the parameter omitted.

`os.final` with its j'th component omitted is used as the initial parameter.
"""
function optsumj(os::OptSummary, j::Integer)
    return OptSummary(
        deleteat!(copy(os.final), j),
        os.optimizer;
        os.backend,
    )
end

"""
    _nextstep(δ, Δζ, target)

Return the next step in a θ profile after a step of `δ` changed ζ by `Δζ`, signed so that
the expected change is positive.

The new step aims for a change of `target` in ζ but grows by at most a factor of 16. If ζ did
not change in the expected direction, which happens when the profile is flat or the
conditional optimization is inexact, the step stays the same.

!!! note
    This method is internal.
"""
function _nextstep(δ::T, Δζ::T, target::T) where {T}
    return Δζ > 0 ? δ * min(target / Δζ, T(16)) : δ
end

function profileobj!(obj,
    m::LinearMixedModel{T}, θ::AbstractVector{T}, osj::OptSummary) where {T}
    isone(length(θ)) && return _profileobjective!(m, θ)
    return profileobj!(obj, m, θ, osj, Val(osj.backend))
end

function profileθj!(
    val::NamedTuple, sym::Symbol, tc::TableColumns{T}; threshold=4
) where {T}
    (; m, fwd, rev) = val
    optsum = m.optsum
    (; final, fmin) = optsum
    j = parsej(sym)
    θ = copy(final)
    osj = optsum
    lbj = lowerbd(m)[j]
    ubj = upperbd(m)[j]   # finite for, e.g., the angle of an autoregressive term
    if length(θ) > 1      # set up the conditional optimization problem
        notj = deleteat!(collect(axes(final, 1)), j)
        # With θ[j] held fixed, flipping the sign of a column of λ is no longer a symmetry
        # of the objective, so the usual unconstrained optimization followed by `rectify!`
        # could move to the mirror image of the model at -θ[j]. Constraining the diagonal
        # elements to be non-negative through `abs` prevents this. For structured covariances,
        # the parameters with a lower bound of zero play the role of the diagonal elements.
        lb = lowerbd(m)
        isdiagj = [iszero(lb[i]) for i in notj]
        osj = optsumj(optsum, j)
        function obj(x, g=T[])
            isempty(g) ||
                throw(ArgumentError("gradients are not evaluated by this objective"))
            for i in eachindex(notj, x)
                @inbounds θ[notj[i]] = isdiagj[i] ? abs(x[i]) : x[i]
            end
            return _profileobjective!(m, θ)
        end
    else
        obj = nothing
    end
    pnm = (; p=sym)
    ζold = zero(T)
    tbl = [merge(pnm, mkrow!(tc, m, ζold))]    # start with the row for ζ = 0
    δj = inv(T(64))
    θj = final[j]
    θ[j] = max(lbj, θj - δj)    # an estimate close to the bound gets a point on the bound
    # decreasing values of θ[j], unless the estimate is on the bound
    while θj > lbj && (abs(ζold) < threshold) && length(tbl) < 100
        ζ = _ζ(profileobj!(obj, m, θ, osj), fmin, θ[j] < θj, sym, θ[j])
        push!(tbl, merge(pnm, mkrow!(tc, m, ζ)))
        θ[j] == lbj && break
        δj = _nextstep(δj, ζold - ζ, inv(T(4)))  # smaller steps for negative ζ
        ζold = ζ
        θ[j] = max(lbj, θ[j] - δj)
    end
    reverse!(tbl)               # reorder the new part of the table by increasing ζ
    sv = getproperty(sym).(tbl)
    δj = inv(T(32))             # used when the slope at the estimate cannot be determined
    if _splineable(sv)          # need to handle the case of convergence on the boundary
        slope = (
            Derivative(1) *
            interpolate(sv, getproperty(:ζ).(tbl), BSplineOrder(4), Natural())
        )(
            last(sv)
        )
        # approximate step for an increase of 0.5, limited to the scale of the estimate
        # because a flat profile below the estimate gives a slope near zero
        slope > 0 && isfinite(slope) &&
            (δj = min(inv(T(2) * slope), max(abs(θj), one(T))))
    end
    ζold = zero(T)
    copyto!(θ, final)
    θ[j] = min(ubj, θ[j] + δj)
    # increasing values of θ[j], unless the estimate is on the upper bound
    while θj < ubj && (ζold < threshold) && (length(tbl) < 120)
        # a saturating objective (e.g. the correlation parameter of a
        # heterogeneous compound-symmetric term as ρ → 1) drives θ[j] off to
        # infinity via the growing steps below; stop cleanly at the asymptote
        isfinite(θ[j]) || break
        ζ = _ζ(profileobj!(obj, m, θ, osj), fmin, false, sym, θ[j])
        push!(tbl, merge(pnm, mkrow!(tc, m, ζ)))
        θ[j] == ubj && break
        Δζ = ζ - ζold
        ζold = ζ
        # negligible change in ζ means the profile has flattened out; further
        # steps would only inflate θ[j] without adding information
        abs(Δζ) < (threshold * eps(T)^(1//4)) && break
        δj = _nextstep(δj, Δζ, inv(T(2)))
        θ[j] = min(ubj, θ[j] + δj)
    end
    append!(val.tbl, tbl)
    updateL!(setθ!(m, final))
    sv = getproperty(sym).(tbl)
    ζv = getproperty(:ζ).(tbl)
    # A profile that saturates below the threshold (e.g. the correlation parameter of a
    # heterogeneous compound-symmetric term as ρ → 1) ends with points at geometrically
    # growing θ[j] and nearly constant ζ, across which a cubic spline oscillates. Such
    # points stay in the table but are left out of the splines.
    k = _monotonespline_length(sv, ζv)
    sv, ζv = sv[1:k], ζv[1:k]
    # A flat profile, e.g. near a boundary, or an inexact conditional optimization can
    # produce values that cannot be interpolated. Skip the spline rather than abort.
    if _splineable(sv)
        fwd[sym] = interpolate(sv, ζv, BSplineOrder(4), Natural())
        isnondecreasing(fwd[sym]) || @warn "Forward spline for $sym is not monotone."
    else
        @warn "The values of $sym in its profile are not strictly increasing, " *
            "so no forward spline was constructed."
    end
    if _splineable(ζv)
        rev[sym] = interpolate(ζv, sv, BSplineOrder(4), Natural())
        isnondecreasing(rev[sym]) || @warn "Reverse spline for $sym is not monotone."
    else
        @warn "ζ is not strictly increasing in the profile of $sym, " *
            "so no reverse spline was constructed."
    end
    return val
end

# a cubic spline needs at least four distinct, finite, increasing values to interpolate
# (comparisons with NaN are false, so issorted does not detect it)
function _splineable(x::AbstractVector)
    return length(x) > 3 && all(isfinite, x) && issorted(x; lt=≤)
end

"""
    _monotonespline_length(sv, ζv)

Return the largest `k` such that the forward and reverse splines through the first `k`
points of `(sv, ζv)` are monotone, dropping points from the end only, or `length(sv)`
if there is no such `k` with at least four points or the full splines are monotone.

!!! note
    This method is internal.
"""
function _monotonespline_length(sv::AbstractVector, ζv::AbstractVector)
    n = length(sv)
    for k in n:-1:4
        s, ζ = view(sv, 1:k), view(ζv, 1:k)
        (_splineable(s) && _splineable(ζ)) || continue
        isnondecreasing(interpolate(s, ζ, BSplineOrder(4), Natural())) &&
            isnondecreasing(interpolate(ζ, s, BSplineOrder(4), Natural())) &&
            return k
    end
    return n
end
