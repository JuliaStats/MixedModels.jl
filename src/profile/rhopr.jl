"""
    CorrProfileMap{T<:AbstractFloat}

Map from the free parameters of the profile of a correlation to the covariance parameters θ.

The rows of λ in `block` are written as `M`, whose first two rows belong to the two random
effects of the correlation. With `ρ = sin(φ)` held fixed, these are `[|x₁| 0 …]` and
`|x₂| * [sin(φ) cos(φ) 0 …]`, so `x₁` and `x₂` are the two standard deviations relative to σ.
The remaining rows of `M` are lower triangular and free. `λ` is the lower-triangular matrix
with `λ * λ' == M * M'`. The elements of θ that are not in `block` are passed through.

!!! note
    This struct is internal.
"""
struct CorrProfileMap{T<:AbstractFloat}
    block::Vector{Int}                     # rows of λ, those of the correlation first
    θblock::Vector{NTuple{3,Int}}          # index in θ, row and column in sort(block)
    θother::Vector{Int}                    # the other indices in θ
    θ::Vector{T}
end

function CorrProfileMap(m::LinearMixedModel{T}, (t, j, k)::NTuple{3,Int}) where {T}
    indm = indmat(m.reterms[t])
    # amalgamated terms have a block-diagonal λ; take the block with rows j and k
    others = filter(axes(indm, 1)) do i
        return i ≠ j && i ≠ k && any(c -> indm[i, c] && indm[k, c], axes(indm, 2))
    end
    block = [j; k; others]
    rows = sort(block)
    θblock, θother = NTuple{3,Int}[], Int[]
    for (i, (tt, r, c)) in enumerate(m.parmap)
        if tt == t && r in rows
            push!(θblock, (i, searchsortedfirst(rows, r), searchsortedfirst(rows, c)))
        else
            push!(θother, i)
        end
    end
    return CorrProfileMap{T}(block, θblock, θother, zeros(T, length(m.parmap)))
end

"""
    _lowertri(A::AbstractMatrix)

Return the lower-triangular matrix `L` with a non-negative diagonal and `L * L' ≈ A * A'`.
"""
function _lowertri(A::AbstractMatrix)
    L = Matrix(qr(A').R')
    for c in eachcol(L)
        i = findfirst(!iszero, c)
        !isnothing(i) && c[i] < 0 && (c .*= -1)
    end
    return L
end

"Return the values of φ and of the free parameters that correspond to `θ`"
function _freeparams(ρmap::CorrProfileMap{T}, θ::AbstractVector{T}) where {T}
    (; block, θblock, θother) = ρmap
    λ = zeros(T, length(block), length(block))
    for (i, r, c) in θblock
        λ[r, c] = θ[i]
    end
    M = _lowertri(λ[sortperm(sortperm(block)), :])
    x = [M[1, 1], hypot(M[2, 1], M[2, 2])]
    for i in 3:size(M, 1)
        append!(x, view(M, i, 1:i))
    end
    return atan(M[2, 1], M[2, 2]), append!(x, view(θ, θother))
end

"Return `ρmap.θ`, overwritten with the covariance parameters for `φ` and the free parameters `x`"
function _θ!(ρmap::CorrProfileMap{T}, φ::T, x::AbstractVector{T}) where {T}
    (; block, θblock, θother, θ) = ρmap
    M = zeros(T, length(block), length(block))
    M[1, 1] = abs(x[1])
    M[2, 1] = abs(x[2]) * sin(φ)
    M[2, 2] = abs(x[2]) * cos(φ)
    pos = 2
    for i in 3:length(block), c in 1:i
        M[i, c] = x[pos += 1]
    end
    λ = _lowertri(M[sortperm(block), :])
    for (i, r, c) in θblock
        θ[i] = λ[r, c]
    end
    for i in θother
        θ[i] = x[pos += 1]
    end
    return θ
end

"""
    profileρs!(val::NamedTuple, tc::TableColumns{T}; threshold=4) where {T}

Profile the correlations of the random effects.

A profile ends at a correlation of ±1 if ζ does not reach the threshold before that. ζ is
constant from the point on where one of the two variance components is zero in the conditional
fit, because the objective then no longer depends on the correlation.

A correlation is undefined if one of the variance components is estimated as zero. Every value
then fits equally well, so only the row with the parameter estimates is added.

!!! note
    This method is called by `profile` and currently considered internal.
    As such, it may change or disappear in a future release without being considered breaking.
"""
function profileρs!(val::NamedTuple, tc::TableColumns{T}; threshold=4) where {T}
    (; m, fwd, rev) = val
    (; optsum) = m
    (; final, fmin) = optsum
    isempty(tc.corrpos) && return val
    halfπ = T(π) / 2
    for (sym, pos) in zip(tc.cnames[tc.positions[:ρs]], tc.corrpos)
        objective!(m, final)
        # the row for the current state of m, in which the correlation is known to be sin(φ)
        function ρrow(φ, ζ)
            return merge((; p=sym), mkrow!(tc, m, ζ), NamedTuple{(sym,)}((sin(φ),)))
        end
        if _undefinedρ(m, pos)
            push!(val.tbl, merge((; p=sym), mkrow!(tc, m, zero(T))))
            continue
        end
        ρmap = CorrProfileMap(m, pos)
        φ̂, x̂ = _freeparams(ρmap, final)
        halfπ - abs(φ̂) < T(1.0e-6) && (φ̂ = copysign(halfπ, φ̂))
        estimates = ρrow(φ̂, zero(T))
        # the best fit with one of the variance components at zero, an upper bound for all φ
        (t, j, k) = pos
        objzero, iszeroj = findmin(i -> _objective_vczero!(m, final, t, i), (j, k))
        iszeroj == 1 && _objective_vczero!(m, final, t, j)     # m must be at the minimizer
        θzero = getθ(m)
        osj = OptSummary(x̂, optsum.optimizer; optsum.backend)
        # Add the profile at φ to tbl, starting the optimization from osj.initial.
        # Return ζ, or nothing if it is not below the value for a variance component of zero.
        function ρpoint!(tbl, φ)
            function obj(x, g=T[])
                isempty(g) ||
                    throw(ArgumentError("gradients are not evaluated by this objective"))
                return _profileobjective!(m, _θ!(ρmap, φ, x))
            end
            objφ = profileobj!(obj, m, ρmap.θ, osj, Val(osj.backend))
            objφ < objzero || return nothing
            copyto!(osj.initial, osj.final)
            push!(tbl, ρrow(φ, _ζ(objφ, fmin, φ < φ̂, sym, sin(φ))))
            return abs(last(tbl).ζ)
        end
        below, above = [estimates], empty([estimates])
        for (tbl, sgn) in ((below, -1), (above, 1))
            copyto!(osj.initial, x̂)
            φ, δ, ζold = φ̂, T(1//16), zero(T)
            while ζold < threshold && sgn * φ < halfπ && length(tbl) < 60
                φnew = clamp(φ + sgn * δ, -halfπ, halfπ)
                ζ = ρpoint!(tbl, φnew)
                if isnothing(ζ)
                    # locate the point from where on ζ is constant
                    for _ in 1:5
                        φmid = (φ + φnew) / 2
                        isnothing(ρpoint!(tbl, φmid)) ? (φnew = φmid) : (φ = φmid)
                    end
                    objective!(m, θzero)
                    ζ = _ζ(objzero, fmin, sgn < 0, sym, sin(φnew))
                    push!(tbl, ρrow(φnew, ζ))
                    sgn * φnew < halfπ && push!(tbl, ρrow(sgn * halfπ, ζ))
                    break
                end
                φ, δ, ζold = φnew, _nextstep(δ, ζ - ζold, T(1//2)), ζ
            end
        end
        tbl = append!(reverse!(below), above)
        append!(val.tbl, tbl)
        ρv, ζv = getproperty(sym).(tbl), getproperty(:ζ).(tbl)
        # ζ may be constant at the ends or, for an estimate close to ±1, next to the estimate
        inds = _increasinginds(ζv)
        if length(inds) > 3
            fwd[sym] = interpolate(ρv, ζv, BSplineOrder(4), Natural())
            rev[sym] = interpolate(ζv[inds], ρv[inds], BSplineOrder(4), Natural())
            isnondecreasing(rev[sym]) || @warn "Reverse spline for $sym is not monotone."
        else
            @warn "ζ is nearly constant in the profile of $sym, so no splines were constructed."
        end
    end
    updateL!(setθ!(m, final))
    return val
end

"""
    _increasinginds(ζv::AbstractVector)

Return indices at which `abs(ζ)` increases, going outwards from its smallest value.

Where ζ levels off, ρ is a steep function of ζ and its interpolation overshoots if the points
are close together, so the points are 0.05 apart in ζ. The largest `abs(ζ)` on each side is
always included because the splines cannot be used beyond their first and last point.
"""
function _increasinginds(ζv::AbstractVector{T}) where {T}
    i = argmin(abs.(ζv))
    inds = [i]
    for range in ((i - 1):-1:firstindex(ζv), (i + 1):lastindex(ζv))
        isempty(range) && continue
        side = [i]
        for ind in range
            abs(ζv[ind]) > abs(ζv[last(side)]) + T(1//20) && push!(side, ind)
        end
        ζmax, pos = findmax(abs, view(ζv, range))
        if range[pos] ≠ last(side) && ζmax > abs(ζv[i]) + T(1//1000)
            length(side) > 1 && pop!(side)
            push!(side, range[pos])
        end
        append!(inds, view(side, 2:length(side)))
    end
    return sort!(inds)
end

"Return `true` if one of the standard deviations of the correlation at `(t, j, k)` is zero"
function _undefinedρ(m::LinearMixedModel, (t, j, k)::NTuple{3,Int})
    λ = m.reterms[t].λ
    return iszero(norm(view(λ, j, :))) || iszero(norm(view(λ, k, :)))
end
