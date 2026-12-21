"""
    CovarianceStructure{T}

Abstract type for parameterizations of the relative covariance factor `λ` of a
random-effects term.

A concrete subtype defines a map from a parameter vector `θ` to the values of
`λ`, via [`updateλ!`](@ref). For [`Unstructured`](@ref), this map is the
identity map onto the potential nonzeros of `λ` (the classical parameterization
by the elements of the lower triangle) and `θ` is read directly from `λ`. For
all other structures, the map may be nonlinear and the current value of `θ` is
stored in the structure itself.

Each subtype other than `Unstructured` must define:

- `updateλ!(cs, λ, θ)`: write the factor corresponding to `θ` into `λ`
- `canonicalize!(cs)`: map the stored `θ` into the canonical region
- `initialθ(cs)`: the value of `θ` for which `λλ' = I`
- `lowerbd(cs)`: elementwise lower bounds of the canonical region
- `LinearAlgebra.copy_oftype(cs, T)`: convert to a different element type

The parameterizations are designed so that the θ-domain is all of `ℝ^nθ`, with
every `θ` producing a positive semidefinite `λλ'`, singular boundaries attained
at finite `θ`, and the canonical region an elementwise box `θ .≥ lowerbd(cs)`.
This preserves the package's convention of unconstrained optimization followed
by canonicalization ([`rectify!`](@ref)) and the elementwise interpretation of
`lowerbd` used by `issingular` and profiling.
"""
abstract type CovarianceStructure{T} end

"""
    ZeroCorrStruct

Tag type used to route `structure!` (and thus `zerocorr`) to `zerocorr!`.

Zero-correlation terms are represented by an [`Unstructured`](@ref) covariance
structure with a `Diagonal` `λ` and a restricted set of free indices rather
than by a dedicated `CovarianceStructure` subtype, so this tag is not itself a
`CovarianceStructure`.
"""
struct ZeroCorrStruct end

"""
    ReducedRankStruct{K}

Tag type used to route `structure!` (and thus [`rr`](@ref)) to `reducedrank!`
with rank `K`.

Like zero-correlation terms, reduced-rank terms are represented by an
[`Unstructured`](@ref) covariance structure with a restricted set of free
indices: the lower-trapezoidal first `K` columns of `λ`. This tag is not itself
a `CovarianceStructure`.
"""
struct ReducedRankStruct{K} end

"""
    Unstructured{T} <: CovarianceStructure{T}

The trivial covariance structure: `θ` consists of the potential nonzeros of `λ`
(the lower triangle for a general term, the diagonal for a `zerocorr` term, the
first `k` columns of the lower triangle for an `rr(…, k)` term) and
is scattered directly into `λ` via the `inds` field of the `ReMat`.
"""
struct Unstructured{T} <: CovarianceStructure{T} end

"""
    ScaledIdentity{T} <: CovarianceStructure{T}

Scaled-identity ("homogeneous diagonal") covariance structure: `λ = aI`, so
that the covariance matrix of the random effects is `σ²a²I`.

`θ = [a]` with canonical region `a ≥ 0`.
"""
struct ScaledIdentity{T} <: CovarianceStructure{T}
    θ::Vector{T}
end

ScaledIdentity{T}(S::Integer) where {T} = ScaledIdentity{T}(ones(T, 1))

"""
    CompoundSymmetry{T,Het} <: CovarianceStructure{T}

Compound-symmetric covariance structure, homogeneous (`Het == false`) or
heterogeneous (`Het == true`) in the variances.

# Homogeneous case (`HomCS`)

`θ = [a, g]`, where `a` and `g` are the magnitudes of the two distinct singular
values of `λ`: `g` on the one-vector and `a` on its orthogonal complement, i.e.

    λλ' = a²(I - J/S) + g²(J/S)

with `J` the all-ones matrix. All variances equal `((S-1)a² + g²)/S` (relative
to `σ²`) and the common correlation is `ρ = (g² - a²)/((S-1)a² + g²)`. As
`(a, g)` ranges over `ℝ²` this covers exactly the positive-semidefinite
homogeneous compound-symmetric family: `g = 0` gives `ρ = -1/(S-1)`, `a = 0`
gives `ρ = 1`, and `a = g` gives `ρ = 0`. The canonical region is
`a ≥ 0, g ≥ 0`.

# Heterogeneous case (`HetCS`)

`θ = [d₁, …, d_S, b]`, where the `dᵢ` are the relative standard deviations and
`b` parameterizes the common correlation via `c = 2b + Sb²` and
`ρ = c/(1 + c)`, so that

    λλ' = D R D,  D = Diagonal(d),  R = (I + cJ)/(1 + c).

As `b` ranges over `ℝ`, `c` covers `[-1/S, ∞)` and `ρ` covers
`[-1/(S-1), 1)`, with `ρ = 0` at `b = 0`. The canonical region is
`dᵢ ≥ 0, b ≥ -1/S` (the map `b ↦ c` is symmetric about `b = -1/S`). Note that
`ρ = 1` is attained only in the limit `b → ∞`; the common singular boundary
`ρ = -1/(S-1)` is at the finite value `b = -1/S`.

Because `dρ/db` decays like `b⁻³`, the objective is flat for large `b`, and the
rows of `λ` are scaled by `abs(dᵢ)`, so the objective has a kink at `dᵢ = 0`
when the optimum of a standard deviation is zero. Both can make derivative-free
optimizers stop short of the optimum for `S ≥ 3`; gradient-based optimizers
(e.g. `LD_LBFGS` with the analytic gradient) are not affected in the same way.
The derivative-free default is nevertheless kept for these models: the objective
can have several local optima, and on kb07 with `S = 8` LBFGS ends in a worse one
than NEWUOA (see `benchmark/structured_optimizers.jl`).
A periodic angle parameterization of `ρ`, with both singular boundaries at
finite values, was evaluated and not adopted: it narrowed but did not close the
gap for NEWUOA, made BOBYQA worse in some cases and made no difference to LBFGS.
"""
struct CompoundSymmetry{T,Het} <: CovarianceStructure{T}
    θ::Vector{T}
end

const HomCS{T} = CompoundSymmetry{T,false}
const HetCS{T} = CompoundSymmetry{T,true}

function CompoundSymmetry{T,Het}(S::Integer) where {T,Het}
    θ = Het ? vcat(ones(T, Int(S)), zero(T)) : ones(T, 2)
    return CompoundSymmetry{T,Het}(θ)
end

"""
    Autoregressive{T,Het} <: CovarianceStructure{T}

First-order autoregressive (AR(1)) covariance structure, homogeneous
(`Het == false`) or heterogeneous (`Het == true`) in the variances.

The correlation of the `i`th and `j`th random effects is `ρ^|i - j|`, so the
random effects are taken to be ordered and equally spaced, e.g. one random
effect for each level of an ordered factor.

The correlation is parameterized by an angle `φ` with `ρ = sin(φ)`.
The lower Cholesky factor `L` of the correlation matrix is then

    L[i, 1] = sin(φ)^(i - 1),    L[i, j] = cos(φ) sin(φ)^(i - j)  for 2 ≤ j ≤ i,

and `LL'` depends on `φ` only through `sin(φ)`, as all columns but the first
are scaled by `cos(φ)`. As `φ` ranges over `ℝ`, `ρ` covers `[-1, 1]` with both
singular boundaries `ρ = ±1` attained at the finite values `φ = ±π/2`.
The canonical region for `φ` is `[-π/2, π/2]`, in which `L` has a non-negative
diagonal.

# Homogeneous case (`HomAR1`)

`θ = [d, φ]` and `λ = d L`, so that all variances equal `d²` (relative to `σ²`).
The canonical region is `d ≥ 0, -π/2 ≤ φ ≤ π/2`.

# Heterogeneous case (`HetAR1`)

`θ = [d₁, …, d_S, φ]` and `λ = Diagonal(abs.(d)) L`, so that `λλ' = D R D`
with `D = Diagonal(d)` and `R[i, j] = ρ^|i - j|`. As for [`CompoundSymmetry`](@ref),
the absolute values keep a negative `dᵢ` from changing the sign of the
correlations of the `i`th random effect. The canonical region is
`dᵢ ≥ 0, -π/2 ≤ φ ≤ π/2`.
"""
struct Autoregressive{T,Het} <: CovarianceStructure{T}
    θ::Vector{T}
end

const HomAR1{T} = Autoregressive{T,false}
const HetAR1{T} = Autoregressive{T,true}

function Autoregressive{T,Het}(S::Integer) where {T,Het}
    θ = Het ? vcat(ones(T, Int(S)), zero(T)) : [one(T), zero(T)]
    return Autoregressive{T,Het}(θ)
end

nθ(cs::CovarianceStructure) = length(cs.θ)

"""
    initialθ(cs::CovarianceStructure{T})

Return the initial value of `θ` for `cs`, chosen such that `λλ' = I`.
"""
initialθ(cs::ScaledIdentity{T}) where {T} = ones(T, 1)
initialθ(cs::HomCS{T}) where {T} = ones(T, 2)
initialθ(cs::HetCS{T}) where {T} = vcat(ones(T, length(cs.θ) - 1), zero(T))
initialθ(cs::Autoregressive{T}) where {T} = vcat(ones(T, length(cs.θ) - 1), zero(T))

lowerbd(cs::ScaledIdentity{T}) where {T} = zeros(T, 1)
lowerbd(cs::HomCS{T}) where {T} = zeros(T, 2)
function lowerbd(cs::HetCS{T}) where {T}
    S = length(cs.θ) - 1
    return vcat(zeros(T, S), -inv(T(S)))
end
lowerbd(cs::Autoregressive{T}) where {T} = vcat(zeros(T, length(cs.θ) - 1), -T(π) / 2)

"""
    upperbd(cs::CovarianceStructure{T})

Return the elementwise upper bounds of the canonical region for `θ`.

`+Inf` except for the angle `φ` of an [`Autoregressive`](@ref) structure, which
is at most `π/2`.
"""
upperbd(cs::CovarianceStructure{T}) where {T} = fill(T(Inf), nθ(cs))
upperbd(cs::Autoregressive{T}) where {T} = vcat(fill(T(Inf), length(cs.θ) - 1), T(π) / 2)

"""
    _corrsingular(cs::CovarianceStructure, θ::AbstractVector, tol)

Return `true` if `θ` is within `tol` of a singular boundary of `cs` that is not
attained at finite `θ`, and therefore cannot be detected by comparison with
[`lowerbd`](@ref).

For [`HetCS`](@ref) this is the limit `ρ → 1`: the term is considered singular
when the smallest singular value of the Cholesky factor of the correlation matrix,
`1/√(1 + c)`, is less than `tol`, i.e. on the scale at which `fit!` sets small
diagonal elements of `λ` to zero (`xtol_zero_abs`).
"""
_corrsingular(::CovarianceStructure, ::AbstractVector, tol) = false

function _corrsingular(::HetCS, θ::AbstractVector, tol)
    S = length(θ) - 1
    b = last(θ)
    c = (2 + S * b) * b
    # the eigenvalues of R = (I + cJ)/(1 + c) are 1/(1 + c), with multiplicity S - 1,
    # and (1 + Sc)/(1 + c); the latter vanishes at the lower bound b = -1/S
    return inv(1 + c) < abs2(tol)
end

# For an AR(1) structure, ρ = 1 is attained at the upper bound φ = π/2, which the
# comparison with `lowerbd` does not detect. As for the diagonal elements of an
# unstructured λ, the term is considered singular when the smallest diagonal element
# of the factor of the correlation matrix, |cos(φ)| = √(1 - ρ²), is less than `tol`.
_corrsingular(::Autoregressive, θ::AbstractVector, tol) = abs(cos(last(θ))) < tol

"""
    _anycorrsingular(covstructs, nθs, θ, tol)

Apply [`_corrsingular`](@ref) to the segments of `θ` belonging to each term.
"""
function _anycorrsingular(covstructs, nθs, θ::AbstractVector, tol)
    offset = 0
    for (cs, k) in zip(covstructs, nθs)
        _corrsingular(cs, view(θ, (offset + 1):(offset + k)), tol) && return true
        offset += k
    end
    return false
end

"""
    updateλ!(cs::CovarianceStructure, λ, θ::AbstractVector)

Overwrite `λ` with the relative covariance factor corresponding to `θ` under
the parameterization `cs`.

This function reads only the `θ` argument (never the value stored in `cs`) and
is generic in the element types of `λ` and `θ` so that it can be used with
dual numbers for automatic differentiation.
"""
function updateλ!(::ScaledIdentity, λ::Diagonal, θ::AbstractVector)
    fill!(λ.diag, only(θ))
    return λ
end

function updateλ!(::HomCS, λ::LowerTriangular, θ::AbstractVector)
    S = size(λ, 1)
    a, g = θ
    v = ((S - 1) * abs2(a) + abs2(g)) / S
    c = (abs2(g) - abs2(a)) / S
    _cscholesky!(λ.data, v, c)
    return λ
end

function updateλ!(::HetCS, λ::LowerTriangular, θ::AbstractVector)
    data = λ.data
    S = size(data, 1)
    b = last(θ)
    c = (2 + S * b) * b
    ρ = c / (1 + c)
    _cscholesky!(data, one(ρ), ρ)
    # scale by |dᵢ|: the sign of a standard-deviation parameter must not flip
    # the sign of that row's correlations, or the unconstrained optimizer could
    # leave the compound-symmetric family (mixed-sign correlations) for S ≥ 3
    for j in 1:S, i in j:S
        data[i, j] *= abs(θ[i])
    end
    return λ
end

function updateλ!(::Autoregressive{<:Any,Het}, λ::LowerTriangular,
    θ::AbstractVector) where {Het}
    data = λ.data
    S = size(data, 1)
    s, c = sincos(last(θ))
    for j in 1:S
        v = isone(j) ? one(s) : c
        for i in j:S
            data[i, j] = v
            v *= s
        end
    end
    # see the HetCS method for the absolute values
    for j in 1:S, i in j:S
        data[i, j] *= Het ? abs(θ[i]) : first(θ)
    end
    return λ
end

"""
    _cscholesky!(data::AbstractMatrix, v, c)

Overwrite the lower triangle of `data` with the lower Cholesky factor of the
compound-symmetric matrix with diagonal `v` and off-diagonal `c`.

Each column of the factor has a constant value below the diagonal, giving an
`O(S)`-per-column recursion. Guarded so that positive-semidefinite boundary
cases produce finite results.
"""
function _cscholesky!(data::AbstractMatrix, v, c)
    S = size(data, 1)
    s = zero(c)
    for j in 1:S
        ℓ = sqrt(max(v - s, zero(s)))
        data[j, j] = ℓ
        j == S && break
        m = iszero(ℓ) ? zero(ℓ) : (c - s) / ℓ
        for i in (j + 1):S
            data[i, j] = m
        end
        s += abs2(m)
    end
    return data
end

"""
    λpullback!(g::AbstractVector, cs::CovarianceStructure, G::AbstractMatrix, θ::AbstractVector)

Overwrite `g` with `Σᵢ≥ⱼ G[i, j] ∂λ[i, j]/∂θ`, the gradient with respect to `θ` of a
function whose gradient with respect to the lower triangle of `λ` is `G`, where `λ`
is the factor produced by [`updateλ!`](@ref) at `θ`.

Only the lower triangle of `G` is read.

At the singular boundaries of the compound-symmetric Cholesky factor (zero
diagonal elements of the factor) the derivatives of the affected elements are
taken to be zero, and at `dᵢ = 0` the derivative of `abs(dᵢ)` is taken from the
side given by the sign bit of `dᵢ`.
"""
function λpullback!(
    g::AbstractVector, ::ScaledIdentity, G::AbstractMatrix, ::AbstractVector
)
    g[1] = sum(diag(G))
    return g
end

function λpullback!(g::AbstractVector, ::HomCS, G::AbstractMatrix, θ::AbstractVector)
    S = size(G, 1)
    a, γ = θ
    v = ((S - 1) * abs2(a) + abs2(γ)) / S
    c = (abs2(γ) - abs2(a)) / S
    g[1] = _cstangent(G, nothing, v, c, 2 * (S - 1) * a / S, -2 * a / S)
    g[2] = _cstangent(G, nothing, v, c, 2 * γ / S, 2 * γ / S)
    return g
end

function λpullback!(g::AbstractVector, ::HetCS, G::AbstractMatrix, θ::AbstractVector)
    S = size(G, 1)
    b = last(θ)
    c = (2 + S * b) * b
    ρ = c / (1 + c)
    dρ = (2 + 2 * S * b) / abs2(1 + c)
    d = view(θ, 1:S)
    # λ[i, j] = |dᵢ| L[i, j] with L the Cholesky factor of the correlation matrix
    s = zero(ρ)
    for i in 1:S
        g[i] = zero(eltype(g))
    end
    for j in 1:S
        ℓ = sqrt(max(1 - s, zero(s)))
        g[j] += _sgn(d[j]) * G[j, j] * ℓ
        j == S && break
        m = iszero(ℓ) ? zero(ℓ) : (ρ - s) / ℓ
        for i in (j + 1):S
            g[i] += _sgn(d[i]) * G[i, j] * m
        end
        s += abs2(m)
    end
    g[S + 1] = _cstangent(G, d, one(ρ), ρ, zero(ρ), dρ)
    return g
end

function λpullback!(g::AbstractVector, ::Autoregressive{<:Any,Het}, G::AbstractMatrix,
    θ::AbstractVector) where {Het}
    S = size(G, 1)
    s, c = sincos(last(θ))
    nd = Het ? S : 1
    for i in 1:nd
        g[i] = zero(eltype(g))
    end
    gφ = zero(eltype(g))
    for j in 1:S
        # L[i, j] = a sⁱ⁻ʲ with a = 1 for j = 1 and a = c otherwise
        a, da = isone(j) ? (one(s), zero(s)) : (c, -s)
        p = one(s)      # sᵏ, k = i - j
        q = zero(s)     # k sᵏ⁻¹, the derivative of sᵏ with respect to s
        for i in j:S
            L = a * p
            dL = da * p + a * c * q
            Gij = G[i, j]
            if Het
                g[i] += _sgn(θ[i]) * Gij * L
                gφ += abs(θ[i]) * Gij * dL
            else
                g[1] += Gij * L
                gφ += first(θ) * Gij * dL
            end
            q = q * s + p
            p *= s
        end
    end
    g[nd + 1] = gφ
    return g
end

# the derivative of abs at x, taking the side given by the sign bit at zero
_sgn(x) = signbit(x) ? -one(x) : one(x)

"""
    _cstangent(G, d, v, c, dv, dc)

Return `Σᵢ≥ⱼ G[i, j] |d[i]| L̇[i, j]`, where `L` is the lower Cholesky factor
computed by [`_cscholesky!`](@ref) from the diagonal `v` and off-diagonal `c`,
and `L̇` its derivative in the direction `(dv, dc)`.  `d === nothing` means a
row weight of one.

The factor is recomputed by the same `O(S)` recursion as in `_cscholesky!`,
so nothing is allocated.
"""
function _cstangent(G::AbstractMatrix, d, v, c, dv, dc)
    S = size(G, 1)
    w(i) = isnothing(d) ? one(v) : abs(d[i])
    s = ds = acc = zero(v)
    for j in 1:S
        ℓ = sqrt(max(v - s, zero(s)))
        pos = !iszero(ℓ)
        dℓ = pos ? (dv - ds) / (2 * ℓ) : zero(ℓ)
        acc += w(j) * G[j, j] * dℓ
        j == S && break
        m = pos ? (c - s) / ℓ : zero(ℓ)
        dm = pos ? (dc - ds - m * dℓ) / ℓ : zero(ℓ)
        colsum = zero(acc)
        for i in (j + 1):S
            colsum += w(i) * G[i, j]
        end
        acc += dm * colsum
        s += abs2(m)
        ds += 2 * m * dm
    end
    return acc
end

"""
    canonicalize!(cs::CovarianceStructure)

Map the `θ` stored in `cs` into the canonical region (elementwise
`θ .≥ lowerbd(cs)`) without changing the implied covariance matrix `λλ'`.
"""
function canonicalize!(cs::Union{ScaledIdentity,HomCS})
    map!(abs, cs.θ, cs.θ)
    return cs
end

function canonicalize!(cs::HetCS)
    θ = cs.θ
    S = length(θ) - 1
    for i in 1:S
        θ[i] = abs(θ[i])
    end
    lb = -inv(oftype(θ[end], S))
    if θ[end] < lb
        θ[end] = 2 * lb - θ[end]
    end
    return cs
end

function canonicalize!(cs::Autoregressive)
    θ = cs.θ
    for i in 1:(length(θ) - 1)
        θ[i] = abs(θ[i])
    end
    θ[end] = _canonicalangle(θ[end])
    return cs
end

"""
    _canonicalangle(φ)

Return the angle in `[-π/2, π/2]` with the same sine as `φ`.
"""
function _canonicalangle(φ)
    ψ = rem2pi(φ, RoundNearest)     # in [-π, π]
    halfπ = oftype(ψ, π) / 2
    ψ > halfπ && return oftype(ψ, π) - ψ
    ψ < -halfπ && return -oftype(ψ, π) - ψ
    return ψ
end

function LinearAlgebra.copy_oftype(::Unstructured, ::Type{T}) where {T}
    return Unstructured{T}()
end

function LinearAlgebra.copy_oftype(cs::ScaledIdentity, ::Type{T}) where {T}
    return ScaledIdentity{T}(convert(Vector{T}, copy(cs.θ)))
end

function LinearAlgebra.copy_oftype(cs::CompoundSymmetry{<:Any,Het}, ::Type{T}) where {T,Het}
    return CompoundSymmetry{T,Het}(convert(Vector{T}, copy(cs.θ)))
end

function LinearAlgebra.copy_oftype(cs::Autoregressive{<:Any,Het}, ::Type{T}) where {T,Het}
    return Autoregressive{T,Het}(convert(Vector{T}, copy(cs.θ)))
end

# comparisons are deliberately agnostic to the element type so that, e.g.,
# a bootstrap can be compared across a change in the stored precision
Base.:(==)(::CovarianceStructure, ::CovarianceStructure) = false
Base.:(==)(::Unstructured, ::Unstructured) = true
Base.:(==)(a::ScaledIdentity, b::ScaledIdentity) = a.θ == b.θ
function Base.:(==)(
    a::CompoundSymmetry{<:Any,Het}, b::CompoundSymmetry{<:Any,Het}
) where {Het}
    return a.θ == b.θ
end
function Base.:(==)(a::Autoregressive{<:Any,Het}, b::Autoregressive{<:Any,Het}) where {Het}
    return a.θ == b.θ
end

Base.isapprox(::CovarianceStructure, ::CovarianceStructure; kwargs...) = false
Base.isapprox(::Unstructured, ::Unstructured; kwargs...) = true
function Base.isapprox(a::ScaledIdentity, b::ScaledIdentity; kwargs...)
    return isapprox(a.θ, b.θ; kwargs...)
end
function Base.isapprox(
    a::CompoundSymmetry{<:Any,Het}, b::CompoundSymmetry{<:Any,Het}; kwargs...
) where {Het}
    return isapprox(a.θ, b.θ; kwargs...)
end
function Base.isapprox(
    a::Autoregressive{<:Any,Het}, b::Autoregressive{<:Any,Het}; kwargs...
) where {Het}
    return isapprox(a.θ, b.θ; kwargs...)
end
