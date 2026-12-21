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

"""
    Toeplitz{T,Het} <: CovarianceStructure{T}

Toeplitz covariance structure, homogeneous (`Het == false`) or heterogeneous
(`Het == true`) in the variances.

The correlation of the `i`th and `j`th random effects depends only on `|i - j|`,
so the random effects are taken to be ordered and equally spaced, e.g. one random
effect for each level of an ordered factor.

The `S - 1` free correlations are parameterized by the partial autocorrelations
`πₕ = sin(φₕ)`, `h = 1, …, S - 1`, which are in one-to-one correspondence with
the positive-definite Toeplitz correlation matrices for `πₕ ∈ (-1, 1)`.
The lower Cholesky factor of the correlation matrix is `L = U C`, where `U` is the
inverse of the unit lower-triangular matrix `T` whose rows hold the negated
Durbin–Levinson (autoregressive) coefficients and `C` is diagonal with
`C[j, j] = ∏_{h < j} cos(φₕ)`. As for [`Autoregressive`](@ref), `LL'` depends on
the `φₕ` only through the `sin(φₕ)`, each `φₕ` ranges over `ℝ` and the singular
boundaries `πₕ = ±1` are attained at `φₕ = ±π/2`. The canonical region for each
`φₕ` is `[-π/2, π/2]`. `L` is a polynomial in the `sin(φₕ)` and `cos(φₕ)`, so it
is finite and smooth everywhere, including at the boundaries.

An AR(1) structure is the special case `φ₂ = ⋯ = φ_{S-1} = 0` and a compound-symmetric
correlation matrix is also Toeplitz.

# Homogeneous case (`HomToep`)

`θ = [d, φ₁, …, φ_{S-1}]` and `λ = d L`. The canonical region is `d ≥ 0`,
`-π/2 ≤ φₕ ≤ π/2`.

# Heterogeneous case (`HetToep`)

`θ = [d₁, …, d_S, φ₁, …, φ_{S-1}]` and `λ = Diagonal(abs.(d)) L`. The canonical
region is `dᵢ ≥ 0`, `-π/2 ≤ φₕ ≤ π/2`.

The field `work` is workspace for [`λpullback!`](@ref).
"""
struct Toeplitz{T,Het} <: CovarianceStructure{T}
    θ::Vector{T}
    work::Matrix{T}
end

const HomToep{T} = Toeplitz{T,false}
const HetToep{T} = Toeplitz{T,true}

_toepS(::Toeplitz{<:Any,Het}, nθ::Integer) where {Het} = Het ? (nθ + 1) ÷ 2 : nθ

function Toeplitz{T,Het}(θ::Vector{T}) where {T,Het}
    S = Het ? (length(θ) + 1) ÷ 2 : length(θ)
    return Toeplitz{T,Het}(θ, zeros(T, S, 4S))
end

function Toeplitz{T,Het}(S::Integer) where {T,Het}
    θ = vcat(ones(T, Het ? Int(S) : 1), zeros(T, Int(S) - 1))
    return Toeplitz{T,Het}(θ)
end

"""
    KroneckerHomCS{T} <: CovarianceStructure{T}

Kronecker product of two homogeneous compound-symmetric covariance matrices, for the
cell-means random effects of a two-factor design, `kronhomcs(0 + A & B | g)`.

With `n₁` levels of the first factor, `A`, and `n₂` levels of the second, `B`, the
random effects are ordered with `A` varying fastest (as for `A & B` in StatsModels),
and the covariance matrix is (relative to `σ²`)

    λλ' = r² (R₂ ⊗ R₁),

where `Rₖ` is the homogeneous compound-symmetric matrix of dimension `nₖ` with
diagonal `vₖ = 1 + (nₖ - 2)cos(2αₖ)/nₖ` and off-diagonal `-2cos(2αₖ)/nₖ`.
Equivalently, in the parameterization of [`CompoundSymmetry`](@ref),
`Rₖ = aₖ²(I - J/nₖ) + gₖ²J/nₖ` with `aₖ = √2 cos(αₖ)` and `gₖ = √2 sin(αₖ)`, so that
`Rₖ = I` at `αₖ = π/4`. The correlation along factor `k` is

    ρₖ = (gₖ² - aₖ²) / ((nₖ - 1)aₖ² + gₖ²),

which is `-1/(nₖ - 1)` at `αₖ = 0`, zero at `αₖ = π/4` and one at `αₖ = π/2`, and the
correlation of two cells is the product of the correlations along the factors in which
they differ. All cells have the variance `r² v₁ v₂` (relative to `σ²`).

`θ = [r, α₁, α₂]`, with `λ = r (L₂ ⊗ L₁)` for the Cholesky factors `Lₖ` of the `Rₖ`.
The overall scale, which is not identified separately for the two factors, is
carried by `r` alone. The canonical region is `r ≥ 0`, `0 ≤ αₖ ≤ π/2`; both singular
boundaries of each factor are at finite `αₖ`.

The fields `n₁` and `n₂` are the numbers of levels of the factors and `H₁` and `H₂`
are workspace for [`λpullback!`](@ref).
"""
struct KroneckerHomCS{T} <: CovarianceStructure{T}
    θ::Vector{T}
    n₁::Int
    n₂::Int
    H₁::Matrix{T}
    H₂::Matrix{T}
end

function KroneckerHomCS{T}(θ::Vector{T}, n₁::Integer, n₂::Integer) where {T}
    return KroneckerHomCS{T}(θ, n₁, n₂, zeros(T, n₁, n₁), zeros(T, n₂, n₂))
end

function KroneckerHomCS{T}(n₁::Integer, n₂::Integer) where {T}
    return KroneckerHomCS{T}([one(T), T(π) / 4, T(π) / 4], n₁, n₂)
end

# number of leading standard-deviation parameters
_nd(::Toeplitz{<:Any,Het}, S::Integer) where {Het} = Het ? S : 1

nθ(cs::CovarianceStructure) = length(cs.θ)

"""
    initialθ(cs::CovarianceStructure{T})

Return the initial value of `θ` for `cs`, chosen such that `λλ' = I`.
"""
initialθ(cs::ScaledIdentity{T}) where {T} = ones(T, 1)
initialθ(cs::HomCS{T}) where {T} = ones(T, 2)
initialθ(cs::HetCS{T}) where {T} = vcat(ones(T, length(cs.θ) - 1), zero(T))
initialθ(cs::Autoregressive{T}) where {T} = vcat(ones(T, length(cs.θ) - 1), zero(T))
function initialθ(cs::Toeplitz{T}) where {T}
    S = _toepS(cs, length(cs.θ))
    nd = _nd(cs, S)
    return vcat(ones(T, nd), zeros(T, S - 1))
end
initialθ(::KroneckerHomCS{T}) where {T} = [one(T), T(π) / 4, T(π) / 4]

lowerbd(cs::ScaledIdentity{T}) where {T} = zeros(T, 1)
lowerbd(cs::HomCS{T}) where {T} = zeros(T, 2)
function lowerbd(cs::HetCS{T}) where {T}
    S = length(cs.θ) - 1
    return vcat(zeros(T, S), -inv(T(S)))
end
lowerbd(cs::Autoregressive{T}) where {T} = vcat(zeros(T, length(cs.θ) - 1), -T(π) / 2)
function lowerbd(cs::Toeplitz{T}) where {T}
    S = _toepS(cs, length(cs.θ))
    return vcat(zeros(T, _nd(cs, S)), fill(-T(π) / 2, S - 1))
end
lowerbd(::KroneckerHomCS{T}) where {T} = zeros(T, 3)

"""
    upperbd(cs::CovarianceStructure{T})

Return the elementwise upper bounds of the canonical region for `θ`.

`+Inf` except for the angles `φ` of an [`Autoregressive`](@ref) or
[`Toeplitz`](@ref) structure, which are at most `π/2`.
"""
upperbd(cs::CovarianceStructure{T}) where {T} = fill(T(Inf), nθ(cs))
upperbd(cs::Autoregressive{T}) where {T} = vcat(fill(T(Inf), length(cs.θ) - 1), T(π) / 2)
function upperbd(cs::Toeplitz{T}) where {T}
    S = _toepS(cs, length(cs.θ))
    return vcat(fill(T(Inf), _nd(cs, S)), fill(T(π) / 2, S - 1))
end
upperbd(::KroneckerHomCS{T}) where {T} = [T(Inf), T(π) / 2, T(π) / 2]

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

# The smallest diagonal element of the factor of the correlation matrix of a
# Toeplitz term is ∏ₕ |cos(φₕ)|, which vanishes when any |πₕ| = 1.
function _corrsingular(cs::Toeplitz, θ::AbstractVector, tol)
    S = _toepS(cs, length(θ))
    return abs(prod(cos, view(θ, (_nd(cs, S) + 1):length(θ)); init=one(eltype(θ)))) < tol
end

# The singular values of the factor of Rₖ in a Kronecker product of homogeneous
# compound-symmetric matrices are √2|cos(αₖ)| and √2|sin(αₖ)|.
function _corrsingular(::KroneckerHomCS, θ::AbstractVector, tol)
    return any(α -> sqrt(2) * min(abs(cos(α)), abs(sin(α))) < tol, view(θ, 2:3))
end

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

function updateλ!(cs::Toeplitz{<:Any,Het}, λ::LowerTriangular,
    θ::AbstractVector) where {Het}
    data = λ.data
    S = size(data, 1)
    nd = _nd(cs, S)
    φ = view(θ, (nd + 1):(nd + S - 1))
    _toepT!(data, φ)
    _unitlowerinv!(data)
    # scale column j by ∏_{h < j} cos(φₕ)
    c = one(eltype(data))
    for j in 1:S
        for i in j:S
            data[i, j] *= c
        end
        j < S && (c *= cos(φ[j]))
    end
    # see the HetCS method for the absolute values
    for j in 1:S, i in j:S
        data[i, j] *= Het ? abs(θ[i]) : first(θ)
    end
    return λ
end

"""
    _toepT!(data::AbstractMatrix, φ::AbstractVector)

Overwrite the lower triangle of `data` with the unit lower-triangular matrix `T`
whose `t`th row holds the negated coefficients of the Durbin–Levinson recursion of
order `t - 1` for the partial autocorrelations `sin.(φ)`, so that `T R T'` is
diagonal for the corresponding Toeplitz correlation matrix `R`.
"""
function _toepT!(data::AbstractMatrix, φ::AbstractVector)
    S = size(data, 1)
    for j in 1:S, i in j:S
        data[i, j] = i == j ? one(eltype(data)) : zero(eltype(data))
    end
    for t in 1:(S - 1)
        πt = sin(φ[t])
        for j in 1:(t - 1)
            data[t + 1, t + 1 - j] = data[t, t - j] - πt * data[t, j]
        end
        data[t + 1, 1] = -πt
    end
    return data
end

"""
    _unitlowerinv!(data::AbstractMatrix)

Overwrite the strictly lower triangle of `data` with that of the inverse of the
unit lower-triangular matrix it holds, in place and without divisions.
"""
function _unitlowerinv!(data::AbstractMatrix)
    S = size(data, 1)
    # U T = I: U[i, j] = -Σ_{k=j+1}^{i} U[i, k] T[k, j], columns right to left and,
    # within a column, rows bottom to top so that T[k, j], k < i, is still available
    for j in (S - 1):-1:1
        for i in S:-1:(j + 1)
            acc = data[i, j]
            for k in (j + 1):(i - 1)
                acc += data[i, k] * data[k, j]
            end
            data[i, j] = -acc
        end
    end
    return data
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

# one step of the column recursion of `_cscholesky!`: the diagonal element `ℓ` and the
# common subdiagonal element `m` of the current column, and the updated running sum `s`
function _csstep(v, c, s)
    ℓ = sqrt(max(v - s, zero(s)))
    m = iszero(ℓ) ? zero(ℓ) : (c - s) / ℓ
    return ℓ, m, s + abs2(m)
end

# the diagonal and off-diagonal of the factor Rₖ of a `KroneckerHomCS` and their
# derivatives with respect to αₖ
function _kroncs(α, n::Integer)
    s, c = sincos(2 * α)
    return 1 + (n - 2) * c / n, -2 * c / n, -2 * (n - 2) * s / n, 4 * s / n
end

function updateλ!(cs::KroneckerHomCS, λ::LowerTriangular, θ::AbstractVector)
    data = λ.data
    (; n₁, n₂) = cs
    r = θ[1]
    v₁, c₁ = _kroncs(θ[2], n₁)
    v₂, c₂ = _kroncs(θ[3], n₂)
    z = zero(eltype(data))
    s₂ = zero(v₂)
    for j₂ in 1:n₂
        ℓ₂, m₂, s₂ = _csstep(v₂, c₂, s₂)
        s₁ = zero(v₁)
        for j₁ in 1:n₁
            ℓ₁, m₁, s₁ = _csstep(v₁, c₁, s₁)
            q = (j₂ - 1) * n₁ + j₁
            for i₂ in j₂:n₂
                f = r * (i₂ == j₂ ? ℓ₂ : m₂)
                for i₁ in 1:n₁
                    p = (i₂ - 1) * n₁ + i₁
                    p < q && continue
                    data[p, q] = i₁ < j₁ ? z : f * (i₁ == j₁ ? ℓ₁ : m₁)
                end
            end
        end
    end
    return λ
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

function λpullback!(g::AbstractVector, cs::Toeplitz{<:Any,Het}, G::AbstractMatrix,
    θ::AbstractVector) where {Het}
    S = size(G, 1)
    nd = _nd(cs, S)
    φ = view(θ, (nd + 1):(nd + S - 1))
    work = cs.work
    Tm = view(work, :, 1:S)
    U = view(work, :, (S + 1):(2S))
    B = view(work, :, (2S + 1):(3S))         # Ū, then T̄
    X = view(work, :, (3S + 1):(4S))
    _toepT!(Tm, φ)
    copyto!(U, Tm)
    _unitlowerinv!(U)
    w(i) = Het ? abs(θ[i]) : first(θ)
    for i in eachindex(g)
        g[i] = zero(eltype(g))
    end
    # λ[i, j] = w(i) U[i, j] C[j]; X[:, 1] holds C̄ and X[:, 2] holds C until X is reused
    c = one(eltype(g))
    for j in 1:S
        cbar = zero(eltype(g))
        for i in j:S
            Gij = G[i, j]
            Uij = i == j ? one(c) : U[i, j]
            if Het
                g[i] += _sgn(θ[i]) * Gij * Uij * c
            else
                g[1] += Gij * Uij * c
            end
            cbar += Gij * w(i) * Uij
            i > j && (B[i, j] = Gij * w(i) * c)
        end
        X[j, 1] = cbar      # C̄[j]
        X[j, 2] = c         # C[j]
        j < S && (c *= cos(φ[j]))
    end
    # φ̄ from the column scales: ∂C[j]/∂φₜ = -sin(φₜ) ∏_{h < j, h ≠ t} cos(φₕ)
    for t in 1:(S - 1)
        acc = zero(eltype(g))
        for j in (t + 1):S
            p = one(eltype(g))
            for h in 1:(j - 1)
                p *= h == t ? -sin(φ[h]) : cos(φ[h])
            end
            acc += X[j, 1] * p
        end
        g[nd + t] = acc
    end
    # T̄ = -(U' Ū U') on the strictly lower triangle, with Ū strictly lower in B
    for j in 1:S, k in 1:S
        acc = zero(eltype(g))       # X[k, j] = Σ_l Ū[k, l] U[j, l], l < k, l ≤ j
        for l in 1:min(k - 1, j)
            acc += B[k, l] * (l == j ? one(acc) : U[j, l])
        end
        X[k, j] = acc
    end
    for j in 1:S
        for i in (j + 1):S
            acc = zero(eltype(g))   # Σ_{k ≥ i} U[k, i] X[k, j]
            for k in i:S
                acc += (k == i ? one(acc) : U[k, i]) * X[k, j]
            end
            B[i, j] = -acc
        end
    end
    # reverse the Durbin–Levinson recursion of `_toepT!`
    for t in (S - 1):-1:1
        πt = sin(φ[t])
        πbar = -B[t + 1, 1]
        for j in (t - 1):-1:1
            b = B[t + 1, t + 1 - j]
            B[t, t - j] += b
            B[t, j] -= πt * b
            πbar -= Tm[t, j] * b
        end
        g[nd + t] += πbar * cos(φ[t])
    end
    return g
end

# With λ = r (L₂ ⊗ L₁), the gradient with respect to L₁ is r H₁ with
# H₁[i₁, j₁] = Σ L₂[i₂, j₂] G[p, q] over the blocks, and likewise for L₂.
function λpullback!(g::AbstractVector, cs::KroneckerHomCS, G::AbstractMatrix,
    θ::AbstractVector)
    (; n₁, n₂, H₁, H₂) = cs
    r = θ[1]
    v₁, c₁, dv₁, dc₁ = _kroncs(θ[2], n₁)
    v₂, c₂, dv₂, dc₂ = _kroncs(θ[3], n₂)
    fill!(H₁, 0)
    fill!(H₂, 0)
    gr = zero(eltype(g))
    s₂ = zero(v₂)
    for j₂ in 1:n₂
        ℓ₂, m₂, s₂ = _csstep(v₂, c₂, s₂)
        s₁ = zero(v₁)
        for j₁ in 1:n₁
            ℓ₁, m₁, s₁ = _csstep(v₁, c₁, s₁)
            q = (j₂ - 1) * n₁ + j₁
            for i₂ in j₂:n₂
                L₂ = i₂ == j₂ ? ℓ₂ : m₂
                for i₁ in j₁:n₁
                    L₁ = i₁ == j₁ ? ℓ₁ : m₁
                    Gpq = G[(i₂ - 1) * n₁ + i₁, q]
                    H₁[i₁, j₁] += L₂ * Gpq
                    H₂[i₂, j₂] += L₁ * Gpq
                    gr += L₁ * L₂ * Gpq
                end
            end
        end
    end
    g[1] = gr
    g[2] = r * _cstangent(H₁, nothing, v₁, c₁, dv₁, dc₁)
    g[3] = r * _cstangent(H₂, nothing, v₂, c₂, dv₂, dc₂)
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

function canonicalize!(cs::Toeplitz)
    θ = cs.θ
    S = _toepS(cs, length(θ))
    nd = _nd(cs, S)
    for i in 1:nd
        θ[i] = abs(θ[i])
    end
    for i in (nd + 1):length(θ)
        θ[i] = _canonicalangle(θ[i])
    end
    return cs
end

# λ depends on αₖ only through cos(2αₖ), which is even and of period π
function canonicalize!(cs::KroneckerHomCS)
    θ = cs.θ
    θ[1] = abs(θ[1])
    for k in 2:3
        ψ = rem(abs(θ[k]), oftype(θ[k], π))
        θ[k] = ψ > π / 2 ? oftype(ψ, π) - ψ : ψ
    end
    return cs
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

function LinearAlgebra.copy_oftype(cs::Toeplitz{<:Any,Het}, ::Type{T}) where {T,Het}
    return Toeplitz{T,Het}(convert(Vector{T}, copy(cs.θ)))
end

function LinearAlgebra.copy_oftype(cs::KroneckerHomCS, ::Type{T}) where {T}
    return KroneckerHomCS{T}(convert(Vector{T}, copy(cs.θ)), cs.n₁, cs.n₂)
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
Base.:(==)(a::Toeplitz{<:Any,Het}, b::Toeplitz{<:Any,Het}) where {Het} = a.θ == b.θ
function Base.:(==)(a::KroneckerHomCS, b::KroneckerHomCS)
    return a.n₁ == b.n₁ && a.n₂ == b.n₂ && a.θ == b.θ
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
function Base.isapprox(
    a::Toeplitz{<:Any,Het}, b::Toeplitz{<:Any,Het}; kwargs...
) where {Het}
    return isapprox(a.θ, b.θ; kwargs...)
end

function Base.isapprox(a::KroneckerHomCS, b::KroneckerHomCS; kwargs...)
    return a.n₁ == b.n₁ && a.n₂ == b.n₂ && isapprox(a.θ, b.θ; kwargs...)
end
