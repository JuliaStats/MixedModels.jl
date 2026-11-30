# Hand-written kernels for operations on the small (S × S, with S the number of random
# effects per group) blocks that arise in the blocked Cholesky factorization.
#
# The straightforward implementation applies BLAS/LAPACK routines (trmm!, trsm!, potrf!,
# syr!) to each block, but for the block sizes encountered here (typically 1-10) the
# call overhead exceeds the arithmetic by orders of magnitude.
#
# `ld` arguments hold the data of a lower-triangular matrix; only the lower triangle
# (including the diagonal) is referenced.

"""
    _rmul_lowertri!(B, ld)

Overwrite `B` with `B * L` where `L` is the lower-triangular matrix whose lower
triangle is stored in `ld`. Equivalent to `rmul!(B, LowerTriangular(ld))`.
"""
function _rmul_lowertri!(B::AbstractMatrix{T}, ld::AbstractMatrix{T}) where {T}
    require_one_based_indexing(B, ld)
    m, n = size(B)
    n == LinearAlgebra.checksquare(ld) ||
        throw(DimensionMismatch("size(B, 2) ≠ size(ld, 1)"))
    @inbounds for j in 1:n
        ljj = ld[j, j]
        for i in 1:m
            B[i, j] *= ljj
        end
        for k in (j + 1):n
            lkj = ld[k, j]
            iszero(lkj) && continue
            for i in 1:m
                B[i, j] = muladd(B[i, k], lkj, B[i, j])
            end
        end
    end
    return B
end

"""
    _lmul_lowertri_adj!(ld, B)

Overwrite `B` with `L'B` where `L` is the lower-triangular matrix whose lower
triangle is stored in `ld`. Equivalent to `lmul!(adjoint(LowerTriangular(ld)), B)`.
"""
function _lmul_lowertri_adj!(ld::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T}
    require_one_based_indexing(ld, B)
    n, m = size(B)
    n == LinearAlgebra.checksquare(ld) ||
        throw(DimensionMismatch("size(B, 1) ≠ size(ld, 1)"))
    @inbounds for j in 1:m
        for i in 1:n
            acc = ld[i, i] * B[i, j]
            for k in (i + 1):n
                acc = muladd(ld[k, i], B[k, j], acc)
            end
            B[i, j] = acc
        end
    end
    return B
end

"""
    _rdiv_lowertri_adj!(B, ld)

Overwrite `B` with `B / L'` where `L` is the lower-triangular matrix whose lower
triangle is stored in `ld`. Equivalent to
`rdiv!(B, adjoint(LowerTriangular(ld)))`.
"""
function _rdiv_lowertri_adj!(B::AbstractMatrix{T}, ld::AbstractMatrix{T}) where {T}
    require_one_based_indexing(B, ld)
    m, n = size(B)
    n == LinearAlgebra.checksquare(ld) ||
        throw(DimensionMismatch("size(B, 2) ≠ size(ld, 1)"))
    @inbounds for j in 1:n
        for k in 1:(j - 1)
            ljk = ld[j, k]
            iszero(ljk) && continue
            for i in 1:m
                B[i, j] = muladd(-B[i, k], ljk, B[i, j])
            end
        end
        ljj = ld[j, j]
        for i in 1:m
            B[i, j] /= ljj
        end
    end
    return B
end

"""
    _chol_lower_small!(A)

Overwrite the lower triangle of the square matrix `A` with its lower Cholesky factor,
throwing `PosDefException` as in `cholUnblocked!`. The strict upper triangle is
neither referenced nor modified.
"""
function _chol_lower_small!(A::AbstractMatrix{T}) where {T}
    require_one_based_indexing(A)
    n = LinearAlgebra.checksquare(A)
    @inbounds for j in 1:n
        ajj = A[j, j]
        for k in 1:(j - 1)
            ajj = muladd(-A[j, k], A[j, k], ajj)
        end
        ajj < zero(T) && throw(PosDefException(j))
        ajj = sqrt(ajj)
        A[j, j] = ajj
        for i in (j + 1):n
            aij = A[i, j]
            for k in 1:(j - 1)
                aij = muladd(-A[i, k], A[j, k], aij)
            end
            A[i, j] = aij / ajj
        end
    end
    return A
end

"""
    _rmulλ!(B, λ)

Overwrite `B` with `B * λ`, avoiding per-block BLAS calls for triangular `λ`.
"""
function _rmulλ!(B::AbstractMatrix{T}, λ::LowerTriangular{T,Matrix{T}}) where {T}
    return _rmul_lowertri!(B, λ.data)
end
function _rmulλ!(B::AbstractMatrix{T}, λ::Diagonal{T,Vector{T}}) where {T}
    return rmul!(B, λ)
end

"""
    _scaleblock!(f, λ)

Overwrite the square block `f` with `λ'fλ`, avoiding per-block BLAS calls for
triangular `λ`.
"""
function _scaleblock!(f::AbstractMatrix{T}, λ::LowerTriangular{T,Matrix{T}}) where {T}
    ld = λ.data
    _rmul_lowertri!(f, ld)
    return _lmul_lowertri_adj!(ld, f)
end
function _scaleblock!(f::AbstractMatrix{T}, λ::Diagonal{T,Vector{T}}) where {T}
    return lmul!(λ', rmul!(f, λ))
end

"""
    _syr_lower!(α, x, C)

Add `α * x * x'` to the lower triangle of the square matrix `C`, as in
`BLAS.syr!('L', α, x, C)`.
"""
function _syr_lower!(α::Number, x::AbstractVector{T}, C::AbstractMatrix{T}) where {T}
    require_one_based_indexing(x, C)
    n = length(x)
    n == LinearAlgebra.checksquare(C) ||
        throw(DimensionMismatch("length(x) ≠ size(C, 1)"))
    @inbounds for j in 1:n
        αxj = α * x[j]
        for i in j:n
            C[i, j] = muladd(x[i], αxj, C[i, j])
        end
    end
    return C
end
