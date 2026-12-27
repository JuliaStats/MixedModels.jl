function LinearAlgebra.mul!(
    C::Matrix{T},
    blkA::BlockedSparse{T},
    adjB::Adjoint{T,<:BlockedSparse{T}},
    α::Number,
    β::Number,
) where {T}
    A = blkA.cscmat
    B = adjB.parent.cscmat
    B.m == size(C, 2) && A.m == size(C, 1) && A.n == B.n || throw(DimensionMismatch(""))
    anz = nonzeros(A)
    arv = rowvals(A)
    bnz = nonzeros(B)
    brv = rowvals(B)
    isone(β) || rmul!(C, β)
    @inbounds for j in 1:(A.n)
        for ib in nzrange(B, j)
            αbnz = α * bnz[ib]
            jj = brv[ib]
            for ia in nzrange(A, j)
                C[arv[ia], jj] = muladd(anz[ia], αbnz, C[arv[ia], jj])
            end
        end
    end
    return C
end

function LinearAlgebra.mul!(
    C::StridedVecOrMat{T},
    A::StridedVecOrMat{T},
    adjB::Adjoint{T,<:BlockedSparse{T}},
    α::Number,
    β::Number,
) where {T}
    return mul!(C, A, adjoint(adjB.parent.cscmat), α, β)
end

function LinearAlgebra.mul!(
    C::StridedVector{T},
    adjA::Adjoint{T,<:BlockedSparse{T}},
    B::StridedVector{T},
    α::Number,
    β::Number,
) where {T}
    return mul!(C, adjoint(adjA.parent.cscmat), B, α, β)
end

"""
    _downdate!(C, A, B)

Overwrite `C` with `C - A * B'`, as required for the off-diagonal blocks in
[`updateL!`](@ref).

The fallback is the five-argument `mul!`. There are specialized methods for `C` stored as a
`SparseMatrixCSC`, `BlockedSparse` or `Diagonal`, for which the generic `mul!` visits every
element of `C` or fails because `C` does not support `setindex!`.

These methods only update the stored elements of `C`. An `ArgumentError` is thrown if a
stored element of a sparse `A * B'` is not stored in `C`.

# Extended help

A block `C = L[i,j]` is only stored sparsely if the grouping factors of all preceding terms
`k < j` are nested in that of term `j` (see `createAL`). An observation that contributes to
row `r` and column `s` of `A = L[i,k]` then contributes to row `r` of `C` in the only column
for which column `s` of `B = L[j,k]` has nonzeros, so that `C` stores all of the nonzeros of
`A * B'`.

`A` can be stored as a dense matrix because the proportion of nonzeros in `L[i,k]` can exceed
that in `L[i,j]`. Its elements that do not correspond to a stored element of `C` are zero.
"""
function _downdate!(
    C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}
) where {T}
    return mul!(C, A, B', -one(T), one(T))
end

function _downdate!(
    C::BlockedSparse{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}
) where {T}
    _downdate!(C.cscmat, A, B)
    return C
end

function _downdate!(
    C::SparseMatrixCSC{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}
) where {T}
    return _downdatesparse!(C, _sparseordense(A), _sparseordense(B))
end

function _downdate!(C::Diagonal{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T}
    return _downdatediag!(C, _sparseordense(A), _sparseordense(B))
end

_sparseordense(A::AbstractMatrix) = A
_sparseordense(A::BlockedSparse) = A.cscmat
_sparseordense(A::Diagonal) = sparse(A)    # only for redundant grouping factors

function _check_downdatedims(C, A, B)
    size(C) == (size(A, 1), size(B, 1)) && size(A, 2) == size(B, 2) ||
        throw(DimensionMismatch("C must have size (size(A, 1), size(B, 1))"))
    return nothing
end

function _throw_downdatepattern()
    return throw(ArgumentError("C does not store all the nonzeros of A * B'"))
end

function _downdatesparse!(
    C::SparseMatrixCSC{T}, A::SparseMatrixCSC{T}, B::SparseMatrixCSC{T}
) where {T}
    _check_downdatedims(C, A, B)
    Crv, Cnz = rowvals(C), nonzeros(C)
    Arv, Anz = rowvals(A), nonzeros(A)
    Brv, Bnz = rowvals(B), nonzeros(B)
    @inbounds for k in axes(A, 2)
        Arng = nzrange(A, k)
        for ib in nzrange(B, k)
            b = Bnz[ib]
            Crng = nzrange(C, Brv[ib])
            K, Klast = Int(first(Crng)), Int(last(Crng))
            for ia in Arng
                i = Arv[ia]
                # The rows are sorted and often contiguous, so check the next position
                # before searching.
                if K > Klast || Crv[K] ≠ i
                    K = searchsortedfirst(Crv, i, K, Klast, Base.Order.Forward)
                    (K ≤ Klast && Crv[K] == i) || _throw_downdatepattern()
                end
                Cnz[K] = muladd(-Anz[ia], b, Cnz[K])
                K += 1
            end
        end
    end
    return C
end

function _downdatesparse!(
    C::SparseMatrixCSC{T}, A::StridedMatrix{T}, B::SparseMatrixCSC{T}
) where {T}
    _check_downdatedims(C, A, B)
    Crv, Cnz = rowvals(C), nonzeros(C)
    Brv, Bnz = rowvals(B), nonzeros(B)
    @inbounds for k in axes(A, 2), ib in nzrange(B, k)
        b = Bnz[ib]
        for K in nzrange(C, Brv[ib])
            Cnz[K] = muladd(-A[Crv[K], k], b, Cnz[K])
        end
    end
    return C
end

function _downdatediag!(
    C::Diagonal{T}, A::SparseMatrixCSC{T}, B::SparseMatrixCSC{T}
) where {T}
    _check_downdatedims(C, A, B)
    d = C.diag
    Arv, Anz = rowvals(A), nonzeros(A)
    Brv, Bnz = rowvals(B), nonzeros(B)
    @inbounds for k in axes(A, 2), ib in nzrange(B, k)
        j = Brv[ib]
        for ia in nzrange(A, k)
            Arv[ia] == j || _throw_downdatepattern()
            d[j] = muladd(-Anz[ia], Bnz[ib], d[j])
        end
    end
    return C
end

# e.g. a repeated grouping factor with few levels, for which A and B are stored densely
function _downdatediag!(
    C::Diagonal{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}
) where {T}
    _check_downdatedims(C, A, B)
    d = C.diag
    for k in axes(A, 2), j in eachindex(d)
        d[j] = muladd(-A[j, k], B[j, k], d[j])
    end
    return C
end

function LinearAlgebra.ldiv!(
    A::UpperTriangular{T,Adjoint{T,UniformBlockDiagonal{T}}}, B::StridedVector{T}
) where {T}
    adjA = A.data
    length(B) == size(A, 2) || throw(DimensionMismatch(""))
    Adat = adjA.parent.data
    m, n, k = size(Adat)
    bb = reshape(B, (n, k))
    for j in axes(Adat, 3)
        ldiv!(UpperTriangular(adjoint(view(Adat, :, :, j))), view(bb, :, j))
    end
    return B
end

function LinearAlgebra.rdiv!(
    A::Matrix{T},
    B::UpperTriangular{T,Adjoint{T,UniformBlockDiagonal{T}}},
) where {T}
    m, n = size(A)
    Bd = B.data.parent
    Bdd = Bd.data
    r, s, blk = size(Bdd)
    n == size(Bd, 1) && r == s || throw(DimensionMismatch())
    for b in axes(Bdd, 3)
        coloffset = (b - 1) * s
        _rdiv_lowertri_adj!(
            view(A, :, (coloffset + 1):(coloffset + s)), view(Bdd, :, :, b)
        )
    end
    return A
end

function LinearAlgebra.rdiv!(
    A::BlockedSparse{T,S,P},
    B::UpperTriangular{T,Adjoint{T,UniformBlockDiagonal{T}}},
) where {T,S,P}
    Bpd = B.data.parent
    Bdat = Bpd.data
    j, k, l = size(Bdat)
    cbpt = A.colblkptr
    nzv = A.cscmat.nzval
    P == j == k && length(cbpt) == (l + 1) || throw(DimensionMismatch(""))
    for j in axes(Bdat, 3)
        _rdiv_lowertri_adj!(
            reshape(view(nzv, cbpt[j]:(cbpt[j + 1] - 1)), :, P), view(Bdat, :, :, j)
        )
    end
    return A
end

@static if VERSION < v"1.7.0-DEV.1188" # julialang sha e0ecc557a24eb3338b8dc672d02c98e8b31111fa
    pivoted_qr(A; kwargs...) = qr(A, Val(true); kwargs...)
else
    pivoted_qr(A; kwargs...) = qr(A, ColumnNorm(); kwargs...)
end
