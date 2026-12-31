# Evaluate analytic gradient of the objective for ML or REML fitting of a LinearMixedModel
#
# The objective is an affine function of the logarithms of the diagonal elements of the
# blocked lower Cholesky factor L,
#
#   obj = 2 Σⱼ wⱼ log Lⱼⱼ + constant,
#
# with weights wⱼ = 1 on the random-effects rows, wⱼ = 1 (REML) or 0 (ML) on the
# fixed-effects rows, and w on the last row (the ℓ_yy element) equal to n (ML), n - p
# (REML), or pwrss / σ² when σ is fixed.  Differentiating both sides of Ω = L Lᵀ
# (Murray 2016, arXiv:1602.07527) gives diag(L⁻¹ Ω̇ L⁻ᵀ)ⱼⱼ = 2 ∂log Lⱼⱼ, so
#
#   ∂obj/∂θₚ = tr(W L⁻¹ Ω̇ₚ L⁻ᵀ) = ⟨S, Ω̇ₚ⟩,   S = L⁻ᵀ W L⁻¹,
#
# where W = diag(w).  S does not depend on p, so a single blocked computation of
# X = L⁻¹ (lower blocks only) provides, through weighted Gram products S = Xᵀ W X,
# every component of the gradient.  For the parameter θₚ ↦ λ_b[i,j] (`parmap[p] = (b,i,j)`)
# the derivative Ω̇ₚ is supported on block row/column b and
#
#   ∂obj/∂θₚ = 2 G_b[i,j],   G_b = Σ_faces (Λᵀ A)[:, block-col b]ᵀ (S E_b)
#
# accumulated face-by-face over the levels of the grouping factor, which is evaluated
# blockwise against the sparse structure of the A blocks without ever forming Ω̇ₚ.
#
# The blocks of X mirror the structure of the corresponding blocks of L wherever the
# inverse preserves that structure: block-diagonal (`Diagonal`, `UniformBlockDiagonal`)
# diagonal blocks have block-diagonal inverses, and an off-diagonal `BlockedSparse` block
# of L propagates its sparsity pattern to X when the diagonal blocks above it are
# block-diagonal (the nested-grouping-factor case).  Only the entries of S matching the
# sparsity of the A blocks are ever evaluated for such pairs, so the workspace memory is
# of the same order as the storage for L itself.

# column-panel width for the BLAS-3 evaluation of the cross term between two scalar
# terms whose Cholesky fill block is dense (see `_crossacc_blas3!`)
const GRAD_PANEL = 128

# largest term dimension `k_b` for which the face and block loops below use statically
# sized kernels instead of `mul!` on `k_r × k_b` temporaries.  Those products are far too
# small to amortize a BLAS call - the dispatch and setup dominate the handful of flops -
# so unrolling them into register arithmetic is worth roughly 30x on the block loop of
# `_selcontract!`.  Term dimensions of 5-7 occur in practice (mrk17: 6; fggk21: 5 for
# `Child`, 7 for `School`), and there the static kernels are still 2-5x faster per face
# than `mul!`, which makes a whole gradient evaluation 1.2-1.3x faster on the fggk21
# models.  The generic `mul!` implementations remain as fallbacks past the cutoff so
# that compile time and register pressure stay bounded for unusually wide terms.
const GRAD_STATIC_K = 8

# `_facecontract!` is the one face loop whose per-face row count is not a term dimension,
# so its faces are not always tiny.  They are contiguous column slices, so one `gemm` per
# face amortizes its call overhead once there are enough rows; the measured crossover is
# near 48 rows, so gate a little below it.  Its two call sites straddle the cutoff:
# `_xypair!` passes p + 1 rows and `_densepair!` the full row count of the term-r block.
# `_facecontract_rows!` needs no such gate - its generic path slices rows, and `gemm` on
# the resulting strided views never beats the unrolled accumulation.
const GRAD_STATIC_ROWS = 32

# default density of a sparse block below which the BLAS-1 kernels exploiting its sparsity
# beat BLAS-3 kernels on its densified form: the `nnz`-proportional work at BLAS-1
# throughput against the full dense work at BLAS-3 throughput (crossover ≈ rate_BLAS1 /
# rate_BLAS3, lower with multithreaded BLAS).  The crossover also depends on whether the
# diagonal block of X below the sparse block fits in cache, since the sparse kernels sweep
# it once per nonzero: with 4 BLAS threads, raising the gate from 0.03 to 0.05 made
# `elp_ldt` (density 0.042, 814 columns) 1.5x faster and `ml1m` (density 0.045, 3706
# columns) 1.5x slower, irrespective of RFP or dense storage of that block.  The value
# used is `optsum.gradient_sparse_density`, see `GradientWorkspace`.
const GRAD_SPARSE_DENSITY = 0.03

"""
    GradientWorkspace(m::LinearMixedModel; sparse_density=m.optsum.gradient_sparse_density,
                      store_scalar=false)

Preallocated storage for evaluating the gradient of the objective of `m`.

The workspace holds the lower blocks of `X = L⁻¹` (`X[r,c]`, `r ≥ c`), buffers for the
blocks of `S = XᵀWX` that are contracted against the corresponding `A` blocks, scratch
copies of off-diagonal `A` blocks premultiplied by `Λᵣᵀ` (`C1`) or postmultiplied by
`Λ_b` (`C2`, dense pairs only), and one `k_b × k_b` accumulator `G_b` per
random-effects term.

The blocks of `X` mirror the structure of the corresponding blocks of `L`:
block-diagonal diagonal blocks stay block-diagonal, a diagonal block stored in
rectangular full packed format (`TriangularRFP`, see the `RFPthreshold` argument of
[`LinearMixedModel`](@ref)) is inverted in the same packed storage, and `BlockedSparse`
off-diagonal blocks (nested grouping factors) are stored as `SparseMatrixCSC` sharing
the pattern of the `L` block.  For pairs whose `A` block is sparse, only the entries of
`S` matching the sparsity pattern of `A` are evaluated: between two scalar terms they are
accumulated directly without a buffer, otherwise into a `SparseMatrixCSC` buffer
mirroring the pattern of `A`.  Dense `S`/`C1`/`C2` buffers are allocated only for pairs
whose `A` block is dense.

`sparse_density` is the density of a sparse block of `A` or `L` between two scalar
random-effects terms below which kernels exploiting its sparsity are used instead of
BLAS-3 kernels on dense intermediates.  It affects only speed and memory use, not the
gradient beyond rounding.  The best value depends on the number of BLAS threads and on
whether the dense diagonal block of `L⁻¹` for the second term fits in cache; the default
of 0.03 is conservative for large diagonal blocks and multithreaded
BLAS.

If `store_scalar` is `true`, the entries of `S` for pairs of scalar terms with a sparse `A`
block are also stored in a `SparseMatrixCSC` buffer, so that after a gradient evaluation
every block of `S` is available on the pattern of the corresponding block of `A`.
"""
struct GradientWorkspace{T<:AbstractFloat}
    X::Matrix{AbstractMatrix{T}}   # lower blocks of L⁻¹; upper cells are 0×0 placeholders
    S::Matrix{AbstractMatrix{T}}   # per-pair buffers for blocks of S = XᵀWX
    C1::Matrix{AbstractMatrix{T}}  # Λᵣᵀ A[r,b] for r > b (dense pairs only)
    C2::Matrix{AbstractMatrix{T}}  # A[r,b] Λ_b for r > b (dense pairs only)
    G::Vector{Matrix{T}}           # per-term gradient accumulators (k_b × k_b)
    Ppanel::Matrix{T}              # q_r × GRAD_PANEL scratch for the BLAS-3 cross term
    path::Matrix{Symbol}           # `_pairpath` route per off-diagonal pair (r, b)
    # sparse right-hand side -L[c+1,c] X[c,c] of the block X[c+1,c] = X[c+1,c+1] R[c],
    # a pattern mirror of L[c+1,c], or a 0×0 placeholder where X[c+1,c] is a solve
    R::Vector{AbstractMatrix{T}}
    sparserhs::Vector{Bool}        # is X[c+1,c] formed from R[c]?
    Xt::Matrix{T}                  # transpose of the trailing block of a packed X[c+1,c+1]
end

_kdim(rt::ReMat{T,S}) where {T,S} = S

_cscmat(A::BlockedSparse) = A.cscmat
_cscmat(A::SparseMatrixCSC) = A
_densemat(A::AbstractMatrix) = A
_densemat(A::BlockedSparse) = A.cscmat

# the working part of a diagonal block of L: `createAL` wraps dense and
# block-diagonal diagonal blocks in LowerTriangular, while Diagonal,
# TriangularRFP, and the trailing [Xy] block are stored bare
_diagdata(A::AbstractMatrix) = A
_diagdata(A::LowerTriangular) = parent(A)

# views of the two dense regions of a (transr = 'N', uplo = 'L') TriangularRFP of
# order n: with L = [L11 0; L21 L22], L11 of order m1 = n - n ÷ 2 and L22 of order
# m2 = n ÷ 2, `t` holds the trapezoid [L11; L21] (only the lower triangle of its
# first m1 rows is meaningful) and `u` holds L22' as its upper triangle (including
# the diagonal); entry (i, j) of L is t[i, j] for j ≤ m1 and u[j - m1, i - m1] else
function _rfpviews(A::TriangularRFP)
    (A.transr == 'N' && A.uplo == 'L') ||
        throw(ArgumentError("A must be in transr = 'N', uplo = 'L' storage"))
    dat = A.data
    n = size(A, 1)
    m2 = n >> 1
    m1 = n - m2
    shift = iseven(n)   # the trapezoid starts on row 2 of the parent for even n
    t = view(dat, (1 + shift):(n + shift), 1:m1)
    u = view(dat, 1:m2, (1 + m1 - m2):m1)
    return t, u, m1, m2
end

# a SparseMatrixCSC sharing the pattern (colptr, rowval) of A, with its own nzval.
# The pattern arrays are never mutated through either matrix.
function _patternmirror(A::SparseMatrixCSC{T,Ti}) where {T,Ti}
    m, n = size(A)
    return SparseMatrixCSC{T,Ti}(m, n, A.colptr, A.rowval, Vector{T}(undef, nnz(A)))
end

# do the nonzeros of A form complete kr-row runs starting on kr-row boundaries, with
# all kb columns of each kb-column block sharing the same row pattern?  This is the
# layout produced by products of `ReMat`s (cf. the reshapes in `rmulΛ!` and `rdiv!`
# for `BlockedSparse`) and is required by the blockwise kernels below.
function _blockaligned(A::SparseMatrixCSC, kr::Integer, kb::Integer)
    iszero(size(A, 2) % kb) || return false
    rv = rowvals(A)
    for jblk in 1:(size(A, 2) ÷ kb)
        v1 = (jblk - 1) * kb + 1
        rng1 = nzrange(A, v1)
        iszero(length(rng1) % kr) || return false
        for i in first(rng1):kr:last(rng1)
            iszero((rv[i] - 1) % kr) || return false
            for l in 1:(kr - 1)
                rv[i + l] == rv[i] + l || return false
            end
        end
        for j in (v1 + 1):(v1 + kb - 1)
            rng = nzrange(A, j)
            length(rng) == length(rng1) || return false
            for (i, i1) in zip(rng, rng1)
                rv[i] == rv[i1] || return false
            end
        end
    end
    return true
end

# is pattern(A * B) contained in pattern(C)?  (all matrices column-sorted CSC)
function _productcontained(
    A::SparseMatrixCSC, B::SparseMatrixCSC, C::SparseMatrixCSC
)
    Arv = rowvals(A)
    Brv = rowvals(B)
    Crv = rowvals(C)
    for v in axes(B, 2)
        crng = nzrange(C, v)
        for bidx in nzrange(B, v)
            w = Brv[bidx]
            ci = first(crng)
            for aidx in nzrange(A, w)
                u = Arv[aidx]
                while ci ≤ last(crng) && Crv[ci] < u
                    ci += 1
                end
                (ci ≤ last(crng) && Crv[ci] == u) || return false
            end
        end
    end
    return true
end

# can X[r,c] be stored as a sparse mirror of L[r,c]?  Requires a block-diagonal
# inverse of L[r,r] (so the row pattern is preserved), block-aligned columns, and,
# for intermediate terms s, that the products L[r,s]·X[s,c] stay within the pattern.
# Reads X[c,c] and X[s,c] for s < r, so the workspace constructor must fill each
# block column of X in increasing row order before classifying X[r,c]
function _sparseXok(L, X::Matrix{AbstractMatrix{T}}, reterms, r::Int, c::Int) where {T}
    Lrc = L[block(r, c)]
    isa(Lrc, Union{BlockedSparse{T},SparseMatrixCSC{T}}) || return false
    isa(_diagdata(L[kp1choose2(r)]), Union{Diagonal{T},UniformBlockDiagonal{T}}) ||
        return false
    isa(X[c, c], Union{Diagonal{T},UniformBlockDiagonal{T}}) || return false
    Lcsc = _cscmat(Lrc)
    _blockaligned(Lcsc, _kdim(reterms[r]), _kdim(reterms[c])) || return false
    for s in (c + 1):(r - 1)
        Xsc = X[s, c]
        isa(Xsc, SparseMatrixCSC{T}) || return false
        Lrs = L[block(r, s)]
        isa(Lrs, Union{BlockedSparse{T},SparseMatrixCSC{T}}) || return false
        _productcontained(_cscmat(Lrs), Xsc, Lcsc) || return false
    end
    return true
end

# how is the off-diagonal pair (r, b) evaluated?
#   :scalar   - scalar-scalar with all-dense X blocks: entries of S accumulated
#               directly on the pattern of A (`_scalarpair!`)
#   :scalar3  - ditto, with the dominant s = r term from panelled BLAS-3 products
#               against the dense diagonal block X[r,r], for A blocks dense enough
#               for that to pay off (`_crossacc_blas3!`)
#   :selected - sparse A block: entries of S on the pattern of A accumulated into a
#               sparse buffer and contracted blockwise (`_selectedpair!`)
#   :dense    - dense A block: dense S/C1/C2 buffers (`_densepair!`)
function _pairpath(
    Arb::AbstractMatrix{T}, X::Matrix{AbstractMatrix{T}}, reterms, r::Int, b::Int,
    density::Real,
) where {T}
    isa(Arb, Union{SparseMatrixCSC{T},BlockedSparse{T}}) || return :dense
    kre = length(reterms)
    if isone(_kdim(reterms[r])) &&
        isone(_kdim(reterms[b])) &&
        isa(X[r, b], Matrix{T}) &&
        all(isa(X[s, r], Matrix{T}) && isa(X[s, b], Matrix{T}) for s in (r + 1):kre)
        Acsc = _cscmat(Arb)
        dense = nnz(Acsc) > density * size(Acsc, 1) * size(Acsc, 2)
        return dense && isa(X[r, r], Union{Matrix{T},TriangularRFP{T}}) ? :scalar3 : :scalar
    end
    if _blockaligned(_cscmat(Arb), _kdim(reterms[r]), _kdim(reterms[b]))
        return :selected
    end
    return :dense
end

# can X[c+1,c] be formed as the product of the dense triangular X[c+1,c+1] with the sparse
# R = -L[c+1,c] X[c,c] (`_trimulsp!`) rather than as a triangular solve against the
# densified R?  This needs a block-diagonal X[c,c] whose product with L[c+1,c] keeps the
# pattern of L[c+1,c], and a sparse enough L[c+1,c] for the product to be the cheaper one
function _sparserhsok(
    L, X::Matrix{AbstractMatrix{T}}, reterms, c::Int, density::Real
) where {T}
    r = c + 1
    r ≤ length(reterms) || return false
    isa(X[r, c], Matrix{T}) || return false
    isa(X[r, r], Union{Matrix{T},TriangularRFP{T}}) || return false
    Lrc = L[block(r, c)]
    isa(Lrc, Union{BlockedSparse{T},SparseMatrixCSC{T}}) || return false
    Lcsc = _cscmat(Lrc)
    nnz(Lcsc) ≤ density * size(Lcsc, 1) * size(Lcsc, 2) || return false
    Xcc = X[c, c]
    isa(Xcc, Diagonal{T}) && return true
    return isa(Xcc, UniformBlockDiagonal{T}) && _blockaligned(Lcsc, 1, _kdim(reterms[c]))
end

function GradientWorkspace(
    m::LinearMixedModel{T};
    sparse_density::Real=m.optsum.gradient_sparse_density,
    store_scalar::Bool=false,
) where {T}
    0 ≤ sparse_density ≤ 1 ||
        throw(ArgumentError("sparse_density must be in [0, 1], got $sparse_density"))
    (; A, L, reterms) = m
    k = length(reterms)
    nb = k + 1
    placeholder = Matrix{T}(undef, 0, 0)
    X = fill!(Matrix{AbstractMatrix{T}}(undef, nb, nb), placeholder)
    S = fill!(Matrix{AbstractMatrix{T}}(undef, nb, k), placeholder)
    C1 = fill!(Matrix{AbstractMatrix{T}}(undef, nb, k), placeholder)
    C2 = fill!(Matrix{AbstractMatrix{T}}(undef, nb, k), placeholder)
    for c in 1:nb
        Lcc = _diagdata(L[kp1choose2(c)])
        X[c, c] = if isa(Lcc, Diagonal)
            Diagonal(Vector{T}(undef, size(Lcc, 1)))
        elseif isa(Lcc, UniformBlockDiagonal)
            UniformBlockDiagonal(Array{T,3}(undef, size(Lcc.data)))
        elseif isa(Lcc, TriangularRFP)
            # mirror the packed storage of the L block
            TriangularRFP(Matrix{T}(undef, size(Lcc.data)), Lcc.transr, Lcc.uplo)
        else
            Matrix{T}(undef, size(Lcc))
        end
        for r in (c + 1):nb
            X[r, c] = if r ≤ k && _sparseXok(L, X, reterms, r, c)
                _patternmirror(_cscmat(L[block(r, c)]))
            else
                Matrix{T}(undef, size(L[block(r, c)]))
            end
        end
    end
    R = fill!(Vector{AbstractMatrix{T}}(undef, nb), placeholder)
    sparserhs = fill(false, nb)
    mt = 0
    for c in 1:k
        _sparserhsok(L, X, reterms, c, sparse_density) || continue
        sparserhs[c] = true
        R[c] = _patternmirror(_cscmat(L[block(c + 1, c)]))
        Xr = X[c + 1, c + 1]
        isa(Xr, TriangularRFP) && (mt = max(mt, size(Xr, 1) >> 1))
    end
    Xt = Matrix{T}(undef, mt, mt)
    maxheavy = 0
    path = fill(:none, nb, k)
    for b in 1:k
        Abb = A[kp1choose2(b)]
        S[b, b] = if isa(Abb, Diagonal)
            Diagonal(Vector{T}(undef, size(Abb, 1)))
        else    # UniformBlockDiagonal
            UniformBlockDiagonal(Array{T,3}(undef, size(Abb.data)))
        end
        S[nb, b] = Matrix{T}(undef, size(A[block(nb, b)]))
        for r in (b + 1):k
            Arb = A[block(r, b)]
            path[r, b] = _pairpath(Arb, X, reterms, r, b, sparse_density)
            # the scalar paths accumulate entries of S directly, with no buffer unless
            # the entries are requested
            if store_scalar && path[r, b] in (:scalar, :scalar3)
                S[r, b] = _patternmirror(_cscmat(Arb))
            end
            if path[r, b] === :scalar3
                # the BLAS-3 kernel needs a q_r × GRAD_PANEL scratch
                maxheavy = max(maxheavy, size(Arb, 1))
            elseif path[r, b] === :selected
                S[r, b] = _patternmirror(_cscmat(Arb))
            elseif path[r, b] === :dense
                S[r, b] = Matrix{T}(undef, size(Arb))
                C1[r, b] = Matrix{T}(undef, size(Arb))
                C2[r, b] = Matrix{T}(undef, size(Arb))
            end
        end
    end
    G = [Matrix{T}(undef, _kdim(rt), _kdim(rt)) for rt in reterms]
    Ppanel = Matrix{T}(undef, maxheavy, iszero(maxheavy) ? 0 : GRAD_PANEL)
    return GradientWorkspace{T}(X, S, C1, C2, G, Ppanel, path, R, sparserhs, Xt)
end

#####
##### blocked computation of the lower blocks of X = L⁻¹
#####

# mul!(C, A, B, -1, 1) with the block types that occur in L and X
function _mulsub!(
    C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}
) where {T}
    return mul!(C, A, B, -one(T), one(T))
end

function _mulsub!(C::AbstractMatrix{T}, A::BlockedSparse{T}, B::AbstractMatrix{T}) where {T}
    return _mulsub!(C, A.cscmat, B)
end

function _mulsub!(C::Matrix{T}, A::SparseMatrixCSC{T}, B::Diagonal{T}) where {T}
    Bd = B.diag
    rv = rowvals(A)
    nz = nonzeros(A)
    @inbounds for j in axes(A, 2)
        d = Bd[j]
        for idx in nzrange(A, j)
            C[rv[idx], j] -= nz[idx] * d
        end
    end
    return C
end

function _mulsub!(C::Matrix{T}, A::Matrix{T}, B::UniformBlockDiagonal{T}) where {T}
    dat = B.data
    kc = size(dat, 1)
    for f in axes(dat, 3)
        cols = ((f - 1) * kc + 1):(f * kc)
        mul!(view(C, :, cols), view(A, :, cols), view(dat, :, :, f), -one(T), one(T))
    end
    return C
end

function _mulsub!(C::Matrix{T}, A::SparseMatrixCSC{T}, B::UniformBlockDiagonal{T}) where {T}
    dat = B.data
    kc = size(dat, 1)
    rv = rowvals(A)
    nz = nonzeros(A)
    @inbounds for f in axes(dat, 3)
        coff = (f - 1) * kc
        for jloc in 1:kc, wloc in 1:kc
            x = dat[wloc, jloc, f]
            iszero(x) && continue
            for idx in nzrange(A, coff + wloc)
                C[rv[idx], coff + jloc] -= nz[idx] * x
            end
        end
    end
    return C
end

function _mulsub!(C::Matrix{T}, A::SparseMatrixCSC{T}, B::SparseMatrixCSC{T}) where {T}
    Arv = rowvals(A)
    Anz = nonzeros(A)
    Brv = rowvals(B)
    Bnz = nonzeros(B)
    @inbounds for v in axes(B, 2)
        for bidx in nzrange(B, v)
            w = Brv[bidx]
            x = Bnz[bidx]
            for aidx in nzrange(A, w)
                C[Arv[aidx], v] -= Anz[aidx] * x
            end
        end
    end
    return C
end

# sparse X block with the same pattern as A (a mirror of the L block)
function _mulsub!(C::SparseMatrixCSC{T}, A::SparseMatrixCSC{T}, B::Diagonal{T}) where {T}
    Cnz = nonzeros(C)
    Anz = nonzeros(A)
    d = B.diag
    @inbounds for v in axes(A, 2)
        x = d[v]
        for idx in nzrange(A, v)
            Cnz[idx] -= Anz[idx] * x
        end
    end
    return C
end

function _mulsub!(
    C::SparseMatrixCSC{T}, A::SparseMatrixCSC{T}, B::UniformBlockDiagonal{T}
) where {T}
    # pattern(C) == pattern(A), columns block-aligned (checked at construction)
    dat = B.data
    kc = size(dat, 1)
    Cnz = nonzeros(C)
    Anz = nonzeros(A)
    colptr = A.colptr
    @inbounds for f in axes(dat, 3)
        v1 = (f - 1) * kc + 1
        rng = Int(colptr[v1]):(Int(colptr[v1 + kc]) - 1)
        isempty(rng) && continue
        mul!(reshape(view(Cnz, rng), :, kc), reshape(view(Anz, rng), :, kc),
            view(dat, :, :, f), -one(T), one(T))
    end
    return C
end

# sparse X block accumulating a sparse-sparse product; pattern(A * B) ⊆ pattern(C)
# is verified at workspace construction (`_productcontained`)
function _mulsub!(
    C::SparseMatrixCSC{T}, A::SparseMatrixCSC{T}, B::SparseMatrixCSC{T}
) where {T}
    Crv = rowvals(C)
    Cnz = nonzeros(C)
    Arv = rowvals(A)
    Anz = nonzeros(A)
    Brv = rowvals(B)
    Bnz = nonzeros(B)
    # the unguarded `while` below already relies on pattern(A * B) ⊆ pattern(C), which
    # `_sparseXok` establishes once at workspace construction via `_productcontained`;
    # that same precondition is what bounds `ci`, so the walk can be @inbounds
    @inbounds for v in axes(B, 2)
        crng = nzrange(C, v)
        for bidx in nzrange(B, v)
            w = Brv[bidx]
            x = Bnz[bidx]
            ci = first(crng)
            for aidx in nzrange(A, w)
                u = Arv[aidx]
                while Crv[ci] < u
                    ci += 1
                end
                Cnz[ci] -= Anz[aidx] * x
            end
        end
    end
    return C
end

# in-place solve of Ljj \ B for the diagonal-block types of L
_ldivL!(Ljj::Diagonal{T}, B::AbstractMatrix{T}) where {T} = ldiv!(Ljj, B)
_ldivL!(Ljj::Matrix{T}, B::AbstractMatrix{T}) where {T} = ldiv!(LowerTriangular(Ljj), B)
function _ldivL!(Ljj::UniformBlockDiagonal{T}, B::Matrix{T}) where {T}
    return ldiv!(LowerTriangular(Ljj), B)
end

function _ldivL!(Ljj::UniformBlockDiagonal{T}, B::UniformBlockDiagonal{T}) where {T}
    Ld = Ljj.data
    Bd = B.data
    for f in axes(Ld, 3)
        ldiv!(LowerTriangular(view(Ld, :, :, f)), view(Bd, :, :, f))
    end
    return B
end

function _ldivL!(Ljj::Diagonal{T}, B::SparseMatrixCSC{T}) where {T}
    d = Ljj.diag
    rv = rowvals(B)
    nz = nonzeros(B)
    @inbounds for idx in eachindex(nz)
        nz[idx] /= d[rv[idx]]
    end
    return B
end

function _ldivL!(Ljj::UniformBlockDiagonal{T}, B::SparseMatrixCSC{T}) where {T}
    dat = Ljj.data
    kr = size(dat, 1)
    rv = rowvals(B)
    nz = nonzeros(B)
    for v in axes(B, 2)
        rng = nzrange(B, v)
        i = Int(first(rng))
        while i ≤ last(rng)
            # complete kr-run on a block boundary (checked at construction)
            g = (Int(rv[i]) - 1) ÷ kr
            ldiv!(LowerTriangular(view(dat, :, :, g + 1)), view(nz, i:(i + kr - 1)))
            i += kr
        end
    end
    return B
end

_ldivL!(Ljj::TriangularRFP{T}, B::Matrix{T}) where {T} = ldiv!(Ljj, B)

_zero!(X::Matrix{T}) where {T} = fill!(X, zero(T))
_zero!(X::SparseMatrixCSC{T}) where {T} = (fill!(nonzeros(X), zero(T)); X)

_identity!(D::Diagonal{T}) where {T} = (fill!(D.diag, one(T)); D)
function _identity!(X::Matrix{T}) where {T}
    fill!(X, zero(T))
    @inbounds for i in diagind(X)
        X[i] = one(T)
    end
    return X
end

function _identity!(U::UniformBlockDiagonal{T}) where {T}
    dat = fill!(U.data, zero(T))
    @inbounds for f in axes(dat, 3), i in axes(dat, 1)
        dat[i, i, f] = one(T)
    end
    return U
end

_rdivL!(B::Matrix{T}, Ljj::Matrix{T}) where {T} = rdiv!(B, LowerTriangular(Ljj))
_rdivL!(B::Matrix{T}, Ljj::TriangularRFP{T}) where {T} = rdiv!(B, Ljj)

# X = Ljj⁻¹ for the diagonal-block types of L
function _invdiag!(X::AbstractMatrix{T}, Ljj::AbstractMatrix{T}) where {T}
    return _ldivL!(Ljj, _identity!(X))
end

function _invdiag!(X::TriangularRFP{T}, Ljj::TriangularRFP{T}) where {T}
    copyto!(X.data, Ljj.data)
    return inv!(X)  # in the packed storage, in place (LAPACK's tftri)
end

function _invdiag!(X::Matrix{T}, Ljj::Matrix{T}) where {T<:BlasFloat}
    # trtri needs a third of the flops of a triangular solve against the identity
    LAPACK.trtri!('L', 'N', copyto!(X, Ljj))
    # the strict upper triangle still holds that of Ljj, but X is multiplied against
    # as a full matrix
    @inbounds for j in axes(X, 2), i in 1:(j - 1)
        X[i, j] = zero(T)
    end
    return X
end

# C[c0 + i, j] += v * M[m0 + i, col] for i in 0:(len - 1)
@inline function _axpycol!(
    C::Matrix{T}, j::Int, M::Matrix{T}, col::Int, m0::Int, c0::Int, len::Int, v::T
) where {T}
    @inbounds @simd for i in 0:(len - 1)
        C[c0 + i, j] = muladd(M[m0 + i, col], v, C[c0 + i, j])
    end
    return C
end

# C = X R for a dense lower-triangular X and a sparse R, at a cost proportional to nnz(R).
# The `Xt` argument is scratch space for the packed method.
function _trimulsp!(
    C::Matrix{T}, X::Matrix{T}, R::SparseMatrixCSC{T}, Xt::Matrix{T}
) where {T}
    fill!(C, zero(T))
    n = size(X, 1)
    rv = rowvals(R)
    nz = nonzeros(R)
    for j in axes(R, 2), idx in nzrange(R, j)
        k = Int(rv[idx])  # column k of X is zero above row k
        _axpycol!(C, j, X, k, k, k, n - k + 1, nz[idx])
    end
    return C
end

# ditto for X = [X11 0; X21 X22] packed as in `_rfpviews`.  The columns of X22 are rows of
# the storage, so X22 is first transposed into the contiguous columns of `Xt`.
function _trimulsp!(
    C::Matrix{T}, X::TriangularRFP{T}, R::SparseMatrixCSC{T}, Xt::Matrix{T}
) where {T}
    _, uv, m1, m2 = _rfpviews(X)
    n = size(X, 1)
    dat = X.data
    shift = Int(iseven(n))           # entry (i, k ≤ m1) of X is dat[i + shift, k]
    transpose!(view(Xt, 1:m2, 1:m2), uv)  # entry (m1 + i, m1 + k) of X is Xt[i, k]
    fill!(C, zero(T))
    rv = rowvals(R)
    nz = nonzeros(R)
    for j in axes(R, 2), idx in nzrange(R, j)
        k = Int(rv[idx])
        if k ≤ m1
            _axpycol!(C, j, dat, k, k + shift, k, n - k + 1, nz[idx])
        else
            kl = k - m1
            _axpycol!(C, j, Xt, kl, kl, k, m2 - kl + 1, nz[idx])
        end
    end
    return C
end

"""
    _invL!(w::GradientWorkspace{T}, m::LinearMixedModel{T})

Overwrite the lower blocks of `w.X` with the corresponding blocks of `L⁻¹`.
"""
function _invL!(w::GradientWorkspace{T}, m::LinearMixedModel{T}) where {T}
    L = m.L
    X = w.X
    nb = size(X, 1)
    # the diagonal blocks first, as X[c+1,c+1] is needed for X[c+1,c] when the latter
    # is formed from a sparse right-hand side
    for c in 1:nb
        _invdiag!(X[c, c], _diagdata(L[kp1choose2(c)]))
    end
    for c in 1:(nb - 1)
        Lcc = _diagdata(L[kp1choose2(c)])
        for r in (c + 1):nb
            Xrc = X[r, c]
            Lrc = L[block(r, c)]
            if r == c + 1 && w.sparserhs[c]
                # X[r,c] = -X[r,r] L[r,c] X[c,c] with the last two factors sparse
                Rc = _zero!(w.R[c])
                _mulsub!(Rc, Lrc, X[c, c])
                _trimulsp!(Xrc, X[r, r], Rc, w.Xt)
                continue
            end
            if isa(Lcc, Union{Matrix{T},TriangularRFP{T}}) && isa(Lrc, Matrix{T})
                # the s = c term -L[r,c] X[c,c] is a triangular solve against L[c,c],
                # which for a TriangularRFP is in the packed storage (LAPACK's tfsm)
                Xrc = Xrc::Matrix{T}
                _rdivL!(copyto!(Xrc, Lrc), Lcc)
                rmul!(Xrc, -one(T))
                s0 = c + 1
            else
                _zero!(Xrc)
                s0 = c
            end
            for s in s0:(r - 1)
                _mulsub!(Xrc, L[block(r, s)], X[s, c])
            end
            _ldivL!(_diagdata(L[kp1choose2(r)]), Xrc)
        end
    end
    return w
end

# weight on the last diagonal element of L (the ℓ_yy element)
function _yweight(m::LinearMixedModel{T}) where {T}
    σ = m.optsum.sigma
    return isnothing(σ) ? T(ssqdenom(m)) : pwrss(m) / T(σ)^2
end

#####
##### weighted Gram products: blocks of S = Xᵀ W X
#####

# accumulate the [Xy]-block-row correction Xkrᵀ W Xkb into S, where W has weight
# wx on the first p rows and wy on the last row
function _xycorrection!(
    S::Matrix{T}, Xkr::Matrix{T}, Xkb::Matrix{T}, wx::T, wy::T
) where {T}
    plast = size(Xkr, 1)
    if !iszero(wx)
        mul!(S, Xkr', Xkb, wx, one(T))
        iszero(wy - wx) && return S
        wy = wy - wx    # adjust the last-row weight for the part already added
    end
    # an explicit rank-one update: `mul!` on the two row views falls back to the generic
    # matrix multiplication, which allocates its tile buffers on every call
    @inbounds for v in axes(S, 2)
        y = wy * Xkb[plast, v]
        for u in axes(S, 1)
            S[u, v] = muladd(Xkr[plast, u], y, S[u, v])
        end
    end
    return S
end

# accumulate S += Xsrᵀ Xsb for the block types that occur in X
function _gramacc!(S::Matrix{T}, Xsr::AbstractMatrix{T}, Xsb::AbstractMatrix{T}) where {T}
    return mul!(S, Xsr', Xsb, one(T), one(T))
end

function _gramacc!(S::Matrix{T}, Xsr::UniformBlockDiagonal{T}, Xsb::Matrix{T}) where {T}
    dat = Xsr.data
    kr = size(dat, 1)
    for f in axes(dat, 3)
        rows = ((f - 1) * kr + 1):(f * kr)
        mul!(view(S, rows, :), adjoint(view(dat, :, :, f)), view(Xsb, rows, :),
            one(T), one(T))
    end
    return S
end

function _gramacc!(
    S::Matrix{T}, Xsr::UniformBlockDiagonal{T}, Xsb::SparseMatrixCSC{T}
) where {T}
    dat = Xsr.data
    kr = size(dat, 1)
    rv = rowvals(Xsb)
    nz = nonzeros(Xsb)
    for v in axes(Xsb, 2)
        rng = nzrange(Xsb, v)
        i = Int(first(rng))
        while i ≤ last(rng)
            g = (Int(rv[i]) - 1) ÷ kr     # complete kr-run on a block boundary
            mul!(view(S, (g * kr + 1):((g + 1) * kr), v),
                adjoint(view(dat, :, :, g + 1)), view(nz, i:(i + kr - 1)),
                one(T), one(T))
            i += kr
        end
    end
    return S
end

# P = Xrrᵀ B, overwriting P, for the dense lower-triangular block types of X; `gemm` on
# the full Matrix (whose upper triangle is zero) beats `trmm` at the block sizes seen
function _trmulT!(
    P::AbstractMatrix{T}, Xrr::AbstractMatrix{T}, B::AbstractMatrix{T}
) where {T}
    return _gramacc!(fill!(P, zero(T)), Xrr, B)
end
function _trmulT!(P::AbstractMatrix{T}, Xrr::Matrix{T}, B::AbstractMatrix{T}) where {T}
    return mul!(P, Xrr', B)
end

# for a packed triangular Xrr = [X11 0; X21 X22]: two triangular multiplications (BLAS's
# trmm on the storage regions) and one dense product
function _trmulT!(
    P::AbstractMatrix{T}, Xrr::TriangularRFP{T}, B::AbstractMatrix{T}
) where {T}
    tv, uv, m1, m2 = _rfpviews(Xrr)
    n = size(Xrr, 1)
    P1 = copyto!(view(P, 1:m1, :), view(B, 1:m1, :))
    BLAS.trmm!('L', 'L', 'T', 'N', one(T), view(tv, 1:m1, :), P1)   # X11ᵀ B1
    mul!(P1, adjoint(view(tv, (m1 + 1):n, :)), view(B, (m1 + 1):n, :),
        one(T), one(T))                                              # += X21ᵀ B2
    if !iszero(m2)
        P2 = copyto!(view(P, (m1 + 1):n, :), view(B, (m1 + 1):n, :))
        BLAS.trmm!('L', 'U', 'N', 'N', one(T), uv, P2)              # X22ᵀ B2
    end
    return P
end

function _gramacc!(S::Matrix{T}, Xsr::Diagonal{T}, Xsb::SparseMatrixCSC{T}) where {T}
    d = Xsr.diag
    rv = rowvals(Xsb)
    nz = nonzeros(Xsb)
    @inbounds for v in axes(Xsb, 2)
        for idx in nzrange(Xsb, v)
            u = rv[idx]
            S[u, v] += d[u] * nz[idx]
        end
    end
    return S
end

# dense S block for the pair (r, b), r > b or r == nb (the [Xy] row)
function _gram!(S::Matrix{T}, w::GradientWorkspace{T}, r::Int, b::Int, kre::Int,
    wx::T, wy::T) where {T}
    X = w.X
    if r > kre      # the [Xy] row
        fill!(S, zero(T))
    else
        _trmulT!(S, X[r, r], X[r, b])
        for s in (r + 1):kre
            _gramacc!(S, X[s, r], X[s, b])
        end
    end
    return _xycorrection!(S, X[kre + 1, r]::Matrix{T}, X[kre + 1, b]::Matrix{T}, wx, wy)
end

# diagonal of S[b,b] (used when A[b,b] is Diagonal, i.e. a scalar term)
_colsumabs2!(d::Vector{T}, X::Diagonal{T}) where {T} = (d .+= abs2.(X.diag); d)

function _colsumabs2!(d::Vector{T}, X::Matrix{T}) where {T}
    @inbounds for f in axes(X, 2)
        acc = zero(T)
        for i in axes(X, 1)
            acc += abs2(X[i, f])
        end
        d[f] += acc
    end
    return d
end

function _colsumabs2!(d::Vector{T}, X::SparseMatrixCSC{T}) where {T}
    nz = nonzeros(X)
    @inbounds for v in axes(X, 2)
        acc = zero(T)
        for idx in nzrange(X, v)
            acc += abs2(nz[idx])
        end
        d[v] += acc
    end
    return d
end

function _colsumabs2!(d::Vector{T}, X::TriangularRFP{T}) where {T}
    tv, uv, m1, m2 = _rfpviews(X)
    n = length(d)
    @inbounds for j in 1:m1
        d[j] += sum(abs2, view(tv, j:n, j))
    end
    @inbounds for jl in 1:m2
        d[m1 + jl] += sum(abs2, view(uv, jl, jl:m2))
    end
    return d
end

function _gramdiag!(S::Diagonal{T}, w::GradientWorkspace{T}, b::Int, kre::Int,
    wx::T, wy::T) where {T}
    d = fill!(S.diag, zero(T))
    for s in b:kre
        _colsumabs2!(d, w.X[s, b])
    end
    Xkb = w.X[kre + 1, b]::Matrix{T}
    plast = size(Xkb, 1)
    @inbounds for f in axes(Xkb, 2)
        acc = zero(T)
        if !iszero(wx)
            for i in 1:(plast - 1)
                acc += wx * abs2(Xkb[i, f])
            end
        end
        d[f] += acc + wy * abs2(Xkb[plast, f])
    end
    return S
end

#####
##### statically sized helpers for the k × k face and block arithmetic
#####
# `k` here is a term dimension, so these matrices are 1×1 to 4×4 in every model seen in
# practice.  Loading them into `SMatrix`/`SVector` lets the products unroll into register
# arithmetic; see `GRAD_STATIC_K` for why that matters and where the cutoff comes from.

# face `f` of a K×K×nf array as a statically sized matrix
@inline function _loadface(dat::Array{T,3}, f::Int, ::Val{K}) where {T,K}
    return SMatrix{K,K,T}(
        ntuple(Val(K * K)) do l
            j, i = divrem(l - 1, K)
            return @inbounds dat[i + 1, j + 1, f]
        end,
    )
end

# row `i` of the K columns of `X` starting at column `coff + 1`
@inline function _loadrow(X::Matrix{T}, i::Int, coff::Int, ::Val{K}) where {T,K}
    return SVector{K,T}(ntuple(l -> (@inbounds X[i, coff + l]), Val(K)))
end

# dat[:, :, f] += M
@inline function _addface!(dat::Array{T,3}, M::SMatrix{K,K,T}, f::Int) where {T,K}
    @inbounds for j in 1:K, i in 1:K
        dat[i, j, f] += M[i, j]
    end
    return dat
end

# G += M
@inline function _addstatic!(G::Matrix{T}, M::SMatrix{R,C,T}) where {T,R,C}
    @inbounds for j in 1:C, i in 1:R
        G[i, j] += M[i, j]
    end
    return G
end

# face-diagonal accumulation dat[:,:,f] += X[:,face f]ᵀ X[:,face f] for the block
# types that occur in X (used when A[b,b] is UniformBlockDiagonal)
function _gramfaces_acc!(dat::Array{T,3}, Xsb::Matrix{T}, ::Val{K}) where {T,K}
    q = size(Xsb, 1)
    @inbounds for f in axes(dat, 3)
        coff = (f - 1) * K
        acc = zero(SMatrix{K,K,T})
        for i in 1:q
            x = _loadrow(Xsb, i, coff, Val(K))
            acc += x * x'
        end
        _addface!(dat, acc, f)
    end
    return dat
end

function _gramfaces_acc!(
    dat::Array{T,3}, Xsb::UniformBlockDiagonal{T}, ::Val{K}
) where {T,K}
    Xd = Xsb.data
    for f in axes(dat, 3)
        Xf = _loadface(Xd, f, Val(K))
        _addface!(dat, Xf'Xf, f)
    end
    return dat
end

function _gramfaces_acc!(dat::Array{T,3}, Xsb::TriangularRFP{T}, ::Val{K}) where {T,K}
    for f in axes(dat, 3)
        coff = (f - 1) * K
        for c in 1:K, a in 1:K
            dat[a, c, f] += _xdotRFP(Xsb, coff + a, coff + c)
        end
    end
    return dat
end

function _gramfaces_acc!(dat::Array{T,3}, Xsb::SparseMatrixCSC{T}, ::Val{K}) where {T,K}
    nzv = nonzeros(Xsb)
    colptr = Xsb.colptr
    @inbounds for f in axes(dat, 3)
        v1 = (f - 1) * K + 1
        # the K columns of the block share their row pattern (checked at construction),
        # so each column contributes the same number of consecutive nonzeros
        base = ntuple(l -> Int(colptr[v1 + l - 1]) - 1, Val(K))
        nrow = Int(colptr[v1 + 1]) - Int(colptr[v1])
        acc = zero(SMatrix{K,K,T})
        for i in 1:nrow
            x = SVector{K,T}(ntuple(l -> nzv[base[l] + i], Val(K)))
            acc += x * x'
        end
        _addface!(dat, acc, f)
    end
    return dat
end

# generic fallbacks for term dimensions past `GRAD_STATIC_K`
function _gramfaces_acc!(dat::Array{T,3}, Xsb::Matrix{T}) where {T}
    kb = size(dat, 1)
    for f in axes(dat, 3)
        cols = ((f - 1) * kb + 1):(f * kb)
        Xv = view(Xsb, :, cols)
        mul!(view(dat, :, :, f), Xv', Xv, one(T), one(T))
    end
    return dat
end

function _gramfaces_acc!(dat::Array{T,3}, Xsb::UniformBlockDiagonal{T}) where {T}
    Xd = Xsb.data
    for f in axes(dat, 3)
        Xf = view(Xd, :, :, f)
        mul!(view(dat, :, :, f), Xf', Xf, one(T), one(T))
    end
    return dat
end

function _gramfaces_acc!(dat::Array{T,3}, Xsb::TriangularRFP{T}) where {T}
    kb = size(dat, 1)
    for f in axes(dat, 3)
        coff = (f - 1) * kb
        for c in 1:kb, a in 1:kb
            dat[a, c, f] += _xdotRFP(Xsb, coff + a, coff + c)
        end
    end
    return dat
end

function _gramfaces_acc!(dat::Array{T,3}, Xsb::SparseMatrixCSC{T}) where {T}
    kb = size(dat, 1)
    nzv = nonzeros(Xsb)
    colptr = Xsb.colptr
    for f in axes(dat, 3)
        v1 = (f - 1) * kb + 1
        rng = Int(colptr[v1]):(Int(colptr[v1 + kb]) - 1)
        isempty(rng) && continue
        # the kb columns of the block share their row pattern (checked at
        # construction), so the reshaped nonzeros are the dense column slices
        M = reshape(view(nzv, rng), :, kb)
        mul!(view(dat, :, :, f), M', M, one(T), one(T))
    end
    return dat
end

function _gramfaces!(S::UniformBlockDiagonal{T}, w::GradientWorkspace{T}, b::Int,
    kre::Int, wx::T, wy::T, ::Val{K}) where {T,K}
    dat = fill!(S.data, zero(T))
    kb = size(dat, 1)
    # `K` is the term dimension of term `b`, which is how `S[b,b]` was sized
    kb == K || throw(DimensionMismatch("size(S.data, 1) = $kb ≠ $K = k_b"))
    for s in b:kre
        if K ≤ GRAD_STATIC_K
            _gramfaces_acc!(dat, w.X[s, b], Val(K))
        else
            _gramfaces_acc!(dat, w.X[s, b])
        end
    end
    Xkb = w.X[kre + 1, b]::Matrix{T}
    plast = size(Xkb, 1)
    @inbounds for f in axes(dat, 3)
        coloffset = (f - 1) * kb
        for c in 1:kb, a in 1:kb
            acc = zero(T)
            if !iszero(wx)
                for i in 1:(plast - 1)
                    acc += wx * Xkb[i, coloffset + a] * Xkb[i, coloffset + c]
                end
            end
            acc += wy * Xkb[plast, coloffset + a] * Xkb[plast, coloffset + c]
            dat[a, c, f] += acc
        end
    end
    return S
end

# entry (u, v) of Xrᵀ Xb for the dense-Xb block types of X, shared by the
# scalar path (`_sparseacc`) and the selected-entry path (`_selacc!`)
function _xdot(Xr::Matrix{T}, Xb::Matrix{T}, u::Integer, v::Integer) where {T}
    return dot(view(Xr, :, u), view(Xb, :, v))
end

function _xdot(Xr::Diagonal{T}, Xb::Matrix{T}, u::Integer, v::Integer) where {T}
    return Xr.diag[u] * Xb[u, v]
end

function _xdot(Xr::UniformBlockDiagonal{T}, Xb::Matrix{T}, u::Integer, v::Integer) where {T}
    dat = Xr.data
    kr = size(dat, 1)
    g, ul = divrem(Int(u) - 1, kr)
    roff = g * kr
    acc = zero(T)
    @inbounds for i in 1:kr
        acc += dat[i, ul + 1, g + 1] * Xb[roff + i, v]
    end
    return acc
end

function _xdot(Xr::TriangularRFP{T}, Xb::Matrix{T}, u::Integer, v::Integer) where {T}
    tv, uv, m1, m2 = _rfpviews(Xr)
    n = size(Xr, 1)
    ui = Int(u)
    if ui ≤ m1
        return dot(view(tv, ui:n, ui), view(Xb, ui:n, v))
    else
        ul = ui - m1
        return dot(view(uv, ul, ul:m2), view(Xb, ui:n, v))
    end
end

# entry (a, b) of X'X for an RFP-stored lower-triangular X; only rows ≥ max(a, b)
# contribute, which selects the storage regions of the two columns
function _xdotRFP(X::TriangularRFP{T}, a::Integer, b::Integer) where {T}
    tv, uv, m1, m2 = _rfpviews(X)
    n = size(X, 1)
    lo, hi = minmax(Int(a), Int(b))
    if hi ≤ m1
        return dot(view(tv, hi:n, lo), view(tv, hi:n, hi))
    elseif lo > m1
        ll = lo - m1
        hl = hi - m1
        return dot(view(uv, ll, hl:m2), view(uv, hl, hl:m2))
    else
        hl = hi - m1
        return dot(view(tv, hi:n, lo), view(uv, hl, hl:m2))
    end
end

# entry (u, v) of Xkrᵀ W Xkb for the [Xy] block row, with weight wx on the
# first p rows and wy on the last
function _xydot(Xkr::Matrix{T}, Xkb::Matrix{T}, u::Integer, v::Integer,
    wx::T, wy::T) where {T}
    plast = size(Xkr, 1)
    s = wy * Xkr[plast, u] * Xkb[plast, v]
    if !iszero(wx)
        @inbounds for i in 1:(plast - 1)
            s += wx * Xkr[i, u] * Xkb[i, v]
        end
    end
    return s
end

# Σ over the nonzeros (u, v) of A of A[u,v] * (Xrᵀ Xb)[u,v] for one block-row pair of X.
# This method is a function barrier: the X blocks are stored with an abstract element
# type and the entry loops must run with concretely typed arrays.
function _sparseacc(A::SparseMatrixCSC{T},
    Xr::Union{Diagonal{T},Matrix{T},TriangularRFP{T}},
    Xb::Matrix{T}) where {T}
    rv = rowvals(A)
    nz = nonzeros(A)
    acc = zero(T)
    @inbounds for v in axes(A, 2)
        for idx in nzrange(A, v)
            acc += nz[idx] * _xdot(Xr, Xb, rv[idx], v)
        end
    end
    return acc
end

# ditto for the [Xy] block row
function _sparseaccxy(A::SparseMatrixCSC{T}, Xkr::Matrix{T}, Xkb::Matrix{T},
    wx::T, wy::T) where {T}
    rv = rowvals(A)
    nz = nonzeros(A)
    acc = zero(T)
    @inbounds for v in axes(A, 2)
        for idx in nzrange(A, v)
            acc += nz[idx] * _xydot(Xkr, Xkb, rv[idx], v, wx, wy)
        end
    end
    return acc
end

#####
##### selected entries of S on the pattern of a sparse A block (any term dimensions)
#####

# accumulate Sp[u,v] += (Xsrᵀ Xsb)[u,v] over the nonzeros (u,v) of Sp for the block
# types that occur in X; like `_sparseacc` these are function barriers
function _selacc!(Sp::SparseMatrixCSC{T},
    Xr::Union{Diagonal{T},UniformBlockDiagonal{T},Matrix{T},TriangularRFP{T}},
    Xb::Matrix{T}) where {T}
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    @inbounds for v in axes(Sp, 2)
        for idx in nzrange(Sp, v)
            nz[idx] += _xdot(Xr, Xb, rv[idx], v)
        end
    end
    return Sp
end

function _selacc!(Sp::SparseMatrixCSC{T}, Xr::Diagonal{T}, Xb::SparseMatrixCSC{T}) where {T}
    d = Xr.diag
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    Brv = rowvals(Xb)
    Bnz = nonzeros(Xb)
    @inbounds for v in axes(Sp, 2)
        brng = nzrange(Xb, v)
        bi = Int(first(brng))
        for idx in nzrange(Sp, v)
            u = rv[idx]
            while bi ≤ last(brng) && Brv[bi] < u
                bi += 1
            end
            bi ≤ last(brng) || break
            if Brv[bi] == u
                nz[idx] += d[u] * Bnz[bi]
            end
        end
    end
    return Sp
end

function _selacc!(
    Sp::SparseMatrixCSC{T}, Xr::UniformBlockDiagonal{T}, Xb::SparseMatrixCSC{T}
) where {T}
    dat = Xr.data
    kr = size(dat, 1)
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    Brv = rowvals(Xb)
    Bnz = nonzeros(Xb)
    @inbounds for v in axes(Sp, 2)
        brng = nzrange(Xb, v)
        bi = Int(first(brng))
        for idx in nzrange(Sp, v)
            g, ul = divrem(Int(rv[idx]) - 1, kr)
            rowstart = g * kr + 1
            while bi ≤ last(brng) && Brv[bi] < rowstart
                bi += 1
            end
            # Xb is block-aligned: a face either contributes a complete kr-run or
            # nothing at all to this column
            if bi ≤ last(brng) && Brv[bi] == rowstart
                acc = zero(T)
                for i in 1:kr
                    acc += dat[i, ul + 1, g + 1] * Bnz[bi + i - 1]
                end
                nz[idx] += acc
            end
        end
    end
    return Sp
end

function _selacc!(Sp::SparseMatrixCSC{T}, Xr::Matrix{T}, Xb::SparseMatrixCSC{T}) where {T}
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    Brv = rowvals(Xb)
    Bnz = nonzeros(Xb)
    @inbounds for v in axes(Sp, 2)
        brng = nzrange(Xb, v)
        isempty(brng) && continue
        for idx in nzrange(Sp, v)
            u = rv[idx]
            acc = zero(T)
            for bi in brng
                acc += Xr[Brv[bi], u] * Bnz[bi]
            end
            nz[idx] += acc
        end
    end
    return Sp
end

function _selacc!(Sp::SparseMatrixCSC{T}, Xr::SparseMatrixCSC{T}, Xb::Matrix{T}) where {T}
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    Rrv = rowvals(Xr)
    Rnz = nonzeros(Xr)
    @inbounds for v in axes(Sp, 2)
        for idx in nzrange(Sp, v)
            acc = zero(T)
            for ri in nzrange(Xr, rv[idx])
                acc += Rnz[ri] * Xb[Rrv[ri], v]
            end
            nz[idx] += acc
        end
    end
    return Sp
end

function _selacc!(
    Sp::SparseMatrixCSC{T}, Xr::SparseMatrixCSC{T}, Xb::SparseMatrixCSC{T}
) where {T}
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    Rrv = rowvals(Xr)
    Rnz = nonzeros(Xr)
    Brv = rowvals(Xb)
    Bnz = nonzeros(Xb)
    @inbounds for v in axes(Sp, 2)
        brng = nzrange(Xb, v)
        isempty(brng) && continue
        for idx in nzrange(Sp, v)
            rrng = nzrange(Xr, rv[idx])
            acc = zero(T)
            ri = Int(first(rrng))
            bi = Int(first(brng))
            while ri ≤ last(rrng) && bi ≤ last(brng)
                rw = Rrv[ri]
                bw = Brv[bi]
                if rw == bw
                    acc += Rnz[ri] * Bnz[bi]
                    ri += 1
                    bi += 1
                elseif rw < bw
                    ri += 1
                else
                    bi += 1
                end
            end
            nz[idx] += acc
        end
    end
    return Sp
end

# the weighted [Xy]-block-row correction on the pattern of Sp
function _selaccxy!(Sp::SparseMatrixCSC{T}, Xkr::Matrix{T}, Xkb::Matrix{T},
    wx::T, wy::T) where {T}
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    @inbounds for v in axes(Sp, 2)
        for idx in nzrange(Sp, v)
            nz[idx] += _xydot(Xkr, Xkb, rv[idx], v, wx, wy)
        end
    end
    return Sp
end

# contract the selected entries of S against the nonzero k_r × k_b blocks of A:
#   G_b += (Λᵣᵀ A_blk)ᵀ S_blk = A_blkᵀ (Λᵣ S_blk),   G_r += (A_blk Λ_b) S_blkᵀ
#
# `ReMat`s carry their term dimension as a type parameter, so dispatching on both makes
# `Kr` and `Kb` compile-time constants and the per-block arithmetic can be unrolled.  The
# blocks are at most 4×4, far too small to amortize four `mul!` calls apiece.
function _selcontract!(Gb::Matrix{T}, Gr::Matrix{T}, A::SparseMatrixCSC{T},
    Sp::SparseMatrixCSC{T}, rtr::ReMat{T,Kr}, rtb::ReMat{T,Kb}) where {T,Kr,Kb}
    if Kr ≤ GRAD_STATIC_K && Kb ≤ GRAD_STATIC_K
        _selcontract_static!(
            Gb, Gr, A, Sp, SMatrix{Kr,Kr,T}(rtr.λ), SMatrix{Kb,Kb,T}(rtb.λ)
        )
    else
        _selcontract_generic!(Gb, Gr, A, Sp, rtr, rtb)
    end
    return nothing
end

# the Kr × Kb block of `nz` whose column bases are `base` and whose rows start at `off`
@inline function _loadblock(
    nz::Vector{T}, base::NTuple{Kb,Int}, off::Int, ::Val{Kr}
) where {T,Kb,Kr}
    return SMatrix{Kr,Kb,T}(
        ntuple(Val(Kr * Kb)) do l
            j, i = divrem(l - 1, Kr)
            return @inbounds nz[base[j + 1] + off + i + 1]
        end,
    )
end

function _selcontract_static!(Gb::Matrix{T}, Gr::Matrix{T}, A::SparseMatrixCSC{T},
    Sp::SparseMatrixCSC{T}, λr::SMatrix{Kr,Kr,T}, λb::SMatrix{Kb,Kb,T}) where {T,Kr,Kb}
    Anz = nonzeros(A)
    Snz = nonzeros(Sp)
    colptr = A.colptr
    gb = zero(SMatrix{Kb,Kb,T})
    gr = zero(SMatrix{Kr,Kr,T})
    @inbounds for jblk in 1:(size(A, 2) ÷ Kb)
        v1 = (jblk - 1) * Kb + 1
        # `_blockaligned` guarantees the Kb columns of this block share a row pattern, so
        # one running base per column suffices and the block count comes from the first
        base = ntuple(j -> Int(colptr[v1 + j - 1]) - 1, Val(Kb))
        nnzcol = Int(colptr[v1 + 1]) - Int(colptr[v1])
        for off in 0:Kr:(nnzcol - 1)
            Ablk = _loadblock(Anz, base, off, Val(Kr))
            Sblk = _loadblock(Snz, base, off, Val(Kr))
            gb += Ablk' * (λr * Sblk)
            gr += (Ablk * λb) * Sblk'
        end
    end
    _addstatic!(Gb, gb)
    _addstatic!(Gr, gr)
    return nothing
end

# fallback for term dimensions past `GRAD_STATIC_K`
function _selcontract_generic!(Gb::Matrix{T}, Gr::Matrix{T}, A::SparseMatrixCSC{T},
    Sp::SparseMatrixCSC{T}, rtr::ReMat{T}, rtb::ReMat{T}) where {T}
    kr = _kdim(rtr)
    kb = _kdim(rtb)
    λr = rtr.λ
    λb = rtb.λ
    Anz = nonzeros(A)
    Snz = nonzeros(Sp)
    Ablk = Matrix{T}(undef, kr, kb)
    Sblk = Matrix{T}(undef, kr, kb)
    t = Matrix{T}(undef, kr, kb)
    @inbounds for jblk in 1:(size(A, 2) ÷ kb)
        v1 = (jblk - 1) * kb + 1
        nnzcol = length(nzrange(A, v1))
        for off in 0:kr:(nnzcol - 1)
            for j in 1:kb
                rngj = nzrange(A, v1 + j - 1)
                for i in 1:kr
                    idx = rngj[off + i]
                    Ablk[i, j] = Anz[idx]
                    Sblk[i, j] = Snz[idx]
                end
            end
            mul!(t, λr, Sblk)
            mul!(Gb, Ablk', t, one(T), one(T))
            mul!(t, Ablk, λb)
            mul!(Gr, t, Sblk', one(T), one(T))
        end
    end
    return nothing
end

# off-diagonal pair (r, b) with sparse A[r,b] between terms of any dimension: the
# entries of S on the sparsity pattern of A are accumulated into the sparse buffer
# S[r,b] (sharing A's pattern) and contracted blockwise against A
function _selectedpair!(w::GradientWorkspace{T}, m::LinearMixedModel{T}, r::Int, b::Int,
    wx::T, wy::T) where {T}
    (; A, reterms) = m
    kre = length(reterms)
    Sp = w.S[r, b]::SparseMatrixCSC{T}
    fill!(nonzeros(Sp), zero(T))
    for s in r:kre
        _selacc!(Sp, w.X[s, r], w.X[s, b])
    end
    _selaccxy!(Sp, w.X[kre + 1, r]::Matrix{T}, w.X[kre + 1, b]::Matrix{T}, wx, wy)
    _selcontract!(w.G[b], w.G[r], _cscmat(A[block(r, b)]), Sp, reterms[r], reterms[b])
    return w
end

#####
##### contraction of A blocks against S blocks into the per-term accumulators G
#####

# accumulate G += Σ_faces C[:, face]ᵀ S[:, face] where the faces are the
# kb-column groups of the term-b block column
function _facecontract!(
    G::Matrix{T}, C::Matrix{T}, S::Matrix{T}, rtb::ReMat{T,K}
) where {T,K}
    q = size(C, 1)
    (K ≤ GRAD_STATIC_K && q ≤ GRAD_STATIC_ROWS) || return _facecontract!(G, C, S)
    g = zero(SMatrix{K,K,T})
    @inbounds for f in 1:(size(C, 2) ÷ K)
        coff = (f - 1) * K
        for i in 1:q
            g += _loadrow(C, i, coff, Val(K)) * _loadrow(S, i, coff, Val(K))'
        end
    end
    return _addstatic!(G, g)
end

function _facecontract!(G::Matrix{T}, C::Matrix{T}, S::Matrix{T}) where {T}
    kb = size(G, 1)
    for f in 1:(size(C, 2) ÷ kb)
        cols = ((f - 1) * kb + 1):(f * kb)
        mul!(G, view(C, :, cols)', view(S, :, cols), one(T), one(T))
    end
    return G
end

# accumulate G += Σ_faces C[face rows, :] S[face rows, :]ᵀ where the faces are the
# kr-row groups of the term-r block row
function _facecontract_rows!(
    G::Matrix{T}, C::Matrix{T}, S::Matrix{T}, rtr::ReMat{T,K}
) where {T,K}
    K ≤ GRAD_STATIC_K || return _facecontract_rows!(G, C, S)
    g = zero(SMatrix{K,K,T})
    @inbounds for f in 1:(size(C, 1) ÷ K)
        roff = (f - 1) * K
        for j in axes(C, 2)
            c = SVector{K,T}(ntuple(l -> C[roff + l, j], Val(K)))
            s = SVector{K,T}(ntuple(l -> S[roff + l, j], Val(K)))
            g += c * s'
        end
    end
    return _addstatic!(G, g)
end

function _facecontract_rows!(G::Matrix{T}, C::Matrix{T}, S::Matrix{T}) where {T}
    kr = size(G, 1)
    for f in 1:(size(C, 1) ÷ kr)
        rows = ((f - 1) * kr + 1):(f * kr)
        mul!(G, view(C, rows, :), view(S, rows, :)', one(T), one(T))
    end
    return G
end

# diagonal pair (b, b)
function _diagpair!(w::GradientWorkspace{T}, m::LinearMixedModel{T}, b::Int,
    wx::T, wy::T) where {T}
    (; A, reterms) = m
    kre = length(reterms)
    Abb = A[kp1choose2(b)]
    G = w.G[b]
    if isa(Abb, Diagonal)
        S = _gramdiag!(w.S[b, b]::Diagonal{T}, w, b, kre, wx, wy)
        G[1, 1] += T(only(reterms[b].λ)) * dot(Abb.diag, S.diag)
    else
        # dispatching on the ReMat makes the term dimension a type parameter, which is
        # what lets the face arithmetic below and in `_gramfaces!` be statically sized
        _diagpair_faces!(G, Abb::UniformBlockDiagonal{T}, w, b, kre, wx, wy, reterms[b])
    end
    return w
end

function _diagpair_faces!(G::Matrix{T}, Abb::UniformBlockDiagonal{T},
    w::GradientWorkspace{T}, b::Int, kre::Int, wx::T, wy::T,
    rtb::ReMat{T,K}) where {T,K}
    S = _gramfaces!(w.S[b, b]::UniformBlockDiagonal{T}, w, b, kre, wx, wy, Val(K))
    Sd = S.data
    Ad = Abb.data
    if K ≤ GRAD_STATIC_K
        λ = SMatrix{K,K,T}(rtb.λ)
        g = zero(SMatrix{K,K,T})
        for f in axes(Sd, 3)
            g += _loadface(Ad, f, Val(K))' * (λ * _loadface(Sd, f, Val(K)))
        end
        _addstatic!(G, g)
    else
        λ = rtb.λ
        t = Matrix{T}(undef, K, K)
        for f in axes(Sd, 3)
            mul!(t, λ, view(Sd, :, :, f))
            mul!(G, adjoint(view(Ad, :, :, f)), t, one(T), one(T))
        end
    end
    return G
end

# ⟨A, Xᵣᵣᵀ Xᵣᵦ⟩ over the nonzeros of A, evaluated a column-panel at a time.  The dense
# fill block Xᵣᵦ (and the dense inverse block Xᵣᵣ) make the s = r term of the scalar-scalar
# cross product the dominant cost; a BLAS-3 matrix product per panel replaces the many
# BLAS-1 column dot products of `_sparseacc`, which is memory-bandwidth bound.  Only a
# `q_r × GRAD_PANEL` slice of the product is materialized at a time.
function _crossacc_blas3!(Pp::Matrix{T}, A::SparseMatrixCSC{T},
    Xrr::Union{Matrix{T},TriangularRFP{T}}, Xrb::Matrix{T}) where {T}
    rv = rowvals(A)
    nz = nonzeros(A)
    qr = size(Xrr, 2)
    qb = size(Xrb, 2)
    acc = zero(T)
    coloff = 0
    while coloff < qb
        width = min(size(Pp, 2), qb - coloff)
        Pv = view(Pp, 1:qr, 1:width)
        _trmulT!(Pv, Xrr, view(Xrb, :, (coloff + 1):(coloff + width)))
        @inbounds for j in 1:width
            for idx in nzrange(A, coloff + j)
                acc += nz[idx] * Pv[rv[idx], j]
            end
        end
        coloff += width
    end
    return acc
end

# as `_crossacc_blas3!`, but accumulate the entries of Xᵣᵣᵀ Xᵣᵦ on the pattern of Sp into Sp
function _selacc_blas3!(Sp::SparseMatrixCSC{T}, Pp::Matrix{T},
    Xrr::Union{Matrix{T},TriangularRFP{T}}, Xrb::Matrix{T}) where {T}
    rv = rowvals(Sp)
    nz = nonzeros(Sp)
    qr = size(Xrr, 2)
    for cols in Iterators.partition(axes(Xrb, 2), size(Pp, 2))
        Pv = view(Pp, 1:qr, 1:length(cols))
        _trmulT!(Pv, Xrr, view(Xrb, :, cols))
        @inbounds for (j, v) in enumerate(cols)
            for idx in nzrange(Sp, v)
                nz[idx] += Pv[rv[idx], j]
            end
        end
    end
    return Sp
end

# off-diagonal pair (r, b) between two scalar terms with sparse A[r,b] and dense X
# blocks: only the entries of S on the sparsity pattern of A are evaluated, the heavy
# s = r term optionally by the BLAS-3 kernel (path `:scalar3`)
function _scalarpair!(w::GradientWorkspace{T}, m::LinearMixedModel{T}, r::Int, b::Int,
    wx::T, wy::T, blas3::Bool) where {T}
    (; A, reterms) = m
    kre = length(reterms)
    X = w.X
    Arb = _cscmat(A[block(r, b)])
    Xrb = X[r, b]::Matrix{T}
    Srb = w.S[r, b]
    if isa(Srb, SparseMatrixCSC{T})     # not a placeholder, see `store_scalar`
        fill!(nonzeros(Srb), zero(T))
        if blas3
            _selacc_blas3!(Srb, w.Ppanel, X[r, r], Xrb)
        else
            _selacc!(Srb, X[r, r], Xrb)
        end
        for s in (r + 1):kre
            _selacc!(Srb, X[s, r], X[s, b])
        end
        _selaccxy!(Srb, X[kre + 1, r]::Matrix{T}, X[kre + 1, b]::Matrix{T}, wx, wy)
        acc = dot(nonzeros(Arb), nonzeros(Srb))
        w.G[b][1, 1] += T(only(reterms[r].λ)) * acc
        w.G[r][1, 1] += T(only(reterms[b].λ)) * acc
        return w
    end
    acc = if blas3
        _crossacc_blas3!(w.Ppanel, Arb, X[r, r], Xrb)
    else
        _sparseacc(Arb, X[r, r], Xrb)
    end
    for s in (r + 1):kre
        acc += _sparseacc(Arb, X[s, r], X[s, b]::Matrix{T})
    end
    acc += _sparseaccxy(Arb, X[kre + 1, r]::Matrix{T}, X[kre + 1, b]::Matrix{T}, wx, wy)
    w.G[b][1, 1] += T(only(reterms[r].λ)) * acc
    w.G[r][1, 1] += T(only(reterms[b].λ)) * acc
    return w
end

# off-diagonal pair (r, b), r > b, dense path: contract against C1 = Λᵣᵀ A[r,b]
# (for G_b) and C2 = A[r,b] Λ_b (for G_r)
function _densepair!(w::GradientWorkspace{T}, m::LinearMixedModel{T}, r::Int, b::Int,
    wx::T, wy::T) where {T}
    (; A, reterms) = m
    kre = length(reterms)
    Arb = _densemat(A[block(r, b)])
    S = _gram!(w.S[r, b]::Matrix{T}, w, r, b, kre, wx, wy)
    C1 = copyto!(w.C1[r, b]::Matrix{T}, Arb)
    lmulΛ!(reterms[r]', C1)
    _facecontract!(w.G[b], C1, S, reterms[b])
    C2 = copyto!(w.C2[r, b]::Matrix{T}, Arb)
    rmulΛ!(C2, reterms[b])
    _facecontract_rows!(w.G[r], C2, S, reterms[r])
    return w
end

# the [Xy] block row (r = k + 1): no Λ factor
function _xypair!(w::GradientWorkspace{T}, m::LinearMixedModel{T}, b::Int,
    wx::T, wy::T) where {T}
    kre = length(m.reterms)
    nb = kre + 1
    Akb = m.A[block(nb, b)]::Matrix{T}
    S = _gram!(w.S[nb, b]::Matrix{T}, w, nb, b, kre, wx, wy)
    return _facecontract!(w.G[b], Akb, S, m.reterms[b])
end

# Overwrite the accumulators `w.G` so that `2 * w.G[b][i, j]` is the derivative with respect
# to λ_b[i, j] of 2 Σⱼ wⱼ log Lⱼⱼ, where the weights wⱼ are 1 on the random-effects rows, `wx`
# on the fixed-effects rows and `wy` on the last row.  With `wx = wy = 0` this is the
# derivative of `logdet(m)` for ML, i.e. of log|Λ'Z'WZΛ + I|.
function _accumgradient!(
    w::GradientWorkspace{T}, m::LinearMixedModel{T}, wx::T, wy::T
) where {T}
    (; reterms) = m
    kre = length(reterms)
    _invL!(w, m)
    for G in w.G
        fill!(G, zero(T))
    end
    for b in 1:kre
        _diagpair!(w, m, b, wx, wy)
        for r in (b + 1):kre
            path = w.path[r, b]
            if path === :selected
                _selectedpair!(w, m, r, b, wx, wy)
            elseif path === :scalar || path === :scalar3
                _scalarpair!(w, m, r, b, wx, wy, path === :scalar3)
            else
                _densepair!(w, m, r, b, wx, wy)
            end
        end
        _xypair!(w, m, b, wx, wy)
    end
    return w
end

"""
    objective_gradient!(g::AbstractVector{T}, m::LinearMixedModel{T})
    objective_gradient!(g::AbstractVector{T}, m::LinearMixedModel{T}, θ::AbstractVector{T})

Overwrite `g` with the gradient of the [`objective`](@ref) (negative twice the profiled
log-likelihood, or the REML criterion when `m.optsum.REML` is set) with respect to the
covariance parameters θ, and return the value of the objective.

The three-argument method installs `θ` via [`setθ!`](@ref) and [`updateL!`](@ref) first;
the two-argument method evaluates at the current parameter values of `m` (which must have
an up-to-date `L`, e.g. from a previous call to `updateL!`).

The gradient is evaluated analytically from the blocked Cholesky factor: the objective is
an affine function of the logarithms of the diagonal elements of `L` and a single blocked
computation of `L⁻¹` provides all components of the gradient (see Murray 2016,
arXiv:1602.07527, and Bates et al. 2025, arXiv:2505.11674).  This is much faster and less
allocation-heavy than automatic differentiation via the `ForwardDiff` extension,
especially for models with many covariance parameters.  The blocks of `L⁻¹` mirror the
block-diagonal and sparse (nested-grouping) structure of `L`, so the workspace storage is
of the same order as `L` itself; models with two large *crossed* (non-nested) grouping
factors store dense off-diagonal blocks, for which the storage can be substantial.
"""
function objective_gradient!(g::AbstractVector{T}, m::LinearMixedModel{T}) where {T}
    return objective_gradient!(GradientWorkspace(m), g, m)
end

function objective_gradient!(g::AbstractVector{T}, m::LinearMixedModel{T},
    θ::AbstractVector{T}) where {T}
    return objective_gradient!(g, updateL!(setθ!(m, θ)))
end

function objective_gradient!(w::GradientWorkspace{T}, g::AbstractVector{T},
    m::LinearMixedModel{T}, θ::AbstractVector{T}) where {T}
    return objective_gradient!(w, g, updateL!(setθ!(m, θ)))
end

function objective_gradient!(w::GradientWorkspace{T}, g::AbstractVector{T},
    m::LinearMixedModel{T}) where {T}
    (; parmap, optsum) = m
    if length(g) ≠ length(parmap)
        throw(DimensionMismatch("length(g) = $(length(g)) should be $(length(parmap))"))
    end
    _accumgradient!(w, m, optsum.REML ? one(T) : zero(T), _yweight(m))
    for (p, (b, i, j)) in enumerate(parmap)
        g[p] = 2 * w.G[b][i, j]
    end
    return objective(m)
end
# in-place blocked solve of a UniformBlockDiagonal lower-triangular system with a
# dense right-hand side, used by `_ldivL!`
function LinearAlgebra.ldiv!(
    A::LowerTriangular{T,UniformBlockDiagonal{T}},
    B::Matrix{T},
) where {T}
    if size(A, 2) ≠ size(B, 1)
        throw(DimensionMismatch("size(A,2) = $(size(A,2)) ≠ $(size(B,1)) = size(B,1)"))
    end
    A_dat = A.data.data
    axis1 = axes(A_dat, 1)
    offset = 0
    for k in axes(A_dat, 3)
        ldiv!(LowerTriangular(view(A_dat, :, :, k)), view(B, offset .+ axis1, :))
        offset += length(axis1)
    end
    return B
end
