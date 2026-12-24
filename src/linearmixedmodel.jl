"""
    LinearMixedModel

Linear mixed-effects model representation

## Fields

* `formula`: the formula for the model
* `reterms`: a `Vector{AbstractReMat{T}}` of random-effects terms.
* `Xymat`: horizontal concatenation of the full-rank fixed-effects model matrix `X` and response `y` as an `FeMat{T}`
* `feterm`: the fixed-effects model matrix as an `FeTerm{T}`. For full-rank models, `feterm`'s internal `fullrankx` field is a view into the first `p` columns of `Xymat.xy`, so both share the same backing allocation.
* `sqrtwts`: vector of square roots of the case weights.  Can be empty.
* `parmap` : Vector{NTuple{3,Int}} of (block, row, column) mapping of θ to λ
* `dims` : NamedTuple{(:n, :p, :nretrms),NTuple{3,Int}} of dimensions.  `p` is the rank of `X`, which may be smaller than `size(X, 2)`.
* `A`: a `Vector{AbstractMatrix}` containing the row-major packed lower triangle of `hcat(Z,X,y)'hcat(Z,X,y)`
* `L`: the blocked lower Cholesky factor of `Λ'AΛ+I` in the same Vector representation as `A`
* `optsum`: an [`OptSummary`](@ref) object
* `Anzidx`: a `Vector{Vector{Int32}}` with one element per block of `A`, used internally to update `A` without allocating. This field is internal and may change without being considered a breaking change; see the extended help for details.

## Properties

* `θ` or `theta`: the covariance parameter vector used to form λ
* `β` or `beta`: the fixed-effects coefficient vector
* `λ` or `lambda`: a vector of lower triangular matrices repeated on the diagonal blocks of `Λ`
* `σ` or `sigma`: current value of the standard deviation of the per-observation noise
* `b`: random effects on the original scale, as a vector of matrices
* `u`: random effects on the orthogonal scale, as a vector of matrices
* `X`: the fixed-effects model matrix
* `y`: the response vector

## Named Arguments

The `LinearMixedModel(f, tbl; ...)` constructor (and `fit(LinearMixedModel, f, tbl; ...)`)
accept the following keyword arguments:

* `contrasts`: a `Dict` mapping column names to contrast codings, passed to schema application.
* `weights`: a vector of prior case weights; defaults to equal weights.
* `σ`: a fixed value for the residual standard deviation, or `nothing` (the default) to estimate it.
* `amalgamate`: whether to combine random-effects terms that share a grouping factor into a
  single term (default `true`).
* `RFPthreshold`: the column-count threshold above which a diagonal block of `L` that incurs
  fill-in (from non-nested crossed grouping factors) is stored in Rectangular Full Packed form
  (`TriangularRFP`) rather than as a dense `LowerTriangular` (default `1000`). RFP roughly halves
  the storage of such a block, but slows computation slightly (i.e. trades speed for memory); it does not change the fitted model.
* `densethreshold`: the proportion of nonzeros above which an off-diagonal block of `A` and
  `L` is stored densely rather than as a sparse matrix (default `0.25`). Lower values store more
  blocks densely, higher values keep more blocks sparse. This affects only speed and memory use,
  not the fitted model; the best value depends on the sizes of the blocks and the number of BLAS
  threads. Diagonal blocks of `L` that incur fill-in, and the blocks below them, are always dense.
* `sortlevels`: whether to reorder the levels of each grouping factor (other than the leading one)
  by descending number of occurrences (default `true`). This concentrates the sparse rank-update
  of a filled-in diagonal block in a compact region of storage, improving memory locality. This is most
  helpful for large blocks that do not fit in cache and for `TriangularRFP` blocks. It leaves the
  objective and estimates unchanged; only the internal level order (and hence the order of, e.g.,
  `raneftables` rows) differs.

# Extended help

For a sparse block of `A` between two random-effects terms, `Anzidx` holds the position in
the nonzeros of the block for each observation and each column of the second term's block
for that observation's level (see `MixedModels._nzindex`), which [`updateA!`](@ref) uses to
update the block without allocating. It is empty for all other blocks.
"""
struct LinearMixedModel{T<:AbstractFloat} <: MixedModel{T}
    formula::FormulaTerm
    reterms::Vector{<:AbstractReMat{T}}
    Xymat::FeMat{T}
    feterm::FeTerm{T}
    sqrtwts::Vector{T}
    parmap::Vector{NTuple{3,Int}}
    dims::NamedTuple{(:n, :p, :nretrms),NTuple{3,Int}}
    A::Vector{<:AbstractMatrix{T}}            # cross-product blocks
    L::Vector{<:AbstractMatrix{T}}
    optsum::OptSummary{T}
    Anzidx::Vector{Vector{Int32}}             # positions of observations in sparse blocks of A
end

function LinearMixedModel(
    formula::FormulaTerm,
    reterms::Vector{<:AbstractReMat{T}},
    Xymat::FeMat{T},
    feterm::FeTerm{T},
    sqrtwts::Vector{T},
    parmap::Vector{NTuple{3,Int}},
    dims::NamedTuple{(:n, :p, :nretrms),NTuple{3,Int}},
    A::Vector{<:AbstractMatrix{T}},
    L::Vector{<:AbstractMatrix{T}},
    optsum::OptSummary{T},
) where {T}
    return LinearMixedModel(
        formula, reterms, Xymat, feterm, sqrtwts, parmap, dims, A, L, optsum,
        _Anzidx(reterms, A),
    )
end

"""
    _Anzidx(reterms, A)

Return the `Anzidx` field of a `LinearMixedModel` with random-effects terms `reterms`
and cross-product blocks `A`: for each sparse block between two random-effects terms, the
positions computed by [`_nzindex`](@ref), and an empty vector for all other blocks.
"""
function _Anzidx(reterms::AbstractVector{<:AbstractReMat{T}}, A::AbstractVector) where {T}
    Anzidx = [Int32[] for _ in A]
    ind = 1
    for (i, trmi) in enumerate(reterms)
        for j in 1:i
            blk = A[ind]
            trmj = reterms[j]
            if j < i && blk isa SparseMatrixCSC && trmi isa ReMat{T} && trmj isa ReMat{T} &&
                nnz(blk) ≤ typemax(Int32)
                Anzidx[ind] = _nzindex(blk, trmi, trmj)
            end
            ind += 1
        end
    end
    return Anzidx
end

function LinearMixedModel(f::FormulaTerm, tbl; kwargs...)
    return LinearMixedModel(f::FormulaTerm, Tables.columntable(tbl); kwargs...)
end

const _MISSING_RE_ERROR = ArgumentError(
    "Formula contains no random effects; this isn't a mixed model. Perhaps you want to use GLM.jl?"
)

function LinearMixedModel(
    f::FormulaTerm, tbl::Tables.ColumnTable; contrasts=Dict{Symbol,Any}(), wts=nothing,
    weights=[],
    σ=nothing, amalgamate=true, RFPthreshold=1000, sortlevels=true, densethreshold=0.25,
)
    fvars = StatsModels.termvars(f)
    tvars = Tables.columnnames(tbl)
    fvars ⊆ tvars ||
        throw(
            ArgumentError(
                "The following formula variables are not present in the table: $(setdiff(fvars, tvars))"
            ),
        )

    if wts !== nothing
        Base.depwarn(
            "`wts` keyword argument is deprecated, use `weights` instead", :LinearMixedModel
        )
        weights = wts
    end

    # TODO: perform missing_omit() after apply_schema() when improved
    # missing support is in a StatsModels release
    tbl, _ = StatsModels.missing_omit(tbl, f)

    form = schematize(f, tbl, contrasts)
    if form.rhs isa MatrixTerm || !any(x -> isa(x, AbstractReTerm), form.rhs)
        throw(_MISSING_RE_ERROR)
    end

    y, Xs = modelcols(form, tbl)

    return LinearMixedModel(
        y, Xs, form, weights; σ, amalgamate, RFPthreshold, sortlevels, densethreshold
    )
end

"""
    LinearMixedModel(y, Xs, form, weights=[]; σ=nothing, amalgamate=true, RFPthreshold=1000, sortlevels=true, densethreshold=0.25)

Private constructor for a LinearMixedModel.

To construct a model, you only need the response (`y`), already assembled
model matrices (`Xs`), schematized formula (`form`) and weights (`wts`).
Everything else in the structure can be derived from these quantities.

!!! note
    This method is internal and experimental and so may change or disappear in
    a future release without being considered a breaking change.
"""
function LinearMixedModel(
    y::AbstractArray,
    Xs::Tuple, # can't be more specific here without stressing the compiler
    form::FormulaTerm,
    weights=[];
    σ=nothing,
    amalgamate=true,
    RFPthreshold=1000,
    sortlevels=true,
    densethreshold=0.25,
)
    T = promote_type(Float64, float(eltype(y)))  # ensure eltype of model matrices is at least Float64

    reterms, feterms = _split_re_fe_terms(Xs, form, T)
    isempty(reterms) && throw(_MISSING_RE_ERROR)
    return LinearMixedModel(
        convert(Array{T}, y), only(feterms), reterms, form, weights;
        σ, amalgamate, RFPthreshold, sortlevels, densethreshold,
    )
end

function _split_re_fe_terms(Xs::Tuple, form::FormulaTerm, ::Type{T}) where {T}
    reterms = AbstractReMat{T}[]
    feterms = FeTerm{T}[]
    for (i, x) in enumerate(Xs)
        if isa(x, AbstractReMat{T})
            push!(reterms, x)
        elseif isa(x, ReMat) # this can occur in weird situation where x is a ReMat{U}
            # avoid keeping a second copy if unweighted
            z = convert(Matrix{T}, x.z)
            wtz = x.z === x.wtz ? z : convert(Matrix{T}, x.wtz)
            S = size(z, 1)
            x = ReMat{T,S}(
                x.trm,
                x.refs,
                x.levels,
                x.cnames,
                z,
                wtz,
                convert(LowerTriangular{Float64,Matrix{Float64}}, x.λ),
                x.inds,
                convert(SparseMatrixCSC{T,Int32}, x.adjA),
                convert(Matrix{T}, x.scratch),
            )
            push!(reterms, x)
        else
            cnames = coefnames(form.rhs[i])
            push!(feterms, FeTerm(x, isa(cnames, String) ? [cnames] : collect(cnames)))
        end
    end
    return reterms, feterms
end

"""
    LinearMixedModel(y, feterm, reterms, form, weights=[]; σ=nothing, amalgamate=true, RFPthreshold=1000, sortlevels=true, densethreshold=0.25)

Private constructor for a `LinearMixedModel` given already assembled fixed and random effects.

To construct a model, you only need a vector of `FeMat`s (the fixed-effects
model matrix and response), a vector of `AbstractReMat` (the random-effects
model matrices), the formula and the weights. Everything else in the structure
can be derived from these quantities.

When `sortlevels` is `true`, [`_sortlevels!`](@ref) is applied to every non-leading term (and
to a leading term that shares its grouping factor with a later term, as can happen with
`amalgamate=false`), so that all terms for a grouping factor use one frequency-descending level
order; the stored `form` is then updated via `_syncgrouping` to keep its grouping terms in sync.
`RFPthreshold` is forwarded to `createAL` to select Rectangular Full Packed storage for
sufficiently large filled-in diagonal blocks of `L`, and `densethreshold` to select dense
storage for off-diagonal blocks with a sufficiently high proportion of nonzeros. See
[`LinearMixedModel`](@ref) for details.

!!! note
    This method is internal and experimental and so may change or disappear in
    a future release without being considered a breaking change.
"""
function LinearMixedModel(
    y::AbstractArray,
    feterm::FeTerm{T},
    reterms::AbstractVector{<:AbstractReMat{T}},
    form::FormulaTerm,
    weights=[];
    σ=nothing,
    amalgamate=true,
    RFPthreshold=1000,
    sortlevels=true,
    densethreshold=0.25,
) where {T}
    # detect and combine RE terms with the same grouping var
    if length(reterms) > 1 && amalgamate
        # okay, this looks weird, but it allows us to have the kwarg with the same name
        # as the internal function
        reterms = MixedModels.amalgamate(reterms)
    end

    sort!(reterms; by=nranef, rev=true)
    if sortlevels
        # only blocks after the first incur fill-in; the leading term's
        # diagonal block is unaffected by level order, but sort it anyway
        # when it shares its grouping factor with a later term (possible with
        # amalgamate=false) so that all terms for a factor use one level order
        tosort = Set(fname(reterms[i]) for i in 2:length(reterms))
        for rt in reterms
            fname(rt) in tosort && _sortlevels!(rt)
        end
        form = _syncgrouping(form, reterms)
    end
    Xy = FeMat(feterm, vec(y))
    # Replace feterm's fullrankx field with a view into the shared Xymat storage,
    # eliminating the duplicate allocation for the full-rank X columns.
    xview = view(Xy.xy, :, 1:(feterm.rank))
    feterm = FeTerm{T,typeof(xview)}(
        xview,
        getfield(feterm, :xrankdef),
        feterm.piv,
        feterm.rank,
        feterm.cnames,
    )
    sqrtwts = map!(sqrt, Vector{T}(undef, length(weights)), weights)
    reweight!.(reterms, Ref(sqrtwts))
    reweight!(Xy, sqrtwts)
    A, L = createAL(reterms, Xy; RFPthreshold, densethreshold)
    θ = foldl(vcat, getθ(c) for c in reterms)
    optsum = OptSummary(θ)
    optsum.sigma = isnothing(σ) ? nothing : T(σ)
    return LinearMixedModel(
        form,
        reterms,
        Xy,
        feterm,
        sqrtwts,
        mkparmap(reterms),
        (n=length(y), p=feterm.rank, nretrms=length(reterms)),
        A,
        L,
        optsum,
    )
end

function StatsAPI.fit(
    ::Type{LinearMixedModel},
    f::FormulaTerm,
    tbl;
    kwargs...,
)
    return fit(
        LinearMixedModel,
        f,
        Tables.columntable(tbl);
        kwargs...,
    )
end

function StatsAPI.fit(::Type{LinearMixedModel},
    f::FormulaTerm,
    tbl::Tables.ColumnTable;
    weights=[],
    wts=nothing,
    contrasts=Dict{Symbol,Any}(),
    σ=nothing,
    amalgamate=true,
    RFPthreshold=1000,
    sortlevels=true,
    densethreshold=0.25,
    kwargs...)
    lmod = LinearMixedModel(
        f, tbl; contrasts, weights, wts, σ, amalgamate, RFPthreshold, sortlevels,
        densethreshold,
    )
    return fit!(lmod; kwargs...)
end

"""
    lmm(args...; kwargs...)

Convenience wrapper for `fit(LinearMixedModel, args...; kwargs...)`.

See [`LinearMixedModel`](@ref) and [`fit!`](@ref) for more information.
"""
lmm(args...; kwargs...) = fit(LinearMixedModel, args...; kwargs...)

function _offseterr()
    return throw(
        ArgumentError(
            "Offsets are not supported in linear models. You can simply shift the response by the offset."
        ),
    )
end

function StatsAPI.fit(
    ::Type{MixedModel},
    f::FormulaTerm,
    tbl;
    offset=[],
    kwargs...,
)
    return if !isempty(offset)
        _offseterr()
    else
        fit(LinearMixedModel, f, tbl; kwargs...)
    end
end

function StatsAPI.fit(
    ::Type{MixedModel},
    f::FormulaTerm,
    tbl,
    d::Normal,
    l::IdentityLink;
    offset=[],
    fast=nothing,
    nAGQ=nothing,
    kwargs...,
)
    return if !isempty(offset)
        _offseterr()
    else
        if !isnothing(fast) || !isnothing(nAGQ)
            @warn "fast and nAGQ arguments are ignored when fitting a LinearMixedModel"
        end
        fit(LinearMixedModel, f, tbl; kwargs...)
    end
end

function StatsAPI.coef(m::LinearMixedModel{T}) where {T}
    return coef!(Vector{T}(undef, length(pivot(m))), m)
end

function coef!(v::AbstractVector{Tv}, m::MixedModel{T}) where {Tv,T}
    piv = pivot(m)
    return invpermute!(fixef!(v, m), piv)
end

βs(m::MixedModel) = NamedTuple{(Symbol.(coefnames(m))...,)}(coef(m))

function StatsAPI.coefnames(m::LinearMixedModel)
    Xtrm = m.feterm
    return invpermute!(copy(Xtrm.cnames), Xtrm.piv)
end

function StatsAPI.coeftable(
    m::LinearMixedModel, est::CovarianceEstimator=SimpleCovariance()
)
    co = coef(m)
    se = stderror(m, est)
    z = co ./ se
    pvalue = ccdf.(Chisq(1), abs2.(z))
    names = coefnames(m)

    return CoefTable(
        hcat(co, se, z, pvalue),
        ["Coef.", "Std. Error", "z", "Pr(>|z|)"],
        names,
        4, # pvalcol
        3, # teststatcol
    )
end

"""
    condVar(m::MixedModel)
    condVar(m::MixedModel, fname)

Return the conditional variances matrices of the random effects.

The random effects are returned by `ranef` as a vector of length `k`,
where `k` is the number of random effects terms.  The `i`th element
is a matrix of size `vᵢ × ℓᵢ`  where `vᵢ` is the size of the
vector-valued random effects for each of the `ℓᵢ` levels of the grouping
factor.  Technically those values are the modes of the conditional
distribution of the random effects given the observed data.

This function returns an array of `k` three dimensional arrays,
where the `i`th array is of size `vᵢ × vᵢ × ℓᵢ`.  These are the
diagonal blocks from the conditional variance-covariance matrix,

    s² Λ(Λ'Z'WZΛ + I)⁻¹Λ'

where `s` is `dispersion(m)` and `W` is the diagonal matrix of weights.
If `fname`, the name of a grouping factor as a `Symbol`, is given, then only the array for
the corresponding term is returned.
For models constructed with `amalgamate=false`, the second and later terms for a grouping
factor are named as in [`raneftables`](@ref), e.g. `Symbol("subj.2")`.

For a `GeneralizedLinearMixedModel`, `W` contains the working weights at the conditional
modes, and `s` is 1 for distribution families without a dispersion parameter, e.g.
`Bernoulli`, `Binomial` and `Poisson`.  The conditional distribution of the random effects
is not Gaussian in this case and the result is the covariance of its Gaussian (Laplace)
approximation at the conditional modes.

!!! note
    The conditional variances are evaluated at the parameter estimates and do not take
    the uncertainty in these estimates into account.
"""
function condVar(m::MixedModel{T}) where {T}
    return [_condVar(m, blk) for blk in eachindex(m.reterms)]
end

function condVar(m::MixedModel{T}, fname) where {T}
    blk = findfirst(isequal(fname), _unique_fnames(m))
    if isnothing(blk)
        throw(ArgumentError("fname = $fname is not the name of a grouping factor"))
    end
    return _condVar(m, blk)
end

# conditional variances for the term `m.reterms[blk]`
function _condVar(m::MixedModel{T}, blk::Integer) where {T}
    L = m.L
    k = length(m.reterms)
    λt = Array(m.λ[blk]') .* dispersion(m)
    vsz = size(λt, 2)
    ℓ = length(m.reterms[blk].levels)
    val = Array{T}(undef, (vsz, vsz, ℓ))
    nlev = max(1, _RHS_CHUNKSIZE ÷ vsz)   # number of levels whose solves are batched
    return _condVar!(val, L[kp1choose2(blk)], L, blk, k, λt, nlev)
end

# The conditional covariance of the random effects for level `b` is `X'X`, where
# `X = Lₛ⁻¹Eᵦλ'σ`, `Lₛ` is the trailing submatrix of `L` (without the fixed-effects rows)
# starting at the diagonal block of the term and `Eᵦ` selects the columns of level `b`.
# When the diagonal block, `B1`, is block diagonal, `Lₛ = [B1 0; B2 B3]` and
# `X = [B1ᵦ⁻¹λ'σ; -B3⁻¹B2ᵦB1ᵦ⁻¹λ'σ]`, so only the solves with the dense `B3` are expensive.
# These are batched over `nlev` levels at a time.
function _condVar!(
    val::Array{T,3},
    B1::Union{Diagonal{T},LowerTriangular{T,UniformBlockDiagonal{T}}},
    L,
    blk,
    nblk,
    λt,
    nlev,
) where {T}
    B2 = _denseLcol(L, blk, nblk, T)
    B3 = _denseLtri(L, blk + 1, nblk, T)
    vsz = size(λt, 1)
    ℓ = size(val, 3)
    x1 = Matrix{T}(undef, vsz, vsz)
    rhs2 = Matrix{T}(undef, size(B2, 1), vsz * min(ℓ, nlev))
    for chunk in Iterators.partition(1:ℓ, nlev)
        for (k, b) in enumerate(chunk)
            _ldivB1!(B1, copyto!(x1, λt), b)
            mul!(view(val, :, :, b), x1', x1)
            mul!(
                view(rhs2, :, (k - 1) * vsz .+ (1:vsz)),
                view(B2, :, (b - 1) * vsz .+ (1:vsz)),
                x1,
            )
        end
        ldiv!(B3, view(rhs2, :, 1:(length(chunk) * vsz)))
        for (k, b) in enumerate(chunk)
            x2 = view(rhs2, :, (k - 1) * vsz .+ (1:vsz))
            mul!(view(val, :, :, b), x2', x2, true, true)
        end
    end
    return val
end

# Fallback for any other diagonal block, `B1`, e.g. a dense one.  `D` is the dense lower
# triangle of `Lₛ`.  The right-hand sides for a level are zero above the rows for that
# level, so each batch of levels is solved with the trailing submatrix of `D` starting at
# the first level in the batch.
function _condVar!(val::Array{T,3}, B1, L, blk, nblk, λt, nlev) where {T}
    vsz = size(λt, 1)
    ℓ = size(val, 3)
    Dd = _denseLtri(L, blk, nblk, T).data
    q = size(Dd, 1)
    buf = Matrix{T}(undef, q, vsz * min(ℓ, nlev))
    for chunk in Iterators.partition(1:ℓ, nlev)
        offset = (first(chunk) - 1) * vsz
        rhs = view(buf, 1:(q - offset), 1:(length(chunk) * vsz))
        fill!(rhs, zero(T))
        for k in eachindex(chunk)
            rng = (k - 1) * vsz .+ (1:vsz)
            copyto!(view(rhs, rng, rng), λt)
        end
        ldiv!(LowerTriangular(view(Dd, (offset + 1):q, (offset + 1):q)), rhs)
        for (k, b) in enumerate(chunk)
            x = view(rhs, :, (k - 1) * vsz .+ (1:vsz))
            mul!(view(val, :, :, b), x', x)
        end
    end
    return val
end

function _cvtbl(arr::Array{T,3}, trm) where {T}
    return merge(
        NamedTuple{(fname(trm),)}((trm.levels,)),
        columntable([
            NamedTuple{(:σ, :ρ)}(sdcorr(view(arr, :, :, i))) for i in axes(arr, 3)
        ]),
    )
end

"""
    condVartables(m::MixedModel)

Return the conditional covariance matrices of the random effects as a `NamedTuple` of columntables
"""
function condVartables(m::MixedModel{T}) where {T}
    return NamedTuple{_unique_fnames(m)}((map(_cvtbl, condVar(m), m.reterms)...,))
end

"""
    confint(m::MixedModel; level::Real=0.95)

Compute Wald confidence intervals with confidence level `level` (by default 95%)

!!! note
    The API guarantee is for a Tables.jl compatible table. The exact return type is an
    implementation detail and may change in a future minor release without being considered
    breaking.

"""
function StatsBase.confint(m::MixedModel{T}; level=0.95) where {T}
    cutoff = sqrt.(quantile(Chisq(1), level))
    β, std = coef(m), stderror(m)
    return DictTable(;
        coef=coefnames(m),
        lower=β .- cutoff .* std,
        upper=β .+ cutoff .* std,
    )
end

function _pushALblock!(A, L, blk)
    push!(L, blk)
    return push!(A, deepcopy(isa(blk, BlockedSparse) ? blk.cscmat : blk))
end

function createAL(
    reterms::Vector{<:AbstractReMat{T}},
    Xy::FeMat{T};
    RFPthreshold::Int=1000,
    densethreshold::Real=0.25,
) where {T}
    0 ≤ densethreshold ≤ 1 || throw(
        ArgumentError("densethreshold must be in [0, 1], got $densethreshold")
    )
    k = length(reterms)
    vlen = kp1choose2(k + 1)
    A = sizehint!(AbstractMatrix{T}[], vlen)
    L = sizehint!(AbstractMatrix{T}[], vlen)
    for i in eachindex(reterms)
        for j in 1:i
            blk = _crossprod(reterms[i], reterms[j], densethreshold)
            _pushALblock!(A, L, densify(blk, densethreshold))
        end
    end
    for j in eachindex(reterms)     # can't fold this into the previous loop b/c block order
        _pushALblock!(A, L, densify(Xy' * reterms[j], densethreshold))
    end
    _pushALblock!(A, L, densify(Xy'Xy))
    for i in 2:k                    # check for fill-in due to non-nested grouping factors
        ci = reterms[i]
        for j in 1:(i - 1)
            cj = reterms[j]
            if !isnested(cj, ci)
                ind = kp1choose2(i) # location of i'th diagonal block
                Li = collect(L[ind])
                L[ind] = if size(Li, 2) > RFPthreshold
                    TriangularRFP(Li, :L)
                else
                    LowerTriangular(Li)
                end
                for l in (i + 1):k
                    ind = block(l, i)
                    L[ind] = Matrix(L[ind])
                end
                break
            end
        end
    end
    for k in axes(reterms, 1)    # patch up the UniformBlockDiagonal in L for nested factors
        diagind = kp1choose2(k)
        Ldi = L[diagind]
        if isa(Ldi, UniformBlockDiagonal)
            L[diagind] = LowerTriangular(Ldi)
        end
    end
    return identity.(A), identity.(L)  # does anyone remember what the `identity` is for?`
end

function StatsAPI.cooksdistance(model::LinearMixedModel)
    r = residuals(model)
    # Pearson residuals for weighted models, as the leverage is on the weighted scale
    isempty(model.sqrtwts) || (r .*= model.sqrtwts)
    _, p, _, _ = size(model)
    mse = dispersion(model, true)
    hii = leverage(model)
    return @. (r / (1 - hii))^2 * hii / (mse * p)
end

StatsAPI.deviance(m::LinearMixedModel) = objective(m)

GLM.dispersion(m::LinearMixedModel, sqr::Bool=false) = sqr ? varest(m) : sdest(m)

GLM.dispersion_parameter(m::LinearMixedModel) = true

"""
    feL(m::LinearMixedModel)

Return the lower Cholesky factor for the fixed-effects parameters, as an `LowerTriangular`
`p × p` matrix.
"""
function feL(m::LinearMixedModel)
    XyL = m.L[end]
    k = size(XyL, 1)
    inds = Base.OneTo(k - 1)
    return LowerTriangular(view(XyL, inds, inds))
end

"""
    fit!(m::LinearMixedModel; progress::Bool=true, REML::Bool=m.optsum.REML,
                              σ::Union{Real, Nothing}=m.optsum.sigma,
                              backend::Symbol=m.optsum.backend,
                              optimizer::Symbol=m.optsum.optimizer,
                              gradient::Symbol=m.optsum.gradient)

Optimize the objective of a `LinearMixedModel`.  When `progress` is `true` a
`ProgressMeter.ProgressUnknown` display is shown during the optimization of the
objective, if the optimization takes more than one second or so.

`backend` and `optimizer` select the optimization library and algorithm;
see [`OptSummary`](@ref). For gradient-based optimizers, `gradient` selects
the gradient source: the default `:analytic` uses [`objective_gradient!`](@ref),
while `:forwarddiff` uses forward-mode automatic differentiation and requires
that ForwardDiff.jl be loaded. Derivative-free optimizers ignore `gradient`.
"""
function StatsAPI.fit!(
    m::LinearMixedModel{T};
    progress::Bool=true,
    REML::Bool=m.optsum.REML,
    σ::Union{Real,Nothing}=m.optsum.sigma,
    backend::Symbol=m.optsum.backend,
    optimizer::Symbol=m.optsum.optimizer,
    gradient::Symbol=m.optsum.gradient,
) where {T}
    optsum = m.optsum
    # this doesn't matter for LMM, but it does for GLMM, so let's be consistent
    if optsum.feval > 0
        throw(ArgumentError("This model has already been fitted. Use refit!() instead."))
    end
    if all(==(first(m.y)), m.y)
        throw(
            ArgumentError("The response is constant and thus model fitting has failed")
        )
    end
    if gradient ∉ (:analytic, :forwarddiff)
        throw(ArgumentError("gradient must be :analytic or :forwarddiff, got $gradient"))
    end
    optsum.REML = REML
    optsum.sigma = σ
    optsum.backend = backend
    optsum.optimizer = optimizer
    optsum.gradient = gradient

    try
        # use explicit evaluation w/o calling opt to avoid confusing iteration count
        optsum.finitial = objective!(m, optsum.initial)
    catch ex
        ex isa PosDefException || rethrow()
        # give it one more try with a massive change in scaling
        @info "Initial objective evaluation failed, rescaling initial guess and trying again."
        @warn """Failure of the initial evaluation is often indicative of a model specification
                that is not well supported by the data and/or a poorly scaled model.
            """
        optsum.initial ./=
            (isempty(m.sqrtwts) ? 1.0 : maximum(m.sqrtwts)^2) *
            maximum(response(m))
        optsum.finitial = objective!(m, optsum.initial)
    end

    xmin, fmin = optimize!(m; progress)

    setθ!(m, xmin)                   # ensure that the parameters saved in m are xmin
    rectify!(m)                      # flip signs of columns of m.λ elements with negative diagonal els
    getθ!(xmin, m)                   # use the rectified values as xmin

    ## check if small non-negative parameter values can be set to zero
    xmin_ = copy(xmin)
    for (i, pm) in enumerate(m.parmap)
        if pm[2] == pm[3] && zero(T) < xmin_[i] < optsum.xtol_zero_abs
            xmin_[i] = zero(T)
        end
    end
    if xmin ≠ xmin_
        if (zeroobj = objective!(m, xmin_)) ≤ (fmin + optsum.ftol_zero_abs)
            fmin = zeroobj
            copyto!(xmin, xmin_)
            push!(optsum.fitlog, (; θ=copy(xmin), objective=fmin, status=:ok))
        end
    end

    # unlike GLMM we don't need to populate optsum.finitial here
    # because we do that during the initial guess and rescale check

    ## ensure that the parameter values saved in m are xmin
    objective!(m)(xmin)

    optsum.final = xmin
    optsum.fmin = fmin
    return m
end

"""
    fitted!(v::AbstractArray{T}, m::LinearMixedModel{T})

Overwrite `v` with the fitted values from `m`.

See also `fitted`.
"""
function _allocate_ranef_buffers(m::LinearMixedModel{T}) where {T}
    reterms = m.reterms
    return [Matrix{T}(undef, size(t.z, 1), nlevs(t)) for t in reterms]
end

_allocate_fixef_buffer(m::LinearMixedModel{T}) where {T} = Vector{T}(undef, m.feterm.rank)

function _fixef_pivoted!(β::AbstractVector{T}, m::LinearMixedModel{T}) where {T}
    return fixef!(β, m)
end

function _ranef_from_pivoted!(
    b::Vector, m::LinearMixedModel{T}, β::AbstractVector{T}; uscale::Bool=false
) where {T}
    return ranef!(b, m, β, uscale)
end

function _effects!(
    β::AbstractVector{T}, b::Vector, m::LinearMixedModel{T}; uscale::Bool=false
) where {T}
    _fixef_pivoted!(β, m)
    return _ranef_from_pivoted!(b, m, β; uscale)
end

function _fitted!(
    v::AbstractArray{T}, m::LinearMixedModel{T}, β::AbstractVector{T}, b::Vector
) where {T}
    Xtrm = m.feterm
    vv = mul!(vec(v), Xtrm.fullrankx, β)
    for (rt, bb) in zip(m.reterms, b)
        mul!(vv, rt, bb, one(T), one(T))
    end
    return v
end

function fitted!(v::AbstractArray{T}, m::LinearMixedModel{T}) where {T}
    β = _allocate_fixef_buffer(m)
    b = _allocate_ranef_buffers(m)
    _effects!(β, b, m)
    return _fitted!(v, m, β, b)
end

StatsAPI.fitted(m::LinearMixedModel{T}) where {T} = fitted!(Vector{T}(undef, nobs(m)), m)

"""
    fixef!(v::Vector{T}, m::MixedModel{T})

Overwrite `v` with the pivoted fixed-effects coefficients of model `m`

For full-rank models the length of `v` must be the rank of `X`.  For rank-deficient models
the length of `v` can be the rank of `X` or the number of columns of `X`.  In the latter
case the calculated coefficients are padded with -0.0 out to the number of columns.
"""
function fixef!(v::AbstractVector{Tv}, m::LinearMixedModel{T}) where {Tv,T}
    fill!(v, -zero(Tv))
    XyL = m.L[end]
    L = feL(m)
    k = size(XyL, 1)
    r = size(L, 1)
    for j in 1:r
        v[j] = XyL[k, j]
    end
    ldiv!(L', length(v) == r ? v : view(v, 1:r))
    return v
end

"""
    fixef(m::MixedModel)

Return the fixed-effects parameter vector estimate of `m`.

In the rank-deficient case the truncated parameter vector, of length `rank(m)` is returned.
This is unlike `coef` which always returns a vector whose length matches the number of
columns in `X`.
"""
fixef(m::LinearMixedModel{T}) where {T} = fixef!(Vector{T}(undef, m.feterm.rank), m)

"""
    fixefnames(m::MixedModel)

Return a (permuted and truncated in the rank-deficient case) vector of coefficient names.
"""
function fixefnames(m::LinearMixedModel)
    Xtrm = m.feterm
    return Xtrm.cnames[1:(Xtrm.rank)]
end

"""
    fnames(m::MixedModel)

Return the names of the grouping factors for the random-effects terms.
"""
fnames(m::MixedModel) = (fname.(m.reterms)...,)

function _unique_fnames(m::MixedModel)
    fn = fnames(m)
    ufn = unique(fn)
    length(fn) == length(ufn) && return fn
    fn = collect(fn)
    d = Dict(ufn .=> 0)
    for i in eachindex(fn)
        (d[fn[i]] += 1) == 1 && continue
        fn[i] = Symbol(string(fn[i], ".", d[fn[i]]))
    end
    return Tuple(fn)
end

"""
    getθ(m::LinearMixedModel)

Return the current covariance parameter vector.
"""
getθ(m::LinearMixedModel{T}) where {T} = getθ!(Vector{T}(undef, length(m.parmap)), m)

function getθ!(v::AbstractVector{Tv}, m::LinearMixedModel{T}) where {Tv,T}
    pmap = m.parmap
    if length(v) ≠ length(pmap)
        throw(
            DimensionMismatch(
                "length(v) = $(length(v)) ≠ length(m.parmap) = $(length(pmap))"
            ),
        )
    end
    reind = 1
    λ = first(m.reterms).λ
    for (k, tp) in enumerate(pmap)
        tp1 = first(tp)
        if reind ≠ tp1
            reind = tp1
            λ = m.reterms[tp1].λ
        end
        v[k] = λ[tp[2], tp[3]]
    end
    return v
end

function Base.getproperty(m::LinearMixedModel{T}, s::Symbol) where {T}
    if s == :θ || s == :theta
        getθ(m)
    elseif s == :β || s == :beta
        coef(m)
    elseif s == :βs || s == :betas
        βs(m)
    elseif s == :λ || s == :lambda
        getproperty.(m.reterms, :λ)
    elseif s == :σ || s == :sigma
        sdest(m)
    elseif s == :σs || s == :sigmas
        σs(m)
    elseif s == :σρs || s == :sigmarhos
        σρs(m)
    elseif s == :b
        ranef(m)
    elseif s == :objective
        objective(m)
    elseif s == :corr
        vcov(m; corr=true)
    elseif s == :vcov
        vcov(m; corr=false)
    elseif s == :PCA
        PCA(m)
    elseif s == :pvalues
        ccdf.(Chisq(1), abs2.(coef(m) ./ stderror(m)))
    elseif s == :stderror
        stderror(m)
    elseif s == :u
        ranef(m; uscale=true)
    elseif s == :X
        modelmatrix(m)
    elseif s == :y
        let xy = m.Xymat.xy
            view(xy, :, size(xy, 2))
        end
    elseif s == :rePCA
        rePCA(m)
    else
        getfield(m, s)
    end
end

"""
    _set_init!(m::LinearMixedModel, field=:initial)

Set each element of `getfield(m.optsum, field)` to 1.0 for diagonal and 0.0 for off-diagonal
"""
function _set_init!(m::LinearMixedModel, field=:initial)
    init = getfield(m.optsum, field)
    for (i, pm) in enumerate(m.parmap)
        init[i] = pm[2] == pm[3]
    end
    return m
end

StatsAPI.islinear(m::LinearMixedModel) = true

"""
    _3blockL(::LinearMixedModel)

returns L in 3-block form:
- a Diagonal or UniformBlockDiagonal block
- a dense rectangular block
- and a dense lowertriangular block
"""
function _3blockL(m::LinearMixedModel{T}) where {T}
    L = m.L
    k = length(m.reterms)
    isone(k) && return first(L), L[block(2, 1)], LowerTriangular(L[block(2, 2)])
    return first(L), _denseLcol(L, 1, k + 1, T), _denseLtri(L, 2, k + 1, T)
end

"""
    _denseLcol(L, j, last, T)

Return the blocks `L[block(i, j)]` for `i` in `(j + 1):last` stacked as a dense `Matrix{T}`.
"""
function _denseLcol(L, j, last, ::Type{T}) where {T}
    rows = sum(i -> size(L[block(i, j)], 1), (j + 1):last; init=0)
    B = Matrix{T}(undef, rows, size(L[kp1choose2(j)], 2))
    rowoffset = 0
    for i in (j + 1):last
        Lij = L[block(i, j)]
        copyto!(view(B, rowoffset .+ axes(Lij, 1), :), Lij)
        rowoffset += size(Lij, 1)
    end
    return B
end

"""
    _denseLtri(L, first, last, T)

Return the lower triangle of the blocks `L[block(i, j)]` for `first ≤ j ≤ i ≤ last` as a
dense `LowerTriangular{T,Matrix{T}}`.  The strict upper triangle is not initialized.
"""
function _denseLtri(L, first, last, ::Type{T}) where {T}
    n = sum(i -> size(L[kp1choose2(i)], 1), first:last; init=0)
    B = Matrix{T}(undef, n, n)
    rowoffset = 0
    for i in first:last
        coloffset = 0
        for j in first:i
            Lij = L[block(i, j)]
            copyto!(view(B, rowoffset .+ axes(Lij, 1), coloffset .+ axes(Lij, 2)), Lij)
            coloffset += size(Lij, 2)
        end
        rowoffset += size(L[kp1choose2(i)], 1)
    end
    return LowerTriangular(B)
end

# use dispatch to distinguish Diagonal and UniformBlockDiagonal in first(L)
_ldivB1!(B1::Diagonal{T}, rhs::AbstractVecOrMat{T}, ind) where {T} = rhs ./= B1.diag[ind]
function _ldivB1!(
    B1::LowerTriangular{T,UniformBlockDiagonal{T}},
    rhs::AbstractVecOrMat{T},
    ind,
) where {T}
    return ldiv!(LowerTriangular(view(B1.data.data, :, :, ind)), rhs)
end

# number of right-hand sides solved together in `leverage` and `condVar`
const _RHS_CHUNKSIZE = 256

"""
    leverage(::LinearMixedModel)

Return the diagonal of the hat matrix of the model.

For a linear model, the sum of the leverage values is the degrees of freedom
for the model in the sense that this sum is the dimension of the span of columns
of the model matrix.  With a bit of hand waving a similar argument could be made
for linear mixed-effects models. The hat matrix is of the form ``[ZΛ X][L L']⁻¹[ZΛ X]'``.
"""
function StatsAPI.leverage(m::LinearMixedModel{T}) where {T}
    # To obtain the diagonal elements solve L⁻¹[ZΛ X]'eⱼ
    # where eⱼ is the j'th basis vector in Rⁿ and evaluate the squared length of the solution.
    # The fact that the [1,1] block of L is always UniformBlockDiagonal
    # or Diagonal makes it easy to obtain the first chunk of the solution.
    # The solves against the dense B3 block dominate the cost, so the right-hand sides for
    # `_RHS_CHUNKSIZE` observations are collected as columns of a matrix and solved
    # together (BLAS-3 trsm instead of one BLAS-2 trsv per observation).
    B1, B2, B3 = _3blockL(m)
    reterms = m.reterms
    re1 = first(reterms)
    re1z = re1.wtz
    r1sz = size(re1z, 1)
    re1λ = re1.λ
    re1refs = re1.refs
    Xy = m.Xymat
    value = similar(m.y)
    rhs1 = zeros(T, r1sz)   # for the first block only the nonzeros are stored
    nrhs2 = size(B2, 1)
    rhs2 = Matrix{T}(undef, nrhs2, min(length(value), _RHS_CHUNKSIZE))
    xrows = (nrhs2 - size(Xy, 2)) .+ Base.OneTo(size(Xy, 2))
    for chunk in Iterators.partition(eachindex(value), size(rhs2, 2))
        fill!(rhs2, zero(T))
        for (k, i) in enumerate(chunk)
            re1ind = re1refs[i]
            _ldivB1!(B1, mul!(rhs1, adjoint(re1λ), view(re1z, :, i)), re1ind)
            value[i] = sum(abs2, rhs1)
            off = (re1ind - 1) * r1sz
            col = view(rhs2, :, k)
            rhsoffset = 0
            for j in 2:length(reterms)
                trm = reterms[j]
                z = trm.wtz
                stride = size(z, 1)
                mul!(
                    view(
                        col,
                        muladd((trm.refs[i] - 1), stride, rhsoffset) .+ Base.OneTo(stride),
                    ),
                    adjoint(trm.λ),
                    view(z, :, i),
                )
                rhsoffset += length(trm.levels) * stride
            end
            mul!(col, view(B2, :, off .+ Base.OneTo(r1sz)), rhs1, one(T), -one(T))
        end
        # the fixed-effects rows of the right-hand sides, copied as one block
        rhs2chunk = view(rhs2, :, Base.OneTo(length(chunk)))
        view(rhs2chunk, xrows, :) .-= transpose(view(Xy.wtxy, chunk, :))
        ldiv!(B3, rhs2chunk)
        for (k, i) in enumerate(chunk)
            # the last row corresponds to the response and is excluded
            value[i] += sum(abs2, view(rhs2, Base.OneTo(nrhs2 - 1), k))
        end
    end
    return value
end

function StatsAPI.loglikelihood(m::LinearMixedModel)
    if m.optsum.REML
        throw(ArgumentError("loglikelihood not available for models fit by REML"))
    end
    return -objective(m) / 2
end

"""
    lowerbd(m::LinearMixedModel)

Return the vector of _canonical_ lower bounds on the parameters, `θ`.

Note that this method does not distinguish between constrained optimization and
unconstrained optimization with post-fit canonicalization.
"""
function lowerbd(m::LinearMixedModel{T}) where {T}
    return [(pm[2] == pm[3]) ? zero(T) : T(-Inf) for pm in m.parmap]
end

function mkparmap(reterms::Vector{<:AbstractReMat{T}}) where {T}
    parmap = NTuple{3,Int}[]
    for (k, trm) in enumerate(reterms)
        n = LinearAlgebra.checksquare(trm.λ)
        for ind in trm.inds
            d, r = divrem(ind - 1, n)
            push!(parmap, (k, r + 1, d + 1))
        end
    end
    return parmap
end

nθ(m::LinearMixedModel) = length(m.parmap)

"""
    objective(m::LinearMixedModel)

Return negative twice the log-likelihood of model `m`
"""
function objective(m::LinearMixedModel{T}) where {T}
    wts = m.sqrtwts
    denomdf = T(ssqdenom(m))
    σ = m.optsum.sigma
    val = if isnothing(σ)
        logdet(m) + denomdf * (one(T) + log2π + log(pwrss(m) / denomdf))
    else
        muladd(denomdf, muladd(2, log(σ), log2π), (logdet(m) + pwrss(m) / σ^2))
    end
    return isempty(wts) ? val : val - T(2.0) * sum(log, wts)
end

function objective!(m::LinearMixedModel{T}, θ) where {T}
    return objective(updateL!(setθ!(m, θ)))
end

function objective!(m::LinearMixedModel{T}, x::Number) where {T}
    retrm = only(m.reterms)
    isa(retrm, ReMat{T,1}) ||
        throw(DimensionMismatch("length(m.θ) = $(length(m.θ)), should be 1"))
    copyto!(retrm.λ.data, x)
    return objective(updateL!(m))
end

function Base.propertynames(m::LinearMixedModel, private::Bool=false)
    return (
        fieldnames(LinearMixedModel)...,
        :θ,
        :theta,
        :β,
        :beta,
        :βs,
        :betas,
        :λ,
        :lambda,
        :stderror,
        :σ,
        :sigma,
        :σs,
        :sigmas,
        :σρs,
        :sigmarhos,
        :b,
        :u,
        :X,
        :y,
        :corr,
        :vcov,
        :PCA,
        :rePCA,
        :objective,
        :pvalues,
    )
end

"""
    pwrss(m::LinearMixedModel)

The penalized, weighted residual sum-of-squares.
"""
pwrss(m::LinearMixedModel{T}) where {T} = pwrss(m.L)::T

pwrss(L::Vector) = abs2(last(last(L)))

"""
    ranef!(v::Vector{Matrix{T}}, m::MixedModel{T}, β, uscale::Bool) where {T}

Overwrite `v` with the conditional modes of the random effects for `m`.

If `uscale` is `true` the random effects are on the spherical (i.e. `u`) scale, otherwise
on the original scale

`β` is the truncated, pivoted coefficient vector.
"""
function ranef!(
    v::Vector, m::LinearMixedModel{T}, β::AbstractArray{T}, uscale::Bool
) where {T}
    (k = length(v)) == length(m.reterms) || throw(DimensionMismatch(""))
    L = m.L
    lind = length(L)
    for j in k:-1:1
        lind -= 1
        Ljkp1 = L[lind]
        vj = v[j]
        length(vj) == size(Ljkp1, 2) || throw(DimensionMismatch(""))
        pp1 = size(Ljkp1, 1)
        copyto!(vj, view(Ljkp1, pp1, :))
        mul!(vec(vj), view(Ljkp1, 1:(pp1 - 1), :)', β, -one(T), one(T))
    end
    for i in k:-1:1
        Lii = L[kp1choose2(i)]
        vi = vec(v[i])
        ldiv!(adjoint(isa(Lii, Diagonal) ? Lii : LowerTriangular(Lii)), vi)
        for j in 1:(i - 1)
            mul!(vec(v[j]), L[block(i, j)]', vi, -one(T), one(T))
        end
    end
    if !uscale
        for (t, vv) in zip(m.reterms, v)
            lmul!(t.λ, vv)
        end
    end
    return v
end

function ranef!(v::Vector, m::LinearMixedModel{T}, uscale::Bool) where {T}
    β = _allocate_fixef_buffer(m)
    _fixef_pivoted!(β, m)
    return _ranef_from_pivoted!(v, m, β; uscale)
end

"""
    ranef(m::LinearMixedModel; uscale=false)

Return, as a `Vector{Matrix{T}}`, the conditional modes of the random effects in model `m`.

If `uscale` is `true` the random effects are on the spherical (i.e. `u`) scale, otherwise on
the original scale.

For a named variant, see [`raneftables`](@ref).
"""
function ranef(m::LinearMixedModel{T}; uscale=false) where {T}
    reterms = m.reterms
    v = [Matrix{T}(undef, size(t.z, 1), nlevs(t)) for t in reterms]
    return ranef!(v, m, uscale)
end

LinearAlgebra.rank(m::LinearMixedModel) = m.feterm.rank

"""
    rectify!(m::LinearMixedModel)

For each element of m.λ check for negative values on the diagonal and flip the signs of the entire column when any are present.

This provides a canonical converged value of θ.  We use unconstrained optimization followed by this reassignment to avoid the
hassle of constrained optimization.
"""
function rectify!(m::LinearMixedModel)
    rectify!.(m.λ)
    return m
end

function rectify!(λ::LowerTriangular)
    for (j, c) in enumerate(eachcol(λ.data))
        if c[j] < 0
            c .*= -1
        end
    end
    return λ
end

function rectify!(λ::Diagonal)
    d = λ.diag
    map!(abs, d, d)
    return λ
end

"""
    rePCA(m::LinearMixedModel; corr::Bool=true)

Return a named tuple of the normalized cumulative variance of a principal components
analysis of the random effects covariance matrices or correlation
matrices when `corr` is `true`.

The normalized cumulative variance is the proportion of the variance for the first
principal component, the first two principal components, etc.  The last element is
always 1.0 representing the complete proportion of the variance.
"""
function rePCA(m::LinearMixedModel; corr::Bool=true)
    pca = PCA.(m.reterms; corr=corr)
    return NamedTuple{_unique_fnames(m)}(getproperty.(pca, :cumvar))
end

"""
    PCA(m::LinearMixedModel; corr::Bool=true)

Return a named tuple of the principal components analysis of the random effects
covariance matrices or correlation matrices when `corr` is `true`.
"""
function PCA(m::LinearMixedModel; corr::Bool=true)
    return NamedTuple{_unique_fnames(m)}(PCA.(m.reterms; corr=corr))
end

"""
    reevaluateAend!(m::LinearMixedModel)

Reevaluate the last column of `m.A` from `m.Xymat`.  This function should be called
after updating the response.
"""
function reevaluateAend!(m::LinearMixedModel)
    A = m.A
    reterms = m.reterms
    nre = length(reterms)
    trmn = reweight!(m.Xymat, m.sqrtwts)
    ind = kp1choose2(nre)
    for trm in m.reterms
        ind += 1
        mul!(A[ind], trmn', trm)
    end
    mul!(A[end], trmn', trmn)
    return m
end

"""
    refit!(m::LinearMixedModel[, y::Vector]; warm_start=false, REML=m.optsum.REML, kwargs...)

Refit the model `m` after installing response `y`.

If `y` is omitted the current response vector is used.
If `warm_start` is `true`, the optimization starts from the current parameter estimates
instead of the default initial values (see [`unfit!`](@ref)).
`kwargs` are the same as [`fit!`](@ref).
"""
function refit!(m::LinearMixedModel; warm_start=false, REML=m.optsum.REML, kwargs...)
    unfit!(m; warm_start)
    return fit!(m; REML=REML, kwargs...)
end

function refit!(m::LinearMixedModel, y; kwargs...)
    resp = m.y
    length(y) == length(resp) || throw(DimensionMismatch(""))
    copyto!(resp, y)
    return refit!(m; kwargs...)
end

function reweight!(m::LinearMixedModel, weights)
    sqrtwts = map!(sqrt, m.sqrtwts, weights)
    reweight!.(m.reterms, Ref(sqrtwts))
    reweight!(m.Xymat, sqrtwts)
    updateA!(m)
    return updateL!(m)
end

"""
    sdest(m::LinearMixedModel)

Return the estimate of σ, the standard deviation of the per-observation noise.
"""
sdest(m::LinearMixedModel) = something(m.optsum.sigma, √varest(m))

"""
    setθ!(m::LinearMixedModel, v)

Install `v` as the θ parameters in `m`.
"""
function setθ!(m::LinearMixedModel, θ::AbstractVector)
    setθ!(m.reterms, m.parmap, θ)
    return m
end

function setθ!(
    reterms::Vector{<:AbstractReMat}, parmap::Vector{<:NTuple}, θ::AbstractVector
)
    length(θ) == length(parmap) || throw(DimensionMismatch())
    reind = 1
    λ = first(reterms).λ
    for (tv, tr) in zip(θ, parmap)
        tr1 = first(tr)
        if reind ≠ tr1
            reind = tr1
            λ = reterms[tr1].λ
        end
        λ[tr[2], tr[3]] = tv
    end
    return reterms
end

# This method is nearly identical to the previous one but determining a common signature
# to collapse these to a single definition would be tricky, so we repeat ourselves.
function setθ!(m::LinearMixedModel{T}, θ::NTuple{N,T}) where {T,N}
    parmap, reterms = m.parmap, m.reterms
    N == length(parmap) || throw(DimensionMismatch())
    reind = 1
    λ = first(reterms).λ
    for (tv, tr) in zip(θ, parmap)
        tr1 = first(tr)
        if reind ≠ tr1
            reind = tr1
            λ = reterms[tr1].λ
        end
        λ[tr[2], tr[3]] = tv
    end
    return m
end

function Base.setproperty!(m::LinearMixedModel, s::Symbol, y)
    return s == :θ ? setθ!(m, y) : setfield!(m, s, y)
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    m::LinearMixedModel,
    est::CovarianceEstimator=SimpleCovariance(),
)
    if m.optsum.feval < 0
        @warn("Model has not been fit")
        return nothing
    end
    n, p, q, k = size(m)
    REML = m.optsum.REML
    println(io, "Linear mixed model fit by ", REML ? "REML" : "maximum likelihood")
    println(io, " ", m.formula)
    oo = objective(m)
    if REML
        println(io, " REML criterion at convergence: ", oo)
    else
        nums = Ryu.writefixed.([-oo / 2, oo, aic(m), aicc(m), bic(m)], 4)
        fieldwd = max(maximum(textwidth.(nums)) + 1, 11)
        for label in ["  logLik", "-2 logLik", "AIC", "AICc", "BIC"]
            print(io, rpad(lpad(label, (fieldwd + textwidth(label)) >> 1), fieldwd))
        end
        println(io)
        print.(Ref(io), lpad.(nums, fieldwd))
        println(io)
    end
    println(io)

    show(io, VarCorr(m))

    print(io, " Number of obs: $n; levels of grouping factors: ")
    join(io, nlevs.(m.reterms), ", ")
    println(io)
    println(io, "\nFixed-effects parameters:")
    show(io, MIME("text/plain"), coeftable(m, est))
    println(io)
    if !(est isa SimpleCovariance)
        print(io, " Standard errors: ")
        show(io, MIME("text/plain"), est)
        println(io)
    end
    return nothing
end

function Base.show(
    io::IO, m::LinearMixedModel,
    est::CovarianceEstimator=SimpleCovariance(),
)
    return Base.show(io, MIME("text/plain"), m, est)
end

"""
    _coord(A::AbstractMatrix)

Return the positions and values of the nonzeros in `A` as a `TypedTables.Table` with columns `i`, `j`, and `v`
"""
function _coord(A::Diagonal)
    return Table(; i=Int32.(axes(A, 1)), j=Int32.(axes(A, 2)), v=A.diag)
end

function _coord(A::UniformBlockDiagonal)
    dat = A.data
    r, c, k = size(dat)
    blk = repeat(r .* (0:(k - 1)); inner=r * c)
    return Table(;
        i=Int32.(repeat(1:r; outer=c * k) .+ blk),
        j=Int32.(repeat(1:c; inner=r, outer=k) .+ blk),
        v=vec(dat),
    )
end

function _coord(A::LowerTriangular{T,UniformBlockDiagonal{T}}) where {T}
    dat = A.data.data
    r, c, k = size(dat)
    blk = repeat(r .* (0:(k - 1)); inner=r * c)
    return Table(;
        i=Int32.(repeat(1:r; outer=c * k) .+ blk),
        j=Int32.(repeat(1:c; inner=r, outer=k) .+ blk),
        v=vec(dat),
    )
end

function _coord(A::SparseMatrixCSC{T,Int32}) where {T}
    rv = rowvals(A)
    cv = similar(rv)
    for j in axes(A, 2), k in nzrange(A, j)
        cv[k] = j
    end
    return Table(; i=rv, j=cv, v=nonzeros(A))
end

_coord(A::BlockedSparse) = _coord(A.cscmat)

function _coord(A::Matrix)
    m, n = size(A)
    return Table(;
        i=Int32.(repeat(axes(A, 1); outer=n)),
        j=Int32.(repeat(axes(A, 2); inner=m)),
        v=vec(A),
    )
end

function sparsemat(
    typ::Symbol, m::LinearMixedModel{T}; fname::Symbol=first(fnames(m)), full::Bool=false
) where {T}
    reterms = m.reterms
    if typ ∉ (:A, :L)
        throw(ArgumentError("typ passed as $typ should be :A or :L"))
    end
    bmat = getproperty(m, typ)
    sblk = findfirst(isequal(fname), fnames(m))
    if isnothing(sblk)
        throw(ArgumentError("fname = $fname is not the name of a grouping factor"))
    end
    blks = sblk:(length(reterms) + full)
    rowoffset, coloffset = 0, 0
    val = (i=Int32[], j=Int32[], v=T[])
    for i in blks, j in first(blks):i
        Lblk = bmat[block(i, j)]
        cblk = _coord(Lblk)
        append!(val.i, cblk.i .+ Int32(rowoffset))
        append!(val.j, cblk.j .+ Int32(coloffset))
        append!(val.v, cblk.v)
        if i == j
            coloffset = 0
            rowoffset += size(Lblk, 1)
        else
            coloffset += size(Lblk, 2)
        end
    end
    return tril!(sparse(val.i, val.j, val.v))
end

function _triinds(n::Integer, uplo::Symbol)
    inds = sizehint!(@NamedTuple{i::Int32, j::Int32}[], kp1choose2(n))
    ul = uplo == :U
    for j in Int32.(1:n)
        for i in Int32.(ul ? (1:j) : (j:n))
            push!(inds, (; i, j))
        end
    end
    return Table(inds)
end

function _coord(A::LowerTriangular{T,Matrix{T}}) where {T}
    tbl = _triinds(size(A, 2), :L)
    v = [A[i, j] for (i, j) in tbl]
    return Table(tbl; v)
end

function _coord(A::TriangularRFP{T}) where {T}
    tbl = _triinds(size(A, 2), Symbol(A.uplo))
    v = [A[i, j] for (i, j) in tbl]
    return Table(tbl; v)
end

"""
    sparseL(m::LinearMixedModel; fname::Symbol=first(fnames(m)), full::Bool=false)

Return the lower Cholesky factor `L` as a `SparseMatrix{T,Int32}`.

`full` indicates whether the parts of `L` associated with the fixed-effects and response
are to be included.

`fname` specifies the first grouping factor to include. Blocks to the left of the block corresponding
 to `fname` are dropped. The default is the first, i.e., leftmost block and hence all blocks.

 The matrix that is returned is lower-triangular but has not been wrapped in `LowerTriangular`.
"""
function sparseL(m::LinearMixedModel; fname::Symbol=first(fnames(m)), full::Bool=false)
    return dropzeros!(sparsemat(:L, m; fname, full))
end

"""
    sparseA(m::LinearMixedModel; fname::Symbol=first(fnames(m)), full::Bool=false)

Same as [`sparseL`](@ref) but returning the sparse lower triangle of the symmetric `A` matrix.
Most of the time the result is wrapped as, e.g. `Symmetric(sparseM(m; full=true), :L)`
"""
function sparseA(m::LinearMixedModel; fname::Symbol=first(fnames(m)), full::Bool=false)
    return sparsemat(:A, m; fname, full)
end

"""
    ssqdenom(m::LinearMixedModel)

Return the denominator for penalized sums-of-squares.

For MLE, this value is the number of observations. For REML, this
value is the number of observations minus the rank of the fixed-effects matrix.
The difference is analogous to the use of n or n-1 in the denominator when
calculating the variance.
"""
function ssqdenom(m::LinearMixedModel)::Int
    n = m.dims.n
    return m.optsum.REML ? n - m.dims.p : n
end

"""
    std(m::MixedModel)

Return the estimated standard deviations of the random effects as a `Vector{Vector{T}}`.

FIXME: This uses an old convention of isfinite(sdest(m)).  Probably drop in favor of m.σs
"""
function Statistics.std(m::LinearMixedModel)
    rl = rowlengths.(m.reterms)
    s = sdest(m)
    return isfinite(s) ? rmul!(push!(rl, [1.0]), s) : rl
end

"""
    stderror!(v::AbstractVector, m::LinearMixedModel)

Overwrite `v` with the standard errors of the fixed-effects coefficients in `m`

The length of `v` should be the total number of coefficients (i.e. `length(coef(m))`).
When the model matrix is rank-deficient the coefficients forced to `-0.0` have an
undefined (i.e. `NaN`) standard error.
"""
function stderror!(v::AbstractVector{Tv}, m::LinearMixedModel{T}) where {Tv,T}
    L = feL(m)
    scr = Vector{T}(undef, size(L, 2))
    s = sdest(m)
    fill!(v, zero(Tv) / zero(Tv))  # initialize to appropriate NaN for rank-deficient case
    for i in eachindex(scr)
        fill!(scr, false)
        scr[i] = true
        v[i] = s * norm(ldiv!(L, scr))
    end
    invpermute!(v, pivot(m))
    return v
end

function StatsAPI.stderror(m::LinearMixedModel{T}) where {T}
    return stderror!(similar(pivot(m), T), m)
end

function StatsAPI.stderror(m::LinearMixedModel, est::SimpleCovariance)
    _check_uncorrected(est)
    return stderror(m)
end

"""
    updateA!(m::LinearMixedModel)

Update the cross-product array, `m.A`, from `m.reterms` and `m.Xymat`

This is usually done after a reweight! operation.
"""
function updateA!(m::LinearMixedModel)
    reterms = m.reterms
    A = m.A
    Anzidx = m.Anzidx
    ind = 1
    for (i, trmi) in enumerate(reterms)
        for j in 1:i
            nzidx = Anzidx[ind]
            if isempty(nzidx)
                mul!(A[ind], trmi', reterms[j])
            else
                _mul_nzindex!(A[ind], trmi', reterms[j], nzidx)
            end
            ind += 1
        end
    end
    Xymattr = adjoint(m.Xymat)
    for trm in reterms
        mul!(A[ind], Xymattr, trm)
        ind += 1
    end
    mul!(A[end], Xymattr, m.Xymat)
    return m
end

"""
    unfit!(model::MixedModel)
    unfit!(model::LinearMixedModel; warm_start=false)

Mark a model as unfitted.

For a `LinearMixedModel`, the initial parameter values are reset to their defaults unless
`warm_start` is `true`, in which case they are set to the current parameter estimates.
In both cases, the final parameter values are reset to the defaults.
"""
function unfit!(model::LinearMixedModel{T}; warm_start=false) where {T}
    optsum = model.optsum
    optsum.feval = -1
    optsum.initial_step = T[]
    if warm_start
        copyto!(optsum.initial, optsum.final)
        _set_init!(model, :final)
    else
        # initialize elements on the diagonal of Λ to one(T), off-diagonals to zero(T)
        _set_init!(model)
        copyto!(optsum.final, optsum.initial)
    end
    reevaluateAend!(model)

    return model
end

"""
    updateL!(m::LinearMixedModel)

Update the blocked lower Cholesky factor, `m.L`, from `m.A` and `m.reterms` (used for λ only)

This is the crucial step in evaluating the objective, given a new parameter value.
"""
function updateL!(m::LinearMixedModel)
    updateL!(m.A, m.L, m.reterms)
    return m
end

function updateL!(A::Vector, L::Vector, reterms::Vector)
    k = length(reterms)
    copyto!(last(L), last(A))  # ensure the fixed-effects:response block is copied
    for j in eachindex(reterms) # pre- and post-multiply by Λ, add I to diagonal
        cj = reterms[j]
        diagind = kp1choose2(j)
        LdH = L[diagind]
        LdH = isa(LdH, LowerTriangular) ? Hermitian(LdH.data, :L) : Hermitian(LdH, :L)
        copyscaleinflate!(LdH, A[diagind], cj)
        for i in (j + 1):(k + 1)   # postmultiply column by Λ
            bij = block(i, j)
            rmulΛ!(copyto!(L[bij], A[bij]), cj)
        end
        for jj in 1:(j - 1)        # premultiply row by Λ'
            lmulΛ!(cj', L[block(j, jj)])
        end
    end
    for j in 1:(k + 1)             # blocked Cholesky
        Ljj = L[kp1choose2(j)]
        T = eltype(Ljj)
        LjjH = isa(Ljj, LowerTriangular) ? Hermitian(Ljj.data, :L) : Hermitian(Ljj, :L)
        for jj in 1:(j - 1)
            rankUpdate!(LjjH, L[block(j, jj)], -one(T), one(T))
        end
        cholUnblocked!(LjjH)
        for i in (j + 1):(k + 1)
            Lij = L[block(i, j)]
            for jj in 1:(j - 1)
                _downdate!(Lij, L[block(i, jj)], L[block(j, jj)])
            end
            rdiv!(Lij, Ljj')
        end
    end
    return L
end

"""
    varest(m::LinearMixedModel)

Returns the estimate of σ², the variance of the conditional distribution of Y given B.
"""
function varest(m::LinearMixedModel)
    return isnothing(m.optsum.sigma) ? pwrss(m) / ssqdenom(m) : m.optsum.sigma^2
end

function StatsAPI.weights(m::LinearMixedModel)
    rtwts = m.sqrtwts
    return isempty(rtwts) ? ones(eltype(rtwts), nobs(m)) : abs2.(rtwts)
end
