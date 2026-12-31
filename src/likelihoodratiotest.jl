"""
    LikelihoodRatioTest{N}

Result of `MixedModels.likelihoodratiotest`.

This struct wraps `StatsModels.LRTestResult` with a bit more metadata
to enable a few additional `show` methods.

# Fields
- `formulas::NTuple{N, String}`
- `lrt::StatsModels.LRTestResult{N}`
- `linear::Bool`
"""
Base.@kwdef struct LikelihoodRatioTest{N} <: StatsAPI.HypothesisTest
    formulas::NTuple{N,String}
    lrt::StatsModels.LRTestResult{N}
    linear::Bool
end

"""
    pvalue(lrt::LikelihoodRatioTest)

Extract the p-value associated with a likelihood ratio test.

For `LikelihoodRatioTest`s containing more than one model comparison, i.e. more than two models,
this throws an error because it is unclear which p-value is desired.

To get p-values for multiple tests, use `lrt.pvalues`.
"""
function StatsAPI.pvalue(lrt::LikelihoodRatioTest)
    pvalues = lrt.pvalues
    if length(pvalues) > 2
        throw(
            ArgumentError(
                "Cannot extract **only one** p-value from a multiple test result."
            ),
        )
    end

    return last(pvalues)
end

StatsModels.lrtest(x::LikelihoodRatioTest) = x.lrt

function Base.getproperty(lrt::LikelihoodRatioTest, s::Symbol)
    if s in fieldnames(LikelihoodRatioTest)
        getfield(lrt, s)
    elseif s == :pvalues
        lrt.pval
    else
        getproperty(lrt.lrt, s)
    end
end

const GLM_TYPES = Union{
    TableRegressionModel{<:Union{LinearModel,GeneralizedLinearModel}},
    LinearModel,
    GeneralizedLinearModel,
}

"""
    likelihoodratiotest(m::MixedModel...)
    likelihoodratiotest(m0::LinearModel, m::MixedModel...)
    likelihoodratiotest(m0::GeneralizedLinearModel, m::MixedModel...)
    likelihoodratiotest(m0::TableRegressionModel{LinearModel}, m::MixedModel...)
    likelihoodratiotest(m0::TableRegressionModel{GeneralizedLinearModel}, m::MixedModel...)


Likeihood ratio test applied to a set of nested models.

This function is wrapper around `StatsModels.lrtest` that provides improved `show` methods
that include the model formulae, where available. For mixed models, the [`isnested`](@ref)
functionality may be overly conservative. For example, nested models with "clever" parameterizations
may be incorrectly rejected as being non-negative. In such cases, it is incumbent on the
user to perform the likelihood ratio test manually and construct the resulting [`LikelihoodRatioTest`](@ref)
object.
"""
function likelihoodratiotest(m0::Union{GLM_TYPES,MixedModel},
    m::MixedModel...; kwargs...)
    formulas = (_formula(m0), _formula.(m)...)
    return LikelihoodRatioTest(
        formulas, lrtest(m0, m...; kwargs...), first(m) isa LinearMixedModel
    )
end

_formula(::Union{LinearModel,GeneralizedLinearModel}) = "NA"
function _formula(x::TableRegressionModel{<:Union{LinearModel,GeneralizedLinearModel}})
    return String(Symbol(x.mf.f))
end
_formula(x::MixedModel) = string(formula(x))

Base.show(io::IO, lrt::LikelihoodRatioTest) = show(io, MIME("text/plain"), lrt)
function Base.show(io::IO, ::MIME"text/plain", lrt::LikelihoodRatioTest{N}) where {N}
    println(io, "Likelihood-ratio test: $N models fitted on $(lrt.nobs) observations")
    println(io, "Model Formulae")
    for (i, f) in enumerate(lrt.formulas)
        println(io, "$i: $f")
    end

    # adapted from https://github.com/JuliaStats/StatsModels.jl/blob/ad89c6755066511e99148f013e81437e29459ed2/src/lrtest.jl#L130-L178

    Δdf = _diff(lrt.dof)
    chisq = abs.(2 .* _diff(lrt.loglikelihood))
    linear = lrt.linear

    nc = 6
    nr = N
    outrows = Matrix{String}(undef, nr + 1, nc)

    outrows[1, :] = ["",
        "DoF",
        "-2 logLik",
        "χ²",
        "χ²-dof", "P(>χ²)"]
    outrows[2, :] = ["[1]",
        @sprintf("%.0d", lrt.dof[1]),
        @sprintf("%.4f", -2 * lrt.loglikelihood[1]),
        "",
        "",
        ""]

    for i in 2:nr
        outrows[i + 1, :] = ["[$i]",
            @sprintf("%.0d", lrt.dof[i]),
            @sprintf("%.4f", -2 * lrt.loglikelihood[i]),
            @sprintf("%.4f", chisq[i - 1]),
            @sprintf("%.0d", Δdf[i - 1]),
            string(StatsBase.PValue(lrt.pval[i]))]
    end
    colwidths = length.(outrows)
    max_colwidths = [maximum(view(colwidths, :, i)) for i in 1:nc]
    totwidth = sum(max_colwidths) + 2 * 5

    println(io, '─'^totwidth)

    for r in 1:(nr + 1)
        for c in 1:nc
            cur_cell = outrows[r, c]
            cur_cell_len = length(cur_cell)

            padding = " "^(max_colwidths[c] - cur_cell_len)
            if c > 1
                padding = "  " * padding
            end

            print(io, padding)
            print(io, cur_cell)
        end
        print(io, "\n")
        r == 1 && println(io, '─'^totwidth)
    end
    print(io, '─'^totwidth)

    return nothing
end

#####
##### StatsModels methods for lrtest and isnested
#####

_diff(t::NTuple{N}) where {N} = ntuple(i -> t[i + 1] - t[i], N - 1)

# adapted from StatsModels with the type check elided
# https://github.com/JuliaStats/StatsModels.jl/blob/ad89c6755066511e99148f013e81437e29459ed2/src/lrtest.jl#L74-L128
# we only accept one non mixed GLM so that we can require a MixedModel and avoid piracy
# we always do forward selection for GLM/GLMM comparisons
# because we need the GLM first for dispatch reasons
function StatsModels.lrtest(m0::GLM_TYPES, m::MixedModel...; atol::Real=0.0)
    mods = (m0, m...)
    length(mods) >= 2 ||
        throw(ArgumentError("At least two models are needed to perform LR test"))
    df = dof.(mods)
    all(==(nobs(mods[1])), nobs.(mods)) ||
        throw(
            ArgumentError(
                "LR test is only valid for models fitted on the same data, " *
                "but number of observations differ",
            ),
        )
    for i in 2:length(mods)
        if df[i - 1] >= df[i] || !isnested(mods[i - 1], mods[i]; atol=atol)
            throw(ArgumentError("LR test is only valid for nested models"))
        end
    end

    dev = deviance.(mods)

    Δdf = (NaN, _diff(df)...)
    dfr = Int.(dof_residual.(mods))

    ll = loglikelihood.(mods)
    chisq = (NaN, 2 .* abs.(_diff(ll))...)

    for i in 2:length(ll)
        ll[i - 1] > ll[i] && !isapprox(ll[i - 1], ll[i]; atol=atol) &&
            throw(
                ArgumentError(
                    "Log-likelihood must not be lower " *
                    "in models with more degrees of freedom",
                ),
            )
    end

    pval = ccdf.(Chisq.(abs.(Δdf); check_args=false), chisq)
    return StatsModels.LRTestResult(Int(nobs(mods[1])), dev, ll, df, pval)
end

"""
    isnested(m1::MixedModel, m2::MixedModel; atol::Real=0.0)

Indicate whether model `m1` is nested in model `m2`, i.e. whether `m1` can be obtained by constraining some parameters in `m2`.
Both models must have been fitted on the same data.
This check is conservative for `MixedModel`s and may reject nested models with different parameterizations as being non nested.
`GeneralizedLinearMixedModel`s must also have been fitted with the same value of `nAGQ`, because their loglikelihoods are not comparable otherwise.

For the random effects, both the columns of the model matrices and the correlations are considered.
For example, a model with `(1 + x | g)` is not nested in a model with `zerocorr(1 + x | g)`.
If the random-effects model matrix of `m2` is rank deficient, e.g. because of `fulldummy`, and some correlations are fixed at zero,
then some models that are not nested may be accepted. A warning is issued in this case.

Constrained covariance structures such as [`cs`](@ref) are compared by their type.
For example, a model with `homcs(0 + x | g)` is nested in a model with `cs(0 + x | g)`, but not vice versa.
This does not consider how the columns of the random-effects model matrices are related.
If they differ, then some models that are not nested may be accepted, with a warning.
See [`isnestedcov`](@ref) for a stricter check.
"""
function StatsModels.isnested(m1::MixedModel, m2::MixedModel; atol::Real=0.0)
    return _isnestedmodel(_isnestedcov, m1, m2)
end

"""
    isnestedcov([rng::AbstractRNG,] m1::MixedModel, m2::MixedModel; nsamples::Integer=40)

Indicate whether model `m1` is nested in model `m2`, comparing the random-effects covariance structures numerically.

This performs the same checks as [`isnested`](@ref), except for the covariance structures.
Instead of comparing their types, it draws `nsamples` random values of the covariance parameters of `m1` and
tests whether `m2` can represent each of the resulting covariance matrices.
This considers how the columns of the random-effects model matrices are related, e.g. for different contrasts.

The default random number generator is `Random.GLOBAL_RNG`.

A result of `true` is not a proof, but covariance structures that are not nested are unlikely to be accepted.
Some nested models may be rejected:

- if the random-effects model matrix of `m2` for a grouping factor is rank deficient, because only one of the equivalent
  representations of the random effects of `m1` is tested; or
- if `m2` has a [`toep`](@ref) or [`homtoep`](@ref) term and `m1` has only some of its random effects, with gaps between them.
"""
function isnestedcov(
    rng::AbstractRNG, m1::MixedModel, m2::MixedModel; nsamples::Integer=40
)
    nsamples > 0 || throw(ArgumentError("nsamples must be positive, got $nsamples"))
    return _isnestedmodel(m1, m2) do re1, re2
        return _samplenestedcov(rng, re1, re2, nsamples)
    end
end

function isnestedcov(m1::MixedModel, m2::MixedModel; kwargs...)
    return isnestedcov(Random.GLOBAL_RNG, m1, m2; kwargs...)
end

# `covnested(re1, re2)` compares the covariance structures of the terms for a grouping factor
function _isnestedmodel(covnested, m1::MixedModel, m2::MixedModel)
    try
        _iscomparable(m1, m2)
    catch e
        @error e.msg
        false
    end || return false

    # check that the nested fixef are a subset of the outer
    # XXX: the simple coefficient name check is nice and fast, but fails
    # if model uses a pre-computed centered value and another uses
    # StandardizedPredictors (an example of which we have in EmbraceUncertainty,
    # where we use StandardizedPredictors in the simpler model, but swap
    # to pre-computation for a more complicated model with a quadratic term)
    # all(in.(coefnames(m1), Ref(coefnames(m2)))) || return false
    if !_isnested(modelmatrix(m1), modelmatrix(m2))
        @error "Fixed effects are not nested."
        return false
    end

    # check that the same grouping vars occur in the outer model
    grpng1 = fname.(m1.reterms)
    grpng2 = fname.(m2.reterms)

    if !isempty(setdiff(grpng1, grpng2))
        @error "Inner models have grouping variables not present in outer models."
        return false
    end
    # check that every intercept/slope for a grouping var occurs in the
    # same grouping
    # there can be more than one term per grouping variable if the model was
    # constructed with amalgamate=false
    # note that this will fail if a grouping variable was renamed
    for key in unique(grpng1)
        re1 = filter(re -> fname(re) == key, m1.reterms)
        re2 = filter(re -> fname(re) == key, m2.reterms)
        # note that re.z is actually the transpose of what we want
        if !_isnested(_stackedz(re1)', _stackedz(re2)')
            @error "Random effects are not nested."
            return false
        end
        if !covnested(re1, re2)
            @error "Random-effects covariance structures are not nested."
            return false
        end
    end

    return true
end

function StatsModels.isnested(
    m1::TableRegressionModel{<:Union{<:GeneralizedLinearModel,<:LinearModel}},
    m2::MixedModel;
    atol::Real=0.0,
)
    try
        return _iscomparable(m1, m2) && isnested(m1.model, m2; atol)
    catch e
        @error e.msg
        return false
    end
end

function StatsModels.isnested(m1::LinearModel, m2::LinearMixedModel; atol::Real=0.0)
    nobs(m1) == nobs(m2) || return false

    size(modelmatrix(m1), 2) <= size(modelmatrix(m2), 2) || return false

    _isnested(modelmatrix(m1), modelmatrix(m2)) || return false

    !m2.optsum.REML ||
        throw(
            ArgumentError(
                "REML-fitted modMixedModels.isnested(lm0, fm1)els cannot be compared to linear models"
            ),
        )

    return true
end

function StatsModels.isnested(
    m1::GeneralizedLinearModel, m2::GeneralizedLinearMixedModel; atol::Real=0.0
)
    nobs(m1) == nobs(m2) || return false

    size(modelmatrix(m1), 2) <= size(modelmatrix(m2), 2) || return false

    _isnested(modelmatrix(m1), modelmatrix(m2)) || return false

    Distribution(m1) == Distribution(m2) ||
        throw(ArgumentError("Models must be fit to the same distribution"))

    Link(m1) == Link(m2) || throw(ArgumentError("Models must have the same link function"))

    return true
end

#####
##### Helper functions for isnested
#####

"""
    _iscomparable(m::LinearMixedModel...)


Check whether LMMs are comparable on the basis of their REML criterion.
"""
function _iscomparable(m::LinearMixedModel...)
    isconstant(getproperty.(getproperty.(m, :optsum), :REML)) || throw(
        ArgumentError(
            "Models must all be fit with the same objective (i.e. all ML or all REML)"
        ),
    )

    if any(getproperty.(getproperty.(m, :optsum), :REML))
        isconstant(coefnames.(m)) || throw(
            ArgumentError(
                "Likelihood-ratio tests for REML-fitted models are only valid when the fixed-effects specifications are identical"
            ),
        )
    end

    return true
end

"""
    _iscomparable(m::GeneralizedLinearMixedModel...)


Check whether GLMMs are comparable in terms of their model families, links and
number of quadrature points.
"""
function _iscomparable(m::GeneralizedLinearMixedModel...)
    # TODO: test that all models are fit with same fast option?
    _samefamily(m...) || throw(ArgumentError("Models must be fit to the same distribution"))

    isconstant(string.(Link.(m))) ||
        throw(ArgumentError("Models must have the same link function"))

    # the difference between the approximations of the loglikelihood can be
    # larger than the difference between the models
    isconstant(getproperty.(getproperty.(m, :optsum), :nAGQ)) ||
        throw(ArgumentError("Models must all be fit with the same value of nAGQ"))

    return true
end

"""
    _iscomparable(m1::TableRegressionModel, m2::MixedModel)_samefamily(
    ::GeneralizedLinearMixedModel

Check whether a TableRegressionModel and a MixedModel have coefficient names indicative of nesting.
"""
function _iscomparable(
    m1::TableRegressionModel{<:Union{LinearModel,GeneralizedLinearModel}}, m2::MixedModel
)
    # check that the nested fixef are a subset of the outer
    # XXX: the simple coefficient name check is nice and fast, but fails
    # if model uses a pre-computed centered value and another uses
    # StandardizedPredictors (an example of which we have in EmbraceUncertainty,
    # where we use StandardizedPredictors in the simpler model, but swap
    # to pre-computation for a more complicated model with a quadratic term)
    # all(in.(coefnames(m1), Ref(coefnames(m2)))) || return false
    _isnested(modelmatrix(m1), modelmatrix(m2)) || return false

    return true
end

"""
    _samefamily(::GeneralizedLinearMixedModel...)

Check whether all GLMMS come from the same model family.
"""
function _samefamily(
    ::GeneralizedLinearMixedModel{<:AbstractFloat,S}...
) where {S<:Distribution}
    # XXX we need the where clause to distinguish from the general method
    # but static analysis complains if we don't use the type parameter
    return true
end
_samefamily(::GeneralizedLinearMixedModel...) = false

"""
    _isnested(x::AbstractMatrix, y::AbstractMatrix; atol::Real=0.0)

Test whether the column span of `x` is a subspace of (nested within)
the column span of y.

The nesting of the column span of the fixed-effects model matrices is a necessary,
but not sufficient condition for a linear model (whether mixed-effects or not)
to be nested within a linear mixed-effects model.

!!! note
    The `rtol` argument is an internal threshold and not currently
    compatible with the `atol` argument of `StatsModels.isnested`.
"""
function _isnested(x::AbstractMatrix, y::AbstractMatrix; rtol=1e-8, ranktol=1e-8)

    # technically this can return false positives if x or y
    # are rank deficient, but either they're rank deficient
    # in the same way (b/c same data) and we don't care OR
    # it's not the same data/fixef specification and we're
    # extra conservative
    xcols = size(x, 2)
    iszero(xcols) && return true
    xcols <= size(y, 2) || return false

    qry = pivoted_qr(y)
    qy = qry.Q
    dvec_y = abs.(diag(qry.R))
    ry = searchsortedlast(dvec_y, first(dvec_y) * ranktol; rev=true)

    p = qy' * x

    nested = map(eachcol(p)) do col
        # rows 1:ry span column(y); rows ry+1:end are the orthogonal
        # complement and must be ~0 for x to be nested in y
        top = @view col[firstindex(col):ry]
        tail = @view col[(ry + 1):end]
        # the norms can be zero, so we compare the product of the tolerance
        # with the norm instead of the quotient of the norms with the tolerance
        return norm(tail) <= rtol * norm(top)
    end

    return all(nested)
end

# Bool matrix of the elements of the covariance matrix λλ' that are not fixed at zero
function _covpattern(A::AbstractReMat)
    ind = indmat(A)
    return (ind * ind') .> 0
end

"""
    _isnestedcov(A::AbstractReMat, B::AbstractReMat; rtol=1e-8)

Test whether the covariance structure of `A` is nested within that of `B`.

`A` and `B` must have the same grouping factor and the column span of the model matrix of `A`
must be a subspace of that of `B`, see [`_isnested`](@ref).

Random effects with covariance matrix `Σ` contribute `z * Σ * z'` to the covariance matrix of the
observations in each group. This is linear in `Σ`, so the covariance matrices allowed by each structure
lie in the span of `z[:, a] * z[:, b]' + z[:, b] * z[:, a]'` for the elements `(a, b)` of `Σ` that are
not fixed at zero (e.g. due to `zerocorr`). The structures are nested if the span for `A` is a subspace
of the span for `B`. The columns are expressed in the basis given by the QR decomposition of the model
matrix of `B`, so that the size of these matrices does not depend on the number of observations.

!!! note
    The restriction that `Σ` is positive semidefinite is not considered. This does not matter if the
    model matrix of `B` has full column rank, because `Σ` is then unique. If it is rank deficient, e.g.
    because of `fulldummy`, then some structures that are not nested may be accepted, with a warning.
"""
function _isnestedcov(A::AbstractReMat, B::AbstractReMat; rtol=1e-8)
    patA = _covpattern(A)
    patB = _covpattern(B)
    all(patB) && return true
    # trivially nested, even if the model matrix is rank deficient
    A.z == B.z && all(patA .≤ patB) && return true

    # use columns of unit length so that the rank does not depend on their scale
    qrB = qr(_unitcols(B.z'))
    rB = qrB.R
    rA = (qrB.Q' * _unitcols(A.z'))[axes(rB, 1), :]
    _isnested(_covbasis(rA, patA), _covbasis(rB, patB); rtol) || return false

    if statsrank(rB).rank < size(rB, 2)
        @warn "Random-effects model matrix of the outer model is rank deficient; the models may not be nested."
    end
    return true
end

# the vectorized matrices that span the r * Σ * r' for Σ with the given pattern of nonzeros
function _covbasis(r::AbstractMatrix, pat::AbstractMatrix{Bool})
    return @views stack(
        vec(r[:, a] * r[:, b]' + r[:, b] * r[:, a]') for
        b in axes(pat, 2) for a in 1:b if pat[a, b]
    )
end

function _unitcols(z::AbstractMatrix)
    return stack(col -> iszero(col) ? col : normalize(col), eachcol(z))
end

_stackedz(reterms) = reduce(vcat, [re.z for re in reterms])

# whether the covariance matrix is only restricted by elements fixed at zero; an `rr` term
# also restricts the rank, and the columns of λ that it drops have no free diagonal element
_islinearcov(A::ReMat) = A.covstruct isa Unstructured && all(diag(indmat(A)))

# whether the standard deviations of the random effects are constrained to be equal
_ishomogeneous(::CovarianceStructure) = false
_ishomogeneous(::Union{ScaledIdentity,HomCS,HomAR1,HomToep,KroneckerHomCS}) = true

_corrtype(re::ReMat) = _corrtype(re.covstruct, re)
_corrtype(::Unstructured, re::ReMat) = isdiag(_covpattern(re)) ? :none : :unstructured
_corrtype(::ScaledIdentity, ::ReMat) = :none
_corrtype(::CompoundSymmetry, ::ReMat) = :cs
_corrtype(::Autoregressive, ::ReMat) = :ar1
_corrtype(::Toeplitz, ::ReMat) = :toep
_corrtype(::KroneckerHomCS, ::ReMat) = :kron

"""
    _isnestedcov(As::Vector{<:AbstractReMat}, Bs::Vector{<:AbstractReMat})

Test whether the covariance structure of the terms `As` is nested within that of the terms `Bs`.

All terms must have the same grouping factor, and there is more than one only for models
constructed with `amalgamate=false`.

If `Bs` contains structured or reduced-rank terms, then the types of the structures are compared,
see [`_isnestedterm`](@ref), and each term in `As` must be nested in a different term in `Bs`.
There is a warning if the result may be a false positive because the columns differ.
"""
function _isnestedcov(
    As::Vector{<:AbstractReMat{T}}, Bs::Vector{<:AbstractReMat{T}}
) where {T}
    if all(_islinearcov, Bs)
        # the sum of covariance matrices in a linear space is also in that space
        B = only(amalgamate(Bs))
        return all(A -> _isnestedcov(A, B), As)
    end
    # terms without constraints can also be nested in a single term together
    linear = filter(_islinearcov, As)
    combined = if length(linear) > 1
        AbstractReMat{T}[amalgamate(linear); filter(!_islinearcov, As)]
    else
        As
    end
    _matchterms(As, Bs) || _matchterms(combined, Bs) || return false
    if !all(A -> any(B -> _isexactrule(A, B), Bs), As)
        @warn "The random-effects terms have different columns, so the comparison of their " *
            "covariance structures is approximate and the models may not be nested. " *
            "See `isnestedcov` for a stricter check."
    end
    return true
end

# whether each of the terms As is nested in a different one of the terms Bs
function _matchterms(As, Bs)
    isempty(As) && return true
    A, rest = Iterators.peel(As)
    return any(eachindex(Bs)) do i
        return _isnestedterm(A, Bs[i]) &&
               _matchterms(collect(rest), Bs[setdiff(eachindex(Bs), i)])
    end
end

"""
    _isnestedterm(A::ReMat, B::ReMat)

Test whether the covariance structure of `A` is nested within that of `B` based on their types.

This is exact for terms with the same columns. Otherwise, only the column span is considered.
"""
function _isnestedterm(A::ReMat, B::ReMat)
    _isnested(A.z', B.z') || return false
    _islinearcov(B) && return _isnestedcov(A, B)
    # a `homdiag` term with more than one random effect is never equivalent to a scalar term
    isone(vsize(A)) && return !(B.covstruct isa ScaledIdentity)
    B.covstruct isa Unstructured && return _isnestedrank(A, B)
    _ishomogeneous(B.covstruct) && !_ishomogeneous(A.covstruct) && return false
    a, b = _corrtype(A), _corrtype(B)
    a == :none && return true
    if a == b
        # the numbers of levels of the factors can differ
        return a != :kron || A.covstruct.n₁ == B.covstruct.n₁
    end
    # two random effects have only one correlation
    vsize(A) == 2 && return b ∉ (:none, :kron)
    return b == :toep && a in (:cs, :ar1)
end

# `B` has a reduced-rank block: the rank of each block of `A` can be at most that of `B`
function _isnestedrank(A::ReMat, B::ReMat)
    indA, indB = indmat(A), indmat(B)
    ncols(ind) = count(any, eachcol(ind))
    size(indA) == size(indB) || return ncols(indA) ≤ ncols(indB)
    patB = _covpattern(B)
    all(_covpattern(A) .≤ patB) || return false
    return all(unique(eachcol(patB))) do block
        return ncols(view(indA, block, :)) ≤ ncols(view(indB, block, :))
    end
end

# whether the result of `_isnestedterm` cannot be a false positive
function _isexactrule(A::ReMat, B::ReMat)
    A.z == B.z && return true
    # only the rank is constrained
    B.covstruct isa Unstructured && all(_covpattern(B)) && return true
    _islinearcov(B) && return true
    # standard deviations and correlations of zero for the other random effects
    return !_ishomogeneous(B.covstruct) && _corrtype(A) == :none &&
           all(in(eachrow(B.z)), eachrow(A.z))
end

"""
    _samplenestedcov(
        rng::AbstractRNG, As::Vector{<:AbstractReMat}, Bs::Vector{<:AbstractReMat},
        nsamples::Integer; tol=1e-6,
    )

Test numerically whether the covariance structure of `As` is nested within that of `Bs`.

The random effects of `As` are expressed as linear combinations, `C`, of those of `Bs`.
`As` is nested if `C * Σ * C'` is allowed by `Bs` for each covariance matrix `Σ` allowed by `As`.
This is tested for `nsamples` random `Σ`, some of which have correlation parameters on their bounds.

!!! note
    If the model matrix of `Bs` is rank deficient, then `C` is not unique and only one choice is
    tested, so some nested structures may be rejected.
"""
function _samplenestedcov(
    rng::AbstractRNG, As::Vector{<:AbstractReMat{T}}, Bs::Vector{<:AbstractReMat{T}},
    nsamples::Integer; tol=1e-6,
) where {T}
    zB = _stackedz(Bs)
    C = _colcoefs(_stackedz(As), zB)
    scale = map(norm, eachrow(zB))
    return all(1:nsamples) do i
        # every other sample has no parameters on the bounds, where the rank can be lower
        Σ = C * _randcov(rng, As, iseven(i)) * C'
        return _allowscov(Bs, Σ, scale, tol)
    end
end

# coefficients that express the rows of zA as linear combinations of those of zB
function _colcoefs(zA::AbstractMatrix{T}, zB::AbstractMatrix{T}) where {T}
    C = zeros(T, size(zB, 1), size(zA, 1))
    normB = map(norm, eachrow(zB))
    local fact = nothing
    for (j, a) in enumerate(eachrow(zA))
        # prefer the identical column, because the coefficients are not unique if zB is rank deficient
        i = findfirst(==(a), eachrow(zB))
        if isnothing(i)
            isnothing(fact) && (fact = pivoted_qr(zB'))
            c = view(C, :, j)
            copyto!(c, fact \ Vector(a))
            c[abs.(c) .* normB .≤ 1e-8 * norm(a)] .= zero(T)
        else
            C[i, j] = one(T)
        end
    end
    return C
end

# block-diagonal covariance matrix of the terms, relative to σ², for random parameter values
function _randcov(
    rng::AbstractRNG, reterms::Vector{<:AbstractReMat{T}}, bounds::Bool
) where {T}
    k = sum(vsize, reterms)
    Σ = zeros(T, k, k)
    offset = 0
    for re in reterms
        θ = map(lowerbd(re), upperbd(re)) do lb, ub
            isfinite(lb) || return randn(rng, T)
            u = bounds ? rand(rng, T) : T(0.5)
            # no standard deviations of zero, which would hide the correlations
            !iszero(lb) && u < 0.25 && return lb
            isfinite(ub) || return lb + rand(rng, T)
            u > 0.75 && return ub
            return lb + (ub - lb) * rand(rng, T)
        end
        λ = copy(re.λ)
        _bootstrap_setθ!(λ, re.inds, re.covstruct, θ, 0)
        rng_re = offset .+ (1:vsize(re))
        Σ[rng_re, rng_re] = λ * λ'
        offset += vsize(re)
    end
    return Σ
end

# whether Σ is a covariance matrix allowed by the terms, up to rounding errors relative to
# the contributions of the random effects to the variance of the response
function _allowscov(reterms::Vector{<:AbstractReMat}, Σ::Matrix, scale, tol)
    s = [sqrt(max(Σ[i, i], 0)) for i in axes(Σ, 1)]
    contrib = s .* scale
    s[contrib .≤ tol * maximum(contrib)] .= 0     # these random effects are zero
    R = [iszero(s[i] * s[j]) ? zero(eltype(Σ)) : Σ[i, j] / (s[i] * s[j])
         for i in axes(Σ, 1), j in axes(Σ, 2)]
    offset = 0
    for re in reterms
        idx = offset .+ (1:vsize(re))
        rest = (last(idx) + 1):size(R, 1)
        all(r -> abs(r) ≤ tol, view(R, idx, rest)) || return false
        _allowscov(re.covstruct, re, s[idx], R[idx, idx], tol) || return false
        offset += vsize(re)
    end
    return true
end

_allconst(x, tol) = all(v -> isapprox(v, first(x); rtol=tol), x)

# The methods below check the standard deviations, `s`, and the correlations, `R`, of the random
# effects of one term. The correlations of a random effect with s[i] = 0 are arbitrary.
# The bounds of the correlations need no check when all s[i] > 0, because `R` is
# positive semidefinite.
function _allowscov(::Unstructured, re::ReMat, s, R, tol)
    ind = indmat(re)
    pat = _covpattern(re)
    all(pat[i, j] || abs(R[i, j]) ≤ tol for i in axes(R, 1), j in axes(R, 2)) || return false
    # the rank of each diagonal block is at most the number of free columns of λ
    return all(unique(eachcol(pat))) do block
        idx = findall(block)
        k = count(any, eachcol(view(ind, idx, idx)))
        return k == length(idx) || rank(R[idx, idx]; atol=tol) ≤ k
    end
end

function _allowscov(::ScaledIdentity, ::ReMat, s, R, tol)
    return _allconst(s, tol) &&
           all(abs(R[i, j]) ≤ tol for j in axes(R, 2) for i in 1:(j - 1))
end

function _allowscov(::CompoundSymmetry{<:Any,Het}, ::ReMat, s, R, tol) where {Het}
    Het || _allconst(s, tol) || return false
    idx = findall(!iszero, s)
    length(idx) ≤ 1 && return true
    ρ = R[idx[1], idx[2]]
    # the bound for all the random effects is stricter than that for those with s[i] > 0
    ρ ≥ -inv(length(s) - 1) - tol || return false
    return all(abs(R[i, j] - ρ) ≤ tol for j in idx for i in idx if i < j)
end

function _allowscov(::Autoregressive{<:Any,Het}, ::ReMat, s, R, tol) where {Het}
    Het || _allconst(s, tol) || return false
    idx = findall(!iszero, s)
    length(idx) ≤ 1 && return true
    lag, k = findmin(diff(idx))
    ρ = abs(R[idx[k], idx[k + 1]])^inv(lag)
    return any((ρ, -ρ)) do r
        return all(abs(R[i, j] - r^(j - i)) ≤ tol for j in idx for i in idx if i < j)
    end
end

function _allowscov(::Toeplitz{<:Any,Het}, ::ReMat, s, R, tol) where {Het}
    Het || _allconst(s, tol) || return false
    idx = findall(!iszero, s)
    length(idx) ≤ 1 && return true
    # Correlations for consecutive random effects can always be extended to the others.
    # This is not checked for gaps between them, except for uncorrelated random effects.
    if last(idx) - first(idx) ≥ length(idx)
        return all(abs(R[i, j]) ≤ tol for j in idx for i in idx if i < j)
    end
    i₁ = first(idx)
    return all(abs(R[i, j] - R[i₁, i₁ + j - i]) ≤ tol for j in idx for i in idx if i < j)
end

function _allowscov(cs::KroneckerHomCS, ::ReMat, s, R, tol)
    _allconst(s, tol) || return false
    iszero(first(s)) && return true
    (; n₁, n₂) = cs
    ρ₁, ρ₂ = R[1, 2], R[1, n₁ + 1]
    return all(CartesianIndices((n₁, n₂))) do a
        i = a[1] + (a[2] - 1) * n₁
        return all(CartesianIndices((n₁, n₂))) do b
            j = b[1] + (b[2] - 1) * n₁
            ρ = (a[1] == b[1] ? 1 : ρ₁) * (a[2] == b[2] ? 1 : ρ₂)
            return abs(R[i, j] - ρ) ≤ tol
        end
    end
end
