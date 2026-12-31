function MixedModel(f::FormulaTerm, tbl; kwargs...)
    return LinearMixedModel(f::FormulaTerm, tbl; kwargs...)
end

function MixedModel(
    f::FormulaTerm, tbl, d::Distribution, l::Link=canonicallink(d); kwargs...
)
    return GeneralizedLinearMixedModel(f, tbl, d, l; kwargs...)
end

function MixedModel(
    f::FormulaTerm, tbl, d::Normal, l::IdentityLink=IdentityLink(); kwargs...
)
    return LinearMixedModel(f, tbl; kwargs...)
end

function StatsAPI.coefnames(m::MixedModel)
    Xtrm = m.feterm
    return invpermute!(copy(Xtrm.cnames), Xtrm.piv)
end

"""
    cond(m::MixedModel)

Return a vector of condition numbers of the λ matrices for the random-effects terms
"""
LinearAlgebra.cond(m::MixedModel) = cond.(m.λ)

function StatsAPI.dof(m::MixedModel)
    return m.feterm.rank + length(m.parmap) + dispersion_parameter(m)
end

"""
    dof_residual(m::MixedModel)

  Return the residual degrees of freedom of the model.

!!! note
    The residual degrees of freedom for mixed-effects models is not clearly defined due to partial pooling.
    The classical `nobs(m) - dof(m)` fails to capture the extra freedom granted by the random effects, but
    `nobs(m) - nranef(m)` would overestimate the freedom granted by the random effects. `nobs(m) - sum(leverage(m))`
    provides a nice balance based on the relative influence of each observation, but is computationally
    expensive for large models. This problem is also fundamentally related to [long-standing debates](https://bbolker.github.io/mixedmodels-misc/glmmFAQ.html#why-doesnt-lme4-display-denominator-degrees-of-freedomp-values-what-other-options-do-i-have)
    about the appropriate treatment of the denominator degrees of freedom for ``F``-tests.
    In the future, MixedModels.jl may provide additional methods allowing the user to choose the computation
    to use.

!!! warning
    Currently, the residual degrees of freedom is computed as `nobs(m) - dof(m)`, but this may change in
    the future without being considered a breaking change because there is no canonical definition of the
    residual degrees of freedom in a mixed-effects model.
"""
function StatsAPI.dof_residual(m::MixedModel)
    # a better estimate might be nobs(m) - sum(leverage(m))
    # this version subtracts the number of variance parameters which isn't really a dimensional
    # and doesn't even agree with the definition for linear models
    return nobs(m) - dof(m)
end

"""
    issingular(m::MixedModel, θ=m.θ; atol::Real=0, rtol::Real=atol>0 ? 0 : √eps)

Test whether the model `m` is singular if the parameter vector is `θ`.

Equality comparisons are used b/c small non-negative θ values are replaced by 0 in `fit!`.

!!! note
    For `GeneralizedLinearMixedModel`, the entire parameter vector (including
    β in the case `fast=false`) must be specified if the default is not used.
"""
function issingular(
    m::MixedModel{T}, θ=m.θ; atol::Real=0, rtol::Real=atol > 0 ? 0 : √eps()
) where {T}
    lb = lowerbd(m)
    return _issingular(lb, θ; atol, rtol)
end

function _issingular(v, w; atol, rtol)
    return any(zip(v, w)) do (x, y)
        return isapprox(x, y; atol, rtol)
    end
end

# FIXME: better to base this on m.optsum.returnvalue
StatsAPI.isfitted(m::MixedModel) = m.optsum.feval > 0

function StatsAPI.fit(
    ::Type{<:MixedModel},
    f::FormulaTerm,
    tbl,
    d::Type,
    args...;
    kwargs...,
)
    return throw(
        ArgumentError("Expected a Distribution instance (`$d()`), got a type (`$d`).")
    )
end

function StatsAPI.fit(
    ::Type{<:MixedModel},
    f::FormulaTerm,
    tbl,
    d::Distribution,
    l::Type;
    kwargs...,
)
    return throw(ArgumentError("Expected a Link instance (`$l()`), got a type (`$l`)."))
end

StatsAPI.meanresponse(m::MixedModel) = mean(m.y)

"""
    modelmatrix(m::MixedModel)

Returns the model matrix `X` for the fixed-effects parameters, as returned by [`coef`](@ref).

This always allocates a copy. For full-rank models it copies from shared internal storage;
for rank-deficient models it reconstructs the full pivoted matrix from stored parts.

See also [`fullrankx`](@ref).
"""
function StatsAPI.modelmatrix(m::MixedModel)
    fe = m.feterm
    xfr = getfield(fe, :fullrankx)
    xrd = getfield(fe, :xrankdef)
    return isempty(xrd) ? copy(xfr) : hcat(xfr, xrd)
end

StatsAPI.nobs(m::MixedModel) = length(m.y)

"""
    objective!(m::MixedModel, θ)
    objective!(m::MixedModel)

Equivalent to `objective(updateL!(setθ!(m, θ)))`.

When `m` has a single, scalar random-effects term, `θ` can be a scalar.

The one-argument method curries and returns a single-argument function of `θ`.

Note that these methods modify `m`.
The calling function is responsible for restoring the optimal `θ`.
"""
function objective! end

function objective!(m::MixedModel)
    return Base.Fix1(objective!, m)
end

StatsAPI.predict(m::MixedModel) = fitted(m)

function retbl(mat, trm)
    nms = (fname(trm), Symbol.(trm.cnames)...)
    return Table(
    [NamedTuple{nms}((l, view(mat, :, i)...),) for (i, l) in enumerate(trm.levels)]
)
end

StatsAPI.adjr2(m::MixedModel) = r2(m)

function StatsAPI.r2(m::MixedModel)
    @error (
        """There is no uniquely defined coefficient of determination for mixed models
         that has all the properties of the corresponding value for classical
         linear models. The GLMM FAQ provides more detail:

         https://bbolker.github.io/mixedmodels-misc/glmmFAQ.html#how-do-i-compute-a-coefficient-of-determination-r2-or-an-analogue-for-glmms


         Alternatively, MixedModelsExtras provides a naive implementation, but
         the warnings there and in the FAQ should be taken seriously!
         """
    )
    return throw(MethodError(r2, (m,)))
end

"""
    raneftables(m::MixedModel; uscale = false)

Return the conditional means of the random effects as a `NamedTuple` of Tables.jl-compliant tables.

!!! note
    The API guarantee is only that the NamedTuple contains Tables.jl tables and not on the particular concrete type of each table.
"""
function raneftables(m::MixedModel{T}; uscale=false) where {T}
    return NamedTuple{_unique_fnames(m)}((
        map(retbl, ranef(m; uscale=uscale), m.reterms)...,
    ))
end

StatsAPI.residuals(m::MixedModel) = response(m) .- fitted(m)

"""
    response(m::MixedModel)

Return the response vector for the model.

For a linear mixed model this is a `view` of the last column of the `XyMat` field.
For a generalized linear mixed model this is the `m.resp.y` field.
In either case it should be copied if it is to be modified.
"""
StatsAPI.response(m::MixedModel) = m.y

function StatsAPI.responsename(m::MixedModel)
    cnm = coefnames(m.formula.lhs)
    return isa(cnm, Vector{String}) ? first(cnm) : cnm
end

"""
    σs(m::MixedModel)

Return the estimated standard deviations of the random effects as a `NamedTuple` with one
element per grouping factor, each of which is a `NamedTuple` with one element per column.

These are on the scale of the (linear predictor of the) response, i.e. they include the
factor `dispersion(m)`, unlike the relative covariance factors `λ`.

See also [`σρs`](@ref), [`VarCorr`](@ref).
"""
function σs(m::MixedModel)
    σ = dispersion(m)
    fn = _unique_fnames(m)
    return NamedTuple{fn}(((σs(t, σ) for t in m.reterms)...,))
end

"""
    σρs(m::MixedModel)

Return the estimated standard deviations and correlations of the random effects as a
`NamedTuple` with one element per grouping factor, each of which is a `NamedTuple` with
elements `σ`, as in [`σs`](@ref), and `ρ`, a tuple of the correlations in the lower triangle.
"""
function σρs(m::MixedModel)
    σ = dispersion(m)
    fn = _unique_fnames(m)
    return NamedTuple{fn}(((σρs(t, σ) for t in m.reterms)...,))
end

"""
    size(m::MixedModel)

Returns the size of a mixed model as a tuple of length four:
the number of observations, the number of (non-singular) fixed-effects parameters,
the number of conditional modes (random effects), the number of grouping variables
"""
function Base.size(m::MixedModel)
    dd = m.dims
    return dd.n, dd.p, sum(size.(m.reterms, 2)), dd.nretrms
end

"""
    vcov(m::MixedModel; corr=false)

Returns the variance-covariance matrix of the fixed effects.
If `corr` is `true`, the correlation of the fixed effects is returned instead.
"""
function StatsAPI.vcov(m::MixedModel; corr=false)
    piv = pivot(m)
    p = length(piv)
    r = rank(m)
    Linv = inv(feL(m))
    T = eltype(Linv)
    permvcov = dispersion(m, true) * (Linv'Linv)
    if r == p
        vv = permvcov
    else
        # NaN for pivoted-out (rank-deficient) columns
        vv = fill(zero(T) / zero(T), (p, p))
        # the first r entries of piv are the original indices of the retained columns,
        # so scatter directly into the original order instead of permuting afterwards
        kept = view(piv, 1:r)
        vv[kept, kept] = permvcov
    end

    return corr ? StatsBase.cov2cor!(vv, stderror(m)) : vv
end

"""
    vcov(m::MixedModel, ::StatsBase.SimpleCovariance; corr=false)

Returns the variance-covariance matrix of the fixed effects.
If `corr` is `true`, the correlation of the fixed effects is returned instead.

`StatsBase.SimpleCovariance()` denotes this model-based estimator and is the default
covariance estimator for [`stderror`](@ref), `coeftable` and `show`.
The bias correction `StatsBase.SimpleCovariance(; corrected=true)` is not defined for
mixed models and throws an `ArgumentError`.
"""
function StatsAPI.vcov(m::MixedModel, est::SimpleCovariance; corr=false)
    _check_uncorrected(est)
    return vcov(m; corr)
end

function _check_uncorrected(est::SimpleCovariance)
    est.corrected &&
        throw(
            ArgumentError(
                "`SimpleCovariance(; corrected=true)` is not supported for mixed models"
            ),
        )
    return nothing
end

"""
    stderror(m::MixedModel, est::CovarianceEstimator)

Return the standard errors of the fixed effects computed from `vcov(m, est)`,
e.g. with the sandwich estimators from Vcov.jl.

For rank-deficient models, the standard errors of the pivoted-out coefficients are `NaN`.
"""
function StatsAPI.stderror(m::MixedModel, est::CovarianceEstimator)
    return sqrt.(diag(vcov(m, est)))
end

"""
    informationmatrix(m::MixedModel; expected::Bool=true)

Return the information matrix of the fixed effects.

Only the fixed effects are included, so that the rows and columns correspond to those of
[`vcov`](@ref) and the elements of [`coef`](@ref). The variance parameters are treated as
known: their information and the cross terms with the fixed effects are not returned.
For full-rank models, `informationmatrix(m)` is the inverse of `vcov(m)`.
For rank-deficient models, the rows and columns of the pivoted-out coefficients are `NaN`.

For a [`LinearMixedModel`](@ref), the expected (Fisher) and the observed information of the
fixed effects are both `X'V⁻¹X`, where `V` is the marginal covariance matrix of the response.
The value of `expected` therefore does not change the result.

For a [`GeneralizedLinearMixedModel`](@ref), the result is based on the same approximation
as `vcov`, i.e. on the working weights at the conditional modes of the random effects.
The observed information is not available and `expected=false` throws an `ArgumentError`.
"""
function StatsAPI.informationmatrix(m::MixedModel; expected::Bool=true)
    _check_information(m, expected)
    piv = pivot(m)
    p = length(piv)
    L = feL(m)
    T = eltype(L)
    # NaN for pivoted-out (rank-deficient) columns
    info = fill(zero(T) / zero(T), (p, p))
    # the first rank(m) entries of piv are the original indices of the retained columns
    kept = view(piv, 1:rank(m))
    info[kept, kept] = (L * L') / dispersion(m, true)
    return info
end

_check_information(::MixedModel, ::Bool) = nothing

StatsModels.formula(m::MixedModel) = m.formula
