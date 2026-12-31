"""
    GeneralizedLinearMixedModel

Generalized linear mixed-effects model representation

# Fields
- `LMM`: a [`LinearMixedModel`](@ref) - the local approximation to the GLMM.
- `β`: the pivoted and possibly truncated fixed-effects vector
- `β₀`: similar to `β`. Used in the PIRLS algorithm if step-halving is needed.
- `θ`: covariance parameter vector
- `ϕ`: dispersion parameter, in a `Ref` so that it can be updated within this immutable
  struct. It is `nothing` when ϕ is plugged in from the Pearson moment estimator
  (`fast=true`), when ϕ is fixed a priori, and for families without a dispersion
  parameter. It holds a value when ϕ is a free parameter of the outer optimization
  (`fast=false` with a dispersion family). See [`dispersion`](@ref).
- `b`: similar to `u`, equivalent to `broadcast!(*, b, LMM.Λ, u)`
- `u`: a vector of matrices of random effects
- `u₀`: similar to `u`.  Used in the PIRLS algorithm if step-halving is needed.
- `resp`: a `GlmResp` object
- `η`: the linear predictor
- `wt`: vector of prior case weights, a value of `T[]` indicates equal weights.
- `weighttype`: the interpretation of `wt`, either `:frequency` or `:precision`.
The following fields are used in adaptive Gauss-Hermite quadrature, which applies
only to models with a single random-effects term, in which case their lengths are
the number of levels in the grouping factor for that term.  Otherwise they are
zero-length vectors.
- `devc`: vector of deviance components
- `devc0`: vector of deviance components at offset of zero
- `sd`: approximate standard deviation of the conditional density
- `mult`: multiplier

# Properties

In addition to the fieldnames, the following names are also accessible through the `.` extractor

- `theta`: synonym for `θ`
- `beta`: synonym for `β`
- `σ` or `sigma`: common scale parameter (value is `missing` for distributions without a scale parameter)
- `formula`, `trms`, `A`, `L`, and `optsum`: fields of the `LMM` field
- `X`: fixed-effects model matrix
- `y`: response vector

# Named Arguments

The `GeneralizedLinearMixedModel(f, tbl, d, l; ...)` constructor (and
`fit(GeneralizedLinearMixedModel, f, tbl, d, l; ...)`) accept the following keyword arguments:

* `weights`: a vector of prior weights; defaults to equal weights. For a `Binomial`
  distribution, these are the number of trials at each observation and the response is
  the proportion of successes, as in GLM.jl. A `Binomial` model without weights is fit as
  `Bernoulli`.
* `weighttype`: the interpretation of `weights`.
  - `:frequency` (the default): a weight of `w` is equivalent to `w` identical observations.
  - `:precision`: an observation with weight `w` has dispersion `ϕ / w`, i.e. variance
    `ϕ V(μ) / w`, as for the mean of `w` observations. This is the interpretation of the
    weights in a [`LinearMixedModel`](@ref). It is only allowed for a family with a
    dispersion parameter and requires positive weights.

  Both have the same conditional modes but differ in the estimates of the dispersion and
  hence of the variance components and standard errors.
* `offset`: a vector of offsets added to the linear predictor; defaults to no offset.
* `σ`: fixes the dispersion parameter a priori at `ϕ = σ²` instead of estimating it;
  defaults to `nothing` (estimate ϕ). Only allowed for a family with a dispersion
  parameter.
* `contrasts`, `amalgamate`, `RFPthreshold`, `sortlevels` and `densethreshold`: passed to
  the [`LinearMixedModel`](@ref) constructor for the local approximation `LMM`, with the
  same meaning and defaults as described there.

"""
struct GeneralizedLinearMixedModel{T<:AbstractFloat,D<:Distribution} <: MixedModel{T}
    LMM::LinearMixedModel{T}
    β::Vector{T}
    β₀::Vector{T}
    θ::Vector{T}
    ϕ::Base.RefValue{Union{T,Nothing}}
    b::Vector{Matrix{T}}
    u::Vector{Matrix{T}}
    u₀::Vector{Matrix{T}}
    resp::GLM.GlmResp
    η::Vector{T}
    wt::Vector{T}
    weighttype::Symbol
    devc::Vector{T}
    devc0::Vector{T}
    sd::Vector{T}
    mult::Vector{T}
end

function StatsAPI.coef(m::GeneralizedLinearMixedModel{T}) where {T}
    piv = pivot(m)
    return invpermute!(copyto!(fill(T(-0.0), length(piv)), m.β), piv)
end

function StatsAPI.coeftable(
    m::GeneralizedLinearMixedModel,
    est::CovarianceEstimator=SimpleCovariance(),
)
    co = coef(m)
    se = stderror(m, est)
    z = co ./ se
    pvalue = ccdf.(Chisq(1), abs2.(z))
    return CoefTable(
        hcat(co, se, z, pvalue),
        ["Coef.", "Std. Error", "z", "Pr(>|z|)"],
        coefnames(m),
        4, # pvalcol
        3, # teststatcol
    )
end

"""
    _check_nAGQ(m::GeneralizedLinearMixedModel, nAGQ)

Throw an `ArgumentError` unless `nAGQ`-point adaptive Gauss-Hermite quadrature
is available for `m`, i.e. unless `nAGQ == 1` or `m` has a single, scalar random-effects term.
"""
function _check_nAGQ(m::GeneralizedLinearMixedModel, nAGQ)
    nAGQ == 1 && return nothing
    reterms = m.LMM.reterms
    if length(reterms) != 1 || vsize(only(reterms)) != 1
        throw(
            ArgumentError(
                "nAGQ > 1 requires a single, scalar random-effects term, e.g. (1 | g)"
            ),
        )
    end
    return nothing
end

"""
    deviance(m::GeneralizedLinearMixedModel{T}, nAGQ=1)::T where {T}

Return the deviance of `m` evaluated by the Laplace approximation (`nAGQ=1`)
or `nAGQ`-point adaptive Gauss-Hermite quadrature.
Adaptive Gauss-Hermite quadrature with `nAGQ > 1` is only available for models
with a single, scalar random-effects term.

If the distribution `D` does not have a scale parameter the Laplace approximation
is the squared length of the conditional modes, ``u``, plus the logarithm of the
determinant of ``Λ'Z'WZΛ + I``, plus the sum of the squared deviance residuals.

For distributions with a dispersion parameter ``ϕ``, the Laplace approximation is
negative twice the conditional log-likelihood of the response, plus the squared length of
the conditional modes divided by ϕ, plus the same log-determinant. The value of ϕ is the
one returned by [`dispersion`](@ref) and is also used by `loglikelihood`, so the three
always agree.
"""
function StatsAPI.deviance(m::GeneralizedLinearMixedModel{T}, nAGQ=1) where {T}
    nAGQ == 1 && return _laplace_deviance(m)
    _check_nAGQ(m, nAGQ)
    return _agq_deviance(m, nAGQ)
end

StatsAPI.deviance(m::GeneralizedLinearMixedModel) = deviance(m, m.optsum.nAGQ)

"""
    _laplace_deviance(m::GeneralizedLinearMixedModel)

Internal Laplace-approximation deviance (equivalent to AGQ with `nAGQ == 1`)
used as the NLopt/PRIMA objective when fitting with the Laplace approximation.

For families without a dispersion parameter this is
`sum(devresid) + sum(u²) + logdet(m)`. For dispersion families it is

    -2 · Σ loglik_obs(d, yᵢ, μᵢ, wᵢ, ϕ) + sum(u²)/ϕ + logdet(m)

(for frequency weights; for precision weights, the summands are
`loglik_obs(d, yᵢ, μᵢ, 1, ϕ/wᵢ)`).

Note the `1/ϕ` on the penalty: `u ~ N(0, ϕI)` under this package's relative
covariance parameterization (see [`deviance!`](@ref)), so `sum(u²)` is on the ϕ
scale too. Specializing the expression to `Normal` with an identity link recovers
`objective(::LinearMixedModel)` for precision weights or no prior weights, which is the check
that fixes the normalization.

The two expressions are not interchangeable: for families without a dispersion
parameter, the first omits the saturated log-likelihood, a constant which is zero for
Bernoulli but not for e.g. Poisson.
"""
function _laplace_deviance(m::GeneralizedLinearMixedModel{T}) where {T}
    uss = sum(u -> sum(abs2, u), m.u)
    ld = logdet(m)
    if dispersion_parameter(m)
        ϕ = _dispersion(m)
        return T(-2 * _loglik_data(m, ϕ) + uss / ϕ + ld)
    end
    return T(sum(m.resp.devresid) + ld + uss)
end

"""
    _dispersion(m::GeneralizedLinearMixedModel{T})

The value of ϕ used by the objective, the log-likelihood and [`dispersion`](@ref).

Families without a dispersion parameter give `one(T)`. Otherwise there are three
regimes, checked in this order:

  - `!isnothing(m.optsum.sigma)` — ϕ is fixed a priori at `sigma^2` and is not
    estimated at all, exactly as `optsum.sigma` fixes σ for a
    [`LinearMixedModel`](@ref).
  - `isnothing(m.ϕ[])` — ϕ is plugged in from the Pearson moment estimator
    `(Σᵢ wrkwtᵢ · wrkresidᵢ² + ‖u‖²) / n` at the current state, see
    [`_pearson_pwrss`](@ref) and [`_dispersion_denom`](@ref). This is the `fast=true` regime, and it is what every
    dispersion fit did before ϕ became an outer parameter.
  - otherwise — ϕ is a free parameter of the outer optimization and `m.ϕ[]` is
    its current value. This is the `fast=false` regime.

The latter two coincide only for `Normal`: there `pwrss/n` really is the
conditional MLE of ϕ, so the outer optimization just rediscovers it. For
`InverseGaussian` the conditional MLE replaces the Pearson statistic by the deviance
residuals, `(Σᵢ devresidᵢ + ‖u‖²) / n`, and for `Gamma` it solves a digamma
equation. The free parameter converges to that instead — the moment estimator is then
a genuinely different (and lme4-compatible) answer.

In every case ϕ does not affect the conditional modes; see [`deviance!`](@ref).
"""
function _dispersion(m::GeneralizedLinearMixedModel{T}) where {T}
    dispersion_parameter(m) || return one(T)
    σ = m.optsum.sigma
    isnothing(σ) || return T(abs2(σ))
    ϕ = m.ϕ[]
    isnothing(ϕ) && return max(_pearson_pwrss(m) / _dispersion_denom(m), eps(T))
    return max(ϕ, eps(T))
end

"""
    _pearson_pwrss(m::GeneralizedLinearMixedModel)

The Pearson chi-square statistic plus the penalty, `Σᵢ wrkwtᵢ · wrkresidᵢ² + ‖u‖²`,
evaluated at the current `β`, `u` and hence `μ`.  `wrkwtᵢ · wrkresidᵢ²` is
`wtᵢ (yᵢ - μᵢ)² / V(μᵢ)`, the squared Pearson residual.

At the PIRLS fixed point this equals [`pwrss`](@ref), but elsewhere it does not:
`pwrss` is the residual of the working LMM, which is re-minimized over `u` and `β`
every time the working weights are installed.  Using it for the plug-in ϕ would make
the objective at a trial `u` (in PIRLS step-halving, say) depend on a different `u`.
"""
function _pearson_pwrss(m::GeneralizedLinearMixedModel{T}) where {T}
    wrkwt, wrkresid = m.resp.wrkwt, m.resp.wrkresid
    pearson = sum(
        i -> wrkwt[i] * abs2(wrkresid[i]), eachindex(wrkwt, wrkresid); init=zero(T)
    )
    return pearson + sum(u -> sum(abs2, u), m.u)
end

"""
    _dispersion_denom(m::GeneralizedLinearMixedModel)

The denominator of the plug-in estimate of ϕ.

This is the sum of the prior weights if they are frequency weights, for which a response
with weight `w` contributes `w` times the log-likelihood of a single observation.
It is `nobs(m)` for precision weights and for a model without prior weights.
"""
function _dispersion_denom(m::GeneralizedLinearMixedModel{T}) where {T}
    return _has_freqwts(m) ? sum(m.wt) : T(nobs(m))
end

_has_freqwts(m::GeneralizedLinearMixedModel) = !isempty(m.wt) && m.weighttype == :frequency

"""
    _agq_deviance(m::GeneralizedLinearMixedModel, nAGQ)

Internal adaptive Gauss-Hermite quadrature deviance, used as the NLopt/PRIMA
objective for `nAGQ > 1`.

For dispersion families ϕ comes from [`_dispersion`](@ref) and enters in three
places, all of which reduce to no-ops when ϕ ≡ 1:

  - the per-group integrand is `D_g(u) = (u² + Σ_{i∈g} devresid_i(u))/ϕ`, the
    whole penalized quantity on the ϕ scale rather than just the data part;
  - the quadrature nodes are spaced by `√ϕ / L.diag`, since the conditional
    standard deviation of `u` given `y` carries the same ϕ as the prior;
  - the μ-independent normaliser is
    `Cϕ = -2·Σ loglik_obs(d, yᵢ, μᵢ, wᵢ, ϕ) - sum(devresid)/ϕ + nᵤ·log ϕ`,
    computed once at the mode. The trailing `nᵤ·log ϕ` compensates exactly for
    the `√ϕ` in the node spacing, which would otherwise contribute `-nᵤ·log ϕ`
    through the `sum(log, sd)` Jacobian term.

The AGQ deviance is then `sum(D_g(û)) - 2·(sum(log,mult) + sum(log,sd)) + Cϕ`.
For non-dispersion families ϕ ≡ 1 and Cϕ ≡ 0, reducing to the prior formula.

By construction `_agq_deviance(m, 1) == _laplace_deviance(m)` (the Laplace
approximation *is* AGQ with n=1); that identity is what pins down the constants
above and is checked in the test suite.
"""
function _agq_deviance(m::GeneralizedLinearMixedModel{T}, nAGQ) where {T}
    u = vec(first(m.u))
    u₀ = vec(first(m.u₀))
    copyto!(u₀, u)
    ra = RaggedArray(m.resp.devresid, first(m.LMM.reterms).refs)

    has_disp = dispersion_parameter(m)
    ϕ = _dispersion(m)
    # Cϕ is the μ-independent part of -2·Σ loglik_obs(d, y, μ, w, ϕ); the
    # identity -2·loglik_obs = devresid/ϕ + c(y, w, ϕ) lets us evaluate it
    # once at the mode and treat it as constant across quadrature nodes. For
    # non-dispersion families we keep Cϕ = 0 so existing nAGQ>1 fits are
    # unchanged (Binomial/Poisson would otherwise pick up a constant
    # saturated-likelihood term that the historical formula dropped).
    Cϕ = if has_disp
        T(-2 * _loglik_data(m, ϕ) - sum(m.resp.devresid) / ϕ +
          length(u) * log(ϕ))
    else
        zero(T)
    end

    # devc0_g = (u_g² + Σ_{i∈g} devresid_i)/ϕ  at u = û (`sum!` on a RaggedArray
    # accumulates into its target)
    devc0 = sum!(map!(abs2, m.devc0, u), ra)
    has_disp && (devc0 ./= ϕ)

    # the conditional sd of u given y is √ϕ/L.diag; the √ϕ is undone by the
    # nᵤ·log ϕ carried in Cϕ above
    sd = map!(inv, m.sd, first(m.LMM.L).diag)
    has_disp && (sd .*= sqrt(ϕ))
    mult = fill!(m.mult, 0)
    devc = m.devc
    for (z, w) in GHnorm(nAGQ)
        if !iszero(w)
            if iszero(z)
                mult .+= w
            else
                @. u = u₀ + z * sd
                updateη!(m)
                sum!(map!(abs2, devc, u), ra)
                has_disp && (devc ./= ϕ)
                @. mult += exp((abs2(z) + devc0 - devc) / 2) * w
            end
        end
    end
    copyto!(u, u₀)
    updateη!(m)
    return sum(devc0) - 2 * (sum(log, mult) + sum(log, sd)) + Cϕ
end

fixef(m::GeneralizedLinearMixedModel) = m.β

function fixef!(v::AbstractVector{Tv}, m::GeneralizedLinearMixedModel{T}) where {Tv,T}
    return copyto!(fill!(v, -zero(Tv)), m.β)
end

objective(m::GeneralizedLinearMixedModel) = deviance(m)

"""
    GLM.wrkresp!(v::AbstractVector{T}, resp::GLM.GlmResp{AbstractVector{T}})

A copy of a method from GLM that generalizes the types in the signature
"""
function GLM.wrkresp!(
    v::AbstractVector{T}, r::GLM.GlmResp{Vector{T}}
) where {T<:AbstractFloat}
    v .= r.eta .+ r.wrkresid
    isempty(r.offset) && return v
    return v .-= r.offset
end

"""
    deviance!(m::GeneralizedLinearMixedModel, nAGQ=1)

Update `m.η`, `m.μ`, etc., install the working response and working weights in
`m.LMM`, update `m.LMM.A` and `m.LMM.R`, then evaluate the `deviance`.

Note that PIRLS itself does not depend on ϕ. Under the covariance parameterization
this package uses, `θ` is *relative* to the scale parameter — `Var(b) = ϕΛΛ'`, i.e.
`u ~ N(0, ϕI)`, matching [`LinearMixedModel`](@ref) and the `σ` factor in
[`σs`](@ref) — so the penalized objective is `(Σᵢ wᵢrᵢ² + ‖u‖²)/ϕ` and the `1/ϕ`
factors straight out of the minimization over `u`. ϕ enters the deviance, not the
conditional modes.
"""
function deviance!(m::GeneralizedLinearMixedModel, nAGQ=1)
    updateη!(m)
    GLM.wrkresp!(m.LMM.y, m.resp)
    reweight!(m.LMM, m.resp.wrkwt)
    return deviance(m, nAGQ)
end

"""
    dispersion(m::MixedModel, sqr::Bool=false)

Return the estimate of the scale parameter σ = √ϕ or, if `sqr` is `true`, of the
dispersion parameter ϕ = σ².

For a [`LinearMixedModel`](@ref), these are the residual standard deviation and variance.

For a [`GeneralizedLinearMixedModel`](@ref) without a dispersion parameter, the value is 1.
Otherwise, ϕ is

  - the value specified with the `σ` keyword argument, if any,
  - the maximum-likelihood estimate from optimizing ϕ jointly with β and θ, if the model was
    fit with `fast=false`, or
  - the Pearson moment estimate, if the model was fit with `fast=true`. This is the sum of
    the squared Pearson residuals and the squared length of the conditional modes, `u`,
    divided by the number of observations (by the sum of the weights for frequency weights).

See also [`sdest`](@ref), [`varest`](@ref).
"""
function GLM.dispersion(m::GeneralizedLinearMixedModel{T}, sqr::Bool=false) where {T}
    dispersion_parameter(m) || return one(T)
    # Either the Pearson moment estimator pwrss/n (which matches lme4's `sigma()`
    # and the LMM convention at `varest(::LinearMixedModel)`) or the free outer
    # parameter, depending on how the model was fit.  See `_dispersion`.
    s2 = _dispersion(m)
    return sqr ? s2 : sqrt(s2)
end

"""
    _has_dispersion(d::Distribution)

Return `true` for the families for which a GLMM has a dispersion parameter ϕ.

This is stricter than `GLM.dispersion_parameter(d)`, which is `true` for every family
that is not explicitly excluded, including `Geometric` and `NegativeBinomial`.
Their log-likelihood (`GLM.loglik_obs`) does not depend on ϕ, so estimating one
as though they were scale families yields a meaningless objective.
"""
_has_dispersion(::Distribution) = false
_has_dispersion(::Union{Gamma,InverseGaussian,Normal}) = true

GLM.dispersion_parameter(m::GeneralizedLinearMixedModel) = _has_dispersion(m.resp.d)

# follow GLM.jl in what counts as a dispersion parameter, so that the degrees of freedom
# are comparable between a GLM and a GLMM (cf. `lrtest`). This differs from
# `dispersion_parameter(m)` for e.g. `NegativeBinomial`.
function StatsAPI.dof(m::GeneralizedLinearMixedModel)
    return rank(m) + length(m.LMM.parmap) + dispersion_parameter(m.resp.d)
end

Distributions.Distribution(m::GeneralizedLinearMixedModel{T,D}) where {T,D} = D

function StatsAPI.fit(
    ::Type{GeneralizedLinearMixedModel},
    f::FormulaTerm,
    tbl,
    d::Distribution=Normal(),
    l::Link=canonicallink(d);
    kwargs...,
)
    return fit(GeneralizedLinearMixedModel, f, columntable(tbl), d, l; kwargs...)
end

function StatsAPI.fit(
    ::Type{GeneralizedLinearMixedModel},
    f::FormulaTerm,
    tbl::Tables.ColumnTable,
    d::Distribution,
    l::Link=canonicallink(d);
    weights=[],
    wts=nothing,
    contrasts=Dict{Symbol,Any}(),
    offset=[],
    amalgamate=true,
    RFPthreshold=1000,
    sortlevels=true,
    densethreshold=0.25,
    σ=nothing,
    weighttype::Symbol=:frequency,
    fit_kwargs...,
)
    return fit!(
        GeneralizedLinearMixedModel(
            f, tbl, d, l; weights, wts, offset, contrasts, amalgamate, RFPthreshold,
            sortlevels, densethreshold, σ, weighttype,
        );
        fit_kwargs...,
    )
end

"""
    glmm(args...; kwargs...)

Convenience wrapper for `fit(GeneralizedLinearMixedModel, args...; kwargs...)`.

See [`GeneralizedLinearMixedModel`](@ref) and [`fit!`](@ref) for more information.
"""
glmm(args...; kwargs...) = fit(GeneralizedLinearMixedModel, args...; kwargs...)

function StatsAPI.fit(
    ::Type{MixedModel},
    f::FormulaTerm,
    tbl,
    d::Distribution,
    l::Link=canonicallink(d);
    kwargs...,
)
    return fit(GeneralizedLinearMixedModel, f, tbl, d, l; kwargs...)
end

"""
    fit!(m::GeneralizedLinearMixedModel; fast=false, nAGQ=1,
                                         verbose=false, progress=true,
                                         init_from_lmm=Set())

Optimize the objective function for `m`.

When `fast` is `true` a potentially much faster but slightly less accurate algorithm, in
which `pirls!` optimizes both the random effects and the fixed-effects parameters,
is used.

If `progress` is `true`, the default, a `ProgressMeter.ProgressUnknown` counter is displayed.
during the iterations to minimize the deviance.  There is a delay before this display is initialized
and it may not be shown at all for models that are optimized quickly.

If `verbose` is `true`, then both the intermediate results of both the nonlinear optimization and PIRLS are also displayed on standard output.

By default, the starting values for model fitting are taken from a (non mixed,
i.e. marginal ) GLM fit for β and from `m.optsum.initial` for θ. Experience with larger datasets (many thousands of
observations and/or hundreds of levels of the grouping variables) has suggested
that fitting a (Gaussian) linear mixed model on the untransformed data may
provide better starting values and thus overall faster fits even though an
entire LMM must be fit before the GLMM can be fit. `init_from_lmm` can be used
to specify which starting values from an LMM to use. Valid options are any
collection (array, set, etc.) containing one or more of `:β` and `:θ`, the
default is the empty set.

!!! note
    Initializing from an LMM requires fitting the entire LMM first, so when
    `progress=true`, there will be two progress bars: first for the LMM, then
    for the GLMM.

!!! warning
    The `init_from_lmm` functionality is experimental and may change or be removed entirely
    without being considered a breaking change.
"""
function StatsAPI.fit!(
    m::GeneralizedLinearMixedModel{T};
    verbose::Bool=false,
    fast::Bool=false,
    nAGQ::Integer=1,
    progress::Bool=true,
    init_from_lmm=Set(),
    backend::Symbol=m.optsum.backend,
    optimizer::Symbol=m.optsum.optimizer,
) where {T}
    lm = m.LMM
    optsum = lm.optsum

    issubset(init_from_lmm, [:θ, :β]) ||
        throw(ArgumentError("Invalid parameter selection for init_from_lmm"))
    _check_nAGQ(m, nAGQ)

    if optsum.feval > 0
        throw(ArgumentError("This model has already been fitted. Use refit!() instead."))
    end

    disp = dispersion_parameter(m)

    if all(==(first(m.y)), m.y)
        throw(ArgumentError("The response is constant and thus model fitting has failed"))
    end

    β = copy(m.β)
    # start from `optsum.initial`, which may differ from the current `m.θ`, e.g. after the
    # constructor fell back to small initial variances or when it was set by the user;
    # it must be read before the LMM fit below, whose `unfit!` resets it
    θ = copy(optsum.initial)
    length(θ) == length(m.θ) || throw(
        DimensionMismatch("length(m.optsum.initial) must equal the number of θ parameters")
    )

    if !isempty(init_from_lmm)
        # fit the LMM to the working response and weights at u = 0, not to those at the
        # conditional modes at the initial θ, which `_initial_pirls!` leaves behind
        foreach(u -> fill!(u, zero(T)), m.u)
        updateη!(m)
        GLM.wrkresp!(lm.y, m.resp)
        reweight!(lm, m.resp.wrkwt)
        fit!(lm; progress)
        :θ in init_from_lmm && copyto!(θ, lm.θ)
        :β in init_from_lmm && copyto!(β, lm.β)
        unfit!(lm)
    end

    # ϕ is a free parameter of the outer optimization only for `fast=false` fits
    # of a dispersion family whose ϕ is not fixed a priori; otherwise it is
    # plugged in from pwrss/n or taken from `optsum.sigma`.  Clearing it here
    # rather than relying on the constructor keeps `refit!` honest when the same
    # model is refit with a different `fast`.
    m.ϕ[] = nothing
    estimate_ϕ = disp && isnothing(optsum.sigma)
    if fast
        # PIRLS optimizes β too, starting from `m.β`
        copyto!(m.β, β)
        optsum.initial = θ
    else
        optsum.initial = vcat(β, θ)
        if estimate_ϕ
            # a plug-in evaluation at the starting β/θ gives a much better
            # starting ϕ than any fixed constant would
            pirls!(setβθ!(m, optsum.initial), false, verbose)
            # only a starting value, so `pwrss` rather than the state-based
            # plug-in of `_dispersion`: the two differ slightly here (PIRLS ran
            # with β fixed, `pwrss` also minimizes over β), and the free-ϕ
            # optimum is sensitive enough to its start to make that visible
            m.ϕ[] = max(pwrss(m) / _dispersion_denom(m), eps(T))
            optsum.initial = vcat(optsum.initial, log(m.ϕ[]))
        end
    end
    optsum.final = copy(optsum.initial)

    optsum.fast = fast
    optsum.backend = backend
    optsum.optimizer = optimizer

    xmin, fmin = optimize!(m; progress, fast, verbose, nAGQ)

    θopt = if length(xmin) == length(θ)
        xmin
    else
        view(xmin, (length(β) + 1):(length(β) + length(θ)))
    end
    rectify!(m)                      # flip signs of columns of m.λ elements with negative diagonal els
    getθ!(θopt, m)                   # use the rectified values in xmin

    ## check if very small parameter values bounded below by zero can be set to zero
    xmin_ = copy(xmin)
    # neither β nor log ϕ is bounded, so small values must not be set to zero;
    # for log ϕ, this would set ϕ to 1, not to 0
    lb = fast ? lowerbd(m) : vcat(fill(T(-Inf), length(β)), lowerbd(m))
    isnothing(m.ϕ[]) || (lb = vcat(lb, T(-Inf)))
    for i in eachindex(xmin_)
        if iszero(lb[i]) && zero(T) < xmin_[i] < optsum.xtol_zero_abs
            xmin_[i] = zero(T)
        end
    end
    if xmin ≠ xmin_
        if (zeroobj = objective!(m, xmin_; nAGQ, fast, verbose)) ≤
            (fmin + optsum.ftol_zero_abs)
            fmin = zeroobj
            copyto!(xmin, xmin_)
            push!(optsum.fitlog, (; θ=copy(xmin), objective=fmin, status=:ok))
        end
    end

    ## ensure that the parameter values saved in m are xmin
    objective!(m, xmin; fast, verbose, nAGQ)
    optsum.final = xmin
    optsum.fmin = fmin
    optsum.nAGQ = nAGQ
    return m
end

"""
    fitted(m::MixedModel)

Return the fitted values, i.e. the estimated conditional mean of the response given the
random effects evaluated at their conditional modes.

For a [`GeneralizedLinearMixedModel`](@ref), these are on the scale of the response and not
of the linear predictor.

See also [`predict`](@ref).
"""
StatsAPI.fitted(m::GeneralizedLinearMixedModel) = m.resp.mu

function GeneralizedLinearMixedModel(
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

function GeneralizedLinearMixedModel(
    f::FormulaTerm,
    tbl,
    d::Distribution,
    l::Type;
    kwargs...,
)
    return throw(ArgumentError("Expected a Link instance (`$l()`), got a type (`$l`)."))
end

function GeneralizedLinearMixedModel(
    f::FormulaTerm,
    tbl,
    d::Distribution,
    l::Link=canonicallink(d);
    kwargs...,
)
    return GeneralizedLinearMixedModel(
        f, Tables.columntable(tbl), d, l; kwargs...
    )
end

function GeneralizedLinearMixedModel(
    f::FormulaTerm,
    tbl::Tables.ColumnTable,
    d::Normal,
    l::IdentityLink;
    kwargs...,
)
    return throw(
        ArgumentError("use LinearMixedModel for Normal distribution with IdentityLink")
    )
end

function GeneralizedLinearMixedModel(
    f::FormulaTerm,
    tbl::Tables.ColumnTable,
    d::Distribution,
    l::Link=canonicallink(d);
    weights=[],
    wts=nothing,
    offset=[],
    σ=nothing,
    weighttype::Symbol=:frequency,
    lmm_kwargs...,
)
    if wts !== nothing
        Base.depwarn(
            "`wts` keyword argument is deprecated, use `weights` instead",
            :GeneralizedLinearMixedModel,
        )
        weights = wts
    end

    if isa(d, Binomial) && isempty(weights)
        d = Bernoulli()
    end
    (isa(d, Normal) && isa(l, IdentityLink)) && throw(
        ArgumentError("use LinearMixedModel for Normal distribution with IdentityLink")
    )
    if !isnothing(σ) && !_has_dispersion(d)
        throw(
            ArgumentError(
                "σ can only be fixed a priori for a family with a dispersion parameter"
            ),
        )
    end

    if weighttype ∉ (:frequency, :precision)
        throw(
            ArgumentError("weighttype must be :frequency or :precision, got :$weighttype")
        )
    end
    if weighttype == :precision
        _has_dispersion(d) || throw(
            ArgumentError(
                "precision weights require a family with a dispersion parameter"
            ),
        )
        all(>(0), weights) ||
            throw(ArgumentError("precision weights must be positive"))
    end

    # σ rides along in `optsum.sigma`, the same slot `LinearMixedModel` uses for
    # a fixed residual standard deviation
    LMM = LinearMixedModel(f, tbl; weights, σ, lmm_kwargs...)
    y = copy(LMM.y)
    # the sqrtwts field must be the correct length and type but we don't know those
    # until after the model is constructed if wt is empty.  Because a LinearMixedModel
    # type is immutable, another one must be created.
    if isempty(weights)
        LMM = LinearMixedModel(
            LMM.formula,
            LMM.reterms,
            LMM.Xymat,
            LMM.feterm,
            fill!(similar(y), 1),
            LMM.parmap,
            LMM.dims,
            LMM.A,
            LMM.L,
            LMM.optsum,
        )
    end
    X = fullrankx(LMM.feterm)
    # `L` is not updated here: `deviance!(res, 1)` below updates it after installing the
    # working weights, inside the `try` that falls back to small initial variances.
    # fit a glm to the fixed-effects only
    T = eltype(LMM.Xymat)
    # newer versions of GLM (>1.8.0) have a kwarg dropcollinear=true
    # which creates problems for the empty fixed-effects case during fitting
    # so just don't allow fitting
    # XXX unfortunately, this means we have double-rank deficiency detection
    # TODO: construct GLM by hand so that we skip collinearity checks
    # TODO: extend this so that we never fit a GLM when initializing from LMM
    dofit = size(X, 2) != 0 # GLM.jl kwarg
    wtkwarg = pkgversion(GLM) >= v"1.9.1" ? :weights : :wts
    weights = convert(Vector{T}, weights)
    gl = glm(X, y, d, l;
        wtkwarg => pkgversion(GLM) >= v"1.9.1" ? FrequencyWeights(weights) : weights,
        dofit,
        :offset => convert(Vector{T}, offset))
    β = dofit ? coef(gl) : T[]
    u = [fill(zero(eltype(y)), vsize(t), nlevs(t)) for t in LMM.reterms]
    # vv is a template vector used to initialize fields for AGQ
    # it is empty unless there is a single random-effects term
    vv = length(u) == 1 ? vec(first(u)) : similar(y, 0)

    res = GeneralizedLinearMixedModel{T,typeof(d)}(
        LMM,
        β,
        copy(β),
        LMM.θ,
        Ref{Union{T,Nothing}}(nothing),   # ϕ: free only if `fit!` says so
        copy.(u),
        u,
        zero.(u),
        gl.rr,
        similar(y),
        weights,
        weighttype,
        similar(vv),
        similar(vv),
        similar(vv),
        similar(vv),
    )

    return _initial_pirls!(res)
end

"""
    _initial_pirls!(m::GeneralizedLinearMixedModel)

Run PIRLS for the random effects of `m` at the initial parameter vector `m.optsum.initial`,
with `β` held fixed, as the first evaluation of the objective in [`fit!`](@ref) does. This
also installs the working response and weights in `m.LMM`.

If this fails with a `PosDefException`, warn and set the nonzero elements of
`m.optsum.initial` (and `m.optsum.final`) to `1e-8`, i.e. start from very small variances.
A full PIRLS run rather than a single evaluation of the deviance at `u = 0` is needed to
detect failures in later PIRLS iterations.
For a constant response, nothing is evaluated: there is no point and this may even fail.
"""
function _initial_pirls!(m::GeneralizedLinearMixedModel)
    y = m.resp.y
    all(==(first(y)), y) && return m
    optsum = m.optsum
    setθ!(m, optsum.initial)
    try
        pirls!(m, false)        # starts from u = 0
    catch ex
        ex isa PosDefException || rethrow()
        @warn "Evaluation at default initial parameter vector failed, " *
            "initializing to very small variances. This may result in long " *
            "model fitting times. You will probably also need to use " *
            "`init_from_lmm=[:β, :θ]` in order to fit the model."
        optsum.initial[optsum.initial .!= 0] .= 1e-8
        copyto!(optsum.final, optsum.initial)
    end
    return m
end

function Base.getproperty(m::GeneralizedLinearMixedModel, s::Symbol)
    if s == :theta
        m.θ
    elseif s == :coef
        coef(m)
    elseif s == :beta
        m.β
    elseif s == :βs || s == :betas
        βs(m)
    elseif s == :objective
        objective(m)
    elseif s ∈ (:σ, :sigma)
        sdest(m)
    elseif s == :σs || s == :sigmas
        σs(m)
    elseif s == :σρs || s == :sigmarhos
        σρs(m)
    elseif s == :corr
        vcov(m; corr=true)
    elseif s == :vcov
        vcov(m; corr=false)
    elseif s == :stderror
        stderror(m)
    elseif s == :pvalues
        ccdf.(Chisq(1), abs2.(coef(m) ./ stderror(m)))
    elseif s == :y
        m.resp.y
    elseif !hasfield(GeneralizedLinearMixedModel, s) && s ∈ propertynames(m.LMM, true)
        # automatically delegate as much as possible to the internal local linear approximation
        # NB: properties that depend on the fixed effects or the dispersion must be handled
        # above because the LMM's values for these differ from those of the GLMM
        # NB: the !hasfield call has to be first since we're calling getproperty() with m.LMM...
        getproperty(m.LMM, s)
    else
        getfield(m, s)
    end
end

# this copy behavior matches the implicit copy behavior
# for LinearMixedModel. So this is then different than m.θ,
# which returns a reference to the same array
getθ(m::GeneralizedLinearMixedModel) = copy(m.θ)
getθ!(v::AbstractVector{T}, m::GeneralizedLinearMixedModel{T}) where {T} = copyto!(v, m.θ)

StatsAPI.islinear(m::GeneralizedLinearMixedModel) = isa(GLM.Link(m), GLM.IdentityLink)

GLM.Link(m::GeneralizedLinearMixedModel) = GLM.Link(m.resp)

function StatsAPI.loglikelihood(m::GeneralizedLinearMixedModel{T}) where {T}
    # The deviance adds the terms for the random effects to those for the data.
    # These terms depend on nAGQ.
    dev = deviance(m)
    # With a dispersion parameter, the data terms in the deviance are already
    # -2 * _loglik_data(m, ϕ); otherwise they are the deviance residuals and ϕ is 1.
    dispersion_parameter(m) && return -dev / 2
    return _loglik_data(m, one(T)) - (dev - sum(m.resp.devresid)) / 2
end

_loglik_data(m::GeneralizedLinearMixedModel, ϕ) = _loglik_data(m.resp, ϕ, m.weighttype)

function _loglik_data(r::GLM.GlmResp, ϕ, weighttype::Symbol=:frequency)
    # Sum of GLM.loglik_obs(d, yᵢ, μᵢ, wᵢ, ϕ) for frequency weights and of
    # GLM.loglik_obs(d, yᵢ, μᵢ, 1, ϕ / wᵢ) for precision weights; covers Gaussian/Gamma/IG with a
    # profiled ϕ as well as Bernoulli/Binomial/Poisson where ϕ is ignored.
    accum = zero(eltype(r.mu))
    y = r.y
    mu = r.mu
    wts = r.wts
    d = r.d
    if length(wts) == length(y) && weighttype == :precision
        @inbounds for i in eachindex(y, mu, wts)
            accum += GLM.loglik_obs(d, y[i], mu[i], 1, ϕ / wts[i])
        end
    elseif length(wts) == length(y)
        @inbounds for i in eachindex(y, mu, wts)
            accum += GLM.loglik_obs(d, y[i], mu[i], wts[i], ϕ)
        end
    else
        @inbounds for i in eachindex(y, mu)
            accum += GLM.loglik_obs(d, y[i], mu[i], 1, ϕ)
        end
    end
    return accum
end

"""
    lowerbd(m::GeneralizedLinearMixedModel)

Return the vector of _canonical_ lower bounds on the parameters, `θ`.

Note that this method does not distinguish between constrained optimization and
unconstrained optimization with post-fit canonicalization.
"""
lowerbd(m::GeneralizedLinearMixedModel) = lowerbd(m.LMM)

"""
    pwrss(m::GeneralizedLinearMixedModel)

The penalized, weighted residual sum-of-squares for the working LMM at the
current PIRLS state. Equal to `Σ wrkwtᵢ · wrkresidᵢ² + Σⱼ ‖uⱼ‖²` after PIRLS
converges, so `pwrss(m) - sum(abs2, u)` is then the Pearson chi-square contribution
used to estimate the dispersion parameter.  (The plug-in estimate itself is
computed from the current state, which also holds away from the PIRLS fixed point.)

This holds regardless of how ϕ is being estimated, since PIRLS does not depend on
ϕ (see [`deviance!`](@ref)). For a model fit with `fast=false` and a dispersion
family and no prior weights, comparing `pwrss(m) / nobs(m)` against [`dispersion`](@ref) contrasts the
moment estimator with the conditional MLE that the outer optimization finds.
"""
pwrss(m::GeneralizedLinearMixedModel) = pwrss(m.LMM)

# Base.Fix1 doesn't forward kwargs
function objective!(m::GeneralizedLinearMixedModel; fast=false, kwargs...)
    return x -> _objective!(m, x, Val(fast); kwargs...)
end

function objective!(m::GeneralizedLinearMixedModel{T}, x; fast=false, kwargs...) where {T}
    return _objective!(m, x, Val(fast); kwargs...)
end

# normally, it doesn't make sense to move a simple branch to dispatch
# HOWEVER, this winds up getting called in optimization a lot and
# moving this to a realization here allows us to avoid dynamic dispatch on setθ! / setθβ!
function _objective!(
    m::GeneralizedLinearMixedModel{T}, x, ::Val{true}; nAGQ=1, verbose=false
) where {T}
    pirls!(setθ!(m, x), true, verbose)
    return nAGQ == 1 ? _laplace_deviance(m) : _agq_deviance(m, nAGQ)
end

function _objective!(
    m::GeneralizedLinearMixedModel{T}, x, ::Val{false}; nAGQ=1, verbose=false
) where {T}
    pirls!(setβθ!(m, x), false, verbose)
    return nAGQ == 1 ? _laplace_deviance(m) : _agq_deviance(m, nAGQ)
end

function Base.propertynames(m::GeneralizedLinearMixedModel, private::Bool=false)
    return (
        :A,
        :L,
        :theta,
        :beta,
        :coef,
        :βs,
        :betas,
        :λ,
        :σ,
        :sigma,
        :X,
        :y,
        :objective,
        :σρs,
        :sigmarhos,
        :σs,
        :sigmas,
        :corr,
        :vcov,
        :stderror,
        :pvalues,
        :PCA,
        :rePCA,
        (
            if private
                fieldnames(GeneralizedLinearMixedModel)
            else
                (:LMM, :β, :θ, :b, :u, :resp, :wt)
            end
        )...,
    )
end

"""
    pirls!(m::GeneralizedLinearMixedModel)

Use Penalized Iteratively Reweighted Least Squares (PIRLS) to determine the conditional
modes of the random effects.

When `varyβ` is true both `u` and `β` are optimized with PIRLS.  Otherwise only `u` is
optimized and `β` is held fixed.

Passing `verbose = true` provides verbose output of the iterations.
"""
function pirls!(
    m::GeneralizedLinearMixedModel{T},
    varyβ=false,
    verbose=false;
    maxiter::Integer=m.LMM.optsum.pirls_maxiter,
    maxhalfstep::Integer=m.LMM.optsum.pirls_maxhalfstep,
    ftol_rel::Real=m.LMM.optsum.pirls_ftol_rel,
    ftol_abs::Real=m.LMM.optsum.pirls_ftol_abs,
) where {T}
    u₀ = m.u₀
    u = m.u
    β = m.β
    β₀ = m.β₀
    lm = m.LMM
    for j in eachindex(u)         # start from u all zeros
        copyto!(u₀[j], fill!(u[j], 0))
    end
    if varyβ
        copyto!(β₀, β)
        Llast = last(lm.L)
        pp1 = size(Llast, 1)
        Ltru = view(Llast, pp1, 1:(pp1 - 1)) # name read as L'u
    end
    # slack for the first step; `abs` because for a family with a dispersion
    # parameter the objective contains -2 loglik, which is negative whenever the
    # densities exceed 1, and scaling a negative obj₀ up would tighten the bound
    obj₀ = deviance!(m)
    obj₀ += abs(obj₀) * 1.0e-4
    if verbose
        print("varyβ = ", varyβ, ", obj₀ = ", obj₀)
        if varyβ
            print(", β = ")
            show(β)
        end
        println()
    end
    for iter in 1:maxiter
        varyβ && ldiv!(adjoint(feL(m)), copyto!(β, Ltru))
        ranef!(u, m.LMM, β, true) # solve for new values of u
        obj = deviance!(m)        # update GLM vecs and evaluate Laplace approx
        verbose && println(lpad(iter, 4), ": ", obj)
        nhalf = 0
        while obj > obj₀
            nhalf += 1
            if nhalf > maxhalfstep
                if iter < 2
                    throw(ErrorException("number of averaging steps > $maxhalfstep"))
                end
                break
            end
            for i in eachindex(u)
                map!(average, u[i], u[i], u₀[i])
            end
            varyβ && map!(average, β, β, β₀)
            obj = deviance!(m)
            verbose && println(lpad(nhalf, 8), ", ", obj)
        end
        if isapprox(obj, obj₀; rtol=ftol_rel, atol=ftol_abs)
            break
        end
        copyto!.(u₀, u)
        copyto!(β₀, β)
        obj₀ = obj
    end
    return m
end

"""
    ranef(m::GeneralizedLinearMixedModel; uscale=false)

Return, as a `Vector{Matrix{T}}`, the conditional modes of the random effects in model `m`.

If `uscale` is `true` the random effects are on the spherical (i.e. `u`) scale, otherwise on
the original scale.

These are the conditional modes determined by PIRLS at the current parameter values,
i.e. those used in the linear predictor.
"""
function ranef(m::GeneralizedLinearMixedModel; uscale::Bool=false)
    # the conditional modes cannot be recovered from m.LMM: its fixed-effects
    # solution need not match m.β, e.g. when β is optimized by the nonlinear optimizer
    return map(copy, uscale ? m.u : m.b)
end

LinearAlgebra.rank(m::GeneralizedLinearMixedModel) = m.LMM.feterm.rank

"""
    refit!(m::GeneralizedLinearMixedModel[, y::Vector];
           fast::Bool = m.optsum.fast,
           nAGQ::Integer = m.optsum.nAGQ,
           kwargs...)

Refit the model `m` after installing response `y`.

If `y` is omitted the current response vector is used.

If not specified, the `fast` and `nAGQ` options from the previous fit are used.
`kwargs` are the same as [`fit!`](@ref)
"""
function refit!(
    m::GeneralizedLinearMixedModel;
    fast::Bool=m.optsum.fast,
    nAGQ::Integer=m.optsum.nAGQ,
    kwargs...,
)
    return fit!(unfit!(m); fast=fast, nAGQ=nAGQ, kwargs...)
end

function refit!(m::GeneralizedLinearMixedModel, y; kwargs...)
    m_resp_y = m.resp.y
    length(y) == size(m_resp_y, 1) || throw(DimensionMismatch(""))
    copyto!(m_resp_y, y)
    return refit!(m; kwargs...)
end

"""
    setβθ!(m::GeneralizedLinearMixedModel, v)

Set the parameter vector, `:βθ`, of `m` to `v`.

`βθ` is the concatenation of the fixed-effects, `β`, and the covariance parameter, `θ`.

`v` may carry one further element, `log(ϕ)`, after `θ`.  That element is recognized
by the length of `v` alone, `length(β) + length(θ) + 1`; it makes ϕ a free parameter of
the outer optimization (see [`dispersion`](@ref)) and is only allowed for a family with
a dispersion parameter whose ϕ is not fixed a priori.  A `v` without it leaves `m.ϕ[]`
unchanged.
"""
function setβθ!(m::GeneralizedLinearMixedModel, v)
    nβ, nθ = length(m.β), length(m.θ)
    # Decided by the length of `v`, not by `m.ϕ[]`: otherwise `m.βθ = vcat(β, θ)`
    # on a model with a free ϕ would read the last element of θ as log ϕ.
    hasϕ = length(v) == nβ + nθ + 1
    if hasϕ
        dispersion_parameter(m) && isnothing(m.optsum.sigma) || throw(
            DimensionMismatch(
                "length(v) = $(length(v)) includes log(ϕ), but ϕ is not a free parameter of this model"
            ),
        )
    elseif length(v) > nβ + nθ
        throw(
            DimensionMismatch(
                "length(v) = $(length(v)), expected at most length(β) + length(θ) + 1 = $(nβ + nθ + 1)"
            ),
        )
    end
    setβ!(m, v)
    # `v` is allowed to be shorter than `nβ + nθ`: `simulate!` passes β alone
    # when θ is to be left at its current value, and relies on the resulting
    # empty view making `setθ!` a no-op.
    setθ!(m, view(v, (nβ + 1):(length(v) - hasϕ)))
    # log scale, so that the optimizer sees ϕ as unbounded and reasonably scaled
    hasϕ && (m.ϕ[] = exp(last(v)))
    return m
end

function setβ!(m::GeneralizedLinearMixedModel, v)
    β = m.β
    copyto!(β, view(v, 1:length(β)))
    return m
end

function setθ!(m::GeneralizedLinearMixedModel, v)
    setθ!(m.LMM, copyto!(m.θ, v))
    return m
end

"""
    rectify!(m::GeneralizedLinearMixedModel)

Rectify the local linear mixed model `m.LMM`, as for a `LinearMixedModel`,
and copy the rectified value of θ into `m.θ`, which is stored separately.
"""
function rectify!(m::GeneralizedLinearMixedModel)
    rectify!(m.LMM)
    getθ!(m.θ, m.LMM)
    return m
end

function Base.setproperty!(m::GeneralizedLinearMixedModel, s::Symbol, y)
    if s == :β
        setβ!(m, y)
    elseif s == :θ
        setθ!(m, y)
    elseif s == :βθ
        setβθ!(m, y)
    else
        setfield!(m, s, y)
    end
end

"""
    sdest(m::GeneralizedLinearMixedModel)

Return the estimate of √ϕ, the square root of the dispersion parameter.

For models without a dispersion parameter, this value is `missing`. This differs from `dispersion`,
which returns `1` for models without a dispersion parameter.

For Gaussian models, this parameter is often called σ.
"""
function sdest(m::GeneralizedLinearMixedModel{T}) where {T}
    return dispersion_parameter(m) ? dispersion(m, false) : missing
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    m::GeneralizedLinearMixedModel{T,D},
    est::CovarianceEstimator=SimpleCovariance(),
) where {T,D}
    if m.optsum.feval < 0
        @warn("Model has not been fit")
        return nothing
    end
    nAGQ = m.LMM.optsum.nAGQ
    println(io, "Generalized Linear Mixed Model fit by maximum likelihood (nAGQ = $nAGQ)")
    println(io, "  ", m.LMM.formula)
    println(io, "  Distribution: ", D)
    println(io, "  Link: ", Link(m))
    if dispersion_parameter(m)
        # which estimator was used is not recoverable from the printed σ, and
        # they do not agree for Gamma or InverseGaussian, so name it
        println(io, "  Dispersion parameter ϕ: ",
            if !isnothing(m.optsum.sigma)
                "fixed a priori at σ² = $(abs2(m.optsum.sigma))"
            elseif isnothing(m.ϕ[]) && _has_freqwts(m)
                "Pearson moment estimator pwrss/sum(weights)"
            elseif isnothing(m.ϕ[])
                "Pearson moment estimator pwrss/n, as in lme4's `sigma()`"
            else
                "estimated jointly with β and θ"
            end)
    end
    println(io)
    nums = Ryu.writefixed.([loglikelihood(m), deviance(m), aic(m), aicc(m), bic(m)], 4)
    fieldwd = max(maximum(textwidth.(nums)) + 1, 11)
    for label in [" logLik", " deviance", "AIC", "AICc", "BIC"]
        print(io, rpad(lpad(label, (fieldwd + textwidth(label)) >> 1), fieldwd))
    end
    println(io)
    print.(Ref(io), lpad.(nums, fieldwd))
    println(io)
    println(io)

    show(io, VarCorr(m))

    print(io, " Number of obs: $(length(m.y)); levels of grouping factors: ")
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
    io::IO,
    m::GeneralizedLinearMixedModel,
    est::CovarianceEstimator=SimpleCovariance(),
)
    return show(io, MIME("text/plain"), m, est)
end

function _check_information(::GeneralizedLinearMixedModel, expected::Bool)
    expected || throw(
        ArgumentError(
            "the observed information is not available for generalized linear mixed models"
        ),
    )
    return nothing
end

function stderror!(v::AbstractVector{T}, m::GeneralizedLinearMixedModel{T}) where {T}
    # initialize to appropriate NaN for rank-deficient case
    fill!(v, zero(T) / zero(T))

    # the inverse permutation is done here.
    # if this is changed to access the permuted
    # model matrix directly, then don't forget to add
    # in the inverse permutation
    vcovmat = vcov(m)

    for idx in 1:size(vcovmat, 1)
        v[idx] = sqrt(vcovmat[idx, idx])
    end

    return v
end

function unfit!(model::GeneralizedLinearMixedModel)
    return _initial_pirls!(_unfit_optsum!(model))
end

"""
    _paramscale(m::GeneralizedLinearMixedModel)

Return the scale of each element of `[β; θ]`, or of `[β; θ; log ϕ]` if `ϕ` is a free
parameter: the inverse of the root mean square of the column of the model matrix for `β` and
one for `θ` and `log ϕ`.
"""
function _paramscale(m::GeneralizedLinearMixedModel{T}) where {T}
    X = fullrankx(m)
    rms = [sqrt(sum(abs2, c) / length(c)) for c in eachcol(X)]
    nother = length(m.θ) + !isnothing(m.ϕ[])
    return [ifelse.(iszero.(rms), one(T), inv.(rms)); ones(T, nother)]
end

"""
    _unfit_optsum!(model::GeneralizedLinearMixedModel)

Mark `model` as unfitted and reset its initial parameter vector to the default, without
checking it with [`_initial_pirls!`](@ref).

`simulate!` uses this because `refit!` performs the check (and updates the working
response and weights) anyway.
"""
function _unfit_optsum!(model::GeneralizedLinearMixedModel{T}) where {T}
    reevaluateAend!(model.LMM)

    optsum = model.LMM.optsum
    optsum.initial = map(x -> T(x[2] == x[3]), model.LMM.parmap)
    optsum.final = copy(optsum.initial)
    optsum.xtol_abs = fill!(copy(optsum.initial), 1.0e-10)
    optsum.initial_step = T[]
    optsum.feval = -1
    model.ϕ[] = nothing   # back to the plug-in until `fit!` decides otherwise

    return model
end

"""
    updateη!(m::GeneralizedLinearMixedModel)

Update the linear predictor, `m.η`, from the offset and the `B`-scale random effects.
"""
function updateη!(m::GeneralizedLinearMixedModel{T}) where {T}
    η = m.η
    b = m.b
    u = m.u
    reterms = m.LMM.reterms
    mul!(η, fullrankx(m), m.β)
    for i in eachindex(b)
        mul!(η, reterms[i], vec(mul!(b[i], reterms[i].λ, u[i])), one(T), one(T))
    end
    GLM.updateμ!(m.resp, η)
    return m
end

"""
    varest(m::GeneralizedLinearMixedModel)

Return the estimate of the dispersion parameter ϕ.

The variance of the conditional distribution of Y given B is ϕ times the variance function
of the family, so it is ϕ itself only for Gaussian models.

For models without a dispersion parameter, this value is `missing`. This differs from `dispersion`,
which returns `1` for models without a dispersion parameter.

For Gaussian models, this parameter is often called σ².
"""
function varest(m::GeneralizedLinearMixedModel{T}) where {T}
    return dispersion_parameter(m) ? dispersion(m, true) : missing
end

function StatsAPI.weights(m::GeneralizedLinearMixedModel{T}) where {T}
    wts = m.wt
    return isempty(wts) ? ones(T, nobs(m)) : wts
end

# delegate GLMM method to LMM field
for f in (:feL, :fetrm, :fixefnames, :(LinearAlgebra.logdet))
    @eval begin
        $f(m::GeneralizedLinearMixedModel) = $f(m.LMM)
    end
end
for f in (:PCA, :rePCA)
    @eval begin
        $f(m::GeneralizedLinearMixedModel; corr::Bool=true) = $f(m.LMM; corr)
    end
end
