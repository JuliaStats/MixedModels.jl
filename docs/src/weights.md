```@meta
CurrentModule = MixedModels
CollapsedDocStrings = true
```

# Weights

```@setup Weights
using MixedModels
using DataFrames
using DisplayAs
using MixedModelsDatasets
using Statistics
```

Prior (case) weights are specified with the `weights` keyword argument.
What a weight means depends on the model:

| Model                                                                                | An observation with weight `w` is ...                                                        |
|:-------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|
| [`LinearMixedModel`](@ref)                                                           | an observation with residual variance ``\sigma^2 / w`` (*precision weights*)                 |
| [`GeneralizedLinearMixedModel`](@ref) with `Binomial`                                | a proportion of successes in `w` trials                                                      |
| [`GeneralizedLinearMixedModel`](@ref) with any other family                          | `w` identical observations (*frequency weights*)                                             |
| [`GeneralizedLinearMixedModel`](@ref) with `weighttype=:precision`                   | an observation with dispersion ``\phi / w`` (*precision weights*)                            |

The weights are a vector with one element per row of the data.
Rows with missing values are not removed from the weights, so when there are weights, remove such rows from the data before fitting the model.

## Linear mixed models

In a linear mixed model with weights ``w_i``, the conditional distribution of the response given the random effects is

```math
(\mathcal{Y}_i | \mathcal{B}=\mathbf{b}) \sim \mathcal{N}\left(\left[\mathbf{X}\boldsymbol{\beta} + \mathbf{Z}\mathbf{b}\right]_i, \frac{\sigma^2}{w_i}\right)
```

The weights must be positive.
The typical use is a response that is itself the mean of several observations: the variance of the mean of ``n_i`` observations is ``\sigma^2 / n_i``, so the weights are ``n_i``.

For example, we can fit a model to the trial-level data in the `kb07` dataset and to the mean for each subject and condition.
```@example Weights
kb07 = DataFrame(MixedModelsDatasets.dataset(:kb07))
form = @formula(rt_trunc ~ 1 + prec + load + (1 | subj))
trials = fit(MixedModel, form, kb07; progress=false)
DisplayAs.Text(ans) # hide
```
```@example Weights
kb07means = combine(
    groupby(kb07, [:subj, :spkr, :prec, :load]), :rt_trunc => mean => :rt_trunc, nrow => :n
)
means = fit(MixedModel, form, kb07means; weights=kb07means.n, progress=false)
DisplayAs.Text(ans) # hide
```
The estimates of the fixed effects and of the standard deviation of the random effects are similar, and in both cases the residual standard deviation describes a single trial.
They are not identical because the means do not tell us how much the trials within a cell vary.
For the same reason, the log-likelihoods of the two models are not comparable.

### Only the relative size of the weights matters

Multiplying all the weights by a constant ``c`` multiplies the estimate of ``\sigma^2`` by ``c`` and changes nothing else about the fit.
(The parameter ``\boldsymbol{\theta}`` does change, but only because it is expressed relative to ``\sigma``.)
```@example Weights
rescaled = fit(MixedModel, form, kb07means; weights=10 .* kb07means.n, progress=false)
(; objective=objective(means) ≈ objective(rescaled),
    stderror=isapprox(stderror(means), stderror(rescaled); rtol=1e-4),
    variance=isapprox(10 * varest(means), varest(rescaled); rtol=1e-4))
```

In particular, the weights in a linear mixed model are **not** frequency weights.
Setting all the weights to 2 is not the same as including every observation twice, which would (inappropriately) reduce the standard errors:
```@example Weights
doubleweight = fit(
    MixedModel, form, kb07means; weights=fill(2, nrow(kb07means)), progress=false
)
twice = fit(MixedModel, form, vcat(kb07means, kb07means); progress=false)
DataFrame(; coefficient=coefnames(twice), doubleweight=stderror(doubleweight),
    twice=stderror(twice))
DisplayAs.Text(ans) # hide
```

### Known variances

When the sampling variance of each observation is known, as in a meta-analysis, fix the residual standard deviation at 1 with the `σ` keyword argument and use the inverse of the variances as the weights.
The residual variance of an observation is then ``1 / w_i``, i.e. exactly its known variance.
```julia
fit(MixedModel, @formula(effect ~ 1 + (1 | study)), data; weights=1 ./ abs2.(data.se), σ=1)
```

### Simulation and the bootstrap

[`simulate`](@ref) and [`parametricbootstrap`](@ref) use the weights: the residual for an observation with weight ``w_i`` is simulated with variance ``\sigma^2 / w_i``.
When simulating for new data, specify the weights for the new data with the `weights` keyword argument of [`simulate`](@ref).
Otherwise, all the simulated observations have a weight of 1.

## Binomial generalized linear mixed models

Binary data can be represented with one row per trial or with one row per group of trials that share the same values of all the predictors and grouping variables.
For the latter, the distribution is `Binomial`, the response is the *proportion* of successes and the weights are the number of trials, as in [GLM.jl](https://github.com/JuliaStats/GLM.jl).
Unlike in R, the response cannot be specified as two columns containing the number of successes and failures.

The `cbpp` dataset gives the number of cases `incid` of a disease in a herd of `hsz` cattle.
```@example Weights
cbpp = DataFrame(MixedModelsDatasets.dataset(:cbpp))
first(cbpp, 5)
DisplayAs.Text(ans) # hide
```
```@example Weights
binomial = fit(MixedModel, @formula((incid / hsz) ~ 1 + period + (1 | herd)), cbpp, Binomial();
    weights=cbpp.hsz, progress=false)
DisplayAs.Text(ans) # hide
```

There is no choice about how these weights are interpreted: the binomial distribution determines the variance of a proportion, ``\mu_i(1-\mu_i)/w_i``, and does not have a dispersion parameter.
Thus, in contrast to a linear mixed model, the absolute size of the weights matters, because 1 success in 2 trials is less informative than 50 successes in 100 trials.
Specifying `weighttype=:precision` is an error.

Note that

- the weights must be whole numbers, as must the product of the response and the weights. The model can be fitted otherwise, but the log-likelihood and hence displaying the model will fail.
- the weights are required. A `Binomial` model without weights is treated as a `Bernoulli` model, for which the response must be 0 or 1.
- [`simulate`](@ref) and [`parametricbootstrap`](@ref) use the weights as the number of trials and yield proportions. When simulating for new data, the number of trials must be specified with the `weights` keyword argument of [`simulate`](@ref).
- [`predict`](@ref) (by default) and [`fitted`](@ref) yield probabilities and not the number of successes.

### Equivalence to Bernoulli models

The same model can be fitted with one row per trial and the `Bernoulli` distribution, without any weights:
```@example Weights
cattle = DataFrame([
    (; row.herd, row.period, sick=Int(i <= row.incid))
    for row in eachrow(cbpp) for i in 1:(row.hsz)
])
bernoulli = fit(
    MixedModel, @formula(sick ~ 1 + period + (1 | herd)), cattle, Bernoulli(); progress=false
)
DisplayAs.Text(ans) # hide
```

The third possibility is a `Bernoulli` model of the 0/1 response with the number of times each row occurred as frequency weights:
```@example Weights
counts = combine(groupby(cattle, [:herd, :period, :sick]), nrow => :n)
frequency = fit(MixedModel, @formula(sick ~ 1 + period + (1 | herd)), counts, Bernoulli();
    weights=counts.n, progress=false)
DisplayAs.Text(ans) # hide
```

All three have the same parameter estimates and standard errors, but not the same fit statistics:
```@example Weights
models = (; binomial, bernoulli, frequency)
DataFrame(; model=collect(keys(models)),
    nobs=[nobs(m) for m in models],
    deviance=[deviance(m) for m in models],
    loglikelihood=[loglikelihood(m) for m in models],
    aic=[aic(m) for m in models],
    bic=[bic(m) for m in models])
DisplayAs.Text(ans) # hide
```

- The log-likelihood of the binomial model includes the binomial coefficients, i.e. the number of orders in which the successes could have occurred, which do not depend on the parameters.
- The deviance is relative to the saturated model, which has one parameter per row. It can thus predict each observed proportion exactly, which is a different baseline than predicting each trial exactly.
- `nobs` is the number of rows and not the number of trials, which affects the `bic` and `aicc`.

None of this matters for comparing models fitted to the same representation of the data, e.g. with [`likelihoodratiotest`](@ref), but don't compare models fitted to different representations.

## Other generalized linear mixed models

For all other families, the weights are frequency weights by default.
For families with a dispersion parameter (`Gamma`, `InverseGaussian` and `Normal` with a non-identity link), specify `weighttype=:precision` for weights with the same meaning as in a linear mixed model.

For example, if the response is a mean of `n` gamma-distributed reaction times, then
```julia
fit(MixedModel, form, data, Gamma(), LogLink(); weights=data.n, weighttype=:precision)
```
yields the dispersion of a single reaction time.
By default, the weights would instead mean that each mean had been observed `n` times, resulting in standard errors that are too small.
