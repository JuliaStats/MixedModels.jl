MixedModels v5.18.0 Release Notes
================================
- GLMMs for families with a dispersion parameter (`Gamma`, `InverseGaussian`, and `Normal` with a non-identity link) are now fitted correctly.[#914] How ϕ is estimated depends on `fast`:
  - `fast=true` plugs in the Pearson moment estimator `ϕ̂ = pwrss(m) / nobs(m)`, which is the estimator lme4's `sigma()` uses.
  - `fast=false` (the default) treats ϕ as a parameter of the outer optimization alongside β and θ, so it converges to the conditional MLE.  For `Normal` the two coincide, since there the moment estimator *is* the MLE; for `Gamma` and `InverseGaussian` the two answers differ.  ϕ is optimized on the log scale, so `optsum.final` for such a fit is `[β; θ; log ϕ]` and carries one more element than before.  The same holds for the parameter vectors in the `θ` column of `optsum.fitlog`.
- `Geometric` and `NegativeBinomial` GLMMs are treated as having no dispersion parameter: `dispersion_parameter(m)` is `false`, `dispersion(m)` is 1, and `m.σ` is `missing`.
  Previously, they reported a moment estimate that their likelihood does not use.
  They can now also be simulated.[#914]
- The new keyword argument `weighttype` specifies how the prior weights in a GLMM with a dispersion parameter are interpreted.[#914]
  The default is `:frequency`, as in GLM.jl: fitting with integer weights gives the same estimates as repeating the observations.
  Accordingly, the moment estimator in such a model is `pwrss(m) / sum(weights(m))`.
  With `weighttype=:precision`, an observation with weight `w` has dispersion `ϕ / w`, which matches the interpretation of the weights in a `LinearMixedModel`.
- ϕ can now be fixed a priori for a GLMM, via the `σ` keyword argument to `GeneralizedLinearMixedModel` (or to `fit`/`glmm`), giving `ϕ = σ²`.  This is the same mechanism `LinearMixedModel` already used for a known residual standard deviation: the value lives in `optsum.sigma`, and when it is set ϕ is not estimated and does not appear in the parameter vector.  Passing `σ` for a family without a dispersion parameter is an `ArgumentError`.  Note that, as for `LinearMixedModel` with a fixed `σ`, `dof` still counts the dispersion parameter.[#914]
- The random-effects penalty in the Laplace/AGQ objective is now `sum(u²)/ϕ` rather than `sum(u²)`.  θ is *relative* to the scale parameter in this package (`Var(b) = ϕΛΛ'`, matching the `σ` factor that `σs` and `VarCorr` already applied), so the penalty is on the ϕ scale too.  Specializing the corrected expression to a `Normal` response with an identity link and either no prior weights or precision weights now reproduces `objective(::LinearMixedModel)` exactly; the previous expression did not, and consequently reported both θ̂ and ϕ̂ incorrectly for dispersion families.[#914]
- `deviance`, `loglikelihood`, and `dispersion` now all read ϕ from one place, so they are mutually consistent under either estimator.  Previously `loglikelihood` used a `deviance(r) / sum(wts)` heuristic that did not agree with the quantity being optimized.[#914]
- Both the Laplace approximation (`nAGQ=1`) and adaptive Gauss-Hermite quadrature (`nAGQ>1`) handle the dispersion parameter; for AGQ the quadrature nodes are also spaced on the ϕ scale.[#914]
- The warning previously emitted when *constructing* a `GeneralizedLinearMixedModel` for a dispersion family has been removed.  Neither construction nor fitting emits anything now; instead `show` reports which of the two estimators produced the ϕ of the fitted model.  Putting it in `show` rather than in `fit!` keeps it available for as long as the model is, and stops it repeating once per replicate when `parametricbootstrap` refits in a loop.[#914]
- `saveoptsum` now records the version of MixedModels.jl that wrote the file, as `MixedModels_version`.
  `restoreoptsum!` refuses an `optsum` for a GLMM with a dispersion parameter that was saved by an earlier version (which is every file without a recorded version) with an `ArgumentError` saying so: those fits used the incorrect objective described above, so their stored optimum is not an optimum of the current objective and the model has to be refit.
  Files for other models are unaffected.[#914]
- `GeneralizedLinearMixedModel` has gained a `ϕ` field, a `Ref` holding the free dispersion parameter when there is one and `nothing` otherwise, and a `weighttype` field.  This changes the positional argument list of the (internal) default constructor.[#914]
- `simulate`, `simulate!`, and hence `parametricbootstrap` now support families with a dispersion parameter, where they previously threw `ArgumentError("Families with a dispersion parameter not yet supported")`.  Responses are drawn from `Normal(μ, σ)`, `Gamma(1/ϕ, μϕ)`, or `InverseGaussian(μ, 1/ϕ)` as appropriate, these being the parameterizations whose variances match the variance function GLM.jl uses for the family.[#914]
- Simulating from a GLMM with prior weights no longer divides the simulated response by the weights unless the family is `Binomial`.
  With `weighttype=:precision`, the weights instead scale the dispersion of the simulated response.[#914]
- Refitting simulated data from a GLMM with a dispersion parameter, including in `parametricbootstrap`, estimates ϕ the same way as the original fit did.[#914]
- `simulate` and hence `parametricbootstrap` now use the weights of a `LinearMixedModel`: the residual variance of an observation with weight `w` is `σ² / w`.[#914]
  Previously, the weights were ignored, so bootstrapping a weighted model gave incorrect results.
  The weights for simulating from new data can be specified with the keyword argument `weights`.
- Simulating from new data is now possible for a `Binomial` GLMM by specifying the number of trials with the keyword argument `weights`.[#914]
- Relatedly, the simulated random effects are now scaled by σ on the GLMM path, as they already were for `LinearMixedModel`.  `b = σΛu` with `u ~ N(0, I)` is required by the same relative parameterization as above; previously the GLMM path drew `b = Λu` regardless of family, which for a dispersion family produced random effects too large by a factor of `1/σ`.[#914]

MixedModels v5.17.0 Release Notes
================================
- New method `informationmatrix(m::MixedModel; expected=true)` for the information matrix of the fixed effects, i.e. the inverse of `vcov(m)` for full-rank models.
  For a `LinearMixedModel`, the expected and observed information of the fixed effects are the same; for a `GeneralizedLinearMixedModel`, `expected=false` throws an `ArgumentError`.[#981]
- `shortestcovint` now returns the correct interval when the values include `-Inf`.
  Previously, the interval was shifted by the number of such values.[#988]
- `islinear` for a `GeneralizedLinearMixedModel` now returns `true` for models with an `IdentityLink`.
  Previously, it always returned `false`.[#988]
- Showing a `PCA` with `variances=true` no longer throws an error when `stddevs=false`, the default.[#988]
- `MixedModels.PCA` and `MixedModels.rePCA` now accept the keyword argument `corr` for a `GeneralizedLinearMixedModel`, as they do for a `LinearMixedModel`.[#988]

MixedModels v5.16.1 Release Notes
================================
- `==` and `isapprox` for a `MixedModelFitCollection` no longer throw a `TypeError` for the bootstrap replicates of a `GeneralizedLinearMixedModel` without a dispersion parameter, e.g. with a `Bernoulli`, `Binomial` or `Poisson` response.
  The replicates of such models have `σ = missing`, and two such replicates are now compared as equal when their other values are equal.[#942]
- `isapprox` for a `MixedModelFitCollection` now returns `false` for collections with different numbers of replicates or fixed-effects coefficients.
  Previously, only the replicates and coefficients present in both collections were compared, so that e.g. a collection was approximately equal to a collection of its first replicates.
  Likewise, `isapprox` now returns `false` instead of throwing a `DimensionMismatch` for collections from models with different random-effects structures.[#942]
- The properties `σs` and `allpars` of a `MixedModelFitCollection` no longer modify its `λ`.
  Previously, a collection was no longer equal to a copy of itself, or to the restored replicates, after one of these properties was used.[#942]
- `isnested`, and hence `lrtest` and `likelihoodratiotest`, now consider the correlations of the random effects.
  Previously, e.g. a model with `(1 + x | g)` was accepted as nested in a model with `zerocorr(1 + x | g)` if the latter had more parameters elsewhere.
  Similarly, `zerocorr(1 + x | g)` is not nested in a model in which `x` is centered differently, unless that model estimates the correlation.[#982]
- `isnested` now supports models constructed with `amalgamate=false`.
  Previously, only one of the terms for a grouping factor was considered.[#982]
- `fit!` for a `GeneralizedLinearMixedModel` with `fast=false` no longer treats the fixed-effects coefficients as bounded below by zero when it checks whether very small elements of `θ` can be set to zero. [#983]
- `zerocorr` terms with a single column, e.g. `zerocorr(0 + x | g)`, are now supported and equivalent to the term without `zerocorr`.[#984]
- The standard deviations of the random effects in `tbl` of a bootstrap are no longer `missing` for `zerocorr` terms in models without a dispersion parameter, e.g. `Bernoulli` models. [#984]
- `restoreoptsum!` now also restores `backend`, `maxtime`, `xtol_abs`, `rhobeg` and `rhoend`.
  Previously, these settings silently kept their current values, and refitting a restored model that was fit with PRIMA threw an error.
  There is now a warning if the restored backend is not available, e.g. because PRIMA.jl is not loaded.[#987]
- Several functions now support models constructed with `amalgamate=false` that have more than one term for a grouping factor.[#985]
  - `condVar` and `condVartables` no longer return the values of the first term for all terms with the same grouping factor.
    `condVar(m, fname)` accepts the names used by `raneftables` for the additional terms, e.g. `Symbol("subj.2")`.
  - `parametricbootstrap` and `restorereplicates` no longer throw an error about duplicate field names.
    The bootstrap uses the same names for the additional terms.
  - Constructing a `GeneralizedLinearMixedModel` with two scalar terms for the same grouping factor, or changing the weights of such a `LinearMixedModel`, no longer throws an `AssertionError`.

MixedModels v5.16.0 Release Notes
================================
- `condVar` and `condVartables` now support `GeneralizedLinearMixedModel`.
  The conditional variances are those of the Gaussian (Laplace) approximation to the conditional distribution of the random effects at the conditional modes, same as `ranef(model, condVar = TRUE)` in lme4. [#977]
- `refit!` for a `GeneralizedLinearMixedModel` now uses the `fast` option of the previous fit also after `simulate!` or `unfit!`.
  Previously, `fast=true` was used in this case, even for models fit with `fast=false`, the default.
  In particular, `parametricbootstrap` always fit the replicates with `fast=true` and hence with a different estimator than the original model.[#971]
- **The parametric bootstrap of models fit with `fast=false` therefore takes much longer than before.**
  Use `parametricbootstrap(...; optsum_overrides=(; fast=true))` to fit the replicates with `fast=true`, as before.[#971]
- The `fast` option is stored in the new field `fast` of `OptSummary`, which is also saved by `saveoptsum`.
  `restoreoptsum!` infers it for files saved by earlier versions.
  For a model that has never been fit, `refit!` now uses the same default as `fit!`, `fast=false`.[#971]
- `predict` with `newdata` now supports models in which a grouping factor occurs in more than one random-effects term, e.g. `(1 | g) + (0 + x | g)`.
  Previously, it threw a `DimensionMismatch`, for models constructed with `amalgamate=false` only if the terms had different numbers of columns.[#980]
- Update permissible version of `Arrow.jl` dependency.  Replace obsolete `wts` keyword argument name with the now-preferred `weights`. [#1002]

MixedModels v5.15.6 Release Notes
================================
- Models with three or more random-effects terms, in which at least two grouping factors are nested and at least one of the second or later terms is vector-valued, e.g. `(1 | a) + (1 + x | b) + (1 | c)` with `a` nested in `b` nested in `c`, no longer throw a `MethodError` or `CanonicalIndexError` when the corresponding block of `L` is stored sparsely.[#970]
- `updateL!` no longer uses a generic elementwise matrix product for sparsely stored blocks of `L` that are updated from the blocks of an earlier term.
  This makes models with three or more random-effects terms and nested grouping factors much faster.
  For example, the Poisson model for the `grouseticks` data with `fast=false` takes 0.7 s instead of 27 s to fit, and `updateL!` for a `LinearMixedModel` with scalar terms for nested grouping factors with 3000, 1000 and 200 levels takes 0.19 ms instead of 484 ms.[#970]
- `profile` no longer reorders the levels of the grouping factors of a `LinearMixedModel` constructed with `sortlevels=false`.
  Previously, `fitted` and `predict` returned wrong values for such a model after it was profiled.[#974]
- `profile` now keeps separate random-effects terms for the same grouping factor separate for a `LinearMixedModel` constructed with `amalgamate=false`.
  Previously, the terms were combined when profiling the fixed-effects coefficients, so that the values of `θ` and `σ` in those rows of the profile table could be assigned to the wrong terms.[#959] [#974]
- With `fast=false`, the default, the derivative-free NLopt optimizers for `GeneralizedLinearMixedModel`s now work on internally scaled fixed-effects parameters, with an initial step of 0.1 on that scale instead of NLopt's default.
  For models with several fixed effects, `:LN_NEWUOA`, the default optimizer, often needs several times fewer evaluations of the objective, and it stops closer to the optimum.
  Estimates can change slightly as a result.
  Values of `optsum.initial_step` set by the user still refer to the unscaled parameters. [#1001]
- `profile` no longer throws an `AssertionError` for models with more than one covariance parameter in which a variance component is estimated as zero.
  Previously, the optimization for the profile of that variance component started from an infinite residual standard deviation, which led to `NaN`s in the profile. [#976]
- `simulate` and `simulate!` with `newdata` now apply `θ` to the correct random-effects terms when the terms are sorted differently for `newdata`, e.g. because the original data have more subjects than items and `newdata` has more items than subjects.
  Previously, `θ` was assigned to the wrong grouping factors in this case, without an error if the terms had the same number of parameters.[#973]
- `simulate` and `simulate!` with `newdata` now support models with `zerocorr` terms and models constructed with `amalgamate=false`.
  Previously, `zerocorr` was dropped, which led to a `DimensionMismatch`.[#973]
- `simulate(m; θ)` and `simulate!(y, m; θ)` no longer change the covariance parameters of `m`.
  Previously, `m.θ` was overwritten without updating the rest of the model, so that e.g. `fitted(m)` was wrong afterwards.
  For a `GeneralizedLinearMixedModel` fit with `fast=false`, `β` was overwritten as well.[#978]
- These methods now throw a `DimensionMismatch` if `θ` has the wrong length for a `GeneralizedLinearMixedModel`, as they already did for a `LinearMixedModel`.[#978]
- `simulate` and `simulate!` with `newdata` now use the correct fixed effects when `newdata` is rank deficient, e.g. because a covariate is constant.
  Previously, the coefficients of columns that are redundant only in `newdata` were ignored.
  If the original data were rank deficient as well, coefficients could also be applied to the wrong columns or an `ArgumentError` was thrown.[#979]

MixedModels v5.15.5 Release Notes
================================
- `loglikelihood` for a `GeneralizedLinearMixedModel` fit with `nAGQ > 1` now uses adaptive Gauss-Hermite quadrature, as `deviance` does.
  Previously, it always used the Laplace approximation, and so did `aic`, `aicc`, `bic` and the likelihood-ratio test.[#997]
- `isnested` and `likelihoodratiotest` now reject `GeneralizedLinearMixedModel`s that were fit with different values of `nAGQ`, because their loglikelihoods are not comparable.[#997]
- The Markdown, HTML and LaTeX output for a likelihood-ratio test now shows the correct sign of `-2 logLik`.[#999]
- `isnested` and `likelihoodratiotest` now support models in which a column of the fixed-effects model matrix is zero, e.g. because of an empty cell in an interaction.
  Previously, such a model was not considered nested in any other model.[#999]
- `predict` for a `GeneralizedLinearMixedModel` with `new_re_levels=:missing` now also works for new levels on the response scale.
  Previously, it threw a `MethodError`.
  The docstring now specifies the correct default of `new_re_levels` for these models, `:population`.[#999]
- `simulate(m)` and `simulate!(y, m)` for a `GeneralizedLinearMixedModel` now include the offset of the model, as `simulate!(m)` does.
  Previously, they ignored it.[#998]

MixedModels v5.15.4 Release Notes
================================
- `fit!` for a `GeneralizedLinearMixedModel` now starts from the θ in `m.optsum.initial` also when `fast=false`, the default.
  Previously, it started from `m.optsum.final` instead, so that neither the fallback to very small initial variances after a failed evaluation at the default initial parameter vector[#796] nor setting `m.optsum.initial` before fitting had any effect unless `fast=true`.[#950]
- `init_from_lmm=[:θ]` again initializes θ from the linear mixed model; this was lost in v4.35.1 when `unfit!` started resetting `optsum.final`.[#828]
  With `fast=true`, θ was never initialized from the linear mixed model and β is now initialized from it as well.[#950]
- The check of the initial parameter vector of a `GeneralizedLinearMixedModel`, which falls back to very small initial variances if it fails, now runs PIRLS at the initial θ, as the first evaluation of the objective in `fit!` does, instead of evaluating the deviance once at zero random effects.
  This detects failures in later PIRLS iterations, which previously passed the check and then failed at the start of `fit!`.
  The check is now also performed by `refit!` (via `unfit!`, which previously evaluated the deviance at the previous estimates instead of the initial θ), so that refitting such a model, e.g. to a new response, no longer fails.
  `simulate!` for a `GeneralizedLinearMixedModel`, which leaves the model unfitted, no longer evaluates the deviance; the check is left to the subsequent `refit!`.[#950]
- `confint` for a `GeneralizedLinearMixedModel` now uses the standard errors of the model, i.e. those in `coeftable`.
  Previously, it used the standard errors of the internal `LinearMixedModel`, so the intervals had the wrong width, e.g. 14% too wide for a model of the `cbpp` data.
  It also no longer throws a `DimensionMismatch` for rank-deficient models.[#969]
- The properties `stderror`, `vcov`, `pvalues`, `βs`, `betas`, `sigmas` and `sigmarhos` of a `GeneralizedLinearMixedModel` now agree with `stderror(m)`, `vcov(m)`, `coeftable(m)`, `coef(m)`, `m.σs` and `m.σρs`.
  Previously, they returned the values for the internal `LinearMixedModel`.[#969]

MixedModels v5.15.3 Release Notes
================================
- Precompile the generalized linear mixed model display to reduce first-display latency. [#948]
- Prior and working weights are now applied to the blocks of the cross-product matrix `A` that pair two random-effects terms of which at least one is vector-valued, e.g. `(1 + x | g)` with `(1 | h)`.[#949]
  Previously, these blocks were formed from the unweighted model matrices at model construction, and `updateA!` applied the weights only to blocks stored densely.
  Consequently, weighted `LinearMixedModel`s with such terms were fit to the wrong objective.
  For `GeneralizedLinearMixedModel`s with such terms, the working weights were ignored in these blocks when they were stored sparsely; when they were stored densely (e.g. for fully crossed grouping factors), the blocks were corrected at the first reweighting, but a model with prior weights could fail at construction with a `PosDefException`.
  Sparse storage of these blocks, and hence the effect on `GeneralizedLinearMixedModel`s, has become more common since the default `densethreshold` was raised from 0.1 to 0.25 in v5.12.0.[#926]
  For fully crossed designs, e.g. `(1 + x | subj) + (1 | item)` where every subject sees every item, these blocks have no zeros and are stored densely, unless `densethreshold = 1`.
  Fits of `Bernoulli` and `Binomial` GLMMs without prior weights for such designs are therefore unaffected.
  A `Binomial` GLMM with the numbers of trials as prior weights could fail at construction with a `PosDefException`; if it was constructed, its fit was also unaffected.
  Partially crossed designs in which the levels co-occur rarely enough for the blocks to be stored sparsely are affected as described above.
  Models with a single random-effects term, with only scalar random-effects terms, and unweighted `LinearMixedModel`s are not affected.[#947]
  This bug was introduced in v2.0.0 with the rewrite of the random-effects terms for StatsModels 0.6 ("Terms 2.0"); MixedModels v1.x applied the weights to these blocks.[#181]
- The positions of the observations in the nonzeros of sparse blocks of `A`, which `updateA!` uses to avoid searching for them, are now also cached for blocks pairing vector-valued random-effects terms, as they already were for pairs of scalar terms since v5.14.4.[#939]
  The internal field `Anzidx` of `LinearMixedModel` now holds `P` positions per observation (4 bytes each) for such a block, where `P` is the number of columns of the second term's block.
  `updateA!` remains free of allocations proportional to the number of observations.
  Because `updateA!` is evaluated at every PIRLS iteration, this mostly benefits `GeneralizedLinearMixedModel`s: for a `Bernoulli` model with 50,000 observations and `(1 + x | g) + (1 | h)` with 2000 and 100 levels, `updateA!` takes 0.9 ms instead of 2.7 ms without the cache and the fit 9.9 s instead of 12.4 s.[#947]
- A `PosDefException` at the default initial parameter vector of a `GeneralizedLinearMixedModel` now always leads to the fallback to very small initial variances.
  Previously, the constructor factorized the cross-product matrix once more, with the prior weights instead of the working weights, before the evaluation that triggers the fallback, so that a failure there was thrown instead.[#796]

MixedModels v5.15.2 Release Notes
================================
- The covariance parameters `θ` of a fitted `GeneralizedLinearMixedModel` are now the rectified ones, i.e. with non-negative diagonal elements of `λ`, as for a `LinearMixedModel`.
  Previously, `λ` was rectified after the optimization but `m.θ` and `m.optsum.final` kept the values from the optimizer, which could have negative diagonal elements, and these were then restored in `λ`.
  The fitted model, e.g. the deviance and the variance components, is unchanged.[#946]

MixedModels v5.15.1 Release Notes
================================
- Profiling no longer aborts when ζ is not monotone in a fixed-effects coefficient, e.g. when the warm-started conditional fits jump between local optima of a multimodal objective.
  Same as with the variance components, the splines for that coefficient are simply skipped with a warning and `confint` reports `NaN` limits for it.[#945]

MixedModels v5.15.0 Release Notes
================================
- A non-finite value of the GLMM objective during the optimization (e.g. `NaN` when a trial β makes the working weights vanish) is now treated like a failed evaluation, as `PosDefException` and `DomainError` already were, instead of being passed to the optimizer.
  Previously, such a value could stall the optimizer far from the optimum, e.g. BOBYQA for a `Normal` GLMM with a `SqrtLink`, while still reporting convergence.[#940]
- The `fitlog` of an `OptSummary` has gained a `status` column, which is `:ok` when the objective was evaluated at `θ`.
  When the evaluation failed and the optimizer was given `finitial` instead, `status` records the reason: `:posdef` for a `PosDefException`, `:domain` for a `DomainError`, or `:nonfinite` for a `NaN` or infinite value.
  It is `:unknown` when it was not recorded.
  Further values may be added in the future.
  Accordingly, `columntable(::OptSummary)` returns an additional `status` column.
  `saveoptsum` writes the status of each evaluation; `restoreoptsum!` reads it, restoring the evaluations in files saved by earlier versions with status `:unknown`.[#940]

MixedModels v5.14.4 Release Notes
================================
- `updateA!` no longer allocates when forming the sparse cross-product blocks of crossed scalar random-effects terms. The position in the nonzeros of the block for each observation depends only on the grouping factors, so it is now computed once when the model is constructed and stored in the new internal field `Anzidx` of `LinearMixedModel` (4 bytes per observation for each such block). Each update is then a single pass over the observations without a search or a counting sort.
  This effectively memoizes the binary search for the position of each observation that was used before v5.14.3: the search is performed once, at construction, instead of at every update.
  Because `updateA!` is evaluated at every PIRLS iteration, this mostly benefits `GeneralizedLinearMixedModel`s with crossed scalar terms: fitting `yb ~ 1 + service + (1|s) + (1|d)` with `yb = y > 3` from the `insteval` data now allocates 0.8 MiB instead of 205 MiB with `fast=true` and 1.4 MiB instead of 356 MiB with `fast=false`. [#939]

MixedModels v5.14.3 Release Notes
================================
- Forming the sparse cross-product blocks of crossed scalar random-effects terms in `updateA!` is faster when the blocks have many nonzeros per column: instead of a search for the position of each observation in the sparse block, the observations are grouped by column of the block with a counting sort.
  For example, the block for `(1|s)` and `(1|d)` in the `insteval` data is formed 5.2× faster (2.1 ms to 0.41 ms), for `(1|G)` and `(1|H)` in the `ml1m` data 7.6× faster (47 ms to 6.2 ms) and for `(1|subj)` and `(1|item)` in the `elp_ldt_trial` data 2.3× faster (136 ms to 58 ms).
  Because `updateA!` is evaluated at every PIRLS iteration, fitting a `GeneralizedLinearMixedModel` with crossed scalar terms is faster, e.g. 6–11% for `yb ~ 1 + service + (1|s) + (1|d)` with `yb = y > 3` from the `insteval` data (7.2 s to 6.4 s with `fast=true` and 13.0 s to 12.2 s with `fast=false`).
  The results are unchanged for unweighted models and agree to rounding error for weighted models. [#930]

MixedModels v5.14.2 Release Notes
================================
- `leverage` (and hence `cooksdistance`) for `LinearMixedModel` is substantially faster for models with several random-effects terms: the triangular solves for blocks of observations are now done together, e.g. 14.1 s to 1.8 s for `y ~ 1 + service + (1|s) + (1|d) + (1|dept)` on the `insteval` data. [#927]
- `leverage` and `cooksdistance` for weighted `LinearMixedModel`s are now correct and agree with `hatvalues` and `cooks.distance` in lme4.
  Previously `leverage` combined the unweighted model matrices with the weighted Cholesky factor, and `cooksdistance` used unweighted residuals instead of Pearson residuals.
  Unweighted models are unaffected. [#932]
- `condVar` for `LinearMixedModel` no longer forms a dense copy of the lower Cholesky factor. It exploits the block-diagonal structure of the diagonal block of `L` for the requested term, when present, and batches the triangular solves over levels, e.g. 0.96 s to 2.7 ms for `(1 + Test | Child)` on a 2000-child subsample of `fggk21` and 2.7 s to 87 ms for `(1|s)` in the `insteval` model above. [#928]
- The operations on the small diagonal blocks of the blocked Cholesky factor in `updateL!` (multiplication by `λ`, inflation, triangular solves, rank-one updates and the Cholesky factorization of each block) now use plain-Julia kernels instead of per-block BLAS/LAPACK calls (`trmm!`, `trsm!`, `syr!`, `potrf!`).
  For blocks of the sizes that occur for vector-valued random effects, the overhead of calling BLAS outweighed the arithmetic.
  For example, evaluating the objective is 1.9× faster for the `d3` model and 1.5× faster for the maximal `kb07` model, and complete fits are 1.3–2.5× faster.
  The results agree to rounding error. [#931]

MixedModels v5.14.1 Release Notes
================================
- Fits with `optimizer=:LD_LBFGS` now limit the number of previous updates that NLopt stores to 256, instead of NLopt's default, which allocates several megabytes for every fit. This default may change in the future without being considered a breaking release.
  This removes about 1–5 ms from each fit without changing the iterates, as fits need far fewer than 256 iterations.
  It matters for small models fitted many times, e.g. in a parametric bootstrap: for models with one or two covariance parameters, `:LD_LBFGS` is now about as fast as the derivative-free optimizers instead of 2–50 times slower. [#937]

MixedModels v5.14.0 Release Notes
================================
- `savereplicates` now stores the structure of the bootstrap (`λ`, `inds`, `lowerbd` and `fcnames`) as JSON in the Arrow file's metadata, so `restorereplicates(f)` (optionally with an eltype or `MixedModelFitCollection` subtype) restores a bootstrap without the model. Files written by earlier versions still require a model. `savereplicates` also gains a `compress` keyword argument, passed to `Arrow.write`. The version of MixedModels.jl that saved the replicates is also stored in the metadata and can be queried with the new function `savedversion`; restoring replicates saved by a newer version of MixedModels.jl gives a warning. The compat bound for Arrow is now v2: Arrow v1.6 cannot be installed together with JSON v1.6+ and `Arrow.write` in earlier Arrow v1 releases fails on Julia 1.10+.[#863]

MixedModels v5.13.1 Release Notes
================================
- Fitting a `GeneralizedLinearMixedModel` or evaluating its `deviance` with `nAGQ > 1` now throws an informative `ArgumentError` unless the model has a single, scalar random-effects term.
  Previously, this failed with an obscure error and, for `fast=false`, left the model in a state from which it could not be refit. [#936]
- `ranef` for a `GeneralizedLinearMixedModel` now returns the conditional modes determined by PIRLS, i.e. those in the linear predictor.
  Previously, it recomputed them from the working linear mixed model, whose fixed-effects solution need not match the fitted fixed effects.
  For models fitted with `fast=false`, the returned values were inconsistent with the fitted values. [#935]
- `predict(::GeneralizedLinearMixedModel, newdata)` now uses these conditional modes and so reproduces `fitted` when `newdata` is the original data, including for models with a transformed response, such as `(incid / hsz) ~ ...`. [#935]

MixedModels v5.13.0 Release Notes
================================
- Additional methods for pre-allocated result arrays and `*Config` instances have been added to the ForwardDiff extension. [#871]
- New exported function `objective_gradient!` evaluating the analytic gradient of the objective of a `LinearMixedModel` (ML and REML, including fixed `σ`) directly from the blocked Cholesky factor.
  It is much faster and allocates far less than automatic differentiation via the ForwardDiff extension, especially for models with many covariance parameters.
  The small per-face and per-block products for terms of dimension up to 8 use statically sized, unrolled kernels instead of BLAS calls, whose overhead would dominate the handful of flops. [#903]
- The NLopt backend now supports the gradient-based optimizers `:LD_LBFGS`, `:LD_MMA`, and `:LD_SLSQP` for `LinearMixedModel`, using `objective_gradient!`.
  The default optimizer remains derivative-free `:LN_NEWUOA`; select a gradient-based one with e.g. `fit(MixedModel, form, data; optimizer=:LD_LBFGS)`.
  Internally the gradient-based optimizers work on a per-observation scaling of the objective, which keeps line searches well behaved for large data sets; `fitlog`, the progress display, and the reported `fmin` remain on the deviance scale, and `ftol_abs` acts as a per-observation tolerance for these optimizers. [#903]
- The gradient source for gradient-based optimizers can be selected with the new `gradient` keyword argument to `fit`/`fit!` (stored in `OptSummary`): the default `:analytic` uses `objective_gradient!`, while `:forwarddiff` uses forward-mode automatic differentiation and requires that ForwardDiff.jl be loaded.
  The `:forwarddiff` source reuses a cached, dual-valued copy of the model's numerical fields across evaluations. [#903]
- The density threshold below which `objective_gradient!` exploits the sparsity of blocks between scalar random-effects terms, instead of using dense BLAS-3 kernels, can be set via the new `OptSummary` field `gradient_sparse_density` (default 0.03) or the `sparse_density` keyword of `MixedModels.GradientWorkspace`.
  It affects only speed and memory use.
  The best value depends on the number of BLAS threads and on the size of the dense diagonal block of `L` for the second term: with 4 BLAS threads, a threshold of 0.05 is 1.5× faster on `elp_ldt` (814 levels) but 1.5× slower on `ml1m` (3706 levels) at the same density. [#903]
- The ForwardDiff extension has been reworked to reuse the core linear-algebra routines (which have gained generic fallback methods for element types without BLAS/LAPACK support) instead of maintaining parallel `fd_*` implementations.
  The objective it differentiates now profiles `σ` (or holds it at `optsum.sigma` when fixed), matching `objective`, so `ForwardDiff.gradient` and `ForwardDiff.hessian` now refer to the profiled objective; the Hessian of a model fitted with a fixed `σ` is now computed at that fixed value.
  `fd_deviance` also now includes the constant weights term for weighted models, matching `objective`. [#903]

MixedModels v5.12.0 Release Notes
================================
- New keyword argument `densethreshold` for `LinearMixedModel`, `GeneralizedLinearMixedModel` and `fit(MixedModel, ...)`: the proportion of nonzeros above which an off-diagonal block of `A` and `L` is stored densely instead of as a sparse matrix. It affects only speed and memory use, not the fitted model. It also replaces the fixed cutoff of 0.25 above which the cross-product of two vector-valued random-effects terms was always stored densely.
- The default threshold for storing an off-diagonal block of `A` and `L` densely has been raised from 0.1 to 0.25, so blocks with 10–25% nonzeros now stay sparse. For example, a 45 × 541475 block with 11% nonzeros now stays sparse, which makes evaluating the objective about 1.4× faster and halves the memory for `L`. A block with 39% nonzeros was 6× faster to evaluate when stored densely, so the threshold was not raised further. Pass `densethreshold=0.1` to restore the previous storage.
- `GeneralizedLinearMixedModel` and `fit(GeneralizedLinearMixedModel, ...)` now also accept the `RFPthreshold` and `sortlevels` keyword arguments of `LinearMixedModel`.[#926]

MixedModels v5.11.1 Release Notes
================================
- Computing `allpars`, `σs` and `shortestcovint` for a `MixedModelBootstrap` is now linear instead of quadratic in the number of replicates. For 10,000 replicates, `shortestcovint` is roughly 70–80x faster. [#925]
- The NLopt backend no longer returns a parameter vector that was never evaluated. NLopt's NEWUOA optimizer, the default for linear mixed models, can return a point built from uninitialized memory when it stops during its initialization phase, e.g. because `maxfeval` or `maxtime` was reached ([stevengj/nlopt#667](https://github.com/stevengj/nlopt/issues/667)). This could result in a `PosDefException` or a meaningless model. The best evaluated point is now used instead. [#925]

MixedModels v5.11.0 Release Notes
================================
- Numerous correctness fixes for likelihood profiles (`profile`) and the confidence intervals computed from them (`confint(::MixedModelProfile)`). Several of these change previously reported intervals. [#917]
  - The fixed-effects coefficients are no longer profiled for models fit by REML, since they are integrated out of the REML criterion; a warning suggests refitting by maximum likelihood. The previous fixed-effects profiles for REML fits compared ML and REML objectives and were not meaningful. The workaround that swapped flipped confidence limits for REML fits ([#785]) has been removed, as the flipped limits were a symptom of this problem.
  - Fixed-effects profiles now account for the model weights, use the correct coefficient for rank-deficient models (which previously could also profile indefinitely), and report the correct correlations in the profile table.
  - The profile of a variance component at zero is now computed exactly rather than borrowed from other profiles, and the profiles of variance components now extend until they reach the threshold. For example, the lower 95% limit for the standard deviation of the random slopes in `reaction ~ 1 + days + (1 + days | subj)` for the `sleepstudy` data is now 3.80 instead of 0.
  - Variance components of `zerocorr` terms are no longer silently omitted from `confint`, and `σs` and `σρs` always report non-negative standard deviations.
  - Profiling no longer fails for responses on a small scale, for correlated random-effects terms with the PRIMA backend, when a row of the relative covariance factor is zero, or when the profile of a variance component reaches zero for a correlated term.
  - Profiles of θ or of the variance components that are flat or not monotone, e.g. for poorly identified models, no longer abort profiling. Instead, the affected splines are omitted from the profile with a warning, so the `fwd` and `rev` fields may not contain every parameter. `confint` reports such parameters with their estimate and `NaN` limits instead of omitting them.
  - When profiling finds an objective value below the reported minimum, i.e. the model fit had not converged, an informative `ArgumentError` is thrown instead of a `DomainError`.
  - `profile` now restores all of the model's `OptSummary` afterwards, including `feval` and `finitial`.
  - Profiling is very slightly faster: the refits in the profiles of σ and the fixed effects are warm started from the previous point, and a duplicate optimization in the θ profiles has been removed.
- `refit!` and `unfit!` for `LinearMixedModel` accept a `warm_start` keyword argument to start the optimization from the current parameter estimates instead of the default initial values. [#917]
- The PRIMA backend now starts the optimization from `optsum.initial`, as the NLopt backend does. [#917]

MixedModels v5.10.0 Release Notes
================================
- Package extension for [Vcov.jl](https://github.com/FixedEffects/Vcov.jl) providing sandwich estimators of the covariance of the fixed effects of a `LinearMixedModel`: `vcov(m, Vcov.cluster(...))` (cluster-robust CR1, one- or multiway, clustering on grouping factors of the model or user-supplied clusters), `vcov(m, Vcov.robust())` (heteroskedasticity-robust HC1), and `vcov(m, Vcov.simple())` (equivalent to `vcov(m)`). The estimators use the GLS bread and scores and do not form the marginal covariance matrix of the response. GLMMs are not (yet) supported. [#768]
- `vcov`, `stderror`, `coeftable` and `show` for `MixedModel`s accept a covariance estimator (a `StatsBase.CovarianceEstimator`, e.g. from Vcov.jl) as an optional final positional argument, e.g. `stderror(m, Vcov.cluster(:subj))` or `coeftable(m, Vcov.cluster(:subj))`. The default, `StatsBase.SimpleCovariance()`, is the model-based estimator. [#768]

MixedModels v5.9.2 Release Notes
================================
- Use `dispersion_parameter` instead of checking for supported distributions before warning for GLMMs with a dispersion parameter.[#924]

MixedModels v5.9.1 Release Notes
================================
- The `rankUpdate!` method for a `Diagonal` block of `L` updated from a `SparseMatrixCSC` now accepts columns with no stored entries; previously it required exactly one stored entry per column. On newer Julia versions, the 5-argument sparse `mul!` in `updateL!` drops exact zeros from its result, which can happen when an element of θ is zero, and this caused a spurious `ArgumentError` when fitting some models, e.g. a GLMM for `grouseticks`. [#918]
- The precompile workflow now uses simulated data instead of relying on `MixedModelsDatasets`. This should speed up precompilation and improve its reliability since no data needs to be downloaded.[#919]

MixedModels v5.9.0 Release Notes
================================
- `predict` now accepts a `β` keyword argument for supplying a custom fixed-effects coefficient vector instead of the model's own fitted estimates. As with `simulate!`, `β` may be given either as a pivoted, full-rank vector (cf. `fixef`) or an unpivoted, full-dimension vector (cf. `coef`), with entries for redundant columns ignored. The default behavior (using the model's own estimates) is unchanged. [#916]

MixedModels v5.8.4 Release Notes
================================
- Remove dependency in `docs/Project.toml` on `MixedModelsSerialization` which was holding up other package version updates. [#915]
- Also adjust compat entries in `docs/Project.toml` for `AlgebraOfGraphics` and `FreqTables`

MixedModels v5.8.3 Release Notes
==============================
- JSON backend for `saveoptsum` and `restoreoptsum!` has been changed from JSON3.jl to JSON.jl. [JSON3.jl has been deprecated in favor of JSON.jl](https://github.com/quinnj/JSON3.jl/blob/08b5f48d25ab596c5441969ee83d56f9b9c5b704/README.md). As a result, the dependency on `StructTypes.jl` has also been dropped. [#897]

MixedModels v5.8.2 Release Notes
==============================
- `dataset` is now public to avoid warnings when used directly. Users are nonetheless encouraged to load [MixedModelsDatasets.jl](https://github.com/JuliaMixedModels/MixedModelsDatasets.jl) directly. [#911]

MixedModels v5.8.1 Release Notes
==============================
- The sparse `rankUpdate!` of a diagonal block of `L` has been reworked, for both RFP and dense storage of the block.  Rather than going through `nzrange` and indexing into the resulting range, both kernels now walk the `colptr` of the update directly, carrying a running index into `rowval` and `nzval`.  This removes a level of indirection from the inner loops and hoists the offset of the target column out of them. [#910]
- In the RFP kernel, the per-element assertion that row indices are sorted within a column has been replaced by a single `issorted` check per column.  That check is what makes the inner loops safe to mark `@inbounds`, and performing it once per column is far cheaper than once per element of the quadratic inner loops. [#910]
- Relative to v5.8.0, the RFP kernel is roughly 1.65× faster on `insteval` and 1.1× faster on an example too large for cache, which closes most of the gap between RFP and dense storage noted below: on `insteval` the RFP update went from about 60% slower than the dense one to under 10% slower.  The dense kernel itself gains about 15% when the block fits in cache and little when it does not. [#910]
- `rankUpdate!` on a `HermitianRFP` that is not in lower, non-transposed storage now reports the offending `transr` and `uplo` in the `ArgumentError`. [#910]

MixedModels v5.8.0 Release Notes
==============================
- Allow for diagonal blocks of `L` to be stored in `RectangularFullPacked` (RFP) format, which saves roughly half the storage required for the block.  This can increase the time required for `updateL!`, primarily in the `rankUpdate!` step, resulting in a time vs. memory tradeoff.  The size threshold for RFP storage is a new optional argument `RFPthreshold`, which defaults to 1000.
- The RFP format stores a triangular matrix in two pieces: a trapezoidal part of roughly 3/4 of the elements, where linear indexing can be used for the updates, and a transposed triangular part with more complicated `getindex` and `setindex!` methods.
- A new Boolean optional argument, `sortlevels`, which defaults to `true`, sorts the levels of each grouping factor other than the leading one by decreasing number of occurrences.  This applies to both dense and RFP storage of the diagonal blocks of `L`: placing the most frequent levels first concentrates the sparse `rankUpdate!` of a block in a compact corner of its storage, which improves memory locality.  For RFP storage it additionally keeps more of those updates in the trapezoid part of the block.  This is a heuristic, not guaranteed to be optimal, but it works well in examples we have tried. [#821]

MixedModels v5.7.1 Release Notes
==============================
- Compat bump for MixedModelsDatasets. Note that some data values have changed in their least significant digits, which can change statistics computed from these.
Additionally, MixedModelsDatasets now lazily downloads individual datasets instead of downloading all available datasets as a single bundle. [#904]

MixedModels v5.7.0 Release Notes
==============================
- `fitted` and `predict` have been reworked to allocate less and avoid some unnecessary computation. [#887]

MixedModels v5.6.0 Release Notes
==============================
- Several previously hardcoded parameters related to PIRLS are now exposed and can be set by modifying `optsum`.[#893]

MixedModels v5.5.2 Release Notes
==============================
- Import `log2π` directly from `IrrationalConstants` instead of via the `StatsFuns` re-export chain. `IrrationalConstants` is now a direct dependency, but it was already an indirect dependency of the package. [#898]
- Replace the remaining `chisqccdf` and `normccdf` calls with the equivalent `ccdf(Chisq(…), …)` and `ccdf(Normal(), …)` from `Distributions`, and drop `StatsFuns` as a direct dependency. `StatsFuns` remains in the indirect dependency graph via `StatsModels` and `Distributions`. [#899]

MixedModels v5.5.1 Release Notes
==============================
- Fixed a bug in testing the nesting of fixed effects. [#891]
- Fixed an edge case in `predict` with rank deficient models. [#892]

MixedModels v5.5.0 Release Notes
==============================
- The construction of `LinearMixedModel` has changed so that the storage of the full-rank fixed-effects model matrix is shared between `feterm` and `Xymat`. The function `modelmatrix` still returns the entire model matrix (including redundant columns), but now constructs it dynamically instead of returning a reference into internal storage. The precise storage details of `FeTerm` have changed. [#889]


MixedModels v5.4.0 Release Notes
==============================
- Change `isnested(x, y)` for MixedModels to return `true` if `x` has no fixed-effects parameters [#886]

MixedModels v5.3.1 Release Notes
==============================
- `varest` and `dispersion(::LinearMixedModel, true)` previously incorrectly returned the estimated standard deviation instead of the variance for models with a fixed sigma parameter. [#885]

MixedModels v5.3.0 Release Notes
==============================
- Implement `sparseL` as a specialization of `sparsemat`. Replace `_coord` utility with `_findnz` which, in most cases, falls through to `SparseArrays.findnz`. [#880]

MixedModels v5.2.2 Release Notes
==============================
- Small update to `show` methods to accommodate coming changes in Julia Markdown stdlib. [#876]

MixedModels v5.2.1 Release Notes
==============================
- Use three-argument method for `show` for `CoefTables`. [#875]

MixedModels v5.2.0 Release Notes
==============================
- The use of the `wts` keyword argument has been deprecated in favor of the keyword argument `weights`, in line with the deprecation in GLM.jl v1.9.1. The usage (and subsequent interpretation) remains otherwise unchanged. [#873]

MixedModels v5.1.0 Release Notes
==============================
- Nesting checks for the likelihoodratio test have been slightly tweaked to be more robust, at the cost of being slightly slower. In particular, the comparison of models with pre-centered variables with those with variables centered via StandardizedPredictors.jl was previously incorrectly rejected as non-nested, but should be correctly accepted as nested now. Additionally, some further logging messages are emitted when a nesting check fails. [#867]

MixedModels v5.0.4 Release Notes
==============================
- Small update in some code related to displaying dispersion parameters in cases where inference has failed. [#865]

MixedModels v5.0.3 Release Notes
==============================
- `lowerbd(::MixedModel)` returns the _canonical_ lower bounds of a model's parameters, i.e. the expected bounds after rectification in unconstrained optimization. [#864]

MixedModels v5.0.2 Release Notes
==============================
- The default display and `confint` methods for bootstrap results from models without dispersion parameters has been fixed. [#861]

MixedModels v5.0.1 Release Notes
==============================
- Fixes a method error with `Grouping()` contrasts when used with recent CategoricalArray releases. [#860]

MixedModels v5.0.0 Release Notes
==============================
- Optimization is now performed _without constraints_. In a post-fitting step, the Cholesky factor is canonicalized to have non-negative diagonal elements. [#840]
- The default optimizer has changed to NLopt's implementation of NEWUOA where possible. NLopt's implementation fails on 1-dimensional problems, so in the case of a single, scalar random effect, BOBYQA is used instead. In the future, the default optimizer backend will likely change to PRIMA and NLopt support will be moved to an extension. Blocking this change in backend is an issue with PRIMA.jl when running in VSCode's built-in REPL on Linux. [#840]
- [BREAKING] Support for constrained optimization has been completely removed, i.e. the field `lowerbd` has been removed from `OptSummary`. [#849]
- [BREAKING] The deprecated `use_threads` kwarg has been dropped from `parametricbootstrap`. It had been a no-op since v4.10.0. [#841]
- [BREAKING] The deprecated `hide_progress` kwarg has been dropped from `parametricbootstrap`. It had been replaced by `progress` since v4.22.0. [#841]
- [BREAKING] A fitlog is always kept -- the deprecated keyword argument `thin` has been removed as has the `fitlog` keyword argument. [#850]
- The fitlog is now stored as Tables.jl-compatible column table. [#850]
- Internal code around the default optimizer has been restructured. In particular, the NLopt backend has been moved to a submodule, which will make it easier to move it to an extension if we promote another backend to the default. [#853]
- Internal code around optimization in profiling has been restructuring so that fitting done during calls to `profile` respect the `backend` and `optimizer` settings. [#853]
- The `prfit!` convenience function has been removed. [#853]
- The `dataset` and `datasets` functions have been removed. They are now housed in `MixedModelsDatasets`.[#854]
- The local implementation of `fulldummy` and the nesting syntax has been removed and a dependency on RegressionFormulae.jl for their implementation has been added. [#855]
- One argument `predict(::GeneralizedLinearMixedModel)`, i.e. prediction on the original data, now supports the `type` keyword argument. [#856]
- `isnested(A::ReMat, B::ReMat)` is now a method of `StatsModels.isnested`.[#858]
- [BREAKING ]`likelihoodratiotest` has been reworked to be a thin wrapper around `StatsModels.lrtest`. The historical difference in behavior in terms of nesting checks created some confusion. Users advanced enough to create models with non-obvious nesting are assumed to be advanced enough to manually compute the likelihood ratio test. The function `likelihoodratiotest` and associated `LikelihoodRatioTest` type (now with a type parameter for number of models) has been kept to enable printing of test results with model formulae. Most users should not notice a difference in behavior, but the display has been slightly changed and the internal field structure has changed.[#858]
- Failures to fit a spline in profiling now generates a more helpful error message. [#857]

MixedModels v4.38.0 Release Notes
==============================
- Experimental support for evaluating `FiniteDiff.finite_difference_gradient` and `FiniteDiff.finite_difference_hessian of the objective of a fitted `LinearMixedModel`. [#842]

MixedModels v4.37.0 Release Notes
==============================
- Experimental support for evaluating `ForwardDiff.gradient` and `ForwardDiff.hessian` of the objective of a fitted `LinearMixedModel`. [#841]

MixedModels v4.36.0 Release Notes
==============================
- Automatic application of grouping contrasts now works for `RandomEffectsTerm`s constructed programmatically, e.g. with `(term(1) | term(:g))`. [#836]

MixedModels v4.35.2 Release Notes
==============================
- Update to the `show(::IO, ::MIME, x)` methods for consistent ordering across Julia versions of variance components without associated fixed effects. This may result in change of ordering on existing Julia versions, but ordering will now match the ordering in the default REPL display (and reflect the model internal ordering), [#829]

MixedModels v4.35.1 Release Notes
==============================
- The final parameter vector `optsum.final` is now reset in calls to `unfit!`. This has the secondary effect of correctly starting the fit for `prfit!` at the initial parameter vector instead of the final parameter vector of any previous optimization. [#828]

MixedModels v4.35.0 Release Notes
==============================
- `StatsAPI.cooksdistance(::LinearMixedModel)` is now defined and exported. [#825]

MixedModels v4.34.1 Release Notes
==============================
- Allow v0.19.0 of `BSplineKit.jl` to avoid warnings in `beta` and `nightly` versions of julia. [#823]

MixedModels v4.34.0 Release Notes
==============================
- `BlockedSparse` is now immutable. [#815]

MixedModels v4.33.0 Release Notes
==============================
- `LikelihoodRatioTest` now extends `StatsAPI.HypothesisTest` and provides a method for `StatsAPI.pvalue`. [#814]

MixedModels v4.32.0 Release Notes
==============================
- Added `lmm` and `glmm` as convenience wrappers for `fit(LinearMixedModel, ...)` and `fit(GeneralizedLinearMixedModel, ...)` respectively [#810]

MixedModels v4.31.0 Release Notes
==============================
- Added aliases `settheta!` and `profilesigma` for the functions `setθ!` and `profileσ` respectively

MixedModels v4.30.0 Release Notes
==============================
- Refactor calls to backend optimizer to make it easier to add and use different optimization backends.
  The structure of `OptSummary` has been accordingly expanded and `prfit!` has been updated to use this new structure. [#802]
- Make the `thin` argument to `fit!` a no-op. It complicated several bits of logic without having any real performance benefit in the majority of cases. This argument has been replaced with a `fitlog::Bool=false` that determines whether a log is kept.[#802]

MixedModels v4.29.1 Release Notes
==============================
- Populate `optsum` in `prfit!` call. [#801]

MixedModels v4.29.0 Release Notes
==============================
- Testbed for experimental support for using PRIMA as an optimization backend introduced via the experimental `prfit!` function. [#799]
- Julia compat bound raised to current 1.10, i.e. current LTS. [#799]

MixedModels v4.28.0 Release Notes
==============================
- `GeneralizedLinearMixedModel` now attempts to fall back to very constrained variance values when the default initial values result in a non positive semidefinite covariance matrix. [#792]

MixedModels v4.27.1 Release Notes
==============================
- `profile` now includes a `finally` block to restore the original model even if an error occurs before profiling is complete [#795]

MixedModels v4.27.0 Release Notes
==============================
- `saveoptsum` and `restoreoptsum!` now support `GeneralizedLinearMixedModel`s [#791]
- `unfit!(::GeneralizedLinearMixedModel)` (called internally by `refit!`) now does a better job of fully resetting the model state [#791]

MixedModels v4.26.1 Release Notes
==============================
- lower and upper edges of profile confidence intervals for REML-fitted models are no longer flipped [#785]

MixedModels v4.26.0 Release Notes
==============================
- `issingular` now accepts comparison tolerances through the keyword arguments `atol` and `rtol`. [#783]

MixedModels v4.25.4 Release Notes
==============================
- Added additional precompilation for rePCA. [#749]

MixedModels v4.25.3 Release Notes
==============================
- Fix a bug in the handling of rank deficiency in the `simulate[!]` code. This has important correctness implications for bootstrapping models with rank-deficient fixed effects (as can happen in the case of partial crossing of the fixed effects / missing cells). [#778]

MixedModels v4.25.2 Release Notes
==============================
- Use `public` keyword so that users don't see unnecessary docstring warnings on 1.11+. [#776]
- Fix accidental export of `dataset` and `datasets` and make them `public` instead. [#776]

MixedModels v4.25.1 Release Notes
==============================
- Use more sophisticated checks on property names in `restoreoptsum` to allow for optsums saved by pre-v4.25 versions to be used with this version and later. [#775]

MixedModels v4.25 Release Notes
==============================
- Add type notations in `pwrss(::LinearMixedModel)` and `logdet(::LinearMixedModel)` to enhance type inference. [#773]
- Take advantage of type parameter for `StatsAPI.weights(::LinearMixedModel{T})`. [#772]
- Fix use of kwargs in `fit!((::LinearMixedModel)`: [#772]
    - user-specified `σ` is actually used, defaulting to existing value
    - `REML` defaults to model's already specified REML value.
- Clean up code of keyword convenience constructor for `OptSummary`. [#772]
- Refactor thresholding parameters for forcing near-zero parameter values into `OptSummary`. [#772]

MixedModels v4.24.1 Release Notes
==============================
- Re-export accidentally dropped export `lrtest`. [#769]

MixedModels v4.24.0 Release Notes
==============================
* Properties for `GeneralizedLinearMixedModel` now default to delegation to the internal weighted `LinearMixedModel` when that property is not explicitly handled by `GeneralizedLinearMixedModel`. Previously, properties were delegated on an explicit basis, which meant that they had to be added manually as use cases were discovered. The downside to the new approach is that it is now possible to access properties whose definition in the LMM case doesn't match the GLMM definition when the GLMM definition hasn't been explicitly been implemented. [#767]

MixedModels v4.23.1 Release Notes
==============================
* Fix for `simulate!` when only the estimable coefficients for a rank-deficient model are provided. [#756]
* Improve handling of rank deficiency in GLMM. [#756]
* Fix display of GLMM bootstrap without a dispersion parameter. [#756]

MixedModels v4.23.0 Release Notes
==============================
* Support for rank deficiency in the parametric bootstrap. [#755]

MixedModels v4.22.5 Release Notes
==============================
* Use `muladd` where possible to enable fused multiply-add (FMA) on architectures with hardware support. FMA will generally improve computational speed and gives more accurate rounding. [#740]
* Replace broadcasted lambda with explicit loop and use `one`. This may result in a small performance improvement. [#738]

MixedModels v4.22.4 Release Notes
==============================
* Switch to explicit imports from all included packages (i.e. replace `using Foo` by `using Foo: Foo, bar, baz`) [#748]
* Reset parameter values before a `deepcopy` in a test (doesn't change test result) [#744]

MixedModels v4.22.3 Release Notes
==============================
* Comment out calls to `@debug` [#733]
* Update package versions in compat and change `Aqua.test_all` argument name [#733]

MixedModels v4.22.0 Release Notes
==============================
* Support for equal-tail confidence intervals for `MixedModelBootstrap`. [#715]
* Basic `show` methods for `MixedModelBootstrap` and `MixedModelProfile`. [#715]
* The `hide_progress` keyword argument to `parametricbootstrap` is now deprecated. Users should instead use `progress` (which is consistent with e.g. `fit`). [#717]

MixedModels v4.21.0 Release Notes
==============================
* Auto apply `Grouping()` to grouping variables that don't already have an explicit contrast. [#652]

MixedModels v4.20.0 Release Notes
==============================
* The `.tbl` property of a `MixedModelBootstrap` now includes the correlation parameters for lower triangular elements of the `λ` field. [#702]

MixedModels v4.19.0 Release Notes
==============================
* New method `StatsAPI.coefnames(::ReMat)` returns the coefficient names associated with each grouping factor. [#709]

MixedModels v4.18.0 Release Notes
==============================
* More user-friendly error messages when a formula contains variables not in the data. [#707]

MixedModels v4.17.0 Release Notes
==============================
* **EXPERIMENTAL** New kwarg `amalgamate` can be used to disable amalgation of random effects terms sharing a single grouping variable. Generally, `amalgamate=false` will result in a slower fit, but may improve convergence in some pathological cases. Note that this feature is experimental and changes to it are **not** considered breakings. [#673]
* More informative error messages when passing a `Distribution` or `Link` type instead of the desired instance. [#698]
* More informative error message on the intentional decision not to define methods for the coefficient of determination. [#698]
* **EXPERIMENTAL** Return `finitial` when PIRLS drifts into a portion of the parameter space that yields a (numerically) invalid covariance matrix. This recovery strategy may be removed in a future release. [#616]

MixedModels v4.16.0 Release Notes
==============================
* Support for check tolerances in deserialization. [#703]

MixedModels v4.15.0 Release Notes
==============================
* Support for different optimization criteria during the bootstrap. [#694]
* Support for combining bootstrap results with `vcat`. [#694]
* Support for saving and restoring bootstrap replicates with `savereplicates` and `restorereplicates`. [#694]

MixedModels v4.14.0 Release Notes
==============================
* New function `profile` for computing likelihood profiles for `LinearMixedModel`. The resultant `MixedModelProfile` can be then be used for computing confidence intervals with `confint`. Note that this API is still somewhat experimental and as such the internal storage details of `MixedModelProfile` may change in a future release without being considered breaking. [#639]
* A `confint(::LinearMixedModel)` method has been defined that returns Wald confidence intervals based on the z-statistic, i.e. treating the denominator degrees of freedom as infinite. [#639]

MixedModels v4.13.0 Release Notes
==============================
* `raneftables` returns a `NamedTuple` where the names are the grouping factor names and the values are some `Tables.jl`-compatible type.  This type has been changed to a `Table` from `TypedTables.jl`. [#682]

MixedModels v4.12.1 Release Notes
==============================
* Precompilation is now handled with `PrecompileTools` instead of `SnoopPrecompile`. [#681]
* An unnecessary explicit `Vararg` in an internal method has been removed. This removal eliminates a compiler warning about the deprecated `Vararg` pattern. [#680]

MixedModels v4.12.0 Release Notes
==============================
* The pirated method `Base.:/(a::AbstractTerm, b::AbstractTerm)` is no longer defined. This does not impact the use of `/` as a nesting term in `@formula` within MixedModels, only the programmatic runtime construction of formula, e.g. `term(:a) / term(:b)`. If you require `Base.:/`, then [`RegressionFormulae.jl`](https://github.com/kleinschmidt/RegressionFormulae.jl) provides this method. (Avoiding method redefinition when using `RegressionFormulae.jl` is the motivating reason for this change.) [#677]

MixedModels v4.11.0 Release Notes
==============================
* `raneftables` returns a `NamedTuple` where the names are the grouping factor names and the values are some `Tables.jl`-compatible type.  Currently this type is a `DictTable` from `TypedTables.jl`. [#634]

MixedModels v4.10.0 Release Notes
==============================
* Rank deficiency in prediction is now supported, both when the original model was fit to rank-deficient data and when the new data are rank deficient. The behavior is consistent but may be surprising when both old and new data are rank deficient. See the `predict` docstring for an example. [#676]
* Multithreading in `parametricbootstrap` with `use_threads` is now deprecated and a noop. With improvements in BLAS threading, multithreading at the Julia level did not help performance and sometimes hurt it. [#674]

MixedModels v4.9.0 Release Notes
==============================
* Support `StatsModels` 0.7, drop support for `StatsModels` 0.6. [#664]
* Revise code in benchmarks to work with recent Julia and PkgBenchmark.jl [#667]
* Julia minimum compat version raised to 1.8 because of BSplineKit [#665]

MixedModels v4.8.2 Release Notes
==============================
* Use `SnoopPrecompile` for better precompilation performance. This can dramatically increase TTFX, especially on Julia 1.9. [#663]

MixedModels v4.8.1 Release Notes
==============================
* Don't fit a GLM internally during construction of GLMM when the fixed effects are empty (better compatibility with
  `dropcollinear` kwarg in newer GLM.jl) [#657]

MixedModels v4.8.0 Release Notes
==============================
* Allow predicting from a single observation, as long as `Grouping()` is used for the grouping variables. The simplified implementation of `Grouping()` also removes several now unnecessary `StatsModels` methods that should not have been called directly by the user. [#653]

MixedModels v4.7.3 Release Notes
==============================
* More informative error message for formulae lacking random effects [#651]

MixedModels v4.7.2 Release Notes
==============================
* Replace separate calls to `copyto!` and `scaleinflate!` in `updateL!` with `copyscaleinflate!` [#648]

MixedModels v4.7.1 Release Notes
==============================
* Avoid repeating initial objective evaluation in `fit!` method for `LinearMixedModel`
* Ensure that the number of function evaluations from NLopt corresponds to `length(m.optsum.fitlog) when `isone(thin)`. [#637]

MixedModels v4.7.0 Release Notes
==============================
* Relax type restriction for filename in `saveoptsum` and `restoreoptsum!`. Users can now pass any type with an appropriate `open` method, e.g. `<:AbstractPath`. [#628]

MixedModels v4.6.5 Release Notes
========================
* Attempt recovery when the initial parameter values lead to an invalid covariance matrix by rescaling [#615]
* Return `finitial` when the optimizer drifts into a portion of the parameter space that yields a (numerically) invalid covariance matrix [#615]

MixedModels v4.6.4 Release Notes
========================
* Support transformed responses in `predict` [#614]
* Simplify printing of BLAS configuration in tests. [#597]

MixedModels v4.6.3 Release Notes
========================
* Add precompile statements to speed up first `LinearMixedModel` and Bernoulli `GeneralizedLinearModel` fit [#608]

MixedModels v4.6.2 Release Notes
========================
* Efficiency improvements in `predict`, both in memory and computation [#604]
* Changed the explanation of `predict`'s keyword argument `new_re_levels` in a way that is clearer about the behavior when there are multiple grouping variables. [#603]
* Fix the default behavior of `new_re_levels=:missing` to match the docstring. Previously, the default was `:population`, in disagreement with the docstring. [#603]

MixedModels v4.6.1 Release Notes
========================
* Loosen type restriction on `shortestcovint(::MixedModelBootstrap)` to `shortestcovint(::MixedModelFitCollection)`. [#598]

MixedModels v4.6.0 Release Notes
========================
* Experimental support for initializing `GeneralizedLinearMixedModel` fits from a linear mixed model instead of a marginal (non-mixed) generalized linear model. [#588]

MixedModels v4.5.0 Release Notes
========================
* Allow constructing a `GeneralizedLinearMixedModel` with constant response, but don't update the ``L`` matrix nor initialize its deviance. This allows for the model to still be used for simulation where the response will be changed before fitting. [#578]
* Catch `PosDefException` during the first optimization step and throw a more informative `ArgumentError` if the response is constant. [#578]

MixedModels v4.4.1 Release Notes
========================
* Fix type parameterization in MixedModelsBootstrap to support models with a mixture of correlation structures (i.e. `zerocorr` in some but not all RE terms) [#577]

MixedModels v4.4.0 Release Notes
========================
* Add a constructor for the abstract type `MixedModel` that delegates to `LinearMixedModel` or `GeneralizedLinearMixedModel`. [#572]
* Compat for Arrow.jl 2.0 [#573]

MixedModels v4.3.0 Release Notes
========================
* Add support for storing bootstrap results with lower precision [#566]
* Improved support for zerocorr models in the bootstrap [#570]

MixedModels v4.2.0 Release Notes
========================
* Add support for zerocorr models to the bootstrap [#561]
* Add a `Base.length(::MixedModelsFitCollection)` method  [#561]

MixedModels v4.1.0 Release Notes
========================
* Add support for specifying a fixed value of `σ`, the residual standard deviation,
  in `LinearMixedModel`. `fit` takes a keyword-argument `σ`. `fit!` does not expose `σ`,
  but `σ` can be changed after model construction by setting `optsum.sigma`. [#551]
* Add support for logging the non-linear optimizer's steps via a `thin`
  keyword-argument for `fit` and `fit!`. The default behavior is 'maximal' thinning,
  such that only the initial and final values are stored. `OptSummary` has a new field
  `fitlog` that contains the aforementioned log as a  vector of tuples of parameter and
  objective values.[#552]
* Faster version of `leverage` for `LinearMixedModel` allowing for experimentation
  using the sum of the leverage values as an empirical degrees of freedom for the
  model. [#553], see also [#535]
* Optimized version of `condVar` with an additional method for extracting only the
  conditional variances associated with a single grouping factor. [#545]

MixedModels v4.0.0 Release Notes
========================
* Drop dependency on `BlockArrays` and use a `Vector` of matrices to represent
  the lower triangle in packed, row-major order. The non-exported function `block`
  can be used for finding the corresponding `Vector` index of a block. [#456]
* `simulate!` now marks the modified model as being unfitted.
* Deprecated and unused `named` argument removed from `ranef` [#469]
* Introduce an abstract type for collections of fits `MixedModelFitCollection`,
  and make `MixedModelBootstrap` a subtype of it. Accordingly, rename the `bstr`
  field to `fits`. [#465]
* The response (dependent variable) is now stored internally as part of the
  the renamed `FeMat` field, now called `Xymat` [#464]
* Replace internal `statscholesky` and `statsqr` functions for determining the
  rank of `X` by `statsrank`. [#479]
* Artifacts are now loaded lazily: the test data loaded via `dataset` is
  downloaded on first use [#486]
* `ReMat` and `PCA` now support covariance factors (`λ`) that are `LowerTriangular`
  or `Diagonal`. This representation is both more memory efficient and
  enables additional computational optimizations for particular covariance
  structures.[#489]
* `GeneralizedLinearMixedModel` now includes the response distribution as one
  of its type parameters. This will allow dispatching on the model family and may allow
  additional specialization in the future.[#490]
* `saveoptsum` and `restoreoptsum!` provide for saving and restoring the `optsum`
  field of a `LinearMixedModel` as a JSON file, allowing for recreating a model fit
  that may take a long time for parameter optimization. [#506]
* Verbose output now uses `ProgressMeter`, which gives useful information about the timing
  of each iteration and does not flood stdio. The `verbose` argument has been renamed `progress`
  and the default changed to `true`. [#539]
* Support for Julia < 1.6 has been dropped. [#539]
* New `simulate`, `simulate!` and `predict` methods for simulating and
  predicting responses to new data. [#427]

Run-time formula syntax
-----------------------

* It is now possible to construct `RandomEffectsTerm`s at run-time from `Term`s
  (methods for `Base.|(::AbstractTerm, ::AbstractTerm)` added) [#470]
* `RandomEffectsTerm`s can have left- and right-hand side terms that are
  "non-concrete", and `apply_schema(::RandomEffectsTerm, ...)` works more like
  other StatsModels.jl `AbstractTerm`s [#470]
* Methods for `Base./(::AbstractTerm, ::AbstractTerm)` are added, allowing
  nesting syntax to be used with `Term`s at run-time as well [#470]

MixedModels v3.9.0 Release Notes
========================
* Add support for `StatsModels.formula` [#536]
* Internal method `allequal` renamed to `isconstant` [#537]

MixedModels v3.8.0 Release Notes
========================
* Add support for NLopt `maxtime` option to `OptSummary` [#524]

MixedModels v3.7.1 Release Notes
========================
* Add support for `condVar` for models with a BlockedSparse structure [#523]

MixedModels v3.7.0 Release Notes
========================
* Add `condVar` and `condVartables` for computing the conditional variance on the random effects [#492]
* Bugfix: store the correct lower bound for GLMM bootstrap, when the original model was fit with `fast=false` [#518]

MixedModels v3.6.0 Release Notes
========================
* Add `likelihoodratiotest` method for comparing non-mixed (generalized) linear models to (generalized) linear mixed models [#508].

MixedModels v3.5.2 Release Notes
========================
* Explicitly deprecate vestigial `named` kwarg in `ranef` in favor of `raneftables` [#507].

MixedModels v3.5.1 Release Notes
========================
* Fix MIME show methods for models with random-effects not corresponding to a fixed effect [#501].

MixedModels v3.5.0 Release Notes
========================
* The Progressbar for `parametricbootstrap` and `replicate` is not displayed
  when in a non-interactive (i.e. logging) context. The progressbar can also
  be manually disabled with `hide_progress=true`.[#495]
* Threading in `parametricbootstrap` now uses a `SpinLock` instead of a `ReentrantLock`.
  This improves performance, but care should be taken when nesting spin locks. [#493]
* Single-threaded use of `paramatricbootstrap` now works when nested within a larger
  multi-threaded context (e.g. `Threads.@threads for`). (Multi-threaded `parametricbootstrap`
  worked and continues to work within a nested threading context.) [#493]

MixedModels v3.4.1 Release Notes
========================
* The value of a named `offset` argument to `GeneralizedLinearMixedModel`,
  which previously was ignored [#453], is now handled properly. [#482]

MixedModels v3.4.0 Release Notes
========================
* `shortestcovint` method for `MixedModelsBootstrap` [#484]

MixedModels v3.3.0 Release Notes
========================
* HTML and LaTeX `show` methods for `MixedModel`, `BlockDescription`,
  `LikelihoodRatioTest`, `OptSummary` and `VarCorr`. Note that the interface for
  these is not yet completely stable. In particular, rounding behavior may
  change. [#480]

MixedModels v3.2.0 Release Notes
========================
* Markdown `show` methods for `MixedModel`, `BlockDescription`,
  `LikelihoodRatioTest`, `OptSummary` and `VarCorr`. Note that the interface for
  these is not yet completely stable. In particular, rounding behavior may
  change. White-space padding within Markdown may also change, although this
  should not impact rendering of the Markdown into HTML or LaTeX.  The
  Markdown presentation of a `MixedModel` is much more compact than the
  REPL summary. If the REPL-style presentation is desired, then this can
  be assembled from the Markdown output from `VarCorr` and `coeftable` [#474].

MixedModels v3.1.4 Release Notes
========================
* [experimental] Additional convenience constructors for `LinearMixedModel` [#449]

MixedModels v3.1.3 Release Notes
========================
* Compatibility updates
* `rankUpdate!` method for `UniformBlockDiagonal` by `Dense` [#447]

MixedModels v3.1.2 Release Notes
========================
* Compatibility updates
* `rankUpdate!` method for `Diagonal` by `Dense` [#446]
* use eager (install-time) downloading of `TestData` artifact to avoid compatibility
  issues with `LazyArtifacts` in Julia 1.6 [#444]

MixedModels v3.1.1 Release Notes
========================
* Compatibility updates
* Better `loglikelihood(::GeneralizedLinearMixedModel)` which will work for models with
  dispersion parameters [#419]. Note that fitting such models is still problematic.

MixedModels v3.1 Release Notes
========================

* `simulate!` and thus `parametricbootstrap` methods for `GeneralizedLinearMixedModel` [#418].
* Documented inconsistent behavior in `sdest` and `varest` `GeneralizedLinearMixedModel` [#418].

MixedModels v3.0.2 Release Notes
========================

* Compatibility updates
* Minor updates for formatting in various `show` method for `VarCorr`.

MixedModels v3.0 Release Notes
========================

New formula features
---------------------

* Nested grouping factors can be written using the `/` notation, as in
  `@formula(strength ~ 1 + (1|batch/cask))` as a model for the `pastes` dataset.
* The `zerocorr` function converts a vector-valued random effects term from
  correlated random effects to uncorrelated. (See the `constructors` section of the docs.)
* The `fulldummy` function can be applied to a factor to obtain a redundant encoding
  of a categorical factor as a complete set of indicators plus an intercept.  This is only
  practical on the left-hand side of a random-effects term.  (See the `constructors` section
  of the docs.)
* `Grouping()` can be used as a contrast for a categorical array in the `contrasts` dictionary.
  Doing so bypasses creation of contrast matrix, which, when the number of levels is large,
  may cause memory overflow.  As the name implies, this is used for grouping factors. [#339]

Rank deficiency
--------------------

* Checks for rank deficiency in the model matrix for the fixed-effects
  parameters have been improved.
* The distinction between `coef`, which always returns a full set of coefficients
  in the original order, and `fixef`, which returns possibly permuted and
  non-redundant coefficients, has been made consistent across models.

Parametric bootstrap
--------------------

* The `parametricbootstrap` function and the struct it produces have been
  extensively reworked for speed and convenience.
  See the `bootstrap` section of the docs.

Principal components
--------------------

* The PCA property for `MixedModel` types provides principal components from
  the correlation of the random-effects distribution (as opposed to the covariance)
* Factor loadings are included in the `print` method for the `PCA` struct.

`ReMat` and `FeMat` types
----------------------------------

* An `AbstractReMat` type has now been introduced to support [#380] work on constrained
  random-effects structures and random-effects structures appropriate for applications
  in GLM-based deconvolution as used in fMRI and EEG (see e.g. [unfold.jl](https://github.com/unfoldtoolbox/unfold.jl).)
* Similarly, a constructor for `FeMat{::SparseMatrixCSC,S}` has been introduced [#309].
  Currently, this constructor assumes a full-rank matrix, but the work on rank
  deficiency may be extended to this constructor as well.
* Analogous to `AbstractReMat`, an `AbstractReTerm <: AbstractTerm` type  has been introduced [#395].
  Terms created with `zerocorr` are of type `ZeroCorr <: AbstractReTerm`.

Availability of test data sets
------------------------------

* Several data sets from the literature were previously saved in `.rda` format
  in the `test` directory and read using the `RData` package. These are now available
  in an `Artifact` in the [`Arrow`](https://github.com/JuliaData/Arrow.jl.git) format [#382].
* Call `MixedModels.datasets()` to get a listing of the names of available datasets
* To load, e.g. the `dyestuff` data, use `MixedModels.dataset(:dyestuff)`
* Data sets are loaded using `Arrow.Table` which returns a column table.  Wrap the
  call in `DataFrame` if you prefer a `DataFrame`.
* Data sets are cached and multiple calls to `MixedModels.dataset()` for the same
  data set have very low overhead after the first call.

Replacement capabilities
------------------------

* `describeblocks` has been dropped in favor of the `BlockDescription` type
* The `named` argument to `ranef` has been dropped in favor of `raneftables`

Package dependencies
--------------------

* Several package dependencies have been dropped, including `BlockDiagonals`, `NamedArrays` [#390],
  `Printf` and `Showoff`
* Dependencies on `Arrow` [#382], `DataAPI` [#384], and `PooledArrays` have been added.

<!--- generated by NEWS-update.jl: -->
[#181]: https://github.com/JuliaStats/MixedModels.jl/issues/181
[#309]: https://github.com/JuliaStats/MixedModels.jl/issues/309
[#339]: https://github.com/JuliaStats/MixedModels.jl/issues/339
[#380]: https://github.com/JuliaStats/MixedModels.jl/issues/380
[#382]: https://github.com/JuliaStats/MixedModels.jl/issues/382
[#384]: https://github.com/JuliaStats/MixedModels.jl/issues/384
[#390]: https://github.com/JuliaStats/MixedModels.jl/issues/390
[#395]: https://github.com/JuliaStats/MixedModels.jl/issues/395
[#418]: https://github.com/JuliaStats/MixedModels.jl/issues/418
[#419]: https://github.com/JuliaStats/MixedModels.jl/issues/419
[#427]: https://github.com/JuliaStats/MixedModels.jl/issues/427
[#444]: https://github.com/JuliaStats/MixedModels.jl/issues/444
[#446]: https://github.com/JuliaStats/MixedModels.jl/issues/446
[#447]: https://github.com/JuliaStats/MixedModels.jl/issues/447
[#449]: https://github.com/JuliaStats/MixedModels.jl/issues/449
[#453]: https://github.com/JuliaStats/MixedModels.jl/issues/453
[#456]: https://github.com/JuliaStats/MixedModels.jl/issues/456
[#464]: https://github.com/JuliaStats/MixedModels.jl/issues/464
[#465]: https://github.com/JuliaStats/MixedModels.jl/issues/465
[#469]: https://github.com/JuliaStats/MixedModels.jl/issues/469
[#470]: https://github.com/JuliaStats/MixedModels.jl/issues/470
[#474]: https://github.com/JuliaStats/MixedModels.jl/issues/474
[#479]: https://github.com/JuliaStats/MixedModels.jl/issues/479
[#480]: https://github.com/JuliaStats/MixedModels.jl/issues/480
[#482]: https://github.com/JuliaStats/MixedModels.jl/issues/482
[#484]: https://github.com/JuliaStats/MixedModels.jl/issues/484
[#486]: https://github.com/JuliaStats/MixedModels.jl/issues/486
[#489]: https://github.com/JuliaStats/MixedModels.jl/issues/489
[#490]: https://github.com/JuliaStats/MixedModels.jl/issues/490
[#492]: https://github.com/JuliaStats/MixedModels.jl/issues/492
[#493]: https://github.com/JuliaStats/MixedModels.jl/issues/493
[#495]: https://github.com/JuliaStats/MixedModels.jl/issues/495
[#501]: https://github.com/JuliaStats/MixedModels.jl/issues/501
[#506]: https://github.com/JuliaStats/MixedModels.jl/issues/506
[#507]: https://github.com/JuliaStats/MixedModels.jl/issues/507
[#508]: https://github.com/JuliaStats/MixedModels.jl/issues/508
[#518]: https://github.com/JuliaStats/MixedModels.jl/issues/518
[#523]: https://github.com/JuliaStats/MixedModels.jl/issues/523
[#524]: https://github.com/JuliaStats/MixedModels.jl/issues/524
[#535]: https://github.com/JuliaStats/MixedModels.jl/issues/535
[#536]: https://github.com/JuliaStats/MixedModels.jl/issues/536
[#537]: https://github.com/JuliaStats/MixedModels.jl/issues/537
[#539]: https://github.com/JuliaStats/MixedModels.jl/issues/539
[#545]: https://github.com/JuliaStats/MixedModels.jl/issues/545
[#551]: https://github.com/JuliaStats/MixedModels.jl/issues/551
[#552]: https://github.com/JuliaStats/MixedModels.jl/issues/552
[#553]: https://github.com/JuliaStats/MixedModels.jl/issues/553
[#561]: https://github.com/JuliaStats/MixedModels.jl/issues/561
[#566]: https://github.com/JuliaStats/MixedModels.jl/issues/566
[#570]: https://github.com/JuliaStats/MixedModels.jl/issues/570
[#572]: https://github.com/JuliaStats/MixedModels.jl/issues/572
[#573]: https://github.com/JuliaStats/MixedModels.jl/issues/573
[#577]: https://github.com/JuliaStats/MixedModels.jl/issues/577
[#578]: https://github.com/JuliaStats/MixedModels.jl/issues/578
[#588]: https://github.com/JuliaStats/MixedModels.jl/issues/588
[#597]: https://github.com/JuliaStats/MixedModels.jl/issues/597
[#598]: https://github.com/JuliaStats/MixedModels.jl/issues/598
[#603]: https://github.com/JuliaStats/MixedModels.jl/issues/603
[#604]: https://github.com/JuliaStats/MixedModels.jl/issues/604
[#608]: https://github.com/JuliaStats/MixedModels.jl/issues/608
[#614]: https://github.com/JuliaStats/MixedModels.jl/issues/614
[#615]: https://github.com/JuliaStats/MixedModels.jl/issues/615
[#616]: https://github.com/JuliaStats/MixedModels.jl/issues/616
[#628]: https://github.com/JuliaStats/MixedModels.jl/issues/628
[#634]: https://github.com/JuliaStats/MixedModels.jl/issues/634
[#637]: https://github.com/JuliaStats/MixedModels.jl/issues/637
[#639]: https://github.com/JuliaStats/MixedModels.jl/issues/639
[#648]: https://github.com/JuliaStats/MixedModels.jl/issues/648
[#651]: https://github.com/JuliaStats/MixedModels.jl/issues/651
[#652]: https://github.com/JuliaStats/MixedModels.jl/issues/652
[#653]: https://github.com/JuliaStats/MixedModels.jl/issues/653
[#657]: https://github.com/JuliaStats/MixedModels.jl/issues/657
[#663]: https://github.com/JuliaStats/MixedModels.jl/issues/663
[#664]: https://github.com/JuliaStats/MixedModels.jl/issues/664
[#665]: https://github.com/JuliaStats/MixedModels.jl/issues/665
[#667]: https://github.com/JuliaStats/MixedModels.jl/issues/667
[#673]: https://github.com/JuliaStats/MixedModels.jl/issues/673
[#674]: https://github.com/JuliaStats/MixedModels.jl/issues/674
[#676]: https://github.com/JuliaStats/MixedModels.jl/issues/676
[#677]: https://github.com/JuliaStats/MixedModels.jl/issues/677
[#680]: https://github.com/JuliaStats/MixedModels.jl/issues/680
[#681]: https://github.com/JuliaStats/MixedModels.jl/issues/681
[#682]: https://github.com/JuliaStats/MixedModels.jl/issues/682
[#694]: https://github.com/JuliaStats/MixedModels.jl/issues/694
[#698]: https://github.com/JuliaStats/MixedModels.jl/issues/698
[#702]: https://github.com/JuliaStats/MixedModels.jl/issues/702
[#703]: https://github.com/JuliaStats/MixedModels.jl/issues/703
[#707]: https://github.com/JuliaStats/MixedModels.jl/issues/707
[#709]: https://github.com/JuliaStats/MixedModels.jl/issues/709
[#715]: https://github.com/JuliaStats/MixedModels.jl/issues/715
[#717]: https://github.com/JuliaStats/MixedModels.jl/issues/717
[#733]: https://github.com/JuliaStats/MixedModels.jl/issues/733
[#738]: https://github.com/JuliaStats/MixedModels.jl/issues/738
[#740]: https://github.com/JuliaStats/MixedModels.jl/issues/740
[#744]: https://github.com/JuliaStats/MixedModels.jl/issues/744
[#748]: https://github.com/JuliaStats/MixedModels.jl/issues/748
[#749]: https://github.com/JuliaStats/MixedModels.jl/issues/749
[#755]: https://github.com/JuliaStats/MixedModels.jl/issues/755
[#756]: https://github.com/JuliaStats/MixedModels.jl/issues/756
[#767]: https://github.com/JuliaStats/MixedModels.jl/issues/767
[#768]: https://github.com/JuliaStats/MixedModels.jl/issues/768
[#769]: https://github.com/JuliaStats/MixedModels.jl/issues/769
[#772]: https://github.com/JuliaStats/MixedModels.jl/issues/772
[#773]: https://github.com/JuliaStats/MixedModels.jl/issues/773
[#775]: https://github.com/JuliaStats/MixedModels.jl/issues/775
[#776]: https://github.com/JuliaStats/MixedModels.jl/issues/776
[#778]: https://github.com/JuliaStats/MixedModels.jl/issues/778
[#783]: https://github.com/JuliaStats/MixedModels.jl/issues/783
[#785]: https://github.com/JuliaStats/MixedModels.jl/issues/785
[#791]: https://github.com/JuliaStats/MixedModels.jl/issues/791
[#792]: https://github.com/JuliaStats/MixedModels.jl/issues/792
[#795]: https://github.com/JuliaStats/MixedModels.jl/issues/795
[#796]: https://github.com/JuliaStats/MixedModels.jl/issues/796
[#799]: https://github.com/JuliaStats/MixedModels.jl/issues/799
[#801]: https://github.com/JuliaStats/MixedModels.jl/issues/801
[#802]: https://github.com/JuliaStats/MixedModels.jl/issues/802
[#810]: https://github.com/JuliaStats/MixedModels.jl/issues/810
[#814]: https://github.com/JuliaStats/MixedModels.jl/issues/814
[#815]: https://github.com/JuliaStats/MixedModels.jl/issues/815
[#821]: https://github.com/JuliaStats/MixedModels.jl/issues/821
[#823]: https://github.com/JuliaStats/MixedModels.jl/issues/823
[#825]: https://github.com/JuliaStats/MixedModels.jl/issues/825
[#828]: https://github.com/JuliaStats/MixedModels.jl/issues/828
[#829]: https://github.com/JuliaStats/MixedModels.jl/issues/829
[#836]: https://github.com/JuliaStats/MixedModels.jl/issues/836
[#840]: https://github.com/JuliaStats/MixedModels.jl/issues/840
[#841]: https://github.com/JuliaStats/MixedModels.jl/issues/841
[#842]: https://github.com/JuliaStats/MixedModels.jl/issues/842
[#849]: https://github.com/JuliaStats/MixedModels.jl/issues/849
[#850]: https://github.com/JuliaStats/MixedModels.jl/issues/850
[#853]: https://github.com/JuliaStats/MixedModels.jl/issues/853
[#854]: https://github.com/JuliaStats/MixedModels.jl/issues/854
[#855]: https://github.com/JuliaStats/MixedModels.jl/issues/855
[#856]: https://github.com/JuliaStats/MixedModels.jl/issues/856
[#857]: https://github.com/JuliaStats/MixedModels.jl/issues/857
[#858]: https://github.com/JuliaStats/MixedModels.jl/issues/858
[#860]: https://github.com/JuliaStats/MixedModels.jl/issues/860
[#861]: https://github.com/JuliaStats/MixedModels.jl/issues/861
[#863]: https://github.com/JuliaStats/MixedModels.jl/issues/863
[#864]: https://github.com/JuliaStats/MixedModels.jl/issues/864
[#865]: https://github.com/JuliaStats/MixedModels.jl/issues/865
[#867]: https://github.com/JuliaStats/MixedModels.jl/issues/867
[#871]: https://github.com/JuliaStats/MixedModels.jl/issues/871
[#873]: https://github.com/JuliaStats/MixedModels.jl/issues/873
[#875]: https://github.com/JuliaStats/MixedModels.jl/issues/875
[#876]: https://github.com/JuliaStats/MixedModels.jl/issues/876
[#880]: https://github.com/JuliaStats/MixedModels.jl/issues/880
[#885]: https://github.com/JuliaStats/MixedModels.jl/issues/885
[#886]: https://github.com/JuliaStats/MixedModels.jl/issues/886
[#887]: https://github.com/JuliaStats/MixedModels.jl/issues/887
[#889]: https://github.com/JuliaStats/MixedModels.jl/issues/889
[#891]: https://github.com/JuliaStats/MixedModels.jl/issues/891
[#892]: https://github.com/JuliaStats/MixedModels.jl/issues/892
[#893]: https://github.com/JuliaStats/MixedModels.jl/issues/893
[#897]: https://github.com/JuliaStats/MixedModels.jl/issues/897
[#898]: https://github.com/JuliaStats/MixedModels.jl/issues/898
[#899]: https://github.com/JuliaStats/MixedModels.jl/issues/899
[#903]: https://github.com/JuliaStats/MixedModels.jl/issues/903
[#904]: https://github.com/JuliaStats/MixedModels.jl/issues/904
[#910]: https://github.com/JuliaStats/MixedModels.jl/issues/910
[#911]: https://github.com/JuliaStats/MixedModels.jl/issues/911
[#914]: https://github.com/JuliaStats/MixedModels.jl/issues/914
[#915]: https://github.com/JuliaStats/MixedModels.jl/issues/915
[#916]: https://github.com/JuliaStats/MixedModels.jl/issues/916
[#917]: https://github.com/JuliaStats/MixedModels.jl/issues/917
[#918]: https://github.com/JuliaStats/MixedModels.jl/issues/918
[#919]: https://github.com/JuliaStats/MixedModels.jl/issues/919
[#924]: https://github.com/JuliaStats/MixedModels.jl/issues/924
[#925]: https://github.com/JuliaStats/MixedModels.jl/issues/925
[#926]: https://github.com/JuliaStats/MixedModels.jl/issues/926
[#927]: https://github.com/JuliaStats/MixedModels.jl/issues/927
[#928]: https://github.com/JuliaStats/MixedModels.jl/issues/928
[#930]: https://github.com/JuliaStats/MixedModels.jl/issues/930
[#931]: https://github.com/JuliaStats/MixedModels.jl/issues/931
[#932]: https://github.com/JuliaStats/MixedModels.jl/issues/932
[#935]: https://github.com/JuliaStats/MixedModels.jl/issues/935
[#936]: https://github.com/JuliaStats/MixedModels.jl/issues/936
[#937]: https://github.com/JuliaStats/MixedModels.jl/issues/937
[#939]: https://github.com/JuliaStats/MixedModels.jl/issues/939
[#940]: https://github.com/JuliaStats/MixedModels.jl/issues/940
[#942]: https://github.com/JuliaStats/MixedModels.jl/issues/942
[#945]: https://github.com/JuliaStats/MixedModels.jl/issues/945
[#946]: https://github.com/JuliaStats/MixedModels.jl/issues/946
[#947]: https://github.com/JuliaStats/MixedModels.jl/issues/947
[#948]: https://github.com/JuliaStats/MixedModels.jl/issues/948
[#949]: https://github.com/JuliaStats/MixedModels.jl/issues/949
[#950]: https://github.com/JuliaStats/MixedModels.jl/issues/950
[#959]: https://github.com/JuliaStats/MixedModels.jl/issues/959
[#969]: https://github.com/JuliaStats/MixedModels.jl/issues/969
[#970]: https://github.com/JuliaStats/MixedModels.jl/issues/970
[#971]: https://github.com/JuliaStats/MixedModels.jl/issues/971
[#973]: https://github.com/JuliaStats/MixedModels.jl/issues/973
[#974]: https://github.com/JuliaStats/MixedModels.jl/issues/974
[#976]: https://github.com/JuliaStats/MixedModels.jl/issues/976
[#977]: https://github.com/JuliaStats/MixedModels.jl/issues/977
[#978]: https://github.com/JuliaStats/MixedModels.jl/issues/978
[#979]: https://github.com/JuliaStats/MixedModels.jl/issues/979
[#980]: https://github.com/JuliaStats/MixedModels.jl/issues/980
[#981]: https://github.com/JuliaStats/MixedModels.jl/issues/981
[#982]: https://github.com/JuliaStats/MixedModels.jl/issues/982
[#983]: https://github.com/JuliaStats/MixedModels.jl/issues/983
[#984]: https://github.com/JuliaStats/MixedModels.jl/issues/984
[#985]: https://github.com/JuliaStats/MixedModels.jl/issues/985
[#987]: https://github.com/JuliaStats/MixedModels.jl/issues/987
[#988]: https://github.com/JuliaStats/MixedModels.jl/issues/988
[#997]: https://github.com/JuliaStats/MixedModels.jl/issues/997
[#998]: https://github.com/JuliaStats/MixedModels.jl/issues/998
[#999]: https://github.com/JuliaStats/MixedModels.jl/issues/999
[#1001]: https://github.com/JuliaStats/MixedModels.jl/issues/1001
[#1002]: https://github.com/JuliaStats/MixedModels.jl/issues/1002
