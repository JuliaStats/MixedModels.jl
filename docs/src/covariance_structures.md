```@meta
CurrentModule = MixedModels
```

# Random-effects covariance structures

A random-effects term `(lhs | g)` with `S` columns in `lhs` has `S` random effects for each level of the grouping factor `g`.
Their covariance matrix is $\Sigma = \sigma^2 \lambda \lambda'$, where $\sigma$ is the residual standard deviation and $\lambda$ is the lower-triangular *relative covariance factor*.
The covariance parameters $\theta$ determine $\lambda$.

By default, the covariance matrix is *unstructured*: any positive-semidefinite matrix is allowed, and $\theta$ consists of the elements of the lower triangle of $\lambda$.
This takes `S(S+1)/2` parameters, which grows quickly with `S`, and the estimates are often singular for terms with many random effects.
Wrapping the term in one of the functions below restricts $\Sigma$ to a structured form with fewer parameters.

| wrapper | covariance matrix (relative to $\sigma^2$) | number of parameters |
|:--|:--|:--|
| none | unstructured | `S(S+1)/2` |
| `zerocorr` | diagonal: independent random effects, each with its own variance | `S` |
| `homdiag` | scaled identity: independent random effects with a common variance | 1 |
| `homcs` | homogeneous compound symmetry: a common variance and a common correlation | 2 |
| `cs` | heterogeneous compound symmetry: separate variances and a common correlation | `S + 1` |

A wrapper is applied to an individual term, as in `cs(1 + x | g)`, so different terms of the same model can have different structures.

## An example

The `machines` data contain scores of 6 workers, each of whom used each of three machines three times.
```@setup CovStruct
using DisplayAs
```
```@example CovStruct
using MixedModels, MixedModelsDatasets
machines = MixedModelsDatasets.dataset(:machines)
```

A random effect for each combination of worker and machine can be specified with the term `(0 + Machine | Worker)`, which has `S = 3` random effects per worker, one for each machine.
With an unstructured covariance matrix, the three variances and the three correlations are all estimated:
```@example CovStruct
fm_un = fit(MixedModel, @formula(score ~ 1 + Machine + (0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```

## Diagonal: `zerocorr`

[`zerocorr`](@ref) removes the correlations, keeping a separate variance for each random effect.
Here, $\lambda$ is diagonal and $\theta$ consists of its diagonal elements, the relative standard deviations.
```@example CovStruct
fm_zc = fit(MixedModel, @formula(score ~ 1 + Machine + zerocorr(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```

## Scaled identity: `homdiag`

[`homdiag`](@ref) additionally forces the variances to be equal, so that $\lambda = aI$ and $\theta = [a]$.
```@example CovStruct
fm_hd = fit(MixedModel, @formula(score ~ 1 + Machine + homdiag(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```
With one random effect per level of `Machine`, this is the same model as a scalar random effect for each combination of worker and machine:
```@example CovStruct
fm_wm = fit(MixedModel, @formula(score ~ 1 + Machine + (1 | Worker & Machine)), machines)
objective(fm_hd), objective(fm_wm)
```

## Homogeneous compound symmetry: `homcs`

[`homcs`](@ref) allows a common variance and a common correlation $\rho$ of all pairs of random effects.
It is parameterized by $\theta = [a, g]$, the two distinct singular values of $\lambda$:
```math
\lambda\lambda' = a^2\left(I - \frac{J}{S}\right) + g^2\,\frac{J}{S},
```
where $J$ is the matrix of ones.
The common variance (relative to $\sigma^2$) is $\left((S-1)a^2 + g^2\right)/S$ and the common correlation is
```math
\rho = \frac{g^2 - a^2}{(S-1)a^2 + g^2}.
```
As $a$ and $g$ range over the non-negative numbers, $\rho$ covers the whole range $[-1/(S-1), 1]$ allowed for a compound-symmetric covariance matrix: $g = 0$ gives $\rho = -1/(S-1)$, $a = g$ gives $\rho = 0$ and $a = 0$ gives $\rho = 1$.
```@example CovStruct
fm_hcs = fit(MixedModel, @formula(score ~ 1 + Machine + homcs(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```
With one random effect per level of `Machine`, this is the classical model with random effects for worker and for each combination of worker and machine, except that it also allows a negative correlation:
```@example CovStruct
fm_nest = fit(MixedModel, @formula(score ~ 1 + Machine + (1 | Worker) + (1 | Worker & Machine)), machines)
objective(fm_hcs), objective(fm_nest)
```

## Heterogeneous compound symmetry: `cs`

[`cs`](@ref) allows a separate variance for each random effect and a common correlation $\rho$ of all pairs of random effects.
It is parameterized by $\theta = [d_1, \ldots, d_S, b]$, where the $d_i$ are the relative standard deviations and $b$ determines the correlation through $c = 2b + Sb^2$ and $\rho = c/(1 + c)$:
```math
\lambda\lambda' = D R D, \qquad D = \operatorname{diag}(d_1, \ldots, d_S), \qquad R = \frac{I + cJ}{1 + c}.
```
The correlation is $0$ at $b = 0$ and $-1/(S-1)$ at $b = -1/S$, and it approaches $1$ as $b$ goes to infinity.
```@example CovStruct
fm_cs = fit(MixedModel, @formula(score ~ 1 + Machine + cs(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```
For `S = 2`, heterogeneous compound symmetry is the same as an unstructured covariance matrix, as there is only one correlation.
`cs` requires `S ≥ 2`.

## Comparing structures

The structures are nested: `homdiag` is a special case of both `zerocorr` and `homcs`, `homcs` is a special case of `cs`, and `zerocorr` and `cs` are special cases of the unstructured covariance matrix.
Nested models can be compared with likelihood-ratio tests:
```@example CovStruct
lrtest(fm_hd, fm_hcs, fm_cs, fm_un)
```
```@example CovStruct
lrtest(fm_hd, fm_zc, fm_un)
```
Here `cs` fits nearly as well as the unstructured model, with two fewer parameters, and much better than `homcs`.

## The coding of the random effects matters

An unstructured covariance matrix gives the same model for any linear reparameterization of the random effects, e.g. for different contrast codings in `lhs`.
This is not the case for the structured forms, which constrain the random effects as they are coded.
For example, `cs(1 + Machine | Worker)` constrains the random intercept and the two random contrasts between machines to have a common correlation, which is a different model from `cs(0 + Machine | Worker)`:
```@example CovStruct
fm_cs1 = fit(MixedModel, @formula(score ~ 1 + Machine + cs(1 + Machine | Worker)), machines)
objective(fm_cs), objective(fm_cs1)
```
The assumptions of common variances and correlations are most natural when the random effects are on comparable scales, e.g. one random effect for each level of a factor as above.

## Parameters, singular fits and inference

For the structured forms, the parameter vector $\theta$, as reported by `m.θ`, in the `fitlog` of the `optsum`, in profiles and in the bootstrap, holds the parameters of the structure described above, not the elements of $\lambda$.
The optimization is unconstrained, followed by a mapping of $\theta$ into a canonical region, given by `lowerbd(m)`, without changing $\Sigma$: all parameters are non-negative, except for $b$ in `cs`, which is at least $-1/S$.

A fit is singular if $\theta$ is on the boundary of the canonical region, e.g. a zero variance or a common correlation of $-1/(S-1)$.
For `cs`, a correlation of $1$ is attained only as $b$ goes to infinity, so [`issingular`](@ref) considers such a term singular when the smallest singular value of the Cholesky factor of its correlation matrix is less than `optsum.xtol_zero_abs`.

Models with structured covariances support profiling (`profile`), the parametric bootstrap (`parametricbootstrap`) and generalized linear mixed models.

## Limitations

- A term with a structured covariance may not share its grouping factor with another random-effects term, as terms with the same grouping factor are otherwise combined into one term; such a model raises an error.
- The wrappers cannot be nested, e.g. `zerocorr(cs(lhs | g))` raises an error.
- For a scalar term (`S = 1`), `homdiag` makes no difference.
- For `cs` terms with `S ≥ 3`, the default derivative-free optimizer can stop short of the optimum, especially when the common correlation is large or a variance is estimated as zero.
  A gradient-based optimizer, e.g. `fit(MixedModel, f, data; optimizer=:LD_LBFGS)`, usually reaches a better optimum and is faster, but the objective of such models can have several local optima (differing in which variances are estimated as zero), and neither optimizer finds the best one in every case.
  Comparing the objectives of fits with both is cheap insurance.

## Implementation

Each random-effects term carries a [`CovarianceStructure`](@ref) that maps $\theta$ to $\lambda$: [`Unstructured`](@ref) for ordinary and `zerocorr` terms, [`ScaledIdentity`](@ref) for `homdiag` and [`CompoundSymmetry`](@ref) for `homcs` and `cs`.
