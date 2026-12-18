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

!!! warning "Experimental feature"
    Structured covariance matrices are an experimental feature, and the parameterizations described below may change in future releases.
    Such a change would affect $\theta$ and anything reported in terms of it, e.g. `m.θ`, the `fitlog`, profiles and bootstrap tables, but not the fitted model: for fully converged fits, the estimates of the variances, correlations and fixed effects and the value of the objective should not change.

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

### From $\theta$ to $\lambda$

For unstructured and `zerocorr` terms, the elements of $\theta$ are copied directly into the lower triangle or the diagonal of $\lambda$.
For the other structures, the current $\theta$ is stored in the structure itself and the internal function `updateλ!` writes the corresponding $\lambda$:

- for `homdiag`, $\lambda$ is a `Diagonal` matrix with all diagonal elements equal to $a$;
- for `homcs` and `cs`, $\lambda$ is the lower Cholesky factor of the compound-symmetric matrix $\lambda\lambda'$.
  Each column of this factor is constant below the diagonal, so it is computed by a recursion that takes $O(S)$ operations per column rather than by a general Cholesky factorization.
  For `cs`, the factor of the correlation matrix $R$ is computed first and its $i$th row is then scaled by $|d_i|$.

The rest of the evaluation of the objective uses only $\lambda$, so it is the same as for an unstructured term with the same `S` and costs about the same.
A structured term reduces the number of parameters that the optimizer has to search over, not the cost of evaluating the objective.

### Unconstrained optimization and canonicalization

As for unstructured terms, the optimizer searches over all of $\mathbb{R}^{n_\theta}$ without bounds.
The parameterizations are chosen so that every value of $\theta$ gives a positive-semidefinite $\lambda\lambda'$ of the required form, and so that the singular boundaries, apart from a `cs` correlation of $1$, are reached at finite values of $\theta$:

- $a$, $g$ and the $d_i$ enter only through their absolute values, so changing their sign does not change $\Sigma$;
- the map $b \mapsto c = 2b + Sb^2$ is symmetric about $b = -1/S$, where it reaches its minimum $c = -1/S$, i.e. $\rho = -1/(S-1)$.

Using the absolute value of $d_i$ keeps all the correlations of a `cs` term equal.
If $\lambda$ were scaled by $d_i$ itself, a negative $d_i$ would change the sign of all correlations involving the $i$th random effect, and for `S ≥ 3` the optimizer could leave the compound-symmetric family.

After the optimization, $\theta$ is mapped into the canonical region given by `lowerbd(m)` without changing $\Sigma$: $a$, $g$ and the $d_i$ are replaced by their absolute values and a value of $b$ below $-1/S$ is reflected about $-1/S$.
This is the counterpart of flipping the signs of the columns of $\lambda$ with a negative diagonal element for unstructured terms.
Afterwards, as for unstructured terms, parameters with a lower bound of $0$ (but not $b$) that are smaller than `optsum.xtol_zero_abs` are set to zero if this increases the objective by at most `optsum.ftol_zero_abs`.

The optimization starts from the value of $\theta$ for which $\lambda\lambda' = I$: $a = 1$ for `homdiag`, $a = g = 1$ for `homcs` and $d_i = 1$, $b = 0$ for `cs`.

### Difficult regions for the optimizer

Two features of the `cs` parameterization make some optima hard to reach:

- **A correlation near 1.** $\rho$ approaches $1$ only as $b$ goes to infinity, and $d\rho/db$ decreases like $b^{-3}$, so the objective is nearly flat in $b$ when the estimated correlation is large.
  Derivative-free optimizers then shrink their trust region and stop before reaching the optimum.
  Gradient-based optimizers can also stop on the flat stretch if the change in the objective per iteration falls below `optsum.ftol_abs`; setting `ftol_abs` to zero avoids this.
- **A zero variance.** Because $\lambda$ depends on $|d_i|$, the objective has a kink at $d_i = 0$, and an optimum with a zero variance lies at the kink.
  Derivative-free optimizers often stop near, but not at, such an optimum.

For `homcs`, both singular boundaries are at finite values ($a = 0$ or $g = 0$), so neither problem arises.
A parameterization of the `cs` correlation by an angle, which puts both of its limits at finite values, was evaluated and not adopted: it narrowed but did not close the gap for derivative-free optimizers and made no difference for gradient-based ones.

Gradient-based optimizers such as `:LD_LBFGS` work with structured terms.
The gradient of the objective is first computed with respect to the elements of $\lambda$ and then transformed to a gradient with respect to $\theta$ by the chain rule through the map from $\theta$ to $\lambda$.
The derivative-free optimizer remains the default because the objective of `cs` models can have several local optima, and in some of the models we benchmarked a gradient-based optimizer converged to a worse one than the default optimizer (see `benchmark/structured_optimizers.jl` in the package repository).

### Profiling

Profiles are computed over the structure's parameters, so a `cs` term has a profile for each $d_i$ and for $b$, not for the elements of $\lambda$ or for $\rho$ directly.
When the correlation is close to 1, the profile for $b$ levels off, as larger values of $b$ change $\rho$ only slightly.
Points from this level stretch are left out of the splines used to interpolate the profile, so that the splines remain monotone.
