# Gradient and Hessian computation

## Analytic gradient

For linear mixed models, [`objective_gradient!`](@ref) evaluates the gradient of the objective (negative twice the profiled log-likelihood, or the REML criterion) with respect to the covariance parameters $\theta$ analytically.
It overwrites its first argument with the gradient and returns the value of the objective.
This is the gradient used by gradient-based optimizers such as `:LD_LBFGS` (see [Modifying the optimization process](@ref)).

```@example Derivatives
using MixedModels, MixedModelsDatasets
using DisplayAs # hide
fm2 = lmm(@formula(reaction ~ 1 + days + (1+days|subj)), dataset(:sleepstudy))
DisplayAs.Text(ans) # hide
```

Called with only the gradient vector and the model, the gradient is evaluated at the current parameter values of the model, here the estimates.
The gradient is approximately zero at the optimum:
```@example Derivatives
g = similar(fm2.θ)
objective_gradient!(g, fm2)
g
```

A third argument specifies the value of $\theta$ at which to evaluate the objective and the gradient.
Note that this installs the new value of $\theta$ in the model, which modifies the model.
```@example Derivatives
fm2copy = deepcopy(fm2)
objective_gradient!(g, fm2copy, [1.0, 0.0, 1.0])
```
```@example Derivatives
g
```

### Generalized linear mixed models

For a [`GeneralizedLinearMixedModel`](@ref), `objective_gradient!` evaluates the gradient of the Laplace approximation to the deviance.
As in [`fit!`](@ref), the keyword argument `fast` determines the parameters: $[\beta; \theta]$ for `fast=false`, the default, and $\theta$ for `fast=true`.

```@example Derivatives
gm = glmm(@formula(use ~ 1 + age + urban + (1 + urban | dist)), dataset(:contra), Bernoulli();
          progress=false)
g = zeros(length(gm.β) + length(gm.θ))
objective_gradient!(g, gm)
```
```@example Derivatives
g
```

The conditional modes of the random effects depend on the parameters, and the gradient takes this into account.
It is more sensitive than the objective to errors in the conditional modes, so they are first refined by Newton's method, starting from the result of [`pirls!`](@ref).
The returned value can therefore differ slightly from the [`deviance`](@ref) of the fitted model, in particular for non-canonical links.

The gradient is not available for adaptive Gauss-Hermite quadrature (`nAGQ > 1`).

## Automatic and finite differentiation

Experimental support for computing the gradient and the Hessian of the objective function via ForwardDiff.jl and FiniteDiff.jl is provided as package extensions.
These are much slower than [`objective_gradient!`](@ref) but also provide the Hessian.
Generalized linear mixed models are supported by the FiniteDiff.jl extension only.

### via ForwardDiff.jl


The core functionality is provided by defining appropriate methods for `ForwardDiff.gradient` and `ForwardDiff.hessian`:

```@docs
ForwardDiff.gradient(::LinearMixedModel{T}, ::Vector{T}) where {T}
ForwardDiff.hessian(::LinearMixedModel{T}, ::Vector{T}) where {T}
```

#### Exact zero at optimum for trivial models

```@example Derivatives
using MixedModels, MixedModelsDatasets, ForwardDiff
using DisplayAs # hide
fm1 = lmm(@formula(yield ~ 1 + (1|batch)), dataset(:dyestuff2))
DisplayAs.Text(ans) # hide
```

```@example Derivatives
ForwardDiff.gradient(fm1)
```

```@example Derivatives
ForwardDiff.hessian(fm1)
```

#### Approximate zero at optimum for non trivial models

For the model `fm2` from above:

```@example Derivatives
ForwardDiff.gradient(fm2)
```

```@example Derivatives
ForwardDiff.hessian(fm2)
```

### via FiniteDiff.jl

The core functionality is provided by defining appropriate methods for `FiniteDiff.finite_difference_gradient` and `FiniteDiff.finite_difference_hessian`:

```@docs
FiniteDiff.finite_difference_gradient(::LinearMixedModel{T}, ::Vector{T}) where {T}
FiniteDiff.finite_difference_hessian(::LinearMixedModel{T}, ::Vector{T}) where {T}
```

```@example Derivatives
using FiniteDiff
FiniteDiff.finite_difference_gradient(fm2)
```

```@example Derivatives
FiniteDiff.finite_difference_hessian(fm2)
```

#### Generalized linear mixed models

```@docs
FiniteDiff.finite_difference_gradient(::GeneralizedLinearMixedModel{T}, ::Vector{T}) where {T}
FiniteDiff.finite_difference_hessian(::GeneralizedLinearMixedModel{T}, ::Vector{T}) where {T}
```

For the model `gm` from above, the Hessian with respect to $[\beta; \theta]$ is
```@example Derivatives
H = FiniteDiff.finite_difference_hessian(gm)
```

For models without a dispersion parameter, the objective is negative twice the (approximate) log-likelihood, up to a constant, so twice the inverse of the Hessian at the optimum is an estimate of the covariance matrix of the parameter estimates.
In contrast to [`stderror`](@ref), the resulting standard errors of the fixed effects take the uncertainty in $\theta$ into account:
```@example Derivatives
using LinearAlgebra
se = sqrt.(diag(2 * inv(H)))
[se[1:length(gm.β)] stderror(gm)]
```
This requires that the optimum is in the interior of the parameter space, i.e. that the model is not singular.
