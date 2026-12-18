# Gradient and Hessian computation

## Analytic gradient

For linear mixed models, [`objective_gradient!`](@ref) evaluates the gradient of the objective (negative twice the profiled log-likelihood, or the REML criterion) with respect to the covariance parameters $\theta$ analytically.
It overwrites its first argument with the gradient and returns the value of the objective.
This is the gradient used by gradient-based optimizers such as `:LD_LBFGS` (see [Modifying the optimization process](@ref)).

```@example Derivatives
using MixedModels, MixedModelsDatasets
using DisplayAs # hide
fm2 = lmm(@formula(reaction ~ 1 + days + (1+days|subj)), MixedModelsDatasets.dataset(:sleepstudy))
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

The analytic gradient is not available for generalized linear mixed models.

## Automatic and finite differentiation

Experimental support for computing the gradient and the Hessian of the objective function via ForwardDiff.jl and FiniteDiff.jl is provided as package extensions.
These are much slower than [`objective_gradient!`](@ref) but also provide the Hessian.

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
fm1 = lmm(@formula(yield ~ 1 + (1|batch)), MixedModelsDatasets.dataset(:dyestuff2))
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
