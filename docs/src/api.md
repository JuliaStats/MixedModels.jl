```@meta
CurrentModule = MixedModels
CollapsedDocStrings = true
```

# API

In addition to its own functionality, `MixedModels.jl` also implements extensive support for the [`StatsAPI.StatisticalModel`](https://github.com/JuliaStats/StatsAPI.jl/blob/main/src/statisticalmodel.jl) and [`StatsAPI.RegressionModel`](https://github.com/JuliaStats/StatsAPI.jl/blob/main/src/regressionmodel.jl) API.

## Types

```@autodocs
Modules = [MixedModels]
Order   = [:type]
```

## Exported Functions
```@autodocs
Modules = [MixedModels]
Public = true
Private = false
Order   = [:function]
```

## Methods from `StatsAPI.jl`, `StatsBase.jl`, `StatsModels.jl` and `GLM.jl`

```julia
aic
aicc
bic
coef
coefnames
coeftable
deviance
dispersion
dispersion_parameter
dof
dof_residual
fit
fit!
fitted
formula
informationmatrix
isfitted
islinear
leverage
loglikelihood
meanresponse
modelmatrix
model_response
nobs
predict
residuals
response
responsename
lrtest
std
stderror
vcov
weights
```

### `MixedModels.jl` "alternatives" and extensions to StatsAPI and GLM functions

The following are `MixedModels.jl`-specific functions and not simply methods for functions defined in `StatsAPI` and `GLM.jl`.

```julia
coefpvalues
condVar
condVartables
fitted!
fixef
fixefnames
glmm
isnestedcov
likelihoodratiotest # not exported
lmm
parametricbootstrap
profile
pwrss
ranef
raneftables
refit!
shortestcovint
sdest
simulate
simulate!
stderror!
varest
```

## Non-Exported Functions and Constants

Note that unless discussed elsewhere in the online documentation, non-exported functions and constants should be considered implementation details.

```@autodocs
Modules = [MixedModels]
Public  = false
Order   = [:function]
Filter = f -> !startswith(string(f), "_")
```

```@docs
MixedModels.OPTIMIZATION_BACKENDS
```
