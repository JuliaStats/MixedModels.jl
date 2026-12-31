"""
    OptSummary

Summary of an optimization

# Fields

## Tolerances, initial and final values
* `initial`: a copy of the initial parameter values in the optimization
* `finitial`: the initial value of the objective
* `final`: a copy of the final parameter values from the optimization
* `fmin`: the final value of the objective
* `feval`: the number of function evaluations
   Available backends can be examined via `OPTIMIZATION_BACKENDS`.
* `returnvalue`: the return value, as a `Symbol`. The available return values will differ between backends.
* `xtol_zero_abs`: the tolerance for a near zero parameter to be considered practically zero
* `ftol_zero_abs`: the tolerance for change in the objective for setting a near zero parameter to zero
* `maxfeval`: as in NLopt (`maxeval`) and PRIMA (`maxfun`)
* `pirls_maxiter`: maximum number of PIRLS iterations for GLMM fits
* `pirls_ftol_rel`: relative convergence tolerance for the PIRLS inner loop (compares successive deviance values)
* `pirls_ftol_abs`: absolute convergence tolerance for the PIRLS inner loop (compares successive deviance values)
* `pirls_maxhalfstep`: maximum number of step-halving iterations within each PIRLS step; exceeding this on iteration 1 is an error, on later iterations the step is accepted without halving

## Choice of optimizer and backend
* `optimizer`: the name of the optimizer used, as a `Symbol`
* `backend`: the optimization library providing the optimizer, stored as a symbol.
   The current default is `:nlopt`.
* `gradient`: the source of the gradient of the objective for gradient-based
   optimizers, as a `Symbol`. The default `:analytic` uses [`objective_gradient!`](@ref);
   `:forwarddiff` uses forward-mode automatic differentiation and requires that
   ForwardDiff.jl be loaded. This field is ignored by derivative-free optimizers.
* `gradient_sparse_density`: the density threshold below which the analytic gradient
   exploits the sparsity of blocks between scalar random-effects terms instead of using
   dense BLAS-3 kernels; see `MixedModels.GradientWorkspace`. It affects only speed and memory
   use and is ignored unless `gradient` is `:analytic` and the optimizer is gradient-based.

The current default backend is NLopt, which is a direct dependency of MixedModels.jl.
A PRIMA backend is also provided as a package extension and thus only
available when the library PRIMA is loaded.
The list of currently loaded backends is available as [`MixedModels.OPTIMIZATION_BACKENDS`](@ref).
For each individual backend, the list of available optimizers can be inspected with the function [`MixedModels.optimizers`](@ref).
Similarly, the list of applicable optimization parameters can be inspected with the function [`MixedModels.opt_params`](@ref).

!!! note "Optimizer defaults subject to change"
    The choice of backend and optimizer is subject to change without being considered a breaking
    change. If you want to guarantee a particular backend and optimizer, then you should
    explicitly load the associated backend's package (e.g. NLopt or PRIMA) and manually
    set the `optimizer` and `backend` fields.

## Backend-specific fields
* `ftol_rel`: as in NLopt, not used in PRIMA
* `ftol_abs`: as in NLopt, not used in PRIMA.
   For gradient-based NLopt optimizers (`:LD_*`), the objective seen by the optimizer is
   divided by the number of observations, less the fixed-effects rank for REML (see `ssqdenom`),
   so `ftol_abs` applies to the objective per observation. If such a fit stops on a flat stretch
   of the objective short of the optimum, e.g. a correlation of a `cs` term approaching 1,
   set `ftol_abs` to zero.
* `xtol_rel`: as in NLopt, not used in PRIMA
* `xtol_abs`: as in NLopt, not used in PRIMA
* `initial_step`: as in NLopt, not used in PRIMA.
   If it is empty, a default is filled in when the model is fitted. This is NLopt's default,
   except for GLMMs fitted with `fast=false`, where it is 0.1 for `θ` and 0.1 divided by the
   root mean square of the corresponding column of the model matrix for `β`.
* `maxtime`: as in NLopt, not used in PRIMA
* `rhobeg`: as in PRIMA, not used in NLopt
* `rhoend`: as in PRIMA, not used in NLopt

## MixedModels-specific fields, unrelated to the optimizer
* `fitlog`: A Tables.jl-compatible table with columns `θ`, `objective` and `status`. The precise type is an implementation detail.
  `status` records whether `objective` was actually computed at `θ`: it is `:ok` when it was.
  When the evaluation failed, the optimizer was given `finitial` instead and `status` records why:
  `:posdef` for a `PosDefException`, `:domain` for a `DomainError`, and `:nonfinite` for a `NaN` or infinite value.
  `status` is `:unknown` when it was not recorded, i.e. for a `fitlog` restored from a file saved
  before `status` was introduced; see [`restoreoptsum!`](@ref).
  Further values may be added in the future.
* `nAGQ`: number of adaptive Gauss-Hermite quadrature points in deviance evaluation for GLMMs
* `fast`: whether a GLMM is fit with `fast=true`, i.e. with the fixed effects optimized by PIRLS
   instead of by the nonlinear optimizer; see [`fit!`](@ref). This is set by `fit!`, used as the
   default by [`refit!`](@ref) and ignored for LMMs.
* `REML`: use the REML criterion for LMM fits
* `sigma`: a priori value for the residual standard deviation for LMM

!!! note
    The internal storage of the parameter values within `fitlog` may change in
    the future to use a different subtype of `AbstractVector` (e.g., `StaticArrays.SVector`)
    for each snapshot without being considered a breaking change.

!!! note
    The exact order and number of fields may change as support for additional backends and features
    thereof are added. In other words: use the keyword constructor and do **not** use the positional
    constructor.
"""
Base.@kwdef mutable struct OptSummary{T<:AbstractFloat}
    initial::Vector{T}
    finitial::T = Inf * one(T)
    final::Vector{T} = copy(initial)
    fmin::T = Inf * one(T)
    feval::Int = -1
    returnvalue::Symbol = :FAILURE
    xtol_zero_abs::T = T(0.001)
    ftol_zero_abs::T = T(1.e-5)
    maxfeval::Int = -1
    pirls_maxiter::Int = 10
    pirls_ftol_rel::T = T(√eps())
    pirls_ftol_abs::T = T(0.00001)
    pirls_maxhalfstep::Int = 10

    optimizer::Symbol = :LN_NEWUOA    # switched to :LN_BOBYQA for one-dimensional optimizations
    backend::Symbol = :nlopt
    gradient::Symbol = :analytic
    gradient_sparse_density::T = T(0.03)  # default is `GRAD_SPARSE_DENSITY` in gradient.jl

    # the @kwdef macro isn't quite smart enough for us to use the type parameter
    # for the default values, but we can fake it
    ftol_rel::T = T(1.0e-12)
    ftol_abs::T = T(1.0e-8)
    xtol_rel::T = zero(T)
    xtol_abs::Vector{T} = zero(initial) .+ 1e-10
    initial_step::Vector{T} = empty(initial)
    maxtime::T = -one(T)

    rhobeg::T = one(T)
    rhoend::T = rhobeg / 1_000_000

    # not SVector because we would need to parameterize on size (which breaks GLMM)
    # we could parameterize more strictly, but this is already a mutable struct
    # and not isbits, so I don't think we're going to see any real advantage
    fitlog::Table = Table(; θ=Vector{Vector{T}}(), objective=T[], status=Symbol[])
    nAGQ::Int = 1
    fast::Bool = false
    REML::Bool = false
    sigma::Union{T,Nothing} = nothing
end

function OptSummary(
    initial::Vector{T},
    optimizer::Symbol=:LN_NEWUOA; kwargs...,
) where {T<:AbstractFloat}
    return OptSummary{T}(; initial, optimizer, kwargs...)
end

# the `status` in the fitlog of an evaluation that threw `ex`
_eval_status(::PosDefException) = :posdef
_eval_status(::DomainError) = :domain

"""
    columntable(s::OptSummary, [stack::Bool=false])

Return `s.fitlog` as a `Tables.columntable`.

When `stack` is false (the default), there will be 4 columns in the result:
- `iter`: the iteration number
- `objective`: the value of the objective at that sample
- `θ`: the parameter vector at that sample
- `status`: `:ok` if `objective` was computed at `θ`, otherwise the reason the evaluation
  failed or `:unknown` if this was not recorded (see [`OptSummary`](@ref))

When `stack` is true, there will be 5 columns: `iter`, `objective`, `par`, `value`, and `status`
where `value` is the stacked contents of the `θ` vectors (the equivalent of `vcat(θ...)`)
and `par` is a vector of parameter numbers.
"""
function Tables.columntable(s::OptSummary; stack::Bool=false)
    fitlog = s.fitlog
    val = (; iter=axes(fitlog, 1), objective=fitlog.objective, θ=fitlog.θ,
        status=fitlog.status)
    stack || return val
    θ1 = first(val.θ)
    k = length(θ1)
    return (;
        iter=repeat(val.iter; inner=k),
        objective=repeat(val.objective; inner=k),
        par=repeat(1:k; outer=length(fitlog)),
        value=foldl(vcat, val.θ; init=(eltype(θ1))[]),
        status=repeat(val.status; inner=k),
    )
end

function Base.show(io::IO, ::MIME"text/plain", s::OptSummary)
    w = length("Initial parameter vector: ")
    println(io, "Initial parameter vector: ", s.initial)
    println(io, rpad("Initial objective value:", w), s.finitial)
    println(io)
    println(io, rpad("Backend:", w), s.backend)
    println(io, rpad("Optimizer:", w), s.optimizer)

    for param in opt_params(Val(s.backend))
        println(io, rpad(string(param, ":"), w), getfield(s, param))
    end
    println(io)
    println(io, rpad("Function evaluations:", w), s.feval)
    println(io, rpad("xtol_zero_abs:", w), s.xtol_zero_abs)
    println(io, rpad("ftol_zero_abs:", w), s.ftol_zero_abs)
    println(io, rpad("pirls_maxiter:", w), s.pirls_maxiter)
    println(io, rpad("pirls_ftol_rel:", w), s.pirls_ftol_rel)
    println(io, rpad("pirls_ftol_abs:", w), s.pirls_ftol_abs)
    println(io, rpad("pirls_maxhalfstep:", w), s.pirls_maxhalfstep)
    println(io, rpad("Final parameter vector:", w), s.final)
    println(io, rpad("Final objective value:", w), s.fmin)
    println(io, rpad("Return code:", w), s.returnvalue)
    return nothing
end

Base.show(io::IO, s::OptSummary) = Base.show(io, MIME("text/plain"), s)

function Base.:(==)(o1::OptSummary{T}, o2::OptSummary{T}) where {T}
    return all(fieldnames(OptSummary)) do fn
        return getfield(o1, fn) == getfield(o2, fn)
    end
end

"""
    OPTIMIZATION_BACKENDS

A list of currently available optimization backends.
"""
const OPTIMIZATION_BACKENDS = Symbol[]
optimize!(m::MixedModel; kwargs...) = optimize!(m, Val(m.optsum.backend); kwargs...)

"""
    optimize!(::LinearMixedModel, ::Val{backend}; kwargs...)
    optimize!(::GeneralizedLinearMixedModel, ::Val{backend}; kwargs...)

Perform optimization on a mixed model, minimizing the objective.

`optimize!` set ups the call to the backend optimizer using the options contained in the
model's `optsum` field. It then calls that optimizer and returns `xmin, fmin`.
Providing support for a new backend involves defining appropriate `optimize!` methods
with the second argument of type `::Val{:backend_name}` and adding `:backend_name` to
`OPTIMIZATION_BACKENDS`. Similarly, a method `opt_params(::Val{:backend_name})` should
be defined, which returns the optimization parameters (e.g. `xtol_abs` or `rho_end`) used
by the backend.

Common keyword arguments are `progress` to show a progress meter as well as
`nAQG` and `fast` for GLMMs.
"""
function optimize! end

"""
    opt_params(::Val{backend})

Return a collection of the fields of [`OptSummary`](@ref) used by backend.

`:xtol_zero_abs`, `:ftol_zero_abs` do not need to be specified because
they are used _after_ optimization and are thus shared across backends.
"""
function opt_params end

opt_params(s::Symbol) = opt_params(Val(s))

"""
    optimizers(::Val{backend})

Return a collection of the algorithms supported by the backend.

!!! note
    The names of the algorithms are not necessarily consistent across backends.
    For example, NLopt has `:LN_BOBYQA` and PRIMA has `:bobyqa` for Powell's
    BOBYQA algorithm. In other words, we have not yet abstracted over the
    backends' differing naming conventions for algorithms.
"""
function optimizers end

optimizers(s::Symbol) = optimizers(Val(s))
