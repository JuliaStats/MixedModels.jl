module MixedModelsFiniteDiffExt

using MixedModels:
    GeneralizedLinearMixedModel, LinearMixedModel, objective!, updateL!, setθ!
using MixedModels:
    GLMMGradientWorkspace, ModeWorkspace, objective_gradient!, _paramscale,
    _refined_objective!
using FiniteDiff: FiniteDiff, finite_difference_gradient, finite_difference_hessian
using FiniteDiff: finite_difference_jacobian
using LinearAlgebra: Symmetric

const FINITEDIFF = """
!!! warning "FiniteDiff.jl support is experimental."
    Compatibility with FiniteDiff.jl is experimental. The precise structure,
    including function names and method definitions, is subject to
    change without being considered a breaking change. In particular,
    the exact set of parameters included is subject to change. The
    θ parameter is always included, but whether σ and/or the fixed effects
    should be included is currently still being decided.
"""

"""
    FiniteDiff.finite_difference_gradient(model::LinearMixedModel, args...; kwargs...)

Evaluate the gradient of the objective function at the currently fitted parameter
values.

$(FINITEDIFF)
"""
function FiniteDiff.finite_difference_gradient(
    model::LinearMixedModel{T}, θ::Vector{T}=model.θ, args...; kwargs...
) where {T}
    local grad
    try
        grad = finite_difference_gradient(objective!(model), θ, args...; kwargs...)
    finally
        updateL!(setθ!(model, θ))
    end

    return grad
end

"""
    FiniteDiff.finite_difference_hessian(model::LinearMixedModel, args...; kwargs...)

Evaluate the Hessian of the objective function at the currently fitted parameter
values.

$(FINITEDIFF)
"""
function FiniteDiff.finite_difference_hessian(
    model::LinearMixedModel{T}, θ::Vector{T}=model.θ, args...; kwargs...
) where {T}
    local hess
    try
        hess = finite_difference_hessian(objective!(model), θ, args...; kwargs...)
    finally
        updateL!(setθ!(model, θ))
    end

    return hess
end

function _parameters(model::GeneralizedLinearMixedModel, fast::Bool)
    return fast ? copy(model.θ) : vcat(model.β, model.θ)
end

# The scale of the parameters: β depends on the units of the covariates, so a step size
# that is suitable for θ need not be for β.
function _scale(model::GeneralizedLinearMixedModel, x::Vector, fast::Bool)
    n = length(model.θ) + (fast ? 0 : length(model.β))
    length(x) == n || throw(DimensionMismatch("length(x) = $(length(x)) should be $n"))
    return fast ? fill!(similar(x), true) : _paramscale(model)
end

"""
    FiniteDiff.finite_difference_gradient(model::GeneralizedLinearMixedModel, x, args...;
                                          fast=false, nAGQ=model.optsum.nAGQ, kwargs...)

Evaluate the gradient of the objective function at `x`, which defaults to the current
parameter values.

The parameters are `[β; θ]` for `fast=false` and `θ` for `fast=true`, as in
[`objective_gradient!`](@ref MixedModels.objective_gradient!), which is faster and more
accurate but is limited to `nAGQ=1`.
Step sizes apply to the fixed effects relative to the size of the columns of the model matrix.
`model` is not modified.

$(FINITEDIFF)
"""
function FiniteDiff.finite_difference_gradient(
    model::GeneralizedLinearMixedModel{T}, x::Vector{T}, args...;
    fast::Bool=false, nAGQ::Integer=model.optsum.nAGQ, kwargs...,
) where {T}
    sc = _scale(model, x, fast)
    m = deepcopy(model)
    w = ModeWorkspace(m; fast)
    # PIRLS alone is not accurate enough for the small steps of finite differences
    f(z) = _refined_objective!(w, m, sc .* z, nAGQ)
    return finite_difference_gradient(f, x ./ sc, args...; kwargs...) ./ sc
end

function FiniteDiff.finite_difference_gradient(
    model::GeneralizedLinearMixedModel; fast::Bool=false, kwargs...
)
    return finite_difference_gradient(model, _parameters(model, fast); fast, kwargs...)
end

"""
    FiniteDiff.finite_difference_hessian(model::GeneralizedLinearMixedModel, x;
                                         fast=false, nAGQ=model.optsum.nAGQ, kwargs...)

Evaluate the Hessian of the objective function at `x`, which defaults to the current
parameter values.

The parameters are `[β; θ]` for `fast=false` and `θ` for `fast=true`.
For `nAGQ=1`, the Hessian is computed from central first differences of the analytic
gradient, see [`objective_gradient!`](@ref MixedModels.objective_gradient!).
Otherwise, it is computed from second differences of the objective, which is less accurate.
Step sizes apply to the fixed effects relative to the size of the columns of the model matrix.
`model` is not modified.

$(FINITEDIFF)
"""
function FiniteDiff.finite_difference_hessian(
    model::GeneralizedLinearMixedModel{T}, x::Vector{T};
    fast::Bool=false, nAGQ::Integer=model.optsum.nAGQ, kwargs...,
) where {T}
    sc = _scale(model, x, fast)
    m = deepcopy(model)
    H = if isone(nAGQ)
        w = GLMMGradientWorkspace(m; fast)
        function grad(z)
            g = similar(z)
            objective_gradient!(w, g, m, sc .* z)
            return g .*= sc
        end
        J = finite_difference_jacobian(grad, x ./ sc, Val(:central); kwargs...)
        (J .+ J') ./ 2
    else
        modes = ModeWorkspace(m; fast)
        f(z) = _refined_objective!(modes, m, sc .* z, nAGQ)
        finite_difference_hessian(f, x ./ sc; kwargs...)
    end
    return Symmetric(H ./ (sc .* sc'))
end

function FiniteDiff.finite_difference_hessian(
    model::GeneralizedLinearMixedModel; fast::Bool=false, kwargs...
)
    return finite_difference_hessian(model, _parameters(model, fast); fast, kwargs...)
end

end # module
