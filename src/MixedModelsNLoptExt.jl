module MixedModelsNLoptExt # not actually an extension at the moment

using ..MixedModels
using ..MixedModels:
    objective!, _objective!, rectify!, ssqdenom,
    GradientWorkspace, GLMMGradientWorkspace, objective_gradient!, _refined_objective!,
    _paramscale, _eval_status
# are part of the package's dependencies and will not be part
# of the extension's dependencies
using ..MixedModels.ProgressMeter: ProgressMeter, ProgressUnknown

# stdlib
using LinearAlgebra: PosDefException
# will be a weakdep when this is moved to an extension
using NLopt: NLopt, Opt

function __init__()
    push!(MixedModels.OPTIMIZATION_BACKENDS, :nlopt)
    return nothing
end

const NLoptBackend = Val{:nlopt}

# does this NLopt optimizer use gradients?
_gradbased(optimizer::Symbol) = startswith(string(optimizer), "LD")

function MixedModels.optimize!(m::LinearMixedModel, ::NLoptBackend;
    progress::Bool=true,
    kwargs...)
    optsum = m.optsum
    prog = ProgressUnknown(; desc="Minimizing", showspeed=true)
    empty!(optsum.fitlog)
    # gradient workspace, created only for the LD_* optimizers
    gradws = if !_gradbased(optsum.optimizer)
        nothing
    elseif optsum.gradient == :analytic
        GradientWorkspace(m)
    elseif optsum.gradient == :forwarddiff
        hasmethod(MixedModels.fd_gradient_workspace, Tuple{typeof(m)}) ||
            throw(
                ArgumentError(
                    "gradient=:forwarddiff requires that ForwardDiff.jl be loaded, e.g. `using ForwardDiff`"
                ),
            )
        MixedModels.fd_gradient_workspace(m)
    else
        throw(
            ArgumentError(
                "gradient must be :analytic or :forwarddiff, got $(optsum.gradient)"),
        )
    end
    # The gradient-based optimizers see the per-observation objective: the objective
    # and its gradient scale with the number of observations, so on that scale the
    # identity is a poor initial inverse-Hessian estimate and the first line-search
    # step of e.g. LBFGS overshoots wildly for large data sets.  fitlog, the progress
    # display, and the returned fmin remain on the usual deviance scale.
    scale = isnothing(gradws) ? 1.0 : Float64(ssqdenom(m))

    function obj(x, g)
        isnothing(gradws) && !isempty(g) &&
            throw(ArgumentError("g should be empty for this objective"))
        status = :ok
        val = if isempty(g) && x == optsum.initial
            # fast path since we've already evaluated the initial value
            optsum.finitial
        else
            try
                if isempty(g)
                    objective!(m, x)
                else
                    val′ = _objective_gradient!(gradws, g, m, x)
                    g ./= scale
                    val′
                end
            catch ex
                # This can happen when the optimizer drifts into an area where
                # there isn't enough shrinkage. Why finitial? It is the value at the
                # starting point, so the failed point is never better than a point the
                # optimizer has already evaluated and won't be returned as the optimum.
                # This holds for a warm start too, where finitial is close to the minimum.
                # Using Inf messes up the quadratic approximation in BOBYQA.
                # A zero gradient is the least harmful signal we can hand a line
                # search in that state.
                ex isa PosDefException || rethrow()
                isempty(g) || fill!(g, false)
                status = _eval_status(ex)
                optsum.finitial
            end
        end
        progress && ProgressMeter.next!(prog; showvalues=[(:objective, val)])
        push!(optsum.fitlog, (; θ=copy(x), objective=val, status))
        return val / scale
    end

    # ftol_rel is invariant under the scaling; ftol_abs applies to the scaled
    # objective, i.e. it acts as a per-observation absolute tolerance
    opt = Opt(optsum)
    NLopt.min_objective!(opt, obj)
    fmin, xmin, ret = NLopt.optimize!(opt, copyto!(optsum.final, optsum.initial))
    fmin *= scale
    ProgressMeter.finish!(prog)
    fmin = _best_evaluated!(xmin, fmin, optsum.fitlog)
    optsum.feval = opt.numevals
    optsum.returnvalue = ret
    _check_nlopt_return(ret)
    return xmin, fmin
end

# dispatch between the analytic gradient and a gradient source provided by an
# extension (whose workspace type is not nameable here)
function _objective_gradient!(w::GradientWorkspace, g, m::LinearMixedModel, x)
    return objective_gradient!(w, g, m, x)
end
function _objective_gradient!(w, g, m::LinearMixedModel, x)
    return MixedModels.fd_objective_gradient!(w, g, m, x)
end

# Default initial step of the optimizers for the scaled parameters of a GLMM with
# `fast=false`.  NLopt's default is the starting value of each parameter, which for the
# fixed effects can be close to zero.  LN_BOBYQA then hardly changes such a parameter, and
# LN_NEWUOA uses the smallest of the steps for all parameters.
const GLMM_INITIAL_STEP = 0.1

function MixedModels.optimize!(m::GeneralizedLinearMixedModel, ::NLoptBackend;
    progress::Bool=true,
    fast::Bool=false, verbose::Bool=false, nAGQ=1,
    kwargs...)
    optsum = m.optsum
    prog = ProgressUnknown(; desc="Minimizing", showspeed=true)
    empty!(optsum.fitlog)
    # gradient workspace, created only for the LD_* optimizers
    gradws = if _gradbased(optsum.optimizer)
        isone(nAGQ) || throw(
            ArgumentError("gradient-based optimizers are only available for nAGQ=1")
        )
        optsum.gradient == :analytic || throw(
            ArgumentError(
                "gradient must be :analytic for a GeneralizedLinearMixedModel, got $(optsum.gradient)"
            ),
        )
        GLMMGradientWorkspace(m; fast)
    else
        nothing
    end
    # the gradient-based optimizers see the per-observation objective, as for a
    # LinearMixedModel; fitlog etc. remain on the deviance scale
    scale = isnothing(gradws) ? 1.0 : Float64(length(m.y))

    # The optimizers are sensitive to the scaling of the parameters, so they see the fixed
    # effects relative to the size of the columns of X.
    sc = fast ? nothing : _paramscale(m)
    if !isnothing(sc) && isempty(optsum.initial_step)
        optsum.initial_step = GLMM_INITIAL_STEP .* sc
    end

    # The value of the objective where its evaluation fails.  The gradient is set to zero at
    # such points, so with the initial value of the objective, the gradient-based optimizers
    # could accept one and stop there.  A larger value makes the line search reject it.
    finitial = optsum.finitial = _objective!(m, optsum.initial, Val(fast); verbose, nAGQ)
    failval = isnothing(gradws) ? finitial : finitial + max(abs(finitial), scale)

    function obj(z, g)
        x = isnothing(sc) ? z : sc .* z
        isnothing(gradws) && !isempty(g) &&
            throw(ArgumentError("g should be empty for this objective"))
        status = :ok
        val = try
            if isnothing(gradws)
                _objective!(m, x, Val(fast); verbose, nAGQ)
            elseif isempty(g)
                _refined_objective!(gradws.modes, m, x)
            else
                val′ = objective_gradient!(gradws, g, m, x)
                g ./= scale
                isnothing(sc) || (g .*= sc)
                val′
            end
        catch ex
            # this allows us to recover from models where e.g. the link isn't
            # as constraining as it should be
            ex isa Union{PosDefException,DomainError} || rethrow()
            x == optsum.initial && rethrow()
            status = _eval_status(ex)
            failval
        end
        # A non-finite value (e.g. NaN when a trial β makes the working weights vanish)
        # poisons the quadratic model of BOBYQA and NEWUOA, so treat it like a failed
        # evaluation.
        if !(isfinite(val) && all(isfinite, g))
            status = :nonfinite
            val = failval
        end
        # a zero gradient is the least harmful signal for the line search
        status == :ok || fill!(g, false)
        push!(optsum.fitlog, (; θ=copy(x), objective=val, status))
        verbose && println(round(val; digits=5), " ", x)
        progress && ProgressMeter.next!(prog; showvalues=[(:objective, val)])
        return val / scale
    end

    opt = Opt(optsum)
    NLopt.min_objective!(opt, obj)
    copyto!(optsum.final, optsum.initial)
    if !isnothing(sc)
        optsum.final ./= sc
        # `optsum` has the tolerances and steps for the unscaled parameters
        NLopt.initial_step!(opt, optsum.initial_step ./ sc)
        if length(optsum.xtol_abs) == length(sc)
            NLopt.xtol_abs!(opt, optsum.xtol_abs ./ sc)
        end
    end
    fmin, xmin, ret = NLopt.optimize(opt, optsum.final)
    isnothing(sc) || (xmin .*= sc)
    fmin *= scale
    ProgressMeter.finish!(prog)
    fmin = _best_evaluated!(xmin, fmin, optsum.fitlog)

    optsum.feval = opt.numevals
    optsum.returnvalue = ret
    _check_nlopt_return(ret)
    if !isnothing(gradws)
        # The gradient is evaluated at more accurate conditional modes than those from PIRLS
        # alone.  Report the usual value, for comparability with other optimizers.
        fmin = _objective!(m, xmin, Val(fast); verbose, nAGQ)
    end

    return xmin, fmin
end

"""
    _best_evaluated!(xmin, fmin, fitlog)

Return the objective value for the optimizer result `xmin`, replacing `xmin` in place
with the best point in `fitlog` if `xmin` was never evaluated.

NEWUOA can return a point that it never evaluated, built from uninitialized memory,
when it stops during its initialization phase (e.g. on `maxfeval` or `maxtime`),
so we fall back to the best point that was actually evaluated.
See https://github.com/stevengj/nlopt/issues/667
"""
function _best_evaluated!(xmin, fmin, fitlog)
    isempty(fitlog) && return fmin
    if all(r -> r.θ != xmin, fitlog)
        best = argmin(r -> r.objective, fitlog)
        copyto!(xmin, best.θ)
        fmin = best.objective
    end
    return fmin
end

# Number of previous updates stored by LBFGS. NLopt's default allocates megabytes of storage
# for each optimization, which can dominate the fitting time for small models, e.g. in the
# bootstrap. Each iteration adds at most one update, so as long as a fit takes fewer than
# this many evaluations (in practice < 100), no update is discarded and the iterates are
# identical to those with NLopt's default. To use NLopt's default, set this to 0.
const LBFGS_VECTOR_STORAGE = Ref(256)

function NLopt.Opt(optsum::OptSummary, optimizer::Symbol=optsum.optimizer)
    n = length(optsum.initial)

    if optimizer == :LN_NEWUOA && isone(n) # :LN_NEWUOA doesn't allow n == 1
        optimizer = optsum.optimizer = :LN_BOBYQA
    end
    opt = NLopt.Opt(optimizer, n)
    NLopt.ftol_rel!(opt, optsum.ftol_rel) # relative criterion on objective
    NLopt.ftol_abs!(opt, optsum.ftol_abs) # absolute criterion on objective
    NLopt.xtol_rel!(opt, optsum.xtol_rel) # relative criterion on parameter values
    if length(optsum.xtol_abs) == n  # not true for fast=false optimization in GLMM
        NLopt.xtol_abs!(opt, optsum.xtol_abs) # absolute criterion on parameter values
    end
    NLopt.maxeval!(opt, optsum.maxfeval)
    NLopt.maxtime!(opt, optsum.maxtime)
    optimizer == :LD_LBFGS && NLopt.vector_storage!(opt, LBFGS_VECTOR_STORAGE[])
    if isempty(optsum.initial_step)
        optsum.initial_step = NLopt.initial_step(opt, optsum.initial)
    else
        NLopt.initial_step!(opt, optsum.initial_step)
    end
    return opt
end

const _NLOPT_FAILURE_MODES = [
    :FAILURE,
    :INVALID_ARGS,
    :OUT_OF_MEMORY,
    :FORCED_STOP,
    :MAXEVAL_REACHED,
    :MAXTIME_REACHED,
]

function _check_nlopt_return(ret, failure_modes=_NLOPT_FAILURE_MODES)
    ret == :ROUNDOFF_LIMITED && @warn("NLopt was roundoff limited")
    if ret ∈ failure_modes
        @warn("NLopt optimization failure: $ret")
    end
end

function MixedModels.opt_params(::NLoptBackend)
    return [:ftol_rel, :ftol_abs, :xtol_rel, :xtol_abs, :initial_step, :maxfeval, :maxtime]
end

function MixedModels.optimizers(::NLoptBackend)
    return [:LN_NEWUOA, :LN_BOBYQA, :LN_COBYLA, :LN_NELDERMEAD, :LN_PRAXIS,
        :LD_LBFGS, :LD_MMA, :LD_SLSQP]
end

# the profiling objectives do not evaluate gradients, so profiling a model that was
# fitted with a gradient-based optimizer falls back to a derivative-free one
function _derivfree(optimizer::Symbol)
    return _gradbased(optimizer) ? :LN_BOBYQA : optimizer
end

function MixedModels.profilevc(obj, optsum::OptSummary, ::NLoptBackend; kwargs...)
    opt = NLopt.Opt(optsum, _derivfree(optsum.optimizer))
    NLopt.min_objective!(opt, obj)
    fmin, xmin, ret = NLopt.optimize!(opt, copyto!(optsum.final, optsum.initial))
    _check_nlopt_return(ret)
    obj(xmin)   # leave the model at the minimizer, not the last evaluation

    return fmin, xmin
end

function MixedModels.profileobj!(obj,
    m::LinearMixedModel{T}, θ::AbstractVector{T}, osj::OptSummary, ::NLoptBackend;
    kwargs...) where {T}
    opt = NLopt.Opt(osj, _derivfree(osj.optimizer))
    NLopt.min_objective!(opt, obj)
    fmin, xmin, ret = NLopt.optimize(opt, copyto!(osj.final, osj.initial))
    _check_nlopt_return(ret)
    obj(xmin)   # leave the model at the minimizer, not the last evaluation
    rectify!(m)
    return fmin
end

end # module
