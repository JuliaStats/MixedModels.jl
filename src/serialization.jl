# the first version whose objective for families with a dispersion parameter is correct
# Earlier releases do not record their version in the file, so files saved by them are rejected
# in any case.
const _DISPERSION_OBJECTIVE_VERSION = v"5.18.0"

"""
    restoreoptsum!(m::MixedModel, io::IO; atol::Real=0, rtol::Real=atol>0 ? 0 : √eps)
    restoreoptsum!(m::MixedModel, filename; atol::Real=0, rtol::Real=atol>0 ? 0 : √eps)

Read, check, and restore the `optsum` field from a JSON stream or filename.

For a [`GeneralizedLinearMixedModel`](@ref) whose family has a dispersion parameter
(`Gamma`, `InverseGaussian`, and `Normal` with a non-identity link), only an `optsum`
saved by MixedModels.jl v$(_DISPERSION_OBJECTIVE_VERSION) or later can be restored.
Earlier versions fit these models with an incorrect objective, so their stored optimum
is not an optimum of the current one; such files throw an `ArgumentError` and
the model has to be refit.

# Files saved by older versions

Apart from this, an `optsum` saved by an older version of MixedModels.jl can be
restored, with a warning suggesting that it be resaved when fields added since are
missing. Such fields keep the default value they have in the `optsum` of `m`. The
`fitlog` is restored as follows:

- Files saved before v4.1.0 have no `fitlog`. The restored `fitlog` then contains only
  two entries: the initial and the final parameter vectors with their objective values,
  both with `status` `:unknown`. The same applies to a file with an empty `fitlog`.
- Files saved by v4.x store each entry as a pair `[θ, objective]`. These are converted
  to the current format, with a warning.
- Files saved before v5.15.0 do not record the `status` of each evaluation, i.e. whether
  the objective was actually computed or replaced by `finitial` after a failed
  evaluation (see [`OptSummary`](@ref)). Every entry from such a file is restored with
  `status` `:unknown`.

# Files saved with another optimization backend

The `backend` is restored, too, so the package that provides it, e.g. PRIMA.jl, must be
loaded before the restored model can be refit.  There is a warning if it is not available.
"""
function restoreoptsum!(m::MixedModel, filename; kwargs...)
    return open(filename, "r") do io
        return restoreoptsum!(m, io; kwargs...)
    end
end

function restoreoptsum!(
    m::LinearMixedModel{T}, io::IO; atol::Real=zero(T),
    rtol::Real=atol > 0 ? zero(T) : √eps(T),
) where {T}
    dict = JSON.parse(io)
    ops = restoreoptsum!(m.optsum, dict)
    for (par, obj_at_par) in (:initial => :finitial, :final => :fmin)
        if !isapprox(
            objective(updateL!(setθ!(m, getfield(ops, par)))), getfield(ops, obj_at_par);
            rtol, atol,
        )
            throw(
                ArgumentError(
                    "model at $par does not match stored $obj_at_par within atol=$atol, rtol=$rtol"
                ),
            )
        end
    end
    return m
end

function restoreoptsum!(
    m::GeneralizedLinearMixedModel{T}, io::IO; atol::Real=zero(T),
    rtol::Real=atol > 0 ? zero(T) : √eps(T),
) where {T}
    dict = JSON.parse(io)
    dispersion_parameter(m) && _check_dispersion_version(dict)
    ops = m.optsum

    # need to accommodate fast and slow fits
    resize!(ops.initial, length(dict["initial"]))
    resize!(ops.final, length(dict["final"]))

    # the length of the parameter vector tells us which kind of fit was saved:
    # θ alone (fast=true), β and θ (fast=false), or β, θ and log ϕ (fast=false
    # for a family with a dispersion parameter, where ϕ is a free parameter of
    # the outer optimization)
    theta_beta_len = length(m.θ) + length(m.β)
    m.ϕ[] = nothing
    if length(dict["initial"]) == theta_beta_len + 1 && dispersion_parameter(m)
        setpar! = setβθ!   # sets `m.ϕ[]` from the trailing log ϕ
        varyβ = false
    elseif length(dict["initial"]) == theta_beta_len # fast=false
        setpar! = setβθ!
        varyβ = false
    else # fast=true
        setpar! = setθ!
        varyβ = true
    end
    restoreoptsum!(ops, dict)
    # not saved before v5.16.0, but it can be inferred from the length of the parameter vector
    ops.fast = get(dict, "fast", varyβ)
    for (par, obj_at_par) in (:initial => :finitial, :final => :fmin)
        if !isapprox(
            deviance(pirls!(setpar!(m, getfield(ops, par)), varyβ), dict["nAGQ"]),
            getfield(ops, obj_at_par); rtol, atol,
        )
            throw(
                ArgumentError(
                    "model at $par does not match stored $obj_at_par within atol=$atol, rtol=$rtol"
                ),
            )
        end
    end
    return m
end

function _check_dispersion_version(dict::AbstractDict)
    saved = get(dict, "MixedModels_version", nothing)
    if isnothing(saved) || VersionNumber(saved) < _DISPERSION_OBJECTIVE_VERSION
        throw(
            ArgumentError(
                "optsum was saved by MixedModels.jl " *
                (
                    if isnothing(saved)
                        "before v$(_DISPERSION_OBJECTIVE_VERSION)"
                    else
                        "v$saved"
                    end
                ) *
                ". Versions before v$(_DISPERSION_OBJECTIVE_VERSION) fit GLMMs for families " *
                "with a dispersion parameter with an incorrect objective, so the saved " *
                "optimum is not valid and cannot be restored: refit the model instead.",
            ),
        )
    end
    return nothing
end

function restoreoptsum!(ops::OptSummary{T}, dict::AbstractDict) where {T}
    warn_old_version = true
    allowed_missing = (
        :lowerbd,           # never saved, -Inf not allowed in JSON, not used in v5
        :xtol_zero_abs,     # added in v4.25.0
        :ftol_zero_abs,     # added in v4.25.0
        :sigma,             # added in v4.1.0
        :fitlog,            # added in v4.1.0
        :backend,           # added in v4.30.0
        :rhobeg,            # added in v4.30.0
        :rhoend,            # added in v4.30.0
        :pirls_maxiter,     # added in v5.6.0
        :pirls_ftol_rel,    # added in v5.6.0
        :pirls_ftol_abs,    # added in v5.6.0
        :pirls_maxhalfstep, # added in v5.6.0
        :gradient,          # added in v5.13.0
        :gradient_sparse_density, # added in v5.13.0
        :fast,              # added in v5.16.0
    )
    dict_keys = Set(Symbol.(keys(dict)))
    nmdiff = setdiff(
        propertynames(ops),  # names in freshly created optsum
        union(dict_keys, allowed_missing), # names in saved optsum plus those we allow to be missing
    )
    if !isempty(nmdiff)
        throw(ArgumentError(string("optsum names: ", nmdiff, " not found in io")))
    end
    if length(setdiff(allowed_missing, dict_keys)) > 1 # 1 because :lowerbd
        @debug "" setdiff(allowed_missing, dict_keys)
        warn_old_version &&
            @warn "optsum was saved with an older version of MixedModels.jl: consider resaving."
        warn_old_version = false
    end

    for fld in
        (:feval, :finitial, :fmin, :ftol_rel, :ftol_abs, :maxfeval, :maxtime, :nAGQ, :REML)
        setproperty!(ops, fld, dict[string(fld)])
    end
    ops.initial_step = convert(Vector{T}, dict["initial_step"])
    ops.xtol_rel = T(dict["xtol_rel"])
    ops.xtol_abs = convert(Vector{T}, dict["xtol_abs"])
    copyto!(ops.initial, dict["initial"])
    copyto!(ops.final, dict["final"])
    ops.optimizer = Symbol(dict["optimizer"])
    ops.backend = Symbol(get(dict, "backend", ops.backend))
    ops.backend in OPTIMIZATION_BACKENDS ||
        @warn "The optimization backend :$(ops.backend) is not available. Load the package that provides it before refitting the model or displaying its optsum."
    ops.returnvalue = Symbol(dict["returnvalue"])
    ops.gradient = Symbol(get(dict, "gradient", ops.gradient))
    # compatibility with fits saved before the introduction of various extensions
    for prop in (
        :xtol_zero_abs,
        :ftol_zero_abs,
        :rhobeg,
        :rhoend,
        :pirls_maxiter,
        :pirls_ftol_rel,
        :pirls_ftol_abs,
        :pirls_maxhalfstep,
        :gradient_sparse_density,
        :fast,
    )
        fallback = getproperty(ops, prop)
        setproperty!(ops, prop, get(dict, string(prop), fallback))
    end
    ops.sigma = get(dict, "sigma", nothing)
    fitlog = get(dict, "fitlog", nothing)
    ops.fitlog = _deserialize_fitlog(fitlog, ops, warn_old_version)
    return ops
end

# before there was a fitlog....
function _deserialize_fitlog(::Nothing, ops::OptSummary{T}, ::Bool) where {T}
    # no need to warn here because we already warned with the missing field
    return Table(;
        θ=Vector{T}[ops.initial, ops.final],
        objective=T[ops.finitial, ops.fmin],
        status=[:unknown, :unknown],
    )
end

function _deserialize_fitlog(fitlog, ops::OptSummary{T}, warn_old_version::Bool) where {T}
    isempty(fitlog) &&
        return _deserialize_fitlog(nothing, ops, warn_old_version)
    if first(fitlog) isa AbstractDict
        # current format: each entry is {"θ": [...], "objective": ..., "status": ...}
        # `status` was added in v5.15.0; earlier entries did not record failed evaluations
        return Table((
            (; θ=convert(Vector{T}, entry["θ"]),
                objective=T(entry["objective"]),
                status=Symbol(get(entry, "status", "unknown"))) for entry in fitlog
        ))
    else
        # old 4.x format: each entry is [[θ...], objective]
        warn_old_version &&
            @warn "optsum was saved with an older version of MixedModels.jl: consider resaving."
        return Table((
            (; θ=convert(Vector{T}, first(entry)),
                objective=T(last(entry)), status=:unknown) for entry in fitlog
        ))
    end
end

function _optsum_to_dict(ops::OptSummary)
    d = Dict{String,Any}()
    for fn in fieldnames(typeof(ops))
        val = getfield(ops, fn)
        if val isa Symbol
            d[string(fn)] = string(val)
        elseif val isa Table
            d[string(fn)] = [
                Dict{String,Any}(
                    "θ" => collect(row.θ),
                    "objective" => row.objective,
                    "status" => string(row.status),
                ) for row in Tables.rows(val)
            ]
        else
            d[string(fn)] = val
        end
    end
    return d
end

"""
    saveoptsum(io::IO, m::MixedModel)
    saveoptsum(filename, m::MixedModel)

Save `m.optsum` in JSON format to an IO stream or a file.

The version of MixedModels.jl that saved it is recorded as `MixedModels_version`.
"""
function saveoptsum(io::IO, m::MixedModel)
    d = _optsum_to_dict(m.optsum)
    d["MixedModels_version"] = string(pkgversion(@__MODULE__))
    JSON.print(io, d)
    truncate(io, position(io))
    return nothing
end
function saveoptsum(filename, m::MixedModel)
    open(filename, "w") do io
        return saveoptsum(io, m)
    end
end
