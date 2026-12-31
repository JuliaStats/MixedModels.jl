"""
     MixedModelProfile{T<:AbstractFloat}

Type representing a likelihood profile of a [`LinearMixedModel`](@ref), including associated interpolation splines.

The function [`profile`](@ref) is used for computing profiles, while [`confint`](@ref) provides a useful method for constructing confidence intervals from a `MixedModelProfile`.

!!! note
    The exact fields and their representation are considered implementation details and are
    **not** part of the public API.
"""
struct MixedModelProfile{T<:AbstractFloat}
    m::LinearMixedModel{T}    # Model that has been profiled
    tbl::Table                # Table containing ζ, σ, β, and θ from each conditional fit
    fwd::Dict{Symbol}         # Interpolation splines for ζ as a function of a parameter
    rev::Dict{Symbol}         # Interpolation splines for a parameter as a function of ζ
end

include("utilities.jl")
include("fixefpr.jl")
include("sigmapr.jl")
include("thetapr.jl")
include("vcpr.jl")
include("rhopr.jl")

"""
    profile(m::LinearMixedModel; threshold = 4)

Return a `MixedModelProfile` for the objective of `m` with respect to the fixed-effects coefficients.

`m` is `refit!` if `!isfitted(m)`.

Profiling starts at the parameter estimate and continues until reaching a parameter bound or the absolute
value of ζ exceeds `threshold`.

For models fit by REML, the fixed-effects coefficients are not profiled because they are
integrated out of the REML criterion. Refit the model by maximum likelihood to profile them.
"""
function profile(m::LinearMixedModel; threshold=4)
    isfitted(m) || refit!(m; progress=false)
    REML = m.optsum.REML
    REML && @warn(
        "The fixed-effects coefficients are integrated out of the REML criterion and " *
            "are not profiled. Refit the model with `REML=false` to profile them."
    )
    # profiling refits m and modifies m.optsum, so save all of it to restore afterwards
    saved = deepcopy(m.optsum)
    final = copy(saved.final)
    profile = try
        tc = TableColumns(m)
        val = profileσ(m, tc; threshold) # FIXME: defer creating the splines until the whole table is constructed
        objective!(m, final)   # restore the parameter estimates
        if !REML
            for s in filter(s -> startswith(string(s), 'β'), keys(first(val.tbl)))
                profileβj!(val, tc, s; threshold)
            end
        end
        copyto!(m.optsum.final, final)
        m.optsum.fmin = objective!(m, final)
        m.optsum.finitial = saved.finitial   # used by _profileobjective!
        for s in filter(s -> startswith(string(s), 'θ'), keys(first(val.tbl)))
            profileθj!(val, s, tc; threshold)
        end
        profileσs!(val, tc; threshold)
        profileρs!(val, tc; threshold)
        MixedModelProfile(m, Table(val.tbl), val.fwd, val.rev)
    catch ex
        @error "Exception occurred in profiling; aborting..."
        rethrow()
    finally
        for f in fieldnames(typeof(saved))
            setfield!(m.optsum, f, getfield(saved, f))
        end
        objective!(m, final)   # restore the parameter estimates
    end
    return profile
end

"""
    confint(pr::MixedModelProfile; level::Real=0.95)

Compute profile confidence intervals for coefficients, variance components and correlations of the random effects, with confidence level level (by default 95%).

Parameters whose profile could not be interpolated, e.g. because the profile is flat, are
reported with their estimate and `NaN` for the lower and upper limits. Profiling warns
when this happens.

A limit for a correlation is -1 or 1 if the profile ends there before reaching the
confidence level. If one of its variance components is estimated as zero, a correlation is
undefined, and the estimate and both limits are `NaN`.

!!! note
    The API guarantee is for a Tables.jl compatible table. The exact return type is an
    implementation detail and may change in a future minor release without being considered
    breaking.

!!! note
    The "row names" indicating the associated parameter name are guaranteed to be unambiguous,
    but their precise naming scheme is not yet stable and may change in a future release
    without being considered breaking.
"""
function StatsAPI.confint(pr::MixedModelProfile{T}; level::Real=0.95) where {T}
    cutoff = sqrt(quantile(Chisq(1), level))
    rev = pr.rev
    # every profiled parameter, including those without a reverse spline
    syms = sort!(filter(k -> !startswith(string(k), 'θ'), unique(pr.tbl.p)))
    # the parameter estimates, for parameters without a reverse spline
    tc = TableColumns(pr.m)
    est = mkrow!(tc, pr.m, zero(T))
    nan = T(NaN)
    estimate = [haskey(rev, s) ? rev[s](0) : getproperty(est, s) for s in syms]
    lower = [haskey(rev, s) ? rev[s](-cutoff) : nan for s in syms]
    upper = [haskey(rev, s) ? rev[s](cutoff) : nan for s in syms]
    ρsyms = isempty(tc.corrpos) ? () : tc.cnames[tc.positions[:ρs]]
    for (s, pos) in zip(ρsyms, tc.corrpos)
        i = findfirst(==(s), syms)
        isnothing(i) && continue
        if _undefinedρ(pr.m, pos)
            estimate[i] = lower[i] = upper[i] = nan
            continue
        end
        # the profile may end at -1 or 1, where the spline must not be extrapolated
        rows = filter(r -> r.p == s, pr.tbl)
        lo, hi = first(rows), last(rows)
        getproperty(lo, s) == -1 && lo.ζ > -cutoff && (lower[i] = -one(T))
        getproperty(hi, s) == 1 && hi.ζ < cutoff && (upper[i] = one(T))
    end
    return DictTable(; par=syms, estimate, lower, upper)
end

function Base.show(io::IO, mime::MIME"text/plain", pr::MixedModelProfile)
    print(io, "MixedModelProfile -- ")
    show(io, mime, pr.tbl)
    return nothing
end

Tables.columns(pr::MixedModelProfile) = Tables.columns(pr.tbl)
