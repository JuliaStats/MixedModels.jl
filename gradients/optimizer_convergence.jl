# Convergence traces of every optimizer available for a `LinearMixedModel`, over a
# suite of models chosen to vary the number of parameters (nθ), the number of
# observations (n) and the sizes of the blocks of L.
#
# For every (model, optimizer) pair the complete `optsum.fitlog` (the objective at
# every evaluation) is stored, together with a one-row summary (evaluations, time,
# return code, cost of one objective and one gradient evaluation at the optimum).
# Plots and tables are produced by `optimizer_convergence.qmd` from these files.
#
# The suite has two parts:
#
# * real data: every LMM-appropriate dataset in MixedModelsDatasets, each with a
#   ladder of models of increasing complexity (intercepts only → zerocorr →
#   maximal), plus subject subsamples of the largest datasets, along which both n
#   and the number of subjects grow;
# * simulated data: crossed subject × item designs with k-dimensional random
#   effects on both factors, on a grid in k (nθ = k(k+1)), in the number of levels
#   (n and q grow together), and in the replications per cell (n grows at fixed q).
#
# Usage (driver mode; spawns one subprocess per configuration):
#
#     julia +1.10 --startup-file=no --project=gradients gradients/optimizer_convergence.jl [options]
#
# Options are `--key=value`; `--key` means `--key=true` and `--no-key` `--key=false`:
#
#     --tiers=small,medium,large       size tiers to run (`huge` is opt-in)
#     --families=real,sim              real datasets and/or simulated data
#     --models=kb07_max,sim_k2_m50_r1  explicit model list, overrides tiers/families
#     --optimizers=...                 comma-separated `backend:algorithm`, e.g.
#                                      nlopt:LN_NEWUOA,prima:bobyqa; default below
#     --maxtime=900                    seconds per fit (NLopt only; PRIMA has no time
#                                      limit and is capped by --maxfeval instead)
#     --maxfeval=-1                    evaluations per fit; -1 = backend default
#                                      (unlimited for NLopt, 500·nθ for PRIMA)
#     --killafter=3600                 wall-clock seconds per optimizer after which the
#                                      driver kills a worker (a safety net for PRIMA)
#     --ftol_rel=default               override `optsum.ftol_rel` (also ftol_abs,
#                                      xtol_rel, rhoend); `default` keeps the package's
#     --seconds=2                      time budget for timing one evaluation at the optimum
#     --storages=0,10,50,256,1000      LBFGS vector storage sizes to time (see below); 0 is
#                                      NLopt's own default, and an empty list skips this
#     --storagemaxfit=1                skip that timing for models which `LD_LBFGS` takes
#                                      more than this many seconds to fit
#     --storageseconds=5               time budget per model for that timing
#     --blasthreads=0                  BLAS threads in the workers; 0 = BLAS default
#     --force                          rerun configurations that already have results
#     --list                           list the selected suite and exit
#
# Each model runs in its own process, which fits it with every optimizer in turn.
# Results are written to `gradients/optimizer_convergence/`, where
# `optimizer_convergence.qmd` reads them, one pair of files per (model, optimizer), so an
# interrupted run resumes where it stopped; `--force` recomputes.  Each fit is preceded by a short warm-up fit of the
# same configuration and then timed as a `refit!` from the default starting values,
# so the reported time excludes compilation.
#
# The number of previous updates that `LD_LBFGS` stores (NLopt's `vector_storage`)
# determines the fixed cost of a fit and, if it is small, limits the history used to
# approximate the Hessian.  A further process per model therefore times complete
# fits with each of `--storages` and, for comparison, with `LN_NEWUOA` and `LN_BOBYQA`,
# and writes `<model>/lbfgs_storage.arrow` with one row per configuration.
#
# The cost of an evaluation depends on the sizes of the blocks of L, so these are written
# to `<model>/structure.arrow`.  That only requires constructing the model; to add the
# files to existing results without fitting anything, use `--optimizers= --storages=`.

using MixedModels
using MixedModels: FormulaTerm, GradientWorkspace
using MixedModelsDatasets: dataset
using NLopt: NLopt
using StatsModels: term
using Arrow
using PRIMA, PRIMA_jll   # loads MixedModelsPRIMAExt
using LinearAlgebra: BLAS, cholesky, Symmetric
using Random: Xoshiro, randn, shuffle!
using Statistics: median
using Tables
using Printf: @sprintf
using Logging: with_logger, NullLogger

#####
##### the model suite
#####

struct ConvModel
    name::String         # unique identifier, also the file name stem
    dataset::String      # data source; the plots facet by it
    family::Symbol       # :real or :sim
    tier::Symbol         # :small, :medium, :large, :huge
    formula::FormulaTerm
    contrasts::Dict{Symbol,Any}
    data::Function       # () -> column table
    note::String
end

grp(syms::Symbol...) = Dict{Symbol,Any}(s => Grouping() for s in syms)
helm(syms::Symbol...) = Dict{Symbol,Any}(s => HelmertCoding() for s in syms)

function realmodel(name, dsname, tier, formula, contrasts, note; prep=identity)
    data = () -> prep(Tables.columntable(dataset(dsname)))
    return ConvModel(name, string(dsname), :real, tier, formula, contrasts, data, note)
end

# derived columns
withsq(col::Symbol) = d -> merge(d, NamedTuple{(Symbol(col, :2),)}((abs2.(d[col]),)))
centered(col::Symbol, c) = d -> merge(d, NamedTuple{(col,)}((d[col] .- c,)))

"""
    subsample(group::Symbol, frac)

Keep all rows of a deterministic, evenly spaced fraction `frac` of the levels of
`group`, so that the subsample has the same within-level structure as the full data.
"""
function subsample(group::Symbol, frac::Real)
    return function (d)
        levs = sort!(unique(d[group]))
        nkeep = max(2, round(Int, frac * length(levs)))
        keep = Set(levs[round.(Int, range(1, length(levs); length=nkeep))])
        rows = findall(in(keep), d[group])
        return map(v -> v[rows], d)
    end
end

#####
##### fggk21 (Emotikon), following SMLP2026; see optimizer_benchmark.jl
#####

fggk21_full(d) = merge(d, (; a1=d.age .- 8.5))
fggk21_sample(d) = subsample(:Child, 2000 / length(unique(d.Child)))(fggk21_full(d))

const FGGK21_CONTRASTS = Dict{Symbol,Any}(
    :Test => SeqDiffCoding(; levels=["Run", "Star_r", "S20_r", "SLJ", "BPT"]),
    :Sex => SeqDiffCoding(; levels=["male", "female"]),
    :School => Grouping(), :Child => Grouping(), :Cohort => Grouping())

#####
##### real-data ladders
#####

function realmodels()
    kb07c = merge(grp(:subj, :item), helm(:spkr, :prec, :load))
    mrk17c = merge(grp(:subj, :item), helm(:F, :P, :Q, :lQ, :lT))
    instc = merge(grp(:s, :d), helm(:service))
    ctr = Dict{Symbol,Any}(:CTR => SeqDiffCoding(; levels=["val", "sod", "dos", "dod"]))
    return ConvModel[
        realmodel("dyestuff", :dyestuff, :small,
            @formula(yield ~ 1 + (1 | batch)), grp(:batch), "one scalar term"),
        realmodel("dyestuff2", :dyestuff2, :small,
            @formula(yield ~ 1 + (1 | batch)), grp(:batch),
            "one scalar term, singular optimum"),
        realmodel("pastes_1", :pastes, :small,
            @formula(strength ~ 1 + (1 | batch)), grp(:batch), "one scalar term"),
        realmodel("pastes_nested", :pastes, :small,
            @formula(strength ~ 1 + (1 | batch / cask)), grp(:batch, :cask),
            "nested scalar terms"),
        realmodel("penicillin", :penicillin, :small,
            @formula(diameter ~ 1 + (1 | plate) + (1 | sample)), grp(:plate, :sample),
            "crossed scalar terms"),
        realmodel("machines_1", :machines, :small,
            @formula(score ~ 1 + Machine + (1 | Worker)), grp(:Worker),
            "one scalar term"),
        realmodel("machines_nested", :machines, :small,
            @formula(score ~ 1 + Machine + (1 | Worker) + (1 | Worker & Machine)),
            grp(:Worker), "nested scalar terms"),
        realmodel("machines_vec", :machines, :small,
            @formula(score ~ 1 + Machine + (1 + Machine | Worker)), grp(:Worker),
            "3×3 faces on 6 workers"),
        realmodel("sleepstudy_1", :sleepstudy, :small,
            @formula(reaction ~ 1 + days + (1 | subj)), grp(:subj), "one scalar term"),
        realmodel("sleepstudy_zc", :sleepstudy, :small,
            @formula(reaction ~ 1 + days + zerocorr(1 + days | subj)), grp(:subj),
            "diagonal Λ"),
        realmodel("sleepstudy_vec", :sleepstudy, :small,
            @formula(reaction ~ 1 + days + (1 + days | subj)), grp(:subj), "2×2 faces"),
        realmodel("oxboys_1", :oxboys, :small,
            @formula(height ~ 1 + age + (1 | Subj)), grp(:Subj), "one scalar term"),
        realmodel("oxboys_vec", :oxboys, :small,
            @formula(height ~ 1 + age + (1 + age | Subj)), grp(:Subj), "2×2 faces"),
        realmodel("oxboys_quad", :oxboys, :small,
            @formula(height ~ 1 + age + age2 + (1 + age + age2 | Subj)), grp(:Subj),
            "3×3 faces"; prep=withsq(:age)),
        realmodel("elstongrizzle_1", :elstongrizzle, :small,
            @formula(resp ~ 1 + time + (1 | Subj)), grp(:Subj), "one scalar term";
            prep=centered(:time, 8.75)),
        realmodel("elstongrizzle_vec", :elstongrizzle, :small,
            @formula(resp ~ 1 + time + (1 + time | Subj)), grp(:Subj), "2×2 faces";
            prep=centered(:time, 8.75)),
        realmodel("elstongrizzle_quad", :elstongrizzle, :small,
            @formula(resp ~ 1 + time + time2 + (1 + time + time2 | Subj)), grp(:Subj),
            "3×3 faces"; prep=withsq(:time) ∘ centered(:time, 8.75)),
        realmodel("box_1", :box, :small,
            @formula(resp ~ 1 + Group * time + (1 | Subj)), grp(:Subj),
            "one scalar term"; prep=centered(:time, 2)),
        realmodel("box_vec", :box, :small,
            @formula(resp ~ 1 + Group * time + (1 + time | Subj)), grp(:Subj),
            "2×2 faces"; prep=centered(:time, 2)),
        realmodel("oxide_nested", :oxide, :small,
            @formula(Thickness ~ 1 + Source + (1 | Lot / Wafer)), grp(:Lot, :Wafer),
            "nested scalar terms"),
        realmodel("oxide_vec", :oxide, :small,
            @formula(Thickness ~ 1 + Source + (1 + Source | Lot) +
                (1 + Source | Lot & Wafer)), Dict{Symbol,Any}(),
            "nested vector-valued terms"),
        realmodel("kb07_int", :kb07, :small,
            @formula(rt_trunc ~ 1 + spkr * prec * load + (1 | subj) + (1 | item)), kb07c,
            "crossed intercepts"),
        realmodel("kb07_zc", :kb07, :small,
            @formula(rt_trunc ~ 1 + spkr * prec * load +
                zerocorr(1 + spkr + prec + load | subj) +
                zerocorr(1 + spkr + prec + load | item)), kb07c,
            "crossed zerocorr, 4 + 4 variance components"),
        realmodel("kb07_subj", :kb07, :small,
            @formula(rt_trunc ~ 1 + spkr * prec * load +
                (1 + spkr + prec + load | subj) + (1 | item)), kb07c,
            "4×4 faces for subjects, intercepts for items"),
        realmodel("kb07_max", :kb07, :small,
            @formula(rt_trunc ~ 1 + spkr * prec * load +
                (1 + spkr + prec + load | subj) + (1 + spkr + prec + load | item)), kb07c,
            "maximal crossed model"),
        realmodel("kwdyz11_int", :kwdyz11, :medium,
            @formula(rt ~ 1 + CTR + (1 | Subj) + (1 | Item)), merge(ctr, grp(:Subj, :Item)),
            "crossed intercepts"),
        realmodel("kwdyz11_zc", :kwdyz11, :medium,
            @formula(rt ~ 1 + CTR + zerocorr(1 + CTR | Subj) + zerocorr(1 + CTR | Item)),
            merge(ctr, grp(:Subj, :Item)), "crossed zerocorr"),
        realmodel("kwdyz11_max", :kwdyz11, :medium,
            @formula(rt ~ 1 + CTR + (1 + CTR | Subj) + (1 + CTR | Item)),
            merge(ctr, grp(:Subj, :Item)), "crossed 4×4 faces"),
        realmodel("kkl15_1", :kkl15, :medium,
            @formula(rt ~ 1 + CTR + (1 | Subj)), merge(ctr, grp(:Subj)), "one scalar term"),
        realmodel("kkl15_zc", :kkl15, :medium,
            @formula(rt ~ 1 + CTR + zerocorr(1 + CTR | Subj)), merge(ctr, grp(:Subj)),
            "diagonal Λ"),
        realmodel("kkl15_vec", :kkl15, :medium,
            @formula(rt ~ 1 + CTR + (1 + CTR | Subj)), merge(ctr, grp(:Subj)),
            "4×4 faces"),
        realmodel("mrk17_int", :mrk17_exp1, :medium,
            @formula(1000 / rt ~ 1 + F * P * Q * lQ * lT + (1 | item) + (1 | subj)), mrk17c,
            "crossed intercepts"),
        realmodel("mrk17_zc", :mrk17_exp1, :medium,
            @formula(1000 / rt ~ 1 + F * P * Q * lQ * lT +
                zerocorr(1 + P + Q + lQ + lT | item) +
                zerocorr(1 + F + P + Q + lQ + lT | subj)), mrk17c,
            "crossed zerocorr, 5 + 6 variance components"),
        realmodel("mrk17_max", :mrk17_exp1, :medium,
            @formula(1000 / rt ~ 1 + F * P * Q * lQ * lT +
                (1 + P + Q + lQ + lT | item) + (1 + F + P + Q + lQ + lT | subj)), mrk17c,
            "maximal crossed model"),
        realmodel("insteval_2", :insteval, :medium,
            @formula(y ~ 1 + service + (1 | s) + (1 | d)), instc, "two crossed intercepts"),
        realmodel("insteval_3", :insteval, :medium,
            @formula(y ~ 1 + service + (1 | s) + (1 | d) + (1 | dept)), instc,
            "three crossed intercepts"),
        realmodel("insteval_vec", :insteval, :medium,
            @formula(y ~ 1 + service + (1 | s) + (1 | d) + (1 + service | dept)), instc,
            "scalar and vector-valued terms"),
        realmodel("d3_int", :d3, :medium,
            @formula(y ~ 1 + u + (1 | g) + (1 | h) + (1 | i)), grp(:g, :h, :i),
            "three crossed intercepts"),
        realmodel("d3_vec", :d3, :medium,
            @formula(y ~ 1 + u + (1 + u | g) + (1 + u | h) + (1 + u | i)), grp(:g, :h, :i),
            "three crossed 2×2 terms"),
        realmodel("ml1m", :ml1m, :large,
            @formula(Y ~ 1 + (1 | G) + (1 | H)), grp(:G, :H), "n = 10^6, 2θ"),
        # elp_ldt: the same crossed-intercepts model on growing subject subsamples
        [realmodel("elp_ldt_s$(round(Int, 100f))", :elp_ldt_trial,
            f < 0.1 ? :medium : (f < 1 ? :large : :huge),
            @formula(rt ~ 1 + (1 | subj) + (1 | item)), grp(:subj, :item),
            "$(round(Int, 100f))% of the subjects";
            prep=subsample(:subj, f)) for f in (1 / 32, 1 / 8, 1 / 2, 1)]...,
        # fggk21: 2000-child teaching subsample and the full data
        realmodel("fggk21s_ovi", :fggk21, :medium,
            @formula(zScore ~ 1 + Test * a1 * Sex + (1 | Child)), FGGK21_CONTRASTS,
            "2000 children, child intercepts"; prep=fggk21_sample),
        realmodel("fggk21s_zcp", :fggk21, :medium,
            @formula(zScore ~ 1 + Test * a1 * Sex + zerocorr(1 + Test | Child)),
            FGGK21_CONTRASTS, "2000 children, 5 variance components"; prep=fggk21_sample),
        realmodel("fggk21s_child", :fggk21, :medium,
            @formula(zScore ~ 1 + Test * a1 * Sex + (1 + Test | Child)), FGGK21_CONTRASTS,
            "2000 children, 5×5 faces"; prep=fggk21_sample),
        realmodel("fggk21s_cpx", :fggk21, :medium,
            @formula(zScore ~ 1 + Test * a1 * Sex +
                (1 + Test + Sex + a1 | School) + (1 + Test | Child)), FGGK21_CONTRASTS,
            "2000 children nested in schools, 43θ"; prep=fggk21_sample),
        realmodel("fggk21_ovi", :fggk21, :large,
            @formula(zScore ~ 1 + Test * Sex * a1 + (1 | School)), FGGK21_CONTRASTS,
            "full data, school intercepts"; prep=fggk21_full),
        realmodel("fggk21_zcp", :fggk21, :large,
            @formula(zScore ~ 1 + Test * Sex * a1 + zerocorr(1 + Test + Sex + a1 | School)),
            FGGK21_CONTRASTS, "full data, 7 variance components"; prep=fggk21_full),
        realmodel("fggk21_cpx", :fggk21, :large,
            @formula(zScore ~ 1 + Test * Sex * a1 + (1 + Test + Sex + a1 | School)),
            FGGK21_CONTRASTS, "full data, 7×7 faces"; prep=fggk21_full),
        realmodel("fggk21_pub", :fggk21, :huge,
            @formula(zScore ~ 1 + Test * a1 * Sex +
                (1 + Test + a1 + Sex | School) + (1 + Test | Child) +
                zerocorr(1 + Test | Cohort)), FGGK21_CONTRASTS,
            "published model, 48θ"; prep=fggk21_full),
    ]
end

#####
##### simulated data
#####
# A crossed design: every one of `m` subjects sees every one of `m` items `r` times,
# n = r·m².  Both factors carry a k-dimensional random effect on (1, x₁, …, x_{k-1}),
# with x_j ~ N(0, 1) per observation, so nθ = k(k+1).  The true covariance (relative
# to σ = 1) has standard deviations 0.6 for the intercept and 0.3 for the slopes with
# all correlations 0.3: well inside the parameter space, so the optimum is not on the
# boundary.  The seed depends only on (k, m, r).

const SIM_K = (1, 2, 3, 4, 6)
const SIM_M = (25, 50, 100, 200)   # levels per factor at r = 1: n and q grow together
const SIM_R = (4, 16, 64)          # replications at m = 50: n grows at fixed q

function simformula(k::Int)
    xs = [term(Symbol(:x, j)) for j in 1:(k - 1)]
    rhs = isempty(xs) ? term(1) : term(1) + sum(xs)
    return term(:y) ~ rhs + (rhs | term(:subj)) + (rhs | term(:item))
end

function simtheta(k::Int)
    sds = [0.6; fill(0.3, k - 1)]
    Σ = [i == j ? sds[i]^2 : 0.3 * sds[i] * sds[j] for i in 1:k, j in 1:k]
    λ = cholesky(Symmetric(Σ)).L
    return [λ[i, j] for j in 1:k for i in j:k]   # column-major lower triangle, as θ
end

function simdata(k::Int, m::Int, r::Int)
    rng = Xoshiro(1_000_000k + 1000m + r)
    n = r * m * m
    subj = repeat(string.("S", lpad.(1:m, 3, '0')); inner=r * m)
    item = repeat(string.("I", lpad.(1:m, 3, '0')); outer=m, inner=r)
    xs = NamedTuple{Tuple(Symbol(:x, j) for j in 1:(k - 1))}(
        Tuple(randn(rng, n) for _ in 1:(k - 1)))
    d = merge((; subj, item), xs, (; y=zeros(n)))
    f = simformula(k)
    model = LinearMixedModel(f, d; contrasts=grp(:subj, :item))
    θ1 = simtheta(k)
    y = simulate(rng, model; β=[0.5; fill(0.25, k - 1)], σ=1.0, θ=vcat(θ1, θ1))
    return merge(d, (; y))
end

function simmodel(k, m, r, tier)
    return ConvModel("sim_k$(k)_m$(m)_r$(r)", "sim_k$k", :sim, tier, simformula(k),
        grp(:subj, :item), () -> simdata(k, m, r),
        "$m × $m crossed, $r per cell, $k-dimensional terms")
end

function simtier(n)
    return n ≤ 10_000 ? :small : (n ≤ 100_000 ? :medium : :large)
end

function simmodels()
    out = ConvModel[]
    for k in SIM_K
        for m in SIM_M
            push!(out, simmodel(k, m, 1, simtier(m^2)))
        end
        for r in SIM_R
            push!(out, simmodel(k, 50, r, simtier(r * 50^2)))
        end
    end
    return out
end

allmodels() = vcat(realmodels(), simmodels())

function getconvmodel(name::AbstractString)
    models = allmodels()
    idx = findfirst(cm -> cm.name == name, models)
    isnothing(idx) && throw(ArgumentError("unknown model $name"))
    return models[idx]
end

function buildmodel(cm::ConvModel, data=cm.data())
    return LinearMixedModel(cm.formula, data; contrasts=cm.contrasts)
end

#####
##### optimizers
#####

const DEFAULT_OPTIMIZERS = join([
    "nlopt:LN_NEWUOA", "nlopt:LN_BOBYQA", "nlopt:LN_COBYLA",
    "prima:newuoa", "prima:bobyqa",
    "nlopt:LD_LBFGS", "nlopt:LD_MMA", "nlopt:LD_SLSQP",
], ',')
# opt-in: nlopt:LN_NELDERMEAD, nlopt:LN_PRAXIS, prima:cobyla, prima:lincoa

function parseoptimizer(s::AbstractString)
    parts = split(s, ':')
    length(parts) == 2 ||
        throw(ArgumentError("optimizers are given as backend:algorithm, got $s"))
    return Symbol(parts[1]), Symbol(parts[2])
end

isgradient(alg::Symbol) = startswith(string(alg), "LD")

#####
##### worker
#####

"""
    evalcost(f, seconds; maxsamples=50)

Fastest of repeated calls of `f`, after one warm-up call, within `seconds`.
"""
function evalcost(f, seconds::Float64; maxsamples::Int=50)
    f()
    best = Inf
    elapsed = 0.0
    samples = 0
    while (samples < 3 || elapsed < seconds) && samples < maxsamples
        t = @elapsed f()
        best = min(best, t)
        elapsed += t
        samples += 1
    end
    return best
end

opt_or_default(opts, key) = opts[key] == "default" ? nothing : parse(Float64, opts[key])

function settolerances!(optsum, opts)
    for key in ("ftol_rel", "ftol_abs", "xtol_rel", "rhoend")
        v = opt_or_default(opts, key)
        isnothing(v) || setproperty!(optsum, Symbol(key), v)
    end
    return optsum
end

"""
    worker(name, optimizers, opts)

Fit model `name` with each of `optimizers` in turn, in this process.  The data are
constructed once; every optimizer gets a freshly constructed model.
"""
function worker(name::AbstractString, optimizers::Vector{String}, opts)
    nblas = parse(Int, opts["blasthreads"])
    nblas > 0 && BLAS.set_num_threads(nblas)
    cm = getconvmodel(name)
    data = cm.data()
    for optimizer in optimizers
        fitone(cm, data, optimizer, opts)
        flush(stdout)
    end
    return nothing
end

function fitone(cm::ConvModel, data, optimizer::AbstractString, opts)
    backend, alg = parseoptimizer(optimizer)
    m = buildmodel(cm, data)
    nθ = length(m.θ)
    optsum = m.optsum
    settolerances!(optsum, opts)

    # warm-up: compile the whole fit path for this configuration with a short fit;
    # PRIMA rejects budgets below about 2nθ, so give it a few more evaluations
    optsum.maxfeval = 2nθ + 3
    with_logger(NullLogger()) do
        try
            fit!(m; progress=false, backend, optimizer=alg)
        catch err
            err isa InterruptException && rethrow()
        end
    end

    optsum.maxfeval = parse(Int, opts["maxfeval"])
    optsum.maxtime = parse(Float64, opts["maxtime"])
    GC.gc()
    failed = ""
    t = @elapsed with_logger(NullLogger()) do
        try
            refit!(m; progress=false, backend, optimizer=alg)
        catch err
            err isa InterruptException && rethrow()
            failed = sprint(showerror, err)
        end
    end
    trace = copy(optsum.fitlog.objective)

    # costs of one evaluation and the gradient at the returned optimum
    θ = copy(optsum.final)
    g = similar(θ)
    ws = GradientWorkspace(m)
    tobj = evalcost(() -> objective!(m, θ), parse(Float64, opts["seconds"]))
    tgrad = evalcost(() -> objective_gradient!(ws, g, m, θ), parse(Float64, opts["seconds"]))
    objective_gradient!(ws, g, m, θ)
    updateL!(setθ!(m, θ))

    q = sum(size(re, 2) for re in m.reterms)
    summary = (;
        model=[cm.name], dataset=[cm.dataset], family=[string(cm.family)],
        tier=[string(cm.tier)], note=[cm.note],
        n=[nobs(m)], p=[size(m.X, 2)], ntheta=[nθ], nterms=[length(m.reterms)], q=[q],
        backend=[string(backend)], algorithm=[string(optsum.optimizer)],
        optimizer=[optimizer], gradient=[isgradient(alg)],
        feval=[length(trace)], finitial=[optsum.finitial], fmin=[optsum.fmin],
        returnvalue=[string(optsum.returnvalue)], failed=[failed],
        time=[t], tobj=[tobj], tgrad=[tgrad],
        maxgrad=[maximum(abs, g; init=0.0)], singular=[issingular(m)],
        ftol_rel=[optsum.ftol_rel], ftol_abs=[optsum.ftol_abs],
        xtol_rel=[optsum.xtol_rel], rhoend=[optsum.rhoend],
        maxtime=[optsum.maxtime], maxfeval=[optsum.maxfeval],
        blasthreads=[BLAS.get_num_threads()], julia=[string(VERSION)],
        commit=[gitcommit()])
    tracetbl = (;
        model=fill(cm.name, length(trace)), optimizer=fill(optimizer, length(trace)),
        eval=collect(1:length(trace)), objective=trace)

    stem = configstem(cm.name, optimizer)
    mkpath(dirname(stem))
    Arrow.write(stem * ".trace.arrow", tracetbl)
    Arrow.write(stem * ".summary.arrow", summary)   # written last: marks completion
    println(@sprintf("%-22s %-18s nθ=%-3d n=%-8d feval=%-6d fmin=%.6f time=%.2fs %s",
        cm.name, optimizer, nθ, nobs(m), length(trace), optsum.fmin, t,
        isempty(failed) ? string(optsum.returnvalue) : "FAILED: " * failed))
    return nothing
end

#####
##### worker: LBFGS vector storage
#####

# The number of previous updates that MixedModels has NLopt store for `LD_LBFGS`, an
# internal `Ref` of its NLopt backend (a submodule, not a package extension).  Each LBFGS
# fit sets it and restores it after, so the convergence traces use the package's value.
function packagestorage()
    backend = MixedModels.MixedModelsNLoptExt
    ref = isdefined(backend, :LBFGS_VECTOR_STORAGE) ? backend.LBFGS_VECTOR_STORAGE : nothing
    ref isa Base.RefValue{Int} ||
        error("this version of MixedModels does not have an adjustable LBFGS vector " *
              "storage, so it cannot be varied")
    return ref
end

# `storage` is `missing` for the derivative-free optimizers
function storagefit!(m, alg::Symbol, storage)
    ismissing(storage) &&
        return @elapsed refit!(m; progress=false, backend=:nlopt, optimizer=alg)
    ref = packagestorage()
    default = ref[]
    try
        ref[] = storage
        return @elapsed refit!(m; progress=false, backend=:nlopt, optimizer=alg)
    finally
        ref[] = default
    end
end

"""
    storageworker(name, opts)

Time complete fits of model `name` with `LD_LBFGS` at each vector storage size and with
the derivative-free optimizers.  Every configuration is fitted once per round, in random
order, so that drift in the speed of the machine affects all of them alike.
"""
function storageworker(name::AbstractString, opts)
    nblas = parse(Int, opts["blasthreads"])
    nblas > 0 && BLAS.set_num_threads(nblas)
    storages = parse.(Int, split_list(opts["storages"]))
    maxfit = parse(Float64, opts["storagemaxfit"])
    seconds = parse(Float64, opts["storageseconds"])
    configs = Tuple{Symbol,Union{Int,Missing}}[(:LD_LBFGS, s) for s in storages]
    push!(configs, (:LN_NEWUOA, missing), (:LN_BOBYQA, missing))

    cm = getconvmodel(name)
    data = cm.data()
    function newmodel()
        m = buildmodel(cm, data)
        settolerances!(m.optsum, opts)
        m.optsum.maxfeval = parse(Int, opts["maxfeval"])
        m.optsum.maxtime = parse(Float64, opts["maxtime"])
        return m
    end

    with_logger(NullLogger()) do
        # each configuration gets its own model, as a fit stores e.g. the initial step
        m1 = newmodel()
        storagefit!(m1, first(configs)...)   # compilation
        tfirst = storagefit!(m1, first(configs)...)
        skipped = tfirst > maxfit
        times = [Float64[] for _ in configs]
        models = [m1]
        if !skipped
            append!(models, [newmodel() for _ in configs[2:end]])
            for (m, c) in zip(models, configs)
                storagefit!(m, c...)
            end
            start = time()
            while length(first(times)) < 5 ||
                (time() - start < seconds && length(first(times)) < 1000)
                for i in shuffle!(collect(eachindex(configs)))
                    push!(times[i], storagefit!(models[i], configs[i]...))
                end
            end
        end
        # a skipped model gets a row without timings, which marks it as done
        done = eachindex(models)
        optsums = [m.optsum for m in models]
        traces = [copy(o.fitlog.objective) for o in optsums]
        ref = findfirst(c -> isequal(c, (:LD_LBFGS, 0)), configs[done])
        function sametrace(i)
            (isnothing(ref) || ismissing(last(configs[i]))) && return missing
            return traces[i] == traces[ref]
        end
        nr = length(done)
        tbl = (;
            model=fill(cm.name, nr), dataset=fill(cm.dataset, nr),
            family=fill(string(cm.family), nr),
            n=fill(nobs(m1), nr), ntheta=fill(length(m1.θ), nr),
            algorithm=[string(first(configs[i])) for i in done],
            storage=[last(configs[i]) for i in done],
            skipped=fill(skipped, nr),
            samples=length.(times[done]),
            time=[isempty(t) ? missing : median(t) for t in times[done]],
            mintime=[isempty(t) ? missing : minimum(t) for t in times[done]],
            feval=length.(traces), fmin=[o.fmin for o in optsums],
            returnvalue=[string(o.returnvalue) for o in optsums],
            # did the optimizer evaluate the same objective values as with storage 0?
            sametrace=[sametrace(i) for i in done],
            blasthreads=fill(BLAS.get_num_threads(), nr),
            julia=fill(string(VERSION), nr), commit=fill(gitcommit(), nr))
        mkpath(dirname(storagefile(cm.name)))
        Arrow.write(storagefile(cm.name), tbl)
        if skipped
            println(@sprintf("%-22s LBFGS storage: skipped, one fit takes %.2fs", cm.name,
                tfirst))
        else
            for i in done
                println(@sprintf("%-22s %-10s storage=%-8s feval=%-5d time=%.3fms%s",
                    cm.name, first(configs[i]), coalesce(last(configs[i]), "—"),
                    length(traces[i]), 1e3 * tbl.time[i],
                    isequal(tbl.sametrace[i], false) ? "  (different trace)" : ""))
            end
        end
    end
    return nothing
end

#####
##### worker: block structure
#####

"""
    structureworker(names)

Write the sizes of the random-effects terms and of `L` for each of the models `names`.
The terms are in the order used by the model, i.e. by decreasing number of random effects:
`q1` is the number of random effects of the first term and `q2` that of all the others.
"""
function structureworker(names)
    for name in names
        m = buildmodel(getconvmodel(name))
        sizes = [size(re, 2) for re in m.reterms]
        tbl = (;
            model=[name], levels=[join((length(re.levels) for re in m.reterms), " / ")],
            q1=[first(sizes)], q2=[sum(sizes) - first(sizes)],
            Lbytes=[sum(Base.summarysize, m.L)])
        mkpath(dirname(structurefile(name)))
        Arrow.write(structurefile(name), tbl)
        println(@sprintf("%-22s levels=%s q1=%d q2=%d", name, only(tbl.levels),
            only(tbl.q1), only(tbl.q2)))
        flush(stdout)
    end
    return nothing
end

function gitcommit()
    return try
        strip(read(`git -C $(dirname(@__DIR__)) rev-parse --short HEAD`, String))
    catch
        "unknown"
    end
end

# results always go to gradients/optimizer_convergence/, where optimizer_convergence.qmd reads them
const OUTDIR = joinpath(@__DIR__, "optimizer_convergence")

storagefile(model) = joinpath(OUTDIR, model, "lbfgs_storage.arrow")
structurefile(model) = joinpath(OUTDIR, model, "structure.arrow")
configstem(model, optimizer) = joinpath(OUTDIR, model, replace(optimizer, ':' => '_'))

#####
##### driver
#####

const DEFAULTS = Dict{String,String}(
    "tiers" => "small,medium,large",
    "families" => "real,sim",
    "models" => "",
    "optimizers" => DEFAULT_OPTIMIZERS,
    "maxtime" => "900",
    "maxfeval" => "-1",
    "killafter" => "3600",
    "ftol_rel" => "default",
    "ftol_abs" => "default",
    "xtol_rel" => "default",
    "rhoend" => "default",
    "seconds" => "2",
    "storages" => "0,10,50,256,1000",
    "storagemaxfit" => "1",
    "storageseconds" => "5",
    "blasthreads" => "0",
    "force" => "false",
    "list" => "false",
)

function parseoptions(args)
    opts = copy(DEFAULTS)
    for a in args
        startswith(a, "--") ||
            throw(ArgumentError("expected an option starting with `--`, got $a"))
        body = a[3:end]
        i = findfirst(==('='), body)
        key, val = if isnothing(i)
            startswith(body, "no-") ? (body[4:end], "false") : (body, "true")
        else
            (body[1:prevind(body, i)], body[nextind(body, i):end])
        end
        haskey(opts, key) || throw(ArgumentError(
            "unknown option --$key; known options are $(sort!(collect(keys(opts))))"))
        opts[key] = val
    end
    return opts
end

split_list(s::AbstractString) = String.(filter!(!isempty, strip.(split(s, ','))))

function selectmodels(opts)
    names = split_list(opts["models"])
    isempty(names) || return [getconvmodel(n) for n in names]
    tiers = Symbol.(split_list(opts["tiers"]))
    fams = Symbol.(split_list(opts["families"]))
    return filter(cm -> cm.tier in tiers && cm.family in fams, allmodels())
end

optionargs(opts) = ["--$k=$v" for (k, v) in opts if k ∉ ("models", "list", "force")]

"""
    runworker(model, optimizers, opts)

Fit `model` with each of `optimizers` in one fresh process, killing it after
`killafter` seconds per optimizer.  Returns `true` on success.  Results are written
per optimizer, so after a kill a rerun resumes with the optimizers that are missing.
"""
function runworker(model, optimizers, opts)
    killafter = parse(Float64, opts["killafter"]) * length(optimizers)
    return runsubprocess(["worker", model, join(optimizers, ',')], opts, killafter)
end

# time the LBFGS vector storage sizes for `model` in one fresh process
function runstorageworker(model, opts)
    return runsubprocess(["storage", model], opts, parse(Float64, opts["killafter"]))
end

function runsubprocess(args, opts, killafter)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(@__DIR__) $(@__FILE__)
        $args $(optionargs(opts))`
    proc = run(pipeline(cmd; stdout, stderr); wait=false)
    timer = Timer(_ -> process_running(proc) && kill(proc), killafter)
    wait(proc)
    close(timer)
    success(proc) && return true
    @warn "worker failed or was killed after $(killafter) s" args
    return false
end

function driver(args)
    opts = parseoptions(args)
    models = selectmodels(opts)
    optimizers = split_list(opts["optimizers"])
    if parse(Bool, opts["list"])
        for cm in models
            println(rpad(cm.name, 24), rpad(cm.tier, 8), rpad(cm.dataset, 16), cm.note)
        end
        return nothing
    end
    force = parse(Bool, opts["force"])
    println("# optimizer convergence: ", length(models), " models × ",
        length(optimizers), " optimizers → ", OUTDIR)
    println("# julia ", VERSION, ", MixedModels at ", gitcommit(), ", ", Sys.CPU_NAME)
    failures = String[]
    nostructure = [cm.name for cm in models if force || !isfile(structurefile(cm.name))]
    if !isempty(nostructure)
        runsubprocess(["structure", join(nostructure, ',')], opts,
            parse(Float64, opts["killafter"])) || push!(failures, "structure")
    end
    for cm in models
        todo = filter(optimizers) do o
            return force || !isfile(configstem(cm.name, o) * ".summary.arrow")
        end
        if !isempty(todo)
            runworker(cm.name, todo, opts) || push!(failures, cm.name)
        end
        if !isempty(split_list(opts["storages"])) &&
            (force || !isfile(storagefile(cm.name)))
            runstorageworker(cm.name, opts) || push!(failures, cm.name * " (storage)")
        end
    end
    isempty(failures) || println("# failed: ", join(failures, "; "))
    return nothing
end

#####
##### entry point
#####

if !isempty(ARGS) && first(ARGS) == "worker"
    worker(ARGS[2], split_list(ARGS[3]), parseoptions(ARGS[4:end]))
elseif !isempty(ARGS) && first(ARGS) == "storage"
    storageworker(ARGS[2], parseoptions(ARGS[3:end]))
elseif !isempty(ARGS) && first(ARGS) == "structure"
    structureworker(split_list(ARGS[2]))
else
    driver(ARGS)
end
