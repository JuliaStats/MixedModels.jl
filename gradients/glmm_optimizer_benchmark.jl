# Comparison of the optimizers available for a `GeneralizedLinearMixedModel`: the
# derivative-free `LN_NEWUOA` and `LN_BOBYQA` against `LD_LBFGS` with the analytic gradient
# of the Laplace approximation (`objective_gradient!`).  This is the counterpart of
# `optimizer_benchmark.jl` for GLMMs.
#
# Every model is fit with both `fast=false`, where the optimizer works on [β; θ], and
# `fast=true`, where it works on θ alone.  The suite covers canonical and non-canonical
# links, because for the latter the gradient needs an iterative solve and more accurate
# conditional modes than PIRLS provides.
#
# Usage (driver mode; spawns one subprocess per configuration):
#
#     julia +1.10 --startup-file=no --project=gradients gradients/glmm_optimizer_benchmark.jl [options]
#
# Options are of the form `--key=value`:
#
#     --models=contra,verbagg      models to run (default: all but the large ones)
#     --optimizers=LN_NEWUOA,...   optimizers to fit with, see below
#     --fast=false,true            parameterizations to run
#     --reps=3                     timed fits per configuration (the fastest is reported)
#     --seconds=2                  time budget for each kernel of the per-evaluation table
#     --maxtime=-1                 `OptSummary.maxtime` in seconds for each fit, NLopt only
#     --maxfeval=-1                `OptSummary.maxfeval` for each fit
#     --blasthreads=1              number of BLAS threads
#     --evals=false                skip the per-evaluation table
#     --fits=false                 skip the fit table
#     --timings=false              leave the times out of the tables.  The other columns do
#                                  not depend on the load of the machine, the times do, so
#                                  run with timings on an otherwise idle machine only.
#     --list=true                  list the models and exit
#
# Optimizers are given by their NLopt name or, for those of PRIMA, as `prima:newuoa` and
# `prima:bobyqa`.  A suffix such as `@0.1` changes the initial step.  For PRIMA it is
# `rhobeg`, which applies to the parameters scaled by the standard deviations of the columns
# of X.  For NLopt it is relative to the reciprocal root mean square of these columns.
# LN_NEWUOA uses the smallest of the steps for all parameters.
#
# The MovieLens models at the end of the suite (`ml1m*` and `ml25m*`) are large and run only
# when they are named in `--models`.  The `ml25m*` models need a table of the ratings joined
# to indicators for the genres of the movies.  It is not part of MixedModelsDatasets, so its
# path is taken from the environment variable `ML25M_ARROW`.

using Arrow: Arrow
using MixedModels
using MixedModels: FormulaTerm, GLMMGradientWorkspace, _paramscale, _refined_objective!
using MixedModelsDatasets: dataset
using GLM: CloglogLink, Link, LogitLink, LogLink, ProbitLink, SqrtLink
using LinearAlgebra: BLAS, PosDefException
using Logging: NullLogger, with_logger
using PRIMA: PRIMA
using Printf: @sprintf
using Random: Xoshiro, randperm
using StatsModels: ConstantTerm, Term
using Tables: Tables

#####
##### the model suite
#####

struct BenchModel
    name::String
    formula::FormulaTerm
    data::Function
    dist::Any
    link::Link
    note::String
end

# partially crossed Bernoulli data, larger than the example data sets
function simulated(; n=50_000, ng=2_000, nh=100)
    rng = Xoshiro(20261223)
    g = rand(rng, 1:ng, n)
    h = rand(rng, 1:nh, n)
    x = randn(rng, n)
    b0, b1, bh = randn(rng, ng), 0.5 .* randn(rng, ng), 0.7 .* randn(rng, nh)
    η = -0.5 .+ b0[g] .+ (0.4 .+ b1[g]) .* x .+ bh[h]
    y = Float64.(rand(rng, n) .< inv.(1 .+ exp.(-η)))
    return (; y, x, g=string.(g), h=string.(h))
end

# The ratings in ml1m are whole stars.  `liked` is the usual cutoff for a positive rating.
function ml1m()
    (; G, H, Y) = dataset(:ml1m)
    return (; liked=Float64.(Y .>= 4), rating=Float64.(Y), g=G, h=H)
end

const GENRES = (
    :Action, :Adventure, :Animation, :Children, :Comedy, :Crime, :Documentary, :Drama,
    :Fantasy, :FilmNoir, :Horror, :IMAX, :Musical, :Mystery, :Romance, :SciFi, :Thriller,
    :War, :Western,
)

# All ratings by a random sample of the users in MovieLens 25M.  These have half stars, so
# the count for the Poisson model is the number of half stars.
function ml25m(; nusers=2_000)
    haskey(ENV, "ML25M_ARROW") ||
        throw(ArgumentError("set ML25M_ARROW to the path of the MovieLens 25M ratings"))
    tbl = Tables.columntable(Arrow.Table(ENV["ML25M_ARROW"]))
    ids = sort!(unique(tbl.userId))
    users = Set(ids[randperm(Xoshiro(20261224), length(ids))[1:nusers]])
    rows = findall(eachindex(tbl.userId)) do i
        return tbl.userId[i] in users && !ismissing(tbl.Action[i])
    end
    rating = Float64.(tbl.rating[rows])
    genres = NamedTuple(g => Float64.(tbl[g][rows]) for g in GENRES)
    return (; liked=Float64.(rating .>= 4), halfstars=2 .* rating,
        g=string.(tbl.userId[rows]), h=string.(tbl.movieId[rows]), genres...)
end

const F_CONTRA = @formula(
    use ~ 1 + age + abs2(age) + urban + livch + (1 | urban & dist)
)
const F_VERBAGG = @formula(
    r2 ~ 1 + anger + gender + btype + situ + (1 | subj) + (1 | item)
)
const F_TICKS = @formula(
    ticks ~ 1 + year + height + (1 | index) + (1 | brood) + (1 | location)
)

const MODELS = [
    BenchModel("cbpp", @formula((incid / hsz) ~ 1 + period + (1 | herd)),
        () -> dataset(:cbpp), Binomial(), LogitLink(), "one scalar term, n = 56"),
    BenchModel("contra", F_CONTRA, () -> dataset(:contra), Bernoulli(), LogitLink(),
        "one scalar term, age² is not centered"),
    BenchModel("contra_probit", F_CONTRA, () -> dataset(:contra), Bernoulli(),
        ProbitLink(), "as contra, non-canonical link"),
    BenchModel("contra_cloglog", F_CONTRA, () -> dataset(:contra), Bernoulli(),
        CloglogLink(), "as contra, non-canonical link"),
    BenchModel("contra_slope", @formula(use ~ 1 + urban + (1 + urban | dist)),
        () -> dataset(:contra), Bernoulli(), LogitLink(), "one vector-valued term"),
    BenchModel("grouseticks", F_TICKS, () -> dataset(:grouseticks), Poisson(), LogLink(),
        "three scalar terms, one of them at the level of the observations"),
    BenchModel("verbagg", F_VERBAGG, () -> dataset(:verbagg), Bernoulli(), LogitLink(),
        "two fully crossed scalar terms"),
    BenchModel("verbagg_probit", F_VERBAGG, () -> dataset(:verbagg), Bernoulli(),
        ProbitLink(), "as verbagg, non-canonical link"),
    BenchModel("verbagg_slope",
        @formula(r2 ~ 1 + anger + gender + btype + situ + (1 + btype | subj) + (1 | item)),
        () -> dataset(:verbagg), Bernoulli(), LogitLink(),
        "crossed vector-valued and scalar terms"),
    BenchModel("simulated", @formula(y ~ 1 + x + (1 + x | g) + (1 | h)), simulated,
        Bernoulli(), LogitLink(), "partially crossed, n = 50000"),
]

genreformula(y) = Term(y) ~ sum(Term, GENRES; init=ConstantTerm(1)) + F_GH

const F_GH = @formula(y ~ (1 | g) + (1 | h)).rhs

# not run by default
const LARGE_MODELS = [
    BenchModel("ml1m", @formula(liked ~ 1 + (1 | g) + (1 | h)), ml1m, Bernoulli(),
        LogitLink(), "ratings of at least 4 stars, n = 10^6"),
    BenchModel("ml1m_poisson", @formula(rating ~ 1 + (1 | g) + (1 | h)), ml1m, Poisson(),
        LogLink(), "the ratings themselves, n = 10^6"),
    BenchModel("ml25m", genreformula(:liked), ml25m, Bernoulli(), LogitLink(),
        "ratings of at least 4 stars by 2000 users, with 19 genres"),
    BenchModel("ml25m_poisson", genreformula(:halfstars), ml25m, Poisson(), LogLink(),
        "number of half stars, otherwise as ml25m"),
]

const ALL_MODELS = [MODELS; LARGE_MODELS]

function getbenchmodel(name)
    i = findfirst(bm -> bm.name == name, ALL_MODELS)
    isnothing(i) && throw(ArgumentError("unknown model $name"))
    return ALL_MODELS[i]
end

function buildmodel(bm::BenchModel)
    tbl = bm.data()
    kwargs = bm.dist isa Binomial ? (; weights=float.(tbl.hsz)) : (;)
    return GeneralizedLinearMixedModel(bm.formula, tbl, bm.dist, bm.link; kwargs...)
end

parameters(m, fast) = fast ? copy(m.θ) : vcat(m.β, m.θ)
scales(m, fast) = fast ? ones(length(m.θ)) : _paramscale(m)

#####
##### workers
#####

function report(tag; kwargs...)
    println(join([tag; ["$k=$v" for (k, v) in pairs(kwargs)]], '\t'))
    return nothing
end

# fastest of repeated calls within the time budget
function besttime(f, seconds)
    f()
    best, elapsed, n = Inf, 0.0, 0
    while (elapsed < seconds && n < 10_000) || n < 3
        t = @elapsed f()
        best = min(best, t)
        elapsed += t
        n += 1
    end
    return best
end

# central differences of the objective at refined conditional modes, on the scaled parameters
function finitediff(w, m, x, sc; h=1e-3)
    f(z) = _refined_objective!(w.modes, m, sc .* z)
    z = x ./ sc
    return map(eachindex(z)) do i
        at(k) = f(z .+ k * h .* (eachindex(z) .== i))
        return (8 * (at(1) - at(-1)) - (at(2) - at(-2))) / (12 * h)
    end
end

function worker_eval(name, fast, seconds)
    m = buildmodel(getbenchmodel(name))
    fit!(m; fast, optimizer=:LD_LBFGS, progress=false)
    # away from the optimum, where the gradient is not small
    sc = scales(m, fast)
    nβ = fast ? 0 : length(m.β)
    x = parameters(m, fast)
    x[1:nβ] .*= 1.02
    x[(nβ + 1):end] .= 0.8 .* x[(nβ + 1):end] .+ 0.05
    w = GLMMGradientWorkspace(m; fast)
    g = similar(x)
    objective_gradient!(w, g, m, x)
    fd = finitediff(w, m, x, sc)
    relerr = maximum(abs, sc .* g .- fd) / maximum(abs, fd)
    obj = MixedModels.objective!(m; fast)
    tobj = besttime(() -> obj(x), seconds)
    tgrad = besttime(() -> objective_gradient!(w, g, m, x), seconds)
    objective_gradient!(w, g, m, x)
    alloc = @allocated objective_gradient!(w, g, m, x)
    report("EVAL"; model=name, fast, n=nobs(m), npar=length(x), tobj, tgrad, relerr, alloc,
        workspace=Base.summarysize(w))
    return nothing
end

# set the options of the fit from the specification of the optimizer
function configure!(m, spec, fast)
    optimizer, step... = split(spec, '@')
    isprima = startswith(optimizer, "prima:")
    if !isempty(step)
        h = parse(Float64, only(step))
        isprima ? (m.optsum.rhobeg = h) : (m.optsum.initial_step = h .* scales(m, fast))
    end
    return (; fast, progress=false, backend=isprima ? :prima : :nlopt,
        optimizer=Symbol(chopprefix(optimizer, "prima:")))
end

function worker_fit(name, fast, spec, reps, maxtime, maxfeval)
    # compile with a few evaluations on a separate model.  Stopping that early can leave the
    # optimizer at a point where the objective cannot be evaluated, which does not matter here.
    warmup = buildmodel(getbenchmodel(name))
    warmup.optsum.maxfeval = 5
    with_logger(NullLogger()) do
        try
            fit!(warmup; configure!(warmup, spec, fast)...)
        catch ex
            ex isa PosDefException || rethrow()
        end
    end
    # A new model for each repetition: `unfit!` does not reset β, so a refit would start
    # from the previous estimates.
    models = [buildmodel(getbenchmodel(name)) for _ in 1:reps]
    time = minimum(models) do m
        m.optsum.maxtime = maxtime
        m.optsum.maxfeval = maxfeval
        kwargs = configure!(m, spec, fast)
        GC.gc()
        return @elapsed fit!(m; kwargs...)
    end
    allequal(m.optsum.feval for m in models) || @warn "evaluations differ between fits" name
    m = last(models)
    (; feval, returnvalue, final, fitlog) = m.optsum
    # evaluations until the objective is within 0.01 of its smallest value
    values = [e.objective for e in fitlog]
    near = findfirst(<=(minimum(values) + 0.01), values)
    # LN_NEWUOA is replaced by LN_BOBYQA for a single parameter
    replaced = m.optsum.optimizer == :LN_BOBYQA
    optimizer = replaced ? replace(spec, "NEWUOA" => "BOBYQA") : spec
    # The same accurate evaluation for all optimizers, so that differences in the objective
    # are not differences in the convergence of PIRLS
    x = copy(final)
    w = GLMMGradientWorkspace(m; fast)
    g = similar(x)
    dev = objective_gradient!(w, g, m, x)
    maxg = maximum(abs, g .* scales(m, fast))
    report("FIT"; model=name, fast, optimizer, npar=length(x), feval, near, time,
        dev, maxg, ret=returnvalue)
    return nothing
end

#####
##### driver
#####

const DEFAULTS = Dict("models" => join((bm.name for bm in MODELS), ","),
    "optimizers" => "LN_NEWUOA,LN_BOBYQA,LD_LBFGS", "fast" => "false,true",
    "reps" => "3", "seconds" => "2", "maxtime" => "-1", "maxfeval" => "-1",
    "blasthreads" => "1",
    "evals" => "true", "fits" => "true", "timings" => "true", "list" => "false")

function parseoptions(args)
    opts = copy(DEFAULTS)
    for arg in args
        r = match(r"^--(\w+)=(.*)$", arg)
        (isnothing(r) || !haskey(opts, r[1])) &&
            throw(ArgumentError("cannot parse the option $arg"))
        opts[r[1]] = r[2]
    end
    return opts
end

function runworker(tag, args...)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(@__DIR__) $(@__FILE__) $args`
    @info join(args, " ")
    out = try
        read(pipeline(cmd; stderr=stderr), String)
    catch ex
        @warn "configuration failed" args ex
        return nothing
    end
    for line in split(out, '\n')
        startswith(line, tag * '\t') || continue
        return Dict(split(kv, '='; limit=2) for kv in split(line, '\t')[2:end])
    end
    return nothing
end

function mdtable(header, align, rows)
    println("| ", join(header, " | "), " |")
    println("|", join((a == :l ? "---" : "--:" for a in align), "|"), "|")
    foreach(r -> println("| ", join(r, " | "), " |"), rows)
    println()
    return nothing
end

num(d, k) = parse(Float64, d[k])

function evaltable(rows, timings)
    println("## The cost and accuracy of one evaluation\n")
    println("The objective includes PIRLS; the gradient includes the objective.\n")
    header = ["model", "fast", "n", "parameters", "rel. error of ∇", "∇ alloc (KiB)",
        "workspace (MiB)"]
    timings && append!(header, ["objective (ms)", "∇ (ms)", "∇/objective"])
    body = map(rows) do d
        r = [d["model"], d["fast"], d["n"], d["npar"], @sprintf("%.1e", num(d, "relerr")),
            @sprintf("%.1f", num(d, "alloc") / 2^10),
            @sprintf("%.2f", num(d, "workspace") / 2^20)]
        timings && append!(r, [@sprintf("%.3f", 1000 * num(d, "tobj")),
            @sprintf("%.3f", 1000 * num(d, "tgrad")),
            @sprintf("%.1f", num(d, "tgrad") / num(d, "tobj"))])
        return r
    end
    return mdtable(header, [:l; :l; fill(:r, length(header) - 2)], body)
end

function fittable(rows, timings)
    println("## Complete fits\n")
    println("Δ is the difference in the objective from the best one reached for that model")
    println("and parameterization. max|∇| is for the scaled parameters. \"to 0.01\" is the number")
    println("of evaluations until the objective was within 0.01 of the smallest one of that fit.")
    timings && println("The speed-ups are those of the LD_* optimizers over the two baselines.")
    println()
    # LN_NEWUOA is replaced by LN_BOBYQA for a single parameter
    rows = unique(d -> (d["model"], d["fast"], d["optimizer"]), rows)
    header = ["model", "fast", "parameters", "optimizer", "evaluations", "to 0.01"]
    timings && append!(header, ["time (s)", "vs. NEWUOA", "vs. BOBYQA"])
    append!(header, ["Δ", "max\\|∇\\|", "return value"])
    body = Vector{String}[]
    for d in rows
        same = filter(e -> e["model"] == d["model"] && e["fast"] == d["fast"], rows)
        best = minimum(e -> num(e, "dev"), same)
        r = [d["model"], d["fast"], d["npar"], d["optimizer"], d["feval"], d["near"]]
        if timings
            t = num(d, "time")
            push!(r, @sprintf("%.4f", t))
            for baseline in ("LN_NEWUOA", "LN_BOBYQA")
                i = findfirst(e -> e["optimizer"] == baseline, same)
                skip = isnothing(i) || !startswith(d["optimizer"], "LD")
                push!(r, skip ? "" : @sprintf("%.1f×", num(same[i], "time") / t))
            end
        end
        append!(r, [@sprintf("%.1e", num(d, "dev") - best), @sprintf("%.1e", num(d, "maxg")),
            d["ret"]])
        push!(body, r)
    end
    return mdtable(header, [:l; :l; :r; :l; fill(:r, length(header) - 5); :l], body)
end

function driver(args)
    opts = parseoptions(args)
    if parse(Bool, opts["list"])
        mdtable(["model", "description"], [:l, :l], [[bm.name, bm.note] for bm in ALL_MODELS])
        return nothing
    end
    names = getproperty.(getbenchmodel.(split(opts["models"], ',')), :name)
    fasts = split(opts["fast"], ',')
    timings = parse(Bool, opts["timings"])
    commit = readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
    println("# Optimizer benchmark for `GeneralizedLinearMixedModel`\n")
    println("* julia ", VERSION, " on ", Sys.CPU_NAME, ", ", opts["blasthreads"],
        " BLAS thread(s)")
    println("* MixedModels at commit ", commit)
    if timings
        println("* load average at the start: ", join(round.(Sys.loadavg(); digits=2), ", "))
    end
    println()
    if parse(Bool, opts["evals"])
        rows = [
            runworker("EVAL", "eval", opts["blasthreads"], n, f, opts["seconds"])
            for n in names for f in fasts
        ]
        evaltable(filter(!isnothing, rows), timings)
    end
    if parse(Bool, opts["fits"])
        rows = [
            runworker("FIT", "fit", opts["blasthreads"], n, f, o, opts["reps"],
                opts["maxtime"], opts["maxfeval"])
            for n in names for f in fasts for o in split(opts["optimizers"], ',')
        ]
        fittable(filter(!isnothing, rows), timings)
    end
    return nothing
end

if !isempty(ARGS) && first(ARGS) in ("eval", "fit")
    BLAS.set_num_threads(parse(Int, ARGS[2]))
    name, fast = ARGS[3], parse(Bool, ARGS[4])
    if first(ARGS) == "eval"
        worker_eval(name, fast, parse(Float64, ARGS[5]))
    else
        worker_fit(name, fast, ARGS[5], parse(Int, ARGS[6]), parse(Float64, ARGS[7]),
            parse(Int, ARGS[8]))
    end
else
    driver(ARGS)
end
