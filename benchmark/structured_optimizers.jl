# Compare optimizers on models with structured random-effects covariances.
#
# For each model, fit with each optimizer and report the objective at convergence,
# its excess over the best objective found by any optimizer, the number of objective
# evaluations and the median wall time of `--reps` fits. Simulated replicates from
# het-CS models with interior and boundary optima are fit as well.
#
# Usage:
#
#   julia --project=. benchmark/structured_optimizers.jl [--reps 3] [--nsim 8]
#
# The project must provide MixedModels, MixedModelsDatasets, StableRNGs and Tables, e.g.
# the test environment.

using MixedModels
using MixedModelsDatasets: dataset
using Printf
using StableRNGs
using Statistics: median
using Tables

const OPTIMIZERS = (:LN_NEWUOA, :LN_BOBYQA, :LD_LBFGS)

const CONTRASTS = Dict{Symbol,Any}(
    :F => HelmertCoding(), :P => HelmertCoding(), :Q => HelmertCoding(),
    :lQ => HelmertCoding(), :lT => HelmertCoding(), :load => HelmertCoding(),
    :prec => HelmertCoding(), :spkr => HelmertCoding(), :Machine => HelmertCoding(),
)

function parse_args(args)
    opts = Dict("--reps" => "3", "--nsim" => "8")
    for i in 1:2:length(args)
        haskey(opts, args[i]) || error("unknown option $(args[i])")
        opts[args[i]] = args[i + 1]
    end
    return (; reps=parse(Int, opts["--reps"]), nsim=parse(Int, opts["--nsim"]))
end

const MODELS = [
    ("sleepstudy homcs S=2", :sleepstudy,
        @formula(reaction ~ 1 + days + homcs(1 + days | subj))),
    ("machines cs S=3", :machines,
        @formula(score ~ 1 + Machine + cs(1 + Machine | Worker))),
    ("machines homcs S=3", :machines,
        @formula(score ~ 1 + Machine + homcs(1 + Machine | Worker))),
    ("kb07 cs S=4", :kb07,
        @formula(rt_trunc ~ 1 + spkr * prec * load +
                            cs(1 + spkr + prec + load | subj) +
                            cs(1 + spkr + prec + load | item))),
    ("kb07 homcs S=4", :kb07,
        @formula(rt_trunc ~ 1 + spkr * prec * load +
                            homcs(1 + spkr + prec + load | subj) +
                            homcs(1 + spkr + prec + load | item))),
    ("kb07 homdiag S=4", :kb07,
        @formula(rt_trunc ~ 1 + spkr * prec * load +
                            homdiag(1 + spkr + prec + load | subj) +
                            homdiag(1 + spkr + prec + load | item))),
    ("kb07 cs S=8", :kb07,
        @formula(rt_trunc ~ 1 + spkr * prec * load +
                            cs(1 + spkr * prec * load | subj) +
                            cs(1 + spkr * prec * load | item))),
    ("kb07 homcs S=8", :kb07,
        @formula(rt_trunc ~ 1 + spkr * prec * load +
                            homcs(1 + spkr * prec * load | subj) +
                            homcs(1 + spkr * prec * load | item))),
    ("kb07 cs+unstructured", :kb07,
        @formula(rt_trunc ~ 1 + spkr * prec * load +
                            cs(1 + spkr + prec + load | subj) +
                            (1 + prec | item))),
    ("mrk17 cs S=5,4", :mrk17_exp1,
        @formula(1000 / rt ~ 1 + F * P * Q * lQ * lT +
                             cs(1 + P + Q + lQ + lT | subj) +
                             cs(1 + F + P + Q | item))),
    ("mrk17 homcs S=5,4", :mrk17_exp1,
        @formula(1000 / rt ~ 1 + F * P * Q * lQ * lT +
                             homcs(1 + P + Q + lQ + lT | subj) +
                             homcs(1 + F + P + Q | item))),
]

function fitwith(f, data, optimizer)
    m = LinearMixedModel(f, data; contrasts=CONTRASTS)
    m.optsum.optimizer = optimizer
    t = @elapsed fit!(m; progress=false)
    return (; fmin=m.optsum.fmin, feval=m.optsum.feval, time=t, nθ=length(m.θ))
end

function bench_models(reps)
    println("| model | nθ | optimizer | objective | excess | evals | time (s) |")
    println("|:--|--:|:--|--:|--:|--:|--:|")
    for (label, ds, f) in MODELS
        data = dataset(ds)
        res = map(OPTIMIZERS) do opt
            fitwith(f, data, opt)                     # compile and warm up
            runs = [fitwith(f, data, opt) for _ in 1:reps]
            (; first(runs)..., time=median(r.time for r in runs))
        end
        best = minimum(r.fmin for r in res)
        for (opt, r) in zip(OPTIMIZERS, res)
            @printf("| %s | %d | %s | %.4f | %.4f | %d | %.3f |\n",
                label, r.nθ, opt, r.fmin, r.fmin - best, r.feval, r.time)
        end
    end
    return nothing
end

function bench_simulated(nsim)
    kb07 = dataset(:kb07)
    f = @formula(rt_trunc ~ 1 + spkr * prec * load +
                            cs(1 + spkr + prec + load | subj) +
                            cs(1 + spkr + prec + load | item))
    m0 = fit(MixedModel, f, kb07; contrasts=CONTRASTS, progress=false)
    scenarios = (
        ("interior", [0.35, 0.15, 0.2, 0.12, 0.5, 0.7, 0.2, 0.6, 0.2, 0.3]),
        ("one σ = 0", [0.35, 0.15, 0.0, 0.12, 0.5, 0.7, 0.2, 0.6, 0.2, 0.3]),
        ("ρ ≈ 0.95", [0.35, 0.15, 0.2, 0.12, 2.0, 0.7, 0.2, 0.6, 0.2, 0.3]),
    )
    println()
    println("Simulated kb07 cs S=4 responses ($nsim replicates per scenario): excess over the best objective")
    println()
    println("| scenario | optimizer | median excess | max excess | # excess > 0.01 | median evals | median time (s) |")
    println("|:--|:--|--:|--:|--:|--:|--:|")
    for (label, θ) in scenarios
        res = Dict(opt => NamedTuple[] for opt in OPTIMIZERS)
        for seed in 1:nsim
            msim = LinearMixedModel(f, kb07; contrasts=CONTRASTS)
            y = simulate!(StableRNG(seed), msim; β=m0.β, σ=m0.σ, θ).y
            data = merge(Tables.columntable(kb07), (; rt_trunc=copy(y)))
            rs = [fitwith(f, data, opt) for opt in OPTIMIZERS]
            best = minimum(r.fmin for r in rs)
            for (opt, r) in zip(OPTIMIZERS, rs)
                push!(res[opt], (; r..., excess=r.fmin - best))
            end
        end
        for opt in OPTIMIZERS
            rs = res[opt]
            ex = [r.excess for r in rs]
            @printf("| %s | %s | %.4f | %.4f | %d | %d | %.3f |\n", label, opt,
                median(ex), maximum(ex), count(>(0.01), ex),
                round(Int, median(r.feval for r in rs)), median(r.time for r in rs))
        end
    end
    return nothing
end

function main(args)
    (; reps, nsim) = parse_args(args)
    bench_models(reps)
    bench_simulated(nsim)
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
