# Gradient of the objective: derivation, prototypes and benchmarks

This folder holds the design notes and benchmarks behind the analytic gradient of the profiled objective of a `LinearMixedModel` (`objective_gradient!` in `src/gradient.jl`) and the gradient-based optimizers (`:LD_LBFGS`, `:LD_MMA`, `:LD_SLSQP`) that use it.
The write-up and one of the benchmarks also cover the gradient for a `GeneralizedLinearMixedModel` (`src/glmmgradient.jl`).
This is exploration and documentation and not part of the released package.

## How the files relate

The work went through three stages, and the files follow them:

1. **Exploration.** Is gradient-based optimization worth it, and how is the gradient computed?
   `Gradient_based_optimization.qmd` and `GradientEvaluation.qmd` answer this with a prototype gradient, and `gradient.jl` is an early sketch of the same idea.
2. **Reference write-up.** `gradient-writeup.md` describes the gradient as it is implemented in `src/gradient.jl`, and quotes results from `optimizer_benchmark.jl`.
3. **Benchmarks of the implementation.** Five scripts measure the shipped gradient: `optimizer_benchmark.jl`, `glmm_optimizer_benchmark.jl`, `fd_vs_analytic.jl` and `rfp_benchmark.jl` print tables, and `optimizer_convergence.jl` writes results that `optimizer_convergence.qmd` plots.

All Julia code runs in the environment defined here (`Project.toml`), which uses the MixedModels.jl checkout one level up (`[sources]`).

## Documents

| File | Contents |
|---|---|
| `gradient-writeup.md` | The derivation of the analytic gradient as implemented: the objective as a function of $\log \ell_{jj}$, the trace form, the shared matrix $\mathbf{S}$, block-sparse contractions, efficient computation of $\mathbf{K}$ and $\mathbf{S}$, use in optimization, when the gradient pays off, validation, and the extension to generalized linear mixed models. Start here. |
| `conditional-modes.md` | Additional notes on the gradient for generalized linear mixed models: PIRLS and Newton's method for the conditional modes, their rates of convergence, and why the gradient needs the refinement. |
| `GradientEvaluation.qmd` | Earlier derivation of the gradient via the derivative of the Cholesky factor, with worked examples (Dyestuff onward) checked against finite differences and ForwardDiff. |
| `Gradient_based_optimization.qmd` | Earlier feasibility study: does `LD_LBFGS` with a ForwardDiff or prototype gradient need sufficiently fewer evaluations than `LN_NEWUOA`? |
| `optimizer_convergence.qmd` | Convergence of every optimizer as a function of the number of parameters $n_\theta$ and the number of observations $n$: per-model traces of the scaled objective against iteration, power-law fits of iterations to tolerance, estimated cost, and sortable summary tables. It reads the results of `optimizer_convergence.jl`. |
| `bibliography.bib` | References for the `.qmd` files. |

The two earlier `.qmd` files call prototype functions (`grad_blocks`, `eval_grad_p!`, `initialize_blocks!`, `blks2dense`, `gradient!`) that are no longer in `src/`, so they do not render against the current package.
They are kept as a record of the derivation.

## Scripts

Each benchmark script runs every configuration in a fresh subprocess, so that compilation and peak RSS are charged to the right configuration, and times a `refit!` after a warm-up fit (`glmm_optimizer_benchmark.jl`: fits of newly constructed models, because refitting a GLMM starts from the previous estimates of the fixed effects).

| File | Contents |
|---|---|
| `optimizer_benchmark.jl` | Time, evaluations and allocations to fit a suite of 60 to 2.7×10⁶ observations and 1 to 36 parameters with derivative-free and gradient-based optimizers, using the analytic gradient or ForwardDiff; also the cost of one evaluation. `--list` shows the suite. |
| `glmm_optimizer_benchmark.jl` | The counterpart of `optimizer_benchmark.jl` for `GeneralizedLinearMixedModel`s, with `fast=false` and `fast=true`: accuracy and cost of one gradient evaluation, and evaluations, time and accuracy of complete fits with derivative-free optimizers from NLopt and PRIMA and `LD_LBFGS`. The large MovieLens models run only when they are named in `--models`. `--timings=false` leaves out the columns that depend on the load of the machine. |
| `optimizer_convergence.jl` | Complete fit logs (objective at every evaluation) for 8 optimizers from NLopt and PRIMA, over ladders of models on every LMM dataset in MixedModelsDatasets plus simulated crossed designs. Writes Arrow files to `optimizer_convergence/`. |
| `fd_vs_analytic.jl` | `LD_LBFGS` with the analytic gradient against ForwardDiff on kb07 (many parameters) and ml1m (many observations). |
| `rfp_benchmark.jl` | `LD_LBFGS` and `LN_NEWUOA` with and without RFP (packed) storage of large dense diagonal blocks, on insteval and ml1m. |
| `gradient.jl` | `grad_comp`: an early sketch of the log-determinant part of the gradient for a single vector-valued random-effects term. Not used by anything else. |

## Running

The convergence benchmark and its report:

```sh
julia +1.10 --startup-file=no --project=gradients gradients/optimizer_convergence.jl
quarto render gradients/optimizer_convergence.qmd
```

The script writes one `<optimizer>.trace.arrow` and one `<optimizer>.summary.arrow` per model into `optimizer_convergence/<model>/`.
It also times `LD_LBFGS` with several vector storage sizes and writes `lbfgs_storage.arrow` there (`--storages=` skips this), which the report summarizes in its section on the fixed cost of an LBFGS fit.
It skips results that already exist (pass `--force` to redo them), so an interrupted run can be resumed.
The report reads whatever results are present, so it also renders after a partial run.
`optimizer_convergence/` is ignored by git.

The other scripts are run the same way, for example

```sh
julia +1.10 --startup-file=no --project=gradients gradients/optimizer_benchmark.jl --tiers=small
```

and print their tables to standard output.
Options for each script are documented in its header comment.

## Environment

The `.qmd` files use the Quarto Julia engine with `--project=@.`, so they pick up this environment; `optimizer_convergence.qmd` also pins Julia 1.10 with `+1.10`.
