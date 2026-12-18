using Documenter
using MixedModels

using Distributions
using FiniteDiff
using ForwardDiff
using StatsAPI
using StatsBase
using StatsModels
using Vcov

makedocs(;
    sitename="MixedModels",
    format=Documenter.HTML(; size_threshold=500_000, size_threshold_warn=250_000),
    doctest=true,
    pagesonly=true,
    remotes=nothing,
    # warnonly=true,
    warnonly=[:cross_references],
    pages=[
        "index.md",
        "for_r_users.md",
        "constructors.md", #
        "covariance_structures.md",
        "optimization.md", #
        "GaussHermite.md",
        "prediction.md",
        "bootstrap.md",
        "rankdeficiency.md",
        "mime.md",
        "derivatives.md",
        "sandwich.md",
        "limitations.md",
        "formula_syntax.md",
        "ecosystem.md",
        "api.md",
    ],
)

deploydocs(;
    repo="github.com/JuliaStats/MixedModels.jl.git", push_preview=true, devbranch="main"
)
