using CategoricalArrays
using LinearAlgebra
using MixedModels
using SparseArrays
using StableRNGs
using Test

using MixedModels:
    GradientWorkspace, _accumgradient!, _releverage!, dataset, nlevs

include("modelcache.jl")

# partially crossed Bernoulli data for which the blocks of A are sparse
function crossedtbl(; seed=42, n=1200, ng=150, nh=120)
    rng = StableRNG(seed)
    g = rand(rng, 1:ng, n)
    h = rand(rng, 1:nh, n)
    x = randn(rng, n)
    η = 0.5 .* x .+ randn(rng, ng)[g] .+ randn(rng, nh)[h]
    y = rand(rng, n) .< inv.(1 .+ exp.(.-η))
    return (; y=float.(y), x, g=categorical(g), h=categorical(h))
end

# designs covering the storage types of the blocks of A and L
const designs = [
    "scalar" => (first(gfms[:cbpp]), dataset(:cbpp)),
    "vector" => (last(gfms[:contra]), dataset(:contra)),
    "scalar, crossed" => (only(gfms[:verbagg]), dataset(:verbagg)),
    "scalar, partially crossed" =>
        (@formula(y ~ 1 + x + (1 | g) + (1 | h)), crossedtbl()),
    "vector and scalar, partially crossed" =>
        (@formula(y ~ 1 + x + (1 + x | g) + (1 | h)), crossedtbl()),
    "vector, partially crossed" =>
        (@formula(y ~ 1 + x + (1 + x | g) + (1 + x | h)), crossedtbl()),
]

# a deterministic parameter value away from the default with non-zero off-diagonal elements
testθ(m) = [i == j ? 0.8 : 0.2 for (_, i, j) in m.parmap]

@testset "random-effects leverage: $label" for (label, (f, tbl)) in designs
    d = label == "scalar" ? Binomial() : Bernoulli()
    weights = label == "scalar" ? float.(tbl.hsz) : []
    m = GeneralizedLinearMixedModel(f, tbl, d; weights).LMM
    updateL!(MixedModels.setθ!(m, testθ(m)))
    w = GradientWorkspace(m; store_scalar=true)
    _accumgradient!(w, m, 0.0, 0.0)
    h = _releverage!(similar(m.y), [similar(rt.wtz) for rt in m.reterms], w, m)
    # reference value from the dense matrices
    ZΛ =
        Diagonal(m.sqrtwts) *
        reduce(hcat, [Matrix(rt) * kron(I(nlevs(rt)), rt.λ) for rt in m.reterms])
    @test h ≈ diag(ZΛ * ((ZΛ'ZΛ + I) \ ZΛ'))
end
