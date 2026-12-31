using CategoricalArrays
using Distributions
using FiniteDiff
using GLM: GLM
using LinearAlgebra
using MixedModels
using SparseArrays
using StableRNGs
using Statistics
using Test

using MixedModels:
    GLMMGradientWorkspace, GradientWorkspace, ModeWorkspace, _accumgradient!, _linkderivs!,
    _refined_objective!, _refinemodes!, _releverage!, _solveLLt!, _solveobs!, dataset,
    nlevs, pirls!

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

function designmodel(f, tbl, link=GLM.LogitLink(); kwargs...)
    haskey(tbl, :hsz) ||
        return GeneralizedLinearMixedModel(f, tbl, Bernoulli(), link; kwargs...)
    return GeneralizedLinearMixedModel(
        f, tbl, Binomial(), link; weights=float.(tbl.hsz), kwargs...
    )
end

# a deterministic parameter value away from the default with non-zero off-diagonal elements
testθ(m) = [i == j ? 0.8 : 0.2 for (_, i, j) in m.parmap]

@testset "random-effects leverage: $label" for (label, (f, tbl)) in designs
    m = designmodel(f, tbl).LMM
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

@testset "derivatives of the working weights: $(nameof(typeof(d))), $(l)" for (d, l) in (
    (Bernoulli(), GLM.LogitLink()),
    (Bernoulli(), GLM.ProbitLink()),
    (Bernoulli(), GLM.CloglogLink()),
    (Bernoulli(), GLM.CauchitLink()),
    (Binomial(), GLM.LogitLink()),
    (Poisson(), GLM.LogLink()),
    (Poisson(), GLM.SqrtLink()),
    (Poisson(), GLM.IdentityLink()),
    (Poisson(), GLM.PowerLink(0.0)),
    (Poisson(), GLM.PowerLink(0.75)),
    (Geometric(), GLM.LogLink()),
    (NegativeBinomial(2.0), GLM.LogLink()),
    (Gamma(), GLM.InverseLink()),
    (Gamma(), GLM.LogLink()),
    (InverseGaussian(), GLM.InverseSquareLink()),
    (InverseGaussian(), GLM.LogLink()),
    (Normal(), GLM.IdentityLink()),
    (Normal(), GLM.SqrtLink()),
)
    # positive, so that they are in the domain of all the links
    η = [0.2, 0.5, 0.9, 1.7]
    y = d isa Union{Bernoulli,Binomial} ? [0.0, 1.0, 1.0, 0.0] : [1.0, 2.0, 1.0, 4.0]
    off = Float64[]
    wts = [1.0, 2.0, 3.0, 0.5]
    # the elements are independent, so the derivatives can be evaluated together
    resp(η) = GLM.updateμ!(GLM.GlmResp(copy(y), d, l, off, wts), copy(η))
    score, dlogw, wobs = similar(η), similar(η), similar(η)
    r = resp(η)
    _linkderivs!(score, dlogw, wobs, r)
    elementwise(f) = diag(FiniteDiff.finite_difference_jacobian(f, η))
    @test score ≈ -elementwise(x -> resp(x).devresid) ./ 2 rtol = 1e-6
    @test dlogw ≈ elementwise(x -> log.(resp(x).wrkwt)) rtol = 1e-6 atol = 1e-7
    @test wobs ≈ -elementwise(x -> resp(x).wrkwt .* resp(x).wrkresid) rtol = 1e-6
    # GLM.jl uses the log link as the default for Geometric but it is not the canonical one
    if l == GLM.canonicallink(d) && !isa(d, Geometric)
        @test wobs ≈ r.wrkwt
    end
end

@testset "derivatives of the working weights in the tails" begin
    η = [-50.0, -9.0, 9.0, 50.0]
    for l in (GLM.LogitLink(), GLM.ProbitLink(), GLM.CloglogLink(), GLM.CauchitLink()),
        y in (zeros(4), ones(4))

        r = GLM.updateμ!(GLM.GlmResp(y, Bernoulli(), l, Float64[], Float64[]), copy(η))
        v = ntuple(_ -> similar(η), 3)
        _linkderivs!(v..., r)
        # the working weights and residuals themselves are not finite for some links
        ok = isfinite.(r.wrkwt .* r.wrkresid)
        @testset "$l" for x in v
            @test all(isfinite, x[ok])
        end
    end
end

@testset "unsupported links and distributions" begin
    struct UnknownLink <: GLM.Link end
    @test_throws ArgumentError MixedModels._dlogmueta(UnknownLink(), 0.1, 0.1, 0.9)
    @test_throws ArgumentError MixedModels._dlogvar(Beta(), 0.1, 0.9)
end

@testset "solves with L: $label, RFPthreshold=$RFPthreshold" for (label, (f, tbl)) in
                                                                 designs,
    RFPthreshold in (1, 1000)

    m = designmodel(f, tbl; RFPthreshold).LMM
    updateL!(MixedModels.setθ!(m, testθ(m)))
    Λ = [kron(I(nlevs(rt)), rt.λ) for rt in m.reterms]
    ZΛ = Diagonal(m.sqrtwts) * reduce(hcat, Matrix.(m.reterms) .* Λ)
    X = m.Xymat.wtxy[:, 1:(end - 1)]
    stops = cumsum([size.(Λ, 1); size(X, 2)])
    blocks = [(i == 1 ? 1 : stops[i - 1] + 1):stops[i] for i in eachindex(stops)]
    q = stops[end - 1]
    M = Symmetric([ZΛ'ZΛ+I ZΛ'X; X'ZΛ X'X])
    v = sinpi.(range(0, 3; length=last(stops)))
    @test _solveLLt!(copy(v), m, blocks) ≈ M \ v
    @test _solveLLt!(v[1:q], m, blocks[1:(end - 1)]) ≈ M[1:q, 1:q] \ v[1:q]
end

# the dense [ZΛ]' or [ZΛ X]' without weights
function denseZΛXt(m::GeneralizedLinearMixedModel, fast::Bool)
    ZΛ = reduce(hcat, [Matrix(rt) * kron(I(nlevs(rt)), rt.λ) for rt in m.LMM.reterms])
    return (fast ? hcat(ZΛ, MixedModels.fullrankx(m)) : ZΛ)'
end

@testset "solves with the observed information: $label, fast=$fast" for (label, (f, tbl)) in
                                                                        designs,
    fast in (true, false)

    m = designmodel(f, tbl, GLM.ProbitLink())
    pirls!(MixedModels.setθ!(m, testθ(m.LMM)), true)
    w = ModeWorkspace(m; fast)
    _linkderivs!(w.score, w.dlogw, w.wobs, m.resp)
    ZΛXt = denseZΛXt(m, fast)
    nu = sum(length, m.u)
    H = ZΛXt * Diagonal(w.wobs) * ZΛXt' + Diagonal(axes(ZΛXt, 1) .≤ nu)
    v = sinpi.(range(0, 3; length=size(H, 1)))
    copyto!(w.rhs, v)
    normsq, posdef = _solveobs!(w, m)
    @test posdef
    @test w.x ≈ H \ v rtol = 1e-8
    @test normsq ≈ dot(v, H \ v) rtol = 1e-8

    # negative curvature is detected and the result is a direction of descent
    fill!(w.wobs, -1e6)
    copyto!(w.rhs, v)
    _, posdef = _solveobs!(w, m)
    @test !posdef
    @test dot(w.x, v) > 0
end

@testset "refined conditional modes: $label, $link, fast=$fast" for (label, (f, tbl)) in
                                                                    designs,
    link in (GLM.LogitLink(), GLM.ProbitLink()),
    fast in (true, false)

    m = designmodel(f, tbl, link)
    pirls!(MixedModels.setθ!(m, testθ(m.LMM)), fast)
    dev = deviance(m, 1)
    w = ModeWorkspace(m; fast)
    _refinemodes!(w, m)
    # the log-determinant depends on the modes, so the objective can increase
    @test deviance(m, 1) ≈ dev rtol = 1e-4
    # the stationarity condition Λ'Z's = u and, for fast=true, X's = 0
    _linkderivs!(w.score, w.dlogw, w.wobs, m.resp)
    q = denseZΛXt(m, fast) * w.score
    q[1:sum(length, m.u)] .-= reduce(vcat, vec.(m.u))
    @test norm(q, Inf) < 1e-6
    # L is up to date
    L = copy(last(m.LMM.L))
    MixedModels.reweight!(m.LMM, m.resp.wrkwt)
    @test last(m.LMM.L) ≈ L
end

@testset "refinement despite rounding errors" begin
    # PIRLS gets so close to the modes that the last Newton step changes the penalized
    # deviance by about its rounding error.  The step must be taken nevertheless.  Rejections
    # depend on θ and are more frequent with --check-bounds=yes, as in Pkg.test.
    m = designmodel(last(gfms[:contra]), dataset(:contra), GLM.ProbitLink())
    fit!(m; fast=true, optimizer=:LD_LBFGS, progress=false)
    w = ModeWorkspace(m; fast=true)
    θ = copy(m.θ)
    rng = StableRNG(1)
    residuals = map(1:200) do _
        _refined_objective!(w, m, θ .+ 2e-3 .* (rand(rng, 3) .- 0.5))
        _linkderivs!(w.score, w.dlogw, w.wobs, m.resp)
        q = MixedModels._mulZΛXt!(w.rhs, w, m, w.score)
        q[1:sum(length, m.u)] .-= reduce(vcat, vec.(m.u))
        return norm(q, Inf)
    end
    @test maximum(residuals) < 1e-9
end

# finite differences of the objective evaluated at the refined conditional modes.  The
# fixed effects are scaled so that one step size is suitable for all the parameters.
function fdgradient(w::GLMMGradientWorkspace, m::GeneralizedLinearMixedModel, x)
    sc = ones(length(x))
    if !w.modes.fast
        sc[1:length(m.β)] .= inv.(maximum.(abs, eachcol(MixedModels.fullrankx(m))))
    end
    f(z) = _refined_objective!(w.modes, m, sc .* z)
    # the values are accurate enough for a five-point formula with a large step
    h = 1e-3
    e(i) = axes(x, 1) .== i
    return map(eachindex(x)) do i
        fz(k) = f(x ./ sc .+ k * h .* e(i))
        return (8 * (fz(1) - fz(-1)) - (fz(2) - fz(-2))) / (12 * h * sc[i])
    end,
    sc
end

function testgradient(m::GeneralizedLinearMixedModel; fast, rtol=1e-7)
    pirls!(m, true)     # for reasonable values of β
    θ = testθ(m.LMM)
    x = fast ? θ : vcat(1.02 .* m.β, θ)
    w = GLMMGradientWorkspace(m; fast)
    fd, sc = fdgradient(w, m, x)
    g = similar(x)
    dev = objective_gradient!(w, g, m, x)
    @test dev ≈ _refined_objective!(w.modes, m, x)
    @test sc .* g ≈ sc .* fd rtol = rtol
    return nothing
end

@testset "gradient: $label, $link, fast=$fast" for (label, (f, tbl)) in designs,
    link in (GLM.LogitLink(), GLM.ProbitLink(), GLM.CloglogLink()), fast in (true, false)

    testgradient(designmodel(f, tbl, link); fast)
end

@testset "gradient: Poisson, $link, fast=$fast" for link in (GLM.LogLink(), GLM.SqrtLink()),
    fast in (true, false)

    # three crossed terms, one of them at the level of the observations
    f = @formula(ticks ~ 1 + year + height + (1 | index) + (1 | brood) + (1 | location))
    testgradient(
        GeneralizedLinearMixedModel(f, dataset(:grouseticks), Poisson(), link); fast
    )
end

@testset "gradient: RFP storage, fast=$fast" for fast in (true, false)
    f, tbl = last(last(designs))
    m = designmodel(f, tbl; RFPthreshold=1)
    @test m.LMM.L[3] isa MixedModels.TriangularRFP
    testgradient(m; fast)
end

@testset "gradient: offset, fast=$fast" for fast in (true, false)
    f, tbl = last(designs[2])
    offset = collect(range(-0.5, 0.5; length=length(first(tbl))))
    testgradient(designmodel(f, tbl; offset); fast)
end

@testset "objective_gradient! interface" begin
    f, tbl = last(first(designs))
    m = designmodel(f, tbl)
    θ = [0.6]
    x = vcat(m.β, θ)
    for (fast, v) in ((true, θ), (false, x))
        g = similar(v)
        dev = objective_gradient!(g, m, v; fast)
        @test m.θ == θ
        # at the current values
        g2 = similar(v)
        @test objective_gradient!(g2, m; fast) ≈ dev
        @test g2 ≈ g rtol = 1e-6
        # an accurate objective agrees with the usual one
        @test dev ≈ MixedModels.objective!(m, v; fast) rtol = 1e-6
    end
    @test_throws DimensionMismatch objective_gradient!(similar(x), m; fast=true)
    @test_throws DimensionMismatch objective_gradient!(similar(θ), m; fast=false)
    @test_throws DimensionMismatch objective_gradient!(similar(θ), m, x; fast=true)
end

@testset "gradient-based optimizers" begin
    f, tbl = last(designs[2])
    @testset "$optimizer, $link, fast=$fast" for optimizer in
                                                 (:LD_LBFGS, :LD_MMA, :LD_SLSQP),
        link in (GLM.LogitLink(), GLM.ProbitLink()), fast in (true, false)

        ref = fit!(designmodel(f, tbl, link); fast, progress=false)
        m = fit!(designmodel(f, tbl, link); fast, optimizer, progress=false)
        @test m.optsum.optimizer == optimizer
        # ftol_abs applies to the objective per observation; LD_MMA stops early
        lbfgs = optimizer == :LD_LBFGS
        @test deviance(m) ≤ deviance(ref) + (lbfgs ? 1e-4 : 1e-2)
        @test m.β ≈ ref.β rtol = 1e-2
        # the reported optimum is the usual objective at the estimates
        @test m.optsum.fmin ≈ deviance(m)
        @test m.optsum.fmin ≈ minimum(m.optsum.fitlog.objective) rtol = 1e-6
        @test length(m.optsum.fitlog) == m.optsum.feval
        x = fast ? m.θ : vcat(m.β, m.θ)
        @test x == m.optsum.final
        g = similar(x)
        objective_gradient!(g, m; fast)
        lbfgs && @test norm(g, Inf) < 0.05
    end

    @testset "refit and restore" begin
        m = fit!(designmodel(f, tbl); optimizer=:LD_LBFGS, progress=false)
        dev = deviance(m)
        io = IOBuffer()
        saveoptsum(io, m)
        seekstart(io)
        m2 = restoreoptsum!(designmodel(f, tbl), io)
        @test deviance(m2) ≈ dev
        @test m2.optsum.optimizer == :LD_LBFGS
        refit!(m; progress=false)
        @test m.optsum.optimizer == :LD_LBFGS
        @test deviance(m) ≈ dev
    end

    @testset "unsupported options" begin
        f1, tbl1 = last(first(designs))
        m = designmodel(f1, tbl1)
        @test_throws ArgumentError fit!(m; optimizer=:LD_LBFGS, nAGQ=9, progress=false)
        m = designmodel(f1, tbl1)
        m.optsum.gradient = :forwarddiff
        @test_throws ArgumentError fit!(m; optimizer=:LD_LBFGS, progress=false)
    end
end

@testset "scaling of the fixed effects" begin
    # neither age² nor height is centered, so the columns of X differ greatly in size
    m = GeneralizedLinearMixedModel(
        first(gfms[:contra]), dataset(:contra), Bernoulli(), GLM.ProbitLink()
    )
    sc = MixedModels._paramscale(m)
    @test first(sc) == 1        # intercept
    @test last(sc) == 1         # θ
    X = MixedModels.fullrankx(m) .* sc[1:(end - 1)]'
    @test all(≈(nobs(m)), sum(abs2, X; dims=1))

    f = @formula(ticks ~ 1 + year + height + (1 | index) + (1 | brood) + (1 | location))
    ticks = GeneralizedLinearMixedModel(f, dataset(:grouseticks), Poisson())
    for m in (m, ticks)
        initial = vcat(m.β, m.θ)
        fit!(m; optimizer=:LD_LBFGS, progress=false)
        @test m.optsum.returnvalue in (:SUCCESS, :FTOL_REACHED)
        # parameters are recorded on the original scale
        @test first(m.optsum.fitlog.θ) ≈ initial
        @test last(m.optsum.final) == last(m.θ)
        @test m.optsum.final[1:length(m.β)] == m.β
        g = similar(m.optsum.final)
        objective_gradient!(g, m)
        @test norm(g .* MixedModels._paramscale(m), Inf) < 0.05
    end
end

@testset "failed evaluations" begin
    # From these starting values, the first step of LBFGS leads to a point where the
    # objective cannot be evaluated.  The optimizer must not stop there.
    (; ticks, year, height, index, brood, location) = dataset(:grouseticks)
    ch = (height .- mean(height)) ./ std(height)
    m = GeneralizedLinearMixedModel(
        @formula(ticks ~ 1 + year + ch + (1 | index) + (1 | brood) + (1 | location)),
        (; ticks, year, ch, index, brood, location), Poisson(),
    )
    copyto!(m.β, [0.36807, 2.30158, 0.12416, -0.50974])
    copyto!(m.optsum.initial, [0.43248, 0.34641, 0.30958])
    copyto!(m.optsum.final, m.optsum.initial)
    fit!(m; optimizer=:LD_LBFGS, progress=false)
    @test any(r -> r.status == :posdef, m.optsum.fitlog)
    # failed evaluations are worse than the initial value
    @test all(r -> r.status == :ok || r.objective > m.optsum.finitial, m.optsum.fitlog)
    @test m.optsum.returnvalue == :FTOL_REACHED
    @test deviance(m) ≈ 849.54398 atol = 1e-3
end
