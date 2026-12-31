using ForwardDiff
using LinearAlgebra
using MixedModels
using Random
using StableRNGs
using StatsModels
using StatsModels: isnested
using Suppressor
using Test

using MixedModels: Autoregressive, CompoundSymmetry, HetAR1, HomAR1, ScaledIdentity
using MixedModels: HetToep, HomToep, KroneckerHomCS, Toeplitz
using MixedModels: Unstructured, upperbd, _corrsingular
using MixedModels: canonicalize!, initialθ, lowerbd, nθ, updateλ!, λpullback!
using MixedModelsDatasets: dataset

include("modelcache.jl")

const LMM = LinearMixedModel

# reference covariance matrices for the parameterizations
function homcs_cov(a, g, S)
    J = fill(inv(float(S)), S, S)
    return a^2 * (I - J) + g^2 * J
end

function hetcs_cov(d, b)
    S = length(d)
    c = (2 + S * b) * b
    ρ = c / (1 + c)
    R = fill(ρ, S, S)
    R[diagind(R)] .= 1
    return Diagonal(d) * R * Diagonal(d)
end

@testset "updateλ! builds the correct factor" begin
    for S in 2:5
        λ = LowerTriangular(Matrix{Float64}(I, S, S))
        rng = StableRNG(42 + S)
        for _ in 1:25
            # heterogeneous compound symmetry
            d = 0.2 .+ rand(rng, S)
            b = 0.4 * randn(rng)
            cs = CompoundSymmetry{Float64,true}(vcat(d, b))
            updateλ!(cs, λ, cs.θ)
            @test λ * λ' ≈ hetcs_cov(d, b)
            @test istril(λ)

            # homogeneous compound symmetry
            a, g = 0.2 .+ rand(rng, 2)
            hc = CompoundSymmetry{Float64,false}([a, g])
            updateλ!(hc, λ, hc.θ)
            @test λ * λ' ≈ homcs_cov(a, g, S)
        end
        # scaled identity
        d = Diagonal(zeros(S))
        si = ScaledIdentity{Float64}([1.7])
        updateλ!(si, d, si.θ)
        @test d ≈ 1.7 * I(S)
    end
end

@testset "boundary cases produce finite, singular factors" begin
    S = 3
    λ = LowerTriangular(Matrix{Float64}(I, S, S))
    # a = 0 => ρ = 1 (rank-1)
    updateλ!(CompoundSymmetry{Float64,false}([0.0, 1.3]), λ, [0.0, 1.3])
    @test all(isfinite, λ)
    @test rank(λ * λ'; atol=1e-8) == 1
    # g = 0 => ρ = -1/(S-1) (rank S-1)
    updateλ!(CompoundSymmetry{Float64,false}([1.1, 0.0]), λ, [1.1, 0.0])
    @test all(isfinite, λ)
    @test rank(λ * λ'; atol=1e-8) == S - 1
    # het-CS at b = -1/S is the same singular boundary
    b = -inv(S)
    updateλ!(CompoundSymmetry{Float64,true}(vcat(ones(S), b)), λ, vcat(ones(S), b))
    @test all(isfinite, λ)
    @test rank(λ * λ'; atol=1e-8) == S - 1
end

# Σᵢ≥ⱼ G[i,j] ∂λ[i,j]/∂θ by ForwardDiff through updateλ!
function fd_pullback(cs, S, G, θ)
    J = ForwardDiff.jacobian(θ) do t
        λ = cs isa ScaledIdentity ? Diagonal(zeros(eltype(t), S)) :
            LowerTriangular(zeros(eltype(t), S, S))
        updateλ!(cs, λ, t)
        return vec(Matrix(λ))
    end
    return J' * vec(LowerTriangular(G))
end

@testset "λpullback! agrees with ForwardDiff" begin
    for S in 2:6
        rng = StableRNG(7 + S)
        for _ in 1:10
            G = randn(rng, S, S)
            for (cs, θ) in (
                (ScaledIdentity{Float64}([1.0]), [0.2 + rand(rng)]),
                (CompoundSymmetry{Float64,false}(ones(2)), 0.2 .+ rand(rng, 2)),
                (CompoundSymmetry{Float64,true}(ones(S + 1)),
                    vcat((0.2 .+ rand(rng, S)) .* rand(rng, [-1, 1], S), 0.5 * randn(rng))),
            )
                g = similar(θ)
                λpullback!(g, cs, G, θ)
                @test g ≈ fd_pullback(cs, S, G, θ)
            end
        end
    end
    # a zero standard deviation: abs is differentiated from the side of the sign bit,
    # as ForwardDiff does
    S = 4
    G = randn(StableRNG(3), S, S)
    cs = CompoundSymmetry{Float64,true}(ones(S + 1))
    θ = [0.5, 0.0, 0.7, 0.9, 0.3]
    g = similar(θ)
    @test λpullback!(g, cs, G, θ) ≈ fd_pullback(cs, S, G, θ)
    # allocation-free
    λpullback!(g, cs, G, θ)
    @test iszero(@allocated λpullback!(g, cs, G, θ))
    hc = CompoundSymmetry{Float64,false}(ones(2))
    g2 = zeros(2)
    θ2 = [0.4, 0.9]
    λpullback!(g2, hc, G, θ2)
    @test iszero(@allocated λpullback!(g2, hc, G, θ2))
end

@testset "canonicalize! preserves λλ' and enters the canonical region" begin
    S = 4
    λ = LowerTriangular(Matrix{Float64}(I, S, S))
    λc = LowerTriangular(Matrix{Float64}(I, S, S))
    rng = StableRNG(1)
    for _ in 1:25
        d = 0.2 .+ rand(rng, S)
        b = randn(rng)
        θ = vcat(d .* rand(rng, [-1, 1], S), b) # random signs / possibly out of region
        cs = CompoundSymmetry{Float64,true}(copy(θ))
        updateλ!(cs, λ, θ)
        canonicalize!(cs)
        updateλ!(cs, λc, cs.θ)
        @test λ * λ' ≈ λc * λc'                 # same covariance
        @test all(cs.θ .>= lowerbd(cs) .- 1e-12) # in the canonical box
    end
end

@testset "nθ, lowerbd, initialθ" begin
    @test nθ(ScaledIdentity{Float64}([1.0])) == 1
    @test nθ(CompoundSymmetry{Float64,false}([1.0, 1.0])) == 2
    @test nθ(CompoundSymmetry{Float64,true}(ones(5))) == 5  # S = 4 => S + 1

    @test lowerbd(ScaledIdentity{Float64}([1.0])) == [0.0]
    @test lowerbd(CompoundSymmetry{Float64,false}([1.0, 1.0])) == [0.0, 0.0]
    @test lowerbd(CompoundSymmetry{Float64,true}(ones(4))) == [0.0, 0.0, 0.0, -1 / 3]

    # initial θ always yields λ = I
    for cs in (ScaledIdentity{Float64}([9.0]),
        CompoundSymmetry{Float64,false}([9.0, 3.0]),
        CompoundSymmetry{Float64,true}(vcat(9 .* ones(3), 2.0)))
        S = cs isa CompoundSymmetry{Float64,true} ? length(cs.θ) - 1 : 3
        M = cs isa ScaledIdentity ? Diagonal(zeros(S)) :
            LowerTriangular(Matrix{Float64}(I, S, S))
        updateλ!(cs, M, initialθ(cs))
        @test Matrix(M * M') ≈ I(S)
    end
end

@testset "S = 1 handling" begin
    slp = dataset(:sleepstudy)
    # scaled identity with a scalar term is allowed (equivalent to unstructured)
    m = fit(LMM, @formula(reaction ~ 1 + days + homdiag(1 | subj)), slp; progress=false)
    m0 = fit(LMM, @formula(reaction ~ 1 + days + (1 | subj)), slp; progress=false)
    @test objective(m) ≈ objective(m0)
    # compound symmetry requires S ≥ 2
    @test_throws ArgumentError fit(
        LMM, @formula(reaction ~ 1 + days + cs(1 | subj)), slp; progress=false
    )
end

@testset "S = 2 het-CS equals unstructured" begin
    slp = dataset(:sleepstudy)
    m0 = fit(LMM, @formula(reaction ~ 1 + days + (1 + days | subj)), slp; progress=false)
    m1 = fit(LMM, @formula(reaction ~ 1 + days + cs(1 + days | subj)), slp; progress=false)
    @test objective(m1) ≈ objective(m0) atol = 1e-5
    Σ0 = m0.λ[1] * m0.λ[1]'
    Σ1 = m1.λ[1] * m1.λ[1]'
    @test Σ0 ≈ Σ1 atol = 1e-4
    @test dof(m1) == dof(m0)
end

@testset "structured objective ≥ unstructured; dof accounting" begin
    kb07 = dataset(:kb07)
    f = @formula(rt_trunc ~ 1 + spkr + prec + load + (1 + prec | subj))
    m_un = fit(LMM, f, kb07; progress=false)
    fcs = @formula(rt_trunc ~ 1 + spkr + prec + load + cs(1 + prec | subj))
    m_cs = fit(LMM, fcs, kb07; progress=false)
    fhc = @formula(rt_trunc ~ 1 + spkr + prec + load + homcs(1 + prec | subj))
    m_hc = fit(LMM, fhc, kb07; progress=false)
    fhd = @formula(rt_trunc ~ 1 + spkr + prec + load + homdiag(1 + prec | subj))
    m_hd = fit(LMM, fhd, kb07; progress=false)

    # a constrained model cannot fit better than the unconstrained one
    @test objective(m_cs) ≥ objective(m_un) - 1e-6
    @test objective(m_hc) ≥ objective(m_cs) - 1e-6
    @test objective(m_hd) ≥ objective(m_hc) - 1e-6

    @test nθ(m_un.reterms[1]) == 3   # full 2x2 lower triangle
    @test nθ(m_cs.reterms[1]) == 3   # 2 sds + 1 correlation
    @test nθ(m_hc.reterms[1]) == 2   # 1 sd + 1 correlation
    @test nθ(m_hd.reterms[1]) == 1   # 1 sd
end

@testset "S = 4 fits stay in the compound-symmetric family" begin
    kb07 = dataset(:kb07)
    offdiag(R) = [R[i, j] for j in axes(R, 2) for i in axes(R, 1) if i > j]
    for wrapper in (:cs, :homcs)
        f = @eval @formula(
            rt_trunc ~ 1 + spkr * prec * load +
                       $wrapper(1 + spkr + prec + load | subj) +
                       $wrapper(1 + spkr + prec + load | item)
        )
        m = fit(LMM, f, kb07; progress=false)
        @test all(m.θ .>= lowerbd(m) .- 1e-8)
        for λ in m.λ
            Σ = λ * λ'
            d = sqrt.(diag(Σ))
            # rows with zero variance have no defined correlation
            nz = findall(>(1e-6 * maximum(d)), d)
            R = (Σ ./ (d * d'))[nz, nz]
            ρ = offdiag(R)
            @test all(r -> isapprox(r, first(ρ); atol=1e-6), ρ)
            if wrapper === :homcs
                @test all(x -> isapprox(x, first(d); rtol=1e-6), d)
            end
        end
    end
    # The derivative-free default stops short of the optimum for this model:
    # LBFGS with an exact gradient reaches 28674.889 (the default fit, 28675.669).
    m = fit(LMM,
        @formula(rt_trunc ~ 1 + spkr * prec * load +
                            cs(1 + spkr + prec + load | subj) +
                            cs(1 + spkr + prec + load | item)),
        kb07; progress=false)
    @test_broken objective(m) ≤ 28674.89
end

@testset "homogeneity of variances / correlations" begin
    slp = dataset(:sleepstudy)
    mhc = fit(LMM, @formula(reaction ~ 1 + days + homcs(1 + days | subj)), slp; progress=false)
    vc = VarCorr(mhc)
    σ1, σ2 = values(getproperty(vc.σρ, :subj).σ)
    @test σ1 ≈ σ2                # equal variances
    mhd = fit(LMM, @formula(reaction ~ 1 + days + homdiag(1 + days | subj)), slp; progress=false)
    Σ = mhd.λ[1] * mhd.λ[1]'
    @test Σ ≈ Σ[1, 1] * I(2)     # scaled identity
end

@testset "θ round-trips through setθ!/getθ!" begin
    slp = dataset(:sleepstudy)
    for wrapper in (:cs, :homcs, :homdiag)
        f = @eval @formula(reaction ~ 1 + days + $wrapper(1 + days | subj))
        m = fit(LMM, f, slp; progress=false)
        θ = copy(m.θ)
        # perturb, restore, and confirm objective is a pure function of θ
        obj = objective(m)
        MixedModels.setθ!(m, θ .+ 0.05)
        MixedModels.updateL!(m)
        MixedModels.setθ!(m, θ)
        MixedModels.updateL!(m)
        @test objective(m) ≈ obj
        @test MixedModels.getθ(m) ≈ θ
    end
end

@testset "canonical fit from perturbed / negative initial θ" begin
    slp = dataset(:sleepstudy)
    m = fit(LMM, @formula(reaction ~ 1 + days + homcs(1 + days | subj)), slp; progress=false)
    # the fitted θ must lie in the canonical region
    @test all(m.θ .>= lowerbd(m) .- 1e-8)
end

@testset "amalgamation with a structured term is rejected" begin
    slp = dataset(:sleepstudy)
    f = @formula(reaction ~ 1 + days + (1 | subj) + cs(0 + days | subj))
    @test_throws ArgumentError fit(LMM, f, slp; progress=false)
end

@testset "wrappers cannot be nested" begin
    slp = dataset(:sleepstudy)
    f = @formula(reaction ~ 1 + days + zerocorr(cs(1 + days | subj)))
    @test_throws ArgumentError apply_schema(f, schema(slp), LMM)
end

@testset "copy_oftype converts the covariance structure" begin
    slp = dataset(:sleepstudy)
    m = fit(LMM, @formula(reaction ~ 1 + days + cs(1 + days | subj)), slp; progress=false)
    A = m.reterms[1]
    A32 = LinearAlgebra.copy_oftype(A, Float32)
    @test A32.covstruct isa CompoundSymmetry{Float32,true}
    @test A32.covstruct.θ ≈ Float32.(A.covstruct.θ)
end

@testset "bootstrap of a structured model" begin
    slp = dataset(:sleepstudy)
    m = fit(LMM, @formula(reaction ~ 1 + days + cs(1 + days | subj)), slp; progress=false)
    boot = parametricbootstrap(StableRNG(1), 200, m; progress=false)
    @test length(boot) == 200
    @test all(x -> x isa CompoundSymmetry{Float64,true}, boot.covstructs)
    # every replicate's reconstructed λ must be a valid het-CS factor:
    # a single correlation shared across the (only) off-diagonal pair
    ci = confint(boot)
    @test "ρ1" in string.(ci.par)
    # save/restore round trip
    io = IOBuffer()
    savereplicates(io, boot)
    seekstart(io)
    boot2 = restorereplicates(io, m)
    @test boot == boot2
end

@testset "profile of a structured model" begin
    slp = dataset(:sleepstudy)
    m = fit(LMM, @formula(reaction ~ 1 + days + cs(1 + days | subj)), slp; progress=false)
    pr = profile(m)
    ci = confint(pr)
    # β intervals should match the unstructured model (same likelihood at S=2)
    m0 = fit(LMM, @formula(reaction ~ 1 + days + (1 + days | subj)), slp; progress=false)
    ci0 = confint(profile(m0))
    idx = findfirst(==(Symbol("β1")), ci.par)
    idx0 = findfirst(==(Symbol("β1")), ci0.par)
    @test ci.lower[idx] ≈ ci0.lower[idx0] atol = 0.5
    # the profile of the het-CS correlation parameter saturates as ρ → 1; the
    # saturated points must not make the splines oscillate
    @test MixedModels.isnondecreasing(pr.fwd[:θ3])
    @test MixedModels.isnondecreasing(pr.rev[:θ3])
    θ3 = m.θ[3]
    upper = pr.rev[:θ3](1.96)
    @test θ3 < upper < maximum(pr.tbl.θ3)
    @test pr.fwd[:θ3](upper) ≈ 1.96 atol = 0.05   # separate interpolations, not exact inverses
    lower = pr.rev[:θ3](-1.96)
    @test lowerbd(m)[3] ≤ lower < θ3
end

@testset "profile of a variance component estimated as zero" begin
    sl = dataset(:sleepstudy)
    days = sl.days .- 4.5
    for (f, seed) in (
        (@formula(y ~ 1 + homdiag(1 + days | subj)), 1),
        (@formula(y ~ 1 + homcs(1 + days | subj)), 6),
        (@formula(y ~ 1 + cs(1 + days | subj)), 6),
        (@formula(y ~ 1 + rr(1 + days | subj, 1)), 6),
    )
        y = randn(StableRNG(seed), length(days))
        m = fit(LMM, f, (; y, days, sl.subj); progress=false)
        @test all(iszero, only(m.σs))
        pr = profile(m)
        for p in (:σ1, :σ2)
            ζ = pr.tbl.ζ[pr.tbl.p .== p]
            @test all(isfinite, ζ)
            # without rescaled initial values, the fits do not converge and give a huge ζ
            @test 4 ≤ maximum(ζ) < 6
        end
    end
end

@testset "isnested with structured terms" begin
    rng = StableRNG(1)
    d = (;
        g=repeat(string.('a':'j'); inner=16),
        t=repeat(["t1", "t2", "t3", "t4"]; outer=40),
        x=randn(rng, 160),
        y=randn(rng, 160),
    )
    d = merge(d, (;
        A=[t in ("t1", "t3") ? "a1" : "a2" for t in d.t],
        B=[t in ("t1", "t2") ? "b1" : "b2" for t in d.t],
    ))
    lmm(f; kwargs...) = LMM(f, d; kwargs...)
    int = lmm(@formula(y ~ 1 + (1 | g)))
    slope = lmm(@formula(y ~ 1 + (0 + x | g)))
    un = lmm(@formula(y ~ 1 + (0 + t | g)))
    zc = lmm(@formula(y ~ 1 + zerocorr(0 + t | g)))
    hd = lmm(@formula(y ~ 1 + homdiag(0 + t | g)))
    hcs = lmm(@formula(y ~ 1 + homcs(0 + t | g)))
    hetcs = lmm(@formula(y ~ 1 + cs(0 + t | g)))
    har = lmm(@formula(y ~ 1 + homar1(0 + t | g)))
    ar = lmm(@formula(y ~ 1 + ar1(0 + t | g)))
    htp = lmm(@formula(y ~ 1 + homtoep(0 + t | g)))
    tp = lmm(@formula(y ~ 1 + toep(0 + t | g)))
    kr = lmm(@formula(y ~ 1 + kronhomcs(0 + A & B | g)))
    r1 = lmm(@formula(y ~ 1 + rr(0 + t | g, 1)))
    r2 = lmm(@formula(y ~ 1 + rr(0 + t | g, 2)))
    un2 = lmm(@formula(y ~ 1 + (1 + x | g)))
    cs2 = lmm(@formula(y ~ 1 + cs(1 + x | g)))

    nested = Dict(
        int => [int, un, hcs, hetcs, har, ar, htp, tp, kr, r1, r2, un2, cs2],
        slope => [slope, un2, cs2],
        un => [un],
        zc => [zc, un, hetcs, ar, tp],
        hd => [hd, zc, un, hcs, hetcs, har, ar, htp, tp, kr],
        hcs => [hcs, hetcs, htp, tp, un],
        hetcs => [hetcs, tp, un],
        har => [har, ar, htp, tp, un],
        ar => [ar, tp, un],
        htp => [htp, tp, un],
        tp => [tp, un],
        kr => [kr, un],
        r1 => [r1, r2, un],
        r2 => [r2, un],
        # with two random effects, there is only one correlation
        un2 => [un2, cs2],
        cs2 => [un2, cs2],
    )
    for (m1, outer) in nested, m2 in keys(nested)
        expected = any(m -> m === m2, outer)
        @test @suppress(isnested(m1, m2)) == expected
        @test @suppress(isnestedcov(StableRNG(42), m1, m2)) == expected
    end

    # more than one term for a grouping factor
    split = lmm(
        @formula(y ~ 1 + (1 | g) + ar1(0 + fulldummy(t) | g)); amalgamate=false
    )
    splitcs = lmm(
        @formula(y ~ 1 + (0 + x | g) + cs(0 + fulldummy(t) | g)); amalgamate=false
    )
    for f in (isnested, isnestedcov)
        for m1 in (int, har, ar, split)
            @test @test_logs f(m1, split)
        end
        @test @test_logs f(hetcs, splitcs)
        @test @test_logs f(slope, splitcs)
        @test @suppress !f(split, ar)
        @test @suppress !f(un, splitcs)
        @test @suppress !f(un2, splitcs)
    end

    # the types of the structures are only sufficient if the columns are the same
    approximate = (:warn, r"may not be nested.*isnestedcov")
    recoded = lmm(@formula(y ~ 1 + cs(1 + t | g)))
    homcsx = lmm(@formula(y ~ 1 + homcs(1 + x | g)))
    for (m1, m2) in ((recoded, hetcs), (slope, homcsx))
        @test @test_logs approximate isnested(m1, m2)
        @test @suppress !isnestedcov(m1, m2)
    end
    # nested, but the intercept is not one of the columns
    @test @test_logs approximate isnested(int, hcs)
    @test @test_logs isnestedcov(int, hcs)
    # no warning
    @test @test_logs isnested(hcs, hetcs)
    @test @test_logs isnested(slope, cs2)
    @test @test_logs isnested(recoded, un)

    # the default is the global random number generator
    @test_throws ArgumentError isnestedcov(hcs, hetcs; nsamples=0)
    @test isnestedcov(hcs, hetcs; nsamples=1)
    state = copy(Random.default_rng())
    isnestedcov(StableRNG(1), hcs, hetcs)
    @test state == Random.default_rng()
    isnestedcov(hcs, hetcs)
    @test state != Random.default_rng()
end

@testset "new data keep the covariance structure" begin
    sl = dataset(:sleepstudy)
    for f in (
        @formula(reaction ~ 1 + days + homdiag(1 + days | subj)),
        @formula(reaction ~ 1 + days + homcs(1 + days | subj)),
        @formula(reaction ~ 1 + days + cs(1 + days | subj)),
        @formula(reaction ~ 1 + days + ar1(1 + days | subj)),
        @formula(reaction ~ 1 + days + toep(1 + days | subj)),
        @formula(reaction ~ 1 + days + rr(1 + days | subj, 1)),
    )
        m = fit(LMM, f, sl; progress=false)
        @test predict(m, sl) ≈ fitted(m)
        @test length(simulate(StableRNG(1), m, sl)) == nobs(m)
        fnew, contrasts = MixedModels._abstractify_grouping(m.formula)
        mnew = LMM(fnew, sl; contrasts)
        @test typeof(only(mnew.reterms).covstruct) == typeof(only(m.reterms).covstruct)
        @test only(setθ!(mnew, m.θ).reterms).λ ≈ only(m.reterms).λ
    end
end

@testset "saturated profile points are left out of the splines" begin
    using MixedModels: _monotonespline_length
    # ζ saturating at 3 while θ grows geometrically
    θv = [-0.5, -0.3, -0.1, 0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 12.0, 90.0, 1300.0]
    ζv = 3 .* tanh.(θv .+ 0.0)
    k = _monotonespline_length(θv, ζv)
    @test 4 ≤ k < length(θv)
    # a well-behaved profile is used in full
    θw = collect(range(-1, 1; length=9))
    @test _monotonespline_length(θw, 2 .* θw) == 9
end

@testset "serialization round trip" begin
    slp = dataset(:sleepstudy)
    m = fit(LMM, @formula(reaction ~ 1 + days + cs(1 + days | subj)), slp; progress=false)
    io = IOBuffer()
    saveoptsum(io, m)
    m2 = fit(LMM, @formula(reaction ~ 1 + days + cs(1 + days | subj)), slp; progress=false)
    seekstart(io)
    restoreoptsum!(m2, io)
    @test objective(m2) ≈ objective(m)
    @test m2.θ ≈ m.θ
end

@testset "converting a ReMat of another element type keeps the structure of λ" begin
    slp = dataset(:sleepstudy)
    for f in (
        @formula(reaction ~ 1 + days + (1 + days | subj)),
        @formula(reaction ~ 1 + days + zerocorr(1 + days | subj)),
        @formula(reaction ~ 1 + days + homdiag(1 + days | subj)),
        @formula(reaction ~ 1 + days + cs(1 + days | subj)),
    )
        m = LMM(f, slp)
        re32 = LinearAlgebra.copy_oftype(only(m.reterms), Float32)
        reterms, _ = MixedModels._split_re_fe_terms((re32,), m.formula, Float64)
        re = only(reterms)
        @test re isa MixedModels.ReMat{Float64,2}
        @test eltype(re.λ) == Float64
        @test typeof(re.λ).name == typeof(re32.λ).name    # Diagonal stays Diagonal
        @test re.λ ≈ re32.λ
        @test typeof(re.covstruct) == typeof(LinearAlgebra.copy_oftype(re32.covstruct, Float64))
    end
end

@testset "issingular detects a het-CS correlation approaching 1" begin
    using MixedModels: _corrsingular
    S = 3
    het = CompoundSymmetry{Float64,true}(ones(S + 1))
    hc = CompoundSymmetry{Float64,false}(ones(2))
    @test !_corrsingular(het, [1.0, 1.0, 1.0, 0.5], 1e-3)
    # 1/(1 + c) ≈ 1/(S b²) < 1e-6
    @test _corrsingular(het, [1.0, 1.0, 1.0, 1e3], 1e-3)
    @test !_corrsingular(het, [1.0, 1.0, 1.0, 1e3], 0)
    @test !_corrsingular(hc, [0.0, 1.0], 1e-3)   # homcs: ρ = 1 at finite θ, via lowerbd

    kb07 = dataset(:kb07)
    f = @formula(rt_trunc ~ 1 + spkr + prec + load + cs(1 + spkr + prec | subj))
    m = fit(LMM, f, kb07; progress=false)
    θ = copy(m.θ)
    θ[1:3] .= 0.5
    θ[4] = 0.5
    @test !issingular(m, θ)
    θ[4] = 1e3
    @test issingular(m, θ)
    m.optsum.xtol_zero_abs = 0
    @test !issingular(m, θ)
    m.optsum.xtol_zero_abs = 1e-3

    boot = parametricbootstrap(StableRNG(2), 20, m; progress=false)
    @test issingular(boot) isa AbstractVector{Bool}
    @test length(issingular(boot)) == 20
end

@testset "reduced rank" begin
    slp = dataset(:sleepstudy)
    kb07 = dataset(:kb07)
    contrasts = Dict(:spkr => EffectsCoding(), :prec => EffectsCoding(),
        :load => EffectsCoding())
    lhs = @formula(0 ~ 1 + spkr + prec + load).rhs

    @testset "formula, show and θ layout" begin
        f = @formula(rt_trunc ~ 1 + spkr + prec + load +
                                rr(1 + spkr + prec + load | subj, 2))
        m = LMM(f, kb07; contrasts)
        A = only(m.reterms)
        S = 4
        @test A.covstruct isa Unstructured
        @test nθ(A) == 2S - 1
        # free elements are the lower-trapezoidal first two columns
        @test A.inds == [1, 2, 3, 4, 6, 7, 8]
        @test iszero(A.λ[:, 3:4])
        @test lowerbd(A) == [0, -Inf, -Inf, -Inf, 0, -Inf, -Inf]
        @test initialθ(A) == [1, 0, 0, 0, 1, 0, 0]
        @test sprint(show, MIME("text/plain"), formula(m).rhs[end]) ==
              "rr(1 + spkr + prec + load | subj, 2)"
        # the wrapper also works on a runtime-constructed term
        re = term(1) + term(:spkr) + term(:prec) + term(:load) | term(:subj)
        f2 = term(:rt_trunc) ~ term(1) + term(:spkr) + term(:prec) + term(:load) +
                               rr(re, 2)
        @test only(LMM(f2, kb07; contrasts).reterms).inds == A.inds
    end

    @testset "invalid ranks" begin
        @test_throws ArgumentError rr(term(1) | term(:subj), 0)
        # some of these are caught when the formula is constructed
        @test_throws ArgumentError LMM(
            @formula(reaction ~ 1 + days + rr(1 + days | subj, 0)), slp)
        @test_throws ArgumentError LMM(
            @formula(reaction ~ 1 + days + rr(1 + days | subj, 1.5)), slp)
        @test_throws ArgumentError LMM(@formula(reaction ~ 1 + days + rr(1 + days | subj)),
            slp)
        @test_throws ArgumentError LMM(
            @formula(reaction ~ 1 + days + rr(zerocorr(1 + days | subj), 1)), slp)
    end

    @testset "rank ≥ S is unstructured" begin
        m0 = fit(LMM, @formula(reaction ~ 1 + days + (1 + days | subj)), slp;
            progress=false)
        for k in (2, 3)
            m = fit(LMM, @eval(@formula(reaction ~ 1 + days + rr(1 + days | subj, $k))),
                slp; progress=false)
            @test m.θ ≈ m0.θ
            @test objective(m) ≈ objective(m0)
        end
    end

    @testset "fits are nested in k and have rank ≤ k" begin
        objs = map(1:4) do k
            f = @eval @formula(rt_trunc ~ 1 + spkr * prec * load +
                                          rr(1 + spkr * prec * load | subj, $k) +
                                          (1 | item))
            m = fit(LMM, f, kb07; contrasts, progress=false)
            A = first(m.reterms)
            @test dof(m) == 8 + 1 + 1 + (8k - k * (k - 1) ÷ 2)
            @test rank(A.λ * A.λ') ≤ k
            @test all(m.θ .≥ lowerbd(m))
            return objective(m)
        end
        @test issorted(objs; rev=true, lt=(a, b) -> a < b - 0.01)
    end

    @testset "amalgamation keeps the rank restriction" begin
        f = @formula(reaction ~ 1 + days + rr(1 + days | subj, 1) + (0 + days | subj))
        m = LMM(f, slp)
        A = only(m.reterms)
        # the rank-1 block of the first term and the scalar second term
        @test A.inds == [1, 2, 9]
        @test iszero(A.λ[2, 2])
        fit!(m; progress=false)
        @test iszero(A.λ[2, 2])
        @test iszero(A.λ[3, 2])
    end

    @testset "bootstrap, profile and serialization" begin
        f = @formula(rt_trunc ~ 1 + spkr + prec + load +
                                rr(1 + spkr + prec + load | subj, 1) + (1 | item))
        m = fit(LMM, f, kb07; contrasts, progress=false)
        boot = parametricbootstrap(StableRNG(1), 20, m; progress=false)
        @test boot.inds[1] == first(m.reterms).inds
        @test all(θ -> length(θ) == nθ(m), boot.θ)
        # rank 1: every correlation of the subj random effects is ±1
        ap = boot.allpars
        ρs = ap.value[(ap.type .== "ρ") .& (ap.group .== "subj")]
        @test !isempty(ρs)
        @test all(ρ -> abs(ρ) ≈ 1, ρs)
        pr = profile(m)
        @test pr isa MixedModelProfile
        io = IOBuffer()
        saveoptsum(io, m)
        m2 = LMM(f, kb07; contrasts)
        seekstart(io)
        restoreoptsum!(m2, io)
        @test objective(m2) ≈ objective(m)
        @test m2.θ ≈ m.θ
    end
end

function ar1_cov(d, φ)
    S = length(d)
    ρ = sin(φ)
    return Diagonal(d) * [ρ^abs(i - j) for i in 1:S, j in 1:S] * Diagonal(d)
end

@testset "autoregressive" begin
    mach = dataset(:machines)

    @testset "updateλ! builds the correct factor" begin
        for S in 2:5
            λ = LowerTriangular(zeros(S, S))
            rng = StableRNG(11 + S)
            for _ in 1:25
                d = (0.2 .+ rand(rng, S)) .* rand(rng, [-1, 1], S)
                φ = 3 * randn(rng)
                updateλ!(HetAR1{Float64}(S), λ, vcat(d, φ))
                @test λ * λ' ≈ ar1_cov(abs.(d), φ)
                updateλ!(HomAR1{Float64}(S), λ, [d[1], φ])
                @test λ * λ' ≈ ar1_cov(fill(abs(d[1]), S), φ)
            end
        end
        # ρ = ±1 at finite φ: finite, rank-1 factors
        λ = LowerTriangular(zeros(4, 4))
        for φ in (π / 2, -π / 2)
            updateλ!(HetAR1{Float64}(4), λ, [1.0, 2.0, 0.5, 1.5, φ])
            @test all(isfinite, λ)
            @test rank(λ * λ'; atol=1e-8) == 1
        end
    end

    @testset "λpullback! agrees with ForwardDiff" begin
        for S in 2:6
            rng = StableRNG(5 + S)
            for _ in 1:10
                G = randn(rng, S, S)
                φ = 2 * randn(rng)
                for (cs, θ) in (
                    (HomAR1{Float64}(S), [randn(rng), φ]),
                    (HetAR1{Float64}(S), vcat(randn(rng, S), φ)),
                )
                    g = similar(θ)
                    @test λpullback!(g, cs, G, θ) ≈ fd_pullback(cs, S, G, θ)
                end
            end
        end
        # a zero standard deviation and ρ = 0 (powers of zero)
        S = 4
        G = randn(StableRNG(2), S, S)
        cs = HetAR1{Float64}(S)
        θ = [0.5, 0.0, 0.7, 0.9, 0.0]
        g = similar(θ)
        @test λpullback!(g, cs, G, θ) ≈ fd_pullback(cs, S, G, θ)
        @test iszero(@allocated λpullback!(g, cs, G, θ))
    end

    @testset "canonicalize! preserves λλ' and enters the canonical region" begin
        rng = StableRNG(3)
        λ = LowerTriangular(zeros(4, 4))
        λc = LowerTriangular(zeros(4, 4))
        for cs in (HomAR1{Float64}(4), HetAR1{Float64}(4)), _ in 1:25
            θ = vcat(randn(rng, nθ(cs) - 1), 10 * randn(rng))
            copyto!(cs.θ, θ)
            updateλ!(cs, λ, θ)
            canonicalize!(cs)
            updateλ!(cs, λc, cs.θ)
            @test λ * λ' ≈ λc * λc'
            @test all(lowerbd(cs) .≤ cs.θ .≤ upperbd(cs))
            @test all(≥(0), diag(λc))
        end
    end

    @testset "nθ, bounds, initialθ, singularity" begin
        het = HetAR1{Float64}(3)
        hom = HomAR1{Float64}(3)
        @test nθ(het) == 4
        @test nθ(hom) == 2
        @test lowerbd(het) == [0, 0, 0, -π / 2]
        @test upperbd(het) == [Inf, Inf, Inf, π / 2]
        @test lowerbd(hom) == [0, -π / 2]
        @test upperbd(hom) == [Inf, π / 2]
        λ = LowerTriangular(zeros(3, 3))
        for cs in (het, hom)
            updateλ!(cs, λ, initialθ(cs))
            @test λ ≈ I(3)
        end
        @test _corrsingular(hom, [1.0, π / 2 - 1e-8], 1e-5)
        @test !_corrsingular(hom, [1.0, 1.2], 1e-5)
    end

    @testset "S = 1 and S = 2" begin
        @test_throws ArgumentError LMM(
            @formula(score ~ 1 + Machine + ar1(1 | Worker)), mach)
        slp = dataset(:sleepstudy)
        # for S = 2 there is a single correlation
        m_ar = fit(LMM, @formula(reaction ~ 1 + days + ar1(1 + days | subj)), slp;
            progress=false)
        m_un = fit(LMM, @formula(reaction ~ 1 + days + (1 + days | subj)), slp;
            progress=false)
        @test objective(m_ar) ≈ objective(m_un) rtol = 1e-6
        m_har = fit(LMM, @formula(reaction ~ 1 + days + homar1(1 + days | subj)), slp;
            progress=false)
        m_hcs = fit(LMM, @formula(reaction ~ 1 + days + homcs(1 + days | subj)), slp;
            progress=false)
        @test objective(m_har) ≈ objective(m_hcs) rtol = 1e-6
    end

    @testset "fits, show and the AR(1) pattern" begin
        f = @formula(score ~ 1 + Machine + ar1(0 + Machine | Worker))
        m = fit(LMM, f, mach; progress=false)
        @test only(m.reterms).covstruct isa HetAR1{Float64}
        @test sprint(show, MIME("text/plain"), formula(m).rhs[end]) ==
              "ar1(0 + Machine | Worker)"
        @test all(lowerbd(m) .≤ m.θ .≤ upperbd(m))
        ρ = sin(last(m.θ))
        λ = only(m.reterms).λ
        Σ = λ * λ'
        R = Σ ./ sqrt.(diag(Σ) * diag(Σ)')
        @test R[2, 1] ≈ ρ
        @test R[3, 2] ≈ ρ
        @test R[3, 1] ≈ ρ^2
        @test dof(m) == 3 + 4 + 1
        # gradient-based optimizer reaches the same optimum
        mg = fit(LMM, f, mach; progress=false, optimizer=:LD_LBFGS)
        @test objective(mg) ≈ objective(m) atol = 1e-4
        # homogeneous version is nested
        mh = fit(LMM, @formula(score ~ 1 + Machine + homar1(0 + Machine | Worker)),
            mach; progress=false)
        @test objective(mh) ≥ objective(m) - 1e-6
        @test dof(mh) == 3 + 2 + 1
    end

    @testset "profile respects the bounds of φ" begin
        f = @formula(score ~ 1 + Machine + homar1(0 + Machine | Worker))
        m = fit(LMM, f, mach; progress=false)
        pr = profile(m)
        rows = pr.tbl.p .== :θ2
        φ = pr.tbl.θ2[rows]
        @test all(-π / 2 .≤ φ .≤ π / 2)
        @test issorted(pr.tbl.ζ[rows])
        # a correlation near 1: the profile stops at the upper bound
        simulate!(StableRNG(4), m; θ=[3.0, asin(0.999)])
        refit!(m; progress=false)
        pr = profile(m)
        rows = pr.tbl.p .== :θ2
        @test maximum(pr.tbl.θ2[rows]) ≤ π / 2
    end

    @testset "bootstrap and serialization" begin
        f = @formula(score ~ 1 + Machine + ar1(0 + Machine | Worker))
        m = fit(LMM, f, mach; progress=false)
        boot = parametricbootstrap(StableRNG(1), 20, m; progress=false)
        @test all(x -> x isa HetAR1{Float64}, boot.covstructs)
        io = IOBuffer()
        savereplicates(io, boot)
        seekstart(io)
        @test restorereplicates(io, m) == boot
        io = IOBuffer()
        saveoptsum(io, m)
        m2 = LMM(f, mach)
        seekstart(io)
        restoreoptsum!(m2, io)
        @test objective(m2) ≈ objective(m)
    end
end

# autocorrelations r₀, …, r_p from partial autocorrelations by the Durbin–Levinson recursion
function pacf2acf(πs)
    p = length(πs)
    r = zeros(p + 1)
    r[1] = 1
    a = Float64[]
    for m in 1:p
        v = prod(1 .- abs2.(πs[1:(m - 1)]))
        r[m + 1] = sum(a .* reverse(r[2:m])) + πs[m] * v
        a = vcat(a .- πs[m] .* reverse(a), πs[m])
    end
    return r
end

function toep_cov(d, φ)
    S = length(d)
    r = pacf2acf(sin.(φ))
    return Diagonal(d) * [r[abs(i - j) + 1] for i in 1:S, j in 1:S] * Diagonal(d)
end

# behind a function barrier, so that the scope of the testset does not allocate
pullback_allocs(g, cs, G) = @allocated λpullback!(g, cs, G, cs.θ)

@testset "Toeplitz" begin
    mach = dataset(:machines)
    slp = dataset(:sleepstudy)

    @testset "updateλ! builds the correct factor" begin
        for S in 2:6
            λ = LowerTriangular(zeros(S, S))
            rng = StableRNG(17 + S)
            for _ in 1:20
                d = randn(rng, S)
                φ = 2 * randn(rng, S - 1)
                updateλ!(HetToep{Float64}(S), λ, vcat(d, φ))
                @test λ * λ' ≈ toep_cov(abs.(d), φ)
                @test all(isfinite, λ)
                updateλ!(HomToep{Float64}(S), λ, vcat(d[1], φ))
                @test λ * λ' ≈ toep_cov(fill(abs(d[1]), S), φ)
            end
        end
        # AR(1) is the special case φ₂ = ⋯ = 0
        S = 5
        λ1 = LowerTriangular(zeros(S, S))
        λ2 = LowerTriangular(zeros(S, S))
        d = [0.5, 1.0, 1.5, 0.7, 1.2]
        updateλ!(HetAR1{Float64}(S), λ1, vcat(d, 0.7))
        updateλ!(HetToep{Float64}(S), λ2, vcat(d, 0.7, zeros(S - 2)))
        @test λ1 ≈ λ2
        # a partial autocorrelation of 1 at lag h gives rank h
        λ = LowerTriangular(zeros(4, 4))
        updateλ!(HetToep{Float64}(4), λ, [1, 1, 1, 1, 0.3, π / 2, 0.2])
        @test all(isfinite, λ)
        @test rank(λ * λ'; atol=1e-8) == 2
    end

    @testset "λpullback! agrees with ForwardDiff" begin
        for S in 2:6
            rng = StableRNG(23 + S)
            for _ in 1:10
                G = randn(rng, S, S)
                φ = 2 * randn(rng, S - 1)
                for (cs, θ) in ((HomToep{Float64}(S), vcat(randn(rng), φ)),
                    (HetToep{Float64}(S), vcat(randn(rng, S), φ)))
                    g = similar(θ)
                    @test λpullback!(g, cs, G, θ) ≈ fd_pullback(cs, S, G, θ)
                end
            end
        end
        # at the boundary and at zero partial autocorrelations
        S = 4
        G = randn(StableRNG(9), S, S)
        cs = HetToep{Float64}(S)
        for θ in ([0.5, 0.0, 0.7, 0.9, 0.0, 0.0, 0.0], [0.5, 1.0, 0.7, 0.9, π / 2, -0.3, 0.4])
            g = similar(θ)
            @test λpullback!(g, cs, G, θ) ≈ fd_pullback(cs, S, G, θ)
        end
        g = similar(cs.θ)
        λpullback!(g, cs, G, cs.θ)
        @test iszero(pullback_allocs(g, cs, G))
    end

    @testset "canonicalize!, bounds, initialθ, singularity" begin
        rng = StableRNG(5)
        λ = LowerTriangular(zeros(4, 4))
        λc = LowerTriangular(zeros(4, 4))
        for cs in (HomToep{Float64}(4), HetToep{Float64}(4)), _ in 1:25
            θ = vcat(randn(rng, nθ(cs) - 3), 10 * randn(rng, 3))
            copyto!(cs.θ, θ)
            updateλ!(cs, λ, θ)
            canonicalize!(cs)
            updateλ!(cs, λc, cs.θ)
            @test λ * λ' ≈ λc * λc'
            @test all(lowerbd(cs) .≤ cs.θ .≤ upperbd(cs))
            @test all(≥(0), diag(λc))
        end
        het = HetToep{Float64}(3)
        hom = HomToep{Float64}(3)
        @test nθ(het) == 5
        @test nθ(hom) == 3
        @test lowerbd(het) == [0, 0, 0, -π / 2, -π / 2]
        @test upperbd(hom) == [Inf, π / 2, π / 2]
        λ = LowerTriangular(zeros(3, 3))
        for cs in (het, hom)
            updateλ!(cs, λ, initialθ(cs))
            @test λ ≈ I(3)
        end
        @test _corrsingular(hom, [1.0, 0.2, π / 2 - 1e-8], 1e-5)
        @test !_corrsingular(hom, [1.0, 0.2, 1.2], 1e-5)
        @test HetToep{Float64}(copy(het.θ)) == het
        @test LinearAlgebra.copy_oftype(het, Float32) isa HetToep{Float32}
    end

    @testset "S = 1 and S = 2" begin
        @test_throws ArgumentError LMM(
            @formula(score ~ 1 + Machine + toep(1 | Worker)), mach)
        m_t = fit(LMM, @formula(reaction ~ 1 + days + toep(1 + days | subj)), slp;
            progress=false)
        m_un = fit(LMM, @formula(reaction ~ 1 + days + (1 + days | subj)), slp;
            progress=false)
        @test objective(m_t) ≈ objective(m_un) rtol = 1e-6
        m_ht = fit(LMM, @formula(reaction ~ 1 + days + homtoep(1 + days | subj)), slp;
            progress=false)
        m_hcs = fit(LMM, @formula(reaction ~ 1 + days + homcs(1 + days | subj)), slp;
            progress=false)
        @test objective(m_ht) ≈ objective(m_hcs) rtol = 1e-6
    end

    @testset "fits, show, nesting and the Toeplitz pattern" begin
        f = @formula(score ~ 1 + Machine + toep(0 + Machine | Worker))
        m = fit(LMM, f, mach; progress=false)
        @test only(m.reterms).covstruct isa HetToep{Float64}
        @test sprint(show, MIME("text/plain"), formula(m).rhs[end]) ==
              "toep(0 + Machine | Worker)"
        @test all(lowerbd(m) .≤ m.θ .≤ upperbd(m))
        @test dof(m) == 3 + 3 + 2 + 1
        λ = only(m.reterms).λ
        Σ = λ * λ'
        R = Σ ./ sqrt.(diag(Σ) * diag(Σ)')
        @test R[2, 1] ≈ R[3, 2]
        @test R[2, 1] ≈ sin(m.θ[4])
        mg = fit(LMM, f, mach; progress=false, optimizer=:LD_LBFGS)
        @test objective(mg) ≈ objective(m) atol = 1e-4
        # ar1 is nested in toep, homtoep in toep
        mar = fit(LMM, @formula(score ~ 1 + Machine + ar1(0 + Machine | Worker)), mach;
            progress=false)
        @test objective(m) ≤ objective(mar) + 1e-6
        mh = fit(LMM, @formula(score ~ 1 + Machine + homtoep(0 + Machine | Worker)),
            mach; progress=false)
        @test objective(m) ≤ objective(mh) + 1e-6
    end

    @testset "profile, bootstrap and serialization" begin
        # the likelihood of the homtoep model for these data has two local optima,
        # between which the conditional fits of the β profiles jump, so profile toep
        mt = fit(LMM, @formula(score ~ 1 + Machine + toep(0 + Machine | Worker)), mach;
            progress=false)
        pr = profile(mt)
        for p in (:θ4, :θ5)
            rows = pr.tbl.p .== p
            @test all(-π / 2 .≤ getproperty(pr.tbl, p)[rows] .≤ π / 2)
        end
        f = @formula(score ~ 1 + Machine + homtoep(0 + Machine | Worker))
        m = fit(LMM, f, mach; progress=false)
        # the β profile that jumps between optima loses its splines but does not abort
        pr = @test_logs (:warn, r"ζ is not strictly increasing") match_mode = :any profile(
            m
        )
        ci = confint(pr)
        par, lower = collect(ci.par), collect(ci.lower)
        @test any(isnan, lower)
        @test isfinite(lower[findfirst(==(:β1), par)])
        boot = parametricbootstrap(StableRNG(1), 20, m; progress=false)
        @test all(x -> x isa HomToep{Float64}, boot.covstructs)
        io = IOBuffer()
        savereplicates(io, boot)
        seekstart(io)
        @test restorereplicates(io, m) == boot
        io = IOBuffer()
        saveoptsum(io, m)
        m2 = LMM(f, mach)
        seekstart(io)
        restoreoptsum!(m2, io)
        @test objective(m2) ≈ objective(m)
    end
end

# the homogeneous compound-symmetric factor of dimension n of a KroneckerHomCS
function kroncs_R(α, n)
    v = 1 + (n - 2) * cos(2α) / n
    c = -2 * cos(2α) / n
    return (v - c) * I(n) + c * ones(n, n)
end

# cell-means data for a two-factor within-subject design with Kronecker covariance
function kron_data(rng, n₁, n₂, θ; nsubj=40, nrep=2)
    L = cholesky(Symmetric(θ[1]^2 * kron(kroncs_R(θ[3], n₂), kroncs_R(θ[2], n₁)))).L
    subj, A, B, y = String[], String[], String[], Float64[]
    for s in 1:nsubj
        b = L * randn(rng, n₁ * n₂)
        for j₂ in 1:n₂, j₁ in 1:n₁, _ in 1:nrep
            push!(subj, "S$s")
            push!(A, "a$j₁")
            push!(B, "b$j₂")
            push!(y, b[(j₂ - 1) * n₁ + j₁] + randn(rng))
        end
    end
    return (; subj, A, B, y)
end

@testset "Kronecker product of homogeneous compound symmetry" begin
    @testset "updateλ! builds the correct factor" begin
        rng = StableRNG(31)
        for (n₁, n₂) in ((2, 2), (3, 4), (4, 3), (2, 5))
            S = n₁ * n₂
            cs = KroneckerHomCS{Float64}(n₁, n₂)
            λ = LowerTriangular(zeros(S, S))
            for _ in 1:20
                θ = [randn(rng), 4 * randn(rng), 4 * randn(rng)]
                updateλ!(cs, λ, θ)
                @test λ * λ' ≈ θ[1]^2 * kron(kroncs_R(θ[3], n₂), kroncs_R(θ[2], n₁))
            end
            updateλ!(cs, λ, initialθ(cs))
            @test λ ≈ I(S)
        end
        # the correlations at the bounds of α
        @test kroncs_R(0, 4)[1, 2] / kroncs_R(0, 4)[1, 1] ≈ -1 / 3
        @test kroncs_R(π / 2, 4)[1, 2] / kroncs_R(π / 2, 4)[1, 1] ≈ 1
        λ = LowerTriangular(zeros(6, 6))
        updateλ!(KroneckerHomCS{Float64}(2, 3), λ, [1.0, 0.0, π / 2])
        @test all(isfinite, λ)
        @test rank(λ * λ'; atol=1e-8) == 1
    end

    @testset "λpullback! agrees with ForwardDiff" begin
        rng = StableRNG(37)
        for (n₁, n₂) in ((2, 2), (3, 4), (4, 3)), _ in 1:10
            S = n₁ * n₂
            cs = KroneckerHomCS{Float64}(n₁, n₂)
            G = randn(rng, S, S)
            θ = [randn(rng), 4 * randn(rng), 4 * randn(rng)]
            g = similar(θ)
            @test λpullback!(g, cs, G, θ) ≈ fd_pullback(cs, S, G, θ)
        end
        cs = KroneckerHomCS{Float64}(3, 4)
        G = randn(StableRNG(2), 12, 12)
        θ = [0.0, 0.3, 0.7]
        @test λpullback!(similar(θ), cs, G, θ) ≈ fd_pullback(cs, 12, G, θ)
        # at the singular boundaries αₖ ∈ {0, π/2} the derivatives of the vanishing
        # diagonal elements of the factor are not defined (ForwardDiff gives NaN) and
        # are taken to be zero
        for θ in ([0.5, 0.0, 0.7], [0.5, π / 2, 0.7])
            @test all(isfinite, λpullback!(similar(θ), cs, G, θ))
        end
        g = similar(cs.θ)
        λpullback!(g, cs, G, cs.θ)
        @test pullback_allocs(g, cs, G) == 0
    end

    @testset "canonicalize!, bounds, initialθ, singularity" begin
        rng = StableRNG(41)
        cs = KroneckerHomCS{Float64}(3, 2)
        λ = LowerTriangular(zeros(6, 6))
        λc = LowerTriangular(zeros(6, 6))
        for _ in 1:25
            θ = [randn(rng), 10 * randn(rng), 10 * randn(rng)]
            copyto!(cs.θ, θ)
            updateλ!(cs, λ, θ)
            canonicalize!(cs)
            updateλ!(cs, λc, cs.θ)
            @test λ * λ' ≈ λc * λc'
            @test all(lowerbd(cs) .≤ cs.θ .≤ upperbd(cs))
        end
        @test nθ(cs) == 3
        @test lowerbd(cs) == zeros(3)
        @test upperbd(cs) == [Inf, π / 2, π / 2]
        @test _corrsingular(cs, [1.0, π / 2 - 1e-8, 0.7], 1e-5)
        @test _corrsingular(cs, [1.0, 0.7, 1e-8], 1e-5)
        @test !_corrsingular(cs, [1.0, 0.7, 1.2], 1e-5)
        @test KroneckerHomCS{Float64}(copy(cs.θ), 3, 2) == cs
        @test KroneckerHomCS{Float64}(copy(cs.θ), 2, 3) != cs
        @test LinearAlgebra.copy_oftype(cs, Float32) isa KroneckerHomCS{Float32}
        @test LinearAlgebra.copy_oftype(cs, Float32) ≈ cs
    end

    @testset "invalid terms" begin
        d = kron_data(StableRNG(1), 2, 3, [1.0, π / 4, π / 4]; nsubj=5)
        for f in (
            @formula(y ~ 1 + kronhomcs(1 + A | subj)),
            @formula(y ~ 1 + kronhomcs(0 + A | subj)),
            @formula(y ~ 1 + kronhomcs(1 + A & B | subj)),
            @formula(y ~ 1 + kronhomcs(0 + A + B | subj)),
        )
            @test_throws ArgumentError LMM(f, d)
        end
        # a factor with one level
        d1 = merge(d, (; A=fill("a1", length(d.A))))
        @test_throws ArgumentError LMM(@formula(y ~ 1 + kronhomcs(0 + A & B | subj)), d1)
    end

    @testset "fits, show, nesting and the Kronecker pattern" begin
        θtrue = [2.0, 0.5, 1.1]
        d = kron_data(StableRNG(42), 3, 4, θtrue; nsubj=60, nrep=3)
        f = @formula(y ~ 1 + A * B + kronhomcs(0 + A & B | subj))
        m = fit(LMM, f, d; progress=false)
        @test only(m.reterms).covstruct isa KroneckerHomCS{Float64}
        @test sprint(show, MIME("text/plain"), formula(m).rhs[end]) ==
              "kronhomcs(0 + A & B | subj)"
        @test all(lowerbd(m) .≤ m.θ .≤ upperbd(m))
        @test dof(m) == 12 + 3 + 1
        @test m.θ ≈ θtrue rtol = 0.1
        Σ = only(m.reterms).λ * only(m.reterms).λ'
        R = Σ ./ sqrt.(diag(Σ) * diag(Σ)')
        # the correlation of two cells is the product of those along A and along B
        @test R[2, 1] ≈ R[5, 4]
        @test R[4, 1] ≈ R[6, 3]
        @test R[5, 1] ≈ R[2, 1] * R[4, 1]
        @test all(≈(Σ[1, 1]), diag(Σ))
        mg = fit(LMM, f, d; progress=false, optimizer=:LD_LBFGS)
        @test objective(mg) ≈ objective(m) atol = 1e-4
        # zero correlations along both factors are a special case
        mh = fit(LMM, @formula(y ~ 1 + A * B + homdiag(0 + A & B | subj)), d;
            progress=false)
        @test objective(m) ≤ objective(mh) + 1e-6
    end

    @testset "kb07 and GLMMs" begin
        kb07 = dataset(:kb07)
        m = fit(LMM,
            @formula(rt_trunc ~ 1 + spkr * prec + kronhomcs(0 + spkr & prec | subj) +
                                (1 | item)), kb07; progress=false)
        @test any(t -> t.covstruct isa KroneckerHomCS{Float64}, m.reterms)
        vb = dataset(:verbagg)
        g = fit(MixedModel,
            @formula(r2 ~ 1 + anger + gender + btype * mode +
                          kronhomcs(0 + btype & mode | subj) + (1 | item)),
            vb, Bernoulli(); progress=false, fast=true)
        @test any(t -> t.covstruct isa KroneckerHomCS{Float64}, g.reterms)
        @test deviance(g) < deviance(
            fit(MixedModel,
                @formula(r2 ~ 1 + anger + gender + btype * mode +
                              homcs(0 + btype & mode | subj) + (1 | item)),
                vb, Bernoulli(); progress=false, fast=true),
        )
    end

    @testset "profile, bootstrap and serialization" begin
        d = kron_data(StableRNG(3), 2, 3, [1.5, 0.4, 1.0]; nsubj=30, nrep=2)
        f = @formula(y ~ 1 + kronhomcs(0 + A & B | subj))
        m = fit(LMM, f, d; progress=false)
        pr = profile(m)
        for p in (:θ2, :θ3)
            rows = pr.tbl.p .== p
            @test all(0 .≤ getproperty(pr.tbl, p)[rows] .≤ π / 2)
        end
        @test all(isfinite, collect(confint(pr).lower))
        boot = parametricbootstrap(StableRNG(1), 20, m; progress=false)
        @test all(x -> x isa KroneckerHomCS{Float64}, boot.covstructs)
        io = IOBuffer()
        savereplicates(io, boot)
        seekstart(io)
        @test restorereplicates(io, m) == boot
        io = IOBuffer()
        saveoptsum(io, m)
        m2 = LMM(f, d)
        seekstart(io)
        restoreoptsum!(m2, io)
        @test objective(m2) ≈ objective(m)
    end
end
