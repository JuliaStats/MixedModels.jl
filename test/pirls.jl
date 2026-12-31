using DataFrames
using Distributions
using JSON
using MixedModels
using PooledArrays
using SparseArrays: SparseMatrixCSC
using StableRNGs
using Suppressor
using Tables
using Test

using GLM: IdentityLink, Link
using LinearAlgebra: Diagonal, LowerTriangular, mul!, rank
using MixedModelsDatasets: dataset
using RectangularFullPacked: TriangularRFP

include("modelcache.jl")

@testset "GLMM from MixedModel" begin
    f = first(gfms[:contra])
    d = dataset(:contra)
    @test MixedModel(f, d, Bernoulli()) isa GeneralizedLinearMixedModel
    @test MixedModel(f, d, Bernoulli(), ProbitLink()) isa GeneralizedLinearMixedModel
end

@testset "Type for instance" begin
    vaform = @formula(r2 ~ 1 + anger + gender + btype + situ + (1 | subj) + (1 | item))
    verbagg = dataset(:verbagg)
    @test_throws ArgumentError fit(MixedModel, vaform, verbagg, Bernoulli, LogitLink)
    @test_throws ArgumentError fit(MixedModel, vaform, verbagg, Bernoulli(), LogitLink)
    @test_throws ArgumentError fit(MixedModel, vaform, verbagg, Bernoulli, LogitLink())
    @test_throws ArgumentError fit(
        GeneralizedLinearMixedModel, vaform, verbagg, Bernoulli, LogitLink
    )
    @test_throws ArgumentError fit(
        GeneralizedLinearMixedModel, vaform, verbagg, Bernoulli(), LogitLink
    )
    @test_throws ArgumentError fit(
        GeneralizedLinearMixedModel, vaform, verbagg, Bernoulli, LogitLink()
    )
    @test_throws ArgumentError GeneralizedLinearMixedModel(
        vaform, verbagg, Bernoulli, LogitLink
    )
    @test_throws ArgumentError GeneralizedLinearMixedModel(
        vaform, verbagg, Bernoulli(), LogitLink
    )
    @test_throws ArgumentError GeneralizedLinearMixedModel(
        vaform, verbagg, Bernoulli, LogitLink()
    )
end

@testset "contra" begin
    contra = dataset(:contra)
    gm0 = fit(
        MixedModel,
        first(gfms[:contra]),
        contra,
        Bernoulli();
        fast=true,
        progress=false,
    )
    fitlog = gm0.optsum.fitlog
    @test length(fitlog) == gm0.optsum.feval
    @test fitlog.θ[begin] == gm0.optsum.initial
    @test fitlog.objective[begin] ≈ gm0.optsum.finitial
    # XXX this should be exact equality and it is indeed when stepping through manually
    # but not when run via Pkg.test(). I have no idea why.
    @test fitlog.θ[end] ≈ gm0.optsum.final
    @test fitlog.objective[end] ≈ gm0.optsum.fmin
    @test isapprox(gm0.θ, [0.5720746212924732], atol=0.001)
    @test !issingular(gm0)
    @test issingular(gm0, [0])
    @test isapprox(deviance(gm0), 2361.657202855648, atol=0.001)
    # the first 9 BLUPs -- I don't think there's much point in testing all 102
    blups = [-0.5853637711570235, -0.9546542393824562, -0.034754249031292345, # values are the same but in different order
        0.2894692928724314, 0.6381376605845264, -0.2513134928312374,
        0.031321447845204374, 0.10836110432794945, 0.24632286640099466]
    @test only(ranef(gm0))[1:9] ≈ blups atol = 1e-4
    retbl = raneftables(gm0)
    @test isone(length(retbl))
    @test isa(retbl, NamedTuple)
    @test Tables.istable(only(retbl))
    @test !dispersion_parameter(gm0)
    @test dispersion(gm0, false) == 1
    @test dispersion(gm0, true) == 1
    @test sdest(gm0) === missing
    @test varest(gm0) === missing
    @test gm0.σ === missing
    @test Distribution(gm0) == Distribution(gm0.resp)
    @test Link(gm0) == Link(gm0.resp)

    gm1 = fit(MixedModel, first(gfms[:contra]), contra, Bernoulli(); progress=false)
    @test isapprox(gm1.θ, [0.5730523416716424], atol=0.005)
    @test isapprox(deviance(gm1), 2361.545768866505, rtol=0.00001)
    @test isapprox(loglikelihood(gm1), -1180.772884433253, rtol=0.00001)

    @test dof(gm0) == length(gm0.β) + length(gm0.θ)
    @test nobs(gm0) == 1934
    refit!(gm0; fast=false, nAGQ=7, progress=false)  # changed to fast=false; fast=true and nAGQ > 0 contradict
    @test deviance(gm0) ≈ 2360.8760880739255 atol = 0.001
    gm1 = fit(MixedModel, first(gfms[:contra]), contra, Bernoulli(); nAGQ=7, progress=false)
    # looser tolerance than the refit! above: fitting from the default starting values
    # lands on a slightly different point than restarting from the fast=true fit
    @test deviance(gm1) ≈ 2360.8760880739255 atol = 0.01
    # the loglikelihood of the saturated model is zero for a Bernoulli response
    @test loglikelihood(gm1) ≈ -deviance(gm1) / 2
    @test aic(gm1) ≈ deviance(gm1) + 2 * dof(gm1)
    @test gm1.β == gm1.beta
    @test gm1.θ == gm1.theta
    gm1y = gm1.y
    @test length(gm1y) == size(gm1.X, 1)
    @test eltype(gm1y) == eltype(gm1.X)
    @test gm1y == (dataset(:contra).use .== "Y")
    @test response(gm1) == gm1y
    @test !islinear(gm1)
    @test :θ in propertynames(gm0)

    @testset "GLMM rePCA" begin
        @test length(MixedModels.PCA(gm0)) == 1
        @test length(MixedModels.rePCA(gm0)) == 1
        @test length(gm0.rePCA) == 1
        # see #965
        for corr in (true, false)
            @test MixedModels.rePCA(gm0; corr) == MixedModels.rePCA(gm0.LMM; corr)
            @test only(MixedModels.PCA(gm0; corr)).corr == corr
        end
    end

    @testset "islinear" begin
        # see #965
        data = (; y=repeat([3, 5, 8, 6], 10), g=repeat(string.('a':'e'); inner=8))
        form = @formula(y ~ 1 + (1 | g))
        @test islinear(GeneralizedLinearMixedModel(form, data, Poisson(), IdentityLink()))
        @test !islinear(GeneralizedLinearMixedModel(form, data, Poisson()))
    end
    # the next three values are not well defined in the optimization
    #@test isapprox(logdet(gm1), 75.7217, atol=0.1)
    #@test isapprox(sum(abs2, gm1.u[1]), 48.4747, atol=0.1)
    #@test isapprox(sum(gm1.resp.devresid), 2237.349, atol=0.1)
    show(IOBuffer(), gm1)
    show(IOBuffer(), BlockDescription(gm0))

    gm_slope = fit(MixedModel, gfms[:contra][2], contra, Bernoulli(); progress=false)
    @test !issingular(gm_slope)
    @test issingular(gm_slope, zeros(5))

    @testset "condVar with a vector-valued term" begin
        # reference values from lme4 for
        # ranef(glmer(use ~ 1 + urban + (1 + urban | dist), contra, binomial),
        #       condVar = TRUE)
        cv = only(condVar(gm_slope))
        @test size(cv) == (2, 2, 60)
        @test first(only(gm_slope.reterms).levels) == "D01"
        @test cv[:, :, 1] ≈ [0.0927974 -0.0953944; -0.0953944 0.1489537] rtol = 1.0e-3
        cvt = only(condVartables(gm_slope))
        @test collect(first(cvt.σ)) ≈ sqrt.([cv[1, 1, 1], cv[2, 2, 1]])
        @test only(first(cvt.ρ)) ≈ cv[2, 1, 1] / sqrt(cv[1, 1, 1] * cv[2, 2, 1])
    end

    @testset "nAGQ > 1 requires a single scalar random-effects term" begin
        agqerr = ArgumentError(
            "nAGQ > 1 requires a single, scalar random-effects term, e.g. (1 | g)"
        )
        contradf = DataFrame(contra)
        contradf.y = contradf.use .== "Y"
        for f in (
            @formula(y ~ 1 + urban + (1 + urban | dist)),
            @formula(y ~ 1 + urban + (1 | dist) + (1 | livch)),
        )
            gm = GeneralizedLinearMixedModel(f, contradf, Bernoulli())
            @test_throws agqerr fit!(gm; nAGQ=7, progress=false)
            # the failed call does not modify the model, so it can still be fit
            @test gm.optsum.feval == -1
            fit!(gm; progress=false)
            @test gm.optsum.feval > 0
            @test_throws agqerr deviance(gm, 7)
        end
    end
end

@testset "cbpp" begin
    cbpp = dataset(:cbpp)
    gm2 = fit(
        MixedModel,
        first(gfms[:cbpp]),
        cbpp,
        Binomial();
        weights=float(cbpp.hsz),
        progress=false,
        init_from_lmm=[:β, :θ],
    )
    @test weights(gm2) == cbpp.hsz
    @test deviance(gm2, true) ≈ 100.09585620707632 rtol = 0.0001
    @test sum(abs2, gm2.u[1]) ≈ 9.72301224524056 rtol = 0.0001
    @test logdet(gm2) ≈ 16.901127982275217 rtol = 0.0001
    @test isapprox(sum(gm2.resp.devresid), 73.47171597956056, atol=0.001)
    @test isapprox(loglikelihood(gm2), -92.02628187247377, atol=0.001)
    @test !dispersion_parameter(gm2)
    @test dispersion(gm2, false) == 1
    @test dispersion(gm2, true) == 1
    @test sdest(gm2) === missing
    @test varest(gm2) === missing
    @test gm2.σ === missing

    # https://github.com/JuliaStats/MixedModels.jl/issues/868
    @testset "condVar" begin
        cv = condVar(gm2)
        @test size(only(cv)) == (1, 1, 15)
        @test condVar(gm2, :herd) == only(cv)
        @test_throws ArgumentError condVar(gm2, :period)

        # for a single scalar term the conditional variances have a closed form
        # in terms of the working weights
        herd = only(gm2.reterms)
        sumwt = zeros(length(herd.levels))
        for (r, w) in zip(herd.refs, gm2.resp.wrkwt)
            sumwt[r] += w
        end
        @test vec(only(cv)) ≈ inv.(sumwt .+ inv(abs2(only(gm2.θ))))

        # reference values from lme4 for
        # ranef(glmer(cbind(incid, hsz - incid) ~ 1 + period + (1 | herd), cbpp, binomial),
        #       condVar = TRUE)
        @test herd.levels[1:3] == ["H01", "H02", "H03"]
        @test only(cv)[1:3] ≈ [0.1212885, 0.1336328, 0.0883983] rtol = 1.0e-3

        cvt = only(condVartables(gm2))
        @test cvt.herd == herd.levels
        @test only.(cvt.σ) ≈ sqrt.(vec(only(cv)))
    end

    @testset "GLMM refit" begin
        gm2r = deepcopy(gm2)
        @test_throws ArgumentError fit!(gm2r; progress=false)

        refit!(gm2r; fast=true, progress=false)
        @test length(gm2r.optsum.final) == 1
        @test gm2r.θ ≈ gm2.θ atol = 1e-3

        # swapping successes and failures to give us the same model
        # but with opposite signs. healthy ≈ 1 - response(gm2r)
        # but defining it in terms of the original values avoids some
        # nasty floating point issues
        healthy = @. (cbpp.hsz - cbpp.incid) / cbpp.hsz
        refit!(gm2r, healthy; fast=false, progress=false)
        @test length(gm2r.optsum.final) == 5
        @test gm2r.β ≈ -gm2.β atol = 1e-3
        # @test gm2r.θ ≈ gm2.θ atol=1e-3    # in gm2r θ[1] is negative.  Can't work out why.
    end

    @testset "constant response" begin
        cbconst = DataFrame(cbpp)
        cbconst.incid = zero(cbconst.incid)
        # we do construction and fitting in two separate steps to make sure
        # that construction succeeds and that the ArgumentError occurs in fitting.
        mcbconst = GeneralizedLinearMixedModel(
            first(gfms[:cbpp]), cbconst, Binomial(); weights=float(cbpp.hsz)
        )
        @test mcbconst isa GeneralizedLinearMixedModel
        @test_throws ArgumentError(
            "The response is constant and thus model fitting has failed"
        ) fit!(mcbconst; progress=false)
    end

    @testset "empty fixed effects" begin
        # https://github.com/JuliaStats/MixedModels.jl/issues/658
        # reference values for θ from
        # glmer(cbind(incidence, size - incidence) ~ 0 + (1 | herd), cbpp, binomial)
        # with nAGQ = 1 and nAGQ = 7
        f0 = @formula((incid / hsz) ~ 0 + (1 | herd))
        wts = float(cbpp.hsz)
        gm0 = fit(MixedModel, f0, cbpp, Binomial(); weights=wts, progress=false)
        @test isempty(gm0.β)
        @test size(vcov(gm0)) == (0, 0)
        @test isempty(stderror(gm0))
        @test only(gm0.θ) ≈ 2.246605 rtol = 1.0e-4
        @test size(only(ranef(gm0))) == (1, 15)
        @test length(predict(gm0, cbpp)) == nrow(cbpp)

        gm0fast = fit(
            MixedModel, f0, cbpp, Binomial(); weights=wts, fast=true, progress=false
        )
        @test gm0fast.θ ≈ gm0.θ rtol = 1.0e-4
        @test deviance(gm0fast) ≈ deviance(gm0) rtol = 1.0e-6

        gm0agq = fit(
            MixedModel, f0, cbpp, Binomial(); weights=wts, nAGQ=7, progress=false
        )
        @test only(gm0agq.θ) ≈ 2.255003 rtol = 1.0e-4

        saturated = sum(logpdf.(Binomial.(cbpp.hsz, cbpp.incid ./ cbpp.hsz), cbpp.incid))
        for gm in (gm0, gm0fast, gm0agq)
            @test loglikelihood(gm) ≈ saturated - deviance(gm) / 2
        end
    end
end

@testset "fixed-effects properties and confint (fast = $fast)" for fast in (true, false)
    # these must come from the GLMM and not from the internal LMM, see #954
    cbpp = dataset(:cbpp)
    gm = fit(
        MixedModel,
        first(gfms[:cbpp]),
        cbpp,
        Binomial();
        weights=float(cbpp.hsz),
        fast,
        progress=false,
    )
    contra = dataset(:contra)
    rankdef = (;
        contra.use, contra.age, age2=2 .* contra.age, contra.urban, contra.dist
    )
    gmrd = @suppress fit(
        MixedModel,
        @formula(use ~ 1 + age + age2 + urban + (1 | dist)),
        rankdef,
        Bernoulli();
        fast,
        progress=false,
    )
    @test rank(gmrd) == 3

    @testset "$label" for (label, m) in (("full rank", gm), ("rank deficient", gmrd))
        # the standard errors of the LMM differ, so the comparisons below are informative
        @test !isapprox(stderror(m), stderror(m.LMM); rtol=0.01, nans=true)

        @test isequal(m.stderror, stderror(m))
        @test isequal(m.vcov, vcov(m))
        @test isequal(m.corr, vcov(m; corr=true))
        @test isequal(m.pvalues, coeftable(m).cols[4])
        @test isequal(collect(m.βs), coef(m))
        @test collect(keys(m.βs)) == Symbol.(coefnames(m))
        @test isequal(m.betas, m.βs)
        @test isequal(m.sigmas, m.σs)
        @test isequal(m.sigmarhos, m.σρs)
        @test [:βs, :betas, :sigmas, :sigmarhos, :stderror, :pvalues] ⊆ propertynames(m)

        level = 0.9
        z = quantile(Normal(), (1 + level) / 2)
        ci = confint(m; level)
        @test collect(ci.coef) == coefnames(m)
        @test collect(ci.lower) ≈ coef(m) .- z .* stderror(m) nans = true
        @test collect(ci.upper) ≈ coef(m) .+ z .* stderror(m) nans = true
    end
end

@testset "verbagg" begin
    gm3 = fit(
        MixedModel, only(gfms[:verbagg]), dataset(:verbagg), Bernoulli(); progress=false
    )
    @test deviance(gm3) ≈ 8151.40 rtol = 1e-5
    @test fitted(gm3) == predict(gm3)
    # these two values are not well defined at the optimum
    @test isapprox(sum(x -> sum(abs2, x), gm3.u), 273.29646346940785, rtol=1e-3)
    @test sum(gm3.resp.devresid) ≈ 7156.550941446312 rtol = 1e-4

    @testset "condVar with crossed terms" begin
        # reference values from lme4, as for cbpp
        cvsubj, cvitem = condVar(gm3)
        @test size(cvsubj) == (1, 1, 316)
        @test size(cvitem) == (1, 1, 24)
        @test [first(t.levels) for t in gm3.reterms] == ["S001", "S1DoCurse"]
        @test first(cvsubj) ≈ 0.1942175 rtol = 1.0e-3
        @test first(cvitem) ≈ 0.0214458 rtol = 1.0e-3
        @test keys(condVartables(gm3)) == (:subj, :item)
    end

    # the optimizer ends with a negative diagonal element of λ for item, which must be
    # rectified in the reported θ and not only in λ
    @testset "θ is rectified (fast = $fast)" for fast in (true, false)
        f = @formula(r2 ~ 1 + anger + gender + btype + situ + (1 | subj) +
                          (1 + gender | item))
        gm = fit(MixedModel, f, dataset(:verbagg), Bernoulli(); fast, progress=false)
        @test all(gm.θ .≥ lowerbd(gm))
        @test gm.θ == gm.LMM.θ
        @test gm.optsum.final[(end - length(gm.θ) + 1):end] == gm.θ
    end
end

@testset "grouseticks" begin
    center(v::AbstractVector) = v .- (sum(v) / length(v))
    grouseticks = DataFrame(dataset(:grouseticks))
    grouseticks.ch = center(grouseticks.height)
    gm4 = fit(
        MixedModel,
        only(gfms[:grouseticks]),
        grouseticks,
        Poisson();
        fast=true,
        progress=false,
    )
    @test isapprox(deviance(gm4), 851.4046, atol=0.001)
    # these two values are not well defined at the optimum
    #@test isapprox(sum(x -> sum(abs2, x), gm4.u), 196.8695297987013, atol=0.1)
    #@test isapprox(sum(gm4.resp.devresid), 220.92685781326136, atol=0.1)
    @test !dispersion_parameter(gm4)
    @test dispersion(gm4, false) == 1
    @test dispersion(gm4, true) == 1
    @test sdest(gm4) === missing
    @test varest(gm4) === missing
    @test gm4.σ === missing
    gm4slow = fit(
        MixedModel,
        only(gfms[:grouseticks]),
        grouseticks,
        Poisson();
        fast=false,
        progress=false,
    )
    # this tolerance isn't great, but then again the optimum isn't well defined
    # @test gm4.θ ≈ gm4slow.θ rtol=0.05
    # @test gm4.β[2:end] ≈ gm4slow.β[2:end] atol=0.1
    @test isapprox(deviance(gm4), deviance(gm4slow); rtol=0.1)
end

# @testset "goldstein" begin # from a 2020-04-22 msg by Ben Goldstein to R-SIG-Mixed-Models
#     goldstein = (
#         group=PooledArray(repeat(string.('A':'J'); outer=10)),
#         y=[
#             83, 3, 8, 78, 901, 21, 4, 1, 1, 39,
#             82, 3, 2, 82, 874, 18, 5, 1, 3, 50,
#             87, 7, 3, 67, 914, 18, 0, 1, 1, 38,
#             86, 13, 5, 65, 913, 13, 2, 0, 0, 48,
#             90, 5, 5, 71, 886, 19, 3, 0, 2, 32,
#             96, 1, 1, 87, 860, 21, 3, 0, 1, 54,
#             83, 2, 4, 70, 874, 19, 5, 0, 4, 36,
#             100, 11, 3, 71, 950, 21, 6, 0, 1, 40,
#             89, 5, 5, 73, 859, 29, 3, 0, 2, 38,
#             78, 13, 6, 100, 852, 24, 5, 0, 1, 39,
#         ],
#     )
#     gform = @formula(y ~ 1 + (1 | group))
#     m1 = GeneralizedLinearMixedModel(gform, goldstein, Poisson())
#     @test !isfitted(m1)
#     fit!(m1; progress=false)
#     @test isfitted(m1)
#     @test deviance(m1) ≈ 191.25588670286234 rtol = 1.e-5
#     @test only(m1.β) ≈ 4.191646454847604 atol = 1.e-5
#     @test only(m1.θ) ≈ 2.1169067020826726 atol = 1.e-5
#     m11 = fit(MixedModel, gform, goldstein, Poisson(); nAGQ=11, progress=false)
#     @test deviance(m11) ≈ 191.20306323744958 rtol = 1.e-5
#     @test only(m11.β) ≈ 4.191646454847604 atol = 1.e-5
#     @test only(m11.θ) ≈ 2.1169067020826726 atol = 1.e-5
# end

@testset "dispersion" begin
    form = @formula(reaction ~ 1 + days + (1 + days | subj))
    dat = dataset(:sleepstudy)

    @test_logs (:warn, r"dispersion parameter") GeneralizedLinearMixedModel(
        form, dat, Gamma()
    )
    @test_logs (:warn, r"dispersion parameter") GeneralizedLinearMixedModel(
        form, dat, InverseGaussian()
    )
    @test_logs (:warn, r"dispersion parameter") GeneralizedLinearMixedModel(
        form, dat, Normal(), SqrtLink()
    )

    @testset "non-finite objective values are treated as failed evaluations" begin
        # BOBYQA scales its initial step per coordinate, so with a step equal to the
        # starting value (NLopt's default), its first probe along β₀ is β₀ = 0, where the
        # working weights of the SqrtLink vanish and the objective is NaN. Passed through,
        # the NaN poisoned the quadratic model and the fit stalled at a deviance of
        # 94121.05 after 32 evaluations.
        gm = @test_logs (:warn, r"dispersion parameter") match_mode = :any GeneralizedLinearMixedModel(
            form, dat, Normal(), SqrtLink()
        )
        gm.optsum.initial_step = vcat(abs.(gm.β), ones(length(gm.θ)))
        fit!(gm; optimizer=:LN_BOBYQA, progress=false)
        fitlog = gm.optsum.fitlog
        @test all(isfinite, fitlog.objective)
        # the guard was exercised, and the replaced values are flagged as such
        @test :nonfinite in fitlog.status
        @test all(==(gm.optsum.finitial), fitlog.objective[fitlog.status .== :nonfinite])
        @test deviance(gm) ≈ 94075.004 rtol = 1.0e-6
    end

    # notes for future tests when GLMM with dispersion works
    # @test dispersion_parameter(gm)
    # @test dispersion(gm, false) == val
    # @test dispersion(gm, true) == val
    # @test sdest(gm) == dispersion(gm, false) == gm.σ
    # @test varest(gm) == dispersion(gm, true)

end

@testset "mmec" begin
    # Data on "Malignant melanoma in the European community" from the mlmRev package for R
    # The offset of log.(expected) is to examine the ratio of observed to expected, based on population
    mmec = dataset(:mmec)
    mmform = @formula(deaths ~ 1 + uvb + (1 | region))
    gm5 = fit(
        MixedModel,
        mmform,
        mmec,
        Poisson();
        offset=log.(mmec.expected),
        nAGQ=11,
        progress=false,
    )
    @test isapprox(deviance(gm5), 655.2533533016059, atol=5.e-3)
    @test isapprox(first(gm5.θ), 0.4121684550775567, atol=1.e-3)
    @test isapprox(first(gm5.β), -0.13860166843315044, atol=1.e-3)
    @test isapprox(last(gm5.β), -0.034414458364713504, atol=1.e-3)
end

# see #961
@testset "amalgamate = false with two scalar terms" begin
    contra = dataset(:contra)
    form = @formula(use ~ 1 + age + (1 | dist) + (0 + age | dist))
    gm = fit(MixedModel, form, contra, Bernoulli(); fast=true, progress=false)
    gmsep = fit(
        MixedModel, form, contra, Bernoulli(); amalgamate=false, fast=true, progress=false
    )
    @test length(gmsep.reterms) == 2
    @test objective(gmsep) ≈ objective(gm)
    @test gmsep.θ ≈ gm.θ rtol = 1e-2
    @test gmsep.β ≈ gm.β rtol = 1e-3

    # the off-diagonal block is updated when the weights change
    lm = LinearMixedModel(
        @formula(reaction ~ 1 + days + (1 | subj) + (0 + days | subj)),
        dataset(:sleepstudy);
        amalgamate=false,
        wts=ones(180),
    )
    @test lm.A[2] isa Diagonal
    wts = range(1, 2; length=180)
    MixedModels.reweight!(lm, wts)
    a, b = lm.reterms
    @test lm.A[2] ≈ Diagonal([sum((wts .* a.z' .* b.z')[a.refs .== i]) for i in 1:18])

    # the product for different grouping factors is not diagonal
    re = MixedModel(@formula(yield ~ 1 + (1 | batch)), dataset(:dyestuff)).reterms[1]
    other = deepcopy(re)
    reverse!(other.refs)
    @test_throws ArgumentError mul!(Diagonal(zeros(6)), re', other)
    @test_throws DimensionMismatch mul!(copy(lm.A[2]), re', other)
end

# see #958
@testset "small θ set to zero (fast = $fast)" for fast in (true, false)
    rng = StableRNG(28)
    x = randn(rng, 400)
    g = repeat(string.('a':'t'), 20)   # no between-group variability
    y = [rand(rng, Poisson(exp(1 + 0.5 * zi))) for zi in x]
    form = @formula(y ~ 1 + x + (1 | g))
    # with extreme tolerances, θ is always set to zero, but β never is
    gm = GeneralizedLinearMixedModel(form, (; y, x, g), Poisson())
    gm.optsum.xtol_zero_abs = 10
    gm.optsum.ftol_zero_abs = 1e6
    fit!(gm; fast, progress=false)
    @test only(gm.θ) == 0
    @test all(>(0.1), gm.β)
end

@testset "GLMM saveoptsum" begin
    cbpp = dataset(:cbpp)
    gm_original = GeneralizedLinearMixedModel(
        first(gfms[:cbpp]), cbpp, Binomial(); weights=cbpp.hsz
    )
    gm_restored = GeneralizedLinearMixedModel(
        first(gfms[:cbpp]), cbpp, Binomial(); weights=cbpp.hsz
    )
    fit!(gm_original; progress=false, nAGQ=1)

    io = IOBuffer()

    saveoptsum(seekstart(io), gm_original)
    restoreoptsum!(gm_restored, seekstart(io))
    @test gm_original.optsum == gm_restored.optsum
    @test deviance(gm_original) ≈ deviance(gm_restored)

    refit!(gm_original; progress=false, nAGQ=3)
    saveoptsum(seekstart(io), gm_original)
    restoreoptsum!(gm_restored, seekstart(io))
    @test gm_original.optsum == gm_restored.optsum
    @test deviance(gm_original) ≈ deviance(gm_restored)

    refit!(gm_original; progress=false, fast=true)
    saveoptsum(seekstart(io), gm_original)
    restoreoptsum!(gm_restored, seekstart(io))
    @test gm_original.optsum == gm_restored.optsum
    @test deviance(gm_original) ≈ deviance(gm_restored)

    # `fast` is inferred for files saved before it was stored
    for fast in (true, false)
        refit!(gm_original; progress=false, fast)
        io = IOBuffer()
        saveoptsum(io, gm_original)
        dict = JSON.parse(String(take!(io)))
        delete!(dict, "fast")
        gm_restored.optsum.fast = !fast
        restoreoptsum!(gm_restored, IOBuffer(JSON.json(dict)))
        @test gm_restored.optsum.fast == fast
    end
end

@testset "Bad initial value" begin
    rng = StableRNG(0)
    df = allcombinations(DataFrame,
        "subject" => 1:10,
        "session" => 1:6,
        "serialpos" => 1:12)
    # Large counts give large working weights, which together with a covariate on a large
    # scale make the diagonal blocks of Λ'Z'WZΛ + I at the default θ so large that the
    # Schur complement for the nested slopes is lost to cancellation.
    df[!, :x] = 1e5 .* df.serialpos
    df[!, :count] = rand(rng, Poisson(1e5), nrow(df))

    form = @formula(count ~ 1 + (0 + x | subject) + (0 + x | subject & session))
    glmm = @test_logs((:warn, r"Evaluation at default initial parameter vector failed"),
        GeneralizedLinearMixedModel(form, df, Poisson()))
    @test all(==(1e-8), glmm.optsum.initial)
    # the fit starts from the small initial variances, also when optimizing β and θ jointly
    for fast in (true, false)
        gm = fit!(deepcopy(glmm); fast, progress=false)
        @test last(first(gm.optsum.fitlog).θ, 2) == glmm.optsum.initial
        @test isfinite(objective(gm))
    end
    # `refit!` applies the same fallback, also for a new response
    gm = fit!(deepcopy(glmm); progress=false)
    @test_logs (:warn, r"Evaluation at default initial parameter vector failed") refit!(
        gm; progress=false
    )
    @test isfinite(objective(gm))
    ynew = rand(rng, Poisson(1e5), nrow(df))
    @test_logs (:warn, r"Evaluation at default initial parameter vector failed") refit!(
        gm, ynew; progress=false
    )
    @test response(gm) == ynew
    @test isfinite(objective(gm))
    # `simulate!` leaves the check to `refit!`
    @test_logs simulate!(rng, gm)
    @test gm.optsum.feval == -1
    @test all(isone, gm.optsum.initial)
    @test_logs (:warn, r"Evaluation at default initial parameter vector failed") refit!(
        gm; progress=false
    )
    @test isfinite(objective(gm))

    # With a covariate on an even larger scale, the factorization fails even with the unit
    # weights of the LMM used to set up the GLMM, which must not stop the fallback.
    df[!, :x] = 1e8 .* df.serialpos
    df[!, :recalled] = rand(rng, [0, 1], nrow(df))
    form = @formula(recalled ~ 1 + (0 + x | subject) + (0 + x | subject & session))
    glmm = @test_logs((:warn, r"Evaluation at default initial parameter vector failed"),
        GeneralizedLinearMixedModel(form, df, Bernoulli()))
    @test all(==(1e-8), glmm.optsum.initial)
    @test isfinite(objective(fit!(glmm; progress=false)))
end

@testset "GLMM initial values" begin
    cbpp = dataset(:cbpp)
    gm0 = GeneralizedLinearMixedModel(
        first(gfms[:cbpp]), cbpp, Binomial(); weights=float(cbpp.hsz)
    )
    nθ = length(gm0.θ)
    # the LMM that `init_from_lmm` fits uses the working response and weights at u = 0,
    # not those at the conditional modes, which the constructor leaves behind
    gmu0 = deepcopy(gm0)
    foreach(u -> fill!(u, 0), gmu0.u)
    MixedModels.deviance!(gmu0)
    lm = fit!(gmu0.LMM; progress=false)
    for fast in (true, false)
        gm = fit!(deepcopy(gm0); fast, progress=false, init_from_lmm=[:θ])
        @test last(first(gm.optsum.fitlog).θ, nθ) ≈ lm.θ
        @test last(gm.optsum.initial, nθ) ≈ lm.θ
        # a user-supplied initial value for θ is used
        gm = deepcopy(gm0)
        gm.optsum.initial = fill(0.5, nθ)
        fit!(gm; fast, progress=false)
        @test last(first(gm.optsum.fitlog).θ, nθ) == fill(0.5, nθ)
    end
    gm = fit!(deepcopy(gm0); fast=false, progress=false, init_from_lmm=[:β])
    @test first(first(gm.optsum.fitlog).θ, length(lm.β)) ≈ lm.β

    # data from a 2020-04-22 message by Ben Goldstein to R-SIG-Mixed-Models, cf. #750:
    # the β of an LMM fit at the conditional modes is too small to start from
    goldstein = (;
        group=repeat(string.('A':'J'); outer=10),
        y=[
            83, 3, 8, 78, 901, 21, 4, 1, 1, 39,
            82, 3, 2, 82, 874, 18, 5, 1, 3, 50,
            87, 7, 3, 67, 914, 18, 0, 1, 1, 38,
            86, 13, 5, 65, 913, 13, 2, 0, 0, 48,
            90, 5, 5, 71, 886, 19, 3, 0, 2, 32,
            96, 1, 1, 87, 860, 21, 3, 0, 1, 54,
            83, 2, 4, 70, 874, 19, 5, 0, 4, 36,
            100, 11, 3, 71, 950, 21, 6, 0, 1, 40,
            89, 5, 5, 73, 859, 29, 3, 0, 2, 38,
            78, 13, 6, 100, 852, 24, 5, 0, 1, 39,
        ],
    )
    for init_from_lmm in ([:β], [:β, :θ])
        gm = GeneralizedLinearMixedModel(@formula(y ~ 1 + (1 | group)), goldstein, Poisson())
        βglm = only(gm.β)
        @suppress fit!(gm; progress=false, init_from_lmm)
        @test first(gm.optsum.initial) ≈ βglm rtol = 1e-4
        # there are several local optima, so only check that the fit has improved
        @test deviance(gm) < 190
    end
end

@testset "GLMM initial steps" begin
    # height is not centered, so the columns of X differ greatly in size
    (; ticks, year, height, index, brood, location) = dataset(:grouseticks)
    f = @formula(ticks ~ 1 + year + height + (1 | index) + (1 | brood) + (1 | location))
    data = (; ticks, year, height, index, brood, location)
    build(data=data) = GeneralizedLinearMixedModel(f, data, Poisson())

    m = build()
    sc = MixedModels._paramscale(m)
    initial = vcat(m.β, m.θ)
    fit!(m; progress=false)
    @test m.optsum.optimizer == :LN_NEWUOA
    @test m.optsum.returnvalue in (:SUCCESS, :FTOL_REACHED)
    # with unscaled parameters, this took almost 3000 evaluations
    @test m.optsum.feval < 1000
    # steps and parameters are recorded on the original scale
    @test m.optsum.initial_step ≈ 0.1 .* sc
    @test first(m.optsum.fitlog.θ) ≈ initial
    @test m.optsum.final == vcat(m.β, m.θ)

    # the units of a covariate do not matter
    km = build(merge(data, (; height=height ./ 1000)))
    fit!(km; progress=false)
    @test deviance(km) ≈ deviance(m) atol = 0.01
    @test km.β ./ [1, 1, 1, 1000] ≈ m.β rtol = 1e-2

    # steps set by the user are kept
    user = build()
    step = 0.5 .* sc
    user.optsum.initial_step = copy(step)
    user.optsum.maxfeval = 20
    @test_logs (:warn, r"MAXEVAL_REACHED") match_mode = :any fit!(user; progress=false)
    @test user.optsum.initial_step == step

    # θ alone is not rescaled and has NLopt's default steps
    fast = build()
    fit!(fast; fast=true, progress=false)
    @test fast.optsum.initial_step == ones(3)
end

@testset "GLMM storage keywords" begin
    # crossed scalar terms with a sparse but not very sparse A[2,1] (density ≈ 0.15)
    rng = StableRNG(1)
    n, ng, nh = 1200, 150, 50
    tbl = (; y=rand(rng, Bool, n), g=string.("g", rand(rng, 1:ng, n)),
        h=string.("h", rand(rng, 1:nh, n)))
    form = @formula(y ~ 1 + (1 | g) + (1 | h))
    gm0 = GeneralizedLinearMixedModel(form, tbl, Bernoulli())
    @test gm0.L[2] isa SparseMatrixCSC
    gm1 = GeneralizedLinearMixedModel(form, tbl, Bernoulli(); densethreshold=0.1)
    @test gm1.L[2] isa Matrix
    # the second diagonal block has nh = 50 columns and incurs fill-in
    @test gm0.L[3] isa LowerTriangular
    gm2 = GeneralizedLinearMixedModel(form, tbl, Bernoulli(); RFPthreshold=10)
    @test gm2.L[3] isa TriangularRFP
    gm3 = GeneralizedLinearMixedModel(form, tbl, Bernoulli(); sortlevels=false)
    @test gm3.LMM.reterms[2].levels == sort(unique(tbl.h))
    @test gm0.LMM.reterms[2].levels != gm3.LMM.reterms[2].levels
    # storage and level order do not change the model
    θ = [0.7, 1.3]
    dev0 = deviance(pirls!(setθ!(gm0, θ), false))
    for gm in (gm1, gm2, gm3)
        @test deviance(pirls!(setθ!(gm, θ), false)) ≈ dev0 rtol = 1e-8
    end
    gmf = fit(MixedModel, form, tbl, Bernoulli(); densethreshold=0.1, RFPthreshold=10,
        progress=false)
    @test gmf.L[2] isa Matrix
    @test gmf.L[3] isa TriangularRFP
    @test deviance(gmf) ≈ deviance(fit!(gm0; progress=false)) rtol = 1e-6
end
