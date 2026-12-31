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

using GLM: IdentityLink, Link, PowerLink, glm, glmvar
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
    @test deviance(gm0) ≈ deviance(gm1) atol = 0.01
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

    # Neither constructing nor fitting a dispersion-family model emits anything:
    # how ϕ was estimated is reported by `show` instead, so it does not repeat
    # once per replicate when `parametricbootstrap` refits in a loop.
    @test_logs GeneralizedLinearMixedModel(form, dat, Gamma())
    @test_logs fit(MixedModel, form, dat, Gamma(), LogLink(); progress=false)

    @testset "show reports how ϕ was estimated" begin
        gmfree = fit(MixedModel, form, dat, Gamma(), LogLink(); progress=false)
        gmplug = fit(MixedModel, form, dat, Gamma(), LogLink(); fast=true, progress=false)
        @test occursin("estimated jointly with β and θ", sprint(show, gmfree))
        @test occursin("Pearson moment estimator", sprint(show, gmplug))
        # families without a dispersion parameter say nothing about ϕ
        gmb = fit(MixedModel, first(gfms[:contra]), dataset(:contra), Bernoulli();
            fast=true, progress=false)
        @test !occursin("Dispersion parameter", sprint(show, gmb))
    end

    # Minimise the Laplace deviance over ϕ alone, holding β and θ (and hence the
    # conditional modes, which do not depend on ϕ) at their fitted values.  This
    # is the conditional MLE of ϕ, found by golden section on log ϕ so that no
    # family-specific score equation is needed.
    function condmle_ϕ(gm)
        uss = sum(u -> sum(abs2, u), gm.u)
        ld = logdet(gm)
        obj(ϕ) = -2 * MixedModels._loglik_data(gm.resp, ϕ) + uss / ϕ + ld
        r = (sqrt(5) - 1) / 2
        a = log(MixedModels.pwrss(gm) / nobs(gm)) - 4
        b = a + 8
        for _ in 1:300
            c, d = b - r * (b - a), a + r * (b - a)
            obj(exp(c)) < obj(exp(d)) ? (b = d) : (a = c)
        end
        return exp((a + b) / 2)
    end

    @testset "normalisation of the u penalty" begin
        # `_laplace_deviance` carries the random-effects penalty as `uss/ϕ`,
        # because θ is relative to the scale parameter (Var(b) = ϕΛΛ', so
        # u ~ N(0, ϕI)) exactly as in LinearMixedModel.  The check that pins
        # this down: for a Normal family, pwrss/n is the conditional MLE of ϕ,
        # so profiling the objective over ϕ at fixed β and θ has to return
        # pwrss/n.  With the penalty left as `uss` it misses by ~16%.
        gm = fit(MixedModel, form, dat, Normal(), SqrtLink(); progress=false)
        # the tolerance is set by how tightly PIRLS converged (`pwrss` comes
        # from the linearised problem, and only coincides with Σ(y-μ)² + uss at
        # the exact PIRLS fixed point), not by the identity itself -- which is
        # exact for any β and θ.  16% vs 1e-4 is still three orders of margin.
        @test condmle_ϕ(gm) ≈ MixedModels.pwrss(gm) / nobs(gm) rtol = 1.0e-4
    end

    @testset "Gamma + LogLink" begin
        gm = fit(MixedModel, form, dat, Gamma(), LogLink(); progress=false)
        @test dispersion_parameter(gm)
        # ϕ is a free parameter of the outer optimisation for fast=false, so the
        # parameter vector is [β; θ; log ϕ]
        @test length(gm.optsum.final) == length(gm.β) + length(gm.θ) + 1
        @test exp(last(gm.optsum.final)) ≈ dispersion(gm, true)
        # Self-consistency: deviance == -2 * loglikelihood, both at the same ϕ.
        @test deviance(gm) ≈ -2 * loglikelihood(gm) atol = 1.0e-8
        # σ accessors agree
        @test isequal(sdest(gm), gm.σ)
        @test sdest(gm) ≈ sqrt(varest(gm))
        @test varest(gm) ≈ dispersion(gm, true)
        @test sdest(gm) ≈ dispersion(gm, false)
        # Regression refs for the joint (β, θ, ϕ) optimum.
        @test deviance(gm) ≈ 1732.0017 rtol = 1.0e-4
        @test loglikelihood(gm) ≈ -866.0008 rtol = 1.0e-4
        @test gm.β ≈ [5.532039, 0.033836] rtol = 1.0e-3
        @test gm.θ ≈ [1.247843, -0.006328, 0.216549] rtol = 1.0e-2
        @test sdest(gm) ≈ 0.080848 rtol = 1.0e-3
        # ϕ̂ itself only has a loose regression lock: the joint (β, θ, ϕ) optimum
        # wanders by ~0.15% between runs -- and even between a fit and its own
        # refit! -- because β and θ do, and ϕ̂ follows them.
        @test dispersion(gm, true) ≈ 0.0065364 rtol = 1.0e-2

        # What is tight, and what actually distinguishes this estimator from the
        # fast=true one, is *conditional* on the fitted β and θ: the free
        # parameter is the conditional MLE, which for Gamma solves a digamma
        # equation rather than the moment condition pwrss/n.  Comparing within
        # a single fit sidesteps the scatter above.
        mle = condmle_ϕ(gm)
        moment = MixedModels.pwrss(gm) / nobs(gm)
        # Not tighter than this: NEWUOA's `FTOL_REACHED` fires on a single small
        # step rather than at the optimum, and the deviance is so flat in ϕ that
        # ϕ̂ is left up to ~1e-4 (relative) short of its conditional MLE,
        # depending on nothing more than a 1e-4 change in the starting log ϕ.
        @test dispersion(gm, true) ≈ mle rtol = 5.0e-4
        # ...and the moment estimator is a genuinely different answer, about
        # 0.18% away -- several times the optimizer noise above, so this gap is
        # signal, not noise.
        @test !isapprox(moment, mle; rtol=1.0e-3)
        @test moment ≈ mle rtol = 1.0e-2
    end

    @testset "Gamma + LogLink, fast=true plugs ϕ in" begin
        gm = fit(MixedModel, form, dat, Gamma(), LogLink(); fast=true, progress=false)
        # θ only: ϕ is not a free parameter here
        @test length(gm.optsum.final) == length(gm.θ)
        @test isnothing(gm.ϕ[])
        # and `dispersion` falls back to the moment estimator
        @test dispersion(gm, true) ≈ MixedModels.pwrss(gm) / nobs(gm)
        @test deviance(gm) ≈ -2 * loglikelihood(gm) atol = 1.0e-8
        @test deviance(gm) ≈ 1732.0019 rtol = 1.0e-4
        @test gm.β ≈ [5.532041, 0.033835] rtol = 1.0e-3
        @test gm.θ ≈ [1.247817, -0.006347, 0.216551] rtol = 1.0e-2
        @test sdest(gm) ≈ 0.080777 rtol = 1.0e-3

        # Away from the PIRLS fixed point -- e.g. at the trial u of a step-halving --
        # the plug-in is still the Pearson estimate at the *current* u and μ.
        # `pwrss` is not: it is re-minimized over u and β whenever the working
        # weights are installed, so it hardly moves when u does.
        pearson(m) =
            (
                sum(@. abs2(m.resp.y - m.resp.mu) /
                    glmvar(m.resp.d, m.resp.mu)) +
                sum(u -> sum(abs2, u), m.u)
            ) / nobs(m)
        for s in (0.5, 0.0)
            gm.u[1] .*= s
            MixedModels.deviance!(gm)
            @test dispersion(gm, true) ≈ pearson(gm) rtol = 1.0e-12
            @test !isapprox(
                dispersion(gm, true), MixedModels.pwrss(gm) / nobs(gm); rtol=0.1
            )
        end
    end

    @testset "Normal + SqrtLink" begin
        # With the default PIRLS tolerances the outer objective is noisy at the 1e-5
        # level, enough for NEWUOA to stop early on the flat ridge of this model
        # (deviance 1751.9259 instead of 1751.9094) after rounding-level changes
        # in the linear algebra. Even with tight PIRLS tolerances, NEWUOA can stop early
        # on that ridge with the default `ftol_abs` (deviance 1751.9349), so tighten the
        # tolerances of the optimizer as well.
        gm = GeneralizedLinearMixedModel(form, dat, Normal(), SqrtLink())
        gm.optsum.pirls_ftol_rel = 1.0e-12
        gm.optsum.pirls_ftol_abs = 1.0e-10
        gm.optsum.pirls_maxiter = 100
        gm.optsum.ftol_abs = 0.0
        gm.optsum.ftol_rel = 1.0e-15
        fit!(gm; progress=false)
        @test dispersion_parameter(gm)
        @test deviance(gm) ≈ -2 * loglikelihood(gm) atol = 1.0e-8
        @test sdest(gm) ≈ sqrt(varest(gm))
        @test deviance(gm) ≈ 1751.9094 rtol = 1.0e-4
        @test gm.β ≈ [15.880180, 0.297900] rtol = 1.0e-3
        @test sdest(gm) ≈ 25.531009 rtol = 1.0e-3
        # Normal is the case where the moment estimator *is* the conditional
        # MLE, so the free parameter has to reproduce pwrss/n.
        @test dispersion(gm, true) ≈ MixedModels.pwrss(gm) / nobs(gm) rtol = 1.0e-3
    end

    @testset "non-finite objective values are treated as failed evaluations" begin
        # BOBYQA scales its initial step per coordinate, so with a step equal to the
        # starting value (NLopt's default), its first probe along β₀ is β₀ = 0, where the
        # working weights of the SqrtLink vanish and the objective is NaN. Passed through,
        # the NaN poisoned the quadratic model and the fit stalled at a deviance of
        # 1854.74 after 40 evaluations.
        gm = GeneralizedLinearMixedModel(form, dat, Normal(), SqrtLink())
        # the last element is the step for log ϕ
        gm.optsum.initial_step = vcat(abs.(gm.β), ones(length(gm.θ) + 1))
        fit!(gm; optimizer=:LN_BOBYQA, progress=false)
        fitlog = gm.optsum.fitlog
        @test all(isfinite, fitlog.objective)
        # the guard was exercised, and the replaced values are flagged as such
        @test :nonfinite in fitlog.status
        @test all(==(gm.optsum.finitial), fitlog.objective[fitlog.status .== :nonfinite])
        @test deviance(gm) ≈ 1751.9094 rtol = 1.0e-6
    end

    @testset "ϕ fixed a priori" begin
        # mirrors `σ` for LinearMixedModel: it lives in `optsum.sigma` and means
        # "do not estimate this", so ϕ = σ² exactly and drops out of the
        # parameter vector
        free = fit(MixedModel, form, dat, Gamma(), LogLink(); progress=false)
        gm = GeneralizedLinearMixedModel(form, dat, Gamma(), LogLink(); σ=0.09)
        fit!(gm; progress=false)

        @test gm.optsum.sigma == 0.09
        @test dispersion(gm, true) == 0.09^2
        @test sdest(gm) == 0.09
        @test varest(gm) == 0.09^2
        @test isnothing(gm.ϕ[])
        # β and θ only -- no trailing log ϕ
        @test length(gm.optsum.final) == length(gm.β) + length(gm.θ)
        # a constrained fit cannot beat the one that optimises over ϕ too
        @test deviance(gm) > deviance(free)
        @test deviance(gm) ≈ -2 * loglikelihood(gm) atol = 1.0e-8
        @test occursin("fixed a priori", sprint(show, gm))

        # the regime survives a refit
        refit!(gm; progress=false)
        @test dispersion(gm, true) == 0.09^2
        @test isnothing(gm.ϕ[])

        # `fit` and `glmm` forward `σ` to the constructor
        for gmf in (fit(MixedModel, form, dat, Gamma(), LogLink(); σ=0.09, progress=false),
            glmm(form, dat, Gamma(), LogLink(); σ=0.09, progress=false))
            @test gmf.optsum.sigma == 0.09
            @test isnothing(gmf.ϕ[])
            @test deviance(gmf) ≈ deviance(gm) rtol = 1.0e-6
        end

        # fixing σ is meaningless without a dispersion parameter
        @test_throws ArgumentError GeneralizedLinearMixedModel(
            first(gfms[:contra]), dataset(:contra), Bernoulli(); σ=1.0
        )
    end

    @testset "ϕ regime survives refit! and saveoptsum" begin
        gm = fit(MixedModel, form, dat, Gamma(), LogLink(); progress=false)
        nfree = length(gm.optsum.final)
        ϕfree = dispersion(gm, true)

        io = IOBuffer()
        saveoptsum(io, gm)
        seekstart(io)
        gm2 = GeneralizedLinearMixedModel(form, dat, Gamma(), LogLink())
        restoreoptsum!(gm2, io)
        @test dispersion(gm2, true) ≈ ϕfree
        @test gm2.optsum.fmin ≈ gm.optsum.fmin

        # toggling `fast` moves between the two regimes cleanly
        refit!(gm; fast=true, progress=false)
        @test isnothing(gm.ϕ[])
        @test length(gm.optsum.final) == length(gm.θ)
        refit!(gm; fast=false, progress=false)
        @test !isnothing(gm.ϕ[])
        @test length(gm.optsum.final) == nfree
        # loose: the joint optimum moves by ~0.15% between a fit and its refit
        @test dispersion(gm, true) ≈ ϕfree rtol = 1.0e-2
    end

    @testset "restoreoptsum! rejects dispersion fits from before the objective fix" begin
        gm = fit(MixedModel, form, dat, Gamma(), LogLink(); fast=true, progress=false)
        io = IOBuffer()
        saveoptsum(io, gm)
        dict = JSON.parse(String(take!(io)))
        @test dict["MixedModels_version"] == string(pkgversion(MixedModels))

        # files saved before the fix carry no version, or (hypothetically) an older one
        cutoff = MixedModels._DISPERSION_OBJECTIVE_VERSION
        for (ver, msg) in (
            (nothing, "before v$cutoff"), ("5.11.1", "v5.11.1"), ("5.15.0", "v5.15.0")
        )
            old = copy(dict)
            if isnothing(ver)
                delete!(old, "MixedModels_version")
            else
                (old["MixedModels_version"] = ver)
            end
            gm2 = GeneralizedLinearMixedModel(form, dat, Gamma(), LogLink())
            err = try
                restoreoptsum!(gm2, IOBuffer(JSON.json(old)))
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin(msg, err.msg)
            @test occursin("refit", err.msg)
            # rejected before anything is restored
            @test gm2.optsum.feval == -1
        end

        # families without a dispersion parameter still restore from unversioned files
        gb = fit(MixedModel, first(gfms[:contra]), dataset(:contra), Bernoulli();
            fast=true, progress=false)
        saveoptsum(io, gb)
        dict = JSON.parse(String(take!(io)))
        delete!(dict, "MixedModels_version")
        gb2 = GeneralizedLinearMixedModel(
            first(gfms[:contra]), dataset(:contra), Bernoulli()
        )
        restoreoptsum!(gb2, IOBuffer(JSON.json(dict)))
        @test gb2.optsum.fmin == gb.optsum.fmin
    end

    @testset "PIRLS with a negative objective" begin
        # Rescaling a Gamma response by c makes the densities exceed 1 and hence
        # the objective (which contains -2 loglik) negative.  For LogLink the
        # rescaling is absorbed by the intercept, so at the same θ and ϕ the
        # objective shifts by exactly 2n log(c).  PIRLS used to inflate its
        # starting bound by multiplying by 1.0001, which for a negative value
        # tightens it, and then threw on small θ where u barely moves.
        c = 1.0e-4
        scalar_re = @formula(r ~ 1 + days + (1 | subj))
        sdat = (; r=dat.reaction, days=dat.days, subj=dat.subj)
        gm1 = GeneralizedLinearMixedModel(scalar_re, sdat, Gamma(), LogLink())
        gmc = GeneralizedLinearMixedModel(scalar_re, (; sdat..., r=c .* sdat.r),
            Gamma(), LogLink())
        for θ in (0.0, 1.0e-3, 1.0)
            MixedModels.pirls!(setθ!(gm1, [θ]), true)
            MixedModels.pirls!(setθ!(gmc, [θ]), true)
            @test deviance(gmc) < 0
            @test deviance(gmc) ≈ deviance(gm1) + 2 * nobs(gm1) * log(c) rtol = 1.0e-6
        end
    end

    @testset "βθ setter: log ϕ is recognised by length" begin
        gm = fit(MixedModel, form, dat, Gamma(), LogLink(); progress=false)
        ϕ = gm.ϕ[]
        β, θ = copy(gm.β), copy(gm.θ)
        # without a trailing log ϕ: β and θ are set in full, ϕ is untouched
        gm.βθ = vcat(β, 1.1 .* θ)
        @test gm.θ == 1.1 .* θ
        @test isequal(gm.ϕ[], ϕ)
        # with one: ϕ is set too
        gm.βθ = vcat(β, θ, log(0.01))
        @test gm.θ == θ
        @test gm.ϕ[] ≈ 0.01
        @test_throws DimensionMismatch gm.βθ = vcat(β, θ, 0.0, 0.0)

        # a trailing log ϕ is an error where ϕ is not a free parameter
        gmσ = GeneralizedLinearMixedModel(form, dat, Gamma(), LogLink(); σ=0.09)
        @test_throws DimensionMismatch gmσ.βθ = vcat(β, θ, 0.0)
        gmb = GeneralizedLinearMixedModel(
            first(gfms[:contra]), dataset(:contra), Bernoulli()
        )
        @test_throws DimensionMismatch gmb.βθ = vcat(gmb.β, gmb.θ, 0.0)
    end

    @testset "simulate leaves the fitted ϕ alone" begin
        gm = fit(MixedModel, form, dat, Gamma(), LogLink(); progress=false)
        ϕ = gm.ϕ[]
        σ = gm.σ
        dev = deviance(gm)
        simulate(StableRNG(42), gm)
        @test isequal(gm.ϕ[], ϕ)
        @test gm.σ == σ
        @test deviance(gm) == dev
        @test occursin("estimated jointly with β and θ", sprint(show, gm))

        simulate!(StableRNG(42), similar(response(gm)), gm)
        @test isequal(gm.ϕ[], ϕ)
        @test gm.σ == σ
    end

    @testset "constructor no longer warns" begin
        # Issue #786 - warning removed
        @test_logs GeneralizedLinearMixedModel(form, dat, InverseGaussian())
        @test_logs GeneralizedLinearMixedModel(form, dat, Normal(), SqrtLink())
    end

    @testset "non-dispersion family unaffected" begin
        # the optimisation objective for Bernoulli is unchanged from the
        # pre-fix form `sum(devresid) + uss + logdet`.
        gm = fit(MixedModel,
            @formula(use ~ 1 + urban + livch * age + (1 | dist)),
            dataset(:contra), Bernoulli(); progress=false)
        @test !dispersion_parameter(gm)
        @test dispersion(gm) == 1
        @test sdest(gm) === missing
        @test varest(gm) === missing
        @test deviance(gm) ≈ 2403.4078 rtol = 1.0e-6
    end

    @testset "$(nameof(typeof(d))) has no dispersion parameter" for (d, f) in (
        (NegativeBinomial(2.0), μ -> NegativeBinomial(2.0, 2 / (2 + μ))),
        (Geometric(), μ -> Geometric(1 / (1 + μ))),
    )
        # GLM.dispersion_parameter is `true` for these, but their likelihood does not
        # depend on ϕ: estimating it used to send ϕ and the RE variance off to infinity
        rng = StableRNG(3)
        g = repeat(string.(1:30); inner=20)
        x = randn(rng, 600)
        η = 1 .+ 0.3 .* x .+ repeat(0.6 .* randn(rng, 30); inner=20)
        nbdat = (; x, g, y=Float64.(rand.(Ref(rng), f.(exp.(η)))))
        nbform = @formula(y ~ 1 + x + (1 | g))
        for fast in (true, false)
            gm = fit(MixedModel, nbform, nbdat, d, LogLink(); fast, progress=false)
            @test !dispersion_parameter(gm)
            @test dispersion(gm) == 1
            @test ismissing(gm.σ)
            @test isnothing(gm.ϕ[])
            @test only(gm.θ) ≈ 0.6 atol = 0.15
            @test gm.β ≈ [1, 0.3] atol = 0.3  # true values
            # comparable to the GLM
            glm0 = glm(@formula(y ~ 1 + x), nbdat, d, LogLink())
            @test dof(gm) == dof(glm0) + 1
            @test all(isinteger, simulate(StableRNG(1), gm))
        end
        @test_throws ArgumentError GeneralizedLinearMixedModel(
            nbform, nbdat, d, LogLink(); σ=1.0
        )
        @test mean(MixedModels._rand_dist(d, 3.0, missing)) ≈ 3.0
        @test var(MixedModels._rand_dist(d, 3.0, missing)) ≈ glmvar(d, 3.0)
    end

    @testset "prior weights are frequency weights" begin
        # a weight of w is the same as repeating the observation w times, under both
        # ways of estimating ϕ, so in particular the two agree about what weights mean
        wform = @formula(reaction ~ 1 + days + (1 | subj))
        wts = repeat([1.0, 2.0, 3.0]; outer=60)
        idx = reduce(vcat, fill(i, Int(w)) for (i, w) in pairs(wts))
        rep = map(col -> col[idx], Tables.columntable(dat))
        for (d, l) in ((Gamma(), LogLink()), (Normal(), SqrtLink())), fast in (true, false)
            gmw = fit(MixedModel, wform, dat, d, l; weights=wts, fast, progress=false)
            gmr = fit(MixedModel, wform, rep, d, l; fast, progress=false)
            @test deviance(gmw) ≈ deviance(gmr) rtol = 1.0e-6
            @test gmw.β ≈ gmr.β rtol = 1.0e-3
            @test abs.(gmw.θ) ≈ abs.(gmr.θ) rtol = 1.0e-2
            @test dispersion(gmw, true) ≈ dispersion(gmr, true) rtol = 1.0e-2
            @test stderror(gmw) ≈ stderror(gmr) rtol = 1.0e-2
        end
    end

    @testset "precision weights" begin
        wform = @formula(reaction ~ 1 + days + (1 | subj))
        wts = repeat([0.5, 2.0, 3.0]; outer=60)
        glmmfit(args...; kwargs...) =
            fit(MixedModel, wform, dat, args...; weighttype=:precision, progress=false,
                kwargs...)

        @testset "$(nameof(typeof(d))), fast=$fast" for (d, l) in (
                (Gamma(), LogLink()), (InverseGaussian(), LogLink()), (Normal(), SqrtLink())
            ), fast in (true, false)
            gm = glmmfit(d, l; weights=wts, fast)
            @test gm.weighttype == :precision
            @test deviance(gm) ≈ -2 * loglikelihood(gm)
            @test MixedModels._agq_deviance(gm, 1) ≈ MixedModels._laplace_deviance(gm)
            # only relative weights matter: the scale is absorbed by ϕ
            # (evaluated at matching parameters to avoid optimizer noise)
            gm4 = GeneralizedLinearMixedModel(wform, dat, d, l;
                weights=4 .* wts, weighttype=:precision)
            x = copy(gm.optsum.final)
            fast || (x[end] += log(4))
            x[fast ? 1 : 3] /= 2
            @test MixedModels.objective!(gm4, x; fast) ≈ deviance(gm) rtol = 1.0e-6
            @test gm4.β ≈ gm.β rtol = 1.0e-4
            @test dispersion(gm4, true) ≈ 4 * dispersion(gm, true) rtol = 1.0e-4
            @test stderror(gm4) ≈ stderror(gm) rtol = 1.0e-4
            # and unit weights are the same as no weights
            gm1 = glmmfit(d, l; weights=ones(180), fast)
            gm0 = fit(MixedModel, wform, dat, d, l; fast, progress=false)
            @test deviance(gm1) ≈ deviance(gm0)
            @test dispersion(gm1) ≈ dispersion(gm0) rtol = 1.0e-3
        end

        # same as the LMM: PowerLink(1) is the identity, but isn't an IdentityLink
        lmm = fit(MixedModel, wform, dat; weights=wts, progress=false)
        for fast in (true, false)
            gm = glmmfit(Normal(), PowerLink(1.0); weights=wts, fast)
            @test deviance(gm) ≈ objective(lmm) rtol = 1.0e-6
            @test gm.β ≈ lmm.β rtol = 1.0e-3
            @test abs.(gm.θ) ≈ lmm.θ rtol = 1.0e-2
            @test gm.σ ≈ lmm.σ rtol = 1.0e-2
            @test stderror(gm) ≈ stderror(lmm) rtol = 1.0e-2
        end

        # AGQ against numerical integration of the likelihood over the random effects
        gm = glmmfit(Gamma(), LogLink(); weights=wts, nAGQ=9)
        ϕ, η, refs = dispersion(gm, true), gm.X * gm.β, only(gm.reterms).refs
        sdb = sqrt(ϕ) * abs(only(gm.θ))
        grid = range(-8 * sdb, 8 * sdb; length=10_001)
        ll = sum(1:18) do s
            idx = findall(==(s), refs)
            lf = map(grid) do b
                return logpdf(Normal(0, sdb), b) + sum(idx) do i
                    return logpdf(Gamma(wts[i] / ϕ, exp(η[i] + b) * ϕ / wts[i]), gm.y[i])
                end
            end
            mx = maximum(lf)
            return mx + log(sum(x -> exp(x - mx), lf) * step(grid))
        end
        @test deviance(gm) ≈ -2 * ll rtol = 1.0e-8

        # the interpretation of the weights survives a refit
        @test refit!(deepcopy(gm); progress=false).weighttype == :precision

        # the weights scale the dispersion of the simulated response
        gm = glmmfit(Gamma(), LogLink(); weights=repeat([1.0, 100.0]; outer=90))
        μ = exp.(gm.X * gm.β)
        rng = StableRNG(42)
        ys = [simulate(rng, deepcopy(gm); θ=[0.0]) for _ in 1:50]
        for (offs, w) in ((1, 1), (2, 100))
            r = reduce(vcat, [(y ./ μ)[offs:2:end] for y in ys])
            @test mean(r) ≈ 1 rtol = 0.01
            @test var(r) ≈ dispersion(gm, true) / w rtol = 0.1
        end

        @test_throws ArgumentError glmmfit(Gamma(), LogLink(); weights=0 .* wts)
        @test_throws ArgumentError fit(
            MixedModel, wform, dat, Gamma(), LogLink(); weighttype=:analytic, progress=false
        )
        @test_throws ArgumentError glmmfit(Poisson(), LogLink(); weights=wts)
    end

    @testset "AGQ with nAGQ=1 == Laplace" begin
        # The Laplace approximation is AGQ with n=1 by construction, so
        # `_agq_deviance(m, 1)` and `_laplace_deviance(m)` must agree.
        # Tests one dispersion and one non-dispersion family.
        scalar_re = @formula(reaction ~ 1 + days + (1 | subj))

        gm_d = fit(MixedModel, scalar_re, dat, Gamma(), LogLink(); progress=false)
        @test MixedModels._agq_deviance(gm_d, 1) ≈ MixedModels._laplace_deviance(gm_d) atol =
            1.0e-9

        mmec = dataset(:mmec)
        gm_p = fit(MixedModel,
            @formula(deaths ~ 1 + uvb + (1 | region)),
            mmec, Poisson(); offset=log.(mmec.expected), progress=false)
        @test MixedModels._agq_deviance(gm_p, 1) ≈ MixedModels._laplace_deviance(gm_p) atol =
            1.0e-9
    end

    @testset "Cϕ μ-invariance" begin
        # `_agq_deviance` profiles Cϕ once at the mode, relying on the
        # identity that -2·loglik_obs - devresid/ϕ depends only on (y, w, ϕ),
        # not on μ. Smoke test by shifting β (which propagates to μ via
        # updateη!) and checking that Cϕ is unchanged.
        scalar_re = @formula(reaction ~ 1 + days + (1 | subj))
        gm = fit(MixedModel, scalar_re, dat, Gamma(), LogLink(); progress=false)
        r = gm.resp
        ϕ = MixedModels._dispersion(gm)
        nu = length(first(gm.u))
        Cϕ(rr) = -2 * MixedModels._loglik_data(rr, ϕ) - sum(rr.devresid) / ϕ + nu * log(ϕ)
        Cϕ_at_mode = Cϕ(r)

        β_orig = copy(gm.β)
        gm.β[1] += 0.1
        MixedModels.updateη!(gm)
        Cϕ_perturbed = Cϕ(r)
        @test Cϕ_perturbed ≈ Cϕ_at_mode atol = 1.0e-9

        # Restore the model state so this test doesn't leak side effects.
        copyto!(gm.β, β_orig)
        MixedModels.updateη!(gm)
    end

    @testset "Gamma + LogLink, nAGQ > 1" begin
        # Use scalar RE so AGQ is well-defined. NB: lme4 hits a singular fit
        # (θ → 0) on this configuration; our optimiser finds a non-degenerate
        # interior optimum, so no tight lme4 cross-check here.
        scalar_re = @formula(reaction ~ 1 + days + (1 | subj))
        gm = fit(MixedModel, scalar_re, dat, Gamma(), LogLink();
            nAGQ=5, progress=false)
        @test dispersion_parameter(gm)
        @test gm.optsum.nAGQ == 5

        # Regression refs (captured from this fit).
        @test deviance(gm) ≈ 1767.1545 rtol = 1.0e-4
        @test gm.β ≈ [5.533943, 0.033845] rtol = 1.0e-3
        @test only(gm.θ) ≈ 1.289160 rtol = 1.0e-2
        @test sdest(gm) ≈ 0.096642 rtol = 1.0e-3

        # The loglikelihood uses the same quadrature as the deviance, and both read
        # the fitted ϕ̂ (here the free outer parameter) through `_dispersion`.
        @test -2 * loglikelihood(gm) ≈ MixedModels._agq_deviance(gm, 5) atol = 1.0e-8
    end

    @testset "Gamma + LogLink, nAGQ > 1, fast=true plugs ϕ in" begin
        scalar_re = @formula(reaction ~ 1 + days + (1 | subj))
        gm = fit(MixedModel, scalar_re, dat, Gamma(), LogLink();
            nAGQ=5, fast=true, progress=false)
        @test gm.optsum.nAGQ == 5
        @test isnothing(gm.ϕ[])
        @test length(gm.optsum.final) == length(gm.θ)
        @test dispersion(gm, true) ≈ MixedModels._pearson_pwrss(gm) / nobs(gm)
        @test deviance(gm) ≈ MixedModels._agq_deviance(gm, 5)
        @test MixedModels._agq_deviance(gm, 1) ≈ MixedModels._laplace_deviance(gm) atol =
            1.0e-9
        @test -2 * loglikelihood(gm) ≈ MixedModels._agq_deviance(gm, 5) atol = 1.0e-8
    end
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
