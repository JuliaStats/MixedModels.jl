using DataFrames
using GLM
using MixedModels
using Suppressor
using Test

using MixedModels: likelihoodratiotest
using MixedModelsDatasets: dataset
using GLM: ProbitLink
using StatsModels: StatsModels, lrtest, isnested

include("modelcache.jl")

@testset "isnested" begin
    slp = dataset(:sleepstudy)

    # these tests don't actually depend on the models being fit,
    # so we just construct them

    # mismatched RE terms
    m1 = LinearMixedModel(@formula(reaction ~ 1 + days + (1 + days | subj)), slp)
    m2 = LinearMixedModel(@formula(reaction ~ 1 + days + (0 + days | subj)), slp)
    @test @suppress !isnested(m1, m2)

    # mismatched FE
    m1 = LinearMixedModel(@formula(reaction ~ 1 + days + (1 | subj)), slp)
    m2 = LinearMixedModel(@formula(reaction ~ 0 + days + (1 | subj)), slp)
    @test @suppress !isnested(m1, m2)

    # mismatched grouping vars
    kb07 = dataset(:kb07)
    m1 = LinearMixedModel(@formula(rt_trunc ~ 1 + (1 | subj)), kb07)
    m2 = LinearMixedModel(@formula(rt_trunc ~ 1 + (1 | item)), kb07)
    @test @suppress !isnested(m1, m2)

    # fixed-effects specification in REML and
    # conversion of internal ArgumentError into @error for StatsModels.isnested
    kb07 = dataset(:kb07)
    m1 = fit(
        MixedModel,
        @formula(rt_trunc ~ 1 + prec + (1 | subj)),
        kb07;
        REML=true,
        progress=false,
    )
    m2 = fit(
        MixedModel,
        @formula(rt_trunc ~ 1 + prec + (1 + prec | subj)),
        kb07;
        REML=true,
        progress=false,
    )
    @test isnested(m1, m2)
    m2 = fit(
        MixedModel,
        @formula(rt_trunc ~ 1 + (1 + prec | subj)),
        kb07;
        REML=true,
        progress=false,
    )
    @test @suppress !isnested(m1, m2)

    m1 = only(models(:dyestuff))
    m2 = fit(
        MixedModel,
        @formula(yield - 1500 ~ 0 + (1 | batch)),
        dataset(:dyestuff),
    )
    @test isnested(m2, m1)

    # see #964
    @testset "covariance structure" begin
        dat = transform(
            DataFrame(slp),
            :days => ByRow(x -> x - 4.5) => :cdays,
            :days => ByRow(x -> 2.0 * x) => :days2,
            :days => ByRow(abs2) => :dayssq,
        )
        lmm(f; kwargs...) = LinearMixedModel(f, dat; kwargs...)
        int = lmm(@formula(reaction ~ 1 + days + (1 | subj)))
        slope = lmm(@formula(reaction ~ 1 + days + (0 + days | subj)))
        corr = lmm(@formula(reaction ~ 1 + days + (1 + days | subj)))
        zc = lmm(@formula(reaction ~ 1 + days + zerocorr(1 + days | subj)))
        split = lmm(
            @formula(reaction ~ 1 + days + (1 | subj) + (0 + days | subj)); amalgamate=false
        )
        ccorr = lmm(@formula(reaction ~ 1 + days + (1 + cdays | subj)))
        czc = lmm(@formula(reaction ~ 1 + days + zerocorr(1 + cdays | subj)))
        scaledzc = lmm(@formula(reaction ~ 1 + days + zerocorr(1 + days2 | subj)))
        zc3 = lmm(@formula(reaction ~ 1 + days + zerocorr(1 + days + dayssq | subj)))
        block = lmm(
            @formula(reaction ~ 1 + days + (1 + days | subj) + (0 + dayssq | subj))
        )

        nested = [
            int => zc, slope => zc, int => split, slope => split, zc => corr,
            zc => split, split => zc, split => corr, zc => scaledzc, zc => zc3,
            # Σ is transformed for a different parameterization
            zc => ccorr, corr => ccorr, czc => corr, int => czc,
            # some, but not all correlations
            corr => block, zc3 => block,
        ]
        for (m1, m2) in nested
            @test isnested(m1, m2)
            @test isnestedcov(m1, m2)
        end
        notnested = [
            corr => zc, corr => split, corr => zc3, block => zc3,
            # zero correlation depends on the origin of the covariate
            zc => czc, slope => czc, corr => czc,
            split => int, split => slope,
        ]
        for (m1, m2) in notnested
            @test @suppress !isnested(m1, m2)
            @test @suppress !isnestedcov(m1, m2)
        end

        # rank-deficient random effects
        kb07 = dataset(:kb07)
        fd = LinearMixedModel(
            @formula(rt_trunc ~ 1 + zerocorr(1 + fulldummy(spkr) | subj)), kb07
        )
        @test @test_logs isnested(fd, fd)
        fdwarning = (:warn, r"model matrix of the outer model is rank deficient")
        int = LinearMixedModel(@formula(rt_trunc ~ 1 + (1 | subj)), kb07)
        @test @test_logs fdwarning isnested(int, fd)
        # fd cannot represent a negative covariance between the levels of spkr, but
        # positive semidefiniteness is not considered in the rank-deficient case
        corr2 = LinearMixedModel(@formula(rt_trunc ~ 1 + (1 + spkr | subj)), kb07)
        @test_broken @suppress !isnested(corr2, fd)
        @test_logs fdwarning isnested(corr2, fd)
        @test isnestedcov(int, fd)
        @test @suppress !isnestedcov(corr2, fd)

        # more parameters, but not nested
        m1 = fit!(corr; progress=false)
        m2 = lmm(
            @formula(
                reaction ~ 1 + days + dayssq + dayssq & days + zerocorr(1 + days | subj)
            )
        )
        fit!(m2; progress=false)
        @test dof(m1) < dof(m2)
        @test_throws ArgumentError @suppress lrtest(m1, m2)
        @test lrtest(fit!(zc; progress=false), m1) isa StatsModels.LRTestResult
    end

    # _isnested(x, y) should return true iff column(x) ⊆ column(y). The
    # implementation projects x onto qr(y).Q and checks that the projection
    # has no mass outside column(y). The cutoff between "in column(y)" and
    # "orthogonal complement" must be based on rank(y), not rank(x).
    @testset "_isnested partitions at second arg" begin
        # y has rank 2 in R^5, with column span = span(e_1, e_2).
        y = [1.0 0.0
            0.0 1.0
            0.0 0.0
            0.0 0.0
            0.0 0.0]

        # x = e_3 is clearly outside span(e_1, e_2)
        # so is not nested in y.
        x_outside = reshape([0.0, 0.0, 1.0, 0.0, 0.0], 5, 1)
        @test !MixedModels._isnested(x_outside, y)

        # Multi-column case where every column of x has its out-of-y mass in
        # the interior of the orthogonal complement (rows rank(y)+1 : m-rank(x)-1).
        y_big = [1.0 0.0 0.0
            0.0 1.0 0.0
            0.0 0.0 1.0
            0.0 0.0 0.0
            0.0 0.0 0.0
            0.0 0.0 0.0
            0.0 0.0 0.0
            0.0 0.0 0.0]
        x_big = zeros(8, 2)
        # non zeros occur at rows 4 and 5, but
        # y doesn't have any non zeros in those rows and so this
        # is out of the column span of y
        x_big[4, 1] = 1.0
        x_big[5, 2] = 1.0
        @test !MixedModels._isnested(x_big, y_big)

        # this is the sum of the first two basis vectors e_1, e_2 so clearly
        # within the column span
        x_inside = reshape([1.0, 1.0, 0.0, 0.0, 0.0], 5, 1)
        @test MixedModels._isnested(x_inside, y)

        # y is nested in itself
        @test MixedModels._isnested(y, y)
    end

    @testset "column of zeros" begin
        x = [1.0 0.0 0.0
            1.0 1.0 0.0
            1.0 0.0 0.0
            1.0 1.0 0.0]
        @test MixedModels._isnested(x, x)
        @test MixedModels._isnested(x[:, [1, 3]], x)
        @test !MixedModels._isnested([0.0 1.0; 0.0 0.0; 0.0 0.0; 0.0 0.0], x)

        # the interaction column is zero because one cell of the design is empty
        kb07 = filter(DataFrame(dataset(:kb07))) do row
            return row.spkr != "old" || row.prec != "maintain"
        end
        m1 = LinearMixedModel(@formula(rt_trunc ~ 1 + spkr * prec + (1 | subj)), kb07)
        m2 = LinearMixedModel(
            @formula(rt_trunc ~ 1 + spkr * prec + (1 + prec | subj)), kb07
        )
        @test any(iszero, eachcol(m1.X))
        @test isnested(m1, m2)
    end
end

@testset "likelihoodratio test" begin
    slp = DataFrame(dataset(:sleepstudy))
    slp.reaction = Float64.(slp.reaction)

    fm0 = fit(MixedModel, @formula(reaction ~ 1 + (1 + days | subj)), slp; progress=false)
    fm1 = fit(
        MixedModel, @formula(reaction ~ 1 + days + (1 + days | subj)), slp; progress=false
    )
    lm0 = lm(@formula(reaction ~ 1), slp)
    lm1 = lm(@formula(reaction ~ 1 + days), slp)

    @test isnested(lm0, fm1)
    @test !isnested(lm1, fm0)

    lrt = likelihoodratiotest(fm0, fm1)
    @test lrtest(fm0, fm1) == lrtest(lrt)

    @test (deviance(fm0), deviance(fm1)) == lrt.deviance
    @test sprint(show, lrt) ==
        "Likelihood-ratio test: 2 models fitted on 180 observations\nModel Formulae\n1: reaction ~ 1 + (1 + days | subj)\n2: reaction ~ 1 + days + (1 + days | subj)\n────────────────────────────────────────────\n     DoF  -2 logLik       χ²  χ²-dof  P(>χ²)\n────────────────────────────────────────────\n[1]    5  1775.4759                         \n[2]    6  1751.9393  23.5365       1  <1e-05\n────────────────────────────────────────────"
    @test last(lrt.pvalues) == pvalue(lrt)

    lrt = likelihoodratiotest(lm1, fm1)
    @test pvalue(lrt) ≈ 5.9e-32 atol = 1e-16

    lrt2 = likelihoodratiotest(lm1.model, fm1)
    @test first(lrt2.formulas) == "NA"
    @test lrtest(lrt2) == lrtest(lrt)

    lrt = likelihoodratiotest(lm0, fm0, fm1)
    @suppress @test_throws ArgumentError pvalue(lrt)

    # non nested FE between non-mixed and mixed
    @suppress @test_throws ArgumentError likelihoodratiotest(lm1, fm0)

    # mix of REML and ML
    fm0 = fit(
        MixedModel,
        @formula(reaction ~ 1 + (1 + days | subj)),
        slp;
        REML=true,
        progress=false,
    )
    @suppress @test_throws ArgumentError likelihoodratiotest(fm0, fm1)
    @suppress @test_throws ArgumentError likelihoodratiotest(lm0, fm0)

    # differing FE with REML
    fm1 = fit(
        MixedModel,
        @formula(reaction ~ 1 + days + (1 + days | subj)),
        slp;
        REML=true,
        progress=false,
    )

    @suppress @test_throws ArgumentError likelihoodratiotest(fm0, fm1)

    contra = dataset(:contra)
    # glm doesn't like categorical responses, so we convert it to numeric ourselves
    # TODO: upstream fix
    cc = DataFrame(dataset(:contra))
    cc.usenum = ifelse.(cc.use .== "Y", 1, 0)
    gmf = glm(@formula(usenum ~ 1 + age + urban + livch), cc, Bernoulli())
    gmf2 = glm(@formula(usenum ~ 1 + age + abs2(age) + urban + livch), cc, Bernoulli())
    gm0 = fit(
        MixedModel,
        @formula(use ~ 1 + age + urban + livch + (1 | urban & dist)),
        dataset(:contra),
        Bernoulli();
        fast=true,
        progress=false,
    )
    gm1 = fit(
        MixedModel,
        @formula(use ~ 1 + age + abs2(age) + urban + livch + (1 | urban & dist)),
        dataset(:contra),
        Bernoulli();
        fast=true,
        progress=false,
    )

    lrt = likelihoodratiotest(gmf, gm1)
    @test 2 * only(diff(collect(lrt.loglikelihood))) ≈ 95.0725 atol = 0.0001

    lrt = likelihoodratiotest(gm0, gm1)
    @test 2 * only(diff(collect(lrt.loglikelihood))) ≈ 38.0713 atol = 0.0001

    # mismatched nAGQ
    gm0agq, gm1agq = map((gm0, gm1)) do gm
        return refit!(deepcopy(gm); nAGQ=7, progress=false)
    end
    @suppress @test !isnested(gm0, gm1agq)
    @suppress @test !isnested(gm0agq, gm1)
    @suppress @test_throws ArgumentError likelihoodratiotest(gm0, gm1agq)
    @suppress @test_throws ArgumentError likelihoodratiotest(gm0agq, gm1)
    # the same nAGQ for all mixed models is fine, also in comparisons with a GLM
    @test isnested(gm0agq, gm1agq)
    lrt = likelihoodratiotest(gmf, gm0agq, gm1agq)
    @test collect(lrt.loglikelihood) ≈ loglikelihood.([gmf, gm0agq, gm1agq])

    # mismatched links
    gm_probit = fit(
        MixedModel,
        @formula(use ~ 1 + age + urban + livch + (1 | urban & dist)),
        dataset(:contra),
        Bernoulli(),
        ProbitLink();
        fast=true,
        progress=false,
    )
    @suppress @test_throws ArgumentError likelihoodratiotest(gmf, gm_probit)
    @suppress @test_throws ArgumentError likelihoodratiotest(gm0, gm_probit)

    # mismatched families
    gm_poisson = fit(
        MixedModel,
        @formula(use ~ 1 + age + urban + livch + (1 | urban & dist)),
        dataset(:contra),
        Poisson();
        fast=true,
        progress=false,
    )
    @suppress @test_throws ArgumentError likelihoodratiotest(gmf, gm_poisson)
    @suppress @test_throws ArgumentError likelihoodratiotest(gm0, gm_poisson)

    @test !MixedModels._samefamily(gm0, gm_poisson)
    # this skips the linear term so that the model matrices
    # have the same column rank
    @test !MixedModels._isnested(gmf2.mm.m[:, Not(2)], gm0.X)
end
