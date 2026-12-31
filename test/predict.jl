using DataFrames
using LinearAlgebra
using MixedModels
using Random
using Suppressor
using StableRNGs
using Statistics
using Tables
using Test

using GLM
using GLM: Link, linkfun, linkinv
using MixedModels: fname
using MixedModelsDatasets: dataset

include("modelcache.jl")

@testset "simulate[!](::AbstractVector)" begin
    @testset "LMM" begin
        slp = DataFrame(dataset(:sleepstudy))
        m = first(models(:sleepstudy))
        mc = deepcopy(m)
        fit!(simulate!(StableRNG(42), mc); progress=false)
        @test simulate(StableRNG(42), m) ≈ mc.y
        y = similar(mc.y)
        @test simulate!(StableRNG(42), y, m) ≈ mc.y
        @test y ≈ mc.y

        @test simulate(StableRNG(42), m, slp) ≈ y
        slptop = first(slp, 90)
        @test simulate(StableRNG(42), m, slptop) ≈
            simulate(StableRNG(42), m, slptop; β=m.β, θ=m.θ, σ=m.σ)

        # test of methods using default RNG
        rng = deepcopy(Random.GLOBAL_RNG)
        @test length(simulate(m, slptop)) == nrow(slptop)
        @test length(simulate!(y, m, slptop)) == nrow(slptop)
    end

    @testset "GLMM" begin
        contra = DataFrame(dataset(:contra))
        m = fit(MixedModel, first(gfms[:contra]), contra, Bernoulli(); fast=true,
            contrasts=Dict(:urban => EffectsCoding()), progress=false)
        mc = deepcopy(m)
        fit!(simulate!(StableRNG(42), mc); progress=false)
        @test simulate(StableRNG(42), m) ≈ mc.y
        y = similar(mc.y)
        @test simulate!(StableRNG(42), y, m) ≈ mc.y
        @test y ≈ mc.y
        @test length(simulate!(StableRNG(42), y, m, contra)) == length(mc.y)
        # y is resized if necessary
        @test length(simulate!(StableRNG(42), y, m, first(contra, 500))) == 500
    end

    # see #972
    @testset "rank-deficient newdata" begin
        slp = columntable(dataset(:sleepstudy))
        slp = merge(slp, (; days2=2 .* slp.days, y=repeat([0.0, 1.0], 90)))
        ones180 = ones(180)
        dat(; days=slp.days, days2=slp.days2) = merge(slp, (; days, days2))
        full = LinearMixedModel(@formula(reaction ~ 1 + days + (1 | subj)), slp)
        fit!(full; progress=false)
        deficient = @suppress fit(
            MixedModel, @formula(reaction ~ 1 + days + days2 + (1 | subj)), slp;
            progress=false,
        )
        newdays = (;
            constant=dat(; days=2 .* ones180, days2=4 .* ones180),
            nodays=dat(; days=0 .* ones180),
            nodays2=dat(; days2=0 .* ones180),
            fullrank=dat(; days2=abs2.(slp.days)),
            original=slp,
        )
        @testset "$name" for (name, new) in pairs(newdays), m in (full, deficient)
            β = coef(m)
            X = hcat(ones180, new.days, new.days2)[:, eachindex(β)]
            # no variability between subjects and almost no noise
            ysim(; kwargs...) = @suppress simulate(
                StableRNG(1), m, new; σ=1e-9, θ=[0.0], kwargs...
            )
            @test ysim() ≈ X * β
            @test ysim(; β) ≈ X * β
            @test ysim(; β=fixef(m)) ≈ X * β
            # consistent with predict
            newsubj = merge(new, (; subj=string.("new", new.subj)))
            @test ysim() ≈ @suppress predict(m, newsubj; new_re_levels=:population)
        end
        @test_throws ArgumentError simulate(StableRNG(1), full, slp; β=ones(3))

        for f in (@formula(y ~ 1 + days + (1 | subj)),
            @formula(y ~ 1 + days + days2 + (1 | subj)))
            gm = @suppress GeneralizedLinearMixedModel(f, slp, Poisson())
            piv = MixedModels.pivot(gm)
            # huge means so that the relative noise is small, only days or days2 is estimable
            slope = length(piv) == 2 ? 3.0 : 1.5
            βgm = [5.0, slope]
            new = newdays.constant
            y = @suppress simulate(StableRNG(1), gm, new; β=βgm, θ=[0.0])
            @test log(mean(y)) ≈ 11 rtol = 1e-2
        end
    end

    @testset "Binomial GLMM" begin
        cbpp = DataFrame(dataset(:cbpp))
        m = fit(MixedModel, @formula((incid / hsz) ~ 1 + period + (1 | herd)), cbpp,
            Binomial(); weights=cbpp.hsz, fast=true, progress=false)
        # with the same data and weights, it's the same as simulating from the model
        @test simulate(StableRNG(42), m, cbpp; weights=cbpp.hsz) ≈ simulate(StableRNG(42), m)
        # the weights are the number of trials
        trials = repeat([2, 5]; outer=28)
        y = simulate(StableRNG(42), m, cbpp; weights=trials)
        @test all(in(0:0.5:1), y[1:2:end])
        @test all(isinteger, round.(5 .* y[2:2:end]; digits=8))
        # and the new data may have a different size
        top = first(cbpp, 20)
        @test length(simulate!(StableRNG(42), zeros(20), m, top; weights=top.hsz)) == 20
        @test_throws ArgumentError simulate(StableRNG(42), m, cbpp)
        @test_throws ArgumentError simulate!(zeros(56), m, cbpp)
    end

    @testset "GLMM with precision weights" begin
        slp = DataFrame(dataset(:sleepstudy))
        wts = repeat([1.0, 100.0]; outer=90)
        m = fit(MixedModel, @formula(reaction ~ 1 + days + (1 | subj)), slp,
            Gamma(), LogLink(); weights=wts, weighttype=:precision, progress=false)
        @test simulate(StableRNG(42), m, slp; weights=wts) ≈ simulate(StableRNG(42), m)
        @test !(simulate(StableRNG(42), m, slp) ≈ simulate(StableRNG(42), m))
    end

    @testset "GLMM with offset" begin
        rng = StableRNG(42)
        g = repeat(string.('A':'T'); inner=20)
        offset = repeat(log.([1, 10, 50, 100]); inner=100)
        y = float.(rand.(Ref(rng), Poisson.(exp.(offset))))
        m = fit(
            MixedModel, @formula(y ~ 1 + (1 | g)), (; y, g), Poisson(); offset,
            progress=false,
        )
        ysim = simulate(StableRNG(42), m)
        @test ysim == simulate!(StableRNG(42), deepcopy(m)).resp.y
        @test ysim == simulate!(StableRNG(42), similar(y), m)
        @test sum(ysim) ≈ sum(y) rtol = 0.1
    end

    # see #957
    @testset "simulating a response does not modify the model" begin
        slp = dataset(:sleepstudy)
        contra = dataset(:contra)
        lmm = fit(
            MixedModel, @formula(reaction ~ 1 + days + (1 + days | subj)), slp;
            progress=false,
        )
        glmm(fast) = fit(
            MixedModel, first(gfms[:contra]), contra, Bernoulli(); fast, progress=false
        )
        for (m, dat) in ((lmm, slp), (glmm(true), contra), (glmm(false), contra))
            θ, β, ŷ, obj = copy(m.θ), copy(m.β), fitted(m), objective(m)
            λ = deepcopy(m.λ)
            y = copy(response(m))
            newθ = 2 .* θ .+ 0.1
            newβ = β .+ 0.1
            ysim = simulate(StableRNG(1), m; β=newβ, θ=newθ)
            # the values are used for the simulation
            @test ysim != simulate(StableRNG(1), m)
            @test ysim ==
                simulate!(StableRNG(1), similar(ysim), m; β=newβ, θ=newθ)
            simulate(StableRNG(1), m, dat; β=newβ, θ=newθ)
            @test_throws DimensionMismatch simulate(StableRNG(1), m; θ=vcat(newθ, 1.0))
            @test m.θ == θ
            @test m.λ == λ
            @test m.β == β
            @test response(m) == y
            @test fitted(m) == ŷ
            @test objective(m) == obj

            # but methods that modify the response also set θ
            @test simulate!(StableRNG(1), deepcopy(m); θ=newθ).θ == newθ
        end
        # θ is restored even if simulating fails
        m = glmm(true)
        θ = copy(m.θ)
        @test_throws ArgumentError simulate(StableRNG(1), m; θ=θ .+ 1, σ=1.0)
        @test m.θ == θ
        @test only(m.λ) == [only(θ);;]
    end

    # see #956
    @testset "newdata with a different order of the random-effects terms" begin
        function crossed(nsubj, nitem)
            return DataFrame(;
                # not constant and valid for both Normal and Bernoulli
                y=repeat([0.0, 1.0], (nsubj * nitem) ÷ 2),
                x=repeat([-1.0, 1.0, 1.0, -1.0], (nsubj * nitem) ÷ 4),
                subj=repeat(string.("s", 1:nsubj); inner=nitem),
                item=repeat(string.("i", 1:nitem); outer=nsubj),
            )
        end
        function sdmeans(y, g)
            return std([mean(view(y, g .== lev)) for lev in unique(g)])
        end
        old = crossed(60, 20)
        new = crossed(20, 60)

        # large variability between subjects, none between items
        f = @formula(y ~ 1 + (1 | subj) + (1 | item))
        lmm = LinearMixedModel(f, old)
        glmm = GeneralizedLinearMixedModel(f, old, Bernoulli())
        @test fnames(lmm) == (:subj, :item)
        @test fnames(LinearMixedModel(f, new)) == (:item, :subj)
        θ = [10.0, 0.0]
        y = simulate(StableRNG(3), lmm, new; β=[0.0], σ=1.0, θ)
        @test sdmeans(y, new.subj) > 5
        @test sdmeans(y, new.item) < 1
        y = simulate(StableRNG(3), glmm, new; β=[0.0], θ)
        @test sdmeans(y, new.subj) > 0.3
        @test sdmeans(y, new.item) < 0.2
        # θ defaults to the value in the model
        MixedModels.setθ!(lmm, θ)
        @test simulate(StableRNG(3), lmm, new; β=[0.0], σ=1.0) ==
            simulate(StableRNG(3), lmm, new; β=[0.0], σ=1.0, θ)
        for m in (lmm, glmm), badθ in ([1.0], ones(3))
            @test_throws DimensionMismatch simulate(StableRNG(3), m, new; θ=badθ)
        end

        # blocks of different sizes, with and without amalgamation
        @testset "$(f.rhs), amalgamate=$amalgamate" for f in (
                @formula(y ~ 1 + x + (1 + x | subj) + (1 | item)),
                @formula(y ~ 1 + x + zerocorr(1 + x | subj) + (1 | item)),
                @formula(y ~ 1 + x + (1 | subj) + (0 + x | subj) + (1 | item)),
            ),
            amalgamate in (true, false)

            m = LinearMixedModel(f, old; amalgamate)
            mnew = LinearMixedModel(f, crossed(20, 80); amalgamate)
            @test fnames(m) != fnames(mnew)
            θ = collect(1.0:length(m.θ))
            MixedModels.setθ!(m, θ)
            MixedModels.setθ!(mnew, MixedModels._permuteθ(θ, m, mnew))
            blocks(m) = Dict((fname(rt), rt.cnames) => rt.λ for rt in m.reterms)
            @test blocks(mnew) == blocks(m)
        end
    end

    @testset "newdata with zerocorr" begin
        slp = DataFrame(dataset(:sleepstudy))
        f = @formula(reaction ~ 1 + days + zerocorr(1 + days | subj))
        m = fit(MixedModel, f, slp; progress=false)
        @test simulate(StableRNG(42), m, slp) ≈ simulate(StableRNG(42), m)
        @test length(simulate(StableRNG(42), m, first(slp, 90))) == 90

        # split terms are fit as a single term unless amalgamate=false
        f = @formula(reaction ~ 1 + days + (1 | subj) + (0 + days | subj))
        for amalgamate in (true, false)
            m = fit(MixedModel, f, slp; amalgamate, progress=false)
            @test simulate(StableRNG(42), m, slp) ≈ simulate(StableRNG(42), m)
        end

        contra = DataFrame(dataset(:contra))
        f = @formula(use ~ 1 + age + zerocorr(1 + age | dist))
        gm = GeneralizedLinearMixedModel(f, contra, Bernoulli())
        θ = [0.5, 0.05]
        @test simulate(StableRNG(42), gm, contra; θ) == simulate(StableRNG(42), gm; θ)
    end
end

@testset "predict" begin
    @testset "single obs" begin
        kb07 = DataFrame(dataset(:kb07))
        m = models(:kb07)[1]
        only(predict(m, kb07[1:1, :])) ≈ first(fitted(m))
    end

    slp = DataFrame(dataset(:sleepstudy))
    slp2 = transform(slp, :subj => ByRow(x -> (x == "S308" ? "NEW" : x)) => :subj)
    slpm = allowmissing(slp, :reaction)
    @testset "LMM" for m in models(:sleepstudy)[[begin, end]]
        # these currently use approximate equality
        # because of floating point, but realistically
        # this should be exactly equal in most cases
        @test predict(m) ≈ fitted(m)

        @test predict(m, slp; new_re_levels=:error) ≈ fitted(m)
        @test predict(m, slp; new_re_levels=:population) ≈ fitted(m)
        @test predict(m, slp; new_re_levels=:missing) ≈ fitted(m)

        @test_throws ArgumentError predict(m, slp2; new_re_levels=:error)
        ymissing = predict(m, slp2; new_re_levels=:missing)
        @test count(ismissing, ymissing) == 10
        @test ymissing[11:end] ≈ fitted(m)[11:end]
        ypop = predict(m, slp2; new_re_levels=:population)
        @test ypop[1:10] ≈ view(m.X, 1:10, :) * m.β
        @test ypop[11:end] ≈ fitted(m)[11:end]

        @test_throws ArgumentError predict(m, slp[:, Not(:reaction)])
        copyto!(slpm.reaction, slp.reaction)
        slpm[1, :reaction] = missing
        @test_throws ArgumentError predict(m, slpm)
        fill!(slpm.reaction, missing)
        @test_throws ArgumentError predict(m, slpm)
    end

    @testset "rank deficiency" begin
        @testset "in original fit" begin
            refvals = predict(first(models(:sleepstudy)), slp)

            slprd = transform(slp, :days => ByRow(x -> 2x) => :days2)
            m = @suppress fit(
                MixedModel,
                @formula(reaction ~ 1 + days + days2 + (1 | subj)),
                slprd;
                progress=false,
            )
            # predict assumes that X is the correct length and stored pivoted
            # so these first two tests will fail if we change that storage detail
            @test size(m.X) == (180, 3)
            @test all(2 .* view(m.X, :, m.feterm.piv[2]) .== view(m.X, :, m.feterm.piv[3]))
            @test @suppress predict(m, slprd) == refvals

            slprd0 = transform(slp, :days => zero => :days0)
            m = @suppress fit(
                MixedModel,
                @formula(reaction ~ 1 + days0 + days + (1 | subj)),
                slprd0;
                progress=false,
            )
            @test @suppress predict(m, slprd0) == refvals
            # change the formula order slightly so that the original ordering and hence the
            # permutation vector for pivoting isn't identical
            m = @suppress fit(
                MixedModel,
                @formula(reaction ~ 1 + days + days0 + (1 | subj)),
                slprd0;
                progress=false,
            )
            @test @suppress predict(m, slprd0) == refvals
        end

        @testset "in newdata" begin
            mref = first(models(:sleepstudy))
            # remove days
            refvals = fitted(mref) .- view(mref.X, :, 2) * mref.β[2]
            slp0 = transform(slp, :days => zero => :days)
            vals = @suppress predict(mref, slp0)
            @test all(refvals .≈ vals)
        end

        @testset "in both" begin
            # now what happens when old and new are rank deficient
            mref = first(models(:sleepstudy))
            # remove days
            refvals = fitted(mref) .- view(mref.X, :, 2) * mref.β[2]
            # days gets pivoted out
            slprd = transform(slp, :days => ByRow(x -> 2x) => :days2)
            m = @suppress fit(
                MixedModel,
                @formula(reaction ~ 1 + days + days2 + (1 | subj)),
                slprd;
                progress=false,
            )
            # days2 gets pivoted out
            slp0 = transform(slp, :days => zero => :days2)
            vals = @suppress predict(m, slp0)
            # but in the original fit, days gets pivoted out, so its coef is zero
            # and now we have a column of zeros for days2
            # leaving us with only the intercept
            # this is consistent behavior
            @test all(refvals .≈ vals)

            slp1 = transform(slp, :days => ByRow(one) => :days2)
            vals = @suppress predict(m, slp1)
            refvals = fitted(mref) .- view(mref.X, :, 2) * mref.β[2] .+ last(fixef(m))
            @test all(refvals .≈ vals)
        end

        @testset "non-involutive pivot" begin
            # 3 FE columns (no intercept) where col 1 is the dependent column.
            # a = 0.01*(b + c), so norm(a) << norm(b), norm(c).
            # QR selects b and c as independent; statsrank sorts their indices → piv = [2, 3, 1].
            # [2,3,1] is a 3-cycle: NOT an involution (piv[piv] = [3,1,2] ≠ invperm(piv)[piv] = [1,2,3]).
            rng = StableRNG(42)
            n = 20
            b_data = randn(rng, n)
            c_data = randn(rng, n)
            a_data = 0.01 .* b_data .+ 0.01 .* c_data
            grp = string.(repeat(1:4, div(n, 4)))
            y_data = 1.5 .* b_data .+ 2.5 .* c_data .+ randn(rng, n) .* 0.5
            df_nonpiv = DataFrame(; y=y_data, a=a_data, b=b_data, c=c_data, grp)
            m_nonpiv = @suppress fit(
                MixedModel,
                @formula(y ~ 0 + a + b + c + (1 | grp)),
                df_nonpiv;
                progress=false,
            )
            @test m_nonpiv.feterm.rank == 2
            @test m_nonpiv.feterm.piv == [2, 3, 1]
            @test @suppress(predict(m_nonpiv, df_nonpiv)) ≈ fitted(m_nonpiv)
        end
    end

    @testset "custom β" begin
        m = first(models(:sleepstudy))
        pred_default = predict(m, slp)

        @test predict(m, slp; β=coef(m)) ≈ pred_default
        @test predict(m, slp; β=fixef(m)) ≈ pred_default

        Δ = zeros(length(coef(m)))
        Δ[2] = 1.5
        pred_custom = predict(m, slp; β=coef(m) .+ Δ)
        @test pred_custom ≈ pred_default .+ view(m.X, :, 2) .* 1.5

        @test_throws ArgumentError predict(m, slp; β=ones(length(coef(m)) + 1))

        # rank-deficient: an arbitrary value in the redundant column's entry
        # must be ignored, regardless of the value used
        slprd = transform(slp, :days => ByRow(x -> 2x) => :days2)
        mrd = @suppress fit(
            MixedModel,
            @formula(reaction ~ 1 + days + days2 + (1 | subj)),
            slprd;
            progress=false,
        )
        predrd_default = @suppress predict(mrd, slprd)
        redundant_idx = last(mrd.feterm.piv)
        βrd = copy(coef(mrd))
        @test βrd[redundant_idx] == -0.0
        βrd[redundant_idx] = 12345.6
        @test @suppress(predict(mrd, slprd; β=βrd)) ≈ predrd_default
        @test predict(mrd, slprd; β=fixef(mrd)) ≈ predrd_default
    end

    @testset "transformed response" begin
        slp1 = subset(slp, :days => ByRow(>(0)))
        # this model probably doesn't make much sense, but it has two
        # variables on the left hand side in a FunctionTerm
        m = @suppress fit(MixedModel, @formula(reaction / days ~ 1 + (1 | subj)), slp1)
        # make sure that we're getting the transformation
        @test response(m) ≈ slp1.reaction ./ slp1.days
        @test_throws ArgumentError predict(m, slp[:, Not(:reaction)])
        # these currently use approximate equality
        # because of floating point, but realistically
        # this should be exactly equal in most cases
        @test predict(m) ≈ fitted(m)
        @test predict(m, slp1) ≈ fitted(m)

        m = @suppress fit(
            MixedModel, @formula(log10(reaction) ~ 1 + days + (1 | subj)), slp1
        )
        # make sure that we're getting the transformation
        @test response(m) ≈ log10.(slp1.reaction)
        @test_throws ArgumentError predict(m, slp[:, Not(:reaction)])
        # these currently use approximate equality
        # because of floating point, but realistically
        # this should be exactly equal in most cases
        @test predict(m) ≈ fitted(m)
        @test predict(m, slp1) ≈ fitted(m)
    end

    # see #960
    @testset "grouping factor in more than one term" begin
        dat = transform(
            slp,
            :days => ByRow(abs2) => :days2,
            :subj => (x -> repeat(string.('a':'f'); inner=30)) => :h,
        )
        newlevel = transform(dat, :subj => ByRow(x -> x == "S308" ? "NEW" : x) => :subj)
        isnew = newlevel.subj .== "NEW"
        @testset "$(f.rhs), amalgamate=$amalgamate" for f in (
                @formula(reaction ~ 1 + days + (1 | subj) + (0 + days | subj)),
                # terms of different sizes are sorted when constructing the model
                @formula(reaction ~ 1 + days + (1 | subj) + (0 + days + days2 | subj)),
                @formula(reaction ~ 1 + days + (0 + days | subj) + (1 | h) + (1 | subj)),
                @formula(reaction ~ 1 + days + (1 | subj & h) + (0 + days | subj & h)),
            ),
            amalgamate in (true, false)

            m = LinearMixedModel(f, dat; amalgamate)
            # the estimates do not matter here
            m.optsum.maxfeval = 20
            @suppress fit!(m; progress=false)
            for new_re_levels in (:error, :population, :missing)
                @test predict(m, dat; new_re_levels) ≈ fitted(m)
            end
            # a subset of the data, in a different order
            rows = 150:-1:20
            @test predict(m, dat[rows, :]; new_re_levels=:population) ≈ fitted(m)[rows]

            @test_throws ArgumentError predict(m, newlevel; new_re_levels=:error)
            ŷ = predict(m, newlevel; new_re_levels=:missing)
            @test ismissing.(ŷ) == isnew
            @test ŷ[.!isnew] ≈ fitted(m)[.!isnew]
        end

        f = @formula(use ~ 1 + age + (1 | dist) + (0 + age | dist))
        contra = dataset(:contra)
        gm = fit(MixedModel, f, contra, Bernoulli(); fast=true, progress=false)
        @test predict(gm, contra) ≈ fitted(gm)
    end

    @testset "GLMM" begin
        contra = dataset(:contra)
        contranew = transform(
            DataFrame(contra), :dist => ByRow(x -> x == "D01" ? "NEW" : x) => :dist
        )
        isnew = contranew.dist .== "NEW"
        for fast in [true, false]
            gm0 = fit(
                MixedModel, first(gfms[:contra]), contra, Bernoulli(); fast, progress=false
            )

            @test_throws ArgumentError predict(gm0, contra; type=:doh)

            # we can skip a lot of testing if the broad strokes work because
            # internally this is punted off to the same machinery as LMM
            @test predict(gm0) ≈ fitted(gm0)
            @test predict(gm0; type=:response) ≈ fitted(gm0)
            @test predict(gm0; type=:linpred) ≈ GLM.linkfun.(Ref(Link(gm0)), fitted(gm0))
            @test predict(gm0, contra; type=:linpred) ≈ gm0.resp.eta
            @test predict(gm0, contra; type=:response) ≈ gm0.resp.mu
            for (type, vals) in (:linpred => gm0.resp.eta, :response => gm0.resp.mu)
                ymissing = predict(gm0, contranew; type, new_re_levels=:missing)
                @test ismissing.(ymissing) == isnew
                @test collect(skipmissing(ymissing)) ≈ vals[.!isnew]
            end
            # the conditional modes must be those used in the linear predictor
            @test ranef(gm0) == gm0.b
            @test ranef(gm0; uscale=true) == gm0.u
        end
    end

    @testset "GLMM transformed response" begin
        # https://github.com/JuliaStats/MixedModels.jl/issues/571
        cbpp = dataset(:cbpp)
        for fast in [true, false]
            gm = fit(
                MixedModel,
                @formula((incid / hsz) ~ 1 + period + (1 | herd)),
                cbpp,
                Binomial();
                weights=float(cbpp.hsz),
                fast,
                progress=false,
            )
            @test response(gm) ≈ cbpp.incid ./ cbpp.hsz
            @test predict(gm, cbpp; type=:response) ≈ fitted(gm)
            @test predict(gm, cbpp; type=:linpred) ≈ gm.resp.eta
        end
    end
end
