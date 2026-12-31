using Arrow
using DataFrames
using LinearAlgebra
using MixedModels
using Random
using Statistics
using StableRNGs
using Statistics
using Suppressor
using Tables
using Test

using MixedModels: MixedModelBootstrap
using MixedModelsDatasets: dataset

include("modelcache.jl")

function quickboot(m, n=2)
    return parametricbootstrap(MersenneTwister(42), n, m;
        progress=false,
        optsum_overrides=(; ftol_rel=1e-8))
end

@testset "simulate!(::MixedModel)" begin
    @testset "LMM" begin
        ds = dataset(:dyestuff)
        fm = only(models(:dyestuff))
        # # just in case the fit was modified in a previous test
        # refit!(fm, vec(float.(ds.yield)))
        resp₀ = copy(response(fm))
        # type conversion of ints to floats
        simulate!(StableRNG(1234321), fm; β=[1], σ=1)
        refit!(fm, resp₀; progress=false)
        refit!(simulate!(StableRNG(1234321), fm); progress=false)
        @test deviance(fm) ≈ 322.6582 atol = 0.001
        refit!(fm, float(ds.yield); progress=false)
        # Global/implicit RNG method
        Random.seed!(1234321)
        refit!(simulate!(fm); progress=false)
        # just make sure this worked, don't check fit
        # (because the RNG can change between Julia versions)
        @test response(fm) ≠ resp₀
        simulate!(fm; θ=fm.θ)
        @test_throws DimensionMismatch refit!(fm, zeros(29); progress=false)
        # restore the original state
        refit!(fm, vec(float.(ds.yield)); progress=false)

        @testset "zerocorr" begin
            fmzc = models(:sleepstudy)[2]
            @test length(simulate(fmzc)) == length(response(fmzc))
        end
    end
    @testset "weighted LMM" begin
        sleepstudy = Tables.columntable(dataset(:sleepstudy))
        wts = repeat([1.0, 100.0]; outer=90)
        fm = fit(MixedModel, @formula(reaction ~ 1 + days + (1 | subj)), sleepstudy;
            weights=wts, progress=false)
        Xβ = fm.X * fm.β
        # residual variance is σ²/w
        for kwargs in ((;), (; newdata=sleepstudy, weights=wts))
            rng = StableRNG(42)
            resid = map(1:100) do _
                haskey(kwargs, :newdata) || return simulate(rng, deepcopy(fm); θ=[0]) - Xβ
                return simulate(rng, fm, kwargs.newdata; θ=[0], kwargs.weights) - Xβ
            end
            @test std(reduce(vcat, r[1:2:end] for r in resid)) ≈ fm.σ rtol = 0.05
            @test std(reduce(vcat, r[2:2:end] for r in resid)) ≈ fm.σ / 10 rtol = 0.05
        end
        # without weights, new data have unit weights
        rng = StableRNG(42)
        resid = [simulate(rng, fm, sleepstudy; θ=[0]) - Xβ for _ in 1:100]
        @test std(reduce(vcat, resid)) ≈ fm.σ rtol = 0.05

        # the bootstrap recovers the parameters. With the weights ignored in
        # simulation, the estimate of σ was several times too large
        boot = parametricbootstrap(StableRNG(42), 200, fm; progress=false)
        @test mean(boot.σ) ≈ fm.σ rtol = 0.05
        @test mean(boot.tbl.σ1) ≈ only(fm.θ) * fm.σ rtol = 0.1
        for (i, se) in enumerate(fm.stderror)
            @test std(getproperty(boot.tbl, Symbol(:β, i))) ≈ se rtol = 0.2
        end
    end

    @testset "Poisson" begin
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
        )  # fails in pirls! with fast=false
        gm4sim = refit!(simulate!(StableRNG(42), deepcopy(gm4)); progress=false)
        @test isapprox(gm4.β, gm4sim.β; atol=2 * norm(stderror(gm4))) # is the simulation within a 95%-ish confidence region?
    end

    @testset "Binomial" begin
        cbpp = dataset(:cbpp)
        gm2 = fit(
            MixedModel,
            first(gfms[:cbpp]),
            cbpp,
            Binomial();
            weights=float(cbpp.hsz),
            progress=false,
        )
        gm2sim = refit!(simulate!(StableRNG(42), deepcopy(gm2)); fast=true, progress=false)
        @test isapprox(gm2.β, gm2sim.β; atol=norm(stderror(gm2)))
    end
    @testset "_rand with dispersion" begin
        # the parameterisations have to reproduce the variance function GLM.jl
        # uses for each family, with ϕ = σ²
        μ, σ = 3.0, 0.5
        ϕ = abs2(σ)
        @test var(MixedModels._rand_dist(Normal(), μ, σ)) ≈ ϕ
        @test var(MixedModels._rand_dist(Gamma(), μ, σ)) ≈ ϕ * μ^2
        @test var(MixedModels._rand_dist(InverseGaussian(), μ, σ)) ≈ ϕ * μ^3
        for d in (Normal(), Gamma(), InverseGaussian())
            @test mean(MixedModels._rand_dist(d, μ, σ)) ≈ μ
            @test MixedModels._rand(StableRNG(42), d, μ, σ) isa Float64
        end
        # families without a dispersion parameter still take the location alone
        @test MixedModels._rand_dist(Poisson(), μ, missing) == Poisson(μ)
    end

    @testset "weights only matter for the binomial" begin
        # other families used to have the simulated response divided by the weights
        sleepstudy = Tables.columntable(dataset(:sleepstudy))
        form = @formula(reaction ~ 1 + days + (1 | subj))
        wts = fill(4.0, length(sleepstudy.reaction))
        for (d, l) in ((Gamma(), LogLink()), (Normal(), SqrtLink()), (Poisson(), LogLink()))
            y = round.(sleepstudy.reaction)
            gm = fit(MixedModel, form, (; sleepstudy..., reaction=y), d, l;
                weights=wts, fast=true, progress=false)
            @test mean(simulate(StableRNG(42), gm)) ≈ mean(y) rtol = 0.1
        end
        @test MixedModels._rand(StableRNG(42), Binomial(), 0.5, missing, 4) in 0:0.25:1
    end

    @testset "dispersion families" begin
        # #206: these used to throw
        # ArgumentError("Families with a dispersion parameter not yet supported")
        form = @formula(reaction ~ 1 + days + (1 + days | subj))
        sleepstudy = dataset(:sleepstudy)
        for (D, L) in ((Gamma(), LogLink()), (Normal(), SqrtLink()))
            gm = fit(MixedModel, form, sleepstudy, D, L; progress=false)
            gmsim = refit!(simulate!(StableRNG(42), deepcopy(gm)); progress=false)
            @test gmsim.β ≈ gm.β atol = 2 * norm(stderror(gm))
            @test gmsim.σ ≈ gm.σ rtol = 0.25
        end

        # refitting simulated data uses the same estimator of ϕ as the original fit
        for fast in (true, false)
            gm = fit(
                MixedModel, @formula(reaction ~ 1 + days + (1 | subj)), sleepstudy,
                Gamma(), LogLink(); fast, progress=false)
            gmsim = simulate!(StableRNG(42), deepcopy(gm))
            gmfit = refit!(deepcopy(gmsim); progress=false)
            @test isnothing(gmfit.ϕ[]) == isnothing(gm.ϕ[]) == fast
            @test length(gmfit.optsum.final) == length(gm.optsum.final)
            # an explicit `fast` still wins
            @test isnothing(refit!(deepcopy(gmsim); fast=!fast, progress=false).ϕ[]) != fast
            boot = parametricbootstrap(StableRNG(42), 2, gm; progress=false)
            @test isequal(first(boot.fits).σ, gmfit.σ)
            # and so do the replicates after the first
            @test isequal(
                last(boot.fits).objective,
                let rng = StableRNG(42), g = deepcopy(gm)
                    for _ in 1:2
                        simulate!(rng, g; gm.β, gm.σ, gm.θ)
                        refit!(g; fast, progress=false)
                    end
                    g.objective
                end,
            )
        end

        # parametricbootstrap rides on simulate!, so it works now too.  The
        # random effects must be scaled by σ when simulating (b = σΛu): without
        # that they would be too large by 1/σ ≈ 12 here, and θ̂ would come back
        # inflated by the same factor rather than recovering the truth.
        gm = fit(MixedModel, form, sleepstudy, Gamma(), LogLink(); progress=false)
        boot = parametricbootstrap(StableRNG(1), 25, gm; progress=false)
        @test all(!ismissing, boot.tbl.σ)
        @test mean(boot.tbl.β1) ≈ gm.β[1] rtol = 0.01
        @test mean(boot.tbl.σ) ≈ gm.σ rtol = 0.15
        θs = reduce(hcat, boot.θ)
        # median rather than mean: ML estimates of the small slope component
        # pile up near the boundary and drag the mean down
        @test median(θs[1, :]) ≈ gm.θ[1] rtol = 0.2
    end
end

@testset "bootstrap" begin
    fm = only(models(:dyestuff))
    # two implicit tests
    # 1. type conversion of ints to floats
    # 2. test method for default RNG
    bsamp = parametricbootstrap(MersenneTwister(1234321), 100, fm;
        progress=false)
    @test isa(propertynames(bsamp), Vector{Symbol})
    @test length(bsamp.objective) == 100
    @test keys(first(bsamp.fits)) == (:objective, :σ, :β, :se, :θ)
    @test isa(bsamp.σs, Vector{<:NamedTuple})
    @test length(bsamp.σs) == 100
    allpars = DataFrame(bsamp.allpars)
    @test isa(allpars, DataFrame)

    @testset "optsum_overrides" begin
        bsamp2 = parametricbootstrap(MersenneTwister(1234321), 100, fm;
            progress=false,
            optsum_overrides=(; ftol_rel=1e-8))
        # for such a simple, small model setting the function value
        # tolerance has little effect until we do something extreme
        @test bsamp.objective ≈ bsamp2.objective
        bsamp2 = parametricbootstrap(MersenneTwister(1234321), 100, fm;
            progress=false,
            optsum_overrides=(; ftol_rel=1.0))
        @test !(bsamp.objective ≈ bsamp2.objective)
    end
    cov = shortestcovint(shuffle(1.0:100.0))
    # there is no unique shortest coverage interval here, but the left-most one
    # is currently returned, so we take that. If this behavior changes, then
    # we'll have to change the test
    @test first(cov) == 1.0
    @test last(cov) == 95.0
    # nonfinite values at either end are skipped, see #965
    vals = [1.0, 2.0, 3.0, 10.0, 11.0, 11.5, 12.0]
    @test shortestcovint([-Inf; vals], 0.5) == (10.0, 12.0)
    @test shortestcovint([vals; Inf], 0.5) == (10.0, 12.0)
    @test shortestcovint([-Inf; -Inf; vals; Inf], 0.4) == (10.0, 12.0)

    coefp = DataFrame(bsamp.coefpvalues)

    @test isa(coefp, DataFrame)
    @test coefp.iter == 1:100
    @test only(unique(coefp.coefname)) == Symbol("(Intercept)")
    @test propertynames(coefp) == [:iter, :coefname, :β, :se, :z, :p]

    @testset "zerocorr + Base.length + ftype" begin
        fmzc = models(:sleepstudy)[2]
        pbzc = parametricbootstrap(MersenneTwister(42), 5, fmzc, Float16;
            progress=false)
        @test length(pbzc) == 5
        @test Tables.istable(shortestcovint(pbzc))
        @test typeof(pbzc) == MixedModelBootstrap{Float16}
    end

    @testset "zerocorr + not zerocorr" begin
        form_zc_not = @formula(
            rt_trunc ~
                1 + spkr * prec * load +
                (1 + spkr + prec + load | subj) +
                zerocorr(1 + spkr + prec + load | item)
        )
        fmzcnot = fit(MixedModel, form_zc_not, dataset(:kb07); progress=false)
        pbzcnot = parametricbootstrap(MersenneTwister(42), 2, fmzcnot, Float16;
            progress=false)
    end

    @testset "vcat" begin
        sleep = quickboot(last(models(:sleepstudy)))
        zc1 = quickboot(models(:sleepstudy)[2])
        zc2 = quickboot(models(:sleepstudy)[3])

        @test_throws ArgumentError vcat(sleep, zc1)
        @test_throws ArgumentError reduce(vcat, [sleep, zc1])
        # these are the same model even if the formulae
        # are expressed differently
        @test length(vcat(zc1, zc2)) == 4
        @test length(reduce(vcat, [zc1, zc2])) == 4

        # isapprox checks the number of replicates and the structure
        zc12 = vcat(zc1, zc2)
        @test zc12 ≈ zc12
        @test !isapprox(zc12, zc1)
        @test !isapprox(zc1, zc12)
        @test !isapprox(sleep, zc1)
        scalar = quickboot(first(models(:sleepstudy)))
        @test !isapprox(scalar, sleep)
        @test !isapprox(sleep, scalar)
        # the same replicates with fewer fixed-effects coefficients
        short = MixedModelBootstrap{Float64}(
            map(f -> merge(f, (; β=NamedTuple{(first(keys(f.β)),)}(f.β))), scalar.fits),
            scalar.λ, scalar.inds, scalar.lowerbd, scalar.fcnames,
        )
        @test !isapprox(short, scalar)
        @test !isapprox(scalar, short)
    end

    @testset "properties do not modify λ" begin
        for m in models(:sleepstudy)[1:2]   # correlated or scalar, and zerocorr
            bs = quickboot(m)
            ref = deepcopy(bs)
            for s in (:σs, :allpars, :tbl)
                getproperty(bs, s)
                @test bs.λ == ref.λ
                @test bs == ref
                @test bs ≈ ref
            end
            confint(bs)
            @test bs == ref
        end
    end

    @testset "save and restore replicates" begin
        io = IOBuffer()
        m0 = first(models(:sleepstudy))
        m1 = last(models(:sleepstudy))
        pb0 = quickboot(m0)
        pb1 = quickboot(m1)
        savereplicates(io, pb1)
        @test isa(pb0.tbl, Table)
        @test isa(pb1.tbl, Table)  # create tbl here to check it doesn't modify pb1
        @test ncol(DataFrame(pb1.β)) == 3

        # wrong model
        @test_throws ArgumentError restorereplicates(seekstart(io), m0)
        # need to specify an eltype!
        @test_throws MethodError restorereplicates(seekstart(io), m1, MixedModelBootstrap)

        # make sure exact and approximate equality work
        @test pb1 == pb1
        @test pb1 == restorereplicates(seekstart(io), m1)
        @test pb1 ≈ restorereplicates(seekstart(io), m1)
        @test pb1 ≈ pb1
        @test pb1 ≈ restorereplicates(seekstart(io), m1, Float64)
        @test restorereplicates(seekstart(io), m1, Float32) ≈
            restorereplicates(seekstart(io), m1, Float32)
        # too much precision is lost
        f16 = restorereplicates(seekstart(io), m1, Float16)
        @test !isapprox(pb1, f16)
        @test isapprox(pb1, f16; atol=eps(Float16))
        @test isapprox(pb1, f16; rtol=0.0001)

        # two paths, one destination
        @test restorereplicates(seekstart(io), m1, MixedModelBootstrap{Float16}) ==
            restorereplicates(seekstart(io), m1, Float16)
        # changing eltype breaks exact equality
        @test pb1 != restorereplicates(seekstart(io), m1, Float32)

        # restoring without a model uses the metadata
        @test pb1 == restorereplicates(seekstart(io))
        @test pb1 == restorereplicates(seekstart(io), Float64)
        @test restorereplicates(seekstart(io), Float32) ==
            restorereplicates(seekstart(io), m1, Float32)
        @test restorereplicates(seekstart(io), MixedModelBootstrap{Float16}) ==
            restorereplicates(seekstart(io), m1, Float16)
        @test restorereplicates(seekstart(io), Float32) isa MixedModelBootstrap{Float32}
        # the storage type of λ survives the round trip
        io0 = IOBuffer()
        savereplicates(io0, pb0)
        @test pb0 == restorereplicates(seekstart(io0))
        @test typeof.(restorereplicates(seekstart(io0)).λ) == typeof.(pb0.λ)
        @test typeof.(restorereplicates(seekstart(io)).λ) == typeof.(pb1.λ)
        zc = quickboot(models(:sleepstudy)[2])
        iozc = IOBuffer()
        savereplicates(iozc, zc)
        @test zc == restorereplicates(seekstart(iozc))
        # files without metadata need a model
        io_old = IOBuffer()
        Arrow.write(io_old, pb1.fits)
        @test_throws ArgumentError restorereplicates(seekstart(io_old))
        @test pb1 == restorereplicates(seekstart(io_old), m1)

        # the version of MixedModels that saved the replicates is recorded
        @test savedversion(seekstart(io)) == pkgversion(MixedModels)
        @test isnothing(savedversion(seekstart(io_old)))
        # replicates saved by a newer version give a warning
        io_new = IOBuffer()
        md = Dict{String,String}(
            pairs(Arrow.getmetadata(Arrow.Table(seekstart(io))))
        )
        md["MixedModels.version"] = "999.0.0"
        Arrow.write(io_new, pb1.fits; metadata=md)
        @test savedversion(seekstart(io_new)) == v"999.0.0"
        @test pb1 == (@test_logs (:warn, r"newer version") restorereplicates(seekstart(io_new)))
        @test pb1 ==
            (@test_logs (:warn, r"newer version") restorereplicates(seekstart(io_new), m1))

        # test that we don't need the model to be fit when restoring
        @test pb1 == restorereplicates(seekstart(io), MixedModels.unfit!(deepcopy(m1)))

        @test pb1 ≈ restorereplicates(seekstart(io), m1, Float16) rtol = 1
    end

    @testset "Bernoulli simulate! and GLMM bootstrap" begin
        contra = dataset(:contra)
        # need a model with fast=false to test that we only
        # copy the optimizer constraints for θ and not β
        gm0 = fit(
            MixedModel,
            first(gfms[:contra]),
            contra,
            Bernoulli();
            fast=false,
            progress=false,
        )
        # use fast=true for the replicates to save time
        bs = parametricbootstrap(
            StableRNG(42), 100, gm0; progress=false, optsum_overrides=(; fast=true)
        )
        # the original model isn't changed by the override
        @test !gm0.optsum.fast
        # make sure we're not copying
        @test length(bs.lowerbd) == length(gm0.θ)

        # σ is missing for families without a dispersion parameter
        @test all(ismissing, bs.σ)
        @test bs == bs
        @test bs == deepcopy(bs)
        @test bs ≈ bs
        @test isapprox(bs, deepcopy(bs); atol=1e-8)
        bs2 = parametricbootstrap(StableRNG(1), 100, gm0; progress=false)
        @test bs != bs2
        @test !isapprox(bs, bs2)
        io = IOBuffer()
        savereplicates(io, bs)
        @test bs == restorereplicates(seekstart(io))
        @test bs == restorereplicates(seekstart(io), gm0)
        @test bs ≈ restorereplicates(seekstart(io), gm0, Float32) rtol = 1e-6
        bsci = confint(bs)
        waldci = confint(gm0)

        # coarse tolerances because we're not doing many bootstrap samples
        # end-1 because the bootstrap CIs include the variance component
        @test all(
            isapprox.(collect(bsci.lower)[1:(end - 1)], collect(waldci.lower); atol=0.5)
        )
        @test all(
            isapprox.(collect(bsci.upper)[1:(end - 1)], collect(waldci.upper); atol=0.5)
        )

        σbar = mean(MixedModels.tidyσs(bs)) do x
            x.σ
        end
        @test σbar ≈ 0.56 atol = 0.1
        apar = filter!(row -> row.type == "σ", DataFrame(MixedModels.allpars(bs)))
        @test !("Residual" in apar.names)
        @test mean(apar.value) ≈ σbar

        # can't specify dispersion for families without that parameter
        @test_throws ArgumentError parametricbootstrap(StableRNG(42), 100, gm0;
            σ=2, progress=false)
        @test sum(issingular(bs)) == 0
    end

    # see #961
    @testset "amalgamate = false" begin
        m = fit(
            MixedModel,
            @formula(reaction ~ 1 + days + (1 | subj) + (0 + days | subj)),
            dataset(:sleepstudy);
            amalgamate=false,
            progress=false,
        )
        bs = parametricbootstrap(StableRNG(1), 5, m; progress=false)
        nms = (:subj, Symbol("subj.2"))
        @test keys(bs.fcnames) == nms
        tidy = DataFrame(bs.σs)
        @test unique(tidy.group) == collect(nms)
        @test bs.tbl.σ1 ≈ filter(:group => ==(:subj), tidy).σ
        @test bs.tbl.σ2 ≈ filter(:group => ==(Symbol("subj.2")), tidy).σ
        @test issubset(string.(nms), skipmissing(bs.allpars.group))
        @test all(isfinite, confint(bs).lower)

        io = IOBuffer()
        savereplicates(io, bs)
        for args in ((), (m,))
            restored = restorereplicates(seekstart(io), args...)
            @test restored.fcnames == bs.fcnames
            @test DataFrame(restored.σs) == tidy
        end
    end

    # see #963
    @testset "GLMM bootstrap with zerocorr" begin
        gm = fit(
            MixedModel,
            @formula(use ~ 1 + age + urban + zerocorr(1 + urban | dist)),
            dataset(:contra),
            Bernoulli();
            fast=true,
            progress=false,
        )
        bs = parametricbootstrap(StableRNG(1), 5, gm; progress=false)
        # σ is treated as 1 for models without a dispersion parameter
        tidy = DataFrame(bs.σs)
        @test bs.tbl.σ1 ≈ filter(:column => ==(Symbol("(Intercept)")), tidy).σ
        @test bs.tbl.σ2 ≈ filter(:column => !=(Symbol("(Intercept)")), tidy).σ
        ci = confint(bs)
        @test all(isfinite, ci.lower)
        @test all(isfinite, ci.upper)
    end

    @testset "GLMM replicates keep fast = $fast" for fast in (true, false)
        # see #955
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
        npar = length(gm.optsum.final)
        @test npar == length(gm.θ) + (fast ? 0 : length(gm.β))

        gmsim = simulate!(StableRNG(42), deepcopy(gm))
        # `simulate!` leaves the model unfitted but keeps the option
        @test !isfitted(gmsim)
        @test gmsim.optsum.fast == fast
        reference = refit!(deepcopy(gmsim); fast, progress=false)
        other = refit!(deepcopy(gmsim); fast=(!fast), progress=false)
        # the comparison below is only informative if the two options differ
        @test !isapprox(objective(reference), objective(other); atol=1e-3)
        refit!(gmsim; progress=false)
        @test length(gmsim.optsum.final) == npar
        @test objective(gmsim) == objective(reference)

        bs = parametricbootstrap(StableRNG(42), 2, gm; progress=false)
        @test first(bs.objective) == objective(reference)
        bs = parametricbootstrap(
            StableRNG(42), 1, gm; progress=false, optsum_overrides=(; fast=(!fast))
        )
        @test only(bs.objective) ≈ objective(other)
    end

    @testset "Rank deficient" begin
        rng = MersenneTwister(0)
        x = rand(rng, 100)
        data = (x=x, x2=1.5 .* x, y=rand(rng, [0, 1], 100), z=repeat('A':'T', 5))
        @testset "$family" for family in [Normal(), Bernoulli()]
            model = @suppress fit(
                MixedModel, @formula(y ~ x + x2 + (1 | z)), data, family; progress=false
            )
            boot = quickboot(model, 10)

            dropped_idx = model.feterm.piv[end]
            dropped_coef = coefnames(model)[dropped_idx]
            @test all(boot.β) do nt
                # if we're the dropped coef, then we must be -0.0
                # need isequal because of -0.0
                return nt.coefname != dropped_coef || isequal(nt.β, -0.0)
            end

            yc = simulate(StableRNG(1), model; β=coef(model))
            yf = simulate(StableRNG(1), model; β=fixef(model))
            @test all(x -> isapprox(x...), zip(yc, yf))
        end

        @testset "partial crossing" begin
            id = lpad.(string.(1:40), 2, "0")
            B = ["b0", "b1", "b2"]
            C = ["c0", "c1", "c2", "c3", "c4"]
            df = DataFrame(reshape(collect(Iterators.product(B, C, id)), :), [:b, :c, :id])
            df[!, :y] .= 0
            filter!(df) do row
                b = last(row.b)
                c = last(row.c)
                return b != c
            end

            m = @suppress LinearMixedModel(@formula(y ~ 1 + b * c + (1 | id)), df)
            β = 1:rank(m)
            σ = 1
            simulate!(StableRNG(628), m; β, σ)
            fit!(m)

            boot = parametricbootstrap(StableRNG(271828), 1000, m; progress=false)
            bootci = DataFrame(shortestcovint(boot))
            filter!(:group => ismissing, bootci)
            select!(bootci, :names => disallowmissing => :coef, :lower, :upper)
            transform!(bootci, [:lower, :upper] => ByRow(middle) => :mean)

            @test all(x -> isapprox(x[1], x[2]; atol=0.1), zip(coef(m), bootci.mean))
        end
    end
end

@testset "show and summary" begin
    fmzc = models(:sleepstudy)[2]
    level = 0.68
    pb = parametricbootstrap(MersenneTwister(42), 500, fmzc; progress=false)
    pr = profile(fmzc)
    @test startswith(sprint(show, MIME("text/plain"), pr),
        "MixedModelProfile -- Table with 9 columns and 151 rows:")
    # @test startswith(sprint(show, MIME("text/plain"), pb),
    #                  "MixedModelBootstrap with 500 samples\n     parameter  min        q25       median    mean      q75       max\n  ")

    df = DataFrame(pr)
    @test nrow(df) == 151
    @test propertynames(df) == collect(propertynames(pr.tbl))

    @testset "CI method comparison" begin
        level = 0.68
        ci_boot_equaltail = confint(pb; level, method=:equaltail)
        ci_boot_shortest = confint(pb; level, method=:shortest)
        @test_throws ArgumentError confint(pb; level, method=:other)
        ci_wald = confint(fmzc; level)
        ci_prof = confint(pr; level)
        @test first(ci_boot_shortest.lower, 2) ≈ first(ci_prof.lower, 2) atol = 0.5
        @test first(ci_boot_equaltail.lower, 2) ≈ first(ci_prof.lower, 2) atol = 0.5
        @test first(ci_prof.lower, 2) ≈ first(ci_wald.lower, 2) atol = 0.1
    end
end
