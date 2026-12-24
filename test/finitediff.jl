using MixedModels, FiniteDiff, Test
using MixedModelsDatasets: dataset
include("modelcache.jl")

fm1 = only(models(:dyestuff2))
@test FiniteDiff.finite_difference_gradient(fm1) ≈ [0.0]
@test FiniteDiff.finite_difference_hessian(fm1) ≈ [28.7686] atol = 0.0001

fm2 = last(models(:sleepstudy))
@test FiniteDiff.finite_difference_gradient(fm2) ≈ [0.0, 0.0, 0.0] atol = 0.005

# REML and zerocorr
fm3 = lmm(
    @formula(reaction ~ 1 + days + zerocorr(1 + days | subj)),
    dataset(:sleepstudy);
    REML=true,
)
@test FiniteDiff.finite_difference_gradient(fm3) ≈ [0.0, 0.0] atol = 0.005

# crossed random effects
if !Sys.iswindows()  # this doesn't meet even the very loose tolerance on windows
    fm4 = last(models(:kb07))
    g = FiniteDiff.finite_difference_gradient(fm4)
    @test g ≈ zero(g) atol = 0.5
end

@testset "GLMM gradient" begin
    # age² makes the scaling of β matter
    contra = dataset(:contra)
    m = GeneralizedLinearMixedModel(first(gfms[:contra]), contra, Bernoulli(), ProbitLink())
    fit!(m; fast=true, progress=false)
    β, θ, dev = copy(m.β), copy(m.θ), deviance(m)
    @testset "fast=$fast" for fast in (true, false)
        x = fast ? 0.8 .* θ : vcat(1.02 .* β, 0.8 .* θ)
        g = similar(x)
        objective_gradient!(g, deepcopy(m), x; fast)
        @test FiniteDiff.finite_difference_gradient(m, x; fast) ≈ g rtol = 1e-5
        @test_throws DimensionMismatch FiniteDiff.finite_difference_gradient(
            m, x; fast=!fast
        )
        # the default is the current parameter vector
        objective_gradient!(g, deepcopy(m); fast)
        @test FiniteDiff.finite_difference_gradient(m; fast) ≈ g rtol = 1e-4 atol = 1e-3
    end
    # the model is unchanged
    @test m.β == β
    @test m.θ == θ
    @test deviance(m) == dev

    # adaptive Gauss-Hermite quadrature, for which there is no analytic gradient
    cbpp = dataset(:cbpp)
    m = GeneralizedLinearMixedModel(
        only(gfms[:cbpp]), cbpp, Binomial(); weights=float.(cbpp.hsz)
    )
    fit!(m; nAGQ=9, progress=false)
    @test FiniteDiff.finite_difference_gradient(m) ≈ zeros(5) atol = 0.05
    # the optimum of the Laplace approximation is a different one
    @test maximum(abs, FiniteDiff.finite_difference_gradient(m; nAGQ=1)) > 0.05
end
