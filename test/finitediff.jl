using MixedModels, FiniteDiff, LinearAlgebra, Test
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

@testset "GLMM Hessian" begin
    contra = dataset(:contra)
    @testset "$link, fast=$fast" for link in (LogitLink(), ProbitLink()),
        fast in (true, false)

        m = GeneralizedLinearMixedModel(last(gfms[:contra]), contra, Bernoulli(), link)
        fit!(m; fast, optimizer=:LD_LBFGS, progress=false)
        β, θ, dev = copy(m.β), copy(m.θ), deviance(m)
        H = FiniteDiff.finite_difference_hessian(m; fast)
        @test issymmetric(H)
        @test isposdef(H)       # at a minimum
        # second differences of the finite-difference objective, i.e. without the
        # analytic gradient
        x = fast ? θ : vcat(β, θ)
        fdgrad(x) = FiniteDiff.finite_difference_gradient(m, x; fast)
        @test H ≈
            FiniteDiff.finite_difference_jacobian(fdgrad, x, Val(:central); relstep=1e-3) rtol =
            1e-3
        # the model is unchanged
        @test (m.β, m.θ, deviance(m)) == (β, θ, dev)
        @test_throws DimensionMismatch FiniteDiff.finite_difference_hessian(
            m, x; fast=!fast
        )
    end

    @testset "scaling and standard errors" begin
        m = GeneralizedLinearMixedModel(first(gfms[:contra]), contra, Bernoulli())
        fit!(m; optimizer=:LD_LBFGS, progress=false)
        H = FiniteDiff.finite_difference_hessian(m)
        # the objective is -2 loglikelihood, up to a constant
        se = sqrt.(diag(2 * inv(H)))[1:length(m.β)]
        # the usual standard errors condition on θ, but are not very different here
        @test se ≈ stderror(m) rtol = 0.05
    end

    @testset "nAGQ=9" begin
        cbpp = dataset(:cbpp)
        m = GeneralizedLinearMixedModel(
            only(gfms[:cbpp]), cbpp, Binomial(); weights=float.(cbpp.hsz)
        )
        fit!(m; nAGQ=9, progress=false)
        H = FiniteDiff.finite_difference_hessian(m)
        @test isposdef(H)
        fdgrad(x) = FiniteDiff.finite_difference_gradient(m, x)
        x = vcat(m.β, m.θ)
        @test H ≈
            FiniteDiff.finite_difference_jacobian(fdgrad, x, Val(:central); relstep=1e-3) rtol =
            1e-3
    end
end
