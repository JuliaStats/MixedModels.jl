module MixedModels

using Arrow: Arrow
using Base: Ryu, require_one_based_indexing
using BSplineKit: BSplineKit, BSplineOrder, Natural, Derivative, SplineInterpolation
using BSplineKit: interpolate
using Compat: @compat
using DataAPI: DataAPI, levels, refpool, refarray, refvalue
using Distributions: Distributions, Bernoulli, Binomial, Chisq, Distribution, Gamma
using Distributions: InverseGaussian, Normal, Poisson, ccdf
using GLM: GLM, GeneralizedLinearModel, IdentityLink, InverseLink, LinearModel
using GLM: Link, LogLink, LogitLink, ProbitLink, SqrtLink
using GLM: canonicallink, glm, linkinv, dispersion, dispersion_parameter
using IrrationalConstants: log2π
using JSON: JSON
using LinearAlgebra: LinearAlgebra, Adjoint, BLAS, BlasFloat, ColumnNorm
using LinearAlgebra: Diagonal, Hermitian, HermOrSym, I, LAPACK, LowerTriangular
using LinearAlgebra: PosDefException, SVD, SymTridiagonal, Symmetric
using LinearAlgebra: UpperTriangular, cholesky!, cond, diag, diagind, dot, eigen, isdiag
using LinearAlgebra: inv!, ldiv!, lmul!, logdet, mul!, norm, normalize, normalize!, qr
using LinearAlgebra: rank, rdiv!, rmul!, svd, transpose!, tril!
using Markdown: Markdown
using MixedModelsDatasets: dataset
using PooledArrays: PooledArrays, PooledArray
using NLopt: NLopt
using PrecompileTools: PrecompileTools, @setup_workload, @compile_workload
using Printf: @sprintf
using ProgressMeter: ProgressMeter, Progress, finish!, next!
using Random: Random, AbstractRNG, randn!
using RectangularFullPacked: HermitianRFP, TriangularRFP
using RectangularFullPacked.LAPACK_RFP: sfrk!
using RegressionFormulae: fulldummy
using SparseArrays: SparseArrays, SparseMatrixCSC, SparseVector, dropzeros!
using SparseArrays: nnz, nonzeros, nzrange, rowvals, sparse
using StaticArrays: StaticArrays, SMatrix, SVector
using Statistics: Statistics, mean, quantile, std
using StatsAPI: StatsAPI, aic, aicc, bic, coef, coefnames, coeftable, confint
using StatsAPI: cooksdistance, deviance
using StatsAPI: dof, dof_residual, fit, fit!, fitted, informationmatrix, isfitted
using StatsAPI: islinear, leverage
using StatsAPI:
    loglikelihood, meanresponse, modelmatrix, nobs, pvalue, predict, r2, residuals
using StatsAPI: response, responsename, stderror, vcov, weights
using StatsBase: StatsBase, CoefTable, model_response, summarystats, FrequencyWeights
using StatsBase: CovarianceEstimator, SimpleCovariance
using StatsModels: StatsModels, AbstractContrasts, AbstractTerm, CategoricalTerm
using StatsModels: ConstantTerm, DummyCoding, EffectsCoding, FormulaTerm, FunctionTerm
using StatsModels: HelmertCoding, HypothesisCoding, InteractionTerm, InterceptTerm
using StatsModels: MatrixTerm, SeqDiffCoding, TableRegressionModel
using StatsModels: apply_schema, drop_term, formula, lrtest, modelcols, isnested, @formula
using Tables: Tables, columntable
using TypedTables: TypedTables, DictTable, FlexTable, Table

export @formula,
    AbstractReMat,
    Bernoulli,
    Binomial,
    BlockDescription,
    BlockedSparse,
    DummyCoding,
    EffectsCoding,
    Grouping,
    Gamma,
    GeneralizedLinearMixedModel,
    HelmertCoding,
    HypothesisCoding,
    IdentityLink,
    InverseGaussian,
    InverseLink,
    LinearMixedModel,
    LogitLink,
    LogLink,
    MixedModel,
    MixedModelBootstrap,
    MixedModelProfile,
    Normal,
    OptSummary,
    Poisson,
    ProbitLink,
    RaggedArray,
    RandomEffectsTerm,
    ReMat,
    SeqDiffCoding,
    SqrtLink,
    Table,
    UniformBlockDiagonal,
    VarCorr,
    aic,
    aicc,
    ar1,
    bic,
    coef,
    coefnames,
    coefpvalues,
    coeftable,
    columntable,
    cond,
    condVar,
    condVartables,
    confint,
    cooksdistance,
    cs,
    deviance,
    dispersion,
    dispersion_parameter,
    dof,
    dof_residual,
    fit,
    fit!,
    fitted,
    fitted!,
    fixef,
    fixefnames,
    formula,
    fulldummy,
    fnames,
    GHnorm,
    glmm,
    homar1,
    homcs,
    homtoep,
    kronhomcs,
    homdiag,
    informationmatrix,
    isfitted,
    islinear,
    isnestedcov,
    issingular,
    leverage,
    levels,
    lmm,
    logdet,
    loglikelihood,
    lowerbd,
    lrtest,
    meanresponse,
    modelmatrix,
    model_response,
    nobs,
    objective,
    objective!,
    objective_gradient!,
    parametricbootstrap,
    pirls!,
    predict,
    profile,
    profileσ,
    profilesigma,
    profilevc,
    pvalue,
    pwrss,
    ranef,
    raneftables,
    rank,
    refarray,
    refit!,
    refpool,
    refvalue,
    replicate,
    residuals,
    response,
    responsename,
    restoreoptsum!,
    rr,
    saveoptsum,
    shortestcovint,
    sdest,
    setθ!,
    settheta!,
    simulate,
    simulate!,
    sparse,
    sparseA,
    sparseL,
    std,
    stderror,
    stderror!,
    toep,
    updateL!,
    upperbd,
    varest,
    vcov,
    weights,
    zerocorr

# TODO: move this to the correct spot in list once we've decided on name
export savereplicates, restorereplicates, savedversion

@compat public dataset, rePCA, PCA, opt_params, optimizers
@compat public CovarianceStructure, Unstructured, ScaledIdentity, CompoundSymmetry
@compat public Autoregressive, Toeplitz, KroneckerHomCS

"""
    MixedModel

Abstract type for mixed models.  MixedModels.jl implements two subtypes:
`LinearMixedModel` and `GeneralizedLinearMixedModel`.  See the documentation for
each for more details.

This type is primarily used for dispatch in `fit`.  Without a distribution and
link function specified, a `LinearMixedModel` will be fit.  When a
distribution/link function is provided, a `GeneralizedLinearModel` is fit,
unless that distribution is `Normal` and the link is `IdentityLink`, in which
case the resulting GLMM would be equivalent to a `LinearMixedModel` anyway and
so the simpler, equivalent `LinearMixedModel` will be fit instead.
"""
abstract type MixedModel{T} <: StatsModels.RegressionModel end # model with fixed and random effects

include("utilities.jl")
include("blocks.jl")
include("pca.jl")
include("arraytypes.jl")
include("varcorr.jl")
include("Xymat.jl")
include("covstruct.jl")
include("remat.jl")
include("optsummary.jl")
include("schema.jl")
include("randomeffectsterm.jl")
include("linearmixedmodel.jl")
include("gausshermite.jl")
include("generalizedlinearmixedmodel.jl")
include("mixedmodel.jl")
include("likelihoodratiotest.jl")
include("linalg/pivot.jl")
include("linalg/smallblocks.jl")
include("linalg/cholUnblocked.jl")
include("linalg/rankUpdate.jl")
include("linalg/logdet.jl")
include("linalg.jl")
include("simulate.jl")
include("predict.jl")
include("bootstrap.jl")
include("blockdescription.jl")
include("grouping.jl")
include("mimeshow.jl")
include("serialization.jl")
include("gradient.jl")
include("profile/profile.jl")
include("MixedModelsNLoptExt.jl")
using .MixedModelsNLoptExt

include("derivatives.jl")

# aliases with non-unicode function names
const settheta! = setθ!
const profilesigma = profileσ

# COV_EXCL_START
@setup_workload begin
    # Putting some things in `setup` can reduce the size of the
    # precompile file and potentially make loading faster.

    # small simulated datasets, so that precompilation doesn't depend on
    # downloading or reading external data
    rng = Random.Xoshiro(42)

    # vector-valued random effects for a linear mixed model
    nsubj, ndays = 12, 10
    subj = repeat(["S$(lpad(i, 2, '0'))" for i in 1:nsubj]; inner=ndays)
    days = repeat(0.0:(ndays - 1); outer=nsubj)
    b0 = repeat(25 .* randn(rng, nsubj); inner=ndays)
    b1 = repeat(5 .* randn(rng, nsubj); inner=ndays)
    reaction = 250 .+ b0 .+ (10 .+ b1) .* days .+ 25 .* randn(rng, length(days))
    lmmdat = (; reaction, days, subj)

    # scalar random effects for an interaction grouping in a Bernoulli GLMM
    ndist, nper = 20, 30
    n = ndist * nper
    dist = repeat(["D$(lpad(i, 2, '0'))" for i in 1:ndist]; inner=nper)
    urban = rand(rng, ["N", "Y"], n)
    livch = rand(rng, ["0", "1", "2", "3+"], n)
    age = randn(rng, n)
    bdist = Dict(g => 0.5 * randn(rng) for g in unique(zip(urban, dist)))
    η = [
        -0.5 + 0.3 * a - 0.2 * abs2(a) + (u == "Y") * 0.5 + bdist[(u, d)]
        for (a, u, d) in zip(age, urban, dist)
    ]
    use = Float64.(rand(rng, n) .< inv.(1 .+ exp.(-η)))
    glmmdat = (; use, age, urban, livch, dist)

    progress = false
    io = IOBuffer()
    @compile_workload begin
        # all calls in this block will be precompiled, regardless of whether
        # they belong to your package or not (on Julia 1.8 and higher)

        # these are relatively small models and so shouldn't increase precompile times all that much
        # while still massively boosting load and TTFX times
        m = fit(MixedModel,
            @formula(reaction ~ 1 + days + (1 + days | subj)),
            lmmdat; progress)
        show(io, m)
        show(io, m.PCA.subj)
        show(io, m.rePCA)
        glmm = fit(MixedModel,
            @formula(use ~ 1 + age + abs2(age) + urban + livch + (1 | urban & dist)),
            glmmdat,
            Bernoulli();
            progress)
        show(io, glmm)
    end
end
# COV_EXCL_STOP

end # module
