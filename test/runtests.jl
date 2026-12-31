using Aqua
using ExplicitImports
using GLM
using MixedModels
# we don't actually use RegressionFormulae
# but we want to make sure we're not at odds with each other
# in our term privateering
using RegressionFormulae
using Test

import InteractiveUtils: versioninfo
import LinearAlgebra: BLAS

# there seem to be processor-specific issues and knowing this is helpful
@info sprint(versioninfo)
@info BLAS.get_config()

@testset "Aqua" begin
    # we can't check for unbound type parameters
    # because we actually need one at one point for _same_family()
    # the check for persistent tasks fails spuriously when waiting on the locks of other
    # processes that are precompiling the same packages
    Aqua.test_all(MixedModels; ambiguities=false, unbound_args=false,
        persistent_tasks=false,
        # XXX TODO: upstream this piracy
        piracies=(; treat_as_own=[GLM.wrkresp!, Base.:|]))
end

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(MixedModels) === nothing
    @test check_no_stale_explicit_imports(MixedModels) === nothing
end

include("utilities.jl")
include("misc.jl")
include("pivot.jl")
include("UniformBlockDiagonal.jl")
include("linalg.jl")
include("matrixterm.jl")
include("FactorReTerm.jl")
include("covstruct.jl")
include("grouping.jl")
include("pls.jl")
include("pirls.jl")
include("gausshermite.jl")
include("fit.jl")
include("missing.jl")
include("likelihoodratiotest.jl")
include("bootstrap.jl")
include("mime.jl")
include("optsummary.jl")
include("predict.jl")
include("sigma.jl")
include("grad.jl")
include("RFP.jl")

@testset "PRIMA" include("prima.jl")
@testset "ForwardDiff" include("forwarddiff.jl")
@testset "FiniteDiff" include("finitediff.jl")
@testset "Vcov" include("vcov.jl")
