using LinearAlgebra
using MixedModels
using PooledArrays
using Random
using SparseArrays
using StableRNGs
using Test

using MixedModels: _downdate!, block, rankUpdate!, BlockedSparse
using MixedModelsDatasets: dataset
using RectangularFullPacked: HermitianRFP, TriangularRFP

@testset "mul!" begin
    for (m, p, n, q, k) in (
        (10, 0.7, 5, 0.3, 15),
        (100, 0.01, 100, 0.01, 20),
        (100, 0.1, 100, 0.2, 100),
    )
        a = sprand(m, n, p)
        b = sprand(n, k, q)
        as = sparse(a')
        bs = sparse(b')
        c = zeros(m, k)
        ab = a * b
        arbt = Array(b')
        aab = Array(a) * Array(b)
        @test aab ≈ mul!(c, a, bs', true, true)
        @test aab ≈ mul!(c, a, bs')
        @test aab ≈ mul!(c, a, arbt')
        @test aab ≈ mul!(c, a, arbt')
        @test aab ≈ mul!(fill!(c, 0.0), a, arbt', true, true)
        @test maximum(abs, mul!(c, a, arbt', -1.0, true)) ≤ sqrt(eps())
        @test maximum(abs.(ab - aab)) < 100 * eps()
        @test a * bs' == ab
        @test as' * b == ab
        @test as' * bs' == ab
        f = Diagonal(rand(n))
        @test Array(a * f) == Array(a) * f
        @test Array(f * b) == f * Array(b)
    end
end

@testset "_downdate!" begin
    rng = StableRNG(42)
    A = sprand(rng, 30, 40, 0.1)
    B = sprand(rng, 20, 40, 0.1)
    # structural zeros in addition to the pattern of A * B'
    C = abs.(A) * abs.(B)' + sprand(rng, 30, 20, 0.1)
    ref = Matrix(C) - Matrix(A) * Matrix(B)'
    res = copy(C)
    @test _downdate!(res, A, B) === res
    @test res ≈ ref
    @test rowvals(res) == rowvals(C)       # storage is unchanged
    @test _downdate!(copy(C), Matrix(A), B) ≈ ref
    @test _downdate!(Matrix(C), A, B) ≈ ref
    # the generic kernel is not used, so there are no allocations
    @test iszero(@allocated _downdate!(res, A, B))

    # redundant grouping factors give Diagonal blocks
    D = Diagonal(rand(rng, 40))
    @test _downdate!(copy(A), A, D) ≈ A - A * D
    E = sparse(repeat(1:5; inner=4), 1:20, rand(rng, 20))
    F = sparse(repeat(1:5; inner=4), 1:20, rand(rng, 20))
    G = Diagonal(ones(5))
    @test _downdate!(copy(G), E, F) ≈ G - E * F'
    @test _downdate!(copy(G), Matrix(E), Matrix(F)) ≈ G - E * F'

    @test_throws ArgumentError _downdate!(spzeros(30, 20), A, B)
    @test_throws ArgumentError _downdate!(Diagonal(ones(20)), B, B)
    @test_throws DimensionMismatch _downdate!(copy(C), B, A)
    @test_throws DimensionMismatch _downdate!(copy(C), Matrix(B), A)
end

@testset "sparse fill-in blocks" begin      # issues #952 and #953
    rng = StableRNG(1)
    n = 720
    data = (; y=randn(rng, n), x=randn(rng, n),
        a=string.("a", repeat(1:180; inner=4)),   # a nested in b nested in c
        b=string.("b", repeat(1:60; inner=12)),
        c=string.("c", repeat(1:12; inner=60)))
    for form in (
        @formula(y ~ 1 + (1 | a) + (1 | b) + (1 | c)),
        @formula(y ~ 1 + (1 + x | a) + (1 | b) + (1 | c)),
        @formula(y ~ 1 + (1 | a) + (1 + x | b) + (1 | c)),
        @formula(y ~ 1 + (1 | a) + (1 | b) + (1 + x | c)),
        @formula(y ~ 1 + (1 + x | a) + (1 + x | b) + (1 | c)),
        @formula(y ~ 1 + (1 + x | a) + (1 | b) + (1 + x | c)),
        @formula(y ~ 1 + (1 | a) + (1 + x | b) + (1 + x | c)),
        @formula(y ~ 1 + (1 + x | a) + (1 + x | b) + (1 + x | c)),
        @formula(y ~ 1 + zerocorr(1 + x | a) + zerocorr(1 + x | b) + zerocorr(1 + x | c)),
    )
        m = LinearMixedModel(form, data)
        dense = LinearMixedModel(form, data; densethreshold=0.0)
        @test m.L[block(3, 2)] isa Union{SparseMatrixCSC,BlockedSparse}
        @test dense.L[block(3, 2)] isa Matrix
        θ = 0.7 .* m.optsum.initial .+ 0.1
        updateL!(setθ!(m, θ))
        updateL!(setθ!(dense, θ))
        @test objective(m) ≈ objective(dense)
        @test all(Matrix(l) ≈ Matrix(d) for (l, d) in zip(m.L, dense.L))
    end

    # a repeated grouping factor without amalgamation gives a Diagonal block
    form = @formula(y ~ 1 + (1 | a) + (1 | b) + (0 + x | b))
    m = LinearMixedModel(form, data; amalgamate=false)
    dense = LinearMixedModel(form, data; amalgamate=false, densethreshold=0.0)
    @test m.L[block(3, 2)] isa Diagonal
    @test objective(updateL!(m)) ≈ objective(updateL!(dense))
end

@testset "reweight!" begin
    rng = MersenneTwister(1234321)
    df = (
        Y=randn(rng, 400),
        A=repeat(PooledArray(["N", "Y"]); outer=200),
        G=repeat(PooledArray(string.('A':'T')); inner=2, outer=10),
        H=repeat(PooledArray(string.('a':'j')); inner=40),
    )
    m1 = fit(
        MixedModel, @formula(Y ~ 1 + A + (1 + A | G) + (1 + A | H)), df; progress=false
    )
    wm1 = fit(
        MixedModel,
        @formula(Y ~ 1 + A + (1 + A | G) + (1 + A | H)),
        df;
        weights=ones(400),
        progress=false,
    )
    @test loglikelihood(wm1) ≈ loglikelihood(m1)
    MixedModels.reweight!(wm1, ones(400))
    @test loglikelihood(refit!(wm1; progress=false)) ≈ loglikelihood(m1)
end

@testset "rankupdate!" begin
    x = [1 1; 1 1]
    # in Julia 1.6+, typeof(x) == Matrix{Int64}
    # in < 1.6, typeof(x) == Array{Int64, 2}
    err = ErrorException(
        "We haven't implemented a method for $(typeof(x)), $(typeof(x)). Please file an issue on GitHub."
    )
    @test_throws ErrorException rankUpdate!(x, x, 1, 1)
    L21 = sprand(MersenneTwister(42), 100, 1000, 0.05)
    L22L = rankUpdate!(Symmetric(zeros(100, 100), :L), L21, 1.0, 1.0)
    @test L22L ≈
        rankUpdate!(Symmetric(zeros(100, 100), :U), sparse(transpose(L21)), 1.0, 1.0)

    # The lower-triangle update has a fast path for dense `C.data`, which indexes linearly,
    # and a generic fallback.  A `SubArray` is not a `DenseMatrix`, so it takes the fallback;
    # both paths accumulate in the same order, hence the results agree exactly.
    @test rankUpdate!(Symmetric(view(zeros(100, 100), :, :), :L), L21, 1.0, 1.0) == L22L
    # β ≠ 1 scales the stored triangle first, on either path
    @test rankUpdate!(Symmetric(Matrix(L22L), :L), L21, 1.0, 2.0) ==
        rankUpdate!(Symmetric(view(Matrix(L22L), :, :), :L), L21, 1.0, 2.0)
    # Int32 row indices, as produced by `sparse(::BlockedSparse)`
    L21_32 = convert(SparseMatrixCSC{Float64,Int32}, L21)
    @test rankUpdate!(Symmetric(zeros(100, 100), :L), L21_32, 1.0, 1.0) == L22L

    # Diagonal C: columns of A may have no stored entries (sparse `mul!` drops exact zeros
    # on newer Julia versions) but not more than one
    A = sparse([1, 3], [1, 3], [2.0, 3.0], 3, 3)
    @test rankUpdate!(Hermitian(Diagonal(ones(3)), :L), A, -1.0, 1.0).data ==
        Diagonal([-3.0, 1.0, -8.0])
    @test_throws ArgumentError rankUpdate!(
        Hermitian(Diagonal(ones(3)), :L), sparse(ones(3, 3)), 1.0, 1.0
    )
end

@testset "rankUpdate! HermitianRFP" begin
    rng = MersenneTwister(1234)
    rfp(S) = Hermitian(TriangularRFP(Matrix(LowerTriangular(S)), :L), :L)

    # crossed factors ⇒ an off-diagonal L block stored as BlockedSparse
    d3 = dataset(:d3)
    m = fit!(
        LinearMixedModel(@formula(y ~ 1 + u + (1 + u | g) + (1 + u | h) + (1 + u | i)), d3);
        progress=false,
    )
    Ablk = m.L[findfirst(a -> a isa BlockedSparse, m.L)]
    @test Ablk isa BlockedSparse
    Sblk = zeros(size(Ablk, 1), size(Ablk, 1)) + I

    testcases = Any[(Ablk, Sblk)]
    # both parities of n are needed: even n packs into the tall RFP layout, odd n the wide one
    for n in (6, 7)
        # a symmetric, lower-stored base matrix and the packed HermitianRFP holding it
        S = let M = randn(rng, n, n)
            M * M' + n * I
        end
        # dense and (Int32) sparse updates
        push!(testcases, (randn(rng, n, 4), S))
        Asparse = convert(SparseMatrixCSC{Float64,Int32}, sparse(sprand(rng, n, 20, 0.3)))
        push!(testcases, (Asparse, S))
    end

    for (A, base) in testcases
        for (α, β) in ((1.0, 1.0), (-1.0, 1.0), (0.5, 2.0))
            ref = rankUpdate!(Hermitian(Matrix(base), :L), A, α, β)
            got = rankUpdate!(rfp(base), A, α, β)
            @test got isa HermitianRFP
            @test LowerTriangular(Matrix(got)) ≈ LowerTriangular(Matrix(ref))
        end
    end

    # the sparse kernel only handles lower, non-transposed storage of a matching size
    S = let M = randn(rng, 6, 6)
        M * M' + 6I
    end
    upper = Hermitian(TriangularRFP(Matrix(UpperTriangular(S)), :U), :U)
    @test_throws ArgumentError rankUpdate!(upper, sprand(rng, 6, 4, 0.5), 1.0, 1.0)
    @test_throws DimensionMismatch rankUpdate!(rfp(S), sprand(rng, 5, 4, 0.5), 1.0, 1.0)

    # rowval must be sorted within a column, since both inner loops start at indj and so
    # assume i ≥ j.  For n = 6 the packed array has 3 columns, putting row 3 in the
    # trapezoidal branch and row 4 in the triangular one; either way this must be caught.
    for rows in ([3, 1], [4, 2])
        unsorted = SparseMatrixCSC(6, 1, [1, 3], rows, ones(2))
        @test_throws AssertionError rankUpdate!(rfp(S), unsorted, 1.0, 1.0)
    end
end

#=  I don't see this testset as meaningful b/c diagonal A does not occur after amalgamation of ReMat's for the same grouping factor - D.B.
@testset "rankupdate!" begin
    @test ones(2, 2) == rankUpdate!(Hermitian(zeros(2, 2)), ones(2))
    d2 = Diagonal(fill(2., 2))
    @test Diagonal(fill(5.,2)) == rankUpdate!(Diagonal(ones(2)), d2, 1.)
    @test Diagonal(fill(-3.,2)) == rankUpdate!(Diagonal(ones(2)), d2, -1.)

    # when converting straight from diagonal to symmetric, the type is different
    @test Diagonal(fill(5.,2)) == rankUpdate!(Symmetric(Matrix(1. * I(2)), :L), d2)
    # generic method
    @test Diagonal(fill(5.,2)) == rankUpdate!(Matrix(1. * I(2)), d2)
end
=#

@testset "lmulλ!" begin
    levs(ng, tag=('S')) = string.(tag, lpad.(string.(1:ng), ndigits(ng), '0'))

    function gendata(rng::AbstractRNG, n::Integer, ng::Integer, nh::Integer)
        return (
            Y=randn(rng, n),
            X=rand(rng, n),
            G=PooledArray(rand(rng, levs(ng, 'G'), n)),
            H=PooledArray(rand(rng, levs(nh, 'H'), n)),
        )
    end
    gendata(n::Integer, ng::Integer, nh::Integer) = gendata(MersenneTwister(42), n, ng, nh)
    gendata(n::Integer, ng::Integer) = gendata(MersenneTwister(42), n, ng, ng)

    @testset "Adjoint{T,ReMat{T,1}}, BlockedSparse{T,1,2}" begin
        # this is an indirect test of lmulΛ! for a blocking structure found in
        # an example in MixedModels.jl#123
        df = gendata(10000, 500)
        f = @formula(Y ~ (1 + X | H) + (1 | G))
        m500 = fit!(LinearMixedModel(f, df); progress=false)
        # the real test here isn't in the theta comparison but in that the fit
        # completes successfully
        @test length(m500.u) == 2
    end
end

@testset "small-block kernels" begin
    rng = MersenneTwister(1234)
    for S in 1:8, m in (1, 3, 10)
        R = randn(rng, S, S)
        ld = Matrix(cholesky(Symmetric(R * R' + S * I)).L)
        ld .+= triu(randn(rng, S, S), 1)   # strict upper triangle must not be referenced
        L = LowerTriangular(ld)
        B = randn(rng, m, S)
        @test MixedModels._rmul_lowertri!(copy(B), ld) ≈ B * L
        @test MixedModels._rdiv_lowertri_adj!(copy(B), ld) ≈ B / L'
        Bt = randn(rng, S, m)
        @test MixedModels._lmul_lowertri_adj!(ld, copy(Bt)) ≈ L' * Bt
        A = R * R' + S * I
        Ac = copy(A)
        MixedModels._chol_lower_small!(Ac)
        @test LowerTriangular(Ac) ≈ cholesky(Symmetric(A)).L
        @test triu(Ac, 1) == triu(A, 1)          # strict upper triangle untouched
        x = randn(rng, S)
        C = randn(rng, S, S)
        Cs = MixedModels._syr_lower!(-1.0, x, copy(C))
        @test tril(Cs) ≈ tril(C - x * x')
        @test triu(Cs, 1) == triu(C, 1)
        f = Symmetric(randn(rng, S, S))
        fm = Matrix(f)
        @test MixedModels._scaleblock!(copy(fm), L) ≈ L' * fm * L
        dλ = Diagonal(randn(rng, S))
        @test MixedModels._scaleblock!(copy(fm), dλ) ≈ dλ' * fm * dλ
        @test MixedModels._rmulλ!(copy(B), L) ≈ B * L
        @test MixedModels._rmulλ!(copy(B), dλ) ≈ B * dλ
    end
    # not positive definite
    @test_throws PosDefException MixedModels._chol_lower_small!([1.0 2.0; 2.0 1.0])
    @test_throws PosDefException MixedModels._chol_lower_small!(-ones(1, 1))
end
