# Interface notes for defining new `AbstractReTerm` / `AbstractReMat` subtypes
# ===========================================================================
#
# There is no formally documented minimal interface for these abstract types:
# only `_sortlevels!(::AbstractReMat)` (a genuine no-op fallback in remat.jl)
# and `StatsAPI.coefnames(::AbstractReMat)` (assumes a `.cnames` field) are
# written against the abstract types. Everything else in the fit is dispatched
# on the concrete `RandomEffectsTerm` / `ReMat`, so a genuinely new subtype
# (not just a `ReMat` wrapper that forwards) must supply the whole surface
# below. The realistic path is usually to subtype and delegate to a held
# `ReMat`, overriding only the handful of methods being changed; if the goal is
# different block storage or a different λ structure, a new block type plus its
# `rmulΛ!`/`lmulΛ!`/`rankUpdate!`/`copyscaleinflate!` methods may suffice
# without a new `AbstractReMat` at all.
#
# `AbstractReTerm` (formula/term side; feeds `modelcols` -> `AbstractReMat`):
#   - StatsModels.apply_schema(t, ::MultiSchema{FullRank}, ::Type{<:MixedModel})
#   - StatsModels.modelcols(t, d::NamedTuple)  -> returns the AbstractReMat
#   - StatsModels.termvars(t), StatsModels.terms(t)
#   - StatsModels.is_matrix_term(::Type{T}) = false
#   - is_randomeffectsterm(t) (defaults to true on AbstractReTerm)
#   - Base.show
#
# `AbstractReMat` (matrix side, used throughout the fit):
#   AbstractArray basics: Base.size, Base.getindex, SparseArrays.sparse,
#     LinearAlgebra.Matrix
#   Assembly (createAL cross-products), returning block-storage types that
#   themselves support the updateL! kernels:
#     - Base.:(*)(::Adjoint{<:AbstractReMat}, ::AbstractReMat)   # Zᵢ'Zⱼ
#     - Base.:(*)(::Adjoint{<:FeMat}, ::AbstractReMat)           # X'Z
#   updateL! hot loop:
#     - copyscaleinflate!(LdH, A_jj, cj)      # Λ'AΛ + I on the diagonal block
#     - rmulΛ!(dest, cj) / lmulΛ!(cj', dest)  # per block-storage type
#     - block types must also support rankUpdate!, cholUnblocked!, mul!, rdiv!
#   θ / parameters: getθ, getθ!, setθ!, nθ, lowerbd, vsize (== S), nranef
#   Grouping metadata: fname, DataAPI.levels, DataAPI.refarray, DataAPI.refpool,
#     DataAPI.refvalue, nlevs, StatsModels.isnested
#   Weights: reweight!
#   Copying: Base.copy, LinearAlgebra.copy_oftype
#   Post-fit (ranef/simulate/VarCorr/PCA/condVar/coeftable): unscaledre!,
#     rowlengths, corrmat, σvals, σs, σρs, PCA, indmat, zerocorr!,
#     LinearAlgebra.cond, coefnames
#   Optional (has a working fallback): _sortlevels!  -- paired with the term-
#     side _syncgrouping (see below); implement both or neither.
#
# `_sortlevels!` (AbstractReMat) and `_syncgrouping` (AbstractTerm) are a pair,
# both with no-op fallbacks. `_sortlevels!` reorders a ReMat's levels and
# rebuilds its `trm` with reordered contrasts; `_syncgrouping` substitutes the
# rebuilt `trm`s back into the stored formula so `modelcols` (hence predict /
# simulate on newdata) stays consistent. A new subtype with a non-trivial
# `_sortlevels!` that rebuilds its term must also add a `_syncgrouping` method,
# or the stored formula and the fitted ReMat diverge.
abstract type AbstractReTerm <: AbstractTerm end

struct RandomEffectsTerm <: AbstractReTerm
    lhs::StatsModels.TermOrTerms
    rhs::StatsModels.TermOrTerms
end

# TODO: consider overwriting | with our own function that can be
# imported with (a la FilePathsBase.:/)
# using MixedModels: |
# to avoid conflicts with definitions in other packages...
Base.:|(a::StatsModels.TermOrTerms, b::StatsModels.TermOrTerms) = RandomEffectsTerm(a, b)

# expand (lhs | a + b) to (lhs | a) + (lhs | b)
function RandomEffectsTerm(lhs::StatsModels.TermOrTerms, rhs::NTuple{2,AbstractTerm})
    return (RandomEffectsTerm(lhs, rhs[1]), RandomEffectsTerm(lhs, rhs[2]))
end

Base.show(io::IO, t::RandomEffectsTerm) = Base.show(io, MIME("text/plain"), t)

function Base.show(io::IO, ::MIME"text/plain", t::RandomEffectsTerm)
    return print(io, "($(t.lhs) | $(t.rhs))")
end
StatsModels.is_matrix_term(::Type{RandomEffectsTerm}) = false

function StatsModels.termvars(t::RandomEffectsTerm)
    return vcat(StatsModels.termvars(t.lhs), StatsModels.termvars(t.rhs))
end

function StatsModels.terms(t::RandomEffectsTerm)
    return union(StatsModels.terms(t.lhs), StatsModels.terms(t.rhs))
end

schema(t, data, hints) = StatsModels.schema(t, data, hints)

function schema(t::AbstractReTerm, data, hints::Dict{Symbol})
    sch = schema(t.lhs, data, hints)
    vars = StatsModels.termvars.(t.rhs)
    # in the event that someone has x|x, then the Grouping()
    # gets overwritten by the broader schema BUT
    # that doesn't matter because we detect and throw an error
    # for that in apply_schema
    grp_hints = Dict(rr => Grouping() for rr in vars)
    return merge(schema(t.rhs, data, grp_hints), sch)
end

function schema(t::FunctionTerm{typeof(|)}, data, hints::Dict{Symbol})
    re = RandomEffectsTerm(t.args[1], t.args[2])
    return schema(re, data, hints)
end

is_randomeffectsterm(::Any) = false
is_randomeffectsterm(::AbstractReTerm) = true
# RE with free covariance structure
is_randomeffectsterm(::FunctionTerm{typeof(|)}) = true
# not zerocorr() or the like
is_randomeffectsterm(tt::FunctionTerm) = is_randomeffectsterm(tt.args[1])

# | in MixedModel formula -> RandomEffectsTerm
function StatsModels.apply_schema(
    t::FunctionTerm{typeof(|)},
    schema::MultiSchema{StatsModels.FullRank},
    Mod::Type{<:MixedModel},
)
    lhs, rhs = t.args

    isempty(intersect(StatsModels.termvars(lhs), StatsModels.termvars(rhs))) ||
        throw(ArgumentError("Same variable appears on both sides of |"))

    return apply_schema(RandomEffectsTerm(lhs, rhs), schema, Mod)
end

# allowed types (or tuple thereof) for blocking variables (RHS of |):
const GROUPING_TYPE = Union{
    <:CategoricalTerm,<:InteractionTerm{<:NTuple{N,CategoricalTerm} where {N}}
}
check_re_group_type(term::GROUPING_TYPE) = true
check_re_group_type(term::Tuple) = all(check_re_group_type, term)
check_re_group_type(x) = false

_unprotect(x) = x
for op in StatsModels.SPECIALS
    @eval _unprotect(t::FunctionTerm{typeof($op)}) = t.f(_unprotect.(t.args)...)
end

# make a potentially untyped RandomEffectsTerm concrete
function StatsModels.apply_schema(
    t::RandomEffectsTerm, schema::MultiSchema{StatsModels.FullRank}, Mod::Type{<:MixedModel}
)
    # we need to do this here because the implicit intercept dance has to happen
    # _before_ we apply_schema, which is where :+ et al. are normally
    # unprotected.  I tried to finagle a way around this (using yet another
    # schema wrapper type) but it ends up creating way too many potential/actual
    # method ambiguities to be a good idea.
    lhs, rhs = _unprotect(t.lhs), t.rhs

    # get a schema that's specific for the grouping (RHS), creating one if needed
    schema = get!(schema.subs, rhs, StatsModels.FullRank(schema.base.schema))

    # handle intercept in LHS (including checking schema for intercept in another term)
    if (
        !StatsModels.hasintercept(lhs) &&
        !StatsModels.omitsintercept(lhs) &&
        ConstantTerm(1) ∉ schema.already &&
        InterceptTerm{true}() ∉ schema.already
    )
        lhs = InterceptTerm{true}() + lhs
    end
    lhs = apply_schema(lhs, schema, Mod)
    rhs = apply_schema(rhs, schema, Mod)

    # check whether grouping terms are categorical or interaction of categorical
    check_re_group_type(rhs) || throw(
        ArgumentError(
            "blocking variables (those behind |) must be Categorical ($(rhs) is not)"
        ),
    )

    return RandomEffectsTerm(MatrixTerm(lhs), rhs)
end

function StatsModels.modelcols(t::RandomEffectsTerm, d::NamedTuple)
    lhs = t.lhs
    z = Matrix(transpose(modelcols(lhs, d)))
    cnames = coefnames(lhs)
    T = eltype(z)
    S = size(z, 1)
    grp = t.rhs
    m = reshape(1:abs2(S), (S, S))
    inds = sizehint!(Int[], (S * (S + 1)) >> 1)
    for j in 1:S, i in j:S
        push!(inds, m[i, j])
    end
    refs, levels = _ranef_refs(grp, d)

    return ReMat{T,S}(
        grp,
        refs,
        levels,
        isa(cnames, String) ? [cnames] : collect(cnames),
        z,
        z,
        LowerTriangular(Matrix{T}(I, S, S)),
        inds,
        adjA(refs, z),
        Matrix{T}(undef, (S, length(levels))),
    )
end

# extract vector of refs from ranef grouping term and data
function _ranef_refs(grp::CategoricalTerm, d::NamedTuple)
    invindex = grp.contrasts.invindex
    refs = convert(Vector{Int32}, getindex.(Ref(invindex), d[grp.sym]))
    return refs, grp.contrasts.levels
end

function _ranef_refs(
    grp::InteractionTerm{<:NTuple{N,CategoricalTerm}}, d::NamedTuple
) where {N}
    combos = zip(getproperty.(Ref(d), [g.sym for g in grp.terms])...)
    uniques = unique(combos)
    invindex = Dict(x => i for (i, x) in enumerate(uniques))
    refs = convert(Vector{Int32}, getindex.(Ref(invindex), combos))
    return refs, uniques
end

# specify a constrained covariance structure
"""
    StructuredReTerm{C}

A random-effects term with a constrained covariance structure.

The type parameter `C` tags the covariance structure imposed on the wrapped
`RandomEffectsTerm` via [`structure!`](@ref) when the model matrices are
constructed. All term-level behavior is independent of `C`; everything specific
to the structure lives in the [`CovarianceStructure`](@ref) installed on the
resulting `ReMat`.
"""
struct StructuredReTerm{C} <: AbstractReTerm
    term::RandomEffectsTerm
end

StatsModels.is_matrix_term(::Type{<:StructuredReTerm}) = false

"""
    ZeroCorr

Alias for the `StructuredReTerm` created by [`zerocorr`](@ref).
"""
const ZeroCorr = StructuredReTerm{ZeroCorrStruct}

"""
    zerocorr(term::RandomEffectsTerm)

Remove correlations between random effects in `term`.
"""
zerocorr(x) = ZeroCorr(x)

"""
    homdiag(term::RandomEffectsTerm)

Constrain the covariance matrix of the random effects in `term` to a multiple
of the identity, i.e. independent random effects with a common variance.

See [`ScaledIdentity`](@ref) for the parameterization.
"""
homdiag(x) = StructuredReTerm{ScaledIdentity}(x)

"""
    homcs(term::RandomEffectsTerm)

Constrain the covariance matrix of the random effects in `term` to homogeneous
compound symmetry: a common variance and a common correlation.

See [`CompoundSymmetry`](@ref) for the parameterization.
"""
homcs(x) = StructuredReTerm{HomCS}(x)

"""
    cs(term::RandomEffectsTerm)

Constrain the covariance matrix of the random effects in `term` to
(heterogeneous) compound symmetry: per-coefficient variances and a common
correlation.

See [`CompoundSymmetry`](@ref) for the parameterization.
"""
cs(x) = StructuredReTerm{HetCS}(x)

"""
    homar1(term::RandomEffectsTerm)

Constrain the covariance matrix of the random effects in `term` to a homogeneous
first-order autoregressive (AR(1)) structure: a common variance and correlation
`ρ^|i - j|` between the `i`th and `j`th random effects.

The random effects are taken to be ordered and equally spaced, in the order of
the columns of the model matrix of `term`, e.g. `homar1(0 + time | subj)` with
`time` a factor.

See [`Autoregressive`](@ref) for the parameterization.
"""
homar1(x) = StructuredReTerm{HomAR1}(x)

"""
    ar1(term::RandomEffectsTerm)

Constrain the covariance matrix of the random effects in `term` to a
(heterogeneous) first-order autoregressive (AR(1)) structure: per-coefficient
variances and correlation `ρ^|i - j|` between the `i`th and `j`th random effects.

The random effects are taken to be ordered and equally spaced, in the order of
the columns of the model matrix of `term`, e.g. `ar1(0 + time | subj)` with
`time` a factor.

See [`Autoregressive`](@ref) for the parameterization.
"""
ar1(x) = StructuredReTerm{HetAR1}(x)

"""
    homtoep(term::RandomEffectsTerm)

Constrain the covariance matrix of the random effects in `term` to a homogeneous
Toeplitz structure: a common variance and a correlation between the `i`th and
`j`th random effects that depends only on `|i - j|`.

The random effects are taken to be ordered and equally spaced, in the order of
the columns of the model matrix of `term`, e.g. `homtoep(0 + time | subj)` with
`time` a factor.

See [`Toeplitz`](@ref) for the parameterization.
"""
homtoep(x) = StructuredReTerm{HomToep}(x)

"""
    toep(term::RandomEffectsTerm)

Constrain the covariance matrix of the random effects in `term` to a
(heterogeneous) Toeplitz structure: per-coefficient variances and a correlation
between the `i`th and `j`th random effects that depends only on `|i - j|`.

The random effects are taken to be ordered and equally spaced, in the order of
the columns of the model matrix of `term`, e.g. `toep(0 + time | subj)` with
`time` a factor.

See [`Toeplitz`](@ref) for the parameterization.
"""
toep(x) = StructuredReTerm{HetToep}(x)

"""
    kronhomcs(term::RandomEffectsTerm)

Constrain the covariance matrix of the cell-means random effects of a two-factor
design, `kronhomcs(0 + A & B | g)`, to the Kronecker product of two homogeneous
compound-symmetric matrices, one for each factor.

The correlation of two cells is the product of a correlation along `A` and a
correlation along `B`, one for each factor in which the cells differ, and all cells
have a common variance.
This takes three parameters, whatever the numbers of levels of `A` and `B`.

The left-hand side must be the interaction of two categorical variables, each with
at least two levels, without an intercept and with full dummy coding (the default
for `0 + A & B`).

See [`KroneckerHomCS`](@ref) for the parameterization.
"""
kronhomcs(x) = StructuredReTerm{KroneckerHomCS}(x)

"""
    _krondims(lhs)

Return the number of levels of the first factor of the cell-means interaction `lhs`
of a [`kronhomcs`](@ref) term, checking that `lhs` is of the form `0 + A & B` with
full dummy coding of `A` and `B`.
"""
function _krondims(lhs)
    trms = lhs isa StatsModels.MatrixTerm ? collect(lhs.terms) : [lhs]
    filter!(t -> !(t isa InterceptTerm{false}), trms)
    ok = length(trms) == 1 && only(trms) isa InteractionTerm
    if ok
        facs = only(trms).terms
        ok =
            length(facs) == 2 && all(facs) do f
                return f isa CategoricalTerm && f.contrasts.matrix == I
            end
    end
    ok || throw(
        ArgumentError(
            "kronhomcs requires the cell means of two categorical variables, " *
            "e.g. kronhomcs(0 + A & B | g), got $(lhs)",
        ),
    )
    return StatsModels.width(first(facs))
end

function StatsModels.modelcols(t::StructuredReTerm{KroneckerHomCS}, d::NamedTuple)
    return kronhomcs!(modelcols(t.term, d), _krondims(t.term.lhs))
end

"""
    rr(term::RandomEffectsTerm, k::Integer)

Constrain the covariance matrix of the random effects in `term` to have rank at
most `k` (a *reduced-rank* or *factor-analytic* structure).

The relative covariance factor `λ` is restricted to its first `k` columns, i.e.
`λ` is an `S × k` lower-trapezoidal matrix, and `θ` consists of its elements.
This takes `k*S - k*(k-1)/2` parameters instead of `S*(S+1)/2`.
For `k ≥ S` the term is unconstrained.

In a formula, the rank is given as a second argument, e.g. `rr(1 + x + y | g, 2)`.

Every positive-semidefinite matrix of rank at most `k` has such a factor (take
the LQ decomposition of any `S × k` factor), so, unlike the other structures,
the model does not depend on the order of the random effects or on the coding
of `term`.
"""
function rr(x, k::Integer)
    k ≥ 1 || throw(ArgumentError("the rank of an `rr` term must be positive, got $k"))
    return StructuredReTerm{ReducedRankStruct{Int(k)}}(x)
end

# for schema extraction (from runtime-created wrappers)
StatsModels.terms(t::StructuredReTerm) = StatsModels.terms(t.term)
StatsModels.termvars(t::StructuredReTerm) = StatsModels.termvars(t.term)
StatsModels.degree(t::StructuredReTerm) = StatsModels.degree(t.term)

Base.show(io::IO, t::StructuredReTerm) = Base.show(io, MIME("text/plain"), t)

function StatsModels.apply_schema(
    t::StructuredReTerm{C}, sch::MultiSchema, Mod::Type{<:MixedModel}
) where {C}
    return StructuredReTerm{C}(apply_schema(t.term, sch, Mod))
end

function StatsModels.modelcols(t::StructuredReTerm{C}, d::NamedTuple) where {C}
    return structure!(modelcols(t.term, d), C)
end

function Base.getproperty(x::StructuredReTerm, s::Symbol)
    return s == :term ? getfield(x, s) : getproperty(x.term, s)
end

"""
    _syncgrouping(form::FormulaTerm, reterms)

Replace the grouping terms in `form` with the corresponding `trm`s of `reterms`.

After [`_sortlevels!`](@ref) the `ReMat`s hold rebuilt `CategoricalTerm`s whose
contrasts reflect the new level order; substituting them into the stored
formula keeps `modelcols` on that formula consistent with the fitted model.
"""
function _syncgrouping(form::FormulaTerm, reterms)
    newtrms = Dict(
        rt.trm.sym => rt.trm for
        rt in reterms if rt isa ReMat && rt.trm isa CategoricalTerm
    )
    isempty(newtrms) && return form
    return FormulaTerm(form.lhs, _syncgrouping.(form.rhs, Ref(newtrms)))
end
_syncgrouping(t::AbstractTerm, newtrms::Dict) = t
function _syncgrouping(t::RandomEffectsTerm, newtrms::Dict)
    rhs = t.rhs
    rhs isa CategoricalTerm || return t
    return RandomEffectsTerm(t.lhs, get(newtrms, rhs.sym, rhs))
end
function _syncgrouping(t::StructuredReTerm{C}, newtrms::Dict) where {C}
    return StructuredReTerm{C}(_syncgrouping(t.term, newtrms))
end

function _structured_inner(f::String, t::AbstractTerm)
    t isa RandomEffectsTerm ||
        throw(ArgumentError("covariance structure wrappers such as $f() cannot be nested"))
    return t
end

for (f, C) in (
    (:zerocorr, :ZeroCorrStruct),
    (:homdiag, :ScaledIdentity),
    (:homcs, :HomCS),
    (:cs, :HetCS),
    (:homar1, :HomAR1),
    (:ar1, :HetAR1),
    (:homtoep, :HomToep),
    (:toep, :HetToep),
    (:kronhomcs, :KroneckerHomCS),
)
    fstr = string(f)
    @eval begin
        # dirty rotten no good ugly hack: make sure wrapped ranef terms sort appropriately
        # cf https://github.com/JuliaStats/StatsModels.jl/blob/41b025409af03c0e019591ac6e817b22efbb4e17/src/terms.jl#L421-L422
        StatsModels.degree(t::FunctionTerm{typeof($f)}) = StatsModels.degree(only(t.args))

        function schema(t::FunctionTerm{typeof($f)}, data, hints::Dict{Symbol})
            return schema(only(t.args), data, hints)
        end

        function StatsModels.apply_schema(
            t::FunctionTerm{typeof($f)}, sch::MultiSchema, Mod::Type{<:MixedModel}
        )
            inner = _structured_inner($fstr, apply_schema(only(t.args), sch, Mod))
            return StructuredReTerm{$C}(inner)
        end

        function Base.show(io::IO, ::MIME"text/plain", t::StructuredReTerm{$C})
            # ranefterms already show with parens
            return print(io, $fstr, t.term)
        end
    end
end

function _rr_args(t::FunctionTerm{typeof(rr)})
    args = t.args
    if length(args) != 2 || !(last(args) isa ConstantTerm{<:Integer})
        throw(
            ArgumentError(
                "rr requires a random-effects term and an integer rank, e.g. rr(1 + x | g, 2)"
            ),
        )
    end
    return first(args), last(args).n
end

# see the note on the degree hack above
function StatsModels.degree(t::FunctionTerm{typeof(rr)})
    return StatsModels.degree(first(_rr_args(t)))
end

function schema(t::FunctionTerm{typeof(rr)}, data, hints::Dict{Symbol})
    return schema(first(_rr_args(t)), data, hints)
end

function StatsModels.apply_schema(
    t::FunctionTerm{typeof(rr)}, sch::MultiSchema, Mod::Type{<:MixedModel}
)
    re, k = _rr_args(t)
    return rr(_structured_inner("rr", apply_schema(re, sch, Mod)), k)
end

function Base.show(
    io::IO, ::MIME"text/plain", t::StructuredReTerm{ReducedRankStruct{K}}
) where {K}
    return print(io, "rr(", t.term.lhs, " | ", t.term.rhs, ", ", K, ")")
end

# term-wise methods for `_abstractify_grouping(::FormulaTerm)` in utilities.jl; a subtype of
# `AbstractReTerm` that wraps another term needs its own method to keep the wrapper
function _abstractify_grouping(trm::AbstractReTerm)
    if trm.rhs isa InteractionTerm
        rhs = mapreduce(&, trm.rhs.terms) do tt
            return StatsModels.term(tt.sym)
        end
    else
        rhs = StatsModels.term(trm.rhs.sym)
    end
    return trm.lhs | rhs
end

function _abstractify_grouping(trm::StructuredReTerm{C}) where {C}
    return StructuredReTerm{C}(_abstractify_grouping(trm.term))
end
