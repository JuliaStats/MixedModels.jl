"""
    MixedModelFitCollection{T<:AbstractFloat}

Abstract supertype for [`MixedModelBootstrap`](@ref) and related functionality in other packages.
"""
abstract type MixedModelFitCollection{T<:AbstractFloat} end

"""
    MixedModelBootstrap{T<:AbstractFloat} <: MixedModelFitCollection{T}

Object returned by `parametericbootstrap` with fields
- `fits`: the parameter estimates from the bootstrap replicates as a vector of named tuples.
- `λ`: `Vector{LowerTriangular{T,Matrix{T}}}` containing copies of the λ field from `ReMat` model terms
- `inds`: `Vector{Vector{Int}}` containing copies of the `inds` field from `ReMat` model terms
- `lowerbd`: `Vector{T}` containing the vector of lower bounds (corresponds to the `lowerbd(model)` of the original model)
- `fcnames`: NamedTuple whose keys are the grouping factor names and whose values are the column names
- `covstructs`: `Vector{CovarianceStructure{T}}` containing copies of the `covstruct` field from `ReMat` model terms, used to reconstruct `λ` from `θ`

The schema of `fits` is, by default,
```
Tables.Schema:
 :objective  T
 :σ          T
 :β          NamedTuple{β_names}{NTuple{p,T}}
 :se         StaticArrays.SArray{Tuple{p},T,1,p}
 :θ          StaticArrays.SArray{Tuple{k},T,1,k}
```
where the sizes, `p` and `k`, of the `β` and `θ` elements are determined by the model.

Characteristics of the bootstrap replicates can be extracted as properties.  The `σs` and
`σρs` properties unravel the `σ` and `θ` estimates into estimates of the standard deviations
and correlations of the random-effects terms.
"""
struct MixedModelBootstrap{T<:AbstractFloat} <: MixedModelFitCollection{T}
    fits::Vector
    λ::Vector{Union{LowerTriangular{T},Diagonal{T}}}
    inds::Vector{Vector{Int}}
    lowerbd::Vector{T} # we need to store this explicitly because we no longer have access to the ReMats
    fcnames::NamedTuple
    covstructs::Vector{CovarianceStructure{T}} # needed to reconstruct λ from θ for structured terms
end

# backwards-compatible constructor for callers (e.g. downstream packages) that
# predate the covstructs field: default to Unstructured for every term
function MixedModelBootstrap{T}(
    fits, λ, inds, lowerbd, fcnames
) where {T}
    covstructs = CovarianceStructure{T}[Unstructured{T}() for _ in λ]
    return MixedModelBootstrap{T}(fits, λ, inds, lowerbd, fcnames, covstructs)
end

Base.:(==)(a::MixedModelFitCollection{T}, b::MixedModelFitCollection{S}) where {T,S} = false

function Base.:(==)(a::MixedModelFitCollection{T}, b::MixedModelFitCollection{T}) where {T}
    # the fits of GLMMs without a dispersion parameter have σ = missing, for which
    # `==` returns `missing`; `isequal` treats two `missing` values as equal
    return coalesce(a.fits == b.fits, isequal(a.fits, b.fits)) &&
           a.λ == b.λ &&
           a.inds == b.inds &&
           a.lowerbd == b.lowerbd &&
           a.fcnames == b.fcnames &&
           a.covstructs == b.covstructs
end

function Base.isapprox(a::MixedModelFitCollection, b::MixedModelFitCollection;
    atol::Real=0, rtol::Real=atol > 0 ? 0 : √eps())
    # check the structure first: `zip` stops at the shorter argument and `isapprox`
    # throws a `DimensionMismatch` for arrays of different sizes
    length(a.fits) == length(b.fits) &&
        size.(a.λ) == size.(b.λ) &&
        # Vector{Vector{Int}} so no need for isapprox
        a.inds == b.inds &&
        length(a.lowerbd) == length(b.lowerbd) &&
        a.fcnames == b.fcnames ||
        return false

    fits = all(zip(a.fits, b.fits)) do (x, y)
        return length(x.β) == length(y.β) &&
               isapprox(x.objective, y.objective; atol, rtol) &&
               isapprox(x.θ, y.θ; atol, rtol) &&
               _isapproxσ(x.σ, y.σ; atol, rtol) &&
               all(isapprox(a, b; atol, rtol) for (a, b) in zip(x.β, y.β))
    end

    λ = all(zip(a.λ, b.λ)) do (x, y)
        return isapprox(x, y; atol, rtol)
    end

    return fits && λ && isapprox(a.lowerbd, b.lowerbd; atol, rtol) &&
           all(((x, y),) -> isapprox(x, y; atol, rtol), zip(a.covstructs, b.covstructs))
end

# σ is missing for GLMMs without a dispersion parameter
function _isapproxσ(x, y; atol::Real, rtol::Real)
    if ismissing(x) || ismissing(y)
        return ismissing(x) && ismissing(y)
    end
    return isapprox(x, y; atol, rtol)
end

const _BOOTSTRAP_METADATA_MIN_VERSION = v"5.14"

"""
    restorereplicates(f)
    restorereplicates(f, ftype::Type{<:AbstractFloat})
    restorereplicates(f, ctype::Type{<:MixedModelFitCollection{S}})
    restorereplicates(f, m::MixedModel{T})
    restorereplicates(f, m::MixedModel{T}, ftype::Type{<:AbstractFloat})
    restorereplicates(f, m::MixedModel{T}, ctype::Type{<:MixedModelFitCollection{S}})

Restore replicates from `f`, creating the desired subtype of [`MixedModelFitCollection`](@ref).

`f` can be any entity supported by `Arrow.Table`.

Without a model, the structure of the collection
(`λ`, `inds`, `lowerbd`, `fcnames` and `covstructs`) is restored from the metadata
written by [`savereplicates`](@ref). Files written by
MixedModels.jl versions before $(_BOOTSTRAP_METADATA_MIN_VERSION) lack this metadata and require a model.
The default eltype is the eltype of the saved collection.

With a model, the structure is taken from `m`, which does not have to be fitted, but must have
been constructed with the same structure as the source of the saved replicates.
The default eltype is the eltype of `m`.

If the final argument is a valid eltype, then a `MixedModelBootstrap` with that eltype is returned.
If a subtype of `MixedModelFitCollection` is specified, then that is the return type.

See also [`savereplicates`](@ref), [`restoreoptsum!`](@ref).
"""
function restorereplicates(f, m::MixedModel{T}, ftype::Type{<:AbstractFloat}=T) where {T}
    return restorereplicates(f, m, MixedModelBootstrap{ftype})
end

# why this weird second method? it allows us to define custom types and write methods
# to load into those types directly. For example, we could define a `PowerAnalysis <: MixedModelFitCollection`
# in MixedModelsSim and then overload this method to get a convenient object.
# Also, this allows us to write `restorereplicateS(f, m, ::Type{<:MixedModelNonparametricBootstrap})` for
# entities in MixedModels bootstrap
function restorereplicates(
    f, m::MixedModel, ctype::Type{<:MixedModelFitCollection{T}}
) where {T}
    tbl = Arrow.Table(f)
    _check_saved_version(tbl)
    # use a lazy iterator to get the first element for checks
    # before doing a conversion of the entire Arrow column table to row table
    rep = first(Tables.rows(tbl))
    allgood =
        length(rep.θ) == length(m.θ) &&
        string.(propertynames(rep.β)) == Tuple(coefnames(m))
    allgood ||
        throw(ArgumentError("Model is not compatible with saved replicates."))

    samp = Tables.rowtable(tbl)
    return ctype(
        samp,
        map(vv -> T.(vv), m.λ), # also does a deepcopy if no type conversion is necessary
        getfield.(m.reterms, :inds),
        T.(lowerbd(m)),
        NamedTuple{_unique_fnames(m)}(map(t -> Tuple(t.cnames), m.reterms)),
        _bootstrap_covstructs(m, T),
    )
end

const _FITCOLLECTION_METADATA_KEY = "MixedModels.MixedModelFitCollection"
const _VERSION_METADATA_KEY = "MixedModels.version"

const _SERIALIZED_ELTYPES = Dict{String,DataType}(
    "Float16" => Float16, "Float32" => Float32, "Float64" => Float64
)

function restorereplicates(f)
    tbl = Arrow.Table(f)
    _check_saved_version(tbl)
    dict = _fitcollection_metadata(tbl)
    ftype = get(_SERIALIZED_ELTYPES, dict["eltype"]) do
        throw(ArgumentError("unsupported eltype $(dict["eltype"]) in saved replicates"))
    end
    return _restorereplicates(tbl, dict, MixedModelBootstrap{ftype})
end

function restorereplicates(f, ftype::Type{<:AbstractFloat})
    return restorereplicates(f, MixedModelBootstrap{ftype})
end

function restorereplicates(f, ctype::Type{<:MixedModelFitCollection})
    tbl = Arrow.Table(f)
    _check_saved_version(tbl)
    return _restorereplicates(tbl, _fitcollection_metadata(tbl), ctype)
end

# copies of the model's covariance structures, converted to element type T
function _bootstrap_covstructs(m::MixedModel, ::Type{T}) where {T}
    return CovarianceStructure{T}[
        LinearAlgebra.copy_oftype(trm.covstruct, T) for trm in m.reterms
    ]
end

"""
    savedversion(f)

Return the version of MixedModels.jl that wrote the replicates in `f` (any entity supported
by `Arrow.Table`, or an `Arrow.Table`), or `nothing` if `f` does not record it, as is the case
for files written by MixedModels.jl versions before $(_BOOTSTRAP_METADATA_MIN_VERSION).

See also [`savereplicates`](@ref), [`restorereplicates`](@ref).
"""
savedversion(f) = savedversion(Arrow.Table(f))

function savedversion(tbl::Arrow.Table)
    md = Arrow.getmetadata(tbl)
    (isnothing(md) || !haskey(md, _VERSION_METADATA_KEY)) && return nothing
    return VersionNumber(md[_VERSION_METADATA_KEY])
end

function _check_saved_version(tbl::Arrow.Table)
    saved = savedversion(tbl)
    current = pkgversion(@__MODULE__)
    if !isnothing(saved) && saved > current
        @warn "replicates were saved with a newer version of MixedModels.jl " *
            "(v$saved) than the current version (v$current): consider upgrading."
    end
    return saved
end

function _fitcollection_metadata(tbl::Arrow.Table)
    md = Arrow.getmetadata(tbl)
    if isnothing(md) || !haskey(md, _FITCOLLECTION_METADATA_KEY)
        throw(
            ArgumentError(
                "saved replicates do not contain structural metadata " *
                "(they were probably written by MixedModels.jl < $(_BOOTSTRAP_METADATA_MIN_VERSION)): " *
                "use `restorereplicates(f, m::MixedModel)`",
            ),
        )
    end
    return JSON.parse(md[_FITCOLLECTION_METADATA_KEY]; allownan=true)
end

function _restorereplicates(
    tbl::Arrow.Table, dict::AbstractDict, ctype::Type{<:MixedModelFitCollection{T}}
) where {T}
    λ = map(dict["λ"]) do d
        k = Int(d["size"])
        data = convert(Vector{T}, d["data"])
        if d["type"] == "Diagonal"
            return Diagonal(data)
        elseif d["type"] == "LowerTriangular"
            return LowerTriangular(reshape(data, k, k))
        end
        throw(ArgumentError("unsupported λ type $(d["type"]) in saved replicates"))
    end
    inds = [convert(Vector{Int}, v) for v in dict["inds"]]
    lb = convert(Vector{T}, dict["lowerbd"])
    fcnames = NamedTuple{Tuple(Symbol(d["group"]) for d in dict["fcnames"])}(
        Tuple(Tuple(String.(d["cnames"])) for d in dict["fcnames"])
    )
    covstructs = if haskey(dict, "covstructs")
        CovarianceStructure{T}[_covstruct_from_dict(d, T) for d in dict["covstructs"]]
    else
        # files written before structured covariances were supported
        CovarianceStructure{T}[Unstructured{T}() for _ in λ]
    end
    return ctype(Tables.rowtable(tbl), λ, inds, lb, fcnames, covstructs)
end

_covstruct_to_dict(::Unstructured) = Dict{String,Any}("type" => "Unstructured")
function _covstruct_to_dict(cs::ScaledIdentity)
    return Dict{String,Any}("type" => "ScaledIdentity", "θ" => cs.θ)
end
_covstruct_to_dict(cs::HomCS) = Dict{String,Any}("type" => "HomCS", "θ" => cs.θ)
_covstruct_to_dict(cs::HetCS) = Dict{String,Any}("type" => "HetCS", "θ" => cs.θ)
_covstruct_to_dict(cs::HomAR1) = Dict{String,Any}("type" => "HomAR1", "θ" => cs.θ)
_covstruct_to_dict(cs::HetAR1) = Dict{String,Any}("type" => "HetAR1", "θ" => cs.θ)
_covstruct_to_dict(cs::HomToep) = Dict{String,Any}("type" => "HomToep", "θ" => cs.θ)
_covstruct_to_dict(cs::HetToep) = Dict{String,Any}("type" => "HetToep", "θ" => cs.θ)
function _covstruct_to_dict(cs::KroneckerHomCS)
    return Dict{String,Any}(
        "type" => "KroneckerHomCS", "θ" => cs.θ, "n₁" => cs.n₁, "n₂" => cs.n₂
    )
end

function _covstruct_from_dict(d::AbstractDict, ::Type{T}) where {T}
    type = d["type"]
    type == "Unstructured" && return Unstructured{T}()
    θ = convert(Vector{T}, d["θ"])
    type == "ScaledIdentity" && return ScaledIdentity{T}(θ)
    type == "HomCS" && return HomCS{T}(θ)
    type == "HetCS" && return HetCS{T}(θ)
    type == "HomAR1" && return HomAR1{T}(θ)
    type == "HetAR1" && return HetAR1{T}(θ)
    type == "HomToep" && return HomToep{T}(θ)
    type == "HetToep" && return HetToep{T}(θ)
    type == "KroneckerHomCS" && return KroneckerHomCS{T}(θ, d["n₁"], d["n₂"])
    throw(ArgumentError("unsupported covariance structure $type in saved replicates"))
end

function _λ_to_dict(λ::Diagonal)
    return Dict{String,Any}(
        "type" => "Diagonal", "size" => size(λ, 1), "data" => collect(λ.diag)
    )
end
function _λ_to_dict(λ::LowerTriangular)
    return Dict{String,Any}(
        "type" => "LowerTriangular", "size" => size(λ, 1), "data" => vec(collect(parent(λ)))
    )
end

function _fitcollection_to_dict(b::MixedModelFitCollection{T}) where {T}
    return Dict{String,Any}(
        "type" => string(nameof(typeof(b))),
        "eltype" => string(T),
        "λ" => [_λ_to_dict(λ) for λ in b.λ],
        "inds" => b.inds,
        "lowerbd" => b.lowerbd,
        "fcnames" => [
            Dict{String,Any}("group" => string(k), "cnames" => collect(v))
            for (k, v) in pairs(b.fcnames)
        ],
        "covstructs" => [_covstruct_to_dict(cs) for cs in b.covstructs],
    )
end

"""
    savereplicates(f, b::MixedModelFitCollection; compress=nothing)

Save the replicates associated with a [`MixedModelFitCollection`](@ref),
e.g. [`MixedModelBootstrap`](@ref) as an Arrow file.

The replicates are stored as the table and the remaining structure of the collection
(`λ`, `inds`, `lowerbd`, `fcnames` and `covstructs`) as JSON in the file-level metadata, so that
`restorereplicates(f)` can restore the collection without a model.
The version of MixedModels.jl used to save the replicates is also stored in the metadata and
is available via [`savedversion`](@ref).
`compress` is passed to `Arrow.write`.

See also [`restorereplicates`](@ref), [`saveoptsum`](@ref)
"""
function savereplicates(f, b::MixedModelFitCollection; compress=nothing)
    metadata = Dict{String,String}(
        _VERSION_METADATA_KEY => string(pkgversion(@__MODULE__)),
        _FITCOLLECTION_METADATA_KEY =>
            JSON.json(_fitcollection_to_dict(b); allownan=true),
    )
    return Arrow.write(f, b.fits; compress, metadata)
end

# TODO: write methods for GLMM
function Base.vcat(b1::MixedModelBootstrap{T}, b2::MixedModelBootstrap{T}) where {T}
    for field in [:λ, :inds, :lowerbd, :fcnames, :covstructs]
        getfield(b1, field) == getfield(b2, field) ||
            throw(ArgumentError("b1 and b2 must originate from the same model fit"))
    end
    return MixedModelBootstrap{T}(vcat(b1.fits, b2.fits),
        deepcopy(b1.λ),
        deepcopy(b1.inds),
        deepcopy(b1.lowerbd),
        deepcopy(b1.fcnames),
        deepcopy(b1.covstructs))
end

function Base.reduce(::typeof(vcat), v::AbstractVector{MixedModelBootstrap{T}}) where {T}
    for field in [:λ, :inds, :lowerbd, :fcnames, :covstructs]
        all(==(getfield(first(v), field)), getfield.(v, field)) ||
            throw(ArgumentError("All bootstraps must originate from the same model fit"))
    end

    b1 = first(v)
    fits = reduce(vcat, getfield.(v, :fits))
    return MixedModelBootstrap{T}(fits,
        deepcopy(b1.λ),
        deepcopy(b1.inds),
        deepcopy(b1.lowerbd),
        deepcopy(b1.fcnames),
        deepcopy(b1.covstructs))
end

function Base.show(io::IO, mime::MIME"text/plain", x::MixedModelBootstrap)
    tbl = x.tbl
    println(io, "MixedModelBootstrap with $(length(x)) samples")
    out = NamedTuple[]
    for col in Tables.columnnames(tbl)
        col == :obj && continue
        s = summarystats(Tables.getcolumn(tbl, col))
        push!(out, (; parameter=col, s.min, s.q25, s.median, s.mean, s.q75, s.max))
    end
    tt = FlexTable(out)
    # trim out the FlexTable header
    str = last(split(sprint(show, mime, tt), "\n"; limit=2))
    println(io, str)
    return nothing
end

lowerbd(x::MixedModelFitCollection) = x.lowerbd

"""
    parametricbootstrap([rng::AbstractRNG], nsamp::Integer, m::MixedModel{T}, ftype=T;
        β = fixef(m), σ = m.σ, θ = m.θ, progress=true, optsum_overrides=(;))

Perform `nsamp` parametric bootstrap replication fits of `m`, returning a `MixedModelBootstrap`.

The default random number generator is `Random.GLOBAL_RNG`.

`ftype` can be used to store the computed bootstrap values in a lower precision. `ftype` is
not a named argument because named arguments are not used in method dispatch and thus
specialization. In other words, having `ftype` as a positional argument has some potential
performance benefits.

# Keyword Arguments

- `β`, `σ`, and `θ` are the values of `m`'s parameters for simulating the responses.
- `σ` is only valid for `LinearMixedModel` and `GeneralizedLinearMixedModel` for
families with a dispersion parameter.
- `progress` controls whether the progress bar is shown. Note that the progress
bar is automatically disabled for non-interactive (i.e. logging) contexts.
- `optsum_overrides` is used to override values of [OptSummary](@ref) in the models
fit during the bootstrapping process. For example, `optsum_overrides=(;ftol_rel=1e-08)`
reduces the convergence criterion, which can greatly speed up the bootstrap fits.
Taking advantage of this speed up to increase `n` can often lead to better estimates
of coverage intervals.

Each replicate of a `GeneralizedLinearMixedModel` is fit with the same `fast` option as `m`.
For models fit with `fast=false`, the default, `optsum_overrides=(; fast=true)` can greatly
reduce the time needed, at the cost of using a slightly different estimator than the original fit.

!!! note
    All coefficients are bootstrapped. In the rank deficient case, the inestimatable coefficients are
    treated as -0.0 in the simulations underlying the bootstrap, which will generally result
    in their estimate from the simulated data also being being inestimable and thus set to -0.0.
    **However this behavior may change in future releases to explicitly drop the
    extraneous columns before simulation and thus not include their estimates in the bootstrap result.**
"""
function parametricbootstrap(
    rng::AbstractRNG,
    n::Integer,
    morig::MixedModel{T},
    ftype::Type{<:AbstractFloat}=T;
    β::AbstractVector=fixef(morig),
    σ=morig.σ,
    θ::AbstractVector=morig.θ,
    progress::Bool=true,
    optsum_overrides=(;),
) where {T}
    if σ !== missing
        σ = T(σ)
    end
    β = convert(Vector{T}, β)
    θ = convert(Vector{T}, θ)
    # scratch -- note that this is the length of the unpivoted coef vector
    βsc = coef(morig)
    θsc = zeros(ftype, length(θ))
    p = length(βsc)
    k = length(θsc)
    m = deepcopy(morig)
    for (key, val) in pairs(optsum_overrides)
        setfield!(m.optsum, key, val)
    end

    β_names = Tuple(Symbol.(coefnames(morig)))

    samp = replicate(n; progress) do
        simulate!(rng, m; β, σ, θ)
        refit!(m; progress=false)
        (
            objective=ftype.(m.objective),
            σ=ismissing(m.σ) ? missing : ftype(m.σ),
            β=NamedTuple{β_names}(coef!(βsc, m)),
            se=SVector{p,ftype}(stderror!(βsc, m)),
            θ=SVector{k,ftype}(getθ!(θsc, m)),
        )
    end
    return MixedModelBootstrap{ftype}(
        samp,
        map(vv -> ftype.(vv), morig.λ), # also does a deepcopy if no type conversion is necessary
        getfield.(morig.reterms, :inds),
        ftype.(lowerbd(morig)),
        NamedTuple{_unique_fnames(morig)}(map(t -> Tuple(t.cnames), morig.reterms)),
        _bootstrap_covstructs(morig, ftype),
    )
end

function parametricbootstrap(nsamp::Integer, m::MixedModel, args...; kwargs...)
    return parametricbootstrap(Random.GLOBAL_RNG, nsamp, m, args...; kwargs...)
end

"""
    allpars(bsamp::MixedModelFitCollection)

Return a tidy (column)table with the parameter estimates spread into columns
of `iter`, `type`, `group`, `name` and `value`.

!!! warning
    Currently, correlations that are systematically zero are included in the
    the result. This may change in a future release without being considered
    a breaking change.
"""
function allpars(bsamp::MixedModelFitCollection{T}) where {T}
    (; fits, λ, fcnames) = bsamp
    λcp = copy.(λ)
    npars = 2 + length(first(fits).β) + sum(map(k -> (k * (k + 1)) >> 1, size.(bsamp.λ, 2)))
    nresrow = length(fits) * npars
    cols = (
        sizehint!(Int[], nresrow),
        sizehint!(String[], nresrow),
        sizehint!(Union{Missing,String}[], nresrow),
        sizehint!(Union{Missing,String}[], nresrow),
        sizehint!(T[], nresrow),
    )
    nrmdr = Vector{T}[]  # normalized rows of λ
    for (i, r) in enumerate(fits)
        σ = coalesce(r.σ, one(T))
        for (nm, v) in pairs(r.β)
            push!.(cols, (i, "β", missing, String(nm), v))
        end
        setθ!(bsamp, i)
        for (grp, ll) in zip(keys(fcnames), λ)
            rownms = getproperty(fcnames, grp)
            grpstr = String(grp)
            empty!(nrmdr)
            for (j, rnm, row) in zip(eachindex(rownms), rownms, eachrow(ll))
                push!.(cols, (i, "σ", grpstr, rnm, σ * norm(row)))
                push!(nrmdr, normalize(row))
                for k in 1:(j - 1)
                    push!.(
                        cols,
                        (
                            i,
                            "ρ",
                            grpstr,
                            string(rownms[k], ", ", rnm),
                            dot(nrmdr[j], nrmdr[k]),
                        ),
                    )
                end
            end
        end
        r.σ === missing || push!.(cols, (i, "σ", "residual", missing, r.σ))
    end
    _restoreλ!(λ, λcp)
    return (
        iter=cols[1],
        type=PooledArray(cols[2]),
        group=PooledArray(cols[3]),
        names=PooledArray(cols[4]),
        value=cols[5],
    )
end

"""
    confint(pr::MixedModelBootstrap; level::Real=0.95, method=:shortest)

Compute bootstrap confidence intervals for coefficients and variance components, with confidence level level (by default 95%).

The keyword argument `method` determines whether the `:shortest`, i.e. highest density, interval is used
or the `:equaltail`, i.e. quantile-based, interval is used. For historical reasons, the default is `:shortest`,
but `:equaltail` gives the interval that is most comparable to the profile and Wald confidence intervals.

!!! note
    The API guarantee is for a Tables.jl compatible table. The exact return type is an
    implementation detail and may change in a future minor release without being considered
    breaking.

!!! note
    The "row names" indicating the associated parameter name are guaranteed to be unambiguous,
    but their precise naming scheme is not yet stable and may change in a future release
    without being considered breaking.

See also [`shortestcovint`](@ref).
"""
function StatsBase.confint(
    bsamp::MixedModelBootstrap{T}; level::Real=0.95, method=:shortest
) where {T}
    method in [:shortest, :equaltail] ||
        throw(ArgumentError("`method` must be either :shortest or :equaltail."))
    cutoff = sqrt(quantile(Chisq(1), level))
    # Creating the table is somewhat wasteful because columns are created then immediately skipped.
    tbl = Table(bsamp.tbl)
    lower = T[]
    upper = T[]
    v = similar(tbl.σ, T)
    par = filter(collect(propertynames(tbl))) do k
        k = string(k)
        # σ is missing in models without a dispersion parameter
        Tσ = eltype(tbl.σ)
        # If inference failed when constructing `tbl.σ`, we can't rely on the element
        # type to know whether missing values may be present
        if k == "σ" &&
            ((Tσ === Any && any(ismissing, tbl.σ)) || (Tσ !== Any && Missing <: Tσ))
            return false
        end
        return !startswith(k, 'θ') && k != "obj"
    end
    sort!(par)
    tails = [(1 - level) / 2, (1 + level) / 2]
    for p in par
        if method === :shortest
            l, u = shortestcovint(sort!(copyto!(v, getproperty(tbl, p))), level)
        else
            l, u = quantile(getproperty(tbl, p), tails)
        end
        push!(lower, l)
        push!(upper, u)
    end
    return DictTable(; par, lower, upper)
end

function Base.getproperty(bsamp::MixedModelFitCollection, s::Symbol)
    if s ∈ [:objective, :σ, :θ, :se]
        getproperty.(getfield(bsamp, :fits), s)
    elseif s == :β
        tidyβ(bsamp)
    elseif s == :coefpvalues
        coefpvalues(bsamp)
    elseif s == :σs
        tidyσs(bsamp)
    elseif s == :allpars
        allpars(bsamp)
    elseif s == :tbl
        pbstrtbl(bsamp)
    else
        getfield(bsamp, s)
    end
end

"""
    issingular(bsamp::MixedModelFitCollection;
               atol::Real=0, rtol::Real=atol>0 ? 0 : √eps))

Test each bootstrap sample for singularity of the corresponding fit.

Equality comparisons are used b/c small non-negative θ values are replaced by 0 in `fit!`.

See also [`issingular(::MixedModel)`](@ref).
"""
function issingular(
    bsamp::MixedModelFitCollection{T}; atol::Real=0, rtol::Real=atol > 0 ? 0 : √eps()
) where {T}
    (; covstructs, inds) = bsamp
    nθs = [
        cs isa Unstructured ? length(ind) : nθ(cs) for (cs, ind) in zip(covstructs, inds)
    ]
    # the default `xtol_zero_abs`: the tolerance of the original fit is not stored
    tol = OptSummary(T[0]).xtol_zero_abs
    return map(bsamp.θ) do θ
        return _issingular(lowerbd(bsamp), θ; atol, rtol) ||
               _anycorrsingular(covstructs, nθs, θ, tol)
    end
end

Base.length(x::MixedModelFitCollection) = length(x.fits)

function Base.propertynames(bsamp::MixedModelFitCollection)
    return [
        :allpars,
        :objective,
        :σ,
        :β,
        :se,
        :coefpvalues,
        :θ,
        :σs,
        :λ,
        :inds,
        :lowerbd,
        :covstructs,
        :fits,
        :fcnames,
        :tbl,
    ]
end

# Functions that install the θ of each replicate in `bsamp.λ` must restore the original
# contents afterwards, because `λ` is compared by `==` and `isapprox`.
function _restoreλ!(λ, λcp)
    for k in eachindex(λ, λcp)
        copyto!(λ[k], λcp[k])
    end
    return λ
end

"""
    setθ!(bsamp::MixedModelFitCollection, θ::AbstractVector)
    setθ!(bsamp::MixedModelFitCollection, i::Integer)

Install the values of the i'th θ value of `bsamp.fits` in `bsamp.λ`
"""
function setθ!(bsamp::MixedModelFitCollection{T}, θ::AbstractVector{T}) where {T}
    offset = 0
    for (λ, inds, cs) in zip(bsamp.λ, bsamp.inds, bsamp.covstructs)
        offset = _bootstrap_setθ!(λ, inds, cs, θ, offset)
    end
    return bsamp
end

function _bootstrap_setθ!(λ, inds, ::Unstructured, θ, offset)
    λdat = _getdata(λ)
    fill!(λdat, false)
    for j in eachindex(inds)
        λdat[inds[j]] = θ[j + offset]
    end
    return offset + length(inds)
end

function _bootstrap_setθ!(λ, inds, cs::CovarianceStructure, θ, offset)
    k = nθ(cs)
    updateλ!(cs, λ, view(θ, (offset + 1):(offset + k)))
    return offset + k
end

function setθ!(bsamp::MixedModelFitCollection, i::Integer)
    # `bsamp.θ` materializes θ for every fit, which made callers looping over fits O(n²)
    return setθ!(bsamp, getfield(bsamp, :fits)[i].θ)
end

_getdata(x::Diagonal) = x
_getdata(x::LowerTriangular) = x.data

"""
    shortestcovint(v, level = 0.95)

Return the shortest interval containing `level` proportion of the values of `v`
"""
function shortestcovint(v, level=0.95)
    n = length(v)
    0 < level < 1 || throw(ArgumentError("level = $level should be in (0,1)"))
    vv = issorted(v) ? v : sort(v)
    ilen = Int(ceil(n * level)) # number of elements (counting endpoints) in interval
    # skip non-finite elements at the ends of sorted vv
    start = findfirst(isfinite, vv)
    stop = findlast(isfinite, vv)
    if stop < (start + ilen - 1)
        return (vv[1], vv[end])
    end
    _, i = findmin(i -> vv[i + ilen - 1] - vv[i], start:(stop + 1 - ilen))
    i += start - 1      # `findmin` returns the position within the range
    return (vv[i], vv[i + ilen - 1])
end

"""
    shortestcovint(bsamp::MixedModelFitCollection, level = 0.95)

Return the shortest interval containing `level` proportion for each parameter from `bsamp.allpars`.

!!! warning
    Currently, correlations that are systematically zero are included in the
    the result. This may change in a future release without being considered
    a breaking change.
"""
function shortestcovint(bsamp::MixedModelFitCollection{T}, level=0.95) where {T}
    allpars = bsamp.allpars  # TODO probably simpler to use .tbl instead of .allpars
    pars = unique(zip(allpars.type, allpars.group, allpars.names))

    colnms = (:type, :group, :names, :lower, :upper)
    coltypes = Tuple{String,Union{Missing,String},Union{Missing,String},T,T}
    # not specifying the full eltype (NamedTuple{colnms,coltypes}) leads to prettier printing
    result = NamedTuple{colnms}[]
    sizehint!(result, length(pars))

    for (t, g, n) in pars
        gidx = if ismissing(g)
            ismissing.(allpars.group)
        else
            .!ismissing.(allpars.group) .& (allpars.group .== g)
        end

        nidx = if ismissing(n)
            ismissing.(allpars.names)
        else
            .!ismissing.(allpars.names) .& (allpars.names .== n)
        end

        tidx = allpars.type .== t # no missings allowed here

        idx = tidx .& gidx .& nidx

        vv = view(allpars.value, idx)

        lower, upper = shortestcovint(vv, level)
        push!(result, (; type=t, group=g, names=n, lower=lower, upper=upper))
    end

    return result
end

"""
    tidyβ(bsamp::MixedModelFitCollection)
Return a tidy (row)table with the parameter estimates spread into columns
of `iter`, `coefname` and `β`
"""
function tidyβ(bsamp::MixedModelFitCollection{T}) where {T}
    fits = bsamp.fits
    colnms = (:iter, :coefname, :β)
    result = sizehint!(
        NamedTuple{colnms,Tuple{Int,Symbol,T}}[], length(fits) * length(first(fits).β)
    )
    for (i, r) in enumerate(fits)
        for (k, v) in pairs(r.β)
            push!(result, NamedTuple{colnms}((i, k, v)))
        end
    end
    return result
end

"""
    coefpvalues(bsamp::MixedModelFitCollection)

Return a rowtable with columns `(:iter, :coefname, :β, :se, :z, :p)`
"""
function coefpvalues(bsamp::MixedModelFitCollection{T}) where {T}
    fits = bsamp.fits
    colnms = (:iter, :coefname, :β, :se, :z, :p)
    result = sizehint!(
        NamedTuple{colnms,Tuple{Int,Symbol,T,T,T,T}}[], length(fits) * length(first(fits).β)
    )
    for (i, r) in enumerate(fits)
        for (p, s) in zip(pairs(r.β), r.se)
            β = last(p)
            z = β / s
            push!(
                result, NamedTuple{colnms}((i, first(p), β, s, z, 2ccdf(Normal(), abs(z))))
            )
        end
    end
    return result
end

"""
    tidyσs(bsamp::MixedModelFitCollection)

Return a tidy (row)table with the estimates of the variance components (on the standard deviation scale) spread into columns
of `iter`, `group`, `column` and `σ`.
"""
function tidyσs(bsamp::MixedModelFitCollection{T}) where {T}
    fits = bsamp.fits
    fcnames = bsamp.fcnames
    λ = bsamp.λ
    λcp = copy.(λ)
    colnms = (:iter, :group, :column, :σ)
    result = sizehint!(
        NamedTuple{colnms,Tuple{Int,Symbol,Symbol,T}}[], length(fits) * sum(length, fcnames)
    )
    for (iter, r) in enumerate(fits)
        setθ!(bsamp, iter)    # install r.θ in λ
        σ = coalesce(r.σ, one(T))
        for (grp, ll) in zip(keys(fcnames), λ)
            for (cn, col) in zip(getproperty(fcnames, grp), eachrow(ll))
                push!(result, NamedTuple{colnms}((iter, grp, Symbol(cn), σ * norm(col))))
            end
        end
    end
    _restoreλ!(λ, λcp)
    return result
end

_nρ(d::Diagonal) = 0
_nρ(t::LowerTriangular) = kchoose2(size(t.data, 1))

function σρnms(λ)
    σsyms = _generatesyms('σ', sum(first ∘ size, λ))
    ρsyms = _generatesyms('ρ', sum(_nρ, λ))
    val = sizehint!(Symbol[], length(σsyms) + length(ρsyms))
    for l in λ
        for _ in axes(l, 1)
            push!(val, popfirst!(σsyms))
        end
        for _ in 1:_nρ(l)
            push!(val, popfirst!(ρsyms))
        end
    end
    return val
end

function _syms(bsamp::MixedModelBootstrap)
    (; fits, λ) = bsamp
    (; β, θ) = first(fits)
    syms = [:obj]
    append!(syms, _generatesyms('β', length(β)))
    push!(syms, :σ)
    append!(syms, σρnms(λ))
    return append!(syms, _generatesyms('θ', length(θ)))
end

function σρ!(v::AbstractVector, d::Diagonal{T}, σ) where {T}
    # see the method for LowerTriangular
    σ = coalesce(σ, one(T))
    return append!(v, σ .* d.diag)
end

"""
    σρ!(v, t, σ)

push! `σ` times the row lengths (σs) and the inner products of normalized rows (ρs) of `t` onto `v`
"""
function σρ!(v::AbstractVector{<:Union{T,Missing}}, t::LowerTriangular, σ) where {T}
    dat = t.data
    # for models without a dispersion parameter, σ is missing, but for the math below we can treat it as 1
    σ = coalesce(σ, one(T))
    for i in axes(dat, 1)
        ssqr = zero(T)
        for j in 1:i
            ssqr += abs2(dat[i, j])
        end
        len = sqrt(ssqr)
        push!(v, σ * len)
        if len > 0
            for j in 1:i
                dat[i, j] /= len
            end
        end
    end
    for i in axes(dat, 1)
        for j in 1:(i - 1)
            s = zero(T)
            for k in 1:i
                s += dat[i, k] * dat[j, k]
            end
            push!(v, s)
        end
    end
    return v
end

function pbstrtbl(bsamp::MixedModelFitCollection{T}) where {T}
    (; fits, λ) = bsamp
    Tfull = ismissing(first(bsamp.fits).σ) ? Union{T,Missing} : T
    λcp = copy.(λ)
    syms = _syms(bsamp)
    m = length(syms)
    n = length(fits)
    v = sizehint!(Tfull[], m * n)
    for f in fits
        (; β, θ, σ) = f
        push!(v, f.objective)
        append!(v, β)
        push!(v, σ)
        setθ!(bsamp, θ)
        for l in λ
            σρ!(v, l, σ)
        end
        append!(v, θ)
    end
    m = permutedims(reshape(v, (m, n)), (2, 1)) # equivalent to collect(transpose(...))
    _restoreλ!(λ, λcp)
    return Table(Tables.table(m; header=syms))
end
