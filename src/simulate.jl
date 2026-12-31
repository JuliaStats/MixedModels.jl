"""
See [`simulate!`](@ref)
"""
function simulate end

function simulate(rng::AbstractRNG, m::MixedModel{T}, newdata; kwargs...) where {T}
    dat = Tables.columntable(newdata)
    y = zeros(T, length(first(dat)))
    return simulate!(rng, y, m, newdata; kwargs...)
end

function simulate(rng::AbstractRNG, m::MixedModel; kwargs...)
    return simulate!(rng, similar(response(m)), m; kwargs...)
end

function simulate(m::MixedModel, args...; kwargs...)
    return simulate(Random.GLOBAL_RNG, m, args...; kwargs...)
end

"""
    simulate!(rng::AbstractRNG, m::MixedModel{T}; β=fixef(m), σ=m.σ, θ=T[])
    simulate!(m::MixedModel; β=fixef(m), σ=m.σ, θ=m.θ)

Overwrite the response (i.e. `m.trms[end]`) with a simulated response vector from model `m`.

This simulation includes sampling new values for the random effects.

`β` can be specified either as a pivoted, full rank coefficient vector (cf. [`fixef`](@ref))
or as an unpivoted full dimension coefficient vector (cf. [`coef`](@ref)), where the entries
corresponding to redundant columns will be ignored.

!!! note
    Note that `simulate!` methods with a `y::AbstractVector` as the first argument
    (besides the RNG) and `simulate` methods return the simulated response. This is
    in contrast to `simulate!` methods with a `m::MixedModel` as the first argument,
    which modify the model's response and return the entire modified model.
"""
function simulate!(
    rng::AbstractRNG, m::LinearMixedModel{T}; β=fixef(m), σ=m.σ, θ=T[]
) where {T}
    isempty(θ) || setθ!(m, θ)
    simulate!(rng, m.y, m; β, σ, θ=T[])
    return unfit!(m)
end

function simulate!(
    rng::AbstractRNG, m::GeneralizedLinearMixedModel{T}; β=fixef(m), σ=m.σ, θ=T[]
) where {T}
    # note that these m.resp.y and m.LMM.y will later be synchronized in (re)fit!()
    # but for now we use them as distinct scratch buffers to avoid allocations

    # the noise term is actually in the GLM and not the LMM part so no noise
    # at the LMM level
    η = fill!(copy(m.LMM.y), zero(T))  # ensure that η is a vector - needed for GLM.updateμ! below
    # A better approach is to change the signature for updateμ!
    y = m.resp.y

    # unlike LMM, GLMM stores the truncated, pivoted vector directly
    β = _pivotbeta(m, β; truncate=true)
    isempty(θ) || setθ!(m, θ)
    m.optsum.fast || setβ!(m, β)

    _simulate!(rng, y, η, m, fullrankx(m), β, σ, m.resp)

    # the check of the initial values in `unfit!` is left to `refit!`
    return _unfit_optsum!(m)
end

"""
    _rand(rng::AbstractRNG, d::Distribution, location, scale=missing, n=1)

A convenience function taking a draw from a distribution.

Note that `d` is specified as an existing distribution, such as
from the `GlmResp.d` field. This isn't vectorized nicely because
for distributions where the scale/dispersion is dependent on the
location (e.g. Bernoulli, Binomial, Poisson), it's not really
possible to avoid creating multiple `Distribution` objects.

Note that `n` is the `n` parameter for the Binomial distribution,
*not* the number of draws from the RNG. It is then used to change the
random draw (an integer in [0, n]) into a probability (a float in [0,1]).
It is ignored for all other distributions.

`scale` is the standard deviation σ, so the dispersion parameter is `ϕ = σ²`.
It is `missing` exactly for those families that have no dispersion parameter,
where the location determines the variance on its own.
"""
function _rand(rng::AbstractRNG, d::Distribution, location, scale=missing, n=1)
    # only for the binomial is the response a proportion, i.e. a draw divided by n
    d isa Binomial && return rand(rng, Binomial(Int(n), location)) / n
    return float(rand(rng, _rand_dist(d, location, scale)))
end

"""
    _rand_dist(d::Distribution, location, scale)

The distribution to draw a simulated response from, given the mean `location`
and the standard deviation `scale` (`missing` for families without a dispersion
parameter).

The parameterizations below are those for which `var(dist)` matches the variance
function GLM.jl uses for the family, with `ϕ = scale²`: `ϕ` for `Normal`, `ϕμ²`
for `Gamma`, and `ϕμ³` for `InverseGaussian`.
"""
_rand_dist(d::Distribution, location, ::Missing) = typeof(d)(location)
# these are not parameterized by their mean; cf. GLM.loglik_obs
_rand_dist(::Geometric, location, ::Missing) = Geometric(inv(1 + location))
function _rand_dist(d::NegativeBinomial, location, ::Missing)
    return NegativeBinomial(d.r, d.r / (d.r + location))
end
_rand_dist(::Normal, location, scale) = Normal(location, scale)
_rand_dist(::Gamma, location, scale) = Gamma(inv(abs2(scale)), location * abs2(scale))
function _rand_dist(::InverseGaussian, location, scale)
    return InverseGaussian(location, inv(abs2(scale)))
end

function simulate!(m::MixedModel{T}; β=fixef(m), σ=m.σ, θ=T[]) where {T}
    return simulate!(Random.GLOBAL_RNG, m; β, σ, θ)
end

"""
    simulate!([rng::AbstractRNG,] y::AbstractVector, m::MixedModel{T}[, newdata];
                    β = coef(m), σ = m.σ, θ = T[])
    simulate([rng::AbstractRNG,] m::MixedModel{T}[, newdata];
                    β = coef(m), σ = m.σ, θ = T[])

Simulate a new response vector, optionally overwriting a pre-allocated vector.

New data can be optionally provided in tabular format.
`θ` is always specified in the order used by `m`, even if the random-effects terms are
sorted differently for `newdata` because the relative numbers of levels differ.

As for [`predict`](@ref), coefficients that were not estimable in the original fit are
treated as zero, while all other coefficients are used even if `newdata` is rank deficient.

This simulation includes sampling new values for the random effects. Thus in
contrast to `predict`, there is no distinction in between "new" and
"old" / previously observed random-effects levels.

Unlike `predict`, there is no `type` parameter for `GeneralizedLinearMixedModel`
because the noise term in the model and simulation is always on the response
scale.

The simulation takes precision weights, i.e. those of a `LinearMixedModel` or of a
`GeneralizedLinearMixedModel` with `weighttype=:precision`, and the number of trials in a
`Binomial` model into account. Other weights are frequency weights and do not affect the
simulated values. The weights of `m` do not apply to `newdata`; instead, the weights for
`newdata` can be specified with the keyword argument `weights`. They are required for a
`Binomial` model.

The offset of a `GeneralizedLinearMixedModel` is included in the simulation.
Offsets are not supported for new data.

!!! note
    Note that `simulate!` methods with a `y::AbstractVector` as the first argument
    (besides the RNG) and `simulate` methods return the simulated response. This is
    in contrast to `simulate!` methods with a `m::MixedModel` as the first argument,
    which modify the model's response and return the entire modified model.
    The methods that return the simulated response do not change the parameters of the
    model, even if different values are specified via `β`, `σ` or `θ`.
"""
function simulate!(
    rng::AbstractRNG,
    y::AbstractVector,
    m::LinearMixedModel,
    newdata::Tables.ColumnTable;
    β=fixef(m),
    σ=m.σ,
    θ=m.θ,
    weights=[],
)
    # the easiest thing here is to just assemble a new model and
    # pass that to the other simulate methods....
    # this can probably be made much more efficient
    # (for one thing, this still allocates for the model's response)
    # note that the contrasts get copied over with the formula
    # (as part of the applied schema)
    # contr here are the fast Grouping contrasts
    f, contr = _abstractify_grouping(m.formula)
    mnew = LinearMixedModel(
        f, newdata; contrasts=contr, amalgamate=_isamalgamated(m), weights
    )
    θ = _permuteθ(θ, m, mnew)
    # XXX why not simulate into y instead of simulating into mnew.y and then copying?
    # Well, it turns out that the call to randn!(rng, y)
    # gives different results at the tail end of the array
    # for y <: view(::Matrix{Float64}, :, 3) than y <: Vector{Float64}
    # I don't know why, but this doesn't actually incur an
    # extra computation and gives consistent results at the price
    # of an allocationless copy
    setθ!(mnew, θ)
    _simulate!(rng, mnew.y, mnew, mnew.feterm.x, _repivotβ(β, m, mnew), σ)
    return copy!(y, mnew.y)
end

function simulate!(
    rng::AbstractRNG, y::AbstractVector, m::LinearMixedModel{T}; β=fixef(m), σ=m.σ, θ=m.θ
) where {T}
    β = _pivotbeta(m, β; truncate=true)
    return _withθ(m, θ) do
        return _simulate!(rng, y, m, fullrankx(m), β, σ)
    end
end

# simulate from `m` with its current θ and the fixed-effects contribution `X * β`
function _simulate!(
    rng::AbstractRNG,
    y::AbstractVector,
    m::LinearMixedModel{T},
    X::AbstractMatrix,
    β::AbstractVector,
    σ,
) where {T}
    # initialize y to standard normal
    randn!(rng, y)

    # the variance of an observation with weight w is σ²/w
    isempty(m.sqrtwts) || (y ./= m.sqrtwts)

    # add the unscaled random effects
    for trm in m.reterms
        unscaledre!(rng, y, trm)
    end

    # scale by σ and add fixed-effects contribution
    return mul!(y, X, β, one(T), T(σ))
end

function simulate!(
    rng::AbstractRNG,
    y::AbstractVector,
    m::GeneralizedLinearMixedModel,
    newdata::Tables.ColumnTable;
    β=fixef(m),
    σ=m.σ,
    θ=m.θ,
    weights=[],
)
    # without weights, the new model would be Bernoulli
    if m.resp.d isa Binomial && isempty(weights)
        throw(
            ArgumentError(
                "simulating new data from a Binomial model requires the number of trials, " *
                "specified with the keyword argument `weights`",
            ),
        )
    end
    # the easiest thing here is to just assemble a new model and
    # pass that to the other simulate methods....
    # this can probably be made much more efficient
    # (for one thing, this still allocates for the model's response)
    # note that the contrasts get copied over with the formula
    # (as part of the applied schema)
    # contr here are the fast Grouping contrasts
    f, contr = _abstractify_grouping(m.formula)
    mnew = GeneralizedLinearMixedModel(
        f, newdata, m.resp.d, Link(m.resp);
        contrasts=contr, amalgamate=_isamalgamated(m), weights, weighttype=m.weighttype,
    )
    θ = _permuteθ(θ, m, mnew)
    # XXX why not simulate into y instead of simulating into mnew.y and then copying?
    # Well, it turns out that the call to randn!(rng, y)
    # gives different results at the tail end of the array
    # for y <: view(::Matrix{Float64}, :, 3) than y <: Vector{Float64}
    # I don't know why, but this doesn't actually incur an
    # extra computation and gives consistent results at the price
    # of an allocationless copy
    setθ!(mnew, θ)
    ynew = mnew.resp.y
    η = zero(ynew)
    _simulate!(rng, ynew, η, mnew, mnew.LMM.feterm.x, _repivotβ(β, m, mnew), σ)
    return copy!(y, ynew)
end

function simulate!(
    rng::AbstractRNG,
    y::AbstractVector,
    m::GeneralizedLinearMixedModel{T};
    β=fixef(m),
    σ=m.σ,
    θ=m.θ,
) where {T}
    # make sure both scratch arrays are init'd to zero
    η = zeros(T, size(y))
    copyto!(y, η)
    β = _pivotbeta(m, β; truncate=true)
    return _withθ(m, θ) do
        return _simulate!(rng, y, η, m, fullrankx(m), β, σ)
    end
end

# simulate from `m` with its current θ and the fixed-effects contribution `X * β`
function _simulate!(
    rng::AbstractRNG,
    y::AbstractVector,
    η::AbstractVector,
    m::GeneralizedLinearMixedModel{T},
    X::AbstractMatrix,
    β::AbstractVector,
    σ,
    resp=nothing,
) where {T}
    dispersion_parameter(m) ||
        ismissing(σ) ||
        throw(
            ArgumentError(
                "You must not specify a dispersion parameter for model families without a dispersion parameter"
            ),
        )

    if σ !== missing
        σ = T(σ)
    end

    d = m.resp.d

    # assemble the linear predictor

    # add the unscaled random effects
    @inbounds for trm in m.reterms
        unscaledre!(rng, η, trm)
    end

    # scale the random effects by σ and add the fixed-effects contribution.
    # θ is relative to the scale parameter -- b = σΛu with u ~ N(0, I), i.e.
    # Var(b) = ϕΛΛ' -- so the random effects have to be scaled by σ here just
    # as they are on the LinearMixedModel path.  σ is 1 for families without a
    # dispersion parameter, where `σ` itself is `missing`.
    resc = dispersion_parameter(m) ? σ : one(T)
    mul!(η, X, β, one(T), resc)

    if resp === nothing
        isempty(m.resp.offset) || (η .+= m.resp.offset)
        μ = linkinv.(Link(m), η)
    else
        μ = GLM.updateμ!(resp, η).mu # this adds the offset
    end

    # convert to the distribution / add in noise
    @inbounds for (idx, val) in enumerate(μ)
        n = isempty(m.wt) ? 1 : m.wt[idx]
        # with precision weights, the dispersion of an observation is ϕ / w
        scale = m.weighttype == :precision ? σ / sqrt(T(n)) : σ
        y[idx] = _rand(rng, d, val, scale, n)
    end

    return y
end

function simulate!(rng::AbstractRNG, y::AbstractVector, m::MixedModel, newdata; kwargs...)
    return simulate!(rng, y, m, Tables.columntable(newdata); kwargs...)
end
function simulate!(y::AbstractVector, m::MixedModel, newdata; kwargs...)
    return simulate!(Random.GLOBAL_RNG, y, m, Tables.columntable(newdata); kwargs...)
end

"""
    _repivotβ(β::AbstractVector, m::MixedModel, mnew::MixedModel)

Return the coefficients `β` for `m` in the order of the columns of `mnew.feterm.x`.

The rank and the pivoting of the fixed-effects model matrix depend on the data, so `β`, which
may be specified as for [`simulate!`](@ref), cannot be used with `fullrankx(mnew)`.
The result has an element for each column, including those that are redundant in `mnew`.
The coefficients of the columns that are redundant in `m` are zero.
"""
function _repivotβ(β::AbstractVector, m::MixedModel, mnew::MixedModel)
    βpiv = _pivotbeta(m, β; truncate=false)
    return βpiv[invperm(pivot(m))[pivot(mnew)]]
end

"""
    _withθ(f, m::MixedModel, θ::AbstractVector)

Call `f()` with the covariance parameters of `m` set to `θ` and restore them afterwards.

If `θ` is empty, then the current values are used. Only `θ` and the `λ` of the random-effects
terms are changed; `m.L` is not updated.
"""
function _withθ(f, m::MixedModel, θ::AbstractVector)
    isempty(θ) && return f()
    θold = copy(m.θ)
    length(θ) == length(θold) || throw(
        DimensionMismatch("length(θ) = $(length(θ)) should be $(length(θold))")
    )
    try
        setθ!(m, θ)
        return f()
    finally
        setθ!(m, θold)
    end
end

# whether each grouping factor has only one term, as is always the case for amalgamate=true
_isamalgamated(m::MixedModel) = allunique(fname.(m.reterms))

# sort key to match the random-effects terms of models with the same formula but different data;
# the column names distinguish terms with the same grouping factor for amalgamate=false
_retermkey(trm::AbstractReMat) = (string(fname(trm)), trm.cnames)

"""
    _permuteθ(θ::AbstractVector, m::MixedModel, mnew::MixedModel)

Return `θ`, given in the order used by `m`, in the order used by `mnew`.

`mnew` must have the same random-effects terms as `m`, but these may be in a different
order: they are sorted by their number of random effects, which depends on the data.
The terms are matched by the names of their grouping factor and columns.
"""
function _permuteθ(θ::AbstractVector, m::MixedModel, mnew::MixedModel)
    length(θ) == length(m.θ) || throw(
        DimensionMismatch("length(θ) = $(length(θ)) should be $(length(m.θ))")
    )
    ranks = invperm(sortperm(mnew.reterms; by=_retermkey))
    perm = sortperm(m.reterms; by=_retermkey)[ranks]
    stops = cumsum(nθ.(m.reterms))
    return mapreduce(vcat, perm) do i
        return θ[(stops[i] - nθ(m.reterms[i]) + 1):stops[i]]
    end
end

"""
    unscaledre!(y::AbstractVector{T}, M::ReMat{T}) where {T}
    unscaledre!(rng::AbstractRNG, y::AbstractVector{T}, M::ReMat{T}) where {T}

Add unscaled random effects simulated from `M` to `y`.

These are unscaled random effects (i.e. they incorporate λ but not σ) because
the scaling is done after the per-observation noise is added as a standard normal.
"""
function unscaledre! end

function unscaledre!(rng::AbstractRNG, y::AbstractVector{T}, A::ReMat{T,S}) where {T,S}
    return mul!(y, A, vec(lmul!(A.λ, randn(rng, S, nlevs(A)))), one(T), one(T))
end

function unscaledre!(rng::AbstractRNG, y::AbstractVector{T}, A::ReMat{T,1}) where {T}
    return mul!(y, A, lmul!(first(A.λ), randn(rng, nlevs(A))), one(T), one(T))
end

unscaledre!(y::AbstractVector, A::ReMat) = unscaledre!(Random.GLOBAL_RNG, y, A)
