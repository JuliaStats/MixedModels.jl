# Analytic gradient of the Laplace approximation to the deviance of a
# GeneralizedLinearMixedModel
#
# The objective is
#
#   f = Σᵢ dᵢ(ηᵢ) + ‖u‖² + log|M|,   M = Λ'Z'WZΛ + I,   η = Xβ + ZΛu,
#
# where dᵢ are the squared deviance residuals and W = diag(w) are the working weights.  It is
# evaluated at the conditional modes u = ũ(β, θ), which minimize the penalized deviance
# Σᵢ dᵢ + ‖u‖², or, for `fast=true`, at the joint minimizer (ũ(θ), β̃(θ)).
#
# With the score s = -½ ∂d/∂η, the derivatives of f have three sources:
#
#   1. the penalized deviance.  It is stationary in u, so only its direct dependence on
#      the parameters through η contributes: -2s'(∂η/∂p at fixed u).
#   2. log|M| at fixed W.  This is the gradient of the ML objective of a linear mixed model
#      without the contribution of the response, see `_accumgradient!`.
#   3. log|M| through W, which depends on all the parameters and on ũ through η:
#      c'(dη/dp) with cᵢ = hᵢ ∂log wᵢ/∂ηᵢ, where h = diag(W^½ ZΛ M⁻¹ Λ'Z'W^½) are the
#      leverages of the random effects.
#
# The term dη/dp in 3. includes the change in ũ.  Differentiating the stationarity condition
# Λ'Z's = u shows that this requires solves with H = Λ'Z'W₀ZΛ + I, where W₀ = -∂s/∂η are
# the observed (rather than expected) information weights.  As only the inner product with c
# is needed, one adjoint solve H v = Λ'Z'c serves all the parameters.

#####
##### leverages of the random effects
#####

"""
    _releverage!(h, ZΛ, w::GradientWorkspace, m::LinearMixedModel)

Overwrite `h` with the diagonal of `√W ZΛ (Λ'Z'WZΛ + I)⁻¹ Λ'Z' √W`.

Unlike [`leverage`](@ref), this does not include the contribution of the fixed effects.
`w` must have been constructed with `store_scalar=true` and hold the blocks of
`S = (Λ'Z'WZΛ + I)⁻¹`, i.e. `_accumgradient!(w, m, 0, 0)` must have been called at the
current values of `m`.
`ZΛ` is a vector of matrices of the same sizes as the `wtz` fields of the random-effects
terms, which are overwritten with the rows of `√W ZΛ`.
"""
function _releverage!(
    h::Vector{T}, ZΛ::Vector{Matrix{T}}, w::GradientWorkspace{T}, m::LinearMixedModel{T}
) where {T}
    (; reterms, Anzidx) = m
    for (zλ, rt) in zip(ZΛ, reterms)
        mul!(zλ, rt.λ', rt.wtz)
    end
    fill!(h, zero(T))
    for b in eachindex(reterms)
        _addleverage!(h, w.S[b, b], ZΛ[b], reterms[b])
        for r in (b + 1):length(reterms)
            _addleverage!(
                h, w.S[r, b], ZΛ[r], ZΛ[b], reterms[r], reterms[b], Anzidx[block(r, b)]
            )
        end
    end
    return h
end

# contribution z'S[l,l]z of a diagonal block, where l is the level for the observation
function _addleverage!(h::Vector{T}, S::Diagonal{T}, z::Matrix{T}, rt::ReMat{T,1}) where {T}
    d = S.diag
    @inbounds for (i, l) in enumerate(rt.refs)
        h[i] += abs2(z[1, i]) * d[l]
    end
    return h
end

function _addleverage!(
    h::Vector{T}, S::UniformBlockDiagonal{T}, z::Matrix{T}, rt::ReMat{T,K}
) where {T,K}
    dat = S.data
    @inbounds for (i, l) in enumerate(rt.refs)
        acc = zero(T)
        for b in 1:K, a in 1:K
            acc += z[a, i] * dat[a, b, l] * z[b, i]
        end
        h[i] += acc
    end
    return h
end

# contribution 2 zᵣ'S[lᵣ,l_b]z_b of an off-diagonal block, which occurs twice in the
# symmetric S
function _addleverage!(
    h::Vector{T}, S::Matrix{T}, zr::Matrix{T}, zb::Matrix{T},
    rtr::ReMat{T,Kr}, rtb::ReMat{T,Kb}, ::Vector{Int32},
) where {T,Kr,Kb}
    refsr, refsb = rtr.refs, rtb.refs
    @inbounds for i in eachindex(h, refsr, refsb)
        roff = (Int(refsr[i]) - 1) * Kr
        boff = (Int(refsb[i]) - 1) * Kb
        acc = zero(T)
        for b in 1:Kb, a in 1:Kr
            acc += zr[a, i] * S[roff + a, boff + b] * zb[b, i]
        end
        h[i] += 2 * acc
    end
    return h
end

# the pattern of a sparse S block is that of the A block, so the cached positions of the
# observations in the latter, when available, apply to the former
function _addleverage!(
    h::Vector{T}, S::SparseMatrixCSC{T}, zr::Matrix{T}, zb::Matrix{T},
    rtr::ReMat{T,Kr}, rtb::ReMat{T,Kb}, nzidx::Vector{Int32},
) where {T,Kr,Kb}
    refsr, refsb = rtr.refs, rtb.refs
    nz = nonzeros(S)
    cached = !isempty(nzidx)
    @inbounds for i in eachindex(h, refsr, refsb)
        acc = zero(T)
        for b in 1:Kb
            pos = if cached
                Int(nzidx[(i - 1) * Kb + b])
            else
                Int(_nzpos(S, refsr[i], refsb[i], b, Kr, Kb))
            end
            for a in 1:Kr
                acc += zr[a, i] * nz[pos + a - 1] * zb[b, i]
            end
        end
        h[i] += 2 * acc
    end
    return h
end

#####
##### derivatives of the working weights
#####

"""
    _dlogmueta(l::GLM.Link, η, μ, omμ)

Return `∂log|dμ/dη|/∂η`, i.e. `(d²μ/dη²) / (dμ/dη)`, for the link `l`.

`μ` and `omμ` are the inverse link at `η` and, for links to the unit interval, `1 - μ`.
"""
function _dlogmueta(l::GLM.Link, η, μ, omμ)
    throw(ArgumentError("the analytic gradient is not available for the link $(typeof(l))"))
end

_dlogmueta(::GLM.CauchitLink, η, μ, omμ) = -2 * η / (1 + abs2(η))
_dlogmueta(::GLM.CloglogLink, η, μ, omμ) = -expm1(η)
_dlogmueta(::GLM.IdentityLink, η, μ, omμ) = zero(η)
_dlogmueta(::GLM.InverseLink, η, μ, omμ) = -2 / η
_dlogmueta(::GLM.InverseSquareLink, η, μ, omμ) = -3 / (2 * η)
_dlogmueta(::GLM.LogitLink, η, μ, omμ) = omμ - μ
_dlogmueta(::GLM.LogLink, η, μ, omμ) = one(η)
_dlogmueta(l::GLM.NegativeBinomialLink, η, μ, omμ) = 1 + 2 * μ / oftype(μ, l.θ)
_dlogmueta(::GLM.ProbitLink, η, μ, omμ) = -η
_dlogmueta(::GLM.SqrtLink, η, μ, omμ) = inv(η)

function _dlogmueta(l::GLM.PowerLink, η, μ, omμ)
    # λ = 0 is the log link
    return iszero(l.λ) ? one(η) : oftype(η, inv(l.λ) - 1) / η
end

"""
    _dlogvar(d::Distribution, μ, omμ)

Return `V'(μ) / V(μ)` for the variance function `V` of the distribution `d`, see `GLM.glmvar`.

`omμ` is `1 - μ` for the `Bernoulli` and `Binomial` distributions and ignored otherwise.
"""
function _dlogvar(d::Distribution, μ, omμ)
    throw(
        ArgumentError(
            "the analytic gradient is not available for the distribution $(typeof(d))"
        ),
    )
end

_dlogvar(::Union{Bernoulli,Binomial}, μ, omμ) = inv(μ) - inv(omμ)
_dlogvar(::Gamma, μ, omμ) = 2 / μ
_dlogvar(::Geometric, μ, omμ) = inv(μ) + inv(1 + μ)
_dlogvar(::InverseGaussian, μ, omμ) = 3 / μ
_dlogvar(d::NegativeBinomial, μ, omμ) = inv(μ) + inv(oftype(μ, d.r) + μ)
_dlogvar(::Normal, μ, omμ) = zero(μ)
_dlogvar(::Poisson, μ, omμ) = inv(μ)

"""
    _linkderivs!(score, dlogw, wobs, r::GLM.GlmResp)

Overwrite the first three arguments with derivatives with respect to the linear predictor
at the current state of `r`:

- `score`: `s = w * (y - μ) / (dμ/dη)`, minus one half the derivative of the squared
  deviance residuals
- `dlogw`: `∂log(w)/∂η` for the working weights `w`
- `wobs`: `-∂s/∂η`, the observed information, which is equal to `w` (the expected information)
  for the canonical link

All three include the prior weights, which cancel in `dlogw`.
"""
function _linkderivs!(
    score::Vector{T}, dlogw::Vector{T}, wobs::Vector{T}, r::GLM.GlmResp
) where {T}
    return _linkderivs!(score, dlogw, wobs, r.d, r.link, r.eta, r.wrkwt, r.wrkresid)
end

# function barrier: the type of the `resp` field of a GLMM is not concrete
function _linkderivs!(
    score::Vector{T}, dlogw::Vector{T}, wobs::Vector{T}, d::Distribution, l::GLM.Link,
    eta::Vector{T}, wrkwt::Vector{T}, wrkresid::Vector{T},
) where {T}
    @inbounds for i in eachindex(score, dlogw, wobs, eta, wrkwt, wrkresid)
        η = eta[i]
        w = wrkwt[i]
        s = w * wrkresid[i]
        μ, dμdη, omμ = GLM.inverselink(l, η)
        κ = _dlogmueta(l, η, μ, omμ)
        # w = (dμ/dη)² / V(μ) and s = (y - μ) (dμ/dη) / V(μ), where dμ/dη ∝ V(μ) and hence
        # κ = ν for the canonical link.  The derivative of log V(μ) is not finite when μ
        # or 1 - μ underflows; w is then negligible and any finite value will do.
        ν = _dlogvar(d, μ, omμ) * dμdη
        ν = ifelse(isfinite(ν), ν, κ)
        score[i] = s
        dlogw[i] = 2 * κ - ν
        wobs[i] = w - s * (κ - ν)
    end
    return nothing
end

#####
##### solves with the blocked Cholesky factor
#####

_lowertri(L::Union{Diagonal,TriangularRFP,LowerTriangular}) = L
_lowertri(L::AbstractMatrix) = LowerTriangular(L)

"""
    _solveLLt!(v::Vector, m::LinearMixedModel, blocks)

Overwrite `v` with the solution `x` of `L L' x = v`, where `L` is the current Cholesky factor.

`blocks` is a vector of the index ranges of the random-effects terms in `v`, optionally
followed by that of the fixed effects.  Without the latter, only the random-effects blocks
of `L` are used, i.e. the matrix of the system is `Λ'Z'WZΛ + I`.
"""
function _solveLLt!(
    v::Vector{T}, m::LinearMixedModel{T}, blocks::Vector{UnitRange{Int}}
) where {T}
    nb = length(blocks)
    for i in 1:nb
        vi = view(v, blocks[i])
        for j in 1:(i - 1)
            mul!(vi, _Lblock(m, i, j, length(vi)), view(v, blocks[j]), -one(T), one(T))
        end
        ldiv!(_Ldiag(m, i, length(vi)), vi)
    end
    for i in nb:-1:1
        vi = view(v, blocks[i])
        ldiv!(_Ldiag(m, i, length(vi))', vi)
        for j in 1:(i - 1)
            mul!(view(v, blocks[j]), _Lblock(m, i, j, length(vi))', vi, -one(T), one(T))
        end
    end
    return v
end

# the blocks of L without the row for the response, which is the last row of the last block
# row; `n` is the number of rows to keep
function _Lblock(m::LinearMixedModel, i::Int, j::Int, n::Int)
    Lij = m.L[block(i, j)]
    return i ≤ length(m.reterms) ? _densemat(Lij) : view(Lij, 1:n, :)
end

function _Ldiag(m::LinearMixedModel, i::Int, n::Int)
    Lii = m.L[kp1choose2(i)]
    return i ≤ length(m.reterms) ? _lowertri(Lii) : LowerTriangular(view(Lii, 1:n, 1:n))
end

#####
##### conditional modes
#####

"""
    ModeWorkspace(m::GeneralizedLinearMixedModel; fast=false)

Preallocated storage for solving the stationarity condition of the conditional modes of the
random effects of `m` or, if `fast` is `true`, jointly of the random and fixed effects.

Coefficient vectors, i.e. `x` to `z`, are stored as a single vector, indexed by `blocks`.
"""
struct ModeWorkspace{T<:AbstractFloat}
    fast::Bool
    blocks::Vector{UnitRange{Int}}  # random-effects terms and, if fast, the fixed effects
    score::Vector{T}                # see `_linkderivs!`
    dlogw::Vector{T}
    wobs::Vector{T}
    e::Vector{T}                    # scratch on the scale of the linear predictor
    b::Vector{Matrix{T}}            # scratch: random effects on the original scale
    x::Vector{T}                    # solution
    rhs::Vector{T}                  # right-hand side, overwritten with the residual
    p::Vector{T}                    # search direction
    Hp::Vector{T}
    z::Vector{T}                    # preconditioned residual
end

function ModeWorkspace(m::GeneralizedLinearMixedModel{T}; fast::Bool=false) where {T}
    lens = length.(m.u)
    fast && push!(lens, length(m.β))
    stops = cumsum(lens)
    blocks = [(s - l + 1):s for (s, l) in zip(stops, lens)]
    nvec() = zeros(T, length(m.η))
    qvec() = zeros(T, last(stops))
    return ModeWorkspace{T}(
        fast, blocks, nvec(), nvec(), nvec(), nvec(), similar.(m.b),
        qvec(), qvec(), qvec(), qvec(), qvec(),
    )
end

# overwrite v with [ZΛ]'e or, for fast=true, with [ZΛ X]'e
function _mulZΛXt!(
    v::Vector{T}, w::ModeWorkspace{T}, m::GeneralizedLinearMixedModel{T}, e::Vector{T}
) where {T}
    reterms = m.LMM.reterms
    for (b, rt) in enumerate(reterms)
        vb = reshape(view(v, w.blocks[b]), _kdim(rt), :)
        lmul!(rt.λ', _mulZt!(fill!(vb, zero(T)), rt, e))
    end
    w.fast && mul!(view(v, last(w.blocks)), fullrankx(m)', e)
    return v
end

# accumulate Z'e, with the unweighted Z, into v
function _mulZt!(v::AbstractMatrix{T}, rt::ReMat{T,K}, e::Vector{T}) where {T,K}
    z = rt.z
    @inbounds for (i, l) in enumerate(rt.refs)
        for a in 1:K
            v[a, l] = muladd(z[a, i], e[i], v[a, l])
        end
    end
    return v
end

# overwrite e with [ZΛ]v or, for fast=true, with [ZΛ X]v
function _mulZΛX!(
    e::Vector{T}, w::ModeWorkspace{T}, m::GeneralizedLinearMixedModel{T}, v::Vector{T}
) where {T}
    fill!(e, zero(T))
    for (b, rt) in enumerate(m.LMM.reterms)
        bb = lmul!(rt.λ, copyto!(w.b[b], view(v, w.blocks[b])))
        mul!(e, rt, bb, one(T), one(T))
    end
    w.fast && mul!(e, fullrankx(m), view(v, last(w.blocks)), one(T), one(T))
    return e
end

"""
    _solveobs!(w::ModeWorkspace, m::GeneralizedLinearMixedModel; maxiter=100)

Solve `H x = w.rhs` for `w.x`, where `H = Λ'Z'W₀ZΛ + I` for the observed information weights
`W₀` or, if `w.fast`, the corresponding matrix for `[ZΛ X]`.  `w.rhs` is overwritten.

Return the squared `H`-norm of the solution and whether `H` was found to be positive
definite.  If not, `w.x` holds the last iterate, a direction of descent for `w.rhs` equal
to minus a gradient.

The observed information weights can be negative, so `H` cannot be factored in the same way
as the matrix `LL'`, which uses the expected information.  Instead, this uses conjugate
gradients with `LL'` as the preconditioner.  For the canonical link `H` is `LL'`, if `L` is
up to date, and the solution is exact after one iteration.
"""
function _solveobs!(
    w::ModeWorkspace{T}, m::GeneralizedLinearMixedModel{T}; maxiter::Integer=100
) where {T}
    (; blocks, x, rhs, p, Hp, z, e) = w
    lmm = m.LMM
    nu = last(blocks[length(m.u)])      # number of (spherical) random effects
    fill!(x, zero(T))
    _solveLLt!(copyto!(z, rhs), lmm, blocks)
    copyto!(p, z)
    ρ = dot(rhs, z)
    tol = ρ * eps(T)^(4//3)
    xHx = zero(T)
    for iter in 1:maxiter
        ρ > tol || break
        _mulZΛX!(e, w, m, p)
        e .*= w.wobs
        _mulZΛXt!(Hp, w, m, e)
        @views Hp[1:nu] .+= p[1:nu]
        pHp = dot(p, Hp)
        if !(pHp > zero(T))
            isone(iter) && copyto!(x, p)
            return xHx, false
        end
        α = ρ / pHp
        xHx += α * ρ
        axpy!(α, p, x)
        axpy!(-α, Hp, rhs)
        _solveLLt!(copyto!(z, rhs), lmm, blocks)
        ρ₀, ρ = ρ, dot(rhs, z)
        axpby!(one(T), z, ρ / ρ₀, p)
    end
    return xHx, true
end

function _penalizeddeviance(m::GeneralizedLinearMixedModel{T}) where {T}
    return T(sum(m.resp.devresid) + sum(u -> sum(abs2, u), m.u))
end

"""
    _refinemodes!(w::ModeWorkspace, m::GeneralizedLinearMixedModel; maxiter=20)

Update the conditional modes (jointly with the fixed effects if `w.fast`) by Newton steps
on the penalized deviance, starting from their current values.

[`pirls!`](@ref) stops when the change in the objective is small.  The objective is not
stationary in the conditional modes because of the log-determinant, so for the gradient the
modes themselves have to be accurate.  For non-canonical links, for which PIRLS
converges linearly, they are not at the default tolerances.
"""
function _refinemodes!(
    w::ModeWorkspace{T}, m::GeneralizedLinearMixedModel{T}; maxiter::Integer=20
) where {T}
    (; u, u₀, β, β₀) = m
    moved = false
    pdev = _penalizeddeviance(m)
    # Close to the solution, a step changes the penalized deviance by less than its rounding
    # error, which is up to n * eps relative to the sum.  Such a step must not be rejected.
    rtol = length(m.y) * eps(T)
    for _ in 1:maxiter
        _linkderivs!(w.score, w.dlogw, w.wobs, m.resp)
        _mulZΛXt!(w.rhs, w, m, w.score)
        for (ub, blk) in zip(u, w.blocks)
            view(w.rhs, blk) .-= vec(ub)
        end
        # the squared size of the step in the metric of the problem, which is also the
        # predicted decrease of the penalized deviance.  The objective depends on the modes
        # to first order, so its error is of the order of the square root of the threshold.
        decrement, posdef = _solveobs!(w, m)
        posdef && decrement ≤ eps(T)^(5//4) && break
        copyto!.(u₀, u)
        copyto!(β₀, β)
        step = one(T)
        accepted = false
        for _ in 1:20
            for (ub, u₀b, blk) in zip(u, u₀, w.blocks)
                vec(ub) .= vec(u₀b) .+ step .* view(w.x, blk)
            end
            if w.fast
                β .= β₀ .+ step .* view(w.x, last(w.blocks))
            end
            updateη!(m)
            newpdev = _penalizeddeviance(m)
            if newpdev ≤ pdev + rtol * abs(pdev)
                pdev = newpdev
                accepted = true
                break
            end
            step /= 2
        end
        if !accepted
            copyto!.(u, u₀)
            copyto!(β, β₀)
            updateη!(m)
            break
        end
        moved = true
        # Newton's method converges quadratically, so the error after this step is of the
        # order of the squared size of the step, with a constant that can be larger than one
        posdef && isone(step) && decrement ≤ eps(T)^(3//4) && break
    end
    # install the working weights and update L
    moved && deviance!(m)
    return m
end

#####
##### gradient of the objective
#####

"""
    GLMMGradientWorkspace(m::GeneralizedLinearMixedModel; fast=false)

Preallocated storage for evaluating the gradient of the objective of `m` with respect to
`θ`, if `fast` is `true`, or `[β; θ]`, if it is `false`.
"""
struct GLMMGradientWorkspace{T<:AbstractFloat}
    lmm::GradientWorkspace{T}
    modes::ModeWorkspace{T}
    ZΛ::Vector{Matrix{T}}     # weighted, see `_releverage!`
    c::Vector{T}              # derivative of the log-determinant with respect to η
    ZtE::Vector{Matrix{T}}    # scratch for Z'e
end

function GLMMGradientWorkspace(
    m::GeneralizedLinearMixedModel{T}; fast::Bool=false
) where {T}
    return GLMMGradientWorkspace{T}(
        GradientWorkspace(m.LMM; store_scalar=true),
        ModeWorkspace(m; fast),
        [similar(rt.wtz) for rt in m.LMM.reterms],
        similar(m.η),
        similar.(m.b),
    )
end

"""
    objective_gradient!(g::AbstractVector{T}, m::GeneralizedLinearMixedModel{T}; fast=false)
    objective_gradient!(g::AbstractVector{T}, m::GeneralizedLinearMixedModel{T},
                        x::AbstractVector{T}; fast=false)

Overwrite `g` with the gradient of the Laplace approximation to the deviance of `m` and
return the value of the latter.

As for the objective used in [`fit!`](@ref), the parameter vector `x` is `[β; θ]` when
`fast` is `false` and `θ` when `fast` is `true`.  In the latter case the fixed effects are
determined together with the conditional modes of the random effects and the gradient
takes their dependence on `θ` into account.

The method with `x` installs these parameter values and runs [`pirls!`](@ref) first; the
other method evaluates at the current parameter values of `m`.  Both then refine the
conditional modes (and the fixed effects, if `fast` is `true`) by Newton's method, because
the gradient is more sensitive than the objective to errors in them.  The returned value may
therefore differ slightly from the [`deviance`](@ref) after `pirls!` alone.

The gradient is evaluated analytically.  It is not available for adaptive Gauss-Hermite
quadrature, i.e. `nAGQ > 1`.
"""
function objective_gradient!(
    g::AbstractVector{T}, m::GeneralizedLinearMixedModel{T}; fast::Bool=false
) where {T}
    return objective_gradient!(GLMMGradientWorkspace(m; fast), g, m)
end

function objective_gradient!(
    g::AbstractVector{T}, m::GeneralizedLinearMixedModel{T}, x::AbstractVector{T};
    fast::Bool=false,
) where {T}
    return objective_gradient!(GLMMGradientWorkspace(m; fast), g, m, x)
end

function objective_gradient!(
    w::GLMMGradientWorkspace{T}, g::AbstractVector{T}, m::GeneralizedLinearMixedModel{T},
    x::AbstractVector{T},
) where {T}
    _check_gradient_length(w, m, x, "x")
    _refined_objective!(w.modes, m, x)
    return objective_gradient!(w, g, m)
end

# the objective at x, evaluated at the refined conditional modes
function _refined_objective!(
    w::ModeWorkspace{T}, m::GeneralizedLinearMixedModel{T}, x::AbstractVector{T}, nAGQ=1
) where {T}
    w.fast ? setθ!(m, x) : setβθ!(m, x)
    return deviance(_refinemodes!(w, pirls!(m, w.fast)), nAGQ)
end

function _check_gradient_length(
    w::GLMMGradientWorkspace, m::GeneralizedLinearMixedModel, v::AbstractVector, name
)
    n = length(m.θ) + (w.modes.fast ? 0 : length(m.β))
    length(v) == n ||
        throw(DimensionMismatch("length($name) = $(length(v)) should be $n"))
    return nothing
end

function objective_gradient!(
    w::GLMMGradientWorkspace{T}, g::AbstractVector{T}, m::GeneralizedLinearMixedModel{T}
) where {T}
    _check_gradient_length(w, m, g, "g")
    (; modes, c) = w
    (; score, dlogw, wobs, e, x, rhs, blocks, fast) = modes
    lmm = m.LMM
    _refinemodes!(modes, m)
    _linkderivs!(score, dlogw, wobs, m.resp)
    # log-determinant at fixed working weights
    _accumgradient!(w.lmm, lmm, zero(T), zero(T))
    # its derivative with respect to η through the working weights
    _releverage!(c, w.ZΛ, w.lmm, lmm)
    c .*= dlogw
    # adjoint solve for the dependence of the conditional modes on the parameters
    _mulZΛXt!(rhs, modes, m, c)
    _, posdef = _solveobs!(modes, m)
    posdef || throw(PosDefException(1))
    # the total derivative with respect to η
    _mulZΛX!(e, modes, m, x)
    @. e = c - 2 * score - wobs * e
    nβ = fast ? 0 : length(m.β)
    fast || mul!(view(g, 1:nβ), fullrankx(m)', e)
    # Λ enters through ZΛu, twice: directly and in the stationarity condition Λ'Z's = u
    for (b, rt) in enumerate(lmm.reterms)
        G = rmul!(w.lmm.G[b], 2)
        Zte = _mulZt!(fill!(w.ZtE[b], zero(T)), rt, e)
        mul!(G, Zte, m.u[b]', one(T), one(T))
        Zts = _mulZt!(fill!(w.ZtE[b], zero(T)), rt, score)
        mul!(G, Zts, reshape(view(x, blocks[b]), size(Zts))', one(T), one(T))
    end
    for (p, (b, i, j)) in enumerate(lmm.parmap)
        g[nβ + p] = w.lmm.G[b][i, j]
    end
    return deviance(m, 1)
end

"""
    _paramscale(m::GeneralizedLinearMixedModel)

Return the scale of each element of `[β; θ]`: the inverse of the root mean square of the
column of the model matrix for `β` and one for `θ`.
"""
function _paramscale(m::GeneralizedLinearMixedModel{T}) where {T}
    X = fullrankx(m)
    rms = [sqrt(sum(abs2, c) / length(c)) for c in eachcol(X)]
    return [ifelse.(iszero.(rms), one(T), inv.(rms)); ones(T, length(m.θ))]
end
