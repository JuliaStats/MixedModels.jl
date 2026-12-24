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
