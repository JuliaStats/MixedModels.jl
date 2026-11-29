# Analytic gradient of the LMM objective

MixedModels evaluates the gradient of the profiled objective of a `LinearMixedModel`
(the deviance, or the REML criterion) with respect to the covariance parameters $\theta$
analytically, in `src/gradient.jl`. The gradient lets the gradient-based optimizers
(`:LD_LBFGS`, `:LD_MMA`, `:LD_SLSQP`) be used in `fit`, which on models with many
covariance parameters need far fewer objective evaluations than the derivative-free
default.

The approach in brief: the objective depends on $\theta$ only through the logarithms of
the diagonal elements of the blocked Cholesky factor $L$ (§1). Differentiating
$\Omega = LL^\top$ turns each gradient component into a trace (§2) that is the inner
product of a derivative matrix $\dot\Omega_p$ with a single matrix $S$ shared by all
parameters (§3). $\dot\Omega_p$ is sparse and never formed: its contraction with $S$
reduces to small per-term matrix products (§4). The cost is dominated by computing the
needed blocks of $L^{-1}$ and $S$, which exploits the block structure of $L$ (§5).

**Notation.** $\Omega = L L^\top$ is the blocked lower-Cholesky factorization of the
penalized augmented cross-product that MixedModels factors, $A$ is the blocked
cross-product matrix before penalization, $\theta$ is the covariance parameter vector,
and $\Lambda_b(\theta)$ is the relative covariance factor of random-effects term $b$.
With $k$ random-effects terms, block $k+1$ (written `nb`) is the combined $[X\ y]$
fixed-effects/response block. Square brackets index blocks, e.g. $L[r,c]$.

---

## 1. The objective as a function of $\log L_{jj}$

For both the ML and REML criteria, with $\sigma$ either profiled out or fixed, the gradient has the form

$$
\frac{\partial\,\text{obj}}{\partial\theta_p} \;=\; 2\sum_j w_j\, \frac{\partial \log L_{jj}}{\partial\theta_p},
$$

with weights $w_j$ set by the criterion and by whether $\sigma$ is fixed.
With $\sigma$ profiled out the objective itself is affine in $\log L_{jj}$, $\text{obj} = 2\sum_j w_j \log L_{jj} + \text{const}$, with constant weights.
With $\sigma$ fixed only the gradient has this form, and the $\ell_{yy}$ weight depends on $\theta$.
The gradient computation is the same in every case; only the weight vector $w$ changes.

Let $r^2$ (`pwrss`) be the penalized residual sum of squares. In the augmented
factorization $r^2 = \ell_{yy}^2$, where $\ell_{yy} = L_{nb,nb}[\text{last}]$ is the
trailing diagonal entry of $L$. The log-determinant of the random-effects portion is
$2\sum_{j\in\text{RE}} \log L_{jj}$, and of the fixed-effects portion (the $R_X$ block)
$2\sum_{j\in\text{FE}} \log L_{jj}$.

*ML*, profiled over $\sigma$ with $\hat\sigma^2 = r^2/n$:

$$
\text{obj}_{\text{ML}}
= 2\!\!\sum_{j\in\text{RE}}\!\! \log L_{jj} \;+\; n\bigl(1 + \log(2\pi\hat\sigma^2)\bigr)
= 2\!\!\sum_{j\in\text{RE}}\!\! \log L_{jj} \;+\; 2n\log \ell_{yy} \;+\; \text{const},
$$

using $n\log\hat\sigma^2 = n\log(r^2/n) = 2n\log\ell_{yy} + \text{const}$. So
$w_j = 1$ on RE rows, $w_j = 0$ on FE rows, $w = n$ on the $\ell_{yy}$ row.

*REML*, with $s^2 = r^2/(n-p)$:

$$
\text{obj}_{\text{REML}}
= 2\!\!\sum_{j\in\text{RE}}\!\! \log L_{jj}
+ 2\!\!\sum_{j\in\text{FE}}\!\! \log L_{jj}
+ 2(n-p)\log \ell_{yy} + \text{const}.
$$

So $w_j = 1$ on RE **and** FE rows, $w = n-p$ on the $\ell_{yy}$ row.

When $\sigma$ is fixed (not profiled), the residual term is $r^2/\sigma^2$ rather than a log, but its derivative is still expressible through $\log\ell_{yy}$:

$$
\frac{\partial}{\partial\theta_p}\!\left(\frac{r^2}{\sigma^2}\right)
= \frac{1}{\sigma^2}\,\frac{\partial \ell_{yy}^2}{\partial\theta_p}
= \frac{2\ell_{yy}}{\sigma^2}\,\frac{\partial \ell_{yy}}{\partial\theta_p}
= \frac{2\,r^2}{\sigma^2}\,\frac{\partial \log\ell_{yy}}{\partial\theta_p}.
$$

So the $\ell_{yy}$ weight is $w = r^2/\sigma^2$, and the fixed-effects weights are unchanged: $0$ for ML, $1$ for REML.

In code, `_yweight` returns the $\ell_{yy}$ weight: `ssqdenom` ($n$ for ML, $n-p$ for REML) with $\sigma$ profiled out, and $\text{pwrss}/\sigma^2$ with $\sigma$ fixed.
`wx` is the fixed-effects weight ($1$ for REML, $0$ for ML).

---

## 2. From $\log L_{jj}$ to a trace

Following Murray (2016, arXiv:1602.07527), differentiate $\Omega = LL^\top$ with respect
to a scalar $\theta_p$:

$$
\dot\Omega = \dot L L^\top + L \dot L^\top
\;\;\Longrightarrow\;\;
L^{-1}\dot\Omega L^{-\top} = L^{-1}\dot L + (L^{-1}\dot L)^\top = M + M^\top,
\quad M := L^{-1}\dot L .
$$

$L$ and $\dot L$ are lower triangular, so $M$ is lower triangular and
$M_{jj} = \dot L_{jj}/L_{jj} = \partial_p \log L_{jj}$. Hence the diagonal of the
symmetric matrix $M + M^\top$ is

$$
\bigl[L^{-1}\dot\Omega_p L^{-\top}\bigr]_{jj} = 2\,\partial_p \log L_{jj}.
$$

Combining with §1,

$$
\boxed{\;\frac{\partial\,\text{obj}}{\partial\theta_p}
= \sum_j w_j \bigl[L^{-1}\dot\Omega_p L^{-\top}\bigr]_{jj}
= \operatorname{tr}\!\bigl(W\,L^{-1}\dot\Omega_p L^{-\top}\bigr),\quad W=\operatorname{diag}(w).\;}
\tag{$\star$}
$$

---

## 3. One matrix $S$ for all parameters

Evaluated literally, $(\star)$ needs a two-sided blocked triangular solve
$L^{-1}\dot\Omega_p L^{-\top}$ for each of the $P$ parameters. Moving the weight matrix
through the trace by cyclic invariance avoids this:

$$
\operatorname{tr}\!\bigl(W L^{-1}\dot\Omega_p L^{-\top}\bigr)
= \operatorname{tr}\!\bigl(\underbrace{L^{-\top} W L^{-1}}_{=:S}\,\dot\Omega_p\bigr)
= \langle S, \dot\Omega_p\rangle,
\qquad S = X^\top W X,\ \ X := L^{-1},
$$

with $\langle A,B\rangle = \sum_{ij}A_{ij}B_{ij}$ (both operands symmetric). **$S$ does not
depend on $p$.** So $X = L^{-1}$ is formed once, the blocks of $S = X^\top W X$ that the
contraction touches are formed once, and the whole gradient follows from contracting the
sparse $\dot\Omega_p$ against $S$.

Blockwise, since $X$ is lower triangular,

$$
S[r,b] = \sum_{s \ge \max(r,b)} X[s,r]^\top W_s\, X[s,b].
$$

`src/gradient.jl` is therefore organized around a `GradientWorkspace` holding the lower
blocks of $X$ and the needed blocks of $S$. One evaluation costs one blocked inverse plus
one contraction per nonzero block pair of $A$, independent of $P$ (§4).

---

## 4. $\dot\Omega_p$ is sparse; the contraction is a small matrix product

Let `parmap[p] = (b,i,j)`, i.e. $\theta_p$ is entry $(i,j)$ of $\Lambda_b$, so
$\partial\Lambda_b/\partial\theta_p = E_{ij}$ (the single-entry indicator) and every other
$\Lambda$ is constant. The system blocks are $\Omega[r,c] = \Lambda_r^\top A[r,c]\Lambda_c$
(with $\Lambda_{nb}=I$ for the $[X\,y]$ block, and a constant $+I$ on the RE diagonal
blocks whose derivative vanishes). Therefore $\dot\Omega_p$ is supported on block row and
column $b$; in the lower triangle,

$$
\begin{aligned}
\dot\Omega_p[b,b] &= E_{ij}^\top A[b,b]\Lambda_b + \Lambda_b^\top A[b,b] E_{ij}, \\
\dot\Omega_p[r,b] &= \Lambda_r^\top A[r,b]\,E_{ij} && (r>b,\ \text{including } r = nb), \\
\dot\Omega_p[b,c] &= E_{ij}^\top A[b,c]\,\Lambda_c && (c<b).
\end{aligned}
$$

**Each block contributes one entry of a $k_b\times k_b$ matrix.** With $C_1 := \Lambda_r^\top A[r,b]$,
the matrix $C_1 E_{ij}$ has its $j$-th column equal to the $i$-th column of $C_1$ and is
zero elsewhere, so

$$
\langle S[r,b],\, C_1 E_{ij}\rangle = \sum_a S[r,b]_{a j}\,(C_1)_{a i} = \bigl(C_1^\top S[r,b]\bigr)_{ij}.
$$

Likewise, with $C_2 := A[b,c]\Lambda_c$, the matrix $E_{ij}^\top C_2$ has its $j$-th row
equal to the $i$-th row of $C_2$, so
$\langle S[b,c],\, E_{ij}^\top C_2\rangle = \bigl(C_2\, S[b,c]^\top\bigr)_{ij}$.

The same $k_b\times k_b$ matrix serves **all parameters of term $b$ at once**. Collect
every contribution touching term $b$ into an accumulator

$$
G_b \;=\; (\Lambda_b^\top A[b,b])^\top S[b,b]
\;+\; \sum_{r>b}(\Lambda_r^\top A[r,b])^\top S[r,b]
\;+\; \sum_{c<b} A[b,c]\Lambda_c\, S[b,c]^\top .
$$

**The factor of 2.** For the diagonal block, using symmetry of $S$ and $A[b,b]$,

$$
\langle S[b,b],\dot\Omega_p[b,b]\rangle
= \langle S, E_{ij}^\top A\Lambda_b\rangle + \langle S,\Lambda_b^\top A E_{ij}\rangle
= 2\bigl((\Lambda_b^\top A[b,b])^\top S[b,b]\bigr)_{ij}.
$$

Each off-diagonal block appears twice in the symmetric trace, at $(r,b)$ and $(b,r)$,
again contributing a factor 2. Hence

$$
\frac{\partial\,\text{obj}}{\partial\theta_p} = 2\,G_b[i,j],
$$

which is `g[p] = 2 * w.G[b][i,j]`. Each off-diagonal pair $(r,b)$, $r>b$, updates both
accumulators: $G_b$ from $C_1 = \Lambda_r^\top A[r,b]$ and $G_r$ from
$C_2 = A[r,b]\Lambda_b$ (the $c<b$ case with $r$ in the role of $b$). The sum over the
levels of a grouping factor is a face-by-face loop (`_facecontract!` /
`_facecontract_rows!`), so $\dot\Omega_p$ is never materialized.

---

## 5. Computing $X$ and $S$ efficiently

Almost all of the work is in forming the lower blocks of $X$ (`_invL!`) and the entries
of $S$ that §4 reads. Both follow the block structure of $L$ and $A$.

1. **Diagonal blocks first.** The diagonal blocks of $X$ are the inverses of those of
   $L$, computed by `trtri` (or `tftri` for blocks in rectangular full packed storage),
   which needs a third of the flops of a triangular solve against the identity. Each
   off-diagonal block then follows from the blocked forward recurrence
   $X[r,c] = -L[r,r]^{-1}\sum_{s=c}^{r-1} L[r,s]\,X[s,c]$.
2. **Structure-mirroring $X$.** The blocks of $X$ keep the types of the blocks of $L$:
   `Diagonal`/`UniformBlockDiagonal` diagonal blocks stay block diagonal, RFP diagonal
   blocks are inverted in packed storage, and for nested grouping factors the off-diagonal
   blocks are `SparseMatrixCSC` sharing the pattern of $L$. The workspace is then of the
   order of $L$ itself; a dense $X[1,1]$ for fggk21 ($q_1 = 541475$) would need 2.3 PB.
   Models with two large *crossed* grouping factors still need dense off-diagonal blocks.
3. **Sparse right-hand side for $X[c+1,c]$** (`_trimulsp!`, flag `sparserhs`). When
   $-L[c+1,c]X[c,c]$ is sparse (density at most 3%, e.g. the second of two crossed scalar
   factors), $X[c+1,c] = X[c+1,c+1]\,(-L[c+1,c]X[c,c])$ is formed as a dense-triangular ×
   sparse product, at a cost proportional to the nonzeros, rather than as a triangular
   solve against the densified right-hand side. On insteval this takes the gradient from
   169 ms to 70 ms (single-threaded BLAS).
4. **Selected entries of $S$.** Each off-diagonal pair $(r,b)$ is assigned a route at
   workspace construction (`path`):
   - `:scalar` (`_scalarpair!`): two scalar terms with sparse $A[r,b]$; only the entries
     of $S[r,b]$ on the pattern of $A$ are evaluated, and accumulated directly without a
     buffer.
   - `:scalar3`: as `:scalar`, but when $L[r,r]$ is dense and $A[r,b]$ has density above
     3%, the dominant $s=r$ term (bandwidth-bound BLAS-1 column dot products) is evaluated
     by panelled BLAS-3 products, `GRAD_PANEL` = 128 columns at a time
     (`_crossacc_blas3!`).
   - `:selected` (`_selectedpair!`): sparse $A[r,b]$ between terms of any dimension; the
     entries of $S$ on the pattern of $A$ go into a sparse buffer that is contracted
     blockwise against $A$.
   - `:dense` (`_densepair!`): dense $A[r,b]$; dense $S$, $C_1$ and $C_2$ blocks.
5. **Statically sized kernels.** The face and block products are $k\times k$ for the
   term dimension $k$, far too small for a BLAS call to pay off; `SMatrix` register
   kernels replace the per-face `mul!` calls up to `GRAD_STATIC_K` $= 8$ (and, for
   `_facecontract!`, `GRAD_STATIC_ROWS`). The cutoff was originally 4, on the
   assumption that wider terms do not occur in practice. They do: mrk17 has $k = 6$, and
   the fggk21 models have $k = 5$ (`Child`) and $k = 7$ (`School`). Raising the cutoff
   to 8 speeds up a gradient evaluation on those models (Julia 1.10, 1 BLAS thread,
   evaluation at the LBFGS optimum):

   | model | term dimensions | ∇, cutoff 4 (ms) | ∇, cutoff 8 (ms) | speed-up |
   |---|---|--:|--:|--:|
   | kb07 | 4, 4 | 1.12 | 1.12 | 1.00× |
   | mrk17 | 5, 6 | 41.0 | 40.8 | 1.01× |
   | fggk21s_child | 5 | 6.32 | 5.23 | 1.21× |
   | fggk21s_cpx | 5, 7 | 14.78 | 11.61 | 1.27× |
   | fggk21_zcp | 7 | 1.64 | 1.53 | 1.07× |
   | fggk21_cpx | 7 | 2.06 | 1.71 | 1.20× |

   On mrk17 the face loops are evidently a negligible share of an evaluation.

   FixedSizeArrays.jl is not a substitute for these kernels. In isolated
   kernels (1 BLAS thread, Julia 1.10 and 1.12):
   - storing the operands as `FixedSizeArray` instead of `Array` changes nothing beyond
     noise (±3%);
   - `FixedSizeArrayDims` with a static $k$ is at most 7% faster for the Gram of dense
     rows, and 1.8–2.2× slower than `SMatrix` for the per-face products at $k \ge 4$;
   - a heap-allocated `FixedSizeMatrix` accumulator per face is 7× slower.

   The arrays are mutable and live on the heap, and LinearAlgebra has no unrolled small
   products for them.

   `@simd` does not help either. Adding it to the eight floating-point reductions in
   these kernels left every gradient bitwise identical on 13 models, so the compiler
   vectorized nothing new. The loops that carry an `SMatrix` accumulator over rows are
   already vectorized within the $k\times k$ block, and LLVM does not vectorize them
   across rows. The fixed-effects correction loops run over at most $p$ rows. The
   sparse `_selacc!` loops read through an index vector. Rewriting the three row-wise
   `SMatrix` kernels (`_gramfaces_acc!` for dense and sparse $X$, `_facecontract!`) as
   column-order dot products with `@simd` does vectorize. In isolation the dense Gram
   kernel becomes 1.5–2.4× faster for $k = 2$–$7$, but a whole gradient evaluation gains only 1–3%, and 10% on
   fggk21s_child (fastest of two runs, Julia 1.10, 1 BLAS thread):

   | model | baseline (ms) | `@simd` + column order (ms) | speed-up |
   |---|--:|--:|--:|
   | kb07 | 1.07 | 1.04 | 1.03× |
   | kwdyz11 | 22.62 | 22.16 | 1.02× |
   | mrk17 | 39.46 | 39.05 | 1.01× |
   | d3 | 14.80 | 14.47 | 1.02× |
   | fggk21s_child | 5.08 | 4.62 | 1.10× |
   | fggk21s_cpx | 11.80 | 11.74 | 1.01× |
   | fggk21_zcp | 1.56 | 1.51 | 1.03× |
   | fggk21_cpx | 1.75 | 1.70 | 1.03× |

   That is too little to adopt, so the `SMatrix` kernels stay. An evaluation spends
   most of its time in BLAS calls and in the sparse loops, not in these kernels.
6. **Preallocated workspace.** All of these buffers are allocated once in
   `GradientWorkspace(m)` and reused for every evaluation. Function barriers
   (`_sparseacc`, `_selacc!`, `_gram*`) keep the hot loops type-stable despite the
   abstractly typed block storage, and an evaluation allocates less than 2 KB.

---

## 6. Use in optimization

`objective_gradient!(g, m)` overwrites `g` with the gradient at the current $\theta$ of
`m`, whose `L` must be up to date, and returns the objective. `objective_gradient!(g, m, θ)`
first installs `θ` with `setθ!` and `updateL!`, like `objective!`. Both create a new
workspace on every call; repeated evaluation should pass a `MixedModels.GradientWorkspace(m)`
as the first argument.

`fit(MixedModel, form, data; optimizer=:LD_LBFGS)` (or `:LD_MMA`, `:LD_SLSQP`) uses the
analytic gradient through the NLopt backend; `gradient=:forwarddiff` substitutes
ForwardDiff, which must be loaded. The default optimizer stays the derivative-free
`:LN_NEWUOA`. Inside the optimizer the objective and gradient are divided by the number
of observations (`ssqdenom`): on the deviance scale the gradient norm grows with $n$, so
the identity is a poor initial inverse-Hessian estimate and the first line-search step of
LBFGS overshoots on large data sets. `fitlog`, the progress display and `fmin` stay on the
deviance scale. Profiling a model fitted with a gradient-based optimizer falls back to
`:LN_BOBYQA`, as the profiling objectives do not evaluate gradients.

### When the gradient pays off

A gradient-based fit wins when it saves more evaluations than one gradient costs:

$$
\text{speed-up} \approx \frac{n_\text{eval}^\text{DF} / n_\text{eval}^\text{LBFGS}}{t_\nabla / t_\text{obj}} .
$$

The denominator is 2.4–3.5 on most models. LBFGS converges in 13–95 evaluations whatever
the number of parameters. The derivative-free optimizers need roughly 2–10 evaluations
per parameter with 1–7 θ, and 30–80 per parameter with 20–48 θ. The table compares
`LD_LBFGS` with the faster of `LN_NEWUOA` and `LN_BOBYQA` on complete fits
(`gradients/optimizer_benchmark.jl`; Julia 1.10 on Tiger Lake, OpenBLAS with 4 threads, commit
848914ab). The fggk21 models follow SMLP2026: `fggk21s_*` are fitted to a subsample of
2000 children (n = 9695), `fggk21_*` to the full data, and `fggk21_pub` is the published
model of Fühner et al. (2021).

| model | nθ | n | ∇/obj | evals DF / LBFGS | best DF (s) | LBFGS (s) | speed-up |
|---|--:|--:|--:|--:|--:|--:|--:|
| fggk21_pub | 48 | 525126 | 3.5 | 3862 / 82 | 2191 | 168 | 13.1× |
| fggk21s_cpx | 43 | 9695 | 3.0 | 1110 / 32 | 7.06 | 0.61 | 11.6× |
| mrk17 | 36 | 16409 | 3.4 | 3241 / 91 | 23.96 | 2.08 | 11.5× |
| fggk21_cpx | 28 | 525126 | 2.7 | 817 / 43 | 0.84 | 0.19 | 4.4× |
| kwdyz11 | 20 | 28710 | 3.4 | 908 / 39 | 4.04 | 0.58 | 7.0× |
| kb07 | 20 | 1789 | 2.4 | 798 / 49 | 0.39 | 0.07 | 5.9× |
| fggk21s_child | 15 | 9695 | 2.9 | 290 / 17 | 0.75 | 0.15 | 5.1× |
| kkl15 | 10 | 53765 | 2.4 | 256 / 28 | 0.03 | 0.02 | 1.4× |
| d3 | 9 | 130418 | 3.1 | 715 / 95 | 4.21 | 1.58 | 2.7× |
| fggk21_zcp | 7 | 525126 | 2.9 | 225 / 34 | 0.23 | 0.15 | 1.5× |
| insteval_vec | 5 | 73421 | 5.8 | 217 / 41 | 3.47 | 3.69 | 0.9× |
| insteval | 3 | 73421 | 6.0 | 86 / 31 | 1.34 | 2.63 | 0.5× |
| ml1m | 2 | 1000209 | 2.9 | 49 / 13 | 44.10 | 35.34 | 1.2× |
| elp_ldt | 2 | 2745952 | 14.8 | 61 / 27 | 7.74 | 52.01 | 0.1× |
| fggk21_ovi | 1 | 525126 | 2.4 | 33 / 25 | 0.04 | 0.04 | 0.8× |

- **Seven or more parameters:** LBFGS is 1.4–13× faster, and the gain grows with nθ.
  It reaches the same optimum, or one within 1e-3 of it, and its gradient at the
  estimate is about as small or smaller. On `fggk21_pub`, `LN_NEWUOA` stops with a
  deviance 0.03 above the best fit found.
- **Three or fewer parameters:** the derivative-free optimizers need too few evaluations
  for the gradient to pay off. The exception is `ml1m`, where both are slow and LBFGS
  needs a quarter of the evaluations. The small models (sleepstudy, pastes, penicillin,
  oxide) run at 0.7–0.8×, but every fit there takes 20 ms or less.
- **A costly gradient changes the threshold:** `insteval` (sparse crossed blocks, whose
  contraction is BLAS-1 bound) has ∇/obj ≈ 6 and loses even at 5θ. `elp_ldt` has
  ∇/obj ≈ 15, and its 512 MiB workspace is about the size of a dense 814 × 80962 block
  of $L^{-1}$, which is the obvious target for further work.
- **Memory:** the workspace raises peak RSS, for example 3.9 GB against 2.3 GB on
  `fggk21_pub` and 2.1 GB against 1.2 GB on `elp_ldt`.

---

## 7. Validation

Cross-checked against `ForwardDiff.gradient` (which honors `optsum.REML` and fixed
$\sigma$ in its objective) on kb07. The design is fully crossed, so $A[2,1]$ is dense and
both models take the `:dense` pair path.

| Model | Criterion | rel. error, perturbed θ | rel. error, optimum | max. abs. error |
|---|---|---|---|---|
| scalar-crossed | ML | 6.7e-15 | 3.3e-8 | 3.1e-12 |
| scalar-crossed | REML | 6.9e-15 | 6.0e-8 | 1.2e-12 |
| vector-crossed | ML | 1.6e-14 | 5.5e-11 | 6.9e-12 |
| vector-crossed | REML | 1.6e-14 | 4.8e-11 | 3.6e-12 |

The relative error is $\|g - g_\text{FD}\|/\|g_\text{FD}\|$. At the optimum
$\|g\| \approx 10^{-5}$–$10^{-1}$ inflates it, while the absolute error stays near
$10^{-12}$.

`test/grad.jl` compares against ForwardDiff (`rtol` 1e-6 or tighter) for

- every cached dyestuff, pastes, penicillin, sleepstudy and kb07 model, at the initial,
  a perturbed and the fitted $\theta$;
- REML, and fixed $\sigma$ (also against FiniteDiff);
- the kb07 scalar- and vector-crossed models × {ML, REML};
- nested grouping factors (sparse $X$ blocks), including three-level scalar nesting and
  the fggk21 structure;
- synthetic designs that take the `:scalar3` and sparse right-hand-side paths (dense and
  RFP storage), each also against the path it replaces.

The individual kernels are unit-tested on both sides of the static-size cutoffs.
