# Analytic gradient of the LMM objective

MixedModels evaluates the gradient of the profiled objective of a `LinearMixedModel` (the deviance, or the REML criterion) with respect to the covariance parameters $\boldsymbol\theta$ analytically, in `src/gradient.jl`.
The gradient lets the gradient-based optimizers (`:LD_LBFGS`, `:LD_MMA`, `:LD_SLSQP`) be used in `fit`, which on models with many covariance parameters need far fewer objective evaluations than the derivative-free default.

The approach in brief: the objective depends on $\boldsymbol\theta$ only through the logarithms of the diagonal elements $\ell_{jj}$ of the blocked Cholesky factor $\mathbf{L}_{\boldsymbol\theta}$ (§1).
Differentiating $\boldsymbol\Omega_{\boldsymbol\theta} = \mathbf{L}_{\boldsymbol\theta}\mathbf{L}_{\boldsymbol\theta}^\top$ turns each gradient component into a trace (§2) that is the inner product of a derivative matrix $\dot{\boldsymbol\Omega}$ with a single matrix $\mathbf{S}$ shared by all parameters (§3).
$\dot{\boldsymbol\Omega}$ is sparse and never formed: its contraction with $\mathbf{S}$ reduces to small per-term matrix products (§4).
The cost is dominated by computing the needed blocks of $\mathbf{L}^{-1}$ and $\mathbf{S}$, which exploits the block structure of $\mathbf{L}$ (§5).
The gradient of the Laplace approximation for a `GeneralizedLinearMixedModel` builds on the same kernels (§8).

**Notation.** We follow Bates, Alday and Kokandakar (2026), "Mixed-Model Log-Likelihood Evaluation via a Blocked Cholesky Factorization", *Journal of Data Science*, [doi:10.6339/26-JDS1246](https://doi.org/10.6339/26-JDS1246), §§2–3 and §5.2.

- $n$ observations, $p$ fixed effects, $k$ random-effects terms (one per grouping factor, after amalgamation), $q = \sum_{i=1}^k q_i$ random effects.
- Term $i$ has $p_i$ columns in its model matrix and a grouping factor with $\ell_i$ levels, so $q_i = p_i\ell_i$.
- $\mathbf{A}$ is the blocked Gram matrix of the columns of $\mathbf{Z}$, $\mathbf{X}$ and $\mathbf{y}$ (paper Eq. 15).
  Its blocks are indexed in square brackets, $\mathbf{A}[a,c]$; blocks $1,\dots,k$ are the random-effects terms and block $k+1$ (`nb` in the code) is the combined $[\mathbf{X}\ \mathbf{y}]$ block.
- The relative covariance factor is block diagonal, $\boldsymbol\Lambda_{\boldsymbol\theta} = \operatorname{diag}(\boldsymbol\Lambda_1,\dots,\boldsymbol\Lambda_k,\mathbf{I}_{p+1})$ with $\boldsymbol\Lambda_i = \mathbf{I}_{\ell_i}\otimes\mathbf{T}_i$ and $\mathbf{T}_i$ the $p_i\times p_i$ lower-triangular template matrix of term $i$.
  (The name $\boldsymbol\Lambda_i$ for a diagonal block is ours.)
- $\boldsymbol\Omega_{\boldsymbol\theta} = \boldsymbol\Lambda_{\boldsymbol\theta}^\top\mathbf{A}\boldsymbol\Lambda_{\boldsymbol\theta} + \operatorname{diag}(\mathbf{I}_q, \mathbf{0})$ (paper Eq. 7) has the lower Cholesky factor $\mathbf{L}_{\boldsymbol\theta} = \mathbf{R}_{\boldsymbol\theta}^\top$ with diagonal elements $\ell_{jj}$, $j = 1,\dots,q+p+1$.
  As in the paper we drop the subscript $\boldsymbol\theta$ on $\boldsymbol\Omega$ and $\mathbf{L}$ where it is not needed.
- $r_{yy} = \ell_{q+p+1,q+p+1}$ is the last diagonal element, and $r_{yy}^2$ (`pwrss`) is the penalized residual sum of squares.
- $\boldsymbol\theta$ has dimension $r$ (written nθ in the tables).
  The paper indexes parameters by $i$; here $i$ indexes random-effects terms, so parameters are $\theta_m$, $m = 1,\dots,r$, and a dot denotes $\partial/\partial\theta_m$.
- $\mathbf{K} := \mathbf{L}^{-1}$, so $\mathbf{K}[a,c]$ is a block of the inverse, not the inverse of a block.

---

## 1. The objective as a function of $\log \ell_{jj}$

The profiled deviance (paper Eq. 14) and the profiled REML criterion are

$$
\begin{aligned}
-2\ell(\boldsymbol\theta|\mathbf{y}) &= 2\log|\mathbf{R}_{ZZ}| + n\left(1 + \log\frac{2\pi r_{yy}^2}{n}\right), \\
-2\ell_R(\boldsymbol\theta|\mathbf{y}) &= 2\log|\mathbf{R}_{ZZ}| + 2\log|\mathbf{R}_{XX}| + (n-p)\left(1 + \log\frac{2\pi r_{yy}^2}{n-p}\right),
\end{aligned}
$$

with $\hat\sigma^2 = r_{yy}^2/n$ and $s^2 = r_{yy}^2/(n-p)$ respectively.
Since $\log|\mathbf{R}_{ZZ}| = \sum_{j=1}^{q}\log\ell_{jj}$, $\log|\mathbf{R}_{XX}| = \sum_{j=q+1}^{q+p}\log\ell_{jj}$ and $n\log r_{yy}^2 = 2n\log\ell_{q+p+1,q+p+1}$, both are affine in the $\log\ell_{jj}$, and the part that depends on $\boldsymbol\theta$ is (paper Eq. 16)

$$
f(\boldsymbol\theta) = \sum_{j=1}^{q+p+1} w_j\,(2\log\ell_{jj}),
$$

with the weights

| criterion | $w_j$, $j \le q$ (random effects) | $w_j$, $q < j \le q+p$ (fixed effects) | $w_{q+p+1}$ (response) |
|---|:-:|:-:|:-:|
| ML | 1 | 0 | $n$ |
| REML | 1 | 1 | $n-p$ |
| ML, $\sigma$ fixed | 1 | 0 | $r_{yy}^2/\sigma^2$ |
| REML, $\sigma$ fixed | 1 | 1 | $r_{yy}^2/\sigma^2$ |

When $\sigma$ is fixed (not profiled), the residual term is $r_{yy}^2/\sigma^2$ rather than a log, so the objective is no longer affine in the $\log\ell_{jj}$, but its derivative is still expressible through $\log r_{yy}$:

$$
\frac{\partial}{\partial\theta_m}\!\left(\frac{r_{yy}^2}{\sigma^2}\right)
= \frac{2r_{yy}}{\sigma^2}\,\frac{\partial r_{yy}}{\partial\theta_m}
= \frac{r_{yy}^2}{\sigma^2}\,\frac{\partial\,(2\log r_{yy})}{\partial\theta_m}.
$$

So the gradient of the objective is $\partial f/\partial\theta_m$ in every case, with $w_{q+p+1} = r_{yy}^2/\sigma^2$ evaluated at the current $\boldsymbol\theta$ when $\sigma$ is fixed.
The gradient computation is the same in every case; only the weight vector changes.

In code, `_yweight` returns $w_{q+p+1}$: `ssqdenom` ($n$ for ML, $n-p$ for REML) with $\sigma$ profiled out, and $\text{pwrss}/\sigma^2$ with $\sigma$ fixed.
`wx` is the fixed-effects weight ($1$ for REML, $0$ for ML).

In block form, $\mathbf{W}$ has the same blocking as $\boldsymbol\Omega$: an identity block for each random-effects term, followed by a $(p+1)\times(p+1)$ diagonal block for $[\mathbf{X}\ \mathbf{y}]$,

$$
\mathbf{W} = \operatorname{diag}\bigl(\mathbf{I}_{q_1},\dots,\mathbf{I}_{q_k},\ \mathbf{W}[k+1,k+1]\bigr),
\qquad
\mathbf{W}[k+1,k+1] = \operatorname{diag}\bigl(w_x\mathbf{I}_p,\ w_{q+p+1}\bigr),
$$

with $w_x = 1$ for REML and $w_x = 0$ for ML.
So the last block is zero except for its last element under ML, and an identity except for its last element under REML.
The last element is $n$ or $n-p$ (or $r_{yy}^2/\sigma^2$ with $\sigma$ fixed), not 1.

---

## 2. From $\log \ell_{jj}$ to a trace

Following Murray (2016, arXiv:1602.07527) and paper Eqs. 17–19, differentiate $\boldsymbol\Omega = \mathbf{L}\mathbf{L}^\top$ with respect to $\theta_m$:

$$
\dot{\boldsymbol\Omega} = \dot{\mathbf{L}}\mathbf{L}^\top + \mathbf{L}\dot{\mathbf{L}}^\top
\;\;\Longrightarrow\;\;
\mathbf{L}^{-1}\dot{\boldsymbol\Omega}\mathbf{L}^{-\top} = \mathbf{L}^{-1}\dot{\mathbf{L}} + \bigl(\mathbf{L}^{-1}\dot{\mathbf{L}}\bigr)^\top .
$$

$\mathbf{L}$, $\dot{\mathbf{L}}$ and $\mathbf{L}^{-1}$ are lower triangular, so $\mathbf{L}^{-1}\dot{\mathbf{L}}$ is lower triangular with $j$th diagonal element $\dot\ell_{jj}/\ell_{jj} = \partial\log\ell_{jj}/\partial\theta_m$.
Hence

$$
\bigl[\mathbf{L}^{-1}\dot{\boldsymbol\Omega}\mathbf{L}^{-\top}\bigr]_{jj} = \frac{\partial\,(2\log\ell_{jj})}{\partial\theta_m},
$$

and, with $\mathbf{W} = \operatorname{diag}(w_1,\dots,w_{q+p+1})$ (paper Eq. 20),

$$
\boxed{\;\frac{\partial f}{\partial\theta_m}
= \operatorname{tr}\!\left(\mathbf{W}\mathbf{L}^{-1}\frac{\partial\boldsymbol\Omega}{\partial\theta_m}\mathbf{L}^{-\top}\right)
= \operatorname{tr}\!\left(\mathbf{L}^{-\top}\mathbf{W}\mathbf{L}^{-1}\frac{\partial\boldsymbol\Omega}{\partial\theta_m}\right),
\quad m = 1,\dots,r.\;}
\tag{$\star$}
$$

---

## 3. One matrix $\mathbf{S}$ for all parameters

Evaluated in the first form, $(\star)$ needs a two-sided blocked triangular solve $\mathbf{L}^{-1}\dot{\boldsymbol\Omega}\mathbf{L}^{-\top}$ for each of the $r$ parameters.
The second form, obtained by cyclic invariance of the trace, avoids this:

$$
\frac{\partial f}{\partial\theta_m} = \bigl\langle \mathbf{S}, \dot{\boldsymbol\Omega}\bigr\rangle,
\qquad \mathbf{S} := \mathbf{L}^{-\top}\mathbf{W}\mathbf{L}^{-1} = \mathbf{K}^\top\mathbf{W}\mathbf{K},
$$

with $\langle \mathbf{M},\mathbf{N}\rangle = \sum_{ef}M_{ef}N_{ef}$ (both operands symmetric).
**$\mathbf{S}$ does not depend on $m$.**
So $\mathbf{K} = \mathbf{L}^{-1}$ is formed once, the blocks of $\mathbf{S}$ that the contraction touches are formed once, and the whole gradient follows from contracting the sparse $\dot{\boldsymbol\Omega}$ against $\mathbf{S}$.

Blockwise, since $\mathbf{K}$ is lower triangular,

$$
\mathbf{S}[a,c] = \sum_{s \ge \max(a,c)} \mathbf{K}[s,a]^\top \mathbf{W}[s,s]\, \mathbf{K}[s,c]
= \sum_{s = \max(a,c)}^{k} \mathbf{K}[s,a]^\top \mathbf{K}[s,c]
\;+\; \mathbf{K}[k+1,a]^\top \operatorname{diag}\bigl(w_x\mathbf{I}_p,\ w_{q+p+1}\bigr)\, \mathbf{K}[k+1,c].
$$

Because $\mathbf{W}[s,s] = \mathbf{I}$ for $s \le k$, the random-effects block rows enter as unweighted Gram products.
Only the $[\mathbf{X}\ \mathbf{y}]$ block row is weighted: its first $p$ rows are skipped under ML, and its last row is scaled by $w_{q+p+1}$ (`_xycorrection!` and the `wx`/`wy` branches of the face kernels).

`src/gradient.jl` is therefore organized around a `GradientWorkspace` holding the lower blocks of $\mathbf{K}$ and the needed blocks of $\mathbf{S}$.
One evaluation costs one blocked inverse plus one contraction per nonzero block pair of $\mathbf{A}$, independent of $r$ (§4).

---

## 4. $\dot{\boldsymbol\Omega}$ is sparse; the contraction is a small matrix product

Let $\theta_m$ be element $(g,h)$ of the template matrix $\mathbf{T}_i$, so that $\partial\mathbf{T}_i/\partial\theta_m = \mathbf{E}_{gh}$ (the $p_i\times p_i$ single-entry indicator), $\dot{\boldsymbol\Lambda}_i = \mathbf{I}_{\ell_i}\otimes\mathbf{E}_{gh}$, and every other block of $\boldsymbol\Lambda_{\boldsymbol\theta}$ is constant.
In the code this is `parmap[p] = (b,i,j)`, where the code's `(p, b, i, j)` are our $(m, i, g, h)$.

The blocks of $\boldsymbol\Omega$ are $\boldsymbol\Omega[a,c] = \boldsymbol\Lambda_a^\top \mathbf{A}[a,c]\boldsymbol\Lambda_c$, with $\boldsymbol\Lambda_{k+1} = \mathbf{I}_{p+1}$ and a constant $+\mathbf{I}_{q_a}$ on the random-effects diagonal blocks whose derivative vanishes.
Therefore $\dot{\boldsymbol\Omega}$ is supported on block row and column $i$; in the lower triangle,

$$
\begin{aligned}
\dot{\boldsymbol\Omega}[i,i] &= \dot{\boldsymbol\Lambda}_i^\top \mathbf{A}[i,i]\boldsymbol\Lambda_i + \boldsymbol\Lambda_i^\top \mathbf{A}[i,i]\dot{\boldsymbol\Lambda}_i, \\
\dot{\boldsymbol\Omega}[a,i] &= \boldsymbol\Lambda_a^\top \mathbf{A}[a,i]\,\dot{\boldsymbol\Lambda}_i && (a>i,\ \text{including } a = k+1), \\
\dot{\boldsymbol\Omega}[i,c] &= \dot{\boldsymbol\Lambda}_i^\top \mathbf{A}[i,c]\,\boldsymbol\Lambda_c && (c<i).
\end{aligned}
$$

**Each block contributes one entry of a $p_i\times p_i$ matrix.**
For a matrix $\mathbf{M}$ with $q_i$ rows and columns, partitioned into $p_i\times p_i$ faces $\mathbf{M}_{uv}$, $u,v = 1,\dots,\ell_i$, by the levels of grouping factor $i$, write $\operatorname{fsum}_i(\mathbf{M}) = \sum_{v=1}^{\ell_i}\mathbf{M}_{vv}$ for the $p_i\times p_i$ sum of its diagonal faces.
With $\mathbf{C}_1 := \boldsymbol\Lambda_a^\top \mathbf{A}[a,i]$, the column for level $v$ and coefficient $h$ of $\mathbf{C}_1(\mathbf{I}_{\ell_i}\otimes\mathbf{E}_{gh})$ is the column for level $v$ and coefficient $g$ of $\mathbf{C}_1$, and all other columns are zero, so

$$
\bigl\langle \mathbf{S}[a,i],\, \mathbf{C}_1\dot{\boldsymbol\Lambda}_i\bigr\rangle
= \sum_{e}\sum_{v=1}^{\ell_i} \mathbf{S}[a,i]_{e,(v,h)}\,(\mathbf{C}_1)_{e,(v,g)}
= \operatorname{fsum}_i\bigl(\mathbf{C}_1^\top \mathbf{S}[a,i]\bigr)_{gh}.
$$

Likewise, with $\mathbf{C}_2 := \mathbf{A}[i,c]\boldsymbol\Lambda_c$, the rows of $\dot{\boldsymbol\Lambda}_i^\top\mathbf{C}_2$ for coefficient $h$ are the rows of $\mathbf{C}_2$ for coefficient $g$, so $\langle \mathbf{S}[i,c],\, \dot{\boldsymbol\Lambda}_i^\top\mathbf{C}_2\rangle = \operatorname{fsum}_i\bigl(\mathbf{C}_2\, \mathbf{S}[i,c]^\top\bigr)_{gh}$.

The same $p_i\times p_i$ matrix serves **all parameters of term $i$ at once**.
Collect every contribution touching term $i$ into an accumulator

$$
\mathbf{G}_i = \operatorname{fsum}_i\!\left(
(\boldsymbol\Lambda_i^\top \mathbf{A}[i,i])^\top \mathbf{S}[i,i]
+ \sum_{a>i}(\boldsymbol\Lambda_a^\top \mathbf{A}[a,i])^\top \mathbf{S}[a,i]
+ \sum_{c<i} \mathbf{A}[i,c]\boldsymbol\Lambda_c\, \mathbf{S}[i,c]^\top
\right).
$$

**The factor of 2.** For the diagonal block, using symmetry of $\mathbf{S}$ and $\mathbf{A}[i,i]$,

$$
\bigl\langle \mathbf{S}[i,i],\dot{\boldsymbol\Omega}[i,i]\bigr\rangle
= \bigl\langle \mathbf{S}[i,i], \dot{\boldsymbol\Lambda}_i^\top \mathbf{A}[i,i]\boldsymbol\Lambda_i\bigr\rangle + \bigl\langle \mathbf{S}[i,i],\boldsymbol\Lambda_i^\top \mathbf{A}[i,i]\dot{\boldsymbol\Lambda}_i\bigr\rangle
= 2\operatorname{fsum}_i\bigl((\boldsymbol\Lambda_i^\top \mathbf{A}[i,i])^\top \mathbf{S}[i,i]\bigr)_{gh}.
$$

Each off-diagonal block appears twice in the symmetric trace, at $[a,i]$ and $[i,a]$, again contributing a factor 2.
Hence

$$
\frac{\partial f}{\partial\theta_m} = 2\,(\mathbf{G}_i)_{gh},
$$

which is `g[p] = 2 * w.G[b][i, j]` in the code.
Each off-diagonal pair $[a,i]$, $a>i$, updates both accumulators: $\mathbf{G}_i$ from $\mathbf{C}_1 = \boldsymbol\Lambda_a^\top \mathbf{A}[a,i]$ and $\mathbf{G}_a$ from $\mathbf{C}_2 = \mathbf{A}[a,i]\boldsymbol\Lambda_i$ (the $c<i$ case with $a$ in the role of $i$).
$\operatorname{fsum}$ is a face-by-face loop over the levels of the grouping factor (`_facecontract!` / `_facecontract_rows!`), so $\dot{\boldsymbol\Omega}$ is never materialized.

---

## 5. Computing $\mathbf{K}$ and $\mathbf{S}$ efficiently

Almost all of the work is in forming the lower blocks of $\mathbf{K}$ (`_invL!`) and the entries
of $\mathbf{S}$ that §4 reads. Both follow the block structure of $\mathbf{L}$ and $\mathbf{A}$.

1. **Diagonal blocks first.** The diagonal blocks of $\mathbf{K}$ are the inverses of those of
   $\mathbf{L}$, computed by `trtri` (or `tftri` for blocks in rectangular full packed storage),
   which needs a third of the flops of a triangular solve against the identity. Each
   off-diagonal block then follows from the blocked forward recurrence
   $\mathbf{K}[a,c] = -\mathbf{L}[a,a]^{-1}\sum_{s=c}^{a-1} \mathbf{L}[a,s]\,\mathbf{K}[s,c]$.
2. **Structure-mirroring $\mathbf{K}$.** The blocks of $\mathbf{K}$ keep the types of the blocks of $\mathbf{L}$:
   `Diagonal`/`UniformBlockDiagonal` diagonal blocks stay block diagonal, RFP diagonal
   blocks are inverted in packed storage, and for nested grouping factors the off-diagonal
   blocks are `SparseMatrixCSC` sharing the pattern of $\mathbf{L}$. The workspace is then of the
   order of $\mathbf{L}$ itself; a dense $\mathbf{K}[1,1]$ for fggk21 ($q_1 = 541475$) would need 2.3 PB.
   Models with two large *crossed* grouping factors still need dense off-diagonal blocks.
3. **Sparse right-hand side for $\mathbf{K}[c+1,c]$** (`_trimulsp!`, flag `sparserhs`). When
   $-\mathbf{L}[c+1,c]\mathbf{K}[c,c]$ is sparse (density at most 3%, e.g. the second of two crossed scalar
   factors), $\mathbf{K}[c+1,c] = \mathbf{K}[c+1,c+1]\,(-\mathbf{L}[c+1,c]\mathbf{K}[c,c])$ is formed as a dense-triangular ×
   sparse product, at a cost proportional to the nonzeros, rather than as a triangular
   solve against the densified right-hand side. On insteval this takes the gradient from
   169 ms to 70 ms (single-threaded BLAS).
4. **Selected entries of $\mathbf{S}$.** Each off-diagonal pair $[a,c]$ is assigned a route at
   workspace construction (`path`):
   - `:scalar` (`_scalarpair!`): two scalar terms with sparse $\mathbf{A}[a,c]$; only the entries
     of $\mathbf{S}[a,c]$ on the pattern of $\mathbf{A}$ are evaluated, and accumulated directly without a
     buffer.
   - `:scalar3`: as `:scalar`, but when $\mathbf{L}[a,a]$ is dense and $\mathbf{A}[a,c]$ has density above
     3%, the dominant $s=a$ term (bandwidth-bound BLAS-1 column dot products) is evaluated
     by panelled BLAS-3 products, `GRAD_PANEL` = 128 columns at a time
     (`_crossacc_blas3!`).
   - `:selected` (`_selectedpair!`): sparse $\mathbf{A}[a,c]$ between terms of any dimension; the
     entries of $\mathbf{S}$ on the pattern of $\mathbf{A}$ go into a sparse buffer that is contracted
     blockwise against $\mathbf{A}$.
   - `:dense` (`_densepair!`): dense $\mathbf{A}[a,c]$; dense $\mathbf{S}$, $\mathbf{C}_1$ and $\mathbf{C}_2$ blocks.
5. **Statically sized kernels.** The face and block products are $p_i\times p_i$ for the
   term dimension $p_i$, far too small for a BLAS call to pay off; `SMatrix` register
   kernels replace the per-face `mul!` calls up to `GRAD_STATIC_K` $= 8$ (and, for
   `_facecontract!`, `GRAD_STATIC_ROWS`). The cutoff was originally 4, on the
   assumption that wider terms do not occur in practice. They do: mrk17 has $p_i = 6$, and
   the fggk21 models have $p_i = 5$ (`Child`) and $p_i = 7$ (`School`). Raising the cutoff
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
   - `FixedSizeArrayDims` with a static $p_i$ is at most 7% faster for the Gram of dense
     rows, and 1.8–2.2× slower than `SMatrix` for the per-face products at $p_i \ge 4$;
   - a heap-allocated `FixedSizeMatrix` accumulator per face is 7× slower.

   The arrays are mutable and live on the heap, and LinearAlgebra has no unrolled small
   products for them.

   `@simd` does not help either. Adding it to the eight floating-point reductions in
   these kernels left every gradient bitwise identical on 13 models, so the compiler
   vectorized nothing new. The loops that carry an `SMatrix` accumulator over rows are
   already vectorized within the $p_i\times p_i$ block, and LLVM does not vectorize them
   across rows. The fixed-effects correction loops run over at most $p$ rows. The
   sparse `_selacc!` loops read through an index vector. Rewriting the three row-wise
   `SMatrix` kernels (`_gramfaces_acc!` for dense and sparse $\mathbf{K}$, `_facecontract!`) as
   column-order dot products with `@simd` does vectorize. In isolation the dense Gram
   kernel becomes 1.5–2.4× faster for $p_i = 2$–$7$, but a whole gradient evaluation gains only 1–3%, and 10% on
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

`objective_gradient!(g, m)` overwrites `g` with the gradient at the current $\boldsymbol\theta$ of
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

The denominator is 2.1–3.4 on most models.
LBFGS converges in 13–95 evaluations whatever the number of parameters.
The derivative-free optimizers in the table need 19–90 evaluations per parameter (25–43 with 1–7 θ, 26–90 with 20–48 θ), so their total grows at least in proportion to nθ, from 33 evaluations with one parameter to 4076 with 48.
The table compares `LD_LBFGS` with the faster of `LN_NEWUOA` and `LN_BOBYQA` on complete fits (`gradients/optimizer_benchmark.jl`; Julia 1.10 on Tiger Lake, OpenBLAS with 4 threads, commit e6c8b3ae, with the LBFGS vector storage limited to 256 updates).
The fggk21 models follow SMLP2026: `fggk21s_*` are fitted to a subsample of
2000 children (n = 9695), `fggk21_*` to the full data, and `fggk21_pub` is the published
model of Fühner et al. (2021).

| model | nθ | n | ∇/obj | evals DF / LBFGS | best DF (s) | LBFGS (s) | speed-up |
|---|--:|--:|--:|--:|--:|--:|--:|
| fggk21_pub | 48 | 525126 | 3.2 | 4076 / 82 | 1728.53 | 109.53 | 15.8× |
| fggk21s_cpx | 43 | 9695 | 2.4 | 1110 / 32 | 8.09 | 0.54 | 14.9× |
| mrk17 | 36 | 16409 | 3.4 | 3241 / 91 | 26.35 | 2.15 | 12.3× |
| fggk21_cpx | 28 | 525126 | 2.1 | 817 / 44 | 0.89 | 0.19 | 4.6× |
| kwdyz11 | 20 | 28710 | 3.4 | 908 / 39 | 4.94 | 0.61 | 8.1× |
| kb07 | 20 | 1789 | 2.3 | 798 / 49 | 0.45 | 0.07 | 6.3× |
| fggk21s_child | 15 | 9695 | 2.2 | 290 / 17 | 0.85 | 0.14 | 6.3× |
| kkl15 | 10 | 53765 | 2.2 | 256 / 28 | 0.03 | 0.02 | 1.7× |
| d3 | 9 | 130418 | 3.0 | 715 / 95 | 4.54 | 1.66 | 2.7× |
| fggk21_zcp | 7 | 525126 | 2.6 | 212 / 34 | 0.23 | 0.16 | 1.4× |
| insteval_vec | 5 | 73421 | 5.7 | 217 / 41 | 3.44 | 3.60 | 1.0× |
| insteval | 3 | 73421 | 5.9 | 86 / 31 | 1.29 | 2.65 | 0.5× |
| ml1m | 2 | 1000209 | 2.9 | 49 / 13 | 44.57 | 35.56 | 1.3× |
| elp_ldt | 2 | 2745952 | 14.8 | 61 / 27 | 7.69 | 55.96 | 0.1× |
| fggk21_ovi | 1 | 525126 | 2.8 | 33 / 25 | 0.04 | 0.05 | 0.8× |

- **Seven or more parameters:** LBFGS is 1.4–16× faster, and the gain grows with nθ.
  It reaches the same optimum, or one within about 1e-3 of it, and except on `mrk17` its gradient at the estimate is about as small or smaller.
  On `mrk17` it stops 1.1e-3 above `LN_BOBYQA`'s optimum, with a larger gradient (0.9 against 0.03).
  On `fggk21_pub`, `LN_NEWUOA` stops with a deviance 1.2e-3 above the best fit found, and on `kkl15`, the faster `LN_BOBYQA` stops 2.1 above it.
- **Three or fewer parameters:** the derivative-free optimizers need too few evaluations
  for the gradient to pay off. The exception is `ml1m`, where both are slow and LBFGS
  needs a quarter of the evaluations.
  With the storage limit, the small models with one or two parameters (sleepstudy, pastes, penicillin, oxide) run at 0.86–1.06×, against 0.02–0.42× with NLopt's default storage, and every fit there takes less than 1 ms.
  With three parameters LBFGS is 1.5–3.6× faster on all five models timed, e.g. 2.1× on `sleepstudy` with a correlated random slope.
  `fggk21_ovi` stays at 0.8× in the table: LBFGS saves only a quarter of the evaluations, and a gradient costs 2.8 objective evaluations.
  These numbers come from the storage timings of `gradients/optimizer_convergence.jl` (commit ca11683d, same machine and BLAS threads); the break-even moves from about three parameters to about two.
- **A costly gradient changes the threshold:** `insteval` (sparse crossed blocks, whose
  contraction is BLAS-1 bound) has ∇/obj ≈ 6, so LBFGS only breaks even at 5θ and loses at 3θ.
  `elp_ldt` has
  ∇/obj ≈ 15, and its 512 MiB workspace is about the size of a dense 814 × 80962 block
  of $\mathbf{K} = \mathbf{L}^{-1}$, which is the obvious target for further work.
- **Memory:** the workspace raises peak RSS, for example 2.7 GB against 1.8 GB on `fggk21_pub` and 2.0 GB against 1.4 GB on `elp_ldt`.

---

## 7. Validation

Cross-checked against `ForwardDiff.gradient` (which honors `optsum.REML` and fixed
$\sigma$ in its objective) on kb07. The design is fully crossed, so $\mathbf{A}[2,1]$ is dense and
both models take the `:dense` pair path.

| Model | Criterion | rel. error, perturbed θ | rel. error, optimum | max. abs. error |
|---|---|---|---|---|
| scalar-crossed | ML | 6.7e-15 | 3.3e-8 | 3.1e-12 |
| scalar-crossed | REML | 6.9e-15 | 6.0e-8 | 1.2e-12 |
| vector-crossed | ML | 1.6e-14 | 5.5e-11 | 6.9e-12 |
| vector-crossed | REML | 1.6e-14 | 4.8e-11 | 3.6e-12 |

The relative error is $\|\nabla f - \nabla f_\text{FD}\|/\|\nabla f_\text{FD}\|$. At the optimum
$\|\nabla f\| \approx 10^{-5}$–$10^{-1}$ inflates it, while the absolute error stays near
$10^{-12}$.

`test/grad.jl` compares against ForwardDiff (`rtol` 1e-6 or tighter) for

- every cached dyestuff, pastes, penicillin, sleepstudy and kb07 model, at the initial,
  a perturbed and the fitted $\boldsymbol\theta$;
- REML, and fixed $\sigma$ (also against FiniteDiff);
- the kb07 scalar- and vector-crossed models × {ML, REML};
- nested grouping factors (sparse $\mathbf{K}$ blocks), including three-level scalar nesting and
  the fggk21 structure;
- synthetic designs that take the `:scalar3` and sparse right-hand-side paths (dense and
  RFP storage), each also against the path it replaces.

The individual kernels are unit-tested on both sides of the static-size cutoffs.

---

## 8. Generalized linear mixed models

`src/glmmgradient.jl` evaluates the gradient of the objective of a `GeneralizedLinearMixedModel` with the Laplace approximation (`nAGQ=1`).
In this section $\mathbf{Z}$, $\mathbf{X}$ and $\boldsymbol\Lambda$ (without the fixed-effects block) have their usual meaning, $\mathbf{u}$ are the spherical random effects, and $\boldsymbol\eta = \mathbf{X}\boldsymbol\beta + \mathbf{Z}\boldsymbol\Lambda\mathbf{u}$ is the linear predictor, plus the offset if there is one.

### The objective

With the squared deviance residuals $d_i(\eta_i)$ and the diagonal matrix $\mathbf{W}(\boldsymbol\eta)$ of the working weights $w_i = (d\mu_i/d\eta_i)^2/V(\mu_i)$, times the prior weights,

$$
f = \underbrace{\sum_{i=1}^n d_i(\eta_i) + \|\mathbf{u}\|^2}_{\text{penalized deviance}}
+ \log|\mathbf{M}|,
\qquad \mathbf{M} = \boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{W}\mathbf{Z}\boldsymbol\Lambda + \mathbf{I},
$$

evaluated at the conditional modes $\mathbf{u} = \tilde{\mathbf{u}}$, which minimize the penalized deviance.
There are two versions of it:

- `fast=false`: $f(\boldsymbol\beta, \boldsymbol\theta)$ with $\tilde{\mathbf{u}}(\boldsymbol\beta,\boldsymbol\theta)$;
- `fast=true`: $f(\boldsymbol\theta)$, where $\tilde{\mathbf{u}}(\boldsymbol\theta)$ and $\tilde{\boldsymbol\beta}(\boldsymbol\theta)$ jointly minimize the penalized deviance.
  This $\tilde{\boldsymbol\beta}$ does not minimize $f$, because of the log-determinant.

### Derivatives with respect to the linear predictor

Three derivatives are needed for each observation (`_linkderivs!`).
With $\kappa = \mu''/\mu'$, where primes denote derivatives of the inverse link with respect to $\eta$, and $\nu = \mu' V'(\mu)/V(\mu)$,

$$
\begin{aligned}
s &= -\tfrac12\frac{\partial d}{\partial\eta} = \frac{(y-\mu)\mu'}{V(\mu)}
  && \text{(score)}, \\
\frac{\partial\log w}{\partial\eta} &= 2\kappa - \nu, \\
w^{o} &= -\frac{\partial s}{\partial\eta} = w - s(\kappa - \nu) && \text{(observed information)}.
\end{aligned}
$$

For the canonical link $\mu' \propto V(\mu)$, so $\kappa=\nu$ and $w^o = w$: the observed and the expected information coincide.
For other links $w^o$ depends on $y$ and can be negative.
GLM.jl provides neither $\kappa$ nor $V'/V$, so they are defined in `src/glmmgradient.jl` for every link and distribution in GLM.jl.

### The total derivative

For any parameter $\phi$, write $\dot{}$ for $\partial/\partial\phi$ and $\dot{\boldsymbol\eta}_0$ for the derivative of $\boldsymbol\eta$ at fixed $\mathbf{u}$, so that $\dot{\boldsymbol\eta} = \dot{\boldsymbol\eta}_0 + \mathbf{Z}\boldsymbol\Lambda\dot{\mathbf{u}}$.
The penalized deviance is stationary in $\mathbf{u}$ and hence contributes only $-2\mathbf{s}^\top\dot{\boldsymbol\eta}_0$.
The log-determinant depends on $\phi$ directly through $\boldsymbol\Lambda$ and through the weights,

$$
\dot f = -2\mathbf{s}^\top\dot{\boldsymbol\eta}_0
+ \operatorname{tr}\bigl(\mathbf{M}^{-1}\dot{\mathbf{M}}\bigr)\big|_{\mathbf{W}}
+ \mathbf{c}^\top\dot{\boldsymbol\eta},
\qquad
c_i = h_i\,\frac{\partial\log w_i}{\partial\eta_i},
\qquad
\mathbf{h} = \operatorname{diag}\bigl(\mathbf{W}^{1/2}\mathbf{Z}\boldsymbol\Lambda\mathbf{M}^{-1}\boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{W}^{1/2}\bigr).
$$

- The second term is $(\star)$ for the working weights and $w_j = 0$ for the fixed effects and the response, i.e. the gradient of §§3–5 with `wx = wy = 0` (`_accumgradient!`).
- $\mathbf{h}$ are the leverages of the random effects.
  They need the entries of $\mathbf{M}^{-1} = \mathbf{S}$ on the pattern of $\mathbf{A}$, which are exactly those formed for the second term (`_releverage!`).
  The only change to §5 is that the `:scalar` and `:scalar3` routes store these entries (`store_scalar=true`) instead of accumulating them directly.

**The change in the conditional modes.**
Differentiating the stationarity condition $\boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{s} = \mathbf{u}$ gives

$$
\mathbf{H}\dot{\mathbf{u}} = \dot{\boldsymbol\Lambda}^\top\mathbf{Z}^\top\mathbf{s} - \boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{W}^o\dot{\boldsymbol\eta}_0,
\qquad
\mathbf{H} = \boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{W}^o\mathbf{Z}\boldsymbol\Lambda + \mathbf{I}.
$$

As only $\mathbf{c}^\top\mathbf{Z}\boldsymbol\Lambda\dot{\mathbf{u}}$ is needed, a single adjoint solve $\mathbf{H}\mathbf{v} = \boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{c}$ serves all the parameters:

$$
\dot f = \operatorname{tr}\bigl(\mathbf{M}^{-1}\dot{\mathbf{M}}\bigr)\big|_{\mathbf{W}}
+ \mathbf{e}^\top\dot{\boldsymbol\eta}_0 + \mathbf{v}^\top\dot{\boldsymbol\Lambda}^\top\mathbf{Z}^\top\mathbf{s},
\qquad
\mathbf{e} = \mathbf{c} - 2\mathbf{s} - \mathbf{W}^o\mathbf{Z}\boldsymbol\Lambda\mathbf{v}.
$$

For $\boldsymbol\beta$, $\dot{\boldsymbol\Lambda} = \mathbf{0}$ and $\partial f/\partial\boldsymbol\beta = \mathbf{X}^\top\mathbf{e}$.
For $\boldsymbol\theta$, $\dot{\boldsymbol\eta}_0 = \mathbf{Z}\dot{\boldsymbol\Lambda}\mathbf{u}$, and the last two terms again collect into one $p_i\times p_i$ matrix per random-effects term.
With $\mathbf{U}_i$, $\mathbf{V}_i$ the $p_i\times\ell_i$ matrices of the elements of $\mathbf{u}$ and $\mathbf{v}$ for term $i$, and $\operatorname{mat}_i$ reshaping a vector to that size,

$$
\operatorname{mat}_i(\mathbf{Z}_i^\top\mathbf{e})\,\mathbf{U}_i^\top + \operatorname{mat}_i(\mathbf{Z}_i^\top\mathbf{s})\,\mathbf{V}_i^\top .
$$

**`fast=true`.**
The fixed effects join the conditional modes: $\mathbf{Z}\boldsymbol\Lambda$ is replaced by $[\mathbf{Z}\boldsymbol\Lambda\ \mathbf{X}]$ in the adjoint solve, the identity in $\mathbf{H}$ applies to the random effects only, and $\mathbf{e}$ includes $-\mathbf{W}^o\mathbf{X}\mathbf{v}_\beta$.
Everything else is unchanged.
The leverages remain those of the random effects, as the determinant does not involve $\mathbf{X}$.

### Solving with the observed information

The Cholesky factor $\mathbf{L}$ is that of $\mathbf{M}$, which is $\mathbf{H}$ for the canonical link only.
$\mathbf{H}$ cannot be factored by the same code, because $w^o_i < 0$ has no square root.
`_solveobs!` uses conjugate gradients with $\mathbf{L}\mathbf{L}^\top$ as the preconditioner.
This takes one iteration for the canonical link; the prototype needed 9–17 for the probit, complementary log-log and square-root links on the example data sets.
Each iteration costs two products with $\mathbf{Z}\boldsymbol\Lambda$ and one solve with $\mathbf{L}$.

### Accuracy of the conditional modes

$f$ is not stationary in $\mathbf{u}$, because of the log-determinant, so an error in $\tilde{\mathbf{u}}$ causes an error of the same order in $f$ and its gradient.
PIRLS stops when the change in $f$ is small.
For the canonical link it is Newton's method and converges quadratically, so the modes are then accurate.
For other links it converges linearly and they are not.
`_refinemodes!` therefore takes Newton steps, computed by `_solveobs!`, from the result of PIRLS.
Most of these steps update only $\boldsymbol\eta$ and the derivatives above and reuse $\mathbf{L}$ as the preconditioner; $\mathbf{L}$ is updated once at the end.
[`conditional-modes.md`](conditional-modes.md) compares the two methods in more detail.

As a consequence, the objective seen by the gradient-based optimizers differs slightly from the usual one.
After the optimization, `fit!` evaluates the usual objective at the estimates and reports that as `fmin`, so that fits by different optimizers can be compared.

### Scaling the fixed effects

With `fast=false` the optimizer works on $[\boldsymbol\beta; \boldsymbol\theta]$.
The scale of $\boldsymbol\beta$ depends on the units of the covariates, and LBFGS starts from the identity as the inverse Hessian.
In the prototype, an unscaled LBFGS fit of the `grouseticks` model stopped with a deviance 68 above the optimum, because the covariate `height` is around 450.
The NLopt backend therefore passes $\beta_j$ times the root mean square of column $j$ of $\mathbf{X}$ to the optimizer (`_paramscale`).
As for a `LinearMixedModel`, the objective and the gradient are also divided by $n$.

### When the gradient pays off

The tables compare `LD_LBFGS` with derivative-free optimizers on complete fits (`gradients/glmm_optimizer_benchmark.jl`; Julia 1.10 on Tiger Lake, OpenBLAS with 1 thread).
Each entry is the number of evaluations, with the time in seconds in parentheses.

- NEWUOA and BOBYQA are `LN_NEWUOA`, the default, and `LN_BOBYQA` from NLopt with their default initial steps.
- "BOBYQA, step 0.1" is `LN_BOBYQA` with an initial step of 0.1 for $\boldsymbol\theta$ and 0.1 divided by the root mean square of the corresponding column of $\mathbf{X}$ for $\boldsymbol\beta$.
- The PRIMA versions use their defaults. MixedModels already scales $\boldsymbol\beta$ by the standard deviations of the columns of $\mathbf{X}$ for them.
- ∇/obj is the time for the gradient, which includes the objective, relative to that for the objective alone.
- The last two columns are the speed-ups of `LD_LBFGS` over the default NEWUOA and over the fastest derivative-free fit in the row.

The times are the fastest of 3 fits of newly constructed models, but those of a single fit for the `ml*` models.
`ml1m` has all the ratings of MovieLens 1M, and `ml25m` those of a random sample of 2000 users of MovieLens 25M, with indicators for 19 genres as covariates.
The response is Bernoulli, for a rating of at least 4 stars.
The `_poisson` variants instead use the rating (`ml1m`) or the number of half stars (`ml25m`) as a count.
Ratings are bounded and are not counts, so these are only benchmarks and not sensible models of the data.

With `fast=false` (†: stopped after one hour without converging):

| model | n | parameters | ∇/obj | LBFGS | NEWUOA | BOBYQA | BOBYQA, step 0.1 | PRIMA NEWUOA | PRIMA BOBYQA | vs. NEWUOA | vs. best |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cbpp | 56 | 5 | 1.2 | 11 (0.0013) | 63 (0.0040) | 74 (0.0047) | 54 (0.0035) | 67 (0.0049) | 67 (0.0057) | 3.1× | 2.7× |
| contra | 1934 | 8 | 1.3 | 16 (0.0114) | 1634 (0.83) | 229 (0.11) | 123 (0.0617) | 172 (0.0879) | 147 (0.0778) | 73.1× | 5.4× |
| contra_probit | 1934 | 8 | 2.1 | 18 (0.0254) | 2037 (1.50) | 341 (0.24) | 204 (0.14) | 160 (0.14) | 152 (0.14) | 58.9× | 5.5× |
| contra_cloglog | 1934 | 8 | 1.3 | 17 (0.13) | 2044 (12.0) | 283 (1.68) | 177 (0.97) | 177 (1.02) | 184 (1.09) | 92.9× | 7.5× |
| contra_slope | 1934 | 5 | 1.6 | 17 (0.0172) | 93 (0.0513) | 73 (0.0406) | 97 (0.0535) | 115 (0.0627) | 87 (0.0493) | 3.0× | 2.4× |
| grouseticks | 403 | 7 | 1.0 | 28 (0.68) | 2925 (65.0) | 759 (17.0) | 300 (6.66) | 891 (19.2) | 906 (19.4) | 95.5× | 9.8× |
| verbagg | 7584 | 8 | 1.3 | 22 (0.0968) | 829 (2.57) | 404 (1.28) | 201 (0.61) | 359 (1.20) | 253 (0.79) | 26.6× | 6.3× |
| verbagg_probit | 7584 | 8 | 1.8 | 24 (0.25) | 832 (4.61) | 666 (3.90) | 219 (1.26) | 354 (2.01) | 252 (1.51) | 18.7× | 5.1× |
| verbagg_slope | 7584 | 13 | 3.6 | 21 (0.46) | 1387 (8.26) | 326 (1.94) | 421 (2.47) | 474 (2.82) | 429 (2.68) | 18.1× | 4.3× |
| simulated | 50000 | 6 | 10.0 | 18 (4.91) | 117 (3.98) | 185 (5.84) | 115 (3.24) | 143 (4.10) | 117 (3.41) | 0.8× | 0.7× |
| ml1m | 1000209 | 3 | 1.6 | 10 (145) | 40 (313) | 95 (720) | 37 (296) | 76 (585) | 81 (625) | 2.2× | 2.0× |
| ml1m_poisson | 1000209 | 3 | 1.9 | 20 (235) | 90 (552) | 187 (1234) | 101 (623) | 103 (628) | 71 (444) | 2.3× | 1.9× |
| ml25m | 310670 | 22 | 1.4 | 15 (35.6) | 389 (525) | 2754 (3604)† | 268 (352) | 515 (842) | 575 (913) | 14.8× | 9.9× |
| ml25m_poisson | 310670 | 22 | 1.5 | 37 (70.8) | 1952 (2179) | 3211 (3603)† | 684 (777) | 769 (877) | 984 (1114) | 30.8× | 11.0× |

With `fast=true`, where NLopt's `LN_BOBYQA` replaces `LN_NEWUOA` for a single parameter:

| model | n | parameters | ∇/obj | LBFGS | NEWUOA | BOBYQA | BOBYQA, step 0.1 | PRIMA NEWUOA | PRIMA BOBYQA | vs. NEWUOA | vs. best |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cbpp | 56 | 1 | 1.7 | 6 (0.0012) | – | 22 (0.0018) | 16 (0.0015) | 23 (0.0020) | 19 (0.0019) | – | 1.3× |
| contra | 1934 | 1 | 1.4 | 9 (0.0077) | – | 16 (0.0098) | 14 (0.0078) | 18 (0.0096) | 19 (0.0103) | – | 1.0× |
| contra_probit | 1934 | 1 | 2.1 | 11 (0.0198) | – | 17 (0.0150) | 16 (0.0142) | 18 (0.0157) | 17 (0.0151) | – | 0.7× |
| contra_cloglog | 1934 | 1 | 1.3 | 8 (0.0651) | – | 28 (0.17) | 34 (0.20) | 20 (0.12) | 18 (0.10) | – | 1.6× |
| contra_slope | 1934 | 3 | 1.9 | 15 (0.0162) | 50 (0.0287) | 44 (0.0256) | 59 (0.0317) | 49 (0.0277) | 47 (0.0276) | 1.8× | 1.6× |
| grouseticks | 403 | 3 | 1.0 | 12 (0.32) | 69 (1.62) | 52 (1.21) | 67 (1.50) | 72 (1.65) | 56 (1.27) | 5.0× | 3.7× |
| verbagg | 7584 | 2 | 1.3 | 13 (0.0639) | 36 (0.12) | 41 (0.14) | 35 (0.11) | 37 (0.12) | 44 (0.15) | 1.9× | 1.7× |
| verbagg_probit | 7584 | 2 | 1.7 | 15 (0.17) | 44 (0.26) | 46 (0.28) | 34 (0.19) | 48 (0.27) | 42 (0.25) | 1.6× | 1.2× |
| verbagg_slope | 7584 | 7 | 3.6 | 13 (0.28) | 104 (0.67) | 133 (0.96) | 143 (0.83) | 128 (0.79) | 147 (0.90) | 2.4× | 2.4× |
| simulated | 50000 | 4 | 9.9 | 14 (3.98) | 73 (2.20) | 95 (2.88) | 62 (1.73) | 77 (2.26) | 67 (2.03) | 0.6× | 0.4× |
| ml1m | 1000209 | 2 | 1.5 | 9 (134) | 39 (301) | 50 (384) | 29 (235) | 40 (309) | 40 (317) | 2.2× | 1.7× |
| ml1m_poisson | 1000209 | 2 | 2.0 | 18 (215) | 49 (292) | 55 (330) | 71 (433) | 58 (346) | 51 (311) | 1.4× | 1.4× |
| ml25m | 310670 | 2 | 1.5 | 7 (18.2) | 36 (52.6) | 36 (53.1) | 24 (34.5) | 35 (51.2) | 31 (47.1) | 2.9× | 1.9× |
| ml25m_poisson | 310670 | 2 | 1.5 | 31 (60.7) | 55 (63.9) | 66 (74.5) | 68 (78.6) | 55 (64.0) | 48 (54.7) | 1.1× | 0.9× |

- **Many fixed effects, `fast=false`:** with 7 or more parameters, LBFGS is 4.3–11× faster than the fastest derivative-free fit and 15–95× faster than the default.
  It needs 10–37 evaluations in this table, whatever the number of parameters.
- **Few parameters:** with 3–5 parameters and `fast=false`, LBFGS is 1.9–2.7× faster than the fastest derivative-free fit.
  With `fast=true` the factor is 0.7–3.7.
  Both ranges exclude `simulated`.
- **A costly gradient changes the result:** on `simulated` (crossed factors with 2000 and 100 levels and a random slope), a gradient costs as much as 10 evaluations of the objective, and LBFGS is slower than most of the derivative-free fits.
  Size and crossing alone do not cause this: the ratio is 1.4–2.0 on the `ml*` models, which are larger and also crossed, but have no random slope.
- **Accuracy:** LBFGS stops within 5e-5 of the lowest deviance found by any optimizer on every model, and PRIMA with its defaults within 4e-6.
  The derivative-free fits from NLopt that converged stop up to 4.6e-3 above it.
  PRIMA stops when the trust region is small and not when the objective changes little, so it spends some of its evaluations on this accuracy.

#### The initial step of the derivative-free optimizers

The poor results of NLopt's BOBYQA on the `ml25m` models are due to its initial steps and not to the algorithm.
For a parameter without bounds, NLopt's default initial step is the starting value of the parameter, or 1 if that is zero.
BOBYQA rescales the parameters by these steps, so a coefficient that happens to start close to zero can be changed only slowly.
NEWUOA uses the smallest of the steps for all parameters and does not rescale them.
For $\boldsymbol\theta$ the default is harmless, because the elements start at 1 or 0, but with `fast=false` the starting values of $\boldsymbol\beta$ are the estimates from a GLM.

With 22 parameters and `fast=false`:

| optimizer | initial step | evals `ml25m` | s | above best | evals `ml25m_poisson` | s | above best |
|---|---|--:|--:|--:|--:|--:|--:|
| NLopt BOBYQA | default | 2754† | 3604 | 4.6 | 3211† | 3603 | 20 |
| NLopt BOBYQA | 1, scaled | 454 | 751 | 2.1e-4 | 813 | 923 | 7.8e-6 |
| NLopt BOBYQA | 0.1, scaled | 268 | 352 | 3.3e-6 | 684 | 777 | 3.8e-3 |
| NLopt NEWUOA | default | 389 | 525 | 4.6e-3 | 1952 | 2179 | 1.1e-4 |
| NLopt NEWUOA | 0.1, unscaled | 356 | 466 | 2.2e-4 | 1003 | 1121 | 1.0e-4 |
| PRIMA NEWUOA | 1, scaled (default) | 515 | 842 | 1.4e-8 | 769 | 877 | 0 |
| PRIMA NEWUOA | 0.1, scaled | 328 | 429 | 1.5e-9 | 762 | 858 | 6.4e-7 |
| PRIMA BOBYQA | 1, scaled (default) | 575 | 913 | 1.9e-8 | 984 | 1114 | 3.8e-6 |
| PRIMA BOBYQA | 0.1, scaled | 347 | 454 | 0 | 1303 | 1462 | 8.0e-6 |
| `LD_LBFGS` | | 15 | 36 | 5.7e-6 | 37 | 71 | 4.7e-5 |

- With `fast=false`, the scaled step of 0.1 reduces the evaluations of BOBYQA on 12 of the 14 models, by factors of 1.4–3.0 on the smaller ones and at least 4.7 and 10 on the `ml25m` models.
  On `contra_slope` and `verbagg_slope` it increases them by a factor of 1.3.
- With `fast=true` it matters less and can go either way: BOBYQA needs between 1.7 times fewer and 1.3 times more evaluations.
- No derivative-free optimizer and no initial step is best on all models.
- NEWUOA is sensitive to the scaling of the covariates in the same way: on `grouseticks`, standardizing `height` reduces its evaluations from 2925 to 135, and those of BOBYQA from 759 to 213.

All fits were timed with the package code of commit 844414532; ∇/obj for the models other than `ml*` is from commit 282d4f64b.

### Limitations

- Adaptive Gauss-Hermite quadrature (`nAGQ > 1`) has a different objective; its gradient is not implemented.
- `gradient=:forwarddiff` is not available for GLMMs.
  The FiniteDiff extension provides a finite-difference gradient, which also supports `nAGQ > 1`, and the Hessian, computed for `nAGQ=1` from first differences of the analytic gradient.
- The default optimizer remains the derivative-free `:LN_NEWUOA`.

### Validation

`test/glmmgrad.jl` compares the gradient with five-point finite differences of the objective at the refined modes (`rtol` 1e-7) for

- logit, probit and complementary log-log links for scalar, vector-valued, crossed and partially crossed random-effects terms, and the log and square-root links for Poisson models with three terms;
- both `fast=false` and `fast=true`;
- RFP storage, prior weights and an offset.

The leverages, the solves with $\mathbf{L}$ and with $\mathbf{H}$, the derivatives with respect to $\eta$ and the stationarity of the refined modes are also tested separately, the leverages and solves against dense matrices.
