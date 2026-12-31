```@meta
CurrentModule = MixedModels
```

# Random-effects covariance structures

A random-effects term `(lhs | g)` with `S` columns in `lhs` has `S` random effects for each level of the grouping factor `g`.
Their covariance matrix is $\Sigma = \sigma^2 \lambda \lambda'$, where $\sigma$ is the residual standard deviation and $\lambda$ is the lower-triangular *relative covariance factor*.
The covariance parameters $\theta$ determine $\lambda$.

By default, the covariance matrix is *unstructured*: any positive-semidefinite matrix is allowed, and $\theta$ consists of the elements of the lower triangle of $\lambda$.
For `S = 3`, as in all the displays below, with $\sigma_i^2$ the relative variances and $\rho_{ij}$ the correlations:
```math
\lambda = \begin{bmatrix}
\theta_1 & 0 & 0 \\
\theta_2 & \theta_4 & 0 \\
\theta_3 & \theta_5 & \theta_6
\end{bmatrix},
\qquad
\lambda\lambda' = \begin{bmatrix}
\sigma_1^2 & \rho_{12}\sigma_1\sigma_2 & \rho_{13}\sigma_1\sigma_3 \\
\rho_{12}\sigma_1\sigma_2 & \sigma_2^2 & \rho_{23}\sigma_2\sigma_3 \\
\rho_{13}\sigma_1\sigma_3 & \rho_{23}\sigma_2\sigma_3 & \sigma_3^2
\end{bmatrix}.
```
This takes `S(S+1)/2` parameters, which grows quickly with `S`, and the estimates are often singular for terms with many random effects.
Wrapping the term in one of the functions below restricts $\Sigma$ to a structured form with fewer parameters.

| wrapper | covariance matrix (relative to $\sigma^2$) | number of parameters |
|:--|:--|:--|
| none | unstructured | `S(S+1)/2` |
| `zerocorr` | diagonal: independent random effects, each with its own variance | `S` |
| `homdiag` | scaled identity: independent random effects with a common variance | 1 |
| `homcs` | homogeneous compound symmetry: a common variance and a common correlation | 2 |
| `cs` | heterogeneous compound symmetry: separate variances and a common correlation | `S + 1` |
| `homar1` | homogeneous first-order autoregressive: a common variance and correlations $\rho^{\lvert i-j\rvert}$ | 2 |
| `ar1` | heterogeneous first-order autoregressive: separate variances and correlations $\rho^{\lvert i-j\rvert}$ | `S + 1` |
| `homtoep` | homogeneous Toeplitz: a common variance and correlations that depend only on $\lvert i-j\rvert$ | `S` |
| `toep` | heterogeneous Toeplitz: separate variances and correlations that depend only on $\lvert i-j\rvert$ | `2S - 1` |
| `kronhomcs` | Kronecker product of two `homcs` matrices, for the cells of a two-factor design | 3 |
| `rr` (with rank `k`) | reduced rank: rank at most `k` | `kS - k(k-1)/2` |

A wrapper is applied to an individual term, as in `cs(1 + x | g)` or `rr(1 + x + y | g, 2)`, so different terms of the same model can have different structures.

!!! warning "Experimental feature"
    Structured covariance matrices are an experimental feature, and the parameterizations described below may change in future releases.
    Such a change would affect $\theta$ and anything reported in terms of it, e.g. `m.θ`, the `fitlog`, profiles and bootstrap tables, but not the fitted model: for fully converged fits, the estimates of the variances, correlations and fixed effects and the value of the objective should not change.

## An example

The `machines` data contain scores of 6 workers, each of whom used each of three machines three times.
```@setup CovStruct
using DisplayAs
```
```@example CovStruct
using MixedModels, MixedModelsDatasets
machines = MixedModelsDatasets.dataset(:machines)
```

A random effect for each combination of worker and machine can be specified with the term `(0 + Machine | Worker)`, which has `S = 3` random effects per worker, one for each machine.
With an unstructured covariance matrix, the three variances and the three correlations are all estimated:
```@example CovStruct
fm_un = fit(MixedModel, @formula(score ~ 1 + Machine + (0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```

## Diagonal: `zerocorr`

[`zerocorr`](@ref) removes the correlations, keeping a separate variance for each random effect.
Here, $\lambda$ is diagonal and $\theta$ consists of its diagonal elements, the relative standard deviations:
```math
\lambda = \begin{bmatrix}
\theta_1 & 0 & 0 \\
0 & \theta_2 & 0 \\
0 & 0 & \theta_3
\end{bmatrix},
\qquad
\lambda\lambda' = \begin{bmatrix}
\theta_1^2 & 0 & 0 \\
0 & \theta_2^2 & 0 \\
0 & 0 & \theta_3^2
\end{bmatrix}.
```
```@example CovStruct
fm_zc = fit(MixedModel, @formula(score ~ 1 + Machine + zerocorr(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```

## Scaled identity: `homdiag`

[`homdiag`](@ref) additionally forces the variances to be equal, so that $\lambda = aI$ and $\theta = [a]$:
```math
\lambda = \begin{bmatrix}
a & 0 & 0 \\
0 & a & 0 \\
0 & 0 & a
\end{bmatrix},
\qquad
\lambda\lambda' = \begin{bmatrix}
a^2 & 0 & 0 \\
0 & a^2 & 0 \\
0 & 0 & a^2
\end{bmatrix}.
```
```@example CovStruct
fm_hd = fit(MixedModel, @formula(score ~ 1 + Machine + homdiag(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```
With one random effect per level of `Machine`, this is the same model as a scalar random effect for each combination of worker and machine:
```@example CovStruct
fm_wm = fit(MixedModel, @formula(score ~ 1 + Machine + (1 | Worker & Machine)), machines)
objective(fm_hd), objective(fm_wm)
```

## Homogeneous compound symmetry: `homcs`

[`homcs`](@ref) allows a common variance and a common correlation $\rho$ of all pairs of random effects.
It is parameterized by $\theta = [a, g]$, the two distinct singular values of $\lambda$:
```math
\lambda\lambda' = a^2\left(I - \frac{J}{S}\right) + g^2\,\frac{J}{S},
```
where $J$ is the matrix of ones.
The common variance (relative to $\sigma^2$) is $\left((S-1)a^2 + g^2\right)/S$ and the common correlation is
```math
\rho = \frac{g^2 - a^2}{(S-1)a^2 + g^2}.
```
As $a$ and $g$ range over the non-negative numbers, $\rho$ covers the whole range $[-1/(S-1), 1]$ allowed for a compound-symmetric covariance matrix: $g = 0$ gives $\rho = -1/(S-1)$, $a = g$ gives $\rho = 0$ and $a = 0$ gives $\rho = 1$.
With $v = \left((S-1)a^2 + g^2\right)/S$ the common variance, $\lambda$ is $\sqrt{v}$ times the lower Cholesky factor $L_\rho$ of the correlation matrix:
```math
\lambda = \sqrt{v}\,L_\rho, \quad
L_\rho = \begin{bmatrix}
1 & 0 & 0 \\
\rho & \ell_2 & 0 \\
\rho & c_2 & \ell_3
\end{bmatrix},
\qquad
\lambda\lambda' = \begin{bmatrix}
v & v\rho & v\rho \\
v\rho & v & v\rho \\
v\rho & v\rho & v
\end{bmatrix},
```
where $\ell_2 = \sqrt{1 - \rho^2}$, $c_2 = \rho\sqrt{(1 - \rho)/(1 + \rho)}$ and $\ell_3 = \sqrt{(1 - \rho)(1 + 2\rho)/(1 + \rho)}$.
Each column of $L_\rho$ is constant below the diagonal.
At $\rho = -1/2 = -1/(S-1)$, $\ell_3 = 0$; at $\rho = 1$, only the first column is nonzero.
```@example CovStruct
fm_hcs = fit(MixedModel, @formula(score ~ 1 + Machine + homcs(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```
With one random effect per level of `Machine`, this is the classical model with random effects for worker and for each combination of worker and machine, except that it also allows a negative correlation:
```@example CovStruct
fm_nest = fit(MixedModel, @formula(score ~ 1 + Machine + (1 | Worker) + (1 | Worker & Machine)), machines)
objective(fm_hcs), objective(fm_nest)
```

## Heterogeneous compound symmetry: `cs`

[`cs`](@ref) allows a separate variance for each random effect and a common correlation $\rho$ of all pairs of random effects.
It is parameterized by $\theta = [d_1, \ldots, d_S, b]$, where the $d_i$ are the relative standard deviations and $b$ determines the correlation through $c = 2b + Sb^2$ and $\rho = c/(1 + c)$:
```math
\lambda\lambda' = D R D, \qquad D = \operatorname{diag}(d_1, \ldots, d_S), \qquad R = \frac{I + cJ}{1 + c}.
```
The correlation is $0$ at $b = 0$ and $-1/(S-1)$ at $b = -1/S$, and it approaches $1$ as $b$ goes to infinity.
$\lambda$ is the Cholesky factor $L_\rho$ of the correlation matrix (see `homcs` above) with its rows scaled by the $|d_i|$:
```math
\lambda = \begin{bmatrix}
|d_1| & 0 & 0 \\
|d_2|\rho & |d_2|\ell_2 & 0 \\
|d_3|\rho & |d_3|c_2 & |d_3|\ell_3
\end{bmatrix},
\qquad
\lambda\lambda' = \begin{bmatrix}
d_1^2 & \rho d_1 d_2 & \rho d_1 d_3 \\
\rho d_1 d_2 & d_2^2 & \rho d_2 d_3 \\
\rho d_1 d_3 & \rho d_2 d_3 & d_3^2
\end{bmatrix}.
```
```@example CovStruct
fm_cs = fit(MixedModel, @formula(score ~ 1 + Machine + cs(0 + Machine | Worker)), machines)
DisplayAs.Text(ans) # hide
```
For `S = 2`, heterogeneous compound symmetry is the same as an unstructured covariance matrix, as there is only one correlation.
`cs` requires `S ≥ 2`.

## Autoregressive: `homar1` and `ar1`

[`homar1`](@ref) and [`ar1`](@ref) impose a first-order autoregressive (AR(1)) structure: the correlation of the $i$th and $j$th random effects is $\rho^{\lvert i-j\rvert}$, decaying with their distance.
This is meant for random effects that are ordered and equally spaced, e.g. one random effect per level of a factor for time or position, as in `ar1(0 + time | subj)`.
The order is that of the columns of the model matrix of the term, i.e. for a factor the order of its levels.

The correlation is parameterized by an angle $\varphi$ with $\rho = \sin\varphi$, so that both singular boundaries $\rho = \pm 1$ are attained at finite values, $\varphi = \pm\pi/2$.
The lower Cholesky factor $L_\varphi$ of the correlation matrix has a closed form, with $s = \sin\varphi$ and $c = \cos\varphi$:
```math
L_\varphi = \begin{bmatrix}
1 & 0 & 0 \\
s & c & 0 \\
s^2 & sc & c
\end{bmatrix},
\qquad
L_\varphi L_\varphi' = \begin{bmatrix}
1 & \rho & \rho^2 \\
\rho & 1 & \rho \\
\rho^2 & \rho & 1
\end{bmatrix}.
```
All columns but the first are scaled by $c$, so $L_\varphi L_\varphi'$ depends on $\varphi$ only through $\rho = \sin\varphi$.

For `homar1`, $\theta = [d, \varphi]$ and $\lambda = d\,L_\varphi$, so that $\lambda\lambda' = d^2 L_\varphi L_\varphi'$.
For `ar1`, $\theta = [d_1, \ldots, d_S, \varphi]$ and the rows of $L_\varphi$ are scaled by the $|d_i|$, as for `cs`:
```math
\lambda = \begin{bmatrix}
|d_1| & 0 & 0 \\
|d_2|s & |d_2|c & 0 \\
|d_3|s^2 & |d_3|sc & |d_3|c
\end{bmatrix},
\qquad
\lambda\lambda' = \begin{bmatrix}
d_1^2 & \rho d_1 d_2 & \rho^2 d_1 d_3 \\
\rho d_1 d_2 & d_2^2 & \rho d_2 d_3 \\
\rho^2 d_1 d_3 & \rho d_2 d_3 & d_3^2
\end{bmatrix}.
```
For `S = 2`, `ar1` is the same as an unstructured covariance matrix and `homar1` the same as `homcs`.
Both require `S ≥ 2`.

In the `sleepstudy` data, the reaction times of each subject were measured on 10 consecutive days.
A random effect for each subject and day, with correlations that decay over the days, is an alternative to the usual random intercept and slope for `days`:
```@example CovStruct
using DataFrames
sleepstudy = DataFrame(MixedModelsDatasets.dataset(:sleepstudy))
sleepstudy.dayf = string.(sleepstudy.days)   # levels "0", …, "9" sort in the right order
fm_har1 = fit(MixedModel, @formula(reaction ~ 1 + days + homar1(0 + dayf | subj)), sleepstudy)
DisplayAs.Text(ans) # hide
```
```@example CovStruct
fm_ar1 = fit(MixedModel, @formula(reaction ~ 1 + days + ar1(0 + dayf | subj)), sleepstudy)
DisplayAs.Text(ans) # hide
```
The estimated correlation of two consecutive days is
```@example CovStruct
sin(last(fm_ar1.θ))
```
`homar1` is nested in `ar1`, and both can be compared with the model with a random intercept and slope by an information criterion:
```@example CovStruct
fm_slope = fit(MixedModel, @formula(reaction ~ 1 + days + (1 + days | subj)), sleepstudy)
lrtest(fm_har1, fm_ar1)
```
```@example CovStruct
DataFrame(; model=["homar1", "ar1", "1 + days"],
          dof=dof.([fm_har1, fm_ar1, fm_slope]),
          aic=aic.([fm_har1, fm_ar1, fm_slope]),
          bic=bic.([fm_har1, fm_ar1, fm_slope]))
```
AIC prefers `ar1` to the random intercept and slope, while BIC, with its larger penalty for the 8 additional parameters, hardly distinguishes the two.

With one observation per subject and day, the variance of the per-day random effects and the residual variance are distinguished only through the correlation structure.
For short series or a correlation that is close to zero, the residual standard deviation may then be poorly determined.

## Toeplitz: `homtoep` and `toep`

[`homtoep`](@ref) and [`toep`](@ref) generalize the AR(1) structures: the correlation of the $i$th and $j$th random effects is $r_{\lvert i-j\rvert}$, an arbitrary function of the distance $\lvert i-j\rvert$, with $S - 1$ free correlations $r_1, \ldots, r_{S-1}$.
As for AR(1), the random effects are taken to be ordered and equally spaced.

Not every sequence $r_1, \ldots, r_{S-1}$ gives a positive-definite correlation matrix.
Instead, the correlations are parameterized by the *partial autocorrelations* $\pi_1, \ldots, \pi_{S-1}$: $\pi_h$ is the correlation of two random effects at distance $h$ given the $h - 1$ random effects between them.
Any $\pi_h \in (-1, 1)$ give a positive-definite Toeplitz correlation matrix and every such matrix arises in this way.
As for AR(1), each $\pi_h$ is the sine of an angle, $\pi_h = \sin\varphi_h$, so the canonical region is the box $-\pi/2 \le \varphi_h \le \pi/2$, and $\lvert\pi_h\rvert = 1$, which makes the correlation matrix singular with rank $h$, is attained at finite values.
For `S = 3`, with $s_h = \sin\varphi_h$ and $c_h = \cos\varphi_h$, the Cholesky factor of the correlation matrix and the correlation matrix are
```math
L_\varphi = \begin{bmatrix}
1 & 0 & 0 \\
s_1 & c_1 & 0 \\
s_1^2(1 - s_2) + s_2 & s_1(1 - s_2)c_1 & c_1 c_2
\end{bmatrix},
\qquad
L_\varphi L_\varphi' = \begin{bmatrix}
1 & r_1 & r_2 \\
r_1 & 1 & r_1 \\
r_2 & r_1 & 1
\end{bmatrix},
```
with $r_1 = \pi_1$ and $r_2 = \pi_1^2 + \pi_2(1 - \pi_1^2)$.
In general, $L_\varphi$ is computed from the Durbin–Levinson recursion, which gives the coefficients of the autoregressions of each random effect on the preceding ones, without square roots or divisions, so it is finite and smooth for all $\varphi$.

For `homtoep`, $\theta = [d, \varphi_1, \ldots, \varphi_{S-1}]$ and $\lambda = d\,L_\varphi$; for `toep`, $\theta = [d_1, \ldots, d_S, \varphi_1, \ldots, \varphi_{S-1}]$ and the $i$th row of $L_\varphi$ is scaled by $|d_i|$:
```math
\lambda\lambda' = \begin{bmatrix}
d_1^2 & r_1 d_1 d_2 & r_2 d_1 d_3 \\
r_1 d_1 d_2 & d_2^2 & r_1 d_2 d_3 \\
r_2 d_1 d_3 & r_1 d_2 d_3 & d_3^2
\end{bmatrix}.
```
The AR(1) structure is the special case $\varphi_2 = \cdots = \varphi_{S-1} = 0$, i.e. no partial autocorrelation beyond distance 1, and a compound-symmetric correlation matrix is also Toeplitz.
For `S = 2`, `toep` is the same as an unstructured covariance matrix and `homtoep` the same as `homcs`.

For the `sleepstudy` data, `toep` has 8 more parameters than `ar1`.
For terms with many random effects such as this one, the default derivative-free optimizer can stop well short of the optimum of a `toep` model, here even at a worse value of the objective than the optimum of the nested `ar1` model.
A gradient-based optimizer is faster and more reliable:
```@example CovStruct
fm_toep = fit(MixedModel, @formula(reaction ~ 1 + days + toep(0 + dayf | subj)), sleepstudy;
              optimizer=:LD_LBFGS)
lrtest(fm_ar1, fm_toep)
```
The additional partial autocorrelations do not improve the fit significantly, so the simpler AR(1) structure is adequate for these data.

## Kronecker product: `kronhomcs`

In a design with two crossed within-group factors `A` and `B`, e.g. two experimental manipulations within each subject, the random effects for the cell means, `(0 + A & B | g)`, have an unstructured covariance matrix with `S(S+1)/2` parameters for the $S = n_A n_B$ cells, e.g. 78 for a $3 \times 4$ design.
[`kronhomcs`](@ref) assumes instead that the covariance matrix is *separable*:
```math
\lambda\lambda' = r^2 \, (R_B \otimes R_A),
```
where $R_A$ and $R_B$ are homogeneous compound-symmetric matrices of dimension $n_A$ and $n_B$ with correlations $\rho_A$ and $\rho_B$.
All cells have a common variance, the correlation of two cells that differ only in the level of `A` is $\rho_A$, of two cells that differ only in the level of `B` is $\rho_B$, and of two cells that differ in both is $\rho_A \rho_B$.
This takes 3 parameters, whatever the numbers of levels.
The cells are ordered with `A` varying fastest, as in the columns for `A & B`; for $n_A = n_B = 2$, with $\ell_A = \sqrt{1 - \rho_A^2}$ and $\ell_B = \sqrt{1 - \rho_B^2}$,
```math
\lambda = r \begin{bmatrix}
1 & 0 & 0 & 0 \\
\rho_A & \ell_A & 0 & 0 \\
\rho_B & 0 & \ell_B & 0 \\
\rho_A\rho_B & \ell_A\rho_B & \rho_A\ell_B & \ell_A\ell_B
\end{bmatrix},
\qquad
\lambda\lambda' = r^2 \begin{bmatrix}
1 & \rho_A & \rho_B & \rho_A\rho_B \\
\rho_A & 1 & \rho_A\rho_B & \rho_B \\
\rho_B & \rho_A\rho_B & 1 & \rho_A \\
\rho_A\rho_B & \rho_B & \rho_A & 1
\end{bmatrix}.
```
In general, $\lambda = r\,(L_B \otimes L_A)$, where $L_A$ and $L_B$ are the Cholesky factors of $R_A$ and $R_B$, so $\lambda$ is lower triangular.

The overall scale of a Kronecker product cannot be attributed to one of its factors, so it is carried by $r$ alone and $\theta = [r, \alpha_A, \alpha_B]$.
Each factor is parameterized by an angle: $R_A$ has diagonal $1 + (n_A - 2)\cos(2\alpha_A)/n_A$ and off-diagonal $-2\cos(2\alpha_A)/n_A$, which is the identity at $\alpha_A = \pi/4$.
This gives $\rho_A = -1/(n_A - 1)$ at $\alpha_A = 0$ and $\rho_A = 1$ at $\alpha_A = \pi/2$, so both singular boundaries are at finite values and the canonical region is $r \ge 0$, $0 \le \alpha_A, \alpha_B \le \pi/2$; for $n_A = 2$, $\rho_A = -\cos(2\alpha_A)$.

The left-hand side of the term must be the interaction of two categorical variables without an intercept, `0 + A & B`, for which StatsModels uses one indicator column for each cell (full dummy coding), and each factor must have at least two levels.
The common correlation along a factor is a statement about the cells, so the structure is not defined for contrast-coded random effects such as `1 + A * B`.

Separability is related to the decomposition of the variability between subjects into variance components, `(1 | g) + (1 | g & A) + (1 | g & B) + (1 | g & A & B)`.
Both models have the same eigenvectors, and their covariance matrices are determined by four eigenvalues, one for each of the grand mean, the main effects of `A` and `B` and the interaction.
The variance-components model requires the four variances to be non-negative and so the correlations to be non-negative, whereas `kronhomcs` allows negative correlations but constrains the four eigenvalues: the ratio of the eigenvalues for the interaction and for the main effect of `A` is the same as the ratio of those for the main effect of `B` and for the grand mean.
Neither model is a special case of the other.

The `verbagg` data have a $3 \times 2$ design within subjects: the type of verbally aggressive behavior, `btype`, and whether the subject would want to or would do it, `mode`.
For these binary responses, `kronhomcs` fits much better than a common correlation of all cells, with one more parameter:
```@example CovStruct
verbagg = MixedModels.dataset(:verbagg)
gm_hcs = fit(MixedModel,
             @formula(r2 ~ 1 + anger + gender + btype * mode +
                           homcs(0 + btype & mode | subj) + (1 | item)),
             verbagg, Bernoulli(); fast=true)
gm_kron = fit(MixedModel,
              @formula(r2 ~ 1 + anger + gender + btype * mode +
                            kronhomcs(0 + btype & mode | subj) + (1 | item)),
              verbagg, Bernoulli(); fast=true)
(; hcs=(; dof=dof(gm_hcs), aic=aic(gm_hcs)), kron=(; dof=dof(gm_kron), aic=aic(gm_kron)))
```
```@example CovStruct
VarCorr(gm_kron)
```
The correlation of the responses of a subject is $0.65$ between the types of behavior for the same mode and $0.78$ between the modes for the same type, and $0.65 \times 0.78 \approx 0.51$ when both differ.

## Reduced rank: `rr`

[`rr`](@ref) restricts $\Sigma$ to rank at most `k`, which is given as the second argument, e.g. `rr(1 + x + y | g, 2)`.
The `S` random effects then vary in a `k`-dimensional subspace: they are linear combinations of `k` latent random effects, as in a factor analysis without specific variances.
$\lambda$ is restricted to its first `k` columns, an `S × k` lower-trapezoidal matrix, and $\theta$ consists of its elements, as for an unstructured term.
Every positive-semidefinite matrix of rank at most `k` has a factor of this form, so the variances and correlations are otherwise unconstrained.
For `S = 3` and `k = 2`:
```math
\lambda = \begin{bmatrix}
\theta_1 & 0 & 0 \\
\theta_2 & \theta_4 & 0 \\
\theta_3 & \theta_5 & 0
\end{bmatrix},
\qquad
\lambda\lambda' = \begin{bmatrix}
\theta_1^2 & \theta_1\theta_2 & \theta_1\theta_3 \\
\theta_1\theta_2 & \theta_2^2 + \theta_4^2 & \theta_2\theta_3 + \theta_4\theta_5 \\
\theta_1\theta_3 & \theta_2\theta_3 + \theta_4\theta_5 & \theta_3^2 + \theta_5^2
\end{bmatrix}.
```
Compared with the unstructured term, $\theta_6$ is fixed at zero, so $\lambda\lambda'$ is singular.
For `k = 1`, all correlations are $\pm 1$; for `k ≥ S`, the term is unstructured.

Unlike the other structures, `rr` does not require the random effects to be on comparable scales: a linear recoding of `lhs` does not change the rank of $\Sigma$, so the fitted model does not depend on the contrast coding or the order of the random effects.

## Choosing the rank: an example

The maximal model for the `kb07` data, with all 8 fixed effects of the $2 \times 2 \times 2$ design varying by subject and by item, is a classic example of an overparameterized model.
Each random-effects term has `S = 8` and thus 36 covariance parameters:
```@example CovStruct
kb07 = MixedModelsDatasets.dataset(:kb07)
contrasts = Dict(:spkr => EffectsCoding(), :prec => EffectsCoding(), :load => EffectsCoding())
fm_max = fit(MixedModel,
             @formula(rt_trunc ~ 1 + spkr * prec * load +
                                 (1 + spkr * prec * load | subj) +
                                 (1 + spkr * prec * load | item)),
             kb07; contrasts)
DisplayAs.Text(ans) # hide
```
The fit is singular:
```@example CovStruct
issingular(fm_max)
```
The cumulative proportion of the variance accounted for by the principal components of each estimated $\Sigma$ shows that it has rank 4 for subjects and 5 for items, so that half of the dimensions are not needed:
```@example CovStruct
MixedModels.rePCA(fm_max)
```
Instead of removing random effects to arrive at a simpler model, the rank of $\Sigma$ can be reduced directly.
We fit the models with ranks 1 to 4 for both terms:
```@example CovStruct
fits = Dict(
    (ks, ki) => fit(MixedModel,
                    @eval(@formula(rt_trunc ~ 1 + spkr * prec * load +
                                              rr(1 + spkr * prec * load | subj, $ks) +
                                              rr(1 + spkr * prec * load | item, $ki))),
                    kb07; contrasts, progress=false)
    for ks in 1:4, ki in 1:4)
ranks = DataFrame([(; subj, item, dof=dof(m), objective=objective(m), aic=aic(m), bic=bic(m))
                   for ((subj, item), m) in fits])
sort!(ranks, :aic)
```
(The `@eval` interpolates the ranks into the formula, as the arguments of `@formula` are not evaluated.)

The model with rank 4 for both terms has the same objective as the maximal model, up to the tolerance of the optimization, with 20 fewer parameters:
```@example CovStruct
objective(fm_max), objective(fits[(4, 4)])
```
AIC prefers rank 2 for items with rank 2 or 3 for subjects, which fit equally well, and BIC prefers rank 1 for subjects and 2 for items.
Models with the same rank for subjects are nested in the rank for items and vice versa, so the selected model can also be compared with the maximal model by a likelihood-ratio test:
```@example CovStruct
fm_rr = fits[(2, 2)]
lrtest(fm_rr, fits[(4, 4)], fm_max)
```
The reduced-rank model keeps all 8 random effects for each subject and item, and so the full random-effects structure of the design, but with 39 instead of 81 parameters:
```@example CovStruct
fm_rr
DisplayAs.Text(ans) # hide
```

Because $\lambda$ enters $\Sigma$ without absolute values or other kinks, gradient-based optimizers work well for `rr` models and are often faster than the default derivative-free optimizer, e.g. `fit(MixedModel, f, kb07; contrasts, optimizer=:LD_LBFGS)`.

## Comparing structures

The structures are nested: `homdiag` is a special case of both `zerocorr` and `homcs`, `homcs` is a special case of `cs`, and `zerocorr` and `cs` are special cases of the unstructured covariance matrix.
Likewise, `homdiag` is a special case of `homar1` (at $\rho = 0$), `homar1` of `ar1`, and `zerocorr` and `ar1` are special cases of the unstructured covariance matrix.
`homar1` and `homcs` are special cases of `homtoep`, `ar1` and `cs` of `toep`, `homtoep` of `toep`, and `toep` of the unstructured covariance matrix.
`homdiag` is a special case of `kronhomcs` (at $\alpha_A = \alpha_B = \pi/4$), and `kronhomcs` of the unstructured covariance matrix; `kronhomcs` and `homcs` are not nested.
Nested models can be compared with likelihood-ratio tests, which use these rules to check that the models are nested.
If the columns of the random-effects terms differ, e.g. for different codings, then there is a warning that the models may not be nested.
[`isnestedcov`](@ref) is a stricter check that compares the covariance structures numerically.
```@example CovStruct
lrtest(fm_hd, fm_hcs, fm_cs, fm_un)
```
```@example CovStruct
lrtest(fm_hd, fm_zc, fm_un)
```
Here `cs` fits nearly as well as the unstructured model, with two fewer parameters, and much better than `homcs`.

For `rr`, the model with rank `k` is a special case of the model with rank `k + 1`, and the model with rank `S` is the unstructured model; see the example above.

## The coding of the random effects matters

An unstructured covariance matrix gives the same model for any linear reparameterization of the random effects, e.g. for different contrast codings in `lhs`.
This is not the case for the structured forms other than `rr`, which constrain the random effects as they are coded.
For example, `cs(1 + Machine | Worker)` constrains the random intercept and the two random contrasts between machines to have a common correlation, which is a different model from `cs(0 + Machine | Worker)`:
```@example CovStruct
fm_cs1 = fit(MixedModel, @formula(score ~ 1 + Machine + cs(1 + Machine | Worker)), machines)
objective(fm_cs), objective(fm_cs1)
```
The assumptions of common variances and correlations are most natural when the random effects are on comparable scales, e.g. one random effect for each level of a factor as above.
For `ar1`, `homar1`, `toep` and `homtoep`, the order of the random effects matters as well.
`kronhomcs` requires the cell-means coding `0 + A & B`.

## Parameters, singular fits and inference

For the structured forms, the parameter vector $\theta$, as reported by `m.θ`, in the `fitlog` of the `optsum`, in profiles and in the bootstrap, holds the parameters of the structure described above, not the elements of $\lambda$.
The optimization is unconstrained, followed by a mapping of $\theta$ into a canonical region, given by `lowerbd(m)`, without changing $\Sigma$: all parameters are non-negative, except for $b$ in `cs`, which is at least $-1/S$.
For `rr`, $\theta$ consists of the elements of $\lambda$, as for unstructured terms, and only the diagonal elements of $\lambda$ are non-negative.
For `ar1`, `homar1`, `toep` and `homtoep`, the angles $\varphi$ are also bounded above: $-\pi/2 \le \varphi \le \pi/2$, as given by `lowerbd(m)` and [`upperbd`](@ref)`(m)`.
For `kronhomcs`, the angles are bounded by $0 \le \alpha_A, \alpha_B \le \pi/2$.

A fit is singular if $\theta$ is on the boundary of the canonical region, e.g. a zero variance or a common correlation of $-1/(S-1)$.
For `cs`, a correlation of $1$ is attained only as $b$ goes to infinity, so [`issingular`](@ref) considers such a term singular when the smallest singular value of the Cholesky factor of its correlation matrix is less than `optsum.xtol_zero_abs`.
For `ar1` and `homar1`, a correlation of $1$ is attained at the upper bound $\varphi = \pi/2$, and such a term is considered singular when $\cos\varphi = \sqrt{1 - \rho^2}$, the smallest diagonal element of $L_\varphi$, is less than `optsum.xtol_zero_abs`.
Likewise, a `toep` or `homtoep` term is considered singular when the smallest diagonal element of $L_\varphi$, $\prod_h \lvert\cos\varphi_h\rvert$, is less than `optsum.xtol_zero_abs`.
A `kronhomcs` term is considered singular when the smaller of the two distinct singular values of the factor of $R_A$ or $R_B$, $\sqrt{2}\min(\lvert\cos\alpha\rvert, \lvert\sin\alpha\rvert)$, is less than `optsum.xtol_zero_abs`.

Models with structured covariances support profiling (`profile`), the parametric bootstrap (`parametricbootstrap`) and generalized linear mixed models.

## Limitations

- A term with a structured covariance other than `zerocorr` and `rr` may not share its grouping factor with another random-effects term, as terms with the same grouping factor are otherwise combined into one term; such a model raises an error.
  `zerocorr` and `rr` terms are combined with the other terms as usual, keeping their structure as a diagonal block of the combined $\lambda$.
- The wrappers cannot be nested, e.g. `zerocorr(cs(lhs | g))` raises an error.
- In particular, a random intercept cannot be combined with an `ar1` or `toep` term for the same grouping factor, as in `(1 | subj) + ar1(0 + time | subj)`.
  A copy of the grouping variable under another name, e.g. `subj2`, avoids the combination of the terms.
- For a scalar term (`S = 1`), `homdiag` and `rr` make no difference.
- `kronhomcs` supports only two factors, each with a homogeneous compound-symmetric covariance matrix.
- For `cs` terms with `S ≥ 3`, the default derivative-free optimizer can stop short of the optimum, especially when the common correlation is large or a variance is estimated as zero.
  A gradient-based optimizer, e.g. `fit(MixedModel, f, data; optimizer=:LD_LBFGS)`, usually reaches a better optimum and is faster, but the objective of such models can have several local optima (differing in which variances are estimated as zero), and neither optimizer finds the best one in every case.
  Comparing the objectives of fits with both is cheap insurance.
- The same holds for `toep` and `homtoep` terms, whose likelihood can also have several local optima.
  For profiles, the conditional fits for the fixed effects can then jump between local optima, which makes the profile non-monotone.
  `profile` then skips the splines for the affected coefficient with a warning, and `confint` reports `NaN` limits for it.

## Implementation

Each random-effects term carries a [`CovarianceStructure`](@ref) that maps $\theta$ to $\lambda$: [`Unstructured`](@ref) for ordinary, `zerocorr` and `rr` terms, [`ScaledIdentity`](@ref) for `homdiag`, [`CompoundSymmetry`](@ref) for `homcs` and `cs` and [`Autoregressive`](@ref) for `homar1` and `ar1`, [`Toeplitz`](@ref) for `homtoep` and `toep` and [`KroneckerHomCS`](@ref) for `kronhomcs`.

### From $\theta$ to $\lambda$

For unstructured, `zerocorr` and `rr` terms, the elements of $\theta$ are copied directly into the lower triangle, the diagonal or the first `k` columns of the lower triangle of $\lambda$; the other elements of $\lambda$ are zero.
For the other structures, the current $\theta$ is stored in the structure itself and the internal function `updateλ!` writes the corresponding $\lambda$:

- for `homdiag`, $\lambda$ is a `Diagonal` matrix with all diagonal elements equal to $a$;
- for `homcs` and `cs`, $\lambda$ is the lower Cholesky factor of the compound-symmetric matrix $\lambda\lambda'$.
  Each column of this factor is constant below the diagonal, so it is computed by a recursion that takes $O(S)$ operations per column rather than by a general Cholesky factorization.
  For `cs`, the factor of the correlation matrix $R$ is computed first and its $i$th row is then scaled by $|d_i|$.
- for `homar1` and `ar1`, $\lambda$ is the closed-form factor $L_\varphi$ above, scaled by $d$ or with its $i$th row scaled by $|d_i|$;
- for `homtoep` and `toep`, $L_\varphi = U C$, where $U$ is the inverse of the unit lower-triangular matrix of the negated Durbin–Levinson coefficients and $C$ is diagonal with $C_{jj} = \prod_{h<j} \cos\varphi_h$, scaled in the same way;
- for `kronhomcs`, $\lambda = r\,(L_B \otimes L_A)$, with $L_A$ and $L_B$ computed by the same recursion as for `homcs`.

The rest of the evaluation of the objective uses only $\lambda$, so it is the same as for an unstructured term with the same `S` and costs about the same.
A structured term reduces the number of parameters that the optimizer has to search over, not the cost of evaluating the objective.

### Unconstrained optimization and canonicalization

As for unstructured terms, the optimizer searches over all of $\mathbb{R}^{n_\theta}$ without bounds.
The parameterizations are chosen so that every value of $\theta$ gives a positive-semidefinite $\lambda\lambda'$ of the required form, and so that the singular boundaries, apart from a `cs` correlation of $1$, are reached at finite values of $\theta$:

- $a$, $g$ and the $d_i$ enter only through their absolute values, so changing their sign does not change $\Sigma$;
- the map $b \mapsto c = 2b + Sb^2$ is symmetric about $b = -1/S$, where it reaches its minimum $c = -1/S$, i.e. $\rho = -1/(S-1)$.

Using the absolute value of $d_i$ keeps all the correlations of a `cs` term equal.
If $\lambda$ were scaled by $d_i$ itself, a negative $d_i$ would change the sign of all correlations involving the $i$th random effect, and for `S ≥ 3` the optimizer could leave the compound-symmetric family.

After the optimization, $\theta$ is mapped into the canonical region given by `lowerbd(m)` without changing $\Sigma$: $a$, $g$ and the $d_i$ are replaced by their absolute values and a value of $b$ below $-1/S$ is reflected about $-1/S$.
For `homar1`, `ar1`, `homtoep` and `toep`, each $\varphi$ is mapped into $[-\pi/2, \pi/2]$ without changing its sine.
For `kronhomcs`, $r$ is replaced by its absolute value and each $\alpha$ is mapped into $[0, \pi/2]$ without changing $\cos(2\alpha)$.
This is the counterpart of flipping the signs of the columns of $\lambda$ with a negative diagonal element for unstructured terms.
Afterwards, as for unstructured terms, parameters with a lower bound of $0$ (but not $b$) that are smaller than `optsum.xtol_zero_abs` are set to zero if this increases the objective by at most `optsum.ftol_zero_abs`.

The optimization starts from the value of $\theta$ for which $\lambda\lambda' = I$: $a = 1$ for `homdiag`, $a = g = 1$ for `homcs` and $d_i = 1$, $b = 0$ for `cs`.

### Difficult regions for the optimizer

Two features of the `cs` parameterization make some optima hard to reach:

- **A correlation near 1.** $\rho$ approaches $1$ only as $b$ goes to infinity, and $d\rho/db$ decreases like $b^{-3}$, so the objective is nearly flat in $b$ when the estimated correlation is large.
  Derivative-free optimizers then shrink their trust region and stop before reaching the optimum.
  Gradient-based optimizers can also stop on the flat stretch if the change in the objective per iteration falls below `optsum.ftol_abs`; setting `ftol_abs` to zero avoids this.
- **A zero variance.** Because $\lambda$ depends on $|d_i|$, the objective has a kink at $d_i = 0$, and an optimum with a zero variance lies at the kink.
  Derivative-free optimizers often stop near, but not at, such an optimum.

For `homcs`, both singular boundaries are at finite values ($a = 0$ or $g = 0$), so neither problem arises.
A parameterization of the `cs` correlation by an angle, which puts both of its limits at finite values, was evaluated and not adopted: it narrowed but did not close the gap for derivative-free optimizers and made no difference for gradient-based ones.

Gradient-based optimizers such as `:LD_LBFGS` work with structured terms.
The gradient of the objective is first computed with respect to the elements of $\lambda$ and then transformed to a gradient with respect to $\theta$ by the chain rule through the map from $\theta$ to $\lambda$.
The derivative-free optimizer remains the default because the objective of `cs` models can have several local optima, and in some of the models we benchmarked a gradient-based optimizer converged to a worse one than the default optimizer (see `benchmark/structured_optimizers.jl` in the package repository).

### Profiling

Profiles are computed over the structure's parameters, so a `cs` term has a profile for each $d_i$ and for $b$, not for the elements of $\lambda$ or for $\rho$ directly.
When the correlation is close to 1, the profile for $b$ levels off, as larger values of $b$ change $\rho$ only slightly.
Points from this level stretch are left out of the splines used to interpolate the profile, so that the splines remain monotone.
The profiles for the angles $\varphi$ of `ar1`, `homar1`, `toep` and `homtoep` terms stop at the bounds $\pm\pi/2$, and those for the angles $\alpha$ of `kronhomcs` terms at $0$ and $\pi/2$.
