# Conditional modes of a GLMM: PIRLS and Newton's method

These notes supplement §8 of [`gradient-writeup.md`](gradient-writeup.md), "Accuracy of the conditional modes", and use its notation.
They explain why the gradient of the Laplace approximation is evaluated after refining the result of `pirls!` by Newton's method (`_refinemodes!` in `src/glmmgradient.jl`).

In short, both methods solve for the same conditional modes, but they differ in the curvature matrix and in the function that controls the step size.
For non-canonical links, PIRLS converges more slowly and can stop too early for the gradient.

## The problem

For given $\boldsymbol\beta$ and $\boldsymbol\theta$, the conditional modes $\tilde{\mathbf{u}}$ minimize the penalized deviance $\sum_i d_i(\eta_i) + \|\mathbf{u}\|^2$.
Half of its negative gradient is

$$
\mathbf{r}(\mathbf{u}) = \boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{s} - \mathbf{u},
\qquad
s_i = \frac{(y_i-\mu_i)\mu_i'}{V(\mu_i)},
$$

so $\mathbf{r}(\tilde{\mathbf{u}}) = \mathbf{0}$.
Both methods take steps $\boldsymbol\delta$ that solve a linear system with the right-hand side $\mathbf{r}(\mathbf{u})$:

| | PIRLS | Newton |
|---|---|---|
| matrix | $\mathbf{M} = \boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{W}\mathbf{Z}\boldsymbol\Lambda + \mathbf{I}$ | $\mathbf{H} = \boldsymbol\Lambda^\top\mathbf{Z}^\top\mathbf{W}^o\mathbf{Z}\boldsymbol\Lambda + \mathbf{I}$ |
| weights | expected information, $w = \mu'^2/V(\mu)$ | observed information, $w^o = w - s(\kappa - \nu)$ |
| sign of the weights | never negative | can be negative |
| solved with | the Cholesky factor $\mathbf{L}$, which the objective needs anyway | conjugate gradients, preconditioned with $\mathbf{L}\mathbf{L}^\top$ |
| step halved if it increases | the objective, including $\log\lvert\mathbf{M}\rvert$ | the penalized deviance |
| stops when | the change in the objective is small | the step is small |

With `fast=true`, $\boldsymbol\beta$ is updated together with $\mathbf{u}$ in both methods.

## Rate of convergence

- **Canonical links:** $\kappa = \nu$, so $w^o = w$ and $\mathbf{H} = \mathbf{M}$.
  PIRLS is then Newton's method and converges quadratically.
- **Other links:** $\mathbf{M}$ only approximates $\mathbf{H}$.
  Close to the solution, each step multiplies the error by $\mathbf{I} - \mathbf{M}^{-1}\mathbf{H}$, so PIRLS converges linearly.

The table shows the error $\max_j|u_j - \tilde u_j|$ for the `contra` model with 8 parameters, at the estimates for `fast=false`.
$\tilde{\mathbf{u}}$ is the result of `_refinemodes!`.
PIRLS starts from $\mathbf{u} = \mathbf{0}$, and its tolerances are set to zero, so that it does not stop early.

| iteration | logit | probit | cloglog, `pirls!` | cloglog, no step halving |
|--:|--:|--:|--:|--:|
| 1 | 2.0e-1 | 2.5e-1 | 2.0e-1 | 2.0e-1 |
| 2 | 4.9e-3 | 2.2e-2 | 3.1e-2 | 3.1e-2 |
| 3 | 2.9e-6 | 1.6e-3 | 5.0e-3 | 5.0e-3 |
| 4 | < 1e-11 | 1.1e-4 | 5.0e-3 | 8.1e-4 |
| 5 | | 8.0e-6 | 5.0e-3 | 1.3e-4 |
| 6 | | 5.7e-7 | 5.0e-3 | 2.1e-5 |
| 7 | | 4.0e-8 | 5.0e-3 | 3.4e-6 |

- For the logit link, convergence is quadratic.
- For the probit link, each iteration reduces the error by a factor of about 14.
- For the complementary log-log link, the factor is about 6 without step halving, but `pirls!` makes no progress after the third iteration.

## Why PIRLS can stall

`pirls!` halves a step when the objective increases, but the conditional modes minimize the penalized deviance and not the objective.
The two differ by $\log|\mathbf{M}|$, which depends on $\mathbf{u}$ through the weights.

In the cloglog example, the fourth step reduces the penalized deviance from 2290.430098 to 2290.430046 but increases the objective from 2365.580621 to 2365.580777.
`pirls!` therefore moves back towards the previous iterate, repeatedly, and stays there.
Smaller tolerances do not help.
The objective at the conditional modes is 2365.580779, which is 1.6e-4 more than `pirls!` returns.

`_refinemodes!` avoids this by controlling its steps with the penalized deviance.

## Why the gradient needs accurate modes

The objective is not stationary in $\mathbf{u}$, because of $\log|\mathbf{M}|$.
An error of size $\varepsilon$ in $\tilde{\mathbf{u}}$ hence causes an error of order $\varepsilon$, and not $\varepsilon^2$, in the objective and in its gradient.
In addition, the gradient is derived by differentiating $\mathbf{r}(\tilde{\mathbf{u}}) = \mathbf{0}$, so it assumes that this equation holds.

With the default tolerances of `pirls!` (`pirls_ftol_rel` = 1.5e-8, `pirls_ftol_abs` = 1e-5), the errors in the example are:

| link | $\max_j\lvert u_j - \tilde u_j\rvert$ | objective minus its value at $\tilde{\mathbf{u}}$ |
|---|--:|--:|
| logit | no refinement needed | 0 |
| probit | 8.0e-6 | 1.4e-6 |
| cloglog | 5.0e-3 | −1.6e-4 |

## What `_refinemodes!` does

1. It starts from the result of `pirls!`.
2. It solves $\mathbf{H}\boldsymbol\delta = \mathbf{r}(\mathbf{u})$ by conjugate gradients (`_solveobs!`).
   This takes one iteration for the canonical link.
3. It halves the step while the penalized deviance increases by more than rounding error.
4. It stops when $\boldsymbol\delta^\top\mathbf{H}\boldsymbol\delta$, the predicted decrease of the penalized deviance, is close to rounding error.
   This measures the error in the modes, and not the change in the objective.
5. It updates the working weights and $\mathbf{L}$ once at the end, if the modes have changed.
   During the refinement, $\mathbf{L}$ is only used in the preconditioner, so it does not have to be up to date.

## Why both methods are used

- **Newton's method alone:** far from the solution, $\mathbf{H}$ need not be positive definite, whereas $\mathbf{M}$ always is, up to rounding error.
  PIRLS is the safer way to get close to the solution.
- **PIRLS alone, with smaller tolerances:** this is not enough, because of the stalling described above.
  Even without step halving, each of the linearly converging iterations has to update and factor $\mathbf{M}$, which the Newton steps avoid.

## Consequence for fitted models

The gradient-based optimizers see the objective at the refined modes, which differs slightly from the value after `pirls!` alone.
After the optimization, `fit!` evaluates the usual objective at the estimates and reports that as `fmin`, so that fits by different optimizers can be compared.
