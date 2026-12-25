# BigPINN — working notes

Status: exploratory. Nothing here is a result yet; sections 1–2 are proved,
section 3 is the experiment currently being run.

---

## 1. The equivalence is exact, and it is not the novel part

Setup. Weighted residual vector `R(θ) ∈ R^m` (PDE + BC + data), prior
`θ ~ N(0, σ² I)`, Gaussian residual noise normalised so that `R = ε`,
`ε ~ N(0, I)`. Linearise at the MAP:

```
R(θ) ≈ R(θ*) + J (θ - θ*),      J = ∂R/∂θ |θ*  ∈ R^{m×p}
```

Weight-space posterior:

```
Σ = (JᵀJ + I/σ²)^{-1}
```

Predictive covariance at test points, with `J_t = ∂f/∂θ|θ*`:

```
K_L( x, x' ) = J_t Σ J_tᵀ
```

Function-space view. Under the same linearisation the prior on `R` is
`N(R(θ*), σ² J Jᵀ)`. Condition on `R = 0` and propagate to `f`:

```
K_GP = σ²J_tJ_tᵀ − σ²J_tJᵀ (σ²JJᵀ + I)^{-1} σ²JJ_tᵀ
```

**Claim.** `K_L = K_GP` exactly, for any `J`, `J_t`, `σ`.

*Proof.* Push-through identity `(σ²JᵀJ + I)^{-1} σ²Jᵀ = σ²Jᵀ(σ²JJᵀ + I)^{-1}`
gives

```
σ²J_tJᵀ(σ²JJᵀ+I)^{-1} = J_t (σ²JᵀJ + I)^{-1} σ²Jᵀ
```

hence

```
K_GP = σ²J_tJ_tᵀ − σ²J_t (σ²JᵀJ+I)^{-1} (σ²JᵀJ) J_tᵀ
     = σ²J_t (σ²JᵀJ+I)^{-1} J_tᵀ
     = J_t Σ J_tᵀ = K_L .        ∎
```

`experiments/run_study.py::part_a` checks this numerically.

### Consequences

1. **"Bayesian PINN ⟺ GP with an NTK prior" is a theorem, not a research
   contribution.** It is Bayesian linear regression in the column space of
   the residual Jacobian, dressed in GP notation. Anyone who knows the
   linear-model/GP equivalence will say so in review.

2. **`JΣJᵀ` vs `JJᵀ` is not "Bayesian vs NTK".** The correct GP counterpart
   of the Laplace posterior is the *prior-scaled* NTK, `σ²·JJᵀ`. Comparing
   against raw `JJᵀ` compares a posterior covariance to a prior kernel with
   the wrong prior variance, under a different noise model. The observed
   Frobenius gap (~0.98) and shape correlation (0.29–0.52) are therefore
   mostly *prior scale + posterior anisotropy*, not evidence of a new
   geometric object.

3. The measured shape difference is real but has a mundane explanation:

   ```
   JΣJᵀ = Σ_i λ_i (J v_i)(J v_i)ᵀ        (posterior reweighting of tangent directions)
   JJᵀ  = Σ_i      (J v_i)(J v_i)ᵀ
   ```

   The gap measures *how anisotropically the posterior contracts*, which is
   exactly what a Laplace approximation is for.

---

## 2. Where the real content is

The linearisation is the only non-trivial approximation in the whole
construction. Everything else is linear algebra. So the paper has to be
about **when the linearisation is faithful, and what to do when it is not.**

Three candidate contributions, with honest novelty risk:

| # | Claim | Novelty risk |
|---|-------|--------------|
| C1 | Exact tangent-Gaussian representation of a Bayesian PINN, with operator blocks `K_ff`, `K_fPf`, `K_PfPf` | **Medium** — standard BLR↔GP equivalence, but the operator-block form for PDE constraints is a clean derivation |
| C2 | A scale-free diagnostic `τ` predicting when the tangent process is valid | **Low–medium** — the idea is natural; the *threshold law* would be new |
| C3 | Empirical characterisation of the failure at realistic PINN size, and a correction | **Medium–high** — this is the part a reviewer cannot dismiss |

C3 is the paper. C1 is the setup section. C2 is the tool that makes C3
falsifiable.

### The diagnostic

For `δ ~ N(0, αΣ)`:

```
τ(α) = E ‖ f(θ*+δ) − f(θ*) − Jδ ‖₂  /  E ‖ Jδ ‖₂
```

`τ ≪ 1` ⇒ tangent process valid. `τ ≳ 1` ⇒ invalid, and any downstream
uncertainty statement built on `JΣJᵀ` is not a statement about the Bayesian
PINN. This is scale-free and cheap.

Companion quantity: contraction ratio

```
ρ = mean_i sqrt( (JΣJᵀ)_ii ) / RMS(u_exact)
```

Predicted relationship to test: `τ ≈ g(ρ)` with a sharp knee. If that knee
exists and is architecture-stable, it is a publishable one-number criterion.

---

## 3. Measured results (quick run: 1-16-16-1, 80 collocation points, 1500 steps)

### 3.1 Part A — the equivalence is exact

```
||K_laplace - K_gp(sigma^2 * NTK)|| / ||K_laplace|| = 1.1e-11
||K_laplace - K_rawNTK|| / ||K_rawNTK||             = 1.000
```

Machine precision. The two Bayesian constructions are the same object; the raw
NTK is a *different* object because it carries prior variance 1.

### 3.2 Part B — Euclidean weight-space Laplace diverges from LLA (later resolved by HMC in E018)

> **Post-HMC correction (`E018`, 2026-12-01):** The early reading below compared
> LLA (`J Σ Jᵀ`) against nonlinear Euclidean weight draws `f(θ* + δ)` and called
> LLA "drastically overconfident." Multi-chain HMC (`Q13`) later proved that on
> determined/data-pinned PDEs, **LLA matches true HMC within 1–9%**, while
> Euclidean weight-space Laplace explodes **47–91×** by stepping tangentially
> off the curved symmetry manifold `M_phys`. LLA genuinely fails against HMC
> only on **under-determined** PDEs (`0.68×` std, `2.14σ` shift). See
> `ROADMAP.md`, `THEORY.md`, and `WORKLOG.md §5 E018–E020`.

```
widths  sigma_prior   tau        cov_rel_err   lin_sd/sig   nl_sd/sig
(16,16)    0.1        17.7          396          0.050         0.92
(16,16)    0.5       328.8       134840          0.050        16.8
(32,32)    0.1        30.4         1204          0.050         1.58
(32,32)    0.5       490.3       304174          0.050        25.3
```

`tau >> 1` everywhere at the nominal posterior scale. The tangent model is not
a description of the push-forward.

**The direction of the error is the important part.** The linearised
predictive std is ~5% of the signal, and it stays at ~5% regardless of prior
width, while the true nonlinear push-forward is 18–500× wider. So:

> the tangent process is not conservative — it is drastically **overconfident**.

This overturns the earlier reading of the plot. The `±0.8` bands that made the
uncertainty look "800% of the signal" were the *nonlinear weight samples*, not
the Laplace covariance. The Laplace/`JΣJᵀ` bands are ~2% of the signal. The
earlier critique ("both methods trivially cover everything") was therefore
aimed at the wrong curve.

### 3.3 Part C — clean, monotone validity radius

```
alpha      tau        cov_rel_err
1e-6      0.083          0.051
1e-5      0.263          0.103
1e-4      0.831          0.721
1e-3      2.629          7.10
1e-2      8.307         71.2
1e-1     26.00         695
1.0      75.52        5785
```

The linearisation is valid (`tau < 1`) only for posterior scales about 10^-4 of
the nominal one — i.e. ~1/100 in standard deviation. There is no architecture
tuning that fixes this; it is a property of how broad the posterior is.

### 3.4 Mechanism

Not pathological curvature. Insufficient contraction:

- prior `N(0, sigma^2 I)` with `sigma = 0.5` over `p = 321` weights puts
  `||theta - theta*||` at O(1)–O(10);
- a tanh network perturbed by O(1) is nowhere near its linearisation;
- `J` is small (the MAP is well fit, `max_err ~ 1e-3`), so `J delta` is small;
- the *actual* function change at that parameter displacement is not small.

So the tangent model reports "we are certain" precisely because it only sees
the first-order response, which is small at a well-fit MAP.

Near-Gaussian marginals (skew ~ 0.03–0.08) are consistent with this: the
push-forward is a smooth map with a different effective slope, not a strongly
skewed one.

### 3.5 Part B at full scale — the two regimes are disjoint

`signal RMS = 0.0902`. Fit error is `max|u_pred - u_exact|`.

```
width          sigma_prior   tau       fit error    tau<1 ?   fits?
1-16-16-1        0.01        0.14      2.4e-01      yes       no
1-16-16-1        0.03        1.35      1.5e-02      no        marginal
1-16-16-1        0.10       17.6       2.1e-03      no        yes
1-16-16-1        0.30      149         4.9e-04      no        yes
1-16-16-1        1.00      781         1.5e-04      no        yes
1-32-32-1        0.01        0.21      2.7e-01      yes       no
1-32-32-1        0.03        2.41      2.5e-02      no        marginal
1-32-32-1        0.10       31.0       3.3e-03      no        yes
1-32-32-1        0.30      224         4.1e-04      no        yes
1-32-32-1        1.00     1189         9.6e-05      no        yes
```

**There is no setting that both fits the data and has a valid tangent
representation.**

- `tau < 1` requires `sigma_prior <= 0.01`, where the fit error is 0.24 —
  about 2.7x the signal amplitude. The model does not fit at all; the
  posterior is narrow and wrong.
- A good fit requires `sigma_prior >= 0.1`, where `tau` is 18–31. The
  tangent model is invalid by more than an order of magnitude.
- `tau` *increases* with width at fixed prior (17.6 → 31.0), so widening the
  network does not rescue it.

This is the cleanest statement the project has produced so far:

> For a PINN, the regime where the tangent-Gaussian representation is faithful
> is the regime where the network has not fit the data. The two are separated
> by roughly one decade in prior scale, with no overlap.

Caveat to state explicitly: this sweep holds `sigma_prior` fixed across
widths. That is *not* the NTK parameterisation, where the prior variance is
width-scaled. **Q3 tested this (§3.14): under `σ ∝ 1/√fan-in` the width trend
in `κ` reverses, so the growth here is a prior-scaling effect, but `κ` remains
38–75 and the failure survives. Do not quote this fixed-prior trend as
geometry.**

### 3.6 Part D is confounded — do not report it as calibration evidence

```
sigma_prior  method      cov50  cov80  cov95  width95
0.05         laplace     0.515  0.803  0.941  0.040
0.05         nonlinear   0.825  0.989  1.000  0.082
0.05         raw_ntk     1.000  1.000  1.000  9.26
0.20         laplace     0.517  0.805  0.945  0.040
0.20         nonlinear   1.000  1.000  1.000  1.114
0.20         raw_ntk     1.000  1.000  1.000  10.54
0.50         laplace     0.520  0.806  0.943  0.040
0.50         nonlinear   1.000  1.000  1.000  5.231
0.50         raw_ntk     1.000  1.000  1.000  11.42
```

The Laplace intervals look almost perfectly calibrated — but for the wrong
reason. `width95 = 0.040` in **all three** prior settings, and
`2 x 1.96 x sqrt(sigma_f^2 + sigma_y^2) = 0.040` with `sigma_y = 0.01` implies
`sigma_f ~ 0.004`. The predictive variance is **dominated by the observation
noise**, not by the weight posterior. Any method with `sigma >= sigma_y` would
pass this test.

So the identical coverage across a 10x range of `sigma_prior` is a statement
about the noise model, not about the posterior. **Part D as configured is
uninformative.** It needs `sigma_y << sigma_f` before it can discriminate.

That said, two things in the table are real and consistent with 3.4:

- `nonlinear` width95 grows from 0.08 to 5.2 as the prior widens, tracking
  `nl_sd/sig` from 0.21 to 14.9. The exact push-forward of the Laplace weight
  posterior is catastrophically over-dispersed.
- `raw_ntk` width95 ≈ 10, i.e. ~100x the signal. It is not a usable object.

### 3.7 The scaling law: `tau(alpha) = kappa * sqrt(alpha)`

Measured, `sigma_prior = 0.2`:

```
alpha      tau        ratio to previous decade
1e-6      0.0796
1e-5      0.2518     3.162
1e-4      0.7964     3.163
1e-3      2.519      3.163
1e-2      7.968      3.163
1e-1     25.08       3.148
1.0      74.43       2.968
```

Log-log slope = **0.4967**. Per-decade ratio = **3.162 = sqrt(10)** to four
digits. Deviations appear only at `alpha = 1`, where third-order terms enter.

This is not a coincidence and it is not fitted. It follows from the Taylor
expansion. With `delta ~ N(0, alpha*Sigma)`, `delta = O(sqrt(alpha))`:

```
f(theta*+delta) - f(theta*) = J delta + 1/2 delta^T H_f delta + O(delta^3)
e_lin = || J delta ||            = O(sqrt(alpha))
e_nl  = || 1/2 delta^T H_f delta || = O(alpha)
tau   = e_nl / e_lin             = O(sqrt(alpha))
```

So define the **relative curvature**

```
kappa  :=  lim_{alpha->0} tau(alpha) / sqrt(alpha)
```

which is a property of the trained network alone (it is the ratio of the
projected Hessian of `f` to the Jacobian, in the posterior metric). Then

```
tau(alpha) = kappa * sqrt(alpha),        validity radius  alpha* = kappa^-2.
```

Measured `kappa` (identical to `tau` at `alpha = 1`):

```
width        sigma_prior   kappa      alpha*      fit error
1-16-16-1      0.01         0.14      5.1e+01     2.4e-01
1-16-16-1      0.03         1.35      5.5e-01     1.5e-02
1-16-16-1      0.10        17.6       3.2e-03     2.1e-03
1-16-16-1      0.30       149         4.5e-05     4.9e-04
1-16-16-1      1.00       781         1.6e-06     1.5e-04
1-32-32-1      0.01         0.21      2.2e+01     2.7e-01
1-32-32-1      0.03         2.41      1.7e-01     2.5e-02
1-32-32-1      0.10        31.0       1.0e-03     3.3e-03
1-32-32-1      0.30       224         2.0e-05     4.1e-04
1-32-32-1      1.00      1189         7.1e-07     9.6e-05
```

Read the last three columns together. At a prior where the network fits
(`fit ~ 1e-3`, i.e. 1% of the signal), `kappa ~ 20-30`, so the tangent model
is valid only for `alpha < 1e-3` — the posterior would have to be **~30x
narrower in standard deviation** than the Laplace posterior actually is.

`kappa` is the single scalar that decides whether the whole NTK/GP story
applies to a given trained PINN, and it is computable from one
Hessian-vector product at the MAP.

### 3.8 Part E: the Gaussian posterior violates the PDE

Posterior predictive check on the weighted residual. Under the model
`r(theta) ~ N(0, I)`. Under the linearised model `r(theta) ~ r* + J(theta-theta*)`
with `theta ~ N(theta*, Sigma)`:

```
E[ ||r||^2 ] / m = ||r*||^2/m + tr(J Sigma J^T)/m
                 = ||r*||^2/m + p_eff/m
```

with `p_eff <= rank(J)`. Here `||r*||^2/m = 0.079` and `p_eff/m <= 13/122 ~
0.11`, so the linearised model predicts **`chi2/dof <= 0.19`**. (An earlier
version of this note said the target was 1, then 0.08; both were wrong. The
0.08 is the `alpha -> 0` limit, which omits the `p_eff` term.)

```
alpha      mean chi2/dof   frac with chi2/dof > 10
1e-4          0.079              0.00
1e-3          0.080              0.00
1e-2          0.099              0.00
1e-1          1.46               0.01
1.0           109                0.98
```

At the nominal posterior scale, **98% of draws have a residual 10-100x larger
than the assumed noise**, and the mean is 109 against a predicted <= 0.19 — a
factor of ~570. In absolute terms a typical draw has PDE residual ~0.5 against
`|u''| = 1`: a 50% violation of the governing equation.

No distribution over `theta` that assigns 98% of its mass there can be the
posterior, because the likelihood at those parameters is suppressed by
`exp(-5 m)`. The Gaussian has escaped the support of the likelihood.

Note where the PPC crosses 1: at `alpha ~ 0.1`. That is an independent,
oracle-free estimate of how far the posterior would have to be tempered before
its samples become noise-consistent — and it agrees in order of magnitude with
`alpha* = kappa^-2 ~ 1.7e-4` to `1e-3` from §3.7 (the PPC is a weaker test, so
it crosses later).

The important property: **this check needs no ground truth.** It uses only the
residual, which the PINN already computes. So it is deployable in exactly the
setting (gravitational waves, real data) where no oracle exists.

### 3.9 Part D at low observation noise (`sigma_y = 0.001`)

With `sigma_y << sigma_f` the test finally discriminates:

```
sigma_prior  method      cov50  cov80  cov95  width95
0.05         laplace     0.454  0.740  0.909  0.004
0.05         nonlinear   1.000  1.000  1.000  0.076
0.20         laplace     0.491  0.802  0.929  0.004
0.20         nonlinear   1.000  1.000  1.000  1.141
```

Laplace **under-covers** (0.909-0.929 at the 95% level) — consistent with a
tangent model that is too narrow. Not catastrophic, because the model error is
itself only ~1% of the signal. The exact nonlinear push-forward over-covers
completely, with 95% widths up to 12x the signal.

So: the linearised predictive is approximately usable, the exact push-forward
of the same weight posterior is not, and **neither is the Bayesian posterior.**

### 3.10 What this implies for the paper

The interesting object is **not** the geometry gap `JΣJᵀ ≠ JJᵀ`. It is:

1. the weight-space prior induces a function-space prior far too broad to be
   represented by its own tangent space — quantified by `kappa`;
2. consequently the Gaussian weight posterior places mass on parameters that
   violate the PDE, which the residual PPC exposes directly (§3.8);
3. the linearised predictive covariance hides this by construction, and can
   *appear* approximately calibrated while being the wrong object.

That is a statement about **prior misspecification in function space**. The
obvious fix — specify the prior in function space, FSP-Laplace style — is
tested in §3.13 and does *not* work: a Gaussian function-space prior is a
quadratic form built from first derivatives, and the null directions have
none. The obstruction is structural, not a matter of choosing a better kernel.



---

### 3.11 Second-order push-forward and the sloppy spectrum

Adding the curvature term,

```
f(theta*+delta) = f* + J delta + 1/2 delta^T H_f delta + O(delta^3)
```

and measuring all three (`experiments/second_order.py`), signal RMS = 0.0902:

```
σ_prior  α      τ₁      τ₂      cov_err₁  cov_err₂   sd₁    sd₂   sd_exact
0.05     0.01   0.45    0.004    0.25      0.000      0.00   0.01   0.01
0.05     1.0    4.45    0.450    0.97      0.019      0.05   0.23   0.23
0.20     0.01   7.56    0.262    0.99      0.001      0.00   0.04   0.04
0.20     1.0   68.58   25.457    1.00      0.238      0.05   3.90   3.52
```

`τ₂` grows as `α¹` (decade ratios 10.0, 9.7) against `τ₁ ∝ α^{1/2}`. Hence

```
tau_k(alpha) = kappa_k * alpha^{k/2}
```

each expansion order buys half a power of `alpha`. Second order recovers the
predictive *scale* (`sd₂` within 10% of `sd_exact`) and cuts covariance error
from ~1.00 to 0.24.

**Where the variance lives.** Splitting `delta` into the row space and null
space of `J`:

```
σ_prior  |Δf| row   |Δf| null   |Jδ| row   |Jδ| null
0.05      0.032       0.100       0.024      3e-16
0.20      0.270       1.553       0.024      2e-15
```

86% of the function change comes from directions with **exactly zero**
first-order effect. That is the whole failure, stated in one line.

**Why the data constrain so little.** The residual Jacobian spectrum decays
geometrically at 0.21x per index, reaching `s[20]/s_0 ~ 3e-15`:

```
tolerance        1e-2  1e-3  1e-4  1e-6  1e-8  1e-10
rank (of 321)      6     8     9     11    13     16
participation ratio 3.3-3.8      (init: 1.9, output Jacobian: 1.6)
```

and the count is **independent of width (8/16/32) and of the number of
collocation points (60/120/300)**. So the number of directions the data
constrain is set by the complexity of the field, not by `p` or by `m`. Do not
quote a bare rank (D008); quote the decay rate and the participation ratio,
with the tolerance stated.

**The calibration paradox.** At `sigma_y = 0.001`, 20 datasets:

```
order   cov50  cov80  cov95  width95
1st     0.489  0.800  0.930  0.0042
2nd     1.000  1.000  1.000  1.2906
```

The first-order predictive is well calibrated. The second-order one is the
better approximation to the true push-forward, and it is grossly
over-conservative (width 1.29 against a signal of 0.09). §3.13 shows why the
word "cancellation" is too weak: the first-order covariance is *invariant* to
the null-space part of the prior, which is where the prior is wrong. Its
calibration is immunity, not compensation.

### 3.12 Effective dimension is set by task complexity

The parabola cannot distinguish "the data constrain ~13 directions" from "the
data constrain ~13 directions because the field is simple". Sweeping the
spatial frequency of a unit-source-RMS field,

```
-u'' = sqrt(2) sin(k pi x),    u = sqrt(2) sin(k pi x) / (k pi)^2,
```

gives (`experiments/q7_complexity.py`):

```
k    width  steps  fit/signal   rank@1e-8/params   PR     decay   tau
1     16     2500     0.005        16/321         4.26   0.300   62.4
2     16     2500     0.030        17/321         4.41   0.369   69.4
4     16     2500     0.087        22/321         5.82   0.542   72.9
4     32     4000     0.062        22/1153        6.07   0.550  103.3
8     64     8000     0.105        29/4353        8.74   0.731  167.5
16    64     8000     0.336        48/4353       12.43   0.861  180.0
```

Two statements survive:

1. **Complexity controls dimension.** Rank 16 → 48 and PR 4.3 → 12.4 as
   `k` goes 1 → 16. "Order ten" is a property of the field, not of PINNs.
2. **Parameter count does not.** At fixed `k = 4`, rank is 22 at both width 16
   (321 parameters) and width 32 (1153 parameters).

Caveat: `k = 8` and `k = 16` are not fully fit (10% and 34% of signal), so 48
is a lower bound. Do not quote the large-`k` numbers as asymptotic.

### 3.13 No Gaussian function-space prior can reach the null space

Q1 located the failure in `null(J_res)`, so the natural fix is a prior that
penalises *function-space* roughness. It fails, for a structural reason.

The linearised PDE determines `δu` from `δu''` and the boundary values. Hence
`rowspace(J_u) ⊆ rowspace(J_res)`, and every first-order function observable
vanishes on `null(J_res)`. Measured fraction of a Sobolev penalty's energy
inside the null space (`experiments/q8_function_prior.py`):

```
field   rank(J_res)   ||D P_null||^2 / ||D||^2
u           13              1.7e-22
u'          13              1.7e-19
u''         13              1.6e-16
```

A Gaussian prior has precision `D^T D`, so it is exactly zero there. Adding an
H^1 penalty `lambda ||u'||^2` therefore changes nothing:

```
lambda    fit        PPC chi2/dof   tr(Sigma)
0        7.6e-04       108.9        12.5742
1        6.9e-04       109.4        12.5738
10       7.3e-03       118.5        12.5720
100      4.9e-02       184.6        12.5697
1000     1.1e-01       334.7        12.5654
```

The trace of the posterior covariance moves by one part in 1400 across four
decades of `lambda`; the PPC gets *worse* because large `lambda` damages the
fit.

**Positive control.** An *oracle* prior that penalises `null(J_res)` directly
(computed at the MAP, so not a usable prior) does move everything:

```
lambda   sd/baseline   PPC chi2/dof   null_share
0          1.000         108.9          0.99
10         0.326           5.34         0.53
100        0.147           3.88         0.013
1000       0.102           3.41         0.00
```

So the null space is indeed where the mass is. The oracle does not reach
`chi2/dof = 1` because a Gaussian *posterior* still has nonlinear residuals
at `alpha = 1`: it fixes the prior, not the push-forward.

**The sharpest consequence.** Calibration under the oracle prior
(`sigma_y = 0.001`, 12 datasets):

```
lambda   order   cov50  cov80  cov95   width95
0        1st     0.514  0.813  0.939   0.0042
0        2nd     1.000  1.000  1.000   1.2827
100      1st     0.516  0.813  0.937   0.0042
100      2nd     0.992  1.000  1.000   0.1312
```

The first-order width and coverage are **unchanged** when the null-space prior
is switched on. The tangent covariance is mathematically blind to
`null(J_res)`. Its apparent calibration is therefore not cancellation against
over-dispersion; it is *immunity* to the prior's main defect. The second-order
width, which does see the null space, shrinks 10× and remains over-conservative
(0.13 against a signal of 0.09).

### 3.14 Robustness: seeds, optimisers, prior scaling, architecture, dimension

Four checks were run to test whether §3.5–3.13 are one-configuration artefacts.
Full records are in `q2_seeds.json`, `q3_ntk_scaling.json`, `q4_fourier.json`
and `q11_2d.json`; the numbers below are all in `verify_worklog.py`.

**Seeds and optimisers (Q2).** Five seeds × {Adam 2500, L-BFGS 1000} at the
nominal config.

| optimiser | `κ` median [min, max] | exponent | `α*` | rank | PR | cov2 | PPC |
|---|---|---|---|---|---|---|---|
| Adam | 64.86 [56.94, 76.40] | 0.489–0.493 | 1.7–3.1e-4 | 13–14 | 3.2–3.8 | 0.05–0.16 | 84–119 |
| L-BFGS | 55.04 [54.22, 67.73] | 0.503–0.515 | 2.2–3.4e-4 | 11 | 3.44 | 0.07–0.15 | 58–74 |

`κ` spans only 1.41× over all ten runs. The bare rank is optimiser-dependent
(11 vs 13–14) while PR is not, confirming that the decay/PR description is the
robust object.

**NTK parameterisation (Q3).** With a fixed prior `κ` grows 74.6 → 103 → 171
with width. With `σ_prior ∝ 1/√fan-in`, it *falls* 74.6 → 41.5 → 38.2 and
`α*` grows 1.8e-4 → 6.9e-4. The width trend was prior scaling. The failure
does not disappear: `κ` stays 38–75 and `α*` stays below `7e-4`.

**Fourier architecture (Q4).** Fixed random features `[sin(2πBx),cos(2πBx)]`
followed by the same tanh MLP. `κ` is 68.8–91.6, null share 0.95–0.98, and
second-order covariance error 0.22–0.34 — the mechanism is unchanged. But rank
rises 13 → 37–74, PR 3.8 → 6.1–10.8, and the PPC rises from 116 to
`3.7e4`–`1.5e6`. Effective dimension and PPC magnitude are architecture-
sensitive; the mechanism is not. At fixed weight `σ` the function-space prior
scale differs, so the PPC comparison is qualitative.

**Two dimensions (Q11).** `-Δu = √2 sin(kπx) sin(kπy)` on `[0,1]²`, tanh 16×16,
24×24 interior + 48/edge, Adam 3000 + L-BFGS 3000.

| `k` | fit/sig | rank/params | PR | `κ` | `α*` | null share | cov2 | PPC |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.038 | 69/337 | 5.59 | 384.2 | 6.8e-6 | 0.88 | 0.04 | 933 |
| 2 | 0.132 | 99/337 | 8.63 | 350.5 | 8.1e-6 | 0.81 | 0.10 | 1176 |
| 4 | 1.632 | 187/337 | 16.28 | 343.0 | 8.5e-6 | 0.54 | 0.11 | 2152 |

The null space, the zero first-order null response (`< 1e-7`), and the
second-order covariance repair all survive. The tangent failure is *stronger*
in 2D (`κ` ~350 vs 55–76 in 1D). Rank grows with `k`, but the collocation sweep
(rows 448/592/768 → rank 91/108/99) is confounded by fit quality and does not
show clean row-count scaling. `k=4` is underfit and is not an asymptotic point.

**What survives, what does not.**

- Survives: the `√α` law and its exponent; `κ ≫ 1` at good fit; the null-space
  mechanism; second-order covariance repair; the impossibility result for
  first-order Gaussian priors.
- Does not survive as stated: "`κ` grows with width" (prior scaling), and
  "the effective dimension is ~13" (architecture-dependent count).

### 3.15 A valid prior can reach the null space, but only partially (Q9)

The Q8 result is an impossibility statement about a *class* of priors: any
prior whose precision is a first-order function-space operator `DᵀD` has zero
energy in `null(J_res)`. It is not a statement that no prior can work. Q9
constructs one that does, and measures its cost.

**Construction (INSP).** At `θ₀`, take the weighted physics-only residual
`r = [PDE; BC]` — observations are excluded — and its Jacobian `J₀`. Let `P₀`
be the orthogonal projector onto `null(J₀)`. The prior precision is

```
Π_prior = (1/σ_p²)(I + λ P₀),     λ ≥ 0.
```

`P₀` uses `θ₀`, the collocation points and the PDE, but not `y_obs` or the
fitted solution. The prior is proper (the `I` term), normalisable, and
tractable: one SVD of a `(n_int+2n_bc) × p` matrix. The MAP null is measured
against it rather than assumed: `tr(P₀ P_null)/dim null = 0.974` (1D, 5 seeds)
and `0.897` (2D, 2 seeds). The prior variance along a null direction is
`σ_p²/(1+λ)`, so it is non-degenerate there but deliberately smaller than the
isotropic value.

**Prior-only diagnostic.** First-order function-space priors have *negative*
machine-zero energy in the null space: `tr(P_null DᵀD)/tr(DᵀD) = −1.3e-17`
for `u` and `−1.2e-16` for `u'`. INSP has `tr(P_null Π)/tr(Π)` slightly above
the uniform value (1.01 vs 1.00), because the null space is 96% of the
parameter space in 1D; the meaningful object is the *precision* added along
null directions, `λ`, not the trace fraction.

**Posterior.** Five seeds, 1D, `n_int=120`, MLP (16,16), Adam 2500:

| method | fit max | PPC | `κ` | `α*` | null share | posterior null/row |
|---|---|---|---|---|---|---|
| base | 6.40e-4 | 108.9 | 61.7 | 2.70e-4 | 0.988 | 1.94 |
| `u` prior | 8.56e-4 | 108.9 | 62.0 | 2.67e-4 | 0.988 | 1.94 |
| H¹ prior | 5.13e-4 | 109.0 | 62.1 | 2.67e-4 | 0.988 | 1.94 |
| oracle | 5.86e-4 | 13.6 | 20.9 | 2.34e-3 | 0.902 | 0.65 |
| INSP λ=1 | 7.17e-4 | 36.0 | 34.4 | 8.65e-4 | 0.982 | 1.63 |
| INSP λ=3 | 9.21e-4 | 13.2 | 20.1 | 2.50e-3 | 0.973 | 1.23 |
| INSP λ=10 | 1.63e-3 | 4.45 | 10.6 | 9.27e-3 | 0.959 | 0.82 |
| Student-t λ=3 | 8.70e-4 | 15.8 | 22.2 | 2.21e-3 | 0.975 | 1.28 |
| G2 λ=10 | 6.33e-4 | 72.7 | 57.0 | 3.17e-4 | 0.991 | 0.76 |
| random basis | 1.02e-3 | 8.32 | 17.4 | 3.37e-3 | 0.982 | 1.82 |
| isotropic 0.12 | 1.37e-3 | 14.1 | 22.3 | 2.06e-3 | 0.984 | 1.89 |

The two function-space priors are numerically indistinguishable from base.
INSP λ=3 matches the oracle on PPC, `κ`, `α*` and total posterior variance at a
1.44× fit cost. G2, an inverse second-order curvature prior, has the same total
posterior variance as INSP but leaves the PPC at 72.7: alignment with the
actual residual null space matters, not just second-order curvature. The
random-basis and isotropic controls do reduce the PPC, but by over-shrinking
the row space; their posterior row variance is 5.45e-3 / 7.63e-3 versus 8.64e-3
for INSP, and their first-order 95% coverage falls to 0.919 / 0.931 versus
0.935.

**Predictive calibration.** Six synthetic datasets with 20 observations each,
`σ_y=0.001`, 150 draws:

| method | 1st cov95 | 1st width95 | 1st NLL | exact cov95 | exact width95 | exact NLL |
|---|---|---|---|---|---|---|
| base | 0.935 | 0.0042 | −5.439 | 1.000 | 1.1345 | −0.306 |
| `u` prior | 0.935 | 0.0042 | −5.440 | 1.000 | 1.1346 | −0.306 |
| H¹ prior | 0.939 | 0.0042 | −5.447 | 1.000 | 1.1344 | −0.306 |
| oracle | 0.943 | 0.0042 | −5.427 | 1.000 | 0.3789 | −1.414 |
| INSP λ=3 | 0.935 | 0.0042 | −5.420 | 1.000 | 0.3890 | −1.384 |
| INSP λ=10 | 0.927 | 0.0042 | −5.399 | 1.000 | 0.2047 | −2.031 |
| random | 0.919 | 0.0042 | −5.397 | 1.000 | 0.3393 | −1.522 |
| isotropic 0.12 | 0.931 | 0.0042 | −5.414 | 1.000 | 0.4402 | −1.252 |

The first-order predictive is *invariant* to the prior at four decimal places.
That is the strongest form of the Q10 point: the tangent covariance is blind
to the null-space defect, so it lands near the frequentist truth by omission,
not by cancellation. The exact nonlinear predictive is over-dispersed for
every prior (coverage 1.00), but INSP λ=3 brings its width from 1.13 to 0.389
and its NLL from −0.306 to −1.384, essentially matching the oracle. It does
not remove the over-dispersion: 0.389 is still ~93× the first-order width.

**2D confirmation.** Two seeds, Q11 Poisson (`n_int=20`, `n_bc=40`,
Adam 2000 + L-BFGS 1200):

| method | fit/sig | PPC | `κ` | `α*` |
|---|---|---|---|---|
| base | 0.039 | 1131 | 344.1 | 8.49e-6 |
| INSP λ=1 | 0.040 | 457 | 222.4 | 2.04e-5 |
| INSP λ=3 | 0.062 | 236 | 160.1 | 3.91e-5 |
| INSP λ=10 | 0.077 | 124 | 106.1 | 9.11e-5 |
| oracle | 0.035 | 306 | 166.4 | 3.63e-5 |

The mechanism survives. The 2D proxy is less exact (overlap 0.897 vs 0.975),
and λ=1 is the efficient setting: it is fit-neutral (0.040 vs 0.039) and
already gives 2.4× the validity radius.

**Interpretation.** [inferred] The obstruction is not "Gaussian priors are too
weak". It is that a first-order function-space prior has no precision on
`null(J_res)` at all. A weight-space prior does; when built from the
data-independent init-null projector, it recovers the oracle's improvement in
`κ`, `α*` and predictive width. The repair is partial: it costs fit accuracy,
the exact predictive remains over-dispersed, and the random/iso controls show
that some of the gain is generic shrinkage. Non-Gaussianity is not the active
ingredient — a Gaussian INSP is slightly better than the Student-t variant.
The honest one-line result is: *a valid prior can act on the null space, but
it is a regulariser with a fit cost, not a free fix.*

### 3.16 The scaling law: `κ ∝ σ^1.86`, and `α* = κ⁻²` is an average (Q6)

The earlier scaling evidence mixed configurations: prior scale, width,
collocation count, optimiser and dimension often moved together. Q6 fixes that
with 145 runs in five strata and fits the law separately in each. The matched
stratum varies **only** `σ_prior` (1D, MLP 16×16, `n_int=120`, Adam 2500,
`σ_prior ∈ {0.05,0.1,0.2,0.4,0.8}`, five seeds).

**Matched design (Q6-B).**

```
log κ = 7.100 + 1.864 log σ_prior,   R² = 0.996,   VIF = 1.00
        (0.054)   (0.026)
```

95% CI `[1.810, 1.917]`. Exactly 2 is rejected (`p = 2.5e-5`). The seed-mean
fit is 1.863 ± 0.111. Residual skew 0.15, excess kurtosis −0.96,
Durbin–Watson 1.33; the largest Cook's distance is 0.23 against `4/n = 0.16`,
and deleting that run moves the exponent by 0.013.

**Controls (Q6-A/C).**

| Model | `γ_σ` (95% CI) | R² | main diagnostics |
|---|---|---|---|
| `σ` only | 1.916 (1.743, 2.089) | 0.862 | cell structure left in residuals |
| `+ n_p, N_int` | 1.916 (1.869, 1.963) | 0.991 | VIF 1.00 |
| `+ E_fit` | 1.914 (1.753, 2.075) | 0.991 | VIF 12.1/12.3, `r(σ,fit) = −0.95` |
| seed means, `+ E_fit` | 1.847 (1.618, 2.076) | 0.998 | VIF 26.6 |

`β(n_p) = 0.414 ± 0.015`: parameter count raises `κ` sub-linearly at fixed
prior scale. `β(N_int) = 0.009 ± 0.023`: collocation density has no detectable
effect over 60–240 points. Most importantly, `β(E_fit) = −0.001 ± 0.055`
(95% CI `[−0.111, 0.108]`, `p = 0.98`). The raw association between good fits
and large `κ` is **mediated by prior scale**: broader priors both fit better
and inflate `κ`, so fit quality adds nothing once `σ_prior` is in the model.
Seed-mean (`−0.046 ± 0.076`) and optimiser-pooled (`−0.116 ± 0.124`) fits agree.
Adam gives 1.933 ± 0.037, L-BFGS 2.025 ± 0.037; 2D gives 1.886 ± 0.050.

Residual diagnostics for the full factorial model: skew 0.12, excess kurtosis
−0.59, `max|standardised| = 2.16`, Durbin–Watson 0.90, Cook's maximum 0.105
with 5 of 81 runs above `4/n`, and a maximum leave-one-out movement in `γ_σ` of
0.035. The coefficient is not carried by any single run.

**Validity radius (Q6-D).** `α*` is measured independently as the crossing
`τ(α)=1` on a 15-point log grid. Across 145 runs,
`α*_meas / κ⁻²` has mean 0.992, median 1.025, SD 0.277, range 0.366–1.775;
17% of runs are within ±10% and 51% within ±20%. The slope of `log α*` on
`log κ` is `−2.143 ± 0.016` (95% CI `[−2.174, −2.112]`), so `−2` is rejected.
Yet the local slope of `τ(α)` at the crossing is `0.5001 ± 0.0008`: the
deviation is not a different local exponent but the curvature that separates a
four-point secant fit of `κ` from the extrapolation to `τ=1`. Stratum means:
matched 0.927, factorial 0.975, optimiser 1.047, parameterisation 1.163,
2D 0.911.

**Width-based inference is not a substitute.** Using the width trend as if it
measured `γ_σ` (fixed slope 0.652, NTK slope −0.613) gives 2.53 ± 0.20
(CI `[2.13, 2.93]`), inconsistent with the matched 1.86. Width changes the
function-space prior and the fit at the same time, so this route does not
isolate `σ_prior`. This is the concrete reason for fitting the law separately
per controlled configuration.

**The validity radius inherits the law.** In the matched design `σ_prior` is
the only thing that moves, so `log α*` on `log σ_prior` is a direct
measurement independent of `κ`: `−4.05 ± 0.04` over 25 runs. Composing
`α* ≈ κ⁻²` with `κ ∝ σ^1.86` predicts `−4.04`; the factorial `σ`-only fit
gives `−4.12`. Doubling the prior scale shrinks the validity region by
`2^4 ≈ 16×`. That is the operational form of the result: the tangent model is
valid on a shell that contracts quartically in the prior scale.

**Interpretation.** [inferred] The law is real, survives controls, and is
slightly sub-quadratic. The honest statement is `κ ∝ σ^1.9`, with the
quadratic value outside the matched confidence interval, and `α* = κ⁻²` as a
scaling approximation carrying a factor-2–3 per-run error band. Collocation
density is irrelevant in the tested range; parameter count matters weakly.
The fit-quality association in C4 is a confound, not a mechanism.

## 4. Framing that survives review

The kill criterion that mattered was #2, and it fired. The nonlinear and
linearised predictive distributions do **not** agree; they differ by 18–500x
in scale at a prior where the network fits. So the paper is not a "we combined
three things" paper and it is not a "better calibrated posteriors" paper.

The claim that the experiments actually support:

> **Revised post-HMC framing (see `ROADMAP.md` & `THEORY.md`):**
> In a Bayesian PINN, `M_phys = {θ : R(θ) ≈ 0}` is a curved, high-codimension
> manifold tangent to `null(J_res)`. True HMC curves along `M_phys` (`PPC ≈ 0.1`),
> so **LLA matches HMC within 1–9%** on determined/data-pinned PDEs (Poisson,
> partial-BC Poisson, nonlinear Burgers) while Euclidean weight-space Laplace
> explodes **47–91×** (`128–2,269×` for indefinite exact Hessian), obeying
> `tau(alpha) = kappa*sqrt(alpha)` with `kappa ∝ sigma_prior^1.86` (Theorem 2).
> First-order Gaussian function-space priors vanish on `null(J_res)` (`10^-22`–`10^-16`,
> Theorem 1). On genuinely **under-determined** PDEs, LLA fails against HMC
> (`0.68×` std, `2.14σ` shift), where manifold retraction (`MC` / Homotopy-MC)
> recovers the curved solution manifold. At `P = 508,814` on 3D Navier–Stokes,
> Diagonal GGN (`38.2×`) and KFAC (`1.97×`) fail even under linearization,
> whereas Exact / Nyström Dual-SVD LLA scales cleanly on CPU.

Supporting evidence, all measured:

| Claim | Evidence |
|---|---|
| Laplace ≡ GP with `sigma^2`-scaled NTK | relative error `1.1e-11` (§3.1) |
| `tau = kappa * sqrt(alpha)` | slope 0.4967; per-decade ratio 3.162 = `sqrt(10)` (§3.7) |
| `kappa` is large where the fit is good | `kappa` 17–31 at fit ~1e-3; `kappa < 1` only at fit = 2.7x signal (§3.5) |
| each order buys half a power of `alpha` | `tau1 ∝ alpha^0.497`, `tau2 ∝ alpha^1.0` (§3.11) |
| the Gaussian posterior violates the PDE | 98% of draws at `chi2/dof > 10` vs predicted ≤0.19 (§3.8) |
| second order fixes covariance, not the PPC | cov error 1.00 → 0.24; same draws (§3.11) |
| the posterior is sloppy | spectrum decays 0.21/index; PR 3.3–3.8; ~13 of 321 at 1e-8, stable across width and `n_int` (§3.11) |
| effective dimension is complexity-controlled | rank 16→48, PR 4.3→12.4 for `k`=1→16; flat in width at fixed `k` (§3.12) |
| first-order function operators vanish on the null space | energy `1.7e-22` / `1.7e-19` / `1.6e-16` for `u`/`u'`/`u''` (§3.13) |
| a Gaussian function-space prior cannot fix the PPC | H¹ prior λ≤1000 leaves PPC at 109–335; `tr(Σ)` moves 1 part in 1400 (§3.13) |
| the null space is where the mass is | oracle null prior: PPC 109→3.4, 2nd-order width 1.28→0.13 (§3.13) |
| the first-order covariance is blind to the null space | width 0.0042 and cov95 0.939 unchanged by the oracle prior (§3.13) |
| a valid prior can partially repair the null space | INSP λ=3 vs oracle: PPC 13.2 vs 13.6, `kappa` 20.1 vs 20.9, fit cost 1.44× (§3.15) |
| the repair survives in 2D | `kappa` 344 → 160, `alpha*` 8.49e-6 → 3.91e-5, fit 1.59× (§3.15) |
| `kappa ∝ sigma_prior^1.86`, not `sigma^2` | matched 145-run design: `gamma=1.864±0.026`, 2 rejected at `p=2.5e-5` (§3.16) |
| fit quality is not an independent driver | `beta(E_fit) = -0.001±0.055` after controlling `sigma_prior` (§3.16) |
| `alpha* = kappa^-2` is approximate | ratio 0.992 but SD 0.277, 17% within ±10%, slope −2.14 (§3.16) |


What is **not** supported and must be cut from any draft:

- "the GP residual captures non-Gaussian glitches" — a GP is still Gaussian at
  the process level;
- "better calibrated than DINGO" — nothing here is calibrated *better* than
  anything; the linearised intervals are mildly under-covering;
- "the NTK inherits the physics" — false as stated; the operator acts on the
  tangent features instead;
- any gravitational-wave claim whatsoever. That is still a 1D Poisson problem.

Remaining kill criteria:
1. ~~`kappa` must be stable across seeds and optimisers~~ — **tested (Q2):
   survives, 1.41× spread.**
2. ~~The `sqrt(alpha)` law must hold under NTK parameterisation~~ — **tested
   (Q3): the exponent survives (0.491–0.510), and the width *trend* reverses,
   so quote the NTK result, not the fixed-prior trend.**
3. ~~The paper is currently "diagnose + rule out the obvious fix".~~ **Answered,
   partially (Q9).** A valid data-independent prior (INSP) reaches
   `null(J_res)` and recovers the oracle in `kappa`, `alpha*` and predictive
   width, at a 1.4–1.6× fit cost; the repair is partial, so the paper remains
   "diagnose, localise, partially repair", not a free-fix methods paper.
4. ~~The result may be architecture- or dimension-specific~~ — **tested (Q4,
   Q11): both survive. Effective dimension and PPC magnitude are
   architecture-sensitive (§3.14), so the *count* cannot be quoted as a
   universal constant.**


---

## 5. Reviewer objections to pre-empt

| Objection | Answer required |
|---|---|
| "This is BLR↔GP equivalence." | Yes — cite it as a lemma; the contribution is the validity threshold, not the equivalence. |
| "Wang et al. already did PINN NTKs." | Theirs is training dynamics; ours is posterior geometry and its breakdown. |
| "FSP-Laplace / LUNO already map weight Gaussians to function-space GPs." | Ours adds the PDE-operator blocks and the finite-width validity characterisation. Must cite explicitly and differentiate in one paragraph. |
| "Laplace is known to fail when the posterior is broad." | True in general BNNs. The PINN-specific content is *how broad* PINN posteriors are as a function of `n_data/n_params/σ_prior`, and that this is the normal regime, not an edge case. |
| "Your coverage experiment is trivial." | Don't run it as the headline. Run it as a function of contraction. |

---

## 6. Writing checklist

**Theory**
- [ ] State the linearisation assumptions explicitly (Gaussian prior, Gaussian
      residual noise, MAP centring, GGN vs full Hessian).
- [ ] Lemma 1: exact `K_L = K_GP` with proof (one line, push-through).
- [ ] Lemma 2: operator blocks `K_f,Pf = JΣ(PJ)ᵀ`, `K_Pf,Pf = (PJ)Σ(PJ)ᵀ`.
- [ ] Define `τ` and `ρ`; state the hypothesised relation as a conjecture,
      not a theorem, until measured across ≥3 architectures.
- [ ] Be explicit that the GGN is not the Hessian and say what that costs.

**Experiments**
- [ ] `τ(α)` sweep on ≥2 widths and ≥4 prior scales.
- [ ] Contraction sweep: `ρ` vs `τ`, look for the knee.
- [ ] Calibration *as a function of* `ρ`, not as a headline number.
- [ ] One misspecified setting (wrong source term or low capacity), where a
      sharp posterior makes coverage informative.
- [ ] One nonlinear-correction baseline. Without it this is a critique paper.
- [ ] Report compute; keep the whole study runnable on CPU.

**Writing**
- [ ] Never write "the NTK inherits the physics." Write "the physics operator
      acts on the tangent features, inducing the blocks in Lemma 2."
- [ ] Never compare `JΣJᵀ` to raw `JJᵀ` without stating the prior scaling.
- [ ] Never report coverage without interval width and NLL alongside.
- [ ] Drop glitch robustness as a theoretical claim; a GP residual is still
      Gaussian at the process level. It can be an application note at most.

**Hygiene**
- [ ] Fixed seeds, saved JSON, script committed alongside every figure.
- [ ] State the 1D Poisson toy is a *validity study*, not a GW result.
