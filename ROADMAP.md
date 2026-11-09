# ROADMAP — the argument, and what is still unearned

Status: 2026-11-09. Two PDEs (1D/2D Poisson), two architectures (tanh and
Fourier-feature MLPs), 5 seeds, 2 optimisers, fixed and NTK prior scaling.
Every number below is from `experiments/results/*.json` and is checked by
`experiments/verify_worklog.py` (140 checks).

---

## The argument in six steps

1. **The tangent approximation is invalid exactly where the model is useful.**
   `τ(α) = κ√α` with measured exponent 0.490–0.515 across every configuration;
   `α* = κ⁻²`. `κ` is 17–31 at a fit error of ~1e-3, and `< 1` only where the
   fit error is 2.7× the signal. The two regimes are disjoint. Q2 (5 seeds ×
   2 optimisers) gives `κ` 54–76, a 1.41× spread; Q11 (2D) gives 343–384. The
   failure is not one seed, one optimiser, one prior scaling, one architecture,
   or one dimension.

2. **The reason is the geometry of the residual Jacobian.**
   Its spectrum decays geometrically (0.12–0.88× per index, depending on
   architecture and dimension) with participation ratio 3.2–16.3, so only
   11–200 of 337 directions are constrained above 1e-8. The decay and PR are
   stable across width (8/16/32, and 16/32/64 under both prior scalings) and
   collocation count (60/120/300 in 1D); the bare rank is not (it is
   tolerance- and optimiser-dependent).

3. **The unconstrained directions are invisible at first order but not at
   second.**
   Splitting `δ` into `row(J_res)` and `null(J_res)`: 97% of the squared
   function change (85% of the norm) comes from the null space, where
   `‖Jδ‖ = 2e-15`. So the tangent process assigns zero variance to the
   directions that carry most of the function change. The 2D result is the
   same: null share 0.81–0.88 and first-order null response `< 10⁻⁷`.

4. **Second order repairs the covariance, not the posterior.**
   Including `½δᵀH_fδ` cuts covariance error 1.00 → 0.04–0.34 across every
   configuration tested (1D tanh, 1D Fourier, 2D) and recovers the predictive
   scale. But the PPC is unchanged, because both expansions use the same
   weight draws. The failure is in the prior.

5. **A conventional Gaussian function-space prior cannot repair it.**
   Because the linearised PDE determines `δu` from `δu''` and the boundary
   values, `rowspace(J_u) ⊆ rowspace(J_res)`. Every first-order
   function-space operator therefore has (numerically) zero energy in
   `null(J_res)`: `1.7e-22` for `u`, `1.7e-19` for `u'`, `1.6e-16` for `u''`.
   An H¹ prior leaves the PPC at 109–335 and `tr(Σ)` unchanged to 4 digits.
   A Gaussian prior is a quadratic form; it can only act through first
   derivatives, and in the null directions there are none.

6. **The obstruction is real, and effective dimension is complexity-controlled.**
   An *oracle* prior on `null(J_res)` moves the PPC from 109 to 3.4 and the
   second-order width from 1.28 to 0.13 — so that is where the mass is. It is
   not a valid prior (it uses the MAP). Meanwhile the effective dimension is
   not a universal ~13: in 1D it grows 16 → 48 and PR 4.3 → 12.4 as the field's
   spatial frequency goes 1 → 16, flat in width at fixed complexity; in 2D it
   grows rank 69 → 99 for `k`=1 → 2. It is also architecture-sensitive
   (Fourier rank 37–74), so the count is representation-dependent while the
   mechanism is not.

The paper is therefore **"diagnose, localise, and rule out the obvious
fix"** — not "we combined PINN + GP + NTK", and not yet a methods paper.

---

## Consolidated findings table

| Finding | Evidence | Remaining question |
|---|---|---|
| **Tangent approximation validity.** The first-order tangent Gaussian is invalid whenever the PINN fits the PDE; the validity radius is a property of the trained network. | `τ(α)=κ√α`, log-log slope **0.490–0.515** across all runs; `κ` 0.14–1189 over 10 configs; `κ` 17–31 at fit ~1e-3, `<1` only at fit = 2.7× signal. Q2: `κ` **54–76** over 5 seeds × 2 optimisers (1.41× spread). Q3: `κ` **38–75** under NTK scaling. Q4: `κ` **69–92** for Fourier features. Q11: `κ` **343–384** in 2D. Source: `study_results.json` `part_b/c`; `q2_seeds.json`; `q3_ntk_scaling.json`; `q4_fourier.json`; `q11_2d.json`. | Does `κ` have a scaling law in `σ_prior`, `n_data`, `n_params`? **(Q6)** |
| **Jacobian geometry.** The residual Jacobian is sloppy, with a geometrically decaying spectrum and a large numerical null space. | decay **0.12–0.88×/index** depending on architecture/dimension; participation ratio **3.2–16.3**; **11–200 of 337** directions above 1e-8; `s[20]/s0 ≈ 3e-15` (1D tanh); stable across width 8/16/32 (and 16/32/64 under both prior scalings) and `n_int` 60/120/300. Source: `diag_rank.json`, `second_order_results.json` `rank`, `q2`–`q11`. | Does the geometry persist for a genuinely high-frequency 2D field once capacity is adequate? |
| **Second-order propagation.** The curvature term fixes the covariance and the predictive scale, but not the PPC. | `τ₂ ∝ α¹` (decade ratios **10.0, 9.7**); covariance error **1.00 → 0.04–0.34** across 1D tanh, 1D Fourier and 2D; `sd₂` **3.90×** signal vs exact **3.52×**; PPC unchanged because both orders share the same draws. Source: `second_order_results.json`, `q2`–`q11`. | Is the covariance repair enough for a downstream inference task, or does the PPC failure dominate? |
| **Null-space problem.** The prior, not the expansion order, is the defect; and a Gaussian function-space prior cannot reach it. | null-space share **0.971** of squared function change (1D), **0.81–0.88** (2D), **0.95–0.98** (Fourier); prior energy in `null(J_res)` **1.7e-22 / 1.7e-19 / 1.6e-16** for `u/u'/u''`; H¹ prior λ≤1000 leaves PPC at **109–335**; oracle null prior PPC **109 → 3.4**, 2nd-order width **1.28 → 0.13**; 1st-order width invariant at **0.0042**. Source: `q8_function_prior.json`. | Can a **valid** (non-oracle, non-Gaussian) prior address it — e.g. a prior on the second-order function response, or a last-layer-linear Bayesian model? **(Q9)** |
| **Effective dimension.** The number of constrained directions is set by field complexity, not by parameter count, but the count is architecture-sensitive. | 1D tanh: rank **16 → 17 → 22 → 29 → 48** and PR **4.26 → 4.41 → 5.82 → 8.74 → 12.43** as `k = 1,2,4,8,16`; at fixed `k=4`, rank **22** at width 16 and 32. 2D: rank **69 → 99** for `k`=1→2, and 91/108/99 over collocation rows 448/592/768. Fourier: rank **37–74**, PR **6.1–10.8**. Source: `q7_complexity.json`, `q7_w32.json`, `q7_w64.json`, `q11_2d.json`, `q4_fourier.json`. | Why is the count representation-dependent, and does it saturate once the field is fully resolved? |

---

## What each row would need to fall

| Row | Falsifier | Cheapest test |
|---|---|---|
| Tangent validity | `κ` varies by >10× across seeds/optimisers at fixed config | **tested (Q2): survives, 1.41× spread** |
| Jacobian geometry | spectrum has a cliff, or PR tracks width | **tested: no cliff at width 8/16/32; PR flat; survives Q4/Q11** |
| Second order | covariance error reduction disappears for a second architecture | **tested (Q4, Q11): survives, 1.00 → 0.04–0.34** |
| Null-space problem | a non-oracle Gaussian prior moves the PPC below 10 | ruled out by C18 for first-order operators; **Q11 confirms in 2D**; test a second-order operator next |
| Effective dimension | rank is flat in `k` once fit quality is controlled | Q7 with wider nets and more steps at `k=8,16`; Q11 `k=4` at adequate capacity |

---

## Priority order

1. **Q9** — the only constructive route left. Either find a non-Gaussian prior
   that reaches `null(J_res)`, or state the obstruction as the paper's result.
   This is now the gating item.
2. **Q6** — the `κ(σ_prior, n_data, n_params)` scaling law. This is the
   analytical core if it exists. Q2/Q3 fix the two obvious confounds first.
3. **Resolve Q7/Q11 high-complexity points** — wider nets and more steps at
   `k=8,16` (1D) and `k=4` (2D), so the complexity trend has a measured
   asymptote rather than a capacity-limited lower bound.
4. **Q5** — the operator blocks `K_f,Pf`, `K_Pf,Pf` are derived but never
   measured. If the paper keeps them, they need one figure.
5. **Stretch generalisation** — one nonlinear PDE (Burgers or Allen–Cahn) and
   one higher-dimensional problem. The current evidence covers only linear
   Poisson in 1D and 2D.

## What the paper can and cannot claim today

**Can claim:** the tangent-Gaussian representation of a Bayesian PINN has a
measurable validity radius; its failure is caused by a geometrically decaying
residual Jacobian; the dominant function change is second-order and invisible
to the tangent model; second order fixes the covariance but not the posterior;
no Gaussian function-space prior can reach the null space; and the effective
dimension is complexity-controlled.

**Can also claim (Q2–Q11):** these conclusions are not specific to one seed,
optimiser, prior scaling, architecture, or spatial dimension. The validity
failure, the null-space mechanism, and the covariance repair all survive five
seeds, Adam vs L-BFGS, NTK parameterisation, Fourier features, and 2D Poisson.
The tangent failure is *stronger* in 2D.

**Cannot claim:** anything about gravitational waves; that the mechanism holds
for nonlinear or high-dimensional PDEs; that the effective-dimension count is
architecture-free (it is not); that this is calibrated better than existing
methods; or that a usable prior fix exists.
