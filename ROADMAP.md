# ROADMAP — the argument, and what is still unearned

Status: 2026-11-09. One toy PDE (1D Poisson), one architecture family (tanh
MLP). Every number below is from `experiments/results/*.json` and is checked
by `experiments/verify_worklog.py`.

---

## The argument in six steps

1. **The tangent approximation is invalid exactly where the model is useful.**
   `τ(α) = κ√α` with measured exponent 0.4967; `α* = κ⁻²`. `κ` is 17–31 at a
   fit error of ~1e-3, and `< 1` only where the fit error is 2.7× the signal.
   The two regimes are disjoint.

2. **The reason is the geometry of the residual Jacobian.**
   Its spectrum decays geometrically (0.21× per index) with participation
   ratio 3.3–3.8, so only ~13 of 321 directions are constrained above 1e-8.
   The decay is stable across width (8/16/32) and collocation count
   (60/120/300); the bare rank is not (it is tolerance-dependent).

3. **The unconstrained directions are invisible at first order but not at
   second.**
   Splitting `δ` into `row(J_res)` and `null(J_res)`: 97% of the squared
   function change (85% of the norm) comes from the null space, where
   `‖Jδ‖ = 2e-15`. So the tangent process assigns zero variance to the
   directions that carry most of the function change.

4. **Second order repairs the covariance, not the posterior.**
   Including `½δᵀH_fδ` cuts covariance error 1.00 → 0.24 (0.02 at small `α`)
   and recovers the predictive scale (3.90× signal vs exact 3.52×). But the
   PPC is unchanged at 109, because both expansions use the same weight draws.
   The failure is in the prior.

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
   not a universal ~13: it grows 16 → 48 and PR 4.3 → 12.4 as the field's
   spatial frequency goes 1 → 16, while staying flat in width at fixed
   complexity.

The paper is therefore **"diagnose, localise, and rule out the obvious
fix"** — not "we combined PINN + GP + NTK", and not yet a methods paper.

---

## Consolidated findings table

| Finding | Evidence | Remaining question |
|---|---|---|
| **Tangent approximation validity.** The first-order tangent Gaussian is invalid whenever the PINN fits the PDE; the validity radius is a property of the trained network. | `τ(α)=κ√α`, log-log slope **0.4967**, per-decade ratio **3.162 = √10**; `κ` 0.14–1189 over 10 configs; `κ` 17–31 at fit ~1e-3, `<1` only at fit = 2.7× signal. Source: `study_results.json` `part_b`, `part_c`; `summarise.py`. | Is `κ` stable across seeds and optimisers (Adam vs LBFGS), or is it a one-seed artefact? **(Q2)** |
| **Jacobian geometry.** The residual Jacobian is sloppy, with a geometrically decaying spectrum and a large numerical null space. | decay **0.21×/index**; participation ratio **3.3–3.8**; ~**13 of 321** directions above 1e-8; `s[20]/s0 ≈ 3e-15`; stable across width 8/16/32 and `n_int` 60/120/300. Source: `diag_rank.json`, `second_order_results.json` `rank`. | Does the same geometry appear for a second architecture (softplus, sin, Fourier features) and in 2D? **(Q4, Q11)** |
| **Second-order propagation.** The curvature term fixes the covariance and the predictive scale, but not the PPC. | `τ₂ ∝ α¹` (decade ratios **10.0, 9.7**); covariance error **1.00 → 0.24**; `sd₂` **3.90×** signal vs exact **3.52×**; PPC unchanged because both orders share the same draws. Source: `second_order_results.json`. | Does the covariance improvement generalise across seeds, datasets, and architectures, or is it specific to this MAP? **(Q2, Q4, Q11)** |
| **Null-space problem.** The prior, not the expansion order, is the defect; and a Gaussian function-space prior cannot reach it. | null-space share **0.971** of squared function change; prior energy in `null(J_res)` **1.7e-22 / 1.7e-19 / 1.6e-16** for `u/u'/u''`; H¹ prior λ≤1000 leaves PPC at **109–335**; oracle null prior PPC **109 → 3.4**, 2nd-order width **1.28 → 0.13**; 1st-order width invariant at **0.0042**. Source: `q8_function_prior.json`. | Can a **valid** (non-oracle, non-Gaussian) prior address it — e.g. a prior on the second-order function response, or a last-layer-linear Bayesian model? **(Q9)** |
| **Effective dimension.** The number of constrained directions is set by field complexity, not by parameter count. | rank **16 → 17 → 22 → 29 → 48** and PR **4.26 → 4.41 → 5.82 → 8.74 → 12.43** as `k = 1,2,4,8,16`; at fixed `k=4`, rank **22** at both width 16 (321 params) and width 32 (1153 params). Source: `q7_complexity.json`, `q7_w32.json`, `q7_w64.json`. | Does the complexity law hold in 2D, and does it saturate once the field is fully resolved? **(Q11)** |

---

## What each row would need to fall

| Row | Falsifier | Cheapest test |
|---|---|---|
| Tangent validity | `κ` varies by >10× across seeds/optimisers at fixed config | Q2: 5 seeds × {Adam, LBFGS} |
| Jacobian geometry | spectrum has a cliff, or PR tracks width | already contradicted at width 8/16/32; repeat with a second activation |
| Second order | covariance error reduction disappears for a second architecture | Q4: softplus / sin |
| Null-space problem | a non-oracle Gaussian prior moves the PPC below 10 | ruled out by C18 for first-order operators; test a second-order operator next |
| Effective dimension | rank is flat in `k` once fit quality is controlled | Q7 with wider nets and more steps at `k=8,16` |

---

## Priority order

1. **Q2 + Q3** — seeds, optimisers, NTK parameterisation. Without these the
   `κ` law is one seed and one prior scaling. Cheapest and most threatening.
2. **Q4 + Q11** — second activation and a 2D problem. The paper currently says
   "for a PINN"; the data say "for a tanh MLP on 1D Poisson".
3. **Q9** — the only constructive route left. Either find a non-Gaussian prior
   that reaches `null(J_res)`, or state the obstruction as the paper's result.
4. **Q5** — the operator blocks `K_f,Pf`, `K_Pf,Pf` are derived but never
   measured. If the paper keeps them, they need one figure.
5. **Q6** — the `κ(σ_prior, n_data, n_params)` scaling law. This is the
   analytical core if it exists; lower priority if Q2/Q3 already weaken it.

## What the paper can and cannot claim today

**Can claim:** the tangent-Gaussian representation of a Bayesian PINN has a
measurable validity radius; its failure is caused by a geometrically decaying
residual Jacobian; the dominant function change is second-order and invisible
to the tangent model; second order fixes the covariance but not the posterior;
no Gaussian function-space prior can reach the null space; and the effective
dimension is complexity-controlled.

**Cannot claim:** anything about gravitational waves; anything about
architectures other than tanh MLPs; anything about 2D or real data; that this
is calibrated better than existing methods; that a usable prior fix exists.
