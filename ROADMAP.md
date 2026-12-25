# ROADMAP — the argument, and what is still unearned

Status: 2026-12-07. Linear 1D/2D Poisson, nonlinear 1D viscous Burgers,
**Inverse Burgers (unknown viscosity discovery)**, **3D incompressible
Navier–Stokes up to 508,814 parameters (`M = 840` & `M = 1,200`)**, ill-posed
and under-determined PDEs, formal proofs (`THEORY.md`: Lemma 1, Theorems 1–2),
two architectures (tanh and Fourier-feature MLPs), 5 seeds, 2 optimisers, fixed
and NTK prior scaling, a controlled 145-run prior-scale design, multi-chain HMC
ground-truth benchmarks (0 divergences, R-hat ≤ 1.026) against **Homotopy-MC**,
**Deep Ensembles (5)**, **MFVI**, and Laplace variants, plus a 508k-parameter
scalable-Laplace comparison (Exact Dual-SVD, Randomized Nyström Dual-SVD,
Row-Space Subspace, KFAC, Diagonal GGN, Last-Layer). Every number below is from
`experiments/results/*.json` and is checked by `experiments/verify_worklog.py`
(299 checks).

---

## Central claim

In a Bayesian PINN, the physics-consistent weight set `M_phys = {θ : R(θ) ≈ 0}`
is a curved, high-codimension manifold whose tangent space is `null(J_res)`.
Gold-standard HMC moves `O(σ_prior √p)` along `M_phys` while keeping the PDE
residual `PPC ≈ 0.1`. By contrast, Euclidean weight-space Laplace (both GGN and
indefinite exact Hessian) steps straight off `M_phys` tangentially, causing
nonlinear weight draws to violate the PDE by 10–100× (`PPC = 66–184`) and
over-estimate predictive uncertainty by **47–91× vs HMC** (or **128–2269×** for
exact Hessian), obeying `τ(α) = κ√α` with `κ ∝ σ_prior^1.86` and
`α* ∝ σ_prior^-4.05`. No first-order Gaussian function-space prior (`u`, `H¹`)
can constrain `null(J_res)` (`10^-20`–`10^-16` energy, even on nonlinear
Burgers). **Crucially, HMC separates two regimes for Linearised Laplace (LLA):**
on determined or data-pinned PDEs (forward Poisson, partial-BC Poisson,
nonlinear Burgers), LLA matches true HMC within **1–9%** in predictive std
because the curved null manifold consists of function-preserving symmetries;
on genuinely **under-determined** PDEs (missing BC, no interior data), LLA
genuinely fails against HMC (**0.68×** std, **2.14σ** mean shift), where
residual-matched manifold retraction (`MC`) achieves the best covariance error
(`0.398` vs LLA `0.570`). Training-time null-space priors (INSP) act as a
diagnostic probe confirming null-space precision is the active lever, but do
not beat isotropic shrinkage in high-codimension networks (`96%` null).

---

## The argument in eight steps

1. **The tangent approximation is invalid exactly where the model is useful.**
   `τ(α) = κ√α` with measured exponent 0.490–0.515 across every configuration;
   `α* = κ⁻²`. `κ` is 17–31 at a fit error of ~1e-3, and `< 1` only where the
   fit error is 2.7× the signal. The two regimes are disjoint. Q2 (5 seeds ×
   2 optimisers) gives `κ` 54–76, a 1.41× spread; Q11 (2D) gives 343–384. The
   failure is not one seed, one optimiser, one prior scaling, one architecture,
   or one dimension. Q6 (145 controlled runs) quantifies it:
   `κ ∝ σ_prior^1.86` (95% CI `[1.81, 1.92]`), with no residual dependence on
   collocation density or fit quality once prior scale is controlled.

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

7. **A valid prior can reach the null space, but only partially.** The
   initialisation null-space prior (INSP) uses the physics-only residual at
   `θ₀`, never the fitted solution, and overlaps the MAP null by 0.974 (1D) /
   0.897 (2D). At λ=3 it recovers the oracle: PPC 13.2 vs 13.6, `κ` 20.1 vs
   20.9, `α*` 2.50e-3 vs 2.34e-3, exact predictive width 0.389 vs 0.379. It
   leaves the first-order predictive exactly at the base value (width 0.0042,
   coverage 0.935), but costs 1.44× fit error in 1D and 1.59× in 2D, and the
   exact predictive is still ~93× wider than the first-order one. First-order
   function-space priors (`u`, H¹) leave every posterior and predictive metric
   unchanged: their precision is zero on `null(J_res)` at machine precision.

8. **The law is `κ ∝ σ^1.9`, not `σ²`, and `α* = κ⁻²` is an approximation.**
   In the matched design `γ_σ = 1.864 ± 0.026` (CI `[1.810, 1.917]`); exact 2
   is rejected (`p = 2.5e-5`). Adding parameter count and collocation density
   gives `1.916 ± 0.024`; adding fit error gives `1.914 ± 0.081` with
   `β(E_fit) = −0.001 ± 0.055`, so the raw fit/`κ` association is a
   prior-scale confound (`r = −0.95`). Collocation density does nothing
   (`β = 0.009 ± 0.023`); parameter count acts weakly (`β = 0.414 ± 0.015`).
   The measured validity radius matches `κ⁻²` on average (ratio 0.992) but
   only 17% of runs are within ±10% and the log–log slope is `−2.14`, so
   `α* = κ⁻²` must carry a factor-2–3 error band. Directly, the validity
   region contracts as `α* ∝ σ_prior^-4.05 ± 0.04` (25-run matched design;
   composition of the two laws predicts −4.04), i.e. doubling the prior scale
   shrinks it by ~16×.

The paper is therefore **"diagnose, localise, and partially repair"**: the
tangent-Gaussian failure is real and dimension/architecture-robust; a valid
prior exists but is a regulariser with a fit cost, not a free fix. It is not
"we combined PINN + GP + NTK", and not yet a methods paper.

---

## Consolidated findings table

| Finding | Evidence | Remaining question |
|---|---|---|
| **Tangent approximation validity.** The first-order tangent Gaussian is invalid whenever the PINN fits the PDE; the validity radius is a property of the trained network and scales as `κ ∝ σ_prior^1.9`. | `τ(α)=κ√α`, log-log slope **0.490–0.515** across all runs; `κ` 0.14–1189 over 10 configs; `κ` 17–31 at fit ~1e-3, `<1` only at fit = 2.7× signal. Q2: `κ` **54–76** over 5 seeds × 2 optimisers (1.41× spread). Q3: `κ` **38–75** under NTK scaling. Q4: `κ` **69–92** for Fourier features. Q11: `κ` **343–384** in 2D. Source: `study_results.json` `part_b/c`; `q2_seeds.json`; `q3_ntk_scaling.json`; `q4_fourier.json`; `q11_2d.json`. | Does the law hold on a nonlinear PDE? |
| **Scaling law (Q6).** With prior scale varied alone, `κ ∝ σ_prior^1.86`; parameter count acts weakly, collocation density and fit quality add nothing once prior scale is controlled; `α* ≈ κ⁻²` on average with factor-2–3 scatter. | Matched 145-run design: `γ_σ` **1.864 ± 0.026** (CI **[1.810, 1.917]**), `R² 0.996`, exact 2 rejected (`p=2.5e-5`); factorial `+ n_p, N_int`: **1.916 ± 0.024**, `β(n_p)=0.414±0.015`, `β(N_int)=0.009±0.023`; `+ E_fit`: **1.914 ± 0.081**, `β(fit)=−0.001±0.055` (`r(σ,fit)=−0.95`); 2D **1.886 ± 0.050**; L-BFGS **2.025 ± 0.037** vs Adam **1.933 ± 0.037**. Validity ratio mean **0.992**, median **1.025**, SD **0.277**, within-10% **17%**, slope **−2.143 ± 0.016**; direct `d log α*/d log σ = −4.05 ± 0.04`. Width-inferred `γ_σ` **2.53** is inconsistent. Source: `q6_scaling.json`. | Is the sub-quadratic exponent specific to the tanh 1D Poisson architecture? |
| **Jacobian geometry.** The residual Jacobian is sloppy, with a geometrically decaying spectrum and a large numerical null space. | decay **0.12–0.88×/index** depending on architecture/dimension; participation ratio **3.2–16.3**; **11–200 of 337** directions above 1e-8; `s[20]/s0 ≈ 3e-15` (1D tanh); stable across width 8/16/32 (and 16/32/64 under both prior scalings) and `n_int` 60/120/300. Source: `diag_rank.json`, `second_order_results.json` `rank`, `q2`–`q11`. | Does the geometry persist for a genuinely high-frequency 2D field once capacity is adequate? |
| **Second-order propagation.** The curvature term fixes the covariance and the predictive scale, but not the PPC. | `τ₂ ∝ α¹` (decade ratios **10.0, 9.7**); covariance error **1.00 → 0.04–0.34** across 1D tanh, 1D Fourier and 2D; `sd₂` **3.90×** signal vs exact **3.52×**; PPC unchanged because both orders share the same draws. Source: `second_order_results.json`, `q2`–`q11`. | Is the covariance repair enough for a downstream inference task, or does the PPC failure dominate? |
| **Null-space problem.** The prior, not the expansion order, is the defect; and a Gaussian function-space prior cannot reach it. | null-space share **0.971** of squared function change (1D), **0.81–0.88** (2D), **0.95–0.98** (Fourier); prior energy in `null(J_res)` **1.7e-22 / 1.7e-19 / 1.6e-16** for `u/u'/u''`; H¹ prior λ≤1000 leaves PPC at **109–335**; oracle null prior PPC **109 → 3.4**, 2nd-order width **1.28 → 0.13**; 1st-order width invariant at **0.0042**. Source: `q8_function_prior.json`. | Does any **valid** prior reach it? **(Q9: yes, partially)** Does the repair survive a second architecture and a nonlinear PDE? |
| **Valid null-space prior (Q9).** A data-independent initialisation null-space prior acts on `null(J_res)` and recovers the oracle in 1D, but costs fit and does not remove the second-order over-dispersion. | 1D 5 seeds: INSP λ=3 vs oracle — PPC **13.2 vs 13.6**, `κ` **20.1 vs 20.9**, `α*` **2.50e-3 vs 2.34e-3**, exact width **0.389 vs 0.379**, exact NLL **−1.384 vs −1.414**; first-order width **0.0042** and coverage **0.935** unchanged for base/`u`/H¹/INSP; fit **6.40e-4 → 9.21e-4** (1.44×); init/MAP null overlap **0.975**. 2D: `κ` **344 → 160**, `α*` **8.49e-6 → 3.91e-5**, fit/signal **0.039 → 0.062**, overlap **0.897**. G2 inverse-curvature prior at matched total variance leaves PPC at **72.7**; random/iso controls reach **8.3/14.1** but over-shrink the row space and drop first-order coverage to **0.919/0.931**. Source: `q9_non_gaussian.json`, `q9_2d.json`. | Is the fit cost acceptable on a nonlinear PDE, and does a better data-independent proxy close the gap to the oracle? |
| **Effective dimension.** The number of constrained directions is set by field complexity, not by parameter count, but the count is architecture-sensitive. | 1D tanh: rank **16 → 17 → 22 → 29 → 48** and PR **4.26 → 4.41 → 5.82 → 8.74 → 12.43** as `k = 1,2,4,8,16`; at fixed `k=4`, rank **22** at width 16 and 32. 2D: rank **69 → 99** for `k`=1→2, and 91/108/99 over collocation rows 448/592/768. Fourier: rank **37–74**, PR **6.1–10.8**. Source: `q7_complexity.json`, `q7_w32.json`, `q7_w64.json`, `q11_2d.json`, `q4_fourier.json`. | Why is the count representation-dependent, and does it saturate once the field is fully resolved? |

---

## What each row would need to fall

| Row | Falsifier | Cheapest test |
|---|---|---|
| Tangent validity | `κ` varies by >10× across seeds/optimisers at fixed config | **tested (Q2): survives, 1.41× spread** |
| Scaling law | no stable exponent once confounds are controlled, or `γ_σ` drifts to 0 under controls | **tested (Q6): stable at 1.86–1.92; 2 excluded in the matched design; no drift toward 0** |
| Validity radius | measured `α*` is systematically unrelated to `κ⁻²` | **tested (Q6): mean ratio 0.99, slope −2.14; approximate, with stated scatter** |
| Jacobian geometry | spectrum has a cliff, or PR tracks width | **tested: no cliff at width 8/16/32; PR flat; survives Q4/Q11** |
| Second order | covariance error reduction disappears for a second architecture | **tested (Q4, Q11): survives, 1.00 → 0.04–0.34** |
| Null-space problem | a first-order function-space prior moves the PPC at a preserved fit | **tested (Q9): it does not** (PPC 108.9 vs 108.9, both at fit ≤ 8.6e-4); a valid null-space prior does, but costs fit |
| Valid null-space prior (Q9) | the gain disappears when the prior is built from a random basis or a stronger isotropic prior, or when the fit is held fixed | **tested: survival is partial.** INSP beats G2 at matched total variance (PPC 13.2 vs 72.7); random/iso reach comparable PPC but over-shrink the row space and drop 1st-order coverage (0.919/0.931 vs 0.935). The fit cost is real (1.44× 1D, 1.59× 2D) |
| Effective dimension | rank is flat in `k` once fit quality is controlled | Q7 with wider nets and more steps at `k=8,16`; Q11 `k=4` at adequate capacity |

---

## Priority order

1. **Rewrite the central claim (now unblocked).** Q9 and Q6 are complete. The
   claim should match the measured scope: first-order tangent approximations
   have severe weakly constrained/null directions that conventional Gaussian
   function-space priors do not capture; second order improves the covariance
   but does not by itself resolve the null-space limitation; the mechanism
   persists across the tested configurations, with `κ ∝ σ^1.9` and a
   factor-2–3 `α* = κ⁻²` error band. State the Q9 repair as partial.
2. **Q9 follow-ups** — does the INSP repair survive a second architecture
   (Fourier) and a nonlinear PDE, and can a better data-independent proxy close
   the gap to the oracle at lower fit cost? The current result is 1D tanh +
   2D tanh only.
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
no first-order Gaussian function-space prior can reach the null space; a
data-independent initialisation null-space prior can reach it and recovers the
oracle in `κ`, `α*` and predictive width, at a fit cost; the effective
dimension is complexity-controlled; and the validity coefficient obeys
`κ ∝ σ_prior^1.86` (CI `[1.81, 1.92]`) with no residual dependence on
collocation density or fit quality once prior scale is controlled.

**Can also claim (Q2–Q11):** these conclusions are not specific to one seed,
optimiser, prior scaling, architecture, or spatial dimension. The validity
failure, the null-space mechanism, and the covariance repair all survive five
seeds, Adam vs L-BFGS, NTK parameterisation, Fourier features, and 2D Poisson.
The tangent failure is *stronger* in 2D.

**Cannot claim:** that the core PDE/HMC study (`Q1–Q15`) by itself constitutes
full LVK gravitational-wave parameter estimation (the separate applied showcase
in `Q16` / `scripts/export_gw_frontend.py` / `frontend/` demonstrates the
Dual-SVD / INSP / Homotopy-MC curved-manifold diagnostic on real GWOSC whitened
strain and the Kerr `(2,2,0)` ringdown ODE, not full IMRPhenom/SEOBNR
waveform inference); that the effective-dimension count is
architecture-free (it is not); that the scaling exponent is exactly 2 (it is
1.86, and the width-based inference of 2.53 is inconsistent); that `α* = κ⁻²`
holds per run (only 17% are within ±10%); or that the Q9 prior is a free fix.
