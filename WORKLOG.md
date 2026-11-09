# WORKLOG — BPINN-NTK

A running record of this project: what was tried, what came out, what was
decided, and what is still unproven. Append-only. Numbers are copied from
`experiments/results/*.json`, never from memory.

---

## 0. How to use this file

Three documents, deliberately separate:

| File | Role | Mutability |
|---|---|---|
| `ROADMAP.md` | One consolidated findings table, the six-step argument, priority order | Rewritten when the argument changes |
| `WORKLOG.md` (this) | Process: dated entries, decisions, open questions | Append-only; §1–§3 edited in place |
| `NOTES.md` | Stable theory, proofs, measured tables, paper framing | Rewritten when understanding changes |
| `README.md` | How to run it | Rarely |

Rules:

- **Never rewrite a past entry.** If something was wrong, add a new entry that
  says so and link back. The record of the error is part of the record.
- **Every number carries a source.** Cite the JSON key or the command.
- **Distinguish measured from inferred.** Write `[measured]` or `[inferred]`.
- **IDs:** entries `E###`, decisions `D###`, claims `C##`, open questions `Q##`.
- **One entry per work session**, not per command. Split only when a result
  changes direction.
- New entries go at the **bottom** of §5, in order.

Entry skeleton:

```markdown
### E### — YYYY-MM-DD — short title

**Goal.** one sentence
**Ran.** command + config
**Result.** numbers, marked [measured]
**Interpretation.** what it means, marked [inferred]
**Decision.** links to D###
**Next.** links to Q###
```

---

## 1. Snapshot

**As of 2026-11-05.** Phase: exploratory, single toy problem, pre-paper.

One-line status: the original proposal is dead; what replaced it is a sharper
and more defensible claim, but it is not yet earned.

**Headline result.** The tangent-Gaussian representation of a Bayesian PINN
obeys `τ(α) = κ·√α` with measured exponent 0.4967. The validity radius
`α* = κ⁻²` is roughly 10⁻³ to 10⁻⁴ for any prior at which the network fits,
i.e. the representation is faithful only where the model is useless.

**Mechanism.** The residual Jacobian is severely sloppy: its spectrum decays
geometrically (0.21× per index), with a participation ratio of 3.3–3.8 and
only ~13 of 321 directions above 1e-8. The dominant variance lives in
directions with *exactly zero* first-order effect, which is why the tangent
process cannot see it and why second-order recovers the scale.

**Scope of the mechanism.** The effective dimension is **set by the complexity
of the field, not by the parameter count**: it grows 16→22→29→48 as the
solution's spatial frequency goes 1→2→4→8→16, while at fixed complexity it is
unchanged when the width goes 16→32. And the null space is unreachable by any
Gaussian function-space prior: the fraction of a Sobolev (`u`, `u'`, `u''`)
penalty's energy inside `null(J_res)` is `10⁻²²`–`10⁻¹⁶`, so an H¹ prior leaves
the PPC at 109. An oracle prior on the null space does fix it (PPC 109→3.4),
but it is data-dependent and therefore not a prior.


**State of the deliverable.**

| | |
|---|---|
| Paper claim | formed, and mapped in `ROADMAP.md` |
| Supporting evidence | strong on one PDE, one architecture family |
| Generalisation | untested (seeds, parameterisation, architecture, 2D) |
| Method/correction | attempted: second order fixes covariance, not the posterior; Gaussian function-space priors are ruled out |
| GW application | not attempted, not needed yet |
| Venue target | AISTATS/UAI or SIAM/ASA JUQ; workshop as fallback |

---

## 2. Claim ledger

Edited in place. `SUPPORTED` = measured and reproducible here.
`REFUTED` = measured or proved false. `OPEN` = untested.

| ID | Claim | Status | Evidence | Confidence |
|---|---|---|---|---|
| C1 | Laplace predictive covariance ≡ GP regression with prior-scaled NTK (`σ²·K_NTK`) | **SUPPORTED** | relative error `1.1e-11`, `part_a.equivalence_error` | proved + measured |
| C2 | `JΣJᵀ` vs `JJᵀ` reveals a new geometric object | **REFUTED** | raw-NTK gap is prior variance; C1 | high |
| C3 | `τ(α) = κ·√α`, validity radius `κ⁻²` | **SUPPORTED** | slope 0.4967; per-decade ratio 3.162 = √10 | high (1 config for α-scaling) |
| C4 | `κ` is large exactly when the fit is good | **SUPPORTED** | 10 configs, 2 widths, `part_b` | high |
| C5 | The Laplace weight posterior places mass where the PDE is violated | **SUPPORTED** | 98% of draws `χ²/dof > 10`, `part_e` | high |
| C6 | The linearised covariance conceals C5 | **SUPPORTED** | 0.91–0.93 coverage at 95% vs 12× too-wide push-forward | medium-high |
| C7 | Tangent representation is valid only where the model does not fit | **SUPPORTED** | disjoint regimes, `part_b` | medium (see Q3) |
| C8 | A second-order push-forward repairs the predictive covariance (C6) | **SUPPORTED** | cov error 1.00 → 0.02–0.24; predicted sd 0.05× → 3.90× signal vs exact 3.52× | high |
| C8b | A second-order push-forward repairs the PPC (C5) | **REFUTED** | both orders use the same weight draws; the PPC is a property of `theta`, not of the expansion | by construction |
| C9 | `κ` is stable across seeds and optimisers | **OPEN** | spectrum checked on 2 seeds; `κ` itself not | — |
| C10 | C3–C7 hold under NTK parameterisation (width-scaled prior) | **OPEN** | `σ_prior` held fixed across widths | — |
| C11 | C3–C7 hold beyond tanh MLP on 1D Poisson | **OPEN** | — | — |
| C12 | A GP residual captures non-Gaussian glitches | **REFUTED** | GP is Gaussian at process level | high (argument, not experiment) |
| C13 | This beats DINGO / is GW-relevant | **REFUTED as stated** | nothing GW attempted | — |
| C14 | The residual Jacobian is numerically low-rank and the effective dimension does not grow with width or collocation count | **SUPPORTED** | geometric decay 0.21/index, PR 3.3–3.8, ~13 above 1e-8, stable across width 8/16/32 and `n_int` 60/120/300 | medium-high (tolerance dependence) |
| C15 | `τ_k = κ_k·α^{k/2}` — each expansion order buys half a power of α | **SUPPORTED** | `τ₁` slope 0.497, `τ₂` slope 1.0 (ratios 10.0, 9.7 per decade) | high (2 priors) |
| C16 | The mathematically correct push-forward is *worse calibrated* than the first-order one | **SUPPORTED** | 1st order 0.489/0.800/0.930; 2nd order 1.000/1.000/1.000, width 1.29 vs signal 0.09 | high (20 datasets) |
| C17 | The effective dimension is set by field complexity, and is width-independent at fixed complexity | **SUPPORTED** | `k`=1/2/4/8/16 → rank 16/17/22/29/48, PR 4.3/4.4/5.8/8.7/12.4; at `k`=4, width 16 vs 32 both rank 22 | medium-high (`k`=16 underfit) |
| C18 | First-order function observables vanish on `null(J_res)`: `rowspace(J_u) ⊆ rowspace(J_res)` | **SUPPORTED** | prior energy in null: `u` 1.7e-22, `u'` 1.7e-19, `u''` 1.6e-16 | high |
| C19 | No Gaussian prior built from a first-order function-space operator can reduce variance in `null(J_res)` | **SUPPORTED** | H¹ prior λ up to 1000: PPC 109→335, tr(Σ) unchanged to 4 digits | high (follows from C18) |
| C20 | An oracle prior on `null(J_res)` localises the failure: it fixes most of the PPC, but the 1st-order predictive is invariant to it | **SUPPORTED** | PPC 109→3.4; 2nd-order width 1.28→0.13; 1st-order width 0.0042 and coverage 0.939 unchanged | high |

---

## 3. Decisions

| ID | Date | Decision | Reason |
|---|---|---|---|
| D001 | 2026-11-05 | Reframe from "combine PINN + GP + NTK" to "characterise when the tangent-Gaussian view is valid" | C1, C2 make the original framing a lemma |
| D002 | 2026-11-05 | Stop treating `JΣJᵀ ≠ JJᵀ` as a contribution | it compares a posterior to a mis-scaled prior kernel |
| D003 | 2026-11-05 | Fix the two-sided quantile mapping before trusting any coverage number | z was `Φ⁻¹(q)` not `Φ⁻¹((1+q)/2)`; 50% intervals had zero width |
| D004 | 2026-11-05 | Retract the `σ_y = 0.01` calibration run as evidence | intervals were noise-dominated; flat coverage across 10× prior range |
| D005 | 2026-11-05 | Drop the glitch-robustness angle entirely | C12 |
| D006 | 2026-11-05 | Do not attach gravitational waves to this paper yet | would be a 1D Poisson result wearing a LIGO costume |
| D007 | 2026-11-05 | Lead any write-up with the exponent 0.4967, not the 0.98 geometry gap | it is the only number that survives scrutiny |
| D008 | 2026-11-05 | Stop quoting "rank = 19"; quote geometric decay + participation ratio, with the tolerance stated | the spectrum has no cliff; the rank is a threshold artifact, the decay is not |
| D009 | 2026-11-05 | Frame the second-order term as fixing the *push-forward*, not the *posterior* | C8b: the PPC is invariant to expansion order |
| D010 | 2026-11-05 | Replace "effective dimension ≈ 13 always" with "set by task complexity, independent of parameter count" | C17: rank grows 16→48 with spatial frequency, flat in width at fixed task |
| D011 | 2026-11-05 | Stop searching for a quadratic function-space prior; the fix must be non-Gaussian or architectural | C18/C19: every first-order function-space penalty has zero energy in `null(J_res)` |
| D012 | 2026-11-09 | `run_study.py` writes a `provenance` list; `config` is the latest invocation only | the old `prev.update(results)` let a file advertise a config that did not produce its data |

---

## 4. Open questions and next actions

Ordered by how much they threaten the claim.

**Q1 — ANSWERED (E007).** Second-order repairs the covariance (error 1.00 →
0.02–0.24, scale recovered) but not the PPC, because the PPC is a property of
the weight draws and both orders use the same draws. The paper is therefore
"diagnose + partial correction", with the remaining problem located in the
prior, not the expansion.

**Q7 — ANSWERED (E008).** Effective dimension grows with field complexity
(rank 16→48 for spatial frequency 1→16) and is flat in width at fixed
complexity. The null-space mechanism is not universal in magnitude; it is
complexity-controlled. C14 survives only in its width/collocation form.

**Q8 — ANSWERED, negatively (E009).** A Gaussian function-space prior cannot
reach `null(J_res)`: every first-order function-space operator has zero energy
there (C18), so the H¹ prior leaves the PPC at 109 (C19). An oracle null-space
prior does work (PPC 109→3.4) but is not a prior (C20). The open question this
creates is Q9.

**Q9 — Can a non-Gaussian prior reach the null space?** *(new, this is now the
central construction question)* Candidates: a prior on the *second-order*
function response; a last-layer-linear model where `f` is linear in the
Bayesian parameters; an explicit GP on the residual with a nonlinear
mean map. C18 suggests any successful construction must use information that
is not a first derivative — state the minimal such object.

**Q10 — Is the first-order covariance's immunity to `null(J_res)` the real
explanation of its calibration?** *(new, reframes C16)* C20 shows the 1st-order
width and coverage are *unchanged* when the null-space prior is switched on.
That is stronger than "cancellation": the tangent covariance is blind to the
prior's main defect, which is why it lands near the frequentist truth. Rewrite
C16 in these terms.

**Q2 — Is `κ` stable across seeds and optimisers?**
Current: one seed per config. If `κ` swings by an order of magnitude, C3/C4
weaken to anecdote. Run 5 seeds × 2 optimisers (Adam, LBFGS) at one config.

**Q3 — Does the result survive NTK parameterisation?**
`σ_prior` is held fixed across widths, which flatters the width trend. Redo the
16/32/64 sweep with `σ ∝ 1/√fan_in`. If `κ` collapses, C7 must be narrowed.

**Q4 — Does it survive a second architecture?**
Minimum: one non-tanh activation (softplus or sin) and one 2D problem.
A Fourier-feature net would be the interesting stress test.

**Q11 — Does the complexity law hold in 2D?** *(new)*
Q7 varies only the spatial frequency in 1D. In 2D the residual Jacobian has
more room to grow, and the linearised-PDE argument (C18) still applies but the
null-space dimension scales with `n_int` rather than the field. Test a 2D
Poisson problem with a separable manufactured solution, and check whether rank
tracks the number of active modes rather than the number of collocation points.

**Q5 — The operator blocks are derived but unmeasured.**
`K_f,Pf = JΣ(PJ)ᵀ`, `K_Pf,Pf = (PJ)Σ(PJ)ᵀ`. Never computed. Cheap to add, and
they are the only part with a PINN-specific flavour.

**Q6 — Does `κ` have a scaling law in `n_data`, `n_params`, `σ_prior`?**
From the current data `κ` grows roughly as `σ_prior^1.5–2`. If that is a real
law, it is the analytical core of the paper. Needs a dedicated sweep.

---

## 5. Log

### E001 — 2026-11-05 — Framing audit: the proposed contribution is a lemma

**Goal.** Decide whether "Bayesian PINN + NTK + GP" is a viable AI paper.

**Ran.** No compute. Worked the linear algebra by hand.

**Result.** [inferred] With weighted residual `R(θ)`, prior `θ~N(0,σ²I)`,
Gaussian residual noise, and `J = ∂R/∂θ|θ*`:

```
Σ = (JᵀJ + I/σ²)⁻¹
K_L  = J_t Σ J_tᵀ
K_GP = σ²J_tJ_tᵀ − σ²J_tJᵀ(σ²JJᵀ+I)⁻¹σ²JJ_tᵀ
```

Push-through identity gives `K_GP = K_L` exactly. So the "two structures" —
Gaussian over weights vs Gaussian over functions — are one object. And the
"NTK" being compared against (`JJᵀ`, prior variance 1) is a different model
from `σ²·JJᵀ`.

**Interpretation.** [inferred] The original framing is Bayesian linear
regression in the column space of the residual Jacobian. Not a contribution.
The only non-trivial approximation in the whole construction is the
linearisation, so the paper must be about when that approximation holds.

**Decision.** D001, D002.

**Next.** Build the harness and measure the linearisation error directly.

---

### E002 — 2026-11-05 — Harness built; equivalence confirmed to 1e-11

**Goal.** Build a reproducible study and check the E001 algebra numerically.

**Ran.** Built `experiments/core.py` (tanh MLP, PINN trainer, GGN/Laplace,
dense Jacobians, nonlinear sampling, `τ` diagnostic) and
`experiments/run_study.py` (Parts A–D).

Timing red herring: first probe reported 63 ms/step, suggesting a 6-hour sweep.
Actual cost is 5–10 ms/step; the probe overlapped a still-terminating process.
Profiled before sizing anything.

**Result.** [measured] `part_a`:

```
params = 321,  max|u_pred − u_exact| = 5.67e-04
||K_laplace − K_gp(σ²·NTK)|| / ||K_laplace|| = 1.131e-11
||K_laplace − K_rawNTK||   / ||K_rawNTK||    = 1.000
```

**Interpretation.** [measured] C1 holds to machine precision. C2 is dead: the
raw-NTK gap is exactly the prior-variance mismatch, not a new geometry.

**Decision.** Proceed to the contraction sweep; drop the geometry-gap story.

---

### E003 — 2026-11-05 — First sweep, and a bug in my own calibration code

**Goal.** Measure whether the first-order push-forward describes the true
nonlinear push-forward, and measure coverage.

**Ran.** `run_study.py --quick` (1500 steps, 80 collocation points).

**Result.** [measured]

- `τ` = 17.7 at `σ_prior=0.1`, 329 at `0.5`. Linearisation invalid.
- Linearised std / signal ≈ 0.05 and **flat** across priors.
- Nonlinear push-forward 18–500× wider than the linearised one.
- Coverage returned `cov50 = 0.000` for **all three** methods.

The `cov50 = 0` was the tell.

**Bug.** `normal_quantile(q)` mapped a two-sided coverage level to
`Φ⁻¹(q)` instead of `Φ⁻¹((1+q)/2)`. So 95% used z = 1.645 instead of 1.960,
and 50% used z = 0 — a zero-width interval. Every coverage number in this run
is invalid. Fixed by introducing `two_sided_z`.

**Interpretation.** [measured] The failure direction is the **opposite** of
what had been assumed in earlier discussion. The tangent model is not
conservative — it is 18–500× **overconfident**. The `±0.8` bands that looked
like "800% of the signal" were the *nonlinear weight samples*, not the Laplace
covariance. The Laplace bands are ~2% of the signal. Previous criticism of
"both methods trivially cover everything" was aimed at the wrong curve.

**Decision.** D003. Re-run with correct quantiles and a full prior sweep.

---

### E004 — 2026-11-05 — Full sweep (A–D): the two regimes are disjoint

**Goal.** Full A–D sweep at production settings.

**Ran.**

```
python experiments/run_study.py --steps 2500 --n-int 120 --datasets 30 --workers 16
```

428 s. Widths 16/32, priors 0.01–1.0, signal RMS 0.0902.

**Result.** [measured] `part_b`:

```
width      σ_prior   τ        fit error    τ<1 ?   fits ?
16-16       0.01     0.14     2.4e-01      yes     no
16-16       0.03     1.35     1.5e-02      no      marginal
16-16       0.10    17.6      2.1e-03      no      yes
16-16       0.30   149         4.9e-04      no      yes
16-16       1.00   781         1.5e-04      no      yes
32-32       0.01     0.21     2.7e-01      yes     no
32-32       0.03     2.41     2.5e-02      no      marginal
32-32       0.10    31.0      3.3e-03      no      yes
32-32       0.30   224         4.1e-04      no      yes
32-32       1.00  1189         9.6e-05      no      yes
```

`τ` *increases* with width at fixed prior. No setting gives both a valid
tangent model and a fit.

`part_d` at `σ_y = 0.01`:

```
σ_prior  method     cov50  cov80  cov95  width95
0.05     laplace    0.515  0.803  0.941  0.040
0.05     nonlinear  0.825  0.989  1.000  0.082
0.20     laplace    0.517  0.805  0.945  0.040
0.20     nonlinear  1.000  1.000  1.000  1.114
0.50     laplace    0.520  0.806  0.943  0.040
0.50     nonlinear  1.000  1.000  1.000  5.231
```

**Interpretation.** [measured] `width95 = 0.040` under **all three** priors,
and with `σ_y = 0.01` that implies `σ_f ≈ 0.004 ≈ 0.4σ_y`. The predictive
variance is dominated by observation noise. The near-perfect coverage is a
statement that the noise model is right, not that the posterior is right. Any
method with `σ ≳ σ_y` passes. The flatness across a 10× prior range is the
tell.

**Decision.** D004. Re-run at `σ_y = 0.001`; add the residual PPC.

---

### E005 — 2026-11-05 — PPC and low-noise calibration: the posterior violates the PDE

**Goal.** Test the Gaussian weight posterior without an oracle, using the
residual the PINN already computes; and redo calibration where function
uncertainty dominates.

**Ran.**

```
python experiments/run_study.py --skip a b c d --steps 2500 --n-int 120
python experiments/run_study.py --skip a b c e --out study_results_sigmay001.json \
       --datasets 20 --calib-priors 0.05 0.2 --sigma-y 0.001
```

80 s + 201 s.

**Result.** [measured] `part_e`, weighted residual, target is `1 − p_eff/m ≤ 1`
(not 1; the MAP value is 0.079 ⇒ `p_eff ≈ 0.92m`):

```
alpha    mean χ²/dof   frac(χ²/dof > 10)
1e-4        0.079            0.00
1e-3        0.080            0.00
1e-2        0.099            0.00
1e-1        1.46             0.01
1.0         109              0.98
```

`part_d` at `σ_y = 0.001`:

```
σ_prior  method     cov50  cov80  cov95  width95
0.05     laplace    0.454  0.740  0.909  0.004
0.05     nonlinear  1.000  1.000  1.000  0.076
0.20     laplace    0.491  0.802  0.929  0.004
0.20     nonlinear  1.000  1.000  1.000  1.141
```

**Interpretation.** [measured] At the nominal posterior scale, 98% of draws
have a PDE residual 10–100× the assumed noise; a typical draw violates
`|u''| = 1` by ~50%. The likelihood at those parameters is suppressed by
`exp(−5m)`. No distribution assigning 98% of its mass there can be the
posterior.

The linearised covariance hides this: it under-covers only mildly (0.91–0.93
at 95%) while the exact push-forward of the *same* weight posterior is up to
12× too wide. So the linearised predictive is approximately usable, the exact
push-forward is not, and **neither is the Bayesian posterior.**

The PPC crossing at `α ≈ 0.1` is an oracle-free estimate of how far the
posterior would need tempering; it agrees in order of magnitude with the
`τ`-based estimate from E006.

**Decision.** Promote the PPC to a headline result — it needs no ground truth,
so it transfers to any setting including real data.

---

### E006 — 2026-11-05 — Scaling law: τ(α) = κ√α

**Goal.** Characterise the α-dependence instead of reporting a single number.

**Ran.** `experiments/summarise.py` over `part_c`.

**Result.** [measured]

```
alpha    τ        ratio to previous decade
1e-6    0.0796
1e-5    0.2518   3.162
1e-4    0.7964   3.163
1e-3    2.519    3.163
1e-2    7.968    3.163
1e-1   25.08     3.148
1.0    74.43     2.968

log-log slope = 0.4967      √10 = 3.1623
```

[inferred] Derivation: `δ = O(√α)`, so `e_lin = ‖Jδ‖ = O(√α)` and
`e_nl = ‖½δᵀH_fδ‖ = O(α)`, hence `τ = O(√α)`. Define
`κ = lim τ/√α`; then `τ(α) = κ√α` and the validity radius is `α* = κ⁻²`.

`κ` across configs (= `τ` at α = 1) ranges 0.14 → 1189. At a prior where the
network fits (`σ_prior = 0.1`, fit `2e-3`), `κ = 17.6–31.0`, so
`α* ≈ 1e-3`: the posterior would need to be ~30× narrower in std.

**Interpretation.** [measured] The exponent being exactly ½ across four
decades is the strongest structural result the project has. `κ` is a single
scalar, computable from one Hessian-vector product at the MAP, that decides
whether the entire NTK/GP framing applies to a given trained PINN.

**Decision.** D007. Consolidate into `NOTES.md`; figures `fig1`–`fig4`.

**Next.** Q1 (correction) and Q2–Q3 (generality) before any write-up.

---

### E007 — 2026-11-05 — Q1: second-order push-forward and the sloppy-spectrum mechanism

**Goal.** Does including the curvature term `½δᵀH_fδ` repair the push-forward,
the covariance, and the calibration? And *why* does the first-order term fail?

**Ran.**

```
python experiments/second_order.py --steps 2500 --n-int 120 --workers 12 --datasets 20
python experiments/diag_rank.py
```

198 s + ~120 s.

**Result.** [measured]

*Q1a — 1st vs 2nd order vs exact* (`sd` is predictive sd / signal RMS):

```
σ_prior  α      τ₁      τ₂      cov_err₁  cov_err₂   sd₁   sd₂   sd_exact
0.05     0.01   0.45    0.004   0.25      0.000      0.00  0.01  0.01
0.05     0.1    1.41    0.045   0.75      0.003      0.02  0.03  0.03
0.05     1.0    4.45    0.450   0.97      0.019      0.05  0.23  0.23
0.20     0.01   7.56    0.262   0.99      0.001      0.00  0.04  0.04
0.20     0.1   23.66    2.623   1.00      0.020      0.02  0.39  0.39
0.20     1.0   68.58   25.457   1.00      0.238      0.05  3.90  3.52
```

`τ₂` ratios across decades: 10.0, 9.7 → `τ₂ ∝ α¹`. Combined with
`τ₁ ∝ α^{1/2}` (§E006) this gives the hierarchy `τ_k = κ_k·α^{k/2}`: each
expansion order buys half a power of α.

Second order recovers the *scale* almost exactly (`sd₂` tracks `sd_exact` to
within 10% at α = 1) and cuts covariance error from ~1.00 to 0.24.

*Q1b — row space vs null space* (`|Δf|` = mean function change):

```
σ_prior  |Δf| row    |Δf| null   |Jδ| row    |Jδ| null
0.05      0.0317      0.0999      0.0241      3.4e-16
0.20      0.2699      1.5528      0.0242      2.1e-15
```

86% of the function change comes from parameter directions with **exactly
zero** first-order effect.

*Q1c — calibration at `σ_y = 0.001`, 20 datasets:*

```
order   cov50  cov80  cov95  width95  nll
1st     0.489  0.800  0.930  0.0042   -5.39
2nd     1.000  1.000  1.000  1.2906   -0.19
```

*Q1d — rank across width and collocation count* (tolerance 1e-8):

```
width   n_int=60   n_int=120   n_int=300
8          14         14          14
16         13         13          14
32         13         13          14
```

*Q1d diagnostic — the spectrum has no cliff:*

```
trained:   s/s0 = 1, 0.59, 0.48, 0.32, 0.10, 0.032, 0.008, 0.0018, 2.4e-4, ...
           geometric decay 0.21 per index, s[20]/s0 ~ 3e-15
           participation ratio 3.3-3.8   (init: 1.9, output Jacobian: 1.6)
```

**Interpretation.** [measured + inferred]

- The "rank" number is tolerance-dependent and must not be quoted bare (D008).
  What is robust is the **geometric decay**: the effective dimension is ~4 by
  participation ratio and ~13 by a 1e-8 tolerance, out of 321 parameters, and
  it does not move with width or with the number of collocation points.
- The mechanism is now unambiguous: the data constrain a handful of directions;
  in the remaining hundreds the function response is purely second-order. The
  tangent process assigns them zero variance by construction, which is why it
  is 18–500× overconfident.
- Second order is the minimal correct fix *for the push-forward* (C8), and it
  is not a fix for the PPC (C8b), because both expansions use the same weight
  draws. The PPC failure lives in the prior.
- The paradox worth putting in the abstract (C16): the **first-order**
  predictive is well calibrated (0.489/0.800/0.930) while the **second-order**
  one, which is the better approximation to the true push-forward, is grossly
  over-conservative (width 1.29 against a signal of 0.09). The first-order
  term is right by cancellation, not by correctness — its expansion error
  offsets the prior's over-dispersion.

**Decision.** D008, D009.

**Next.** Q7 (does effective dimension grow with task complexity), Q8 (does a
function-space prior fix the PPC without destroying calibration).

---

### E008 — 2026-11-05 — Q7: effective dimension is set by task complexity

**Goal.** C14 says the effective dimension is ~13 and does not move with
width. Is that a universal fact about PINN posteriors, or an artefact of the
solution being a parabola?

**Ran.**

```
python experiments/q7_complexity.py --modes 1 2 4 8 16 --n-int 240
python experiments/q7_complexity.py --modes 4 8 16 --width 32 --steps 4000 --out q7_w32.json
python experiments/q7_complexity.py --modes 8 16 --width 64 --steps 8000 --out q7_w64.json
```

Problem family: `-u'' = √2 sin(kπx)`, `u = √2 sin(kπx)/(kπ)²`, so the source
has unit RMS at every `k` and only the spatial complexity changes.

**Result.** [measured] `rank` at tolerance 1e-8, participation ratio (PR):

```
k    width  steps  fit/signal   rank/params    PR     decay   tau
1     16     2500     0.005      16/321       4.26    0.300   62.4
2     16     2500     0.030      17/321       4.41    0.369   69.4
4     16     2500     0.087      22/321       5.82    0.542   72.9
4     32     4000     0.062      22/1153      6.07    0.550  103.3
8     64     8000     0.105      29/4353      8.74    0.731  167.5
16    64     8000     0.336      48/4353     12.43    0.861  180.0
```

**Interpretation.** [measured + inferred]

- Effective dimension **grows with field complexity**: rank 16 → 48 and PR
  4.3 → 12.4 as `k` goes 1 → 16. So the "order ten" number is not a property
  of PINNs; it is a property of the field being simple.
- At fixed complexity it is **flat in width**: `k=4` gives rank 22 at both
  width 16 (321 params) and width 32 (1153 params). C14's width- and
  collocation-independence survives; its universality does not.
- `tau` grows with width at fixed `k` (72.9 → 103.3), consistent with C4/Q3.
  Do not compare `tau` across widths without the NTK parameterisation caveat.
- Caveat: `k=8` and `k=16` are not fully fit (10% and 34% of signal), so the
  large-`k` rank is measured on a model that has not converged. The trend is
  monotone and the `k≤4` points are clean; treat 48 as a lower bound.

**Decision.** D010. Rewrite the framing: effective dimension is
complexity-controlled, not universal.

**Next.** Q8.

---

### E009 — 2026-11-05 — Q8: no Gaussian function-space prior can reach the null space

**Goal.** Q1 located the failure in `null(J_res)`. Can a prior that penalises
function-space roughness — rather than weight norm — concentrate those
directions and fix the PPC?

**Ran.**

```
python experiments/q8_function_prior.py --steps 2500 --n-int 120 \
       --workers 10 --datasets 12
```

307 s. Priors: H¹ Sobolev, precision augmented by `λ DᵀD` with
`D = ∂u'/∂θ`; the MAP is retrained with the matching `λ‖u'‖²` penalty.

**Result.** [measured]

*Q8a — the H¹ prior does nothing:*

```
λ         fit        PPC χ²/dof   frac>10   tr(Σ)
0        7.6e-04       108.9       0.98     12.5742
1        6.9e-04       109.4       0.99     12.5738
10       7.3e-03       118.5       0.98     12.5720
100      4.9e-02       184.6       1.00     12.5697
1000     1.1e-01       334.7       1.00     12.5654
```

The trace of the posterior covariance moves by 1 part in 1400 across four
decades of `λ`; the PPC gets *worse* because large `λ` destroys the fit.

*Q8b — why: the prior has no support where the variance is.*

```
field   rank(J_res)   ‖D P_null‖² / ‖D‖²
u           13              1.7e-22
u'          13              1.7e-19
u''         13              1.6e-16
```

*Q8c — positive control: an oracle prior on `null(J_res)` (data-dependent, so
not a valid prior):*

```
λ        sd/baseline   PPC χ²/dof   frac>10   null_share
0           1.000        108.9       0.98       0.99
10          0.326          5.34      0.12       0.53
100         0.147          3.88      0.09       0.013
1000        0.102          3.41      0.09       0.00
```

*Q8d — calibration under the oracle prior, `σ_y = 0.001`, 12 datasets:*

```
λ     order  cov50  cov80  cov95  width95
0     1st    0.514  0.813  0.939  0.0042
0     2nd    1.000  1.000  1.000  1.2827
100   1st    0.516  0.813  0.937  0.0042
100   2nd    0.992  1.000  1.000  0.1312
```

**Interpretation.** [measured + inferred]

- C18 explains Q8b. Because the linearised PDE determines `δu` from `δu''`
  and the boundary values, `rowspace(J_u) ⊆ rowspace(J_res)`. Every
  first-order function observable therefore vanishes on `null(J_res)`. A
  Gaussian prior with precision `DᵀD` for any such observable has **exactly
  zero** energy on the null space. It cannot shrink it.
- This is a structural obstruction, not a tuning failure: a Gaussian prior is
  a quadratic form, so it can only act through first derivatives, and in the
  null directions there are none.
- The oracle prior confirms that this is where the mass is: the PPC falls from
  109 to 3.4 and the second-order width from 1.28 to 0.13. It does **not**
  reach 1, because a Gaussian *posterior* still has nonlinear residuals at
  `α = 1`; the oracle fixes the prior, not the push-forward.
- The most informative row is Q8d: the first-order width is **identical**
  (0.0042) with and without the null-space prior, and coverage is unchanged
  (0.939 vs 0.937). The tangent covariance is mathematically blind to
  `null(J_res)`. Its apparent calibration is not cancellation against
  over-dispersion in the usual sense; it is *immunity* to the prior's main
  defect (Q10). This is a stronger and cleaner statement than C16.

**Decision.** D011. The prior fix must be non-Gaussian or architectural; a
quadratic function-space penalty is ruled out by C18.

**Next.** Q9 (what non-Gaussian object reaches the null space), Q2–Q4
(generality) before any write-up.

---

### E010 — 2026-11-09 — Reproducibility audit: results exact, metadata was not

**Goal.** Establish that every recorded number can be regenerated from a clean
checkout, before building anything on top of them.

**Ran.** `python experiments/reproduce_all.py`, which snapshots
`results/*.json` into `results/baseline/`, executes every documented command,
tees logs, and diffs every numeric JSON leaf. Environment: Python 3.13.6,
torch 2.8.0+cpu, numpy 2.2.6, matplotlib 3.10.6, float64, CPU only,
Windows 11, Intel Ultra 7 155H / 32 GB. Then
`python experiments/compare_results.py`.

**Result.** [measured]

```
command          exit   wall
quick              0     46.6s
full               0    204.2s
sigma_y=0.001      0     75.6s
second_order       0     79.0s
diag_rank          0     18.4s
q7 (k sweep)       0     17.2s
q7 (w32)           0     19.5s
q7 (w64)           0     42.2s
q8                 0    100.4s
figures            0      4.8s
verify             0      0.1s
```

Expected outputs, relative leaf difference against the pre-audit snapshot:

```
study_results.json               0.00e+00   255 leaves
study_results_sigmay001.json     0.00e+00    60 leaves
second_order_results.json        0.00e+00   255 leaves
diag_rank.json                   0.00e+00   130 leaves
q7_complexity.json               0.00e+00    70 leaves
q7_w32.json                      0.00e+00    44 leaves
q7_w64.json                      0.00e+00    31 leaves
q8_function_prior.json           0.00e+00   130 leaves
```

`verify_worklog.py`: **68/68** checks. Figures: all 5 regenerated.

**Interpretation.** [measured]

- Every scientific number reproduces **bit-for-bit**, not merely within
  tolerance. The 1D Poisson study is deterministic on this stack.
- Two `DIFF` flags in the first pass were metadata only:
  `config.datasets 20→30`, `config.workers 21→16`, and an extra
  `config.out` key. No result leaf moved.
- **Bug found and fixed.** `run_study.py` merged `--skip` runs into existing
  files with `prev.update(results)`, which overwrote `config`. A file could
  therefore advertise the config of the last partial run while holding data
  from an earlier full run. It now writes a `provenance` list recording which
  invocation produced which parts, and keeps `config` as the latest invocation.
  Verified by regenerating `study_results.json` (a clean full run) and
  `study_results_sigmay001.json` (merged `part_d` only): both still match the
  baseline exactly and now carry correct provenance.
- Timing is the only thing that moved materially (full sweep 184–204 s here vs
  428 s recorded). That is machine load, not results.
- `study_results_sigmay01.json` is an exact duplicate of the current
  `study_results.json`, left over from an earlier run. It is stale, is not
  regenerated by any documented command, and is excluded from the audit's
  expected-output list. Do not use it.

**Decision.** D012.

**Next.** Re-run `reproduce_all.py` + `compare_results.py` after any change
that touches `core.py`, a training loop, or a saved result. The audit is now
the gate, not a one-off.

---

## 6. Artefact index

| Path | Contents |
|---|---|
| `NOTES.md` | Theory, proof, measured tables, framing, reviewer objections, writing checklist |
| `ROADMAP.md` | Consolidated findings table, six-step argument, falsifiers, priority order |
| `README.md` | Reproduction instructions |
| `experiments/reproduce_all.py` | Full audit: snapshot, run every script, diff every numeric JSON leaf |
| `experiments/compare_results.py` | Expected-output diff with an mtime guard (a stale file cannot pass by matching itself) |
| `experiments/results/baseline/` | Pre-audit snapshot used as the reference for the diff |
| `experiments/results/repro_logs/` | Per-command stdout from the audit |
| `experiments/results/repro_summary.json` | Audit summary: exit codes, timings, leaf-by-leaf diff |
| `experiments/results/compare_report.json` | Clean expected-output diff |
| `experiments/core.py` | MLP, PINN trainer, GGN/Laplace, Jacobians, nonlinear sampling, `τ` |
| `experiments/run_study.py` | Parts A–E, CLI-configurable |
| `experiments/make_figures.py` | `fig1`–`fig4` from JSON |
| `experiments/summarise.py` | Console summary, fits the exponent |
| `experiments/second_order.py` | Q1: 1st vs 2nd order push-forward, null-space split, rank grid, calibration |
| `experiments/diag_rank.py` | Jacobian spectrum: decay rate, participation ratio, tolerance sensitivity |
| `experiments/q7_complexity.py` | Q7: effective dimension vs spatial frequency of the field |
| `experiments/q8_function_prior.py` | Q8: H¹ prior (no effect), null-space overlap, oracle positive control |
| `experiments/verify_worklog.py` | Cross-checks every number quoted here against the JSON (68/68 pass) |
| `experiments/results/study_results.json` | A, B, C, D(`σ_y=0.01`), E; `provenance` records the invocation |
| `experiments/results/study_results_sigmay001.json` | D at `σ_y=0.001` |
| `experiments/results/study_results_sigmay01.json` | **stale duplicate** of the current full run; not regenerated, do not use |
| `experiments/results/second_order_results.json` | Q1a–Q1d |
| `experiments/results/diag_rank.json` | Spectrum records: init, two trained seeds, output Jacobian |
| `experiments/results/q7_complexity.json` | `k`=1/2/4/8/16 at width 16 |
| `experiments/results/q7_w32.json` | `k`=4/8/16 at width 32 |
| `experiments/results/q7_w64.json` | `k`=8/16 at width 64 |
| `experiments/results/q8_function_prior.json` | λ sweep, null-space overlap, oracle PPC, oracle calibration |
| `experiments/results/fig1_validity_radius.png` | `τ(α)` with fitted exponent; covariance error |
| `experiments/results/fig2_contraction.png` | `τ` and std ratios vs prior |
| `experiments/results/fig3_reliability.png` | Coverage vs nominal |
| `experiments/results/fig4_ppc.png` | Residual PPC vs posterior scale |
| `experiments/results/fig5_second_order.png` | `τ_k` slopes, covariance error, Jacobian spectrum |

---

## 7. Reproduction

```bash
pip install torch numpy matplotlib

# smoke test (~2 min)
python experiments/run_study.py --quick

# full sweep (~7 min on 16 workers)
python experiments/run_study.py --steps 2500 --n-int 120 --datasets 30 --workers 16

# PPC only (~80 s)
python experiments/run_study.py --skip a b c d --steps 2500 --n-int 120

# low-noise calibration (~3 min)
python experiments/run_study.py --skip a b c e --out study_results_sigmay001.json \
    --datasets 20 --calib-priors 0.05 0.2 --sigma-y 0.001 --steps 2500 --n-int 120

python experiments/make_figures.py
python experiments/summarise.py

# Q1: second-order push-forward (~3 min)
python experiments/second_order.py --steps 2500 --n-int 120 --workers 12 --datasets 20
python experiments/diag_rank.py

# Q7: effective dimension vs task complexity (~1 min)
python experiments/q7_complexity.py --modes 1 2 4 8 16 --n-int 240
python experiments/q7_complexity.py --modes 8 16 --width 64 --steps 8000 --out q7_w64.json

# Q8: function-space prior / oracle control (~5 min)
python experiments/q8_function_prior.py --steps 2500 --n-int 120 --workers 10 --datasets 12

python experiments/verify_worklog.py
```

Environment this was run in: Python 3.13.6, torch 2.8.0+cpu, numpy 2.2.6,
float64, CPU only.

---

## 8. Standing caveats

Carry these into any draft. They are the difference between a paper and a
retraction.

1. **One PDE, one architecture family.** 1D Poisson, tanh MLP. Not a law.
2. **`σ_prior` is held fixed across widths**, which is not NTK
   parameterisation and flatters the width trend (Q3).
3. **One seed per configuration.** No error bars anywhere (Q2).
4. **The GGN is not the Hessian.** All posteriors here are Gauss–Newton
   approximations. Say so.
5. **"Calibrated" means frequentist coverage on synthetic data**, not Bayesian
   calibration and not real-detector behaviour.
6. **No gravitational-wave content.** None. A 1D Poisson result does not
   transfer because it sounds like LIGO.
7. **The Q7 large-complexity points are not fully fit.** `k=8` is at 10% and
   `k=16` at 34% of signal amplitude, so the rank 48 for `k=16` is a lower
   bound, not a measured asymptote.
8. **The Q8 oracle prior is a control, not a method.** It projects onto
   `null(J_res)` computed at the MAP, i.e. it uses the data. It exists to
   localise the failure, and must never be presented as a usable prior.
