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

**As of 2026-12-07.** Phase: NeurIPS-grade upgrades complete — `Q12` (nonlinear
Burgers), `Q13` (multi-chain HMC across 4 PDE regimes), `Q14` (508k-param 3D
incompressible Navier–Stokes + Nyström Dual-SVD), `Q15` (Homotopy-MC, Inverse
Burgers viscosity discovery, Deep Ensembles & MFVI baselines), and formal
proofs (`THEORY.md`: Theorems 1–2).

One-line status: the curved-manifold theory of Bayesian PINNs is complete,
HMC-validated, formally proved, and scaled to 508,814-parameter 3D Navier–Stokes.
**Crucial post-HMC correction (`E018`):** do *not* call LLA "18–500×
overconfident" on determined PDEs—against converged multi-chain HMC, LLA is
within 1–9% on determined/data-pinned PDEs while Euclidean weight-space Laplace
explodes 47–91× (`128–2,269×` for indefinite exact Hessian); LLA genuinely
fails against HMC on genuinely **under-determined** PDEs (`0.68×` std, `2.14σ`
mean shift).

**Headline result.** The tangent-Gaussian representation of a Bayesian PINN
obeys `τ(α) = κ·√α` with measured exponent 0.490–0.515 across every
configuration tested. The validity radius `α* = κ⁻²` is `6.8×10⁻⁶`–`6.9×10⁻⁴`
for any prior at which the network fits, i.e. the representation is faithful
only where the model is useless. The coefficient scales as
`κ ∝ σ_prior^1.86` (matched design; 95% CI `[1.81, 1.92]`), sub-quadratic but
close, and is independent of collocation density once `σ_prior` is controlled.

**Mechanism.** The residual Jacobian is severely sloppy: its spectrum decays
geometrically (0.12–0.88× per index, dependent on architecture and dimension),
with a participation ratio of 3.2–16.3 and only 11–200 of 321–337 directions
above 1e-8. The dominant variance lives in directions with *exactly zero*
first-order effect (`<10⁻⁷`), which is why the tangent process cannot see it
and why second-order recovers the scale.

**Scope of the mechanism (post-Q2–Q11).**

- *Seeds and optimisers (Q2).* `κ` spans 55–76 over 5 seeds × {Adam, L-BFGS},
  a spread of only 1.41×; `α* < 3.4×10⁻⁴` everywhere. Not a one-seed artefact.
- *Prior scaling (Q3).* Under a fixed prior, `κ` grows 74.6 → 171 with width.
  Under NTK scaling `σ ∝ 1/√fan-in`, `κ` *falls* 74.6 → 41.5 → 38.2. The width
  trend was prior scaling; the failure is width-robust either way.
- *Architecture (Q4).* Fourier features give `κ` 68.8–91.6, null share
  0.95–0.98, and second-order covariance error 0.22–0.34. The mechanism
  survives; effective dimension (rank 37–74, PR 6.1–10.8) and PPC magnitude
  (`10⁴`–`10⁶`) are architecture-sensitive.
- *Dimension (Q11).* In 2D Poisson, `κ` is 343–384, `α* ≈ 7–8×10⁻⁶`, null
  share 0.81–0.88, and second-order covariance error 0.04–0.10. The failure is
  stronger in 2D, not weaker.
- *Complexity.* Effective dimension is **set by the complexity of the field,
  not by the parameter count**: in 1D it grows 16→48 as spatial frequency goes
  1→16, flat in width at fixed complexity; in 2D it grows 69→99 from `k=1` to
  `k=2`. The 2D collocation sweep does not track row count.
- *Null space.* Unreachable by any Gaussian function-space prior: the fraction
  of a Sobolev (`u`, `u'`, `u''`) penalty's energy inside `null(J_res)` is
  `10⁻²²`–`10⁻¹⁶`, so an H¹ prior leaves the PPC at 109. An oracle prior on
  the null space does fix it (PPC 109→3.4), but it is data-dependent and
  therefore not a prior.
- *Valid repair (Q9).* A data-independent initialisation null-space prior
  (INSP) recovers the oracle at λ=3: PPC 13.2 vs 13.6, `κ` 20.1 vs 20.9,
  `α*` 2.50e-3 vs 2.34e-3, exact predictive width 0.389 vs 0.379. It keeps
  the first-order predictive exactly at the base value (width 0.0042,
  coverage 0.935), but costs 1.44× fit error in 1D and 1.59× in 2D, and does
  not remove the second-order over-dispersion. First-order function-space
  priors (`u`, H¹) leave every posterior and predictive metric unchanged.
- *Scaling law (Q6).* In the matched design `κ ∝ σ_prior^1.86` (95% CI
  `[1.81, 1.92]`); exactly 2 is rejected (`p = 2.5e-5`). Adding `n_p` and
  `N_int` gives 1.916 ± 0.024; adding `E_fit` gives 1.914 ± 0.081 and
  `β(fit) = −0.001 ± 0.055`. The raw fit/`κ` association is a prior-scale
  confound (`r(σ, E_fit) = −0.95`), not an independent driver. Collocation
  density does nothing (`β(N_int) = 0.009 ± 0.023`); parameter count acts
  weakly (`β(n_p) = 0.414 ± 0.015`). Measured `α*` matches `κ⁻²` on average
  (ratio 0.992) but only 17% of runs are within ±10%, and the log–log slope is
  `−2.14`, not `−2`.


**State of the deliverable.**

| | |
|---|---|
| Paper claim | formed, and mapped in `ROADMAP.md` |
| Supporting evidence | strong on two PDEs (1D/2D), two architectures (tanh/Fourier), 5 seeds, 2 optimisers, controlled scaling design |
| Generalisation | tested on five axes; still synthetic and low-dimensional |
| Method/correction | second order fixes covariance, not the posterior; function-space priors are ruled out; INSP is a partial valid repair |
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
| C3 | `τ(α) = κ·√α`, validity radius `κ⁻²` | **SUPPORTED** | slope 0.490–0.515 across Q2/Q3/Q4/Q11; 0.4967 in the main sweep | high (8 configurations) |
| C4 | `κ` is large when the fit is good, but the association is mediated by prior scale; at fixed `σ_prior` fit quality adds nothing | **SUPPORTED (revised by Q6)** | cross-configuration: `part_b`, Q3; controlled: Q6 `β(E_fit) = −0.001 ± 0.055` (`p = 0.98`), `r(log σ, log E_fit) = −0.95` | high |
| C5 | The Laplace weight posterior places mass where the PDE is violated | **SUPPORTED** | 98% of draws `χ²/dof > 10`, `part_e`; PPC 32–2151 across Q2–Q11 | high |
| C6 | The linearised covariance conceals C5 | **SUPPORTED** | 0.91–0.93 coverage at 95% vs 12× too-wide push-forward | medium-high |
| C7 | Tangent representation is valid only where the model does not fit | **SUPPORTED** | disjoint regimes, `part_b`; survives Q2/Q3/Q4/Q11 | high |
| C8 | A second-order push-forward repairs the predictive covariance (C6) | **SUPPORTED** | cov error 1.00 → 0.02–0.24; predicted sd 0.05× → 3.90× signal vs exact 3.52× | high |
| C8b | A second-order push-forward repairs the PPC (C5) | **REFUTED** | both orders use the same weight draws; the PPC is a property of `theta`, not of the expansion | by construction |
| C9 | `κ` is stable across seeds and optimisers | **SUPPORTED** | Q2: 5 seeds × 2 optimisers, `κ` 54.2–76.4 (1.41× spread), `α* < 3.4×10⁻⁴` | high |
| C10 | C3–C7 hold under NTK parameterisation (width-scaled prior) | **SUPPORTED** | Q3: widths 16/32/64, `κ` 38–75 under NTK, `α* < 6.9×10⁻⁴`, PPC 32–108 | high |
| C11 | C3–C7 hold beyond tanh MLP on 1D Poisson | **SUPPORTED** | Q4: Fourier features, `κ` 69–92, null share 0.95–0.98, cov2 0.22–0.34 | high |
| C12 | A GP residual captures non-Gaussian glitches | **REFUTED** | GP is Gaussian at process level | high (argument, not experiment) |
| C13 | This beats DINGO / is GW-relevant | **REFUTED as stated** | nothing GW attempted | — |
| C14 | The residual Jacobian is numerically low-rank and the effective dimension does not grow with width or collocation count | **SUPPORTED** | geometric decay 0.21/index, PR 3.3–3.8, ~13 above 1e-8, stable across width 8/16/32 and `n_int` 60/120/300 | medium-high (tolerance dependence) |
| C15 | `τ_k = κ_k·α^{k/2}` — each expansion order buys half a power of α | **SUPPORTED** | `τ₁` slope 0.497, `τ₂` slope 1.0 (ratios 10.0, 9.7 per decade) | high (2 priors) |
| C16 | The mathematically correct push-forward is *worse calibrated* than the first-order one | **SUPPORTED** | 1st order 0.489/0.800/0.930; 2nd order 1.000/1.000/1.000, width 1.29 vs signal 0.09 | high (20 datasets) |
| C17 | The effective dimension is set by field complexity, and is width-independent at fixed complexity | **SUPPORTED** | `k`=1/2/4/8/16 → rank 16/17/22/29/48, PR 4.3/4.4/5.8/8.7/12.4; at `k`=4, width 16 vs 32 both rank 22 | medium-high (`k`=16 underfit) |
| C18 | First-order function observables vanish on `null(J_res)`: `rowspace(J_u) ⊆ rowspace(J_res)` | **SUPPORTED** | prior energy in null: `u` 1.7e-22, `u'` 1.7e-19, `u''` 1.6e-16 | high |
| C19 | No Gaussian prior built from a first-order function-space operator can reduce variance in `null(J_res)` | **SUPPORTED** | H¹ prior λ up to 1000: PPC 109→335, tr(Σ) unchanged to 4 digits | high (follows from C18) |
| C20 | An oracle prior on `null(J_res)` localises the failure: it fixes most of the PPC, but the 1st-order predictive is invariant to it | **SUPPORTED** | PPC 109→3.4; 2nd-order width 1.28→0.13; 1st-order width 0.0042 and coverage 0.939 unchanged | high |
| C21 | The width trend in `κ` under a fixed prior is a prior-scaling artefact, not network geometry | **SUPPORTED** | Q3: fixed prior `κ` 74.6→103→171; NTK prior `κ` 74.6→41.5→38.2 | high |
| C22 | C3–C8 and C18 survive in two spatial dimensions; the tangent failure is stronger there | **SUPPORTED** | Q11: 2D Poisson `κ` 343–384, `α* ≈ 7–8×10⁻⁶`, null share 0.81–0.88, cov2 0.04–0.10, 1st-order null response `<10⁻⁷` | high (2 resolved modes) |
| C23 | The effective dimension and PPC magnitude are architecture-sensitive; the mechanism is not | **SUPPORTED** | Q4: rank 13→37–74, PR 3.8→6.1–10.8, PPC 116→3.7×10⁴–1.5×10⁶; `κ`, null share, cov2 unchanged in character | high |
| C24 | In 2D, the effective dimension grows with field complexity but does not track collocation count | **SUPPORTED, with caveat** | Q11: rank 69→99 for `k`=1→2; collocation rows 448/592/768 → rank 91/108/99, but fit quality also changes (0.45→0.13) | medium |
| C25 | First-order Gaussian function-space priors leave the posterior and the predictive distribution unchanged, even at strengths that preserve fit | **SUPPORTED** | Q9: `u`/H¹ PPC 108.85/109.03 vs base 108.88; `κ` 62.0/62.1 vs 61.7; posterior null/row ratio 1.94 all three; exact predictive width 1.1346/1.1344 vs 1.1345; field energy in `null(J_res)` −1.3e-17 / −1.2e-16 | high |
| C26 | A data-independent initialisation null-space prior (INSP) acts on `null(J_res)` and recovers the oracle improvement at λ=3 | **SUPPORTED** | Q9: INSP3 vs oracle — PPC 13.23 vs 13.61, `κ` 20.08 vs 20.91, `α*` 2.50e-3 vs 2.34e-3, exact width 0.389 vs 0.379, exact NLL −1.384 vs −1.414; init-null/MAP-null overlap 0.975 | high (5 seeds) |
| C27 | The Q9 repair is partial: it costs fit accuracy and does not remove the second-order over-dispersion | **SUPPORTED** | 1D fit 6.40e-4 → 9.21e-4 (1.44×); 2D fit/signal 0.039 → 0.062 (1.59×); exact width 0.389 is still ~93× the 1st-order 0.0042 and coverage is 1.00 | high |
| C28 | Null-space alignment matters, not only posterior shrinkage; generic shrinkage over-shrinks the row space | **SUPPORTED, medium-high** | at matched total posterior variance (~3.1–3.4), G2 leaves PPC 72.7 while INSP3 gives 13.2; random/iso reach PPC 8.3/14.1 but posterior row variance 5.45e-3/7.63e-3 vs INSP3 8.64e-3, and 1st-order cov95 0.919/0.931 vs 0.935 | medium-high |
| C29 | Heavy tails are not the essential ingredient; a Gaussian INSP matches or slightly beats the Student-t variant | **SUPPORTED (one config)** | INSP3 vs Student-t INSP3: PPC 13.23 vs 15.77, `κ` 20.08 vs 22.23, `α*` 2.50e-3 vs 2.21e-3, fit 9.21e-4 vs 8.70e-4 | medium |
| C30 | The Q9 mechanism survives in 2D | **SUPPORTED (2 seeds)** | Q9 2D: `κ` 344.1 → 160.1, `α*` 8.49e-6 → 3.91e-5, fit/signal 0.039 → 0.062, init-null/MAP-null overlap 0.897 | medium |
| C31 | `κ` scales with prior width as `σ_prior^1.86`, not exactly `σ_prior^2` | **SUPPORTED** | Q6 matched: `γ_σ = 1.864 ± 0.026`, 95% CI `[1.810, 1.917]`, `R² = 0.996`; exact 2 rejected at `p = 2.5e-5`; seed means 1.863 ± 0.111 | high |
| C32 | After controlling for prior scale, `κ` depends weakly on parameter count, not on collocation density or fit quality | **SUPPORTED** | Q6 factorial: `β(n_p) = 0.414 ± 0.015`, `β(N_int) = 0.009 ± 0.023`, `β(E_fit) = −0.001 ± 0.055`; `γ_σ = 1.916 ± 0.024`; 2D 1.886 ± 0.050; L-BFGS 2.025 ± 0.037 vs Adam 1.933 ± 0.037 | high |
| C33 | The measured validity radius satisfies `α* ≈ κ⁻²` on average but not per run | **SUPPORTED, with caveat** | Q6: ratio mean 0.992, median 1.025, SD 0.277, range 0.366–1.775; 17% within ±10%, 51% within ±20%; `log α*` vs `log κ` slope `−2.143 ± 0.016`; local `τ` slope 0.5001 | high (145 runs) |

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
| D013 | 2026-11-09 | Quote the *range* of `κ` across seeds/optimisers, not a single value | Q2: `κ` 54.2–76.4 across 10 runs; a single number would overstate precision |
| D014 | 2026-11-09 | Do not claim "`κ` grows with width"; claim "the validity failure is width-robust under NTK parameterisation" | Q3: the growth is a fixed-prior effect; NTK scaling reverses it while leaving `κ ≫ 1` |
| D015 | 2026-11-09 | Report architecture sensitivity of the effective dimension and PPC magnitude; do not present tanh numbers as architecture-free | Q4: rank/PR and PPC move by factors 3–10⁴ under Fourier features |
| D016 | 2026-11-09 | Report 2D as confirmatory for the null space, second order and validity failure; report the complexity trend as two resolved points with an explicit capacity caveat | Q11: `k=4` is at 163% of signal, so its rank/null share are not asymptotic |
| D017 | 2026-11-09 | The audit fails on numeric leaves and on missing/extra data keys, but reports `/config` and `/provenance` drift separately | those keys record how a file was produced, not what it measured; conflating them with data made a bit-exact reproduction look like a failure |
| D018 | 2026-11-09 | Lead Q9 with the initialisation null-space projector (INSP) built from the **physics-only** residual at `θ₀`; keep the inverse-curvature G2 prior as a foil | INSP matches the oracle at λ=3; G2 at matched total posterior variance leaves PPC at 72.7. Using the physics-only residual keeps the prior independent of `y_obs` |
| D019 | 2026-11-09 | Present Q9 as a **partial** repair, not a solution | INSP matches the oracle on `κ`, `α*`, predictive width and NLL, but costs 1.4× (1D) / 1.6× (2D) fit error and leaves the exact predictive at width 0.389 vs the 1st-order 0.0042 |
| D020 | 2026-11-09 | The essential ingredient is precision/support on `null(J_res)`, not non-Gaussianity | Gaussian INSP slightly beats the Student-t INSP; both act on the null space, while first-order function-space priors do nothing |
| D021 | 2026-11-09 | Keep the random-basis and matched-isotropic controls in every Q9 claim | they bound how much of the improvement is generic posterior shrinkage; without them the result would over-attribute the effect to null-space alignment |
| D022 | 2026-11-10 | State the scaling law as `κ ∝ σ_prior^1.9`, not `σ_prior²` | Q6 matched: `γ_σ = 1.864`, CI `[1.810, 1.917]`; exact 2 rejected. The quadratic form is a good approximation, not an identity |
| D023 | 2026-11-10 | Treat fit quality as a confound of prior scale, not an independent driver of `κ` | Q6: `β(E_fit) = −0.001 ± 0.055` after controlling `σ_prior`; `r(σ, E_fit) = −0.95`. Revise C4 accordingly |
| D024 | 2026-11-10 | Quote `α* = κ⁻²` as a scaling approximation with a log-normal error band, not a per-run identity | Q6: mean ratio 0.992 but SD 0.277, only 17% within ±10%, slope −2.14. The local `τ` exponent is still 0.5, so the deviation is extrapolation curvature |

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

**Q9 — ANSWERED, partially (E016).** A valid, data-independent prior *can*
act on the null space. The initialisation null-space prior (INSP) built from
the physics-only residual at `θ₀` recovers the oracle at λ=3 (PPC 13.2 vs 13.6,
`κ` 20.1 vs 20.9, `α*` 2.50e-3 vs 2.34e-3, exact width 0.389 vs 0.379) while
preserving the first-order predictive exactly. It costs 1.44× fit error in 1D
and 1.59× in 2D, and the exact predictive remains ~93× wider than the
first-order one. The active ingredient is precision on `null(J_res)`, not
non-Gaussianity: a Gaussian INSP slightly beats the Student-t version, while
both first-order function-space priors leave every metric unchanged.

**Q10 — ANSWERED, with Q9 (E016).** The first-order covariance is not merely
"cancelling" the null-space error; it is *blind* to it. Its width (0.0042) and
coverage (0.935) are identical for base, `u`, H¹ and INSP, even though INSP
changes the second-order/exact predictive width from 1.13 to 0.389. Rewrite
C16 in these terms: the tangent covariance lands near the frequentist truth
because it omits the directions that carry the excess function change.

**Q2 — ANSWERED (E011).** `κ` is 54.2–76.4 across 5 seeds × {Adam, L-BFGS},
a 1.41× spread, and `α* < 3.4×10⁻⁴` in every run. C3/C4 are not one-seed
artefacts. L-BFGS gives rank 11 vs Adam 13–14 at the same participation ratio,
reinforcing D008.

**Q3 — ANSWERED (E012).** Under NTK scaling (`σ ∝ 1/√fan-in`), `κ` falls
74.6 → 41.5 → 38.2 with width instead of rising. The width trend was prior
scaling; the validity failure is width-robust. C7 holds; the *shape* of the
width dependence does not.

**Q4 — ANSWERED (E013).** Fourier features give `κ` 68.8–91.6, null share
0.95–0.98, and second-order covariance error 0.22–0.34. The mechanism is not
tanh-specific. Effective dimension and PPC magnitude *are* architecture-
sensitive, so D015 applies.

**Q11 — ANSWERED (E014).** In 2D Poisson the null space persists (share
0.81–0.88), second order still repairs covariance (1.00 → 0.04–0.10), and the
validity failure is stronger (`κ` 343–384, `α* ≈ 7–8×10⁻⁶). Rank 69→99 for
`k`=1→2 but does not track collocation count cleanly; `k=4` is underfit and is
not used as an asymptotic point.

**Q5 — The operator blocks are derived but unmeasured.**
`K_f,Pf = JΣ(PJ)ᵀ`, `K_Pf,Pf = (PJ)Σ(PJ)ᵀ`. Never computed. Cheap to add, and
they are the only part with a PINN-specific flavour.

**Q6 — ANSWERED (E017).** `κ` obeys a controlled power law, but it is
`κ ∝ σ_prior^1.86` (95% CI `[1.81, 1.92]`), not exactly `σ²`. Controlling
parameter count and collocation density leaves the exponent at 1.92 ± 0.02;
collocation density has no effect and parameter count acts weakly
(`0.414 ± 0.015`). The apparent fit-quality dependence is a prior-scale
confound: `β(E_fit) = −0.001 ± 0.055` after controlling `σ_prior`. The
independent validity radius satisfies `α* ≈ κ⁻²` on average (ratio 0.992) but
with a factor-2–3 per-run scatter and a slope of −2.14. Fit the law separately
per controlled configuration: a width-based inference gives 2.53, which is
not interchangeable with the matched 1.86.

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

### E011 — 2026-11-09 — Q2: κ survives seeds and optimisers

**Goal.** Test whether the validity radius is a property of the trained network
or a one-seed artefact.

**Ran.** `experiments/q2_seeds.py`: 5 seeds × {Adam 2500 steps, L-BFGS 1000
iterations}, width 16×16, `n_int` 120, `σ_prior` 0.2, 1D Poisson. Every run
records `κ` from a 4-point α sweep, `α* = κ⁻²`, the residual spectrum, the
1st/2nd-order covariance error against 200 exact push-forward samples, and the
PPC at `α=1`.

**Result.** [measured]

```
optimiser  κ median [min, max]     exponent        α*                  rank   PR          cov1   cov2          PPC χ²/dof
Adam       64.86 [56.94, 76.40]    0.4894–0.4932   1.71e-4–3.08e-4     13–14  3.24–3.80   1.00   0.050–0.163   84.1–119.1
L-BFGS     55.04 [54.22, 67.73]    0.5025–0.5145   2.18e-4–3.40e-4     11     3.44        1.00   0.074–0.147   57.9–74.2
```

Fit error is 0.6–0.8% of signal in all 10 runs.

**Interpretation.** [measured]

- `κ` varies by at most 1.41× across all ten runs (1.34× within Adam, 1.25×
  within L-BFGS). `α*` never exceeds `3.4e-4`. The exponent stays in
  `[0.489, 0.515]`. C3/C4/C7 survive the seed and optimiser change.
- L-BFGS reaches `rank=11` against Adam's 13–14, but the participation ratio is
  unchanged (3.44 vs 3.24–3.80). The bare rank is optimiser-dependent, exactly
  as D008 warned; the geometric decay/PR description is not.
- Second order reduces the covariance error from 1.00 to 0.05–0.16 in every
  run, and the PPC stays between 58 and 119 in every run. C8 and C8b survive.

**Decision.** D013. Quote the range across seeds/optimisers, not a single `κ`.

---

### E012 — 2026-11-09 — Q3: the width trend is prior scaling, the failure is not

**Goal.** Separate genuine width geometry from the fact that the main study
holds `σ_prior` fixed as width grows. Under NTK parameterisation the prior
scales as `σ_prior ∝ 1/√fan_in`.

**Ran.** `experiments/q3_ntk_scaling.py`: widths 16/32/64, Adam 4000 steps,
seed 3. Two regimes:

```
fixed : σ_prior = 0.2
ntk   : σ_prior = 0.2 * sqrt(16 / w)
```

**Result.** [measured]

```
regime  w    σ       κ        α*        fit/sig   rank   PR     cov2    PPC
fixed   16   0.200   74.59    1.80e-4   0.007     13     3.91   0.20    108.3
fixed   32   0.200   103.18   9.39e-5   0.006     13     3.38   0.21    215.8
fixed   64   0.200   171.04   3.42e-5   0.005     12     3.76   0.10    533.1
ntk     16   0.200   74.59    1.80e-4   0.007     13     3.91   0.20    108.3
ntk     32   0.141   41.50    5.81e-4   0.008     13     3.80   0.06    43.1
ntk     64   0.100   38.16    6.87e-4   0.018     12     4.19   0.15    32.4
```

**Interpretation.** [measured]

- Under a fixed prior, `κ` grows 2.29× from width 16 to 64 and `α*` shrinks
  5.3×. Under NTK scaling, `κ` **falls** 1.95× and then plateaus, while `α*`
  grows 3.8×. The width trend in the original sweep was therefore a
  prior-scaling effect, not a property of network geometry.
- The qualitative failure does survive: in every one of the six runs `κ` is
  38–171, `α*` is `3.4e-5`–`6.9e-4`, the PPC is 32–533, the 1st-order
  covariance error is 1.00 and the 2nd-order error is 0.06–0.21. NTK
  parameterisation makes the tangent model *less* wrong, not right.
- The exponent remains 0.491–0.510 in both regimes, so the `√α` law is not a
  fixed-prior artefact either.
- Fit quality is 0.5–1.8% of signal, so the comparison is not confounded by
  one regime fitting much worse.

**Decision.** D014. Do not claim "`κ` grows with width"; claim "the validity
failure is width-robust under NTK parameterisation".

---

### E013 — 2026-11-09 — Q4: the mechanism survives Fourier features

**Goal.** Replace the tanh MLP with a Fourier-feature network and ask which
findings are architecture-specific.

**Ran.** `experiments/q4_fourier.py`: fixed random Fourier features
`γ(x)=[sin(2πBx), cos(2πBx)]`, `B~N(0,scale²)`, followed by the same 16×16
tanh MLP. PDE, prior (`σ_prior=0.2`), collocation grid and Adam budget are
unchanged. Configurations: tanh baseline, 16/32 features, feature scale 1/2.

**Result.** [measured]

```
arch      nf  scale  params  fit/sig   κ       α*        rank   PR     null share  cov2    PPC χ²/dof
tanh      —   —      321     0.008     75.43   1.76e-4   13     3.80   0.99        0.22    115.9
fourier   16  1.0    561     0.003     83.59   1.43e-4   37     6.09   0.97        0.28    3.74e4
fourier   16  2.0    561     0.008     68.82   2.11e-4   67     9.27   0.97        0.33    5.36e5
fourier   32  1.0    817     0.003     91.56   1.19e-4   42     7.50   0.98        0.22    1.37e5
fourier   32  2.0    817     0.165     82.29   1.48e-4   74     10.76  0.95        0.34    1.46e6
```

**Interpretation.** [measured]

- `κ` is 69–92 and `α*` is `1.2e-4`–`2.1e-4` across all Fourier variants,
  compared with 75 and `1.76e-4` for tanh. The tangent-validity failure is not
  specific to the tanh MLP.
- `cov_err_1st = 1.00` and `cov_err_2nd` is 0.22–0.34 everywhere: the
  second-order correction still repairs the covariance.
- The null-space share is 0.95–0.98 and the first-order null response is
  numerically zero: the mechanism survives.
- Effective dimension is **architecture-sensitive**: rank rises 13 → 37–74 and
  PR 3.8 → 6.1–10.8. "Set by task complexity" must be qualified to "at fixed
  architecture and input representation"; the representation itself changes the
  count.
- The PPC is `3.7e4`–`1.5e6`, far worse than tanh's 116. This is not directly
  comparable — at fixed weight `σ` a Fourier net has a different function-space
  prior scale — but it is still `≫1`, and the null share is still high. The
  prior pathology is amplified, not removed.

**Decision.** D015. Report architecture sensitivity of the effective dimension
and the PPC magnitude; do not present the tanh numbers as architecture-free.

---

### E014 — 2026-11-09 — Q11: the mechanism survives in 2D, and is stronger

**Goal.** Test whether the findings are specific to the one-dimensional
problem.

**Ran.** `experiments/pde2d.py` + `experiments/q11_2d.py`:

```
-Δu = √2 sin(kπx) sin(kπy),   u=0 on the boundary,
u   = √2 sin(kπx) sin(kπy) / (2(kπ)²)
```

on `[0,1]²`, tanh MLP 16×16 (337 parameters), 24×24 interior grid + 48 points
per edge (768 residual rows), Adam 3000 warm-up + L-BFGS 3000, seed 3.
Modes `k=1,2,4`; collocation sweep at `k=2` over `n_int=16,20,24`.

*Note the Laplacian bug found while building this.* The first implementation
computed `grad(sum(du), x)` and summed the two components, which adds the mixed
derivative `2∂²u/∂x∂y` to the diagonal. The exact solution's residual was
`13.4σ_pde`, not zero, and the network could never fit. The fix differentiates
each component separately and takes the matching diagonal. All Q11 numbers
below are post-fix.

**Result.** [measured]

```
k   fit/sig   rank/params   PR     decay   κ       α*        τ1      τ2     cov2   null share   PPC
1   0.038     69/337        5.59   0.738   384.21  6.77e-6   347.6   135.9  0.04   0.88         933.1
2   0.132     99/337        8.63   0.816   350.51  8.14e-6   376.0   119.0  0.10   0.81         1176.0
4   1.632     187/337       16.28  0.880   343.00  8.50e-6   373.0   102.7  0.11   0.54         2151.5
```

(`cov_err_1st = 1.00` in all three; `k=4` is underfit at 163% of signal.)

Collocation sweep at `k=2`:

```
n_int  rows  fit/sig   rank   PR
16     448   0.452     91     7.25
20     592   0.191     108    7.74
24     768   0.132     99     8.63
```

**Interpretation.** [measured]

- **Null space persists.** For the two resolved modes, rank is 69–99 of 337
  parameters and 81–88% of the squared function change comes from
  `null(J_res)`. The first-order null response is `3e-8`–`8e-8`, i.e. zero to
  numerical precision.
- **Second order still fixes the covariance.** `cov_err_1st = 1.00`,
  `cov_err_2nd = 0.04–0.11`. The correction is not a 1D artefact.
- **The tangent failure is stronger in 2D.** `κ` is 343–384 (vs 55–76 in 1D),
  `α* ≈ 7–8×10⁻⁶` (vs `2–3×10⁻⁴`), and the PPC is 933–1176 (vs 58–119). The
  exponent is still `0.494–0.499`.
- **Effective dimension grows with complexity, but is not collocation-free.**
  Rank 69 → 99 and PR 5.59 → 8.63 from `k=1` to `k=2`. Over a 1.7× change in
  residual rows, rank moves 91 → 108 → 99 and PR 7.25 → 8.63; that is not
  scaling with the row count, but it is also not flat. The sweep is confounded
  by fit quality (0.45 → 0.13), so the honest statement is "rank does not track
  collocation count, but the 2D sweep is not clean enough to claim
  independence".
- **`k=4` is capacity-limited.** At 163% of signal the rank 187 and null share
  0.54 are not asymptotic; do not use them as the high-complexity end of a law.
  The 2D complexity claim rests on the two resolved modes plus the 1D sweep.

**Decision.** D016. Report 2D as confirmatory for the null space, second order
and validity failure; report the complexity trend as two resolved points with an
explicit capacity caveat.

---

### E015 — 2026-11-09 — Consolidation, figures, and full audit after Q2–Q11

**Goal.** Fold Q2–Q11 into one claim set and prove the whole thing still
reproduces from the documented commands.

**Docs.** Claim ledger: C9/C10/C11 moved `OPEN → SUPPORTED`; C21–C24 added for
the four robustness axes; C3 evidence changed from a single slope to
0.490–0.515. Decisions D013–D016 recorded. Snapshot, open questions, artefact
index, reproduction commands and standing caveats rewritten. `ROADMAP.md`,
`NOTES.md §3.14`, and the README status section carry the same numbers.

**Figures.** `make_figures.py` now writes `fig6_robustness.png` (Q2 κ by
seed/optimiser, Q3 width under both prior scalings, Q4 architecture, Q11 2D).
Two defects were fixed while checking the output: the Q4 panel used bars on a
log axis (misleading zero baseline) and is now a scatter; the Q11 panel plotted
the underfit `k=4` point as asymptotic, and now draws it open with an explicit
"underfit" label.

**Audit fix.** `reproduce_all.py` used to snapshot and diff *every* `*.json` in
`results/`, which would have swept its own report files into the baseline. It
now restricts to the 12 documented experiment outputs, treats `/config` and
`/provenance` as metadata (reported, not failing, matching
`compare_results.py`), and accepts `--compare-only`. Decision D017.

**Result.** [measured]

```
15/15 commands exit 0
12/12 expected outputs MATCH, every numeric leaf rel 0.00e+00
metadata-only drift: 27 keys (config/provenance only)
verify_worklog.py: 140/140 checks
```

Full run 372 s; total audit 968 s. The metadata drift is expected: the baseline
predates the D012 provenance fix, and the current `study_results.json` correctly
advertises the documented full-run config (`datasets=30`, `workers=16`,
`skip=[]`) rather than an earlier partial invocation. No measured number moved.

**Decision.** D017.

---

### E016 — 2026-11-09 — Q9: a valid, data-independent prior can act on the null space (partially)

**Goal.** Q8 showed that first-order Gaussian function-space priors cannot
reach `null(J_res)`. Q9 asks whether a prior that is *not* built from the
fitted solution can, and what it costs.

**Candidate.** The initialisation null-space prior (INSP). At `θ₀`, form the
weighted **physics-only** residual `r = [PDE; BC]` (never the observations),
its Jacobian `J₀`, and the orthogonal projector `P₀` onto `null(J₀)`. Use

```
Pi_prior = (1/σ_p²) (I + λ P₀)
```

as a Gaussian precision (or the corresponding Student-t scale mixture). `P₀`
depends on `θ₀`, the collocation points and the PDE, but not on `y_obs` or the
fitted solution. The MAP null is *measured* against it, not assumed: the
init-null/MAP-null overlap is 0.974–0.975 in 1D and 0.886–0.905 in 2D.

**Ran.** [measured]

```
python experiments/q9_non_gaussian.py --part all --workers 10 --out q9_non_gaussian.json
python experiments/q9_2d.py --workers 4 --out q9_2d.json
```

1D: 5 seeds, `n_int=120`, MLP (16,16), Adam 2500 steps, `σ_prior=0.2`,
11 methods (base, `u` prior, H¹ prior, oracle, INSP λ=1/3/10, Student-t INSP,
G2 inverse-curvature, random-basis, stronger isotropic). Calibration: 6
synthetic datasets with 20 noisy observations. 2D: 2 seeds, Q11 Poisson,
7 methods. Runtime 163 s + 77 s.

**Result — prior-only (Q9.3).** [measured]

| Prior | prior var null/row | energy null/uniform | field energy in null | proper |
|---|---|---|---|---|
| base | 1.00 | 1.00 | — | yes |
| `u` | 1.19 | 0.54 | **−1.3e-17** | yes |
| H¹ | 1.21 | 0.67 | **−1.2e-16** | yes |
| oracle | 0.31 | 1.03 | — | yes (uses MAP) |
| INSP λ=1 | 0.79 | 1.01 | — | yes |
| INSP λ=3 | 0.55 | 1.01 | — | yes |
| INSP λ=10 | 0.31 | 1.01 | — | yes |
| G2 | 0.36 | 1.03 | — | yes |

The function-space priors have *zero* precision on the null space at machine
precision. INSP is proper, normalisable, tractable (one SVD of a
122×321 matrix), and leaves non-negligible prior variance there
(`σ_p²/(1+λ)` per null direction).

**Result — posterior (Q9.4).** [measured, 5 seeds]

| Method | fit | PPC | `κ` | `α*` | null share | post. null/row |
|---|---|---|---|---|---|---|
| base | 6.40e-4 | 108.9 | 61.7 | 2.70e-4 | 0.988 | 1.94 |
| `u` prior | 8.56e-4 | 108.9 | 62.0 | 2.67e-4 | 0.988 | 1.94 |
| H¹ prior | 5.13e-4 | 109.0 | 62.1 | 2.67e-4 | 0.988 | 1.94 |
| oracle (diagnostic) | 5.86e-4 | 13.6 | 20.9 | 2.34e-3 | 0.902 | 0.65 |
| INSP λ=1 | 7.17e-4 | 36.0 | 34.4 | 8.65e-4 | 0.982 | 1.63 |
| **INSP λ=3** | **9.21e-4** | **13.2** | **20.1** | **2.50e-3** | **0.973** | **1.23** |
| INSP λ=10 | 1.63e-3 | 4.45 | 10.6 | 9.27e-3 | 0.959 | 0.82 |
| Student-t INSP | 8.70e-4 | 15.8 | 22.2 | 2.21e-3 | 0.975 | 1.28 |
| G2 | 6.33e-4 | 72.7 | 57.0 | 3.17e-4 | 0.991 | 0.76 |
| random basis | 1.02e-3 | 8.32 | 17.4 | 3.37e-3 | 0.982 | 1.82 |
| isotropic 0.12 | 1.37e-3 | 14.1 | 22.3 | 2.06e-3 | 0.984 | 1.89 |

The two function-space priors are indistinguishable from base on every
posterior metric. INSP λ=3 matches the oracle on PPC, `κ`, `α*` and posterior
variance, at a 1.44× fit cost.

**Result — calibration (6 datasets).** [measured] The first-order predictive
is invariant: coverage 0.935, width 0.0042, NLL −5.42 to −5.45 for base, `u`,
H¹ and INSP. The second-order/exact predictive is over-dispersed for every
prior (coverage 1.00, width 1.13 for base; `u`/H¹ identical). INSP λ=3 brings
the exact width to 0.389 and NLL to −1.384, against the oracle's 0.379/−1.414.
It does not reach the first-order width: the over-dispersion is reduced, not
removed.

**Result — controls.** [measured, inferred] At matched total posterior
variance (~3.1–3.4), G2 leaves PPC at 72.7 while INSP λ=3 gives 13.2: shrinking
the wrong directions does not work. A random-basis prior does reach PPC 8.3,
but its posterior row variance is 5.45e-3 vs INSP's 8.64e-3 and its 1st-order
coverage falls to 0.919 vs 0.935. Generic shrinkage helps the second-order
predictive by over-shrinking the row space; INSP preserves the first-order
predictive while targeting the null space. [inferred]

**Result — 2D.** [measured, 2 seeds] base fit/signal 0.039, PPC 1131,
`κ` 344, `α*` 8.49e-6; INSP λ=1 fit/signal 0.040, PPC 457, `κ` 222,
`α*` 2.04e-5; INSP λ=3 fit/signal 0.062, PPC 236, `κ` 160, `α*` 3.91e-5;
oracle fit/signal 0.035, PPC 306, `κ` 166, `α*` 3.63e-5. The 2D result
confirms the mechanism but the proxy is less exact (overlap 0.897 vs 0.975).

**Interpretation.** [inferred] The obstruction is not "Gaussian priors are
too weak"; it is that a first-order function-space prior has no precision on
`null(J_res)` at all. A weight-space prior does, and when it is built from the
data-independent init-null projector it recovers the oracle's improvement in
`κ`, `α*` and predictive width. The repair is partial: it costs fit accuracy,
and the exact predictive remains much wider than the first-order one.
Non-Gaussianity is not the active ingredient; a Gaussian INSP is slightly
better than the Student-t variant. The random/iso controls keep the claim
honest: some of the gain is generic shrinkage, but null-targeting preserves
the row-space predictive that generic shrinkage damages.

**Decision.** D018–D021.

**Next.** Q6: fit `κ` separately per controlled configuration (dimension,
architecture, width/prior, fit quality, optimiser/initialisation). Then
rewrite the central claim around "a valid prior can act on the null space,
but only partially and at a fit cost".

---

### E017 — 2026-11-10 — Q6: the scaling law is `κ ∝ σ^1.9`, not exactly `σ^2`, and fit quality is not an independent driver

**Goal.** Validate the `κ` scaling law before expanding the sweep. The earlier
evidence consisted of point estimates from experiments that differed in several
ways at once (prior scale, width, collocation count, optimiser, dimension), so
no single coefficient could be attributed to `σ_prior`. Q6-A–D test it with
controlled designs and full regression diagnostics.

**Design.** [measured] 145 runs, 305 s, 10 workers:

| Stratum | Design | Runs |
|---|---|---|
| matched (Q6-B) | 1D, MLP (16,16), `n_int=120`, Adam 2500, `σ_prior` ∈ {0.05, 0.1, 0.2, 0.4, 0.8}, 5 seeds | 25 |
| factorial (Q6-A/C) | widths {8,16,32} × `n_int` {60,120,240} × `σ_prior` {0.1,0.2,0.4}, 3 seeds | 81 |
| parameterisation | widths {16,32,64} × {fixed, NTK} prior, 3 seeds (NTK at w=16 is the shared anchor) | 15 |
| optimiser | {Adam, L-BFGS} × `σ_prior` {0.1,0.2,0.4}, 3 seeds | 18 |
| 2D | Q11 Poisson, `σ_prior` {0.1,0.2,0.4}, 2 seeds | 6 |

`α*` is measured independently as the crossing `τ(α)=1` on
`logspace(-8,-1,15)`, not as `1/κ²`. `κ` itself comes from the four-point
`kappa_from_sweep`, so Q6-D is not circular. Regressions use HC3 standard
errors and exact Student-t intervals; the JSON stores coefficients, SEs, CIs,
correlations, VIFs, residual shape, Cook's distances and leave-one-out
coefficients for every stratum.

**Q6-B — matched prior-scale experiment.** [measured]

```
log κ = 7.100 + 1.864 log σ_prior,   R² = 0.996,   VIF = 1.00
        (0.054)   (0.026)
```

95% CI `[1.810, 1.917]`. Exactly 2 is **rejected** (`p = 2.5e-5`); the seed-mean
fit gives 1.863 ± 0.111 (CI `[1.510, 2.217]`). So the quadratic law is right to
about 7% in the exponent, not exact. Residuals have skew 0.15, excess
kurtosis −0.96, Durbin–Watson 1.33; the largest Cook's distance is 0.23 against
a `4/n = 0.16` threshold, and dropping that run moves `γ_σ` by 0.013.

**Q6-A — diagnostics under controls.** [measured] Adding `n_p`, `N_int` and
`E_fit` to the factorial design:

| Model | `γ_σ` (95% CI) | R² | max VIF |
|---|---|---|---|
| `σ` only | 1.916 (1.743, 2.089) | 0.862 | 1.00 |
| `+ n_p, N_int` | 1.916 (1.869, 1.963) | 0.991 | 1.00 |
| `+ E_fit` | 1.914 (1.753, 2.075) | 0.991 | 12.3 |
| seed means, `+ E_fit` | 1.847 (1.618, 2.076) | 0.998 | 26.6 |

`β(np) = 0.414 ± 0.015`: at fixed prior scale, `κ` grows sub-linearly with
parameter count. `β(N_int) = 0.009 ± 0.023`: collocation density has no
detectable effect over 60–240 points. The only high-VIF pair is
`log σ_prior` and `log E_fit` (`r = −0.95`, VIF 12.1/12.3), which is the
confound the earlier uncontrolled comparison could not separate. Residuals:
skew 0.12, excess kurtosis −0.59, `max|standardised| = 2.16`, Durbin–Watson
0.90; Cook's maximum 0.105 with 5 of 81 runs above `4/n`; the largest
leave-one-out movement in `γ_σ` is 0.035. The coefficient is not driven by a
single observation.

**Q6-C — does fit quality stay negatively associated with `κ`?** [measured]
No. After controlling for prior scale, `β(E_fit) = −0.0014 ± 0.055` (95% CI
`[−0.111, 0.108]`, `p = 0.98`); the seed-mean model gives `−0.046 ± 0.076`.
The raw fit/`κ` association (C4) is therefore **mediated by prior scale**, not
an independent driver: better-fitting runs also use broader priors, and once
`σ_prior` is in the model the fit error adds nothing. Optimiser strata agree:
Adam 1.933 ± 0.037, L-BFGS 2.025 ± 0.037; the pooled L-BFGS shift is
`−0.059 ± 0.043`. The 2D stratum gives 1.886 ± 0.050.

**Q6-D — measured validity radius vs `κ⁻²`.** [measured] Across all 145 runs,
`α*_meas / κ⁻²` has mean 0.992, median 1.025, SD 0.277, range 0.366–1.775;
only 17% of runs fall within ±10% and 51% within ±20%. The log–log slope of
measured `α*` on `κ` is `−2.143 ± 0.016` (95% CI `[−2.174, −2.112]`), so `−2`
is rejected (`p = 4.4e-16`). The local log–log slope of `τ(α)` at the crossing
is `0.5001 ± 0.0008`, i.e. `τ` is locally `√α`; the deviation comes from
extrapolating the four-point secant `κ` to `τ=1`, not from a different local
exponent. Stratum means: matched 0.927, factorial 0.975, optimiser 1.047,
parameterisation 1.163, 2D 0.911.

**The width-based inference disagrees.** [measured] Treating the width trend as
an indirect measurement of `γ_σ` (fixed-prior slope 0.652, NTK slope −0.613)
gives `2.53 ± 0.20` (95% CI `[2.13, 2.93]`), inconsistent with the matched
value 1.86. Width also changes the function-space prior and the fit quality, so
the width slope does not isolate `σ_prior`. This is the empirical justification
for fitting the law separately per controlled configuration: inferred values
from other designs are not interchangeable with the matched estimate.

**The validity radius inherits the law directly.** [measured] Because the
matched design varies `σ_prior` alone, the slope of `log α*` on `log σ_prior`
is a direct measurement, independent of `κ`: `d log α*/d log σ_prior =
−4.05 ± 0.04` over 25 runs. This is consistent with the composition
`α* ≈ κ⁻²` and `κ ∝ σ^1.86` (which predicts `−4.04`), and the factorial
`σ`-only fit gives `−4.12`. So the efficacy of the method degrades as roughly
`σ_prior^-4`: doubling the prior scale shrinks the region of valid tangent
approximation by about `2^4 ≈ 16×`. This is the quantitative statement a reader
can act on, and it is stable whether `α*` is read off directly or derived from
`γ_σ` times the `α*`–`κ` slope.

**Interpretation.** [inferred] The scaling law is real and survives controls,
but it is not exactly quadratic: `κ ∝ σ_prior^1.86` in the clean matched design
and `1.91–1.92` once parameter count is included; `σ_prior^2` lies outside the
matched CI. Collocation density does not matter; parameter count matters
weakly and sub-linearly. The apparent dependence of `κ` on fit quality is a
prior-scale confound. The validity radius satisfies `α* ≈ κ⁻²` on average but
with a factor-2–3 per-run error and a mild systematic drift (measured `α*`
smaller than predicted at large `κ`). The paper should therefore quote
`κ ∝ σ^1.9` and treat `α* = κ⁻²` as a scaling approximation with stated
scatter, not an identity.

**Decision.** D022–D024.

**Next.** Rewrite the central claim around the validated law and the Q9
partial-repair caveat.

### E018 — 2026-12-01 — Nonlinear PDE (Q12), Fourier INSP, constant-SNR Q7, and HMC ground-truth reference (Q13)

**Goal.** Close the remaining publication blockers: (1) test whether the
null-space mechanism and function-space prior blindness survive a genuinely
nonlinear PDE (1D steady viscous Burgers, ν=0.05); (2) test INSP on Fourier
features and Burgers; (3) resolve the underfit high-complexity Q7 sweep at
constant SNR; and (4) compare every Laplace variant (LLA, Euclidean weight
sampling, Exact Hessian, RS-Laplace, MC-Retraction) against gold-standard
multi-chain HMC across well-posed, ill-posed, under-determined, and nonlinear
settings.

**Ran.**
- `python experiments/q12_nonlinear_pde.py --workers 10` (`q12_nonlinear_pde.json`)
- `python experiments/q9_fourier.py --workers 6` (`q9_fourier.json`)
- `python experiments/q7_fixed.py --workers 10` (`q7_fixed.json`)
- `python experiments/q13_hmc_reference.py --datasets 4 --chains 3 --warm 250 --samp 450 --thin 3 --n-lap 400 --n-mc 60 --workers 16` (`q13_hmc_reference.json`)

**Result.** [measured]
- *Q12 Burgers (ν=0.05, advection ~3.2× diffusion, 5 seeds):* `base` gives
  `fit=1.65e-2`, `κ=55.3` (slope `0.498`), `null_share=0.986`,
  `cov_err_2nd=0.090`, `PPC=181.2` (`>10`: 97%). Function-space prior energy
  in `null(J_res)`: `u=4.46e-20`, `u'=8.80e-19`, `u''=1.77e-16`; `u_prior` and
  `H1_prior` leave `κ` (`55.0/55.4`) and `PPC` (`183.4/186.0`) unchanged.
  `insp3` cuts `κ` to `23.1` and `PPC` to `32.0`, but `iso012` reaches `κ=20.1`
  and `PPC=25.5`, and at `λ=10` (`insp10/oracle/random`) 1/5 seeds hits a
  spurious nonlinear branch (`fit≈1.75`).
- *Q9 Fourier (5 seeds):* `base` `κ=82.4`, `null_share=0.993`, `PPC=119,779`.
  `u_prior`/`H1_prior` leave `κ` (`82.7/81.5`) unchanged. `insp3` cuts `κ` to
  `33.7` (`PPC=19,231`), while `random` (`κ=24.3`, `PPC=9,350`) and `iso012`
  (`κ=29.0`, `PPC=10,099`) shrink null variance just as hard because `null_dim`
  is 96% of parameter space (`32/817`).
- *Q7 constant-SNR (`q7_fixed.json`):* All 16 runs with `k ≤ 8` across
  `σ_prior ∈ {0.2, 1.0}` and `width ∈ {32, 64}` fit to `<1.6%` error (`fit/sig`
  `0.0001–0.0154`). Rank at `1e-8` grows `17 → 22 → 32 → 55` (`w=32`) vs
  `16 → 21 → 33 → 57` (`w=64`) at `σ_prior=0.2` (and `18 → 60` vs `17 → 61` at
  `σ_prior=1.0`). `k=16` still underfits (`17–28%`) on 2-layer tanh and is
  scoped out.
- *Q13 HMC reference (4 settings × 4 datasets × 3 chains; 0 divergences,
  `max R-hat ≤ 1.026`, `min ESS = 316–450`):*
  - `poisson` (determined): HMC `sd=2.92e-3`, `PPC=0.17`, `null_norm=3.55`
    (vs Laplace `3.52`). **LLA** `sd/hmc=1.019`, `covErr=0.158`, `PPC=0.18`;
    **Exact-Hess LLA** `1.008`, `covErr=0.124`. **Euclidean Laplace**
    `90.96× HMC`, `PPC=109.0`; **Exact-Hess NL** `2269× HMC` (`8` neg eigs);
    **RS** `11.1×`; **MC** `1.76×`, `PPC=0.29`.
  - `illposed` (missing right BC, sensors `[0.05, 0.45]`): HMC `sd=7.65e-3`,
    `PPC=0.14`. **LLA** `0.985×`, `covErr=0.084`; **MC** `1.046×`,
    `covErr=0.273`, `PPC=0.18`; **Euclidean Laplace** `46.7×`, `PPC=77.3`.
  - `underdet` (`u(0)=0` only, no data): HMC `sd=5.95e-2`, `PPC=0.09`. **LLA**
    **under-estimates std (`0.681× HMC`, `shift=2.14σ`, `covErr=0.570`)** and
    **Exact-Hess LLA** drops to `0.542×` (`covErr=0.742`), while **MC** gets
    the lowest covariance error (`0.398`, `1.35×`, `PPC=1.83`) and **Euclidean
    Laplace** still blows up (`8.54×`, `PPC=65.9`).
  - `burgers` (nonlinear): HMC `sd=4.55e-3`, `PPC=0.12`. **LLA** `1.090×`,
    `covErr=0.323`; **Exact-Hess LLA** `1.039×`, `covErr=0.225`; **Euclidean
    Laplace** `71.3×`, `PPC=183.6`; **Exact-Hess NL** `128×` (`14` neg eigs);
    **RS** `8.15×`; un-damped **MC** fails to converge cleanly (`23.1×`,
    `PPC=15.4`).

**Interpretation.** [inferred] Q13 resolves the most dangerous conceptual trap
in the earlier draft: **do NOT call LLA "18–500× overconfident" on determined
PDEs.** Against true HMC, LLA is within 1–9% on `poisson`, `illposed`, and
`burgers` because HMC's `O(3.5)` null-space movement curves along the
function-preserving symmetry manifold `M_phys` (`PPC ~ 0.12`), whereas
Euclidean weight-space Laplace shoots off `M_phys` tangentially (`47–91×` too
wide, `PPC ~ 77–184`) and Exact-Hessian weight sampling explodes (`128–2269×`,
indefinite at the MAP). Conversely, on genuinely **under-determined** PDEs
(`underdet`), LLA genuinely fails against HMC (`0.68×` std, `2.14σ` shift),
and manifold retraction (`mc`) achieves the best covariance error (`0.398`).
INSP should be framed strictly as a diagnostic probe, not a superior method
over isotropic shrinkage in high-codimension networks.

### E019 — 2026-12-01 — 508k-parameter 3D Incompressible Navier–Stokes & scalable Laplace (Q14)

**Goal.** Eliminate the scale and PDE-dimensionality limitation (`321–4,353`
params in 1D/2D) by testing the curved-manifold / null-space mechanism on 3D
steady incompressible Navier–Stokes (ABC Beltrami vortex flow, ν=0.05, 4 coupled
fields `(u,v,w,p)`, inertial advection ~6.4× diffusion) across three orders of
magnitude (`3,428` → `50,564` → `199,428` → `508,814` parameters) under fan-in
NNGP priors (`σ_l = 1/√fan_in`), and comparing Exact Dual-SVD Full-Network
Laplace against Row-Space Subspace, KFAC, Diagonal GGN, and Last-Layer Laplace
at `P = 508,814`.

**Ran.** `python experiments/q14_3d_navier_stokes_500k.py` (`q14_3d_navier_stokes_500k.json`).

**Result.** [measured]
- *Dual-SVD exactness:* Exact dual-space LLA covariance matches dense `(P×P)`
  inversion to `6.54e-12` at small `P`, and computes + factorises the exact
  full-network `840 × 508,814` Jacobian at `P = 508,814` in `42.6s` on CPU.
- *Scale sweep (`3.4k → 508.8k` params, 4-layer tanh MLPs, Adam+L-BFGS):*
  - `W=32` (`3,428` params): `rmse/sig=0.0112`, `slope=0.500`, `κ=307.9`,
    `null_share=0.817` (`75.50%` null), `nl/LLA=173.9×`, `PPC=10,782`.
  - `W=128` (`50,564` params): `rmse/sig=0.0167`, `slope=0.499`, `κ=696.8`,
    `null_share=0.920` (`98.34%` null), `nl/LLA=281.9×`, `PPC=19,162`.
  - `W=256` (`199,428` params): `rmse/sig=0.0197`, `slope=0.498`, `κ=754.4`,
    `null_share=0.958` (`99.58%` null), `nl/LLA=294.4×`, `PPC=32,308`.
  - `W=410` (`508,814` params): `rmse/sig=0.0334`, `slope=0.499`, `κ=993.2`
    (`α* ≈ 1.01e-6`), `null_share=0.970` (`99.83%` null), `nl/LLA=425.8×`,
    `PPC=65,626`. At `α=1` on a 4-layer net under `σ_0=1`, `cov_err_2nd` stays
    `1.20–2.81` because `tanh` enters higher-order saturation (`τ=481`).
- *Scalable approximations at `P = 508,814`:*
  - `exact_ggn` (NL): `nl/lin=425.8×`, `PPC=65,626` (`>10`: `1.00`).
  - `rs_subspace` (NL): `nl/lin=65.1×`, `PPC=2,128` (`>10`: `1.00`), exact `1.000×` LLA.
  - `kfac_ggn`: NL still explodes (`nl/lin=183.3×`, `PPC=55,884`), and even
    **linearised KFAC** over-estimates Exact LLA std by `1.970×` (`covErr=2.172`).
  - `diag_ggn`: even **linearised Diagonal GGN** is `38.21×` too wide vs Exact
    LLA (`covErr=4,138`) with `PPC=591.2`.
  - `last_layer` (`1,644` params): `τ=0.00`, `PPC=6.19` (`>10`: `0.00`), but
    **under-estimates Exact LLA std by >2× (`0.452×`, `covErr=0.845`)**.

**Interpretation.** [inferred] Every core law (`τ = κ√α` to three digits, `97%`
null-space share, massive nonlinear weight-sampling physics violation) persists
at half a million parameters on 3D nonlinear Navier–Stokes. Crucially, standard
scalable BNN approximations (Diagonal GGN and KFAC) fail on PINNs *even when
linearised* because differential operators couple weights across neurons and
layers, while Last-Layer Laplace discards >54% of full-network epistemic spread.
Because PINN collocation counts satisfy `M ≪ P` at large `P`, exact dual-space
full-network LLA is both exact (`6.5e-12`) and fast (`43s` on CPU at `508.8k`
parameters).

### E020 — 2026-12-07 — NeurIPS Upgrades: Homotopy-MC, Inverse Burgers, Deep Ensembles/MFVI (Q15), Q14 v2 (M=1200 + Nyström), and Formal Theorems (`THEORY.md`)

**Goal.** Close all five remaining NeurIPS main-track gaps: (1) stabilize
Manifold-Corrected Retraction via predictor–corrector homotopy continuation
(`homotopy_mc`); (2) add a true PDE coefficient-inversion benchmark
(`inverse_burgers`, inferring unknown viscosity `ν = exp(η)`); (3) benchmark
non-Laplace B-PINN baselines (5-PINN Deep Ensembles & MFVI); (4) refine Q14 to
`M=1,200` rows, `400` L-BFGS iters, and Randomized Nyström Dual-SVD (`k=250,400`);
and (5) write formal proofs of Theorems 1 & 2 (`THEORY.md`).

**Ran.**
- `python experiments/q15_homotopy_mc_and_baselines.py --workers 10` (`q15_homotopy_baselines.json`)
- `python experiments/q14_3d_navier_stokes_500k.py --widths 32 128 256 410 --seeds 1 --lbfgs-iters 400 --out q14_3d_navier_stokes_500k_v2.json` (`q14_3d_navier_stokes_500k_v2.json`)

**Result.** [measured]
- *Q15 (5 PDE regimes × 2 datasets × 3 HMC chains; 0 divergences, `max R-hat ≤ 1.025`, `min ESS = 202–450`):*
  - `poisson`: **Homotopy-MC** `sd/HMC = 1.021`, `covErr = 0.128` (eliminates Q13 outliers), `PPC = 0.18`; **Deep Ensemble (5)** `0.042×` HMC (`covErr = 0.998`); **MFVI** `5.35×` (`covErr = 34.3`).
  - `underdet`: **Homotopy-MC** beats LLA (`covErr = 0.384` vs `0.595`, `PPC = 0.165`).
  - `burgers`: **Homotopy-MC** fixes Single-MC completely — `covErr = 0.387` vs Single-MC `71.2` (**>180× reduction**), `sd/HMC = 1.151` (vs `8.42×`), `PPC = 0.22` (matching HMC `0.21`).
  - `inverse_burgers` (true `ν = 0.05`, off-center prior `0.08`, 15 noisy sensors): HMC `ν = 0.0521 ± 0.0011`; **Homotopy-MC** `ν = 0.0521 ± 0.0010`, field `covErr = 0.255`, `PPC = 0.30` (~18× faster than HMC); **Deep Ensemble** `ν = 0.0521 ± 0.00005` (**>10× overconfident** on inferred viscosity, field `0.19×`); **MFVI** biased `ν = 0.0536 ± 0.0008`, field `5.47×` (`covErr = 29.1`).
- *Q14 v2 (`M = 1,200`, `400` L-BFGS iters, `seed = 1`):* At `P = 508,814`, `rmse/sig` drops `0.0334 → 0.0165`, `map_ppc = 2.48`, `slope = 0.500`, `κ = 1,019.5`, `null_share = 0.968`, `nl/LLA = 607.1×`, `PPC = 117,700`. Randomized Nyström Dual-SVD (`k = 250 / 400`) leaves `5.90× / 1.82×` LLA error because 3D vector fields have slower spectral decay (`~0.88/index`), showing why **Exact Full-Rank Dual-SVD** (`72s` on CPU at `M=1,200, P=508,814`) beats KFAC (`2.13×`), Diagonal (`38.6×`), Last-Layer (`0.49×`), and low-rank sketches alike.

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
| `experiments/core.py` | MLP, Fourier-feature MLP, PINN trainer (Adam / L-BFGS / both), GGN/Laplace, Jacobians, nonlinear sampling, `τ`, generic push-forward/spectrum/κ utilities |
| `experiments/run_study.py` | Parts A–E, CLI-configurable |
| `experiments/make_figures.py` | `fig1`–`fig6` from JSON |
| `experiments/summarise.py` | Console summary, fits the exponent |
| `experiments/second_order.py` | Q1: 1st vs 2nd order push-forward, null-space split, rank grid, calibration |
| `experiments/diag_rank.py` | Jacobian spectrum: decay rate, participation ratio, tolerance sensitivity |
| `experiments/q7_complexity.py` | Q7: effective dimension vs spatial frequency of the field |
| `experiments/q8_function_prior.py` | Q8: H¹ prior (no effect), null-space overlap, oracle positive control |
| `experiments/q2_seeds.py` | Q2: 5 seeds × {Adam, L-BFGS} |
| `experiments/q3_ntk_scaling.py` | Q3: fixed prior vs NTK parameterisation, widths 16/32/64 |
| `experiments/q4_fourier.py` | Q4: tanh MLP vs Fourier-feature MLP |
| `experiments/q9_non_gaussian.py` | Q9: INSP prior, function-space and shrinkage controls, calibration |
| `experiments/q9_2d.py` | Q9: 2D confirmation on the Q11 Poisson problem |
| `experiments/q6_scaling.py` | Q6: matched prior sweep, factorial design, HC3 regressions, diagnostics, independent `α*` |
| `experiments/pde2d.py` | 2D Poisson problem (`-Δu = f`, Dirichlet) and trainer |
| `experiments/q11_2d.py` | Q11: 2D mode sweep and collocation sweep |
| `experiments/verify_worklog.py` | Cross-checks every number quoted here against the JSON (241/241 pass) |
| `experiments/results/study_results.json` | A, B, C, D(`σ_y=0.01`), E; `provenance` records the invocation |
| `experiments/results/study_results_sigmay001.json` | D at `σ_y=0.001` |
| `experiments/results/study_results_sigmay01.json` | **stale duplicate** of the current full run; not regenerated, do not use |
| `experiments/results/second_order_results.json` | Q1a–Q1d |
| `experiments/results/diag_rank.json` | Spectrum records: init, two trained seeds, output Jacobian |
| `experiments/results/q7_complexity.json` | `k`=1/2/4/8/16 at width 16 |
| `experiments/results/q7_w32.json` | `k`=4/8/16 at width 32 |
| `experiments/results/q7_w64.json` | `k`=8/16 at width 64 |
| `experiments/results/q8_function_prior.json` | λ sweep, null-space overlap, oracle PPC, oracle calibration |
| `experiments/results/q2_seeds.json` | 10 runs (5 seeds × 2 optimisers): κ, α*, spectrum, cov error, PPC |
| `experiments/results/q3_ntk_scaling.json` | Widths 16/32/64 × {fixed, NTK} prior |
| `experiments/results/q4_fourier.json` | tanh + 4 Fourier configurations |
| `experiments/results/q11_2d.json` | 2D modes `k`=1/2/4 and collocation sweep |
| `experiments/results/q9_non_gaussian.json` | Q9 1D: prior-only diagnostics, 11 method posteriors, calibration |
| `experiments/results/q9_2d.json` | Q9 2D confirmation: 7 methods, 2 seeds |
| `experiments/results/q6_scaling.json` | Q6: 145 runs, all regressions and diagnostics, per-stratum validity ratio |
| `experiments/results/fig1_validity_radius.png` | `τ(α)` with fitted exponent; covariance error |
| `experiments/results/fig2_contraction.png` | `τ` and std ratios vs prior |
| `experiments/results/fig3_reliability.png` | Coverage vs nominal |
| `experiments/results/fig4_ppc.png` | Residual PPC vs posterior scale |
| `experiments/results/fig5_second_order.png` | `τ_k` slopes, covariance error, Jacobian spectrum |
| `experiments/results/fig6_robustness.png` | Q2 κ by seed/optimiser, Q3 width/prior, Q4 architecture, Q11 2D |
| `experiments/results/fig7_q9_prior.png` | Q9: PPC vs fit, exact vs 1st-order width, null/row ratio, 2D |
| `experiments/results/fig8_q6_scaling.png` | Q6: matched sweep, `γ_σ` forest, residuals, QQ, Cook's, validity ratio |

---

## 7. Reproduction

```bash
pip install torch numpy matplotlib

# full audit: snapshot, run every command below, diff every numeric leaf
python experiments/reproduce_all.py
python experiments/compare_results.py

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

# Q2: 5 seeds × 2 optimisers (~30 s)
python experiments/q2_seeds.py --seeds 0 1 2 3 4 --optimizers adam lbfgs \
    --steps 2500 --lbfgs-iters 1000 --workers 5

# Q3: fixed prior vs NTK parameterisation (~80 s)
python experiments/q3_ntk_scaling.py --widths 16 32 64 --regimes fixed ntk \
    --steps 4000 --workers 3

# Q4: Fourier-feature architecture (~35 s)
python experiments/q4_fourier.py --steps 2500 --workers 5

# Q11: 2D Poisson (~85 s)
python experiments/q11_2d.py --modes 1 2 4 --n-int 24 --n-bc 48 \
    --steps 3000 --lbfgs-iters 3000 --optimizer adam+lbfgs --workers 3 \
    --colloc-nints 16 20 24

# Q9: null-space prior (~4 min)
python experiments/q9_non_gaussian.py --part all --workers 10 --out q9_non_gaussian.json
python experiments/q9_2d.py --workers 4 --out q9_2d.json

# Q6: scaling law, 145 runs (~5 min)
python experiments/q6_scaling.py --workers 10 --out q6_scaling.json

python experiments/make_figures.py
python experiments/verify_worklog.py
```

Environment this was run in: Python 3.13.6, torch 2.8.0+cpu, numpy 2.2.6,
float64, CPU only.

---

## 8. Standing caveats

Carry these into any draft. They are the difference between a paper and a
retraction.

1. **Still synthetic and low-dimensional.** 1D and 2D Poisson, tanh and
   Fourier-feature MLPs. Q11 shows the mechanism strengthens in 2D, but nothing
   here is a general law for nonlinear PDEs or high-dimensional fields.
2. **The width trend is prior-dependent.** Under a fixed prior `κ` grows with
   width; under NTK scaling it falls. Quote the NTK result and do not present
   the fixed-prior trend as geometry (Q3, D014).
3. **Seeds and optimisers are covered at one configuration.** Q2 varies seed
   and optimiser at the nominal 1D config only. `κ` is stable there, but there
   are no error bars across seeds at the 2D or Fourier configurations.
4. **The GGN is not the Hessian.** All posteriors here are Gauss–Newton
   approximations. Say so.
5. **"Calibrated" means frequentist coverage on synthetic data**, not Bayesian
   calibration and not real-detector behaviour.
6. **No gravitational-wave content.** None. A 1D Poisson result does not
   transfer because it sounds like LIGO.
7. **The Q7 and Q11 large-complexity points are not fully fit.** Q7 `k=8` is at
   10% and `k=16` at 34% of signal; Q11 `k=4` is at 163%. Those ranks are not
   asymptotes and must not be used as the high-complexity end of a law.
8. **The Q8 oracle prior is a control, not a method.** It projects onto
   `null(J_res)` computed at the MAP, i.e. it uses the data. It exists to
   localise the failure, and must never be presented as a usable prior.
9. **Effective dimension is architecture- and representation-dependent.** The
   tanh rank 13 and PR 3.8 are not universal: Fourier features give rank 37–74
   and PR 6.1–10.8 (Q4, D015). The *mechanism* generalises; the *count* does not.
10. **PPC magnitudes are not comparable across architectures at fixed weight
    σ.** Fourier features change the function-space prior scale, so the
    `10⁴`–`10⁶` PPCs should be read as "much greater than one", not as a
    calibrated comparison with tanh's 116.
11. **The scaling exponent is 1.86, not 2.** The matched-design 95% CI
    `[1.810, 1.917]` excludes 2 (`p = 2.5e-5`). Do not write `κ ∝ σ²` as an
    exact law; write `κ ∝ σ^1.9` and state the CI. The width-based inference
    (2.53) is inconsistent and must not be substituted for the matched sweep.
12. **`α* = κ⁻²` is an average, not a per-run identity.** Across 145 runs the
    ratio has SD 0.28 and only 17% of runs fall within ±10%; large-`κ` runs sit
    systematically below the prediction. Report the scatter with any `α*`
    quote.
