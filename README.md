# BPINN-NTK

Exploratory study of the relationship between Bayesian inference over a
physics-informed neural network and the Gaussian process induced by its
tangent (NTK / Laplace) representation.

The current question is **not** "can we combine PINNs, GPs and NTKs" — that
combination is a standard Bayesian-linear-regression ↔ GP equivalence, proved
in `NOTES.md §1`. The question is:

> When is the tangent-Gaussian representation a faithful description of the
> actual Bayesian PINN posterior, and when is it not?

## Reproduce

```bash
pip install torch numpy matplotlib

# one-command audit: snapshot -> run everything -> diff every JSON leaf
python experiments/reproduce_all.py

# re-diff only (no re-runs), e.g. after reading the logs
python experiments/reproduce_all.py --compare-only

# or step by step
python experiments/run_study.py --quick
python experiments/run_study.py --steps 2500 --n-int 120 --datasets 30 --workers 16
python experiments/second_order.py --steps 2500 --n-int 120 --workers 12 --datasets 20
python experiments/diag_rank.py
python experiments/q7_complexity.py --modes 1 2 4 8 16 --n-int 240
python experiments/q8_function_prior.py --steps 2500 --n-int 120 --workers 10 --datasets 12
python experiments/q2_seeds.py --seeds 0 1 2 3 4 --optimizers adam lbfgs --steps 2500 --lbfgs-iters 1000 --workers 5
python experiments/q3_ntk_scaling.py --widths 16 32 64 --regimes fixed ntk --steps 4000 --workers 3
python experiments/q4_fourier.py --steps 2500 --workers 5
python experiments/q11_2d.py --modes 1 2 4 --n-int 24 --n-bc 48 --steps 3000 --lbfgs-iters 3000 --optimizer adam+lbfgs --workers 3 --colloc-nints 16 20 24
python experiments/q9_non_gaussian.py --part all --workers 10 --out q9_non_gaussian.json
python experiments/q9_2d.py --workers 4 --out q9_2d.json
python experiments/q6_scaling.py --workers 10 --out q6_scaling.json
python experiments/q12_nonlinear_pde.py --workers 10
python experiments/q9_fourier.py --workers 6
python experiments/q7_fixed.py --workers 10
python experiments/q13_hmc_reference.py --datasets 4 --chains 3 --warm 250 --samp 450 --thin 3 --n-lap 400 --n-mc 60 --workers 16
python experiments/q14_3d_navier_stokes_500k.py
python experiments/q14_3d_navier_stokes_500k.py --widths 32 128 256 410 --seeds 1 --lbfgs-iters 400 --out q14_3d_navier_stokes_500k_v2.json
python experiments/q15_homotopy_mc_and_baselines.py --workers 10
python experiments/make_figures.py
python experiments/verify_worklog.py
```

Outputs land in `experiments/results/`. `reproduce_all.py` writes a
per-command log to `results/repro_logs/` and a numeric diff to
`results/repro_summary.json`.

Environment used for the recorded results: Python 3.13.6, torch 2.8.0+cpu,
numpy 2.2.6, matplotlib 3.10.6, float64, CPU only, Windows 11.

## Layout

| Path | Contents |
|---|---|
| `ROADMAP.md` | One consolidated findings table, the six-step argument, priority order |
| `WORKLOG.md` | Running log: dated entries, decisions, claim ledger, open questions |
| `NOTES.md` | Theory, proved equivalence, measured results, paper framing, checklist |
| `experiments/core.py` | MLP, Fourier-feature MLP, PINN training (Adam / L-BFGS), GGN/Laplace, Jacobians, sampling, `tau`, generic push-forward utilities |
| `experiments/run_study.py` | Parts A–E |
| `experiments/second_order.py` | Q1: second-order push-forward |
| `experiments/q7_complexity.py` | Q7: effective dimension vs field complexity |
| `experiments/q8_function_prior.py` | Q8: function-space prior / oracle control |
| `experiments/q2_seeds.py` | Q2: 5 seeds × {Adam, L-BFGS} |
| `experiments/q3_ntk_scaling.py` | Q3: fixed prior vs NTK parameterisation, widths 16/32/64 |
| `experiments/q4_fourier.py` | Q4: tanh MLP vs Fourier-feature MLP |
| `experiments/pde2d.py` | 2D Poisson problem and trainer |
| `experiments/q11_2d.py` | Q11: 2D Poisson, mode and collocation sweeps |
| `experiments/q9_non_gaussian.py` | Q9: initialisation null-space prior, baselines, calibration |
| `experiments/q9_2d.py` | Q9: 2D confirmation on the Q11 Poisson problem |
| `experiments/q6_scaling.py` | Q6: matched prior sweep, factorial design, regression diagnostics, validity radius |
| `experiments/reproduce_all.py` | Full reproducibility audit |
| `experiments/make_figures.py` | Figures from the JSON |

## Parts

- **A** — numerical check that the Laplace predictive covariance equals GP
  regression with a prior-scaled NTK, to machine precision.
- **B** — contraction sweep: nonlinearity index `tau` vs prior scale vs width.
- **C** — validity radius: `tau(alpha)` and covariance error as the posterior
  is scaled by `alpha`.
- **D** — calibration over repeated noisy datasets (coverage at 50/80/95%,
  interval width, NLL) for Laplace, nonlinear push-forward and raw NTK.
- **E** — posterior predictive check on the PDE residual (oracle-free).

## Status

Findings so far (1D/2D Poisson, tanh and Fourier-feature MLPs, 5 seeds,
2 optimisers, CPU, reproducible). The consolidated table and priority order are
in `ROADMAP.md`; the full evidence is in `WORKLOG.md`.

1. The Laplace predictive covariance is **exactly** GP regression with a
   prior-scaled NTK (relative error `1e-11`). This is a lemma, not a
   contribution.
2. The nonlinearity index obeys `tau(alpha) = kappa * sqrt(alpha)`, measured
   slope 0.490–0.515 across every configuration. Validity radius
   `alpha* = kappa^-2`.
3. `kappa` is 17–31 at a prior where the network fits to 1e-3, so the tangent
   representation is valid only ~30x narrower (in std) than the actual
   posterior.
4. At the nominal posterior scale, 98% of Gaussian draws have a PDE residual
   10–100x the assumed noise. The weight-space Gaussian is not the posterior.
5. The linearised predictive covariance conceals this: it is only mildly
   under-covering (0.91–0.93 at 95%) while the exact push-forward of the same
   weight posterior is up to 12x too wide.
6. The residual Jacobian decays geometrically (0.12–0.88x/index, participation
   ratio 3.2–16.3). 81–99% of the squared function change comes from its null
   space, where the first-order response is exactly zero.
7. A second-order push-forward fixes the covariance (error 1.00 → 0.04–0.34)
   but not the PPC, because both orders share the same weight draws.
8. No Gaussian function-space prior can reach the null space: first-order
   function operators have `1e-16`–`1e-22` energy there. An oracle null-space
   prior does fix most of the PPC, but is not a valid prior.
9. Effective dimension is set by field complexity (1D rank 16 → 48 for spatial
   frequency 1 → 16; 2D rank 69 → 99 for `k`=1 → 2), not by parameter count.
   The *count* is architecture-sensitive; the mechanism is not.
10. A **valid, data-independent** prior can reach the null space, but only
    partially. The initialisation null-space prior (INSP), built from the
    physics-only residual at `θ₀`, matches the oracle at λ=3: PPC 13.2 vs
    13.6, `κ` 20.1 vs 20.9, `α*` 2.50e-3 vs 2.34e-3, exact predictive width
    0.389 vs 0.379. It costs 1.44× fit error in 1D and 1.59× in 2D, and the
    exact predictive is still ~93× wider than the first-order one. First-order
    function-space priors (`u`, H¹) change nothing: their precision on
    `null(J_res)` is zero at machine precision. The active ingredient is
    null-space precision, not non-Gaussianity (Gaussian INSP slightly beats
    Student-t).
11. The validity coefficient obeys `kappa ∝ sigma_prior^1.86` in a matched
    design (95% CI `[1.81, 1.92]`, 145 runs), not exactly `sigma^2`. Parameter
    count acts weakly (`0.414 ± 0.015`); collocation density and fit error add
    nothing once prior scale is controlled (`0.009 ± 0.023` and
    `-0.001 ± 0.055`). The measured validity radius matches `kappa^-2` on
    average (ratio 0.992) but only 17% of runs are within ±10%, so quote the
    scatter. Directly, `alpha* ∝ sigma_prior^-4.05 ± 0.04`, so doubling the
    prior scale shrinks the valid region by ~16x.

**Robustness (Q2–Q11).** The conclusions are not specific to one seed,
optimiser, prior scaling, architecture, or spatial dimension:

- 5 seeds × {Adam, L-BFGS}: `kappa` 54–76 (1.41x spread), `alpha* < 3.4e-4`.
- NTK parameterisation (`sigma ∝ 1/sqrt(fan-in)`): the width trend in `kappa`
  reverses, so it was prior scaling, but `kappa` stays 38–75.
- Fourier-feature architecture: `kappa` 69–92, null share 0.95–0.98,
  second-order covariance error 0.22–0.34.
- 2D Poisson: `kappa` 343–384, null share 0.81–0.88, covariance error
  1.00 → 0.04–0.10. The tangent failure is *stronger* in 2D.
- The Q9 prior repair survives in 2D: `kappa` 344 → 160 and `alpha*`
  8.49e-6 → 3.91e-5 at a 1.59× fit cost; the init-null/MAP-null overlap is
  0.897 (vs 0.975 in 1D).
- Q6 gives the same exponent under controls: matched `kappa ∝ sigma^1.86`,
  factorial `+ n_p, N_int` 1.92 ± 0.02, 2D 1.89 ± 0.05, L-BFGS 2.03 ± 0.04
  vs Adam 1.93 ± 0.04. The raw fit-quality correlation is a prior-scale
  confound, not an independent driver.

## Applied Gravitational-Wave Observatory (`Q16` + `frontend/`)

While the core theory and multi-chain HMC study (`Q1–Q15`) evaluates controlled
PDE benchmarks (1D/2D Poisson, nonlinear & inverse Burgers, 508k-parameter 3D
Navier–Stokes), this branch also includes an applied **Gravitational-Wave
BPINN-NTK** pipeline and zero-build browser observatory (`frontend/`):

```bash
# Fetch real 4096 Hz LIGO/Virgo GWOSC open strain (GW150914, GW170104, GW170814 H1/L1/V1, GW190521)
python scripts/fetch_ligo_gwosc.py

# Train Base & INSP Fourier-MLP BPINNs (40-280 Hz), export browser bundles & q16_gw_ligo.json
python scripts/export_gw_frontend.py

# Sync verified benchmark tables into frontend/data/benchmarks.json
python scripts/sync_frontend_benchmarks.py

# Run automated Node.js frontend integration tests + full worklog audit
node scripts/test_frontend.mjs
python experiments/verify_worklog.py

# Serve the observatory UI locally
python -m http.server 8080 --directory frontend
```

See `frontend/README.md` for architecture, custom strain upload formats, and
verification details. The applied GW showcase demonstrates the Dual-SVD / INSP /
Homotopy-MC curved-manifold diagnostic on whitened catalog merger windows and
Kerr `(2,2,0)` ringdown ODEs; it is a diagnostic physics-informed UQ showcase,
not a replacement for full LVK IMRPhenom/SEOBNR Bayesian parameter estimation.

