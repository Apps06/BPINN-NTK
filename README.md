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

**Robustness (Q2–Q11).** The conclusions are not specific to one seed,
optimiser, prior scaling, architecture, or spatial dimension:

- 5 seeds × {Adam, L-BFGS}: `kappa` 54–76 (1.41x spread), `alpha* < 3.4e-4`.
- NTK parameterisation (`sigma ∝ 1/sqrt(fan-in)`): the width trend in `kappa`
  reverses, so it was prior scaling, but `kappa` stays 38–75.
- Fourier-feature architecture: `kappa` 69–92, null share 0.95–0.98,
  second-order covariance error 0.22–0.34.
- 2D Poisson: `kappa` 343–384, null share 0.81–0.88, covariance error
  1.00 → 0.04–0.10. The tangent failure is *stronger* in 2D.

Nothing here is a gravitational-wave result, and nothing here should be
described as one.

