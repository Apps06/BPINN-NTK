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

# fast smoke test (~2 min)
python experiments/run_study.py --quick

# full study
python experiments/run_study.py --steps 2500 --n-int 120 --datasets 30 --workers 16

# figures
python experiments/make_figures.py
```

Outputs land in `experiments/results/` (`study_results.json`, `fig*.png`).

## Layout

| Path | Contents |
|---|---|
| `WORKLOG.md` | Running log: dated entries, decisions, claim ledger, open questions |
| `NOTES.md` | Theory, proved equivalence, measured results, paper framing, checklist |
| `experiments/core.py` | MLP, PINN training, GGN/Laplace, Jacobians, sampling, `tau` diagnostic |
| `experiments/run_study.py` | Parts A–D |
| `experiments/make_figures.py` | Figures from the JSON |

## Parts

- **A** — numerical check that the Laplace predictive covariance equals GP
  regression with a prior-scaled NTK, to machine precision.
- **B** — contraction sweep: nonlinearity index `tau` vs prior scale vs width.
- **C** — validity radius: `tau(alpha)` and covariance error as the posterior
  is scaled by `alpha`.
- **D** — calibration over repeated noisy datasets (coverage at 50/80/95%,
  interval width, NLL) for Laplace, nonlinear push-forward and raw NTK.

## Status

Findings so far (1D Poisson, CPU, reproducible):

1. The Laplace predictive covariance is **exactly** GP regression with a
   prior-scaled NTK (relative error `1e-11`). This is a lemma, not a
   contribution.
2. The nonlinearity index obeys `tau(alpha) = kappa * sqrt(alpha)`, measured
   slope 0.4967. Validity radius `alpha* = kappa^-2`.
3. `kappa` is 17–31 at a prior where the network fits to 1e-3, so the tangent
   representation is valid only ~30x narrower (in std) than the actual
   posterior.
4. At the nominal posterior scale, 98% of Gaussian draws have a PDE residual
   10–100x the assumed noise. The weight-space Gaussian is not the posterior.
5. The linearised predictive covariance conceals this: it is only mildly
   under-covering (0.91–0.93 at 95%) while the exact push-forward of the same
   weight posterior is up to 12x too wide.

Nothing here is a gravitational-wave result, and nothing here should be
described as one.

