"""Q3: is the width trend genuine geometry, or an artefact of a fixed prior?

The main study holds sigma_prior fixed at 0.2 while the width grows, so the
prior over functions broadens with width.  NTK parameterisation instead scales
the weight prior as sigma_prior ∝ 1/sqrt(fan_in).  For the hidden layers of a
width-w MLP this is sigma(w) = sigma_16 * sqrt(16 / w).

We compare, at widths 16/32/64:

    fixed : sigma_prior = 0.2
    ntk   : sigma_prior = 0.2 * sqrt(16 / w)

and record fit quality, the residual-Jacobian spectrum, kappa, alpha*, the
covariance error of the 1st/2nd-order push-forward and the PPC.  If kappa
collapses under NTK scaling, the width trend was a prior-scaling artefact.
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    Problem,
    kappa_from_sweep,
    ppc_stats,
    pushforward_stats,
    spectrum_stats,
    train_pinn,
    weighted_residual,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
SIGNAL_RMS = float(np.sqrt(np.mean((0.5 * X_TEST.numpy().ravel()
                                    * (1.0 - X_TEST.numpy().ravel())) ** 2)))
BASE_SIGMA = 0.2
BASE_WIDTH = 16


def sigma_for(width: int, regime: str) -> float:
    if regime == "fixed":
        return BASE_SIGMA
    if regime == "ntk":
        return BASE_SIGMA * math.sqrt(BASE_WIDTH / width)
    raise ValueError(regime)


def run_one(cfg):
    width, regime, steps, n_int, seed = cfg
    torch.set_num_threads(1)
    sigma_prior = sigma_for(width, regime)
    p = Problem(sigma_prior=sigma_prior, seed=seed, n_int=n_int)
    t0 = time.time()
    fit = train_pinn(p, (width, width), steps=steps)
    train_s = time.time() - t0

    sp = spectrum_stats(fit.j_res)
    kap = kappa_from_sweep(fit, X_TEST, alphas=(1e-2, 1e-1, 1.0),
                           n_samples=200, seed=seed + 11)
    pf = pushforward_stats(fit, X_TEST, alpha=1.0, n_samples=100,
                           seed=seed + 21, with_second_order=True)
    pc = ppc_stats(fit, lambda m: weighted_residual(m, p), alpha=1.0,
                   n_samples=100, seed=seed + 41)

    return {
        "width": width,
        "regime": regime,
        "sigma_prior": sigma_prior,
        "n_params": fit.n_params,
        "steps": steps,
        "n_int": n_int,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / SIGNAL_RMS,
        "train_s": round(train_s, 2),
        "rank_1e8": sp["rank_1e8"],
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "tau_at_1": kap["tau_at_1"],
        "cov_err_1st": pf["cov_err_1st"],
        "cov_err_2nd": pf["cov_err_2nd"],
        "sd2_over_signal": (pf["sd2"] / SIGNAL_RMS) if "sd2" in pf else None,
        "exact_sd_over_signal": pf["exact_sd"] / SIGNAL_RMS,
        "ppc_mean": pc["mean_chi2_per_dof"],
        "ppc_frac_gt10": pc["frac_above_10"],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--regimes", nargs="+", default=["fixed", "ntk"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="q3_ntk_scaling.json")
    a = ap.parse_args()

    print("=" * 78)
    print("Q3 - fixed prior vs NTK parameterisation")
    print("=" * 78)
    cfgs = [(w, r, a.steps, a.n_int, a.seed) for r in a.regimes for w in a.widths]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_one, cfgs):
            rows.append(r)
            print(
                f"  {r['regime']:<5} w={r['width']:2d}  "
                f"sp={r['sigma_prior']:.4f}  fit/sig={r['fit_over_signal']:7.3f}  "
                f"rank={r['rank_1e8']:2d}  PR={r['participation_ratio']:5.2f}  "
                f"kappa={r['kappa']:9.2f}  a*={r['alpha_star']:.2e}  "
                f"cov1={r['cov_err_1st']:6.2f}  cov2={r['cov_err_2nd']:6.2f}  "
                f"PPC={r['ppc_mean']:8.1f}",
                flush=True,
            )

    out = {"config": vars(a), "signal_rms": SIGNAL_RMS,
           "runtime_s": round(time.time() - t0, 1), "rows": rows}
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
