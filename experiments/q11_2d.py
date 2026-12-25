"""Q11: does the mechanism survive in two dimensions?

We solve

    -Laplacian u = sqrt(2) sin(k pi x) sin(k pi y),  u|boundary = 0

on the unit square with a tanh MLP, and repeat the diagnostics:

  A. mode sweep k = 1, 2, 4 : spectrum, kappa, alpha*, null-space share,
     1st/2nd-order covariance error, PPC.
  B. collocation sweep at k = 2 : does the rank track the field or the number
     of collocation points?
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    kappa_from_sweep,
    nullspace_split,
    ppc_stats,
    pushforward_stats,
    spectrum_stats,
)
from pde2d import (  # noqa: E402
    Problem2D,
    test_grid,
    train_pinn_2d,
    weighted_residual_2d,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = test_grid(21)


def run_full(cfg):
    mode, n_int, n_bc, width, steps, seed, lbfgs_iters, optimizer = cfg
    torch.set_num_threads(1)
    p = Problem2D(n_int=n_int, n_bc=n_bc, sigma_prior=0.2, seed=seed, mode=mode)
    t0 = time.time()
    fit = train_pinn_2d(
        p, (width, width), steps=steps, optimizer=optimizer,
        lbfgs_iters=lbfgs_iters, adam_warmup=steps,
    )
    train_s = time.time() - t0

    xt = X_TEST.numpy()
    signal_rms = float(np.sqrt(np.mean(p.exact(xt) ** 2)))
    sp = spectrum_stats(fit.j_res)
    kap = kappa_from_sweep(fit, X_TEST, alphas=(1e-3, 1e-2, 1e-1, 1.0),
                           n_samples=200, seed=seed + 11)
    pf = pushforward_stats(fit, X_TEST, alpha=1.0, n_samples=120,
                           seed=seed + 21, with_second_order=True)
    ns = nullspace_split(fit, X_TEST, alpha=1.0, n_samples=100, seed=seed + 31)
    pc = ppc_stats(fit, lambda m: weighted_residual_2d(m, p), alpha=1.0,
                   n_samples=100, seed=seed + 41)

    return {
        "mode": mode,
        "n_int": n_int,
        "n_bc": n_bc,
        "n_params": fit.n_params,
        "n_residual_rows": int(fit.j_res.shape[0]),
        "signal_rms": signal_rms,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / signal_rms,
        "train_s": round(train_s, 2),
        "rank_1e8": sp["rank_1e8"],
        "null_dim": fit.n_params - sp["rank_1e8"],
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "tau_at_1": kap["tau_at_1"],
        "cov_err_1st": pf["cov_err_1st"],
        "cov_err_2nd": pf["cov_err_2nd"],
        "tau_1st": pf["tau_1st"],
        "tau_2nd": pf["tau_2nd"],
        "lin_sd_over_signal": pf["lin_sd"] / signal_rms,
        "exact_sd_over_signal": pf["exact_sd"] / signal_rms,
        "sd2_over_signal": pf["sd2"] / signal_rms,
        "null_share": ns["null_share"],
        "linear_nullspace": ns["linear_nullspace"],
        "ppc_mean": pc["mean_chi2_per_dof"],
        "ppc_frac_gt10": pc["frac_above_10"],
        "ppc_map": pc["map_chi2_per_dof"],
    }


def run_spectrum(cfg):
    mode, n_int, n_bc, width, steps, seed, lbfgs_iters, optimizer = cfg
    torch.set_num_threads(1)
    p = Problem2D(n_int=n_int, n_bc=n_bc, sigma_prior=0.2, seed=seed, mode=mode)
    fit = train_pinn_2d(
        p, (width, width), steps=steps, optimizer=optimizer,
        lbfgs_iters=lbfgs_iters, adam_warmup=steps,
    )
    xt = X_TEST.numpy()
    signal_rms = float(np.sqrt(np.mean(p.exact(xt) ** 2)))
    sp = spectrum_stats(fit.j_res)
    return {
        "mode": mode,
        "n_int": n_int,
        "n_residual_rows": int(fit.j_res.shape[0]),
        "n_params": fit.n_params,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / signal_rms,
        "rank_1e8": sp["rank_1e8"],
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--n-int", type=int, default=20)
    ap.add_argument("--n-bc", type=int, default=40)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000,
                    help="Adam warm-up steps (also total steps for --optimizer adam)")
    ap.add_argument("--lbfgs-iters", type=int, default=1200)
    ap.add_argument("--optimizer", default="adam+lbfgs",
                    choices=["adam", "lbfgs", "adam+lbfgs"])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--colloc-nints", type=int, nargs="+", default=[12, 16, 24])
    ap.add_argument("--out", default="q11_2d.json")
    a = ap.parse_args()

    print("=" * 78)
    print("Q11 - 2D Poisson")
    print("=" * 78)
    t0 = time.time()
    cfgs = [(k, a.n_int, a.n_bc, a.width, a.steps, a.seed,
             a.lbfgs_iters, a.optimizer) for k in a.modes]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_full, cfgs):
            rows.append(r)
            print(
                f"  k={r['mode']}  rows={r['n_residual_rows']:4d}  "
                f"fit/sig={r['fit_over_signal']:7.3f}  "
                f"rank={r['rank_1e8']:3d}/{r['n_params']:4d}  "
                f"PR={r['participation_ratio']:5.2f}  decay={r['decay_per_index']:.3f}  "
                f"kappa={r['kappa']:7.2f}  a*={r['alpha_star']:.2e}  "
                f"cov1={r['cov_err_1st']:5.2f}  cov2={r['cov_err_2nd']:5.2f}  "
                f"null={r['null_share']:.2f}  PPC={r['ppc_mean']:7.1f}",
                flush=True,
            )

    print("\n  collocation sweep at k=2")
    coll_cfgs = [(2, n, a.n_bc, a.width, a.steps, a.seed,
                  a.lbfgs_iters, a.optimizer) for n in a.colloc_nints]
    coll = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_spectrum, coll_cfgs):
            coll.append(r)
            print(
                f"    n_int={r['n_int']:2d}  rows={r['n_residual_rows']:4d}  "
                f"fit/sig={r['fit_over_signal']:7.3f}  rank={r['rank_1e8']:3d}  "
                f"PR={r['participation_ratio']:5.2f}  decay={r['decay_per_index']:.3f}",
                flush=True,
            )

    out = {
        "config": vars(a),
        "runtime_s": round(time.time() - t0, 1),
        "rows": rows,
        "collocation": coll,
    }
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
