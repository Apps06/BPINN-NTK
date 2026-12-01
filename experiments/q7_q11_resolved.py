"""Q7/Q11 resolved: high-complexity effective dimension with adequate capacity.

Previously:
  - 1D Q7 at width=16/64 (Adam only) left k=8 at fit/sig=0.105 and k=16 at 0.336.
  - 2D Q11 at width=16 (337 params) left k=4 severely underfit (fit/sig=1.63).

Here we use Adam + L-BFGS and adequate capacity:
  - 1D: k = 1, 2, 4, 8, 16 at width=32 and width=64 (n_int=300, adam+lbfgs)
  - 2D: k = 1, 2, 4 at width=32 (1153 params, n_int=30, n_bc=60, adam+lbfgs)

so the complexity -> effective-dimension trend is measured on well-fit solutions
rather than capacity-limited lower bounds.
"""
from __future__ import annotations

import argparse
import json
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
    nonlinearity_index,
    nullspace_split,
    ppc_stats,
    pushforward_stats,
    spectrum_stats,
    train_pinn,
)
from pde2d import (  # noqa: E402
    Problem2D,
    test_grid,
    train_pinn_2d,
    weighted_residual_2d,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST_1D = torch.linspace(0.0, 1.0, 161).reshape(-1, 1)
X_TEST_2D = test_grid(21)


def run_1d(cfg: tuple[int, int, int, int, int, int]) -> dict:
    mode, width, n_int, adam_warmup, lbfgs_iters, seed = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    p = Problem(solution="sine", mode=mode, sigma_prior=0.2, seed=seed, n_int=n_int)
    t0 = time.time()
    fit = train_pinn(
        p,
        (width, width),
        steps=adam_warmup,
        optimizer="adam+lbfgs",
        lbfgs_iters=lbfgs_iters,
        adam_warmup=adam_warmup,
    )
    train_s = time.time() - t0

    xt = X_TEST_1D.numpy().ravel()
    signal_rms = float(np.sqrt(np.mean(p.exact(xt) ** 2)))
    sp = spectrum_stats(fit.j_res)
    tau = nonlinearity_index(fit, X_TEST_1D, alpha=1.0, n_samples=250, seed=seed)["tau"]

    return {
        "dim": 1,
        "mode": mode,
        "width": width,
        "n_int": n_int,
        "n_params": fit.n_params,
        "train_s": round(train_s, 2),
        "signal_rms": signal_rms,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / signal_rms,
        "rank_1e8": sp["rank_1e8"],
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
        "tau": tau,
    }


def run_2d(cfg: tuple[int, int, int, int, int, int, int]) -> dict:
    mode, width, n_int, n_bc, adam_warmup, lbfgs_iters, seed = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    p = Problem2D(n_int=n_int, n_bc=n_bc, sigma_prior=0.2, seed=seed, mode=mode)
    t0 = time.time()
    fit = train_pinn_2d(
        p,
        (width, width),
        steps=adam_warmup,
        optimizer="adam+lbfgs",
        lbfgs_iters=lbfgs_iters,
        adam_warmup=adam_warmup,
    )
    train_s = time.time() - t0

    xt = X_TEST_2D.numpy()
    signal_rms = float(np.sqrt(np.mean(p.exact(xt) ** 2)))
    sp = spectrum_stats(fit.j_res)
    kap = kappa_from_sweep(
        fit, X_TEST_2D, alphas=(1e-3, 1e-2, 1e-1, 1.0), n_samples=150, seed=seed + 11
    )
    pf = pushforward_stats(
        fit, X_TEST_2D, alpha=1.0, n_samples=100, seed=seed + 21, with_second_order=True
    )
    ns = nullspace_split(fit, X_TEST_2D, alpha=1.0, n_samples=80, seed=seed + 31)
    pc = ppc_stats(
        fit, lambda m: weighted_residual_2d(m, p), alpha=1.0, n_samples=80, seed=seed + 41
    )

    return {
        "dim": 2,
        "mode": mode,
        "width": width,
        "n_int": n_int,
        "n_bc": n_bc,
        "n_params": fit.n_params,
        "n_residual_rows": int(fit.j_res.shape[0]),
        "train_s": round(train_s, 2),
        "signal_rms": signal_rms,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / signal_rms,
        "rank_1e8": sp["rank_1e8"],
        "null_dim": fit.n_params - sp["rank_1e8"],
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "cov_err_1st": pf["cov_err_1st"],
        "cov_err_2nd": pf["cov_err_2nd"],
        "null_share": ns["null_share"],
        "ppc_mean": pc["mean_chi2_per_dof"],
        "ppc_frac_gt10": pc["frac_above_10"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="q7_q11_resolved.json")
    a = ap.parse_args()

    t0 = time.time()
    print("=" * 84)
    print("Q7 resolved (1D): k=1,2,4,8,16 at width=32 and width=64 (Adam+L-BFGS)")
    print("=" * 84)
    cfgs_1d = [
        (k, w, 300, 3000, 2500, a.seed)
        for w in (32, 64)
        for k in (1, 2, 4, 8, 16)
    ]
    rows_1d = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_1d, cfgs_1d):
            rows_1d.append(r)
            print(
                f"  1D w={r['width']:2d} k={r['mode']:2d}  fit/sig={r['fit_over_signal']:7.4f}  "
                f"rank@1e-8={r['rank_1e8']:3d}/{r['n_params']:4d}  "
                f"PR={r['participation_ratio']:5.2f}  decay={r['decay_per_index']:.3f}  "
                f"tau={r['tau']:7.1f}  ({r['train_s']:.1f}s)",
                flush=True,
            )

    print("\n" + "=" * 84)
    print("Q11 resolved (2D): k=1,2,4 at width=32 (1153 params, n_int=30, Adam+L-BFGS)")
    print("=" * 84)
    cfgs_2d = [(k, 32, 30, 60, 3000, 3000, a.seed) for k in (1, 2, 4)]
    rows_2d = []
    with ProcessPoolExecutor(max_workers=min(3, a.workers)) as ex:
        for r in ex.map(run_2d, cfgs_2d):
            rows_2d.append(r)
            print(
                f"  2D w={r['width']:2d} k={r['mode']:2d}  fit/sig={r['fit_over_signal']:7.4f}  "
                f"rank@1e-8={r['rank_1e8']:3d}/{r['n_params']:4d}  "
                f"PR={r['participation_ratio']:5.2f}  kap={r['kappa']:6.1f}  "
                f"cov2={r['cov_err_2nd']:.3f}  null={r['null_share']:.3f}  "
                f"PPC={r['ppc_mean']:7.1f}  ({r['train_s']:.1f}s)",
                flush=True,
            )

    out = {
        "config": vars(a),
        "runtime_s": round(time.time() - t0, 2),
        "rows_1d": rows_1d,
        "rows_2d": rows_2d,
    }
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.1f}s)")


if __name__ == "__main__":
    main()
