"""Q2: do the conclusions survive changes of seed and optimiser?

Five seeds x {Adam, L-BFGS}, nominal configuration (width 16x16, n_int 120,
sigma_prior 0.2, 1D Poisson).  For every run we record

    kappa, alpha*        tangent-approximation validity
    spectrum             decay/index, participation ratio, rank at 1e-8
    covariance error     1st and 2nd order against the exact push-forward
    PPC                  chi^2/dof of the weighted PDE residual at alpha=1

The point is falsification: if kappa swings by an order of magnitude, C3/C4
are one-seed artefacts.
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
    Problem,
    kappa_from_sweep,
    nullspace_split,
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


def run_one(cfg):
    seed, optimizer, steps, lbfgs_iters, n_int, width = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=0.2, seed=seed, n_int=n_int)
    t0 = time.time()
    fit = train_pinn(
        p, (width, width), steps=steps, optimizer=optimizer,
        lbfgs_iters=lbfgs_iters,
    )
    train_s = time.time() - t0

    sp = spectrum_stats(fit.j_res)
    kap = kappa_from_sweep(fit, X_TEST, alphas=(1e-3, 1e-2, 1e-1, 1.0),
                           n_samples=250, seed=seed + 11)
    pf = pushforward_stats(fit, X_TEST, alpha=1.0, n_samples=200,
                           seed=seed + 21, with_second_order=True)
    ns = nullspace_split(fit, X_TEST, alpha=1.0, n_samples=150, seed=seed + 31)
    pc = ppc_stats(fit, lambda m: weighted_residual(m, p), alpha=1.0,
                   n_samples=150, seed=seed + 41)

    return {
        "seed": seed,
        "optimizer": optimizer,
        "steps": steps,
        "lbfgs_iters": lbfgs_iters if optimizer == "lbfgs" else 0,
        "n_int": n_int,
        "width": width,
        "n_params": fit.n_params,
        "signal_rms": SIGNAL_RMS,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / SIGNAL_RMS,
        "train_s": round(train_s, 2),
        "rank_1e8": sp["rank_1e8"],
        "null_dim": fit.n_params - sp["rank_1e8"],
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "tau_at_1": kap["tau_at_1"],
        "taus": kap["taus"],
        "cov_err_1st": pf["cov_err_1st"],
        "cov_err_2nd": pf.get("cov_err_2nd"),
        "tau_1st": pf["tau_1st"],
        "tau_2nd": pf.get("tau_2nd"),
        "lin_sd_over_signal": pf["lin_sd"] / SIGNAL_RMS,
        "exact_sd_over_signal": pf["exact_sd"] / SIGNAL_RMS,
        "sd2_over_signal": (pf["sd2"] / SIGNAL_RMS) if "sd2" in pf else None,
        "null_share": ns["null_share"],
        "linear_nullspace": ns["linear_nullspace"],
        "ppc_mean": pc["mean_chi2_per_dof"],
        "ppc_frac_gt10": pc["frac_above_10"],
        "ppc_map": pc["map_chi2_per_dof"],
    }


def summarise(rows, optimizer):
    sub = [r for r in rows if r["optimizer"] == optimizer]
    out = {"n_runs": len(sub)}
    for key in ("kappa", "alpha_star", "rank_1e8", "participation_ratio",
                "decay_per_index", "cov_err_1st", "cov_err_2nd",
                "ppc_mean", "fit_over_signal", "null_share"):
        v = np.asarray([r[key] for r in sub], dtype=float)
        out[key] = {
            "median": float(np.median(v)),
            "min": float(v.min()),
            "max": float(v.max()),
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        }
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--optimizers", nargs="+", default=["adam", "lbfgs"])
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lbfgs-iters", type=int, default=1000)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="q2_seeds.json")
    a = ap.parse_args()

    print("=" * 78)
    print("Q2 - seeds and optimisers")
    print("=" * 78)
    cfgs = [(s, o, a.steps, a.lbfgs_iters, a.n_int, a.width)
            for o in a.optimizers for s in a.seeds]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_one, cfgs):
            rows.append(r)
            print(
                f"  {r['optimizer']:<5} seed={r['seed']}  "
                f"fit/sig={r['fit_over_signal']:6.3f}  "
                f"rank={r['rank_1e8']:2d}  PR={r['participation_ratio']:5.2f}  "
                f"kappa={r['kappa']:7.2f}  slope={r['kappa_slope']:.3f}  "
                f"a*={r['alpha_star']:.2e}  cov1={r['cov_err_1st']:5.2f}  "
                f"cov2={r['cov_err_2nd']:5.2f}  PPC={r['ppc_mean']:7.1f}",
                flush=True,
            )

    out = {
        "config": vars(a),
        "signal_rms": SIGNAL_RMS,
        "runtime_s": round(time.time() - t0, 1),
        "rows": rows,
        "summary": {o: summarise(rows, o) for o in a.optimizers},
    }
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")
    for o, s in out["summary"].items():
        print(f"  {o:<5} kappa median={s['kappa']['median']:.2f} "
              f"[{s['kappa']['min']:.2f}, {s['kappa']['max']:.2f}]  "
              f"alpha* median={s['alpha_star']['median']:.2e}  "
              f"PPC median={s['ppc_mean']['median']:.1f}")


if __name__ == "__main__":
    main()
