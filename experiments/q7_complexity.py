"""Q7: does the effective dimension grow with task complexity?

The 1D Poisson solution in the main study is a parabola. A parabola cannot
distinguish "the data constrain ~13 directions because the field is simple"
from "the data constrain ~13 directions always". This script sweeps the
spatial frequency of a manufactured solution with the *same* unit-RMS source,

    -u''(x) = sqrt(2) sin(k pi x),   u(0)=u(1)=0,
    u(x)    = sqrt(2) sin(k pi x) / (k pi)^2,

so k = 1, 2, 4, 8, 16 changes only the complexity of the field, not the
forcing amplitude or the PDE weights.

For each k we record the fit, the residual-Jacobian spectrum shape (decay
rate, participation ratio, rank at 1e-8) and tau at the nominal posterior.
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

from core import Problem, nonlinearity_index, train_pinn  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 161).reshape(-1, 1)


def spectrum_stats(j: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(j)
    s0 = float(s[0])
    s = (s / s[0]).numpy()
    ranks = {str(tol): int((s > tol).sum())
             for tol in (1e-4, 1e-6, 1e-8, 1e-10)}
    pr = float((s.sum() ** 2) / (s ** 2).sum())
    lead = s[:15]
    decay = float(np.exp(np.polyfit(np.arange(15), np.log(lead), 1)[0]))
    return {
        "s0": s0,
        "rank": ranks,
        "participation_ratio": pr,
        "decay_per_index": decay,
    }


def run_one(cfg):
    mode, n_int, width, steps, seed = cfg
    torch.set_num_threads(1)
    p = Problem(
        solution="sine", mode=mode, sigma_prior=0.2, seed=seed, n_int=n_int
    )
    fit = train_pinn(p, (width, width), steps=steps)

    xt = X_TEST.numpy().ravel()
    signal_rms = float(np.sqrt(np.mean(p.exact(xt) ** 2)))
    st = spectrum_stats(fit.j_res)
    tau = nonlinearity_index(fit, X_TEST, alpha=1.0, n_samples=300, seed=seed)["tau"]

    return {
        "mode": mode,
        "n_int": n_int,
        "width": width,
        "n_params": fit.n_params,
        "signal_rms": signal_rms,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / signal_rms,
        "rank_1e8": st["rank"][str(1e-8)],
        "rank_1e4": st["rank"][str(1e-4)],
        "participation_ratio": st["participation_ratio"],
        "decay_per_index": st["decay_per_index"],
        "tau": tau,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--n-int", type=int, default=240)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="q7_complexity.json")
    a = ap.parse_args()

    print("=" * 78)
    print("Q7 - effective dimension vs spatial complexity")
    print("=" * 78)
    cfgs = [(k, a.n_int, a.width, a.steps, a.seed) for k in a.modes]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_one, cfgs):
            rows.append(r)
            print(
                f"  k={r['mode']:2d}  fit/sig={r['fit_over_signal']:7.3f}  "
                f"rank@1e-8={r['rank_1e8']:3d}/{r['n_params']:4d}  "
                f"PR={r['participation_ratio']:5.2f}  "
                f"decay={r['decay_per_index']:.3f}  tau={r['tau']:8.2f}",
                flush=True,
            )
    out = {"config": vars(a), "runtime_s": time.time() - t0, "rows": rows}
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
