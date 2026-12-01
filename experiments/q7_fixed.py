"""Q7 fixed: effective dimension vs complexity at constant signal-to-noise.

The original Q7 used u = sqrt(2) sin(k pi x)/(k pi)^2, so the solution
amplitude fell as k^-2 while sigma_pde stayed fixed and the L2 weight prior
penalised the large first-layer weights a tanh net needs to oscillate.  At
k=16 the MAP collapsed towards u = 0 (fit/signal 2.2-2.8).

Here the target has unit amplitude at every k,

    -u'' = (k pi)^2 sin(k pi x),   u = sin(k pi x),

and sigma_pde = 0.05 (k pi)^2 / pi^2 keeps the PDE noise at a fixed fraction
of the source, so only the field's complexity changes.  We sweep two prior
scales (0.2 and 1.0) to separate "the prior forbids high frequencies" from
"the field is complex", and report only well-fit runs (fit/signal < 0.1) as
evidence for the complexity law.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import Problem, nonlinearity_index, spectrum_stats, train_pinn  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 321).reshape(-1, 1)


class UnitSineProblem(Problem):
    def exact(self, x):
        return np.sin(self.mode * np.pi * x)

    def source(self, x):
        return (self.mode * math.pi) ** 2 * torch.sin(self.mode * math.pi * x)


def run_one(cfg):
    k, width, sp, n_int, seed = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    p = UnitSineProblem(solution="sine", mode=k, sigma_prior=sp, seed=seed, n_int=n_int,
                        sigma_pde=0.05 * k ** 2, sigma_bc=0.005)
    t0 = time.time()
    fit = train_pinn(p, (width, width), steps=4000, optimizer="adam+lbfgs",
                     lbfgs_iters=3000, adam_warmup=4000)
    xt = X_TEST.numpy().ravel()
    signal_rms = float(np.sqrt(np.mean(p.exact(xt) ** 2)))
    sp_stats = spectrum_stats(fit.j_res)
    tau = nonlinearity_index(fit, X_TEST, alpha=1.0, n_samples=200, seed=seed)["tau"]
    return {
        "mode": k, "width": width, "sigma_prior": sp, "n_int": n_int,
        "n_params": fit.n_params, "train_s": round(time.time() - t0, 1),
        "fit_max_err": fit.max_err, "fit_over_signal": fit.max_err / signal_rms,
        "well_fit": bool(fit.max_err / signal_rms < 0.1),
        "rank_1e8": sp_stats["rank_1e8"], "rank_1e6": sp_stats["ranks"][str(1e-6)],
        "participation_ratio": sp_stats["participation_ratio"],
        "decay_per_index": sp_stats["decay_per_index"], "tau": tau,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--widths", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--priors", type=float, nargs="+", default=[0.2, 1.0])
    ap.add_argument("--n-int", type=int, default=400)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="q7_fixed.json")
    a = ap.parse_args()
    cfgs = [(k, w, s, a.n_int, a.seed) for s in a.priors for w in a.widths for k in a.modes]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_one, cfgs):
            rows.append(r)
            print(f"  sp={r['sigma_prior']:.1f} w={r['width']:2d} k={r['mode']:2d} "
                  f"fit/sig={r['fit_over_signal']:8.4f} {'OK ' if r['well_fit'] else 'BAD'} "
                  f"rank8={r['rank_1e8']:3d} rank6={r['rank_1e6']:3d} "
                  f"PR={r['participation_ratio']:5.2f} tau={r['tau']:7.1f} ({r['train_s']}s)",
                  flush=True)
    out = {"config": vars(a), "runtime_s": round(time.time() - t0, 1), "rows": rows}
    (OUT / a.out).write_text(json.dumps(out, indent=2))
    print(f"saved -> {OUT / a.out}")


if __name__ == "__main__":
    main()
