"""Q4: does the mechanism survive a Fourier-feature architecture?

The tanh MLP is replaced by

    gamma(x) = [sin(2 pi B x), cos(2 pi B x)],  B ~ N(0, scale^2),
    u(x)     = MLP(gamma(x)),

with B a fixed buffer.  The PDE, prior, collocation grid and optimiser are
unchanged.  We compare the residual-Jacobian spectrum, tangent validity
(kappa, alpha*), null-space share and the 1st/2nd-order covariance error
against the tanh MLP baseline.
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
    FourierMLP,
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


def build_model(arch, width, n_features, scale, seed):
    if arch == "tanh":
        return None
    torch.manual_seed(seed)
    return FourierMLP((width, width), n_features=n_features, scale=scale,
                      feature_seed=seed)


def run_one(cfg):
    arch, width, n_features, scale, steps, n_int, seed = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=0.2, seed=seed, n_int=n_int)
    model = build_model(arch, width, n_features, scale, seed)
    t0 = time.time()
    fit = train_pinn(p, (width, width), steps=steps, model=model)
    train_s = time.time() - t0

    sp = spectrum_stats(fit.j_res)
    kap = kappa_from_sweep(fit, X_TEST, alphas=(1e-3, 1e-2, 1e-1, 1.0),
                           n_samples=200, seed=seed + 11)
    pf = pushforward_stats(fit, X_TEST, alpha=1.0, n_samples=150,
                           seed=seed + 21, with_second_order=True)
    ns = nullspace_split(fit, X_TEST, alpha=1.0, n_samples=120, seed=seed + 31)
    pc = ppc_stats(fit, lambda m: weighted_residual(m, p), alpha=1.0,
                   n_samples=120, seed=seed + 41)

    return {
        "arch": arch,
        "width": width,
        "n_features": n_features if arch == "fourier" else 1,
        "feature_scale": scale if arch == "fourier" else 0.0,
        "n_params": fit.n_params,
        "steps": steps,
        "n_int": n_int,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / SIGNAL_RMS,
        "train_s": round(train_s, 2),
        "rank_1e8": sp["rank_1e8"],
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
        "s5_over_s0": sp["spectrum_top22"][4],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "tau_at_1": kap["tau_at_1"],
        "cov_err_1st": pf["cov_err_1st"],
        "cov_err_2nd": pf["cov_err_2nd"],
        "null_share": ns["null_share"],
        "linear_nullspace": ns["linear_nullspace"],
        "func_change_nullspace": ns["func_change_nullspace"],
        "func_change_rowspace": ns["func_change_rowspace"],
        "ppc_mean": pc["mean_chi2_per_dof"],
        "ppc_frac_gt10": pc["frac_above_10"],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="q4_fourier.json")
    a = ap.parse_args()

    print("=" * 78)
    print("Q4 - tanh MLP vs Fourier-feature MLP")
    print("=" * 78)
    # (arch, width, n_features, scale, steps, n_int, seed)
    cfgs = [
        ("tanh", a.width, 0, 0.0, a.steps, a.n_int, a.seed),
        ("fourier", a.width, 16, 1.0, a.steps, a.n_int, a.seed),
        ("fourier", a.width, 16, 2.0, a.steps, a.n_int, a.seed),
        ("fourier", a.width, 32, 1.0, a.steps, a.n_int, a.seed),
        ("fourier", a.width, 32, 2.0, a.steps, a.n_int, a.seed),
    ]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_one, cfgs):
            rows.append(r)
            label = (f"{r['arch']:<7} nf={r['n_features']:2d} "
                     f"scale={r['feature_scale']:.1f}")
            print(
                f"  {label}  p={r['n_params']:4d}  "
                f"fit/sig={r['fit_over_signal']:7.3f}  "
                f"rank={r['rank_1e8']:2d}  PR={r['participation_ratio']:5.2f}  "
                f"kappa={r['kappa']:8.2f}  a*={r['alpha_star']:.2e}  "
                f"cov1={r['cov_err_1st']:5.2f}  cov2={r['cov_err_2nd']:5.2f}  "
                f"null={r['null_share']:.2f}  PPC={r['ppc_mean']:7.1f}",
                flush=True,
            )

    out = {"config": vars(a), "signal_rms": SIGNAL_RMS,
           "runtime_s": round(time.time() - t0, 1), "rows": rows}
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
