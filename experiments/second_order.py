"""Q1: second-order push-forward of a Bayesian PINN.

Given theta ~ N(theta*, alpha*Sigma), the exact push-forward is

    f(theta*+delta) = f* + J delta + 1/2 delta^T H_f delta + O(delta^3)

We test three approximations against the exact network:

    1st order : f1 = f* + J delta
    2nd order : f2 = f* + J delta + 1/2 delta^T H_f delta
    exact     : f(theta*+delta)

and ask whether the second-order term repairs the covariance and the
predictive interval calibration.

Also decomposes delta into the row space and null space of the residual
Jacobian, to test the hypothesis that the failure is driven by the
p - rank(J) unconstrained directions.

Important scope note: the posterior predictive check (chi^2 on the residual)
is a property of the *weight* draws, not of the expansion order. Both f1 and
f2 use the same theta draws, so the PPC cannot be repaired by adding a
push-forward term. It is reported anyway to keep the two failures separate.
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
from torch.func import jvp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    Problem,
    cholesky_safe,
    covariance,
    exact_u,
    nonlinearity_index,
    output_jacobian,
    train_pinn,
    weighted_residual,
)
from torch.nn.utils import vector_to_parameters  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
SIGNAL_RMS = float(np.sqrt(np.mean(exact_u(X_TEST.numpy().ravel()) ** 2)))


# --------------------------------------------------------------------------
# Pure functional forward, so jvp can differentiate wrt the flat parameter
# vector without touching module state.
# --------------------------------------------------------------------------


def layer_specs(model: torch.nn.Module):
    specs = []
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    for i, m in enumerate(linears):
        specs.append((m.in_features, m.out_features, i < len(linears) - 1))
    return specs


def forward_flat(theta: torch.Tensor, x: torch.Tensor, specs) -> torch.Tensor:
    idx = 0
    h = x
    for fi, fo, act in specs:
        W = theta[idx : idx + fi * fo].view(fo, fi)
        idx += fi * fo
        b = theta[idx : idx + fo]
        idx += fo
        h = h @ W.T + b
        if act:
            h = torch.tanh(h)
    return h


def exact_samples(theta, deltas, x, specs):
    out = torch.empty(deltas.shape[0], x.shape[0])
    for s in range(deltas.shape[0]):
        out[s] = forward_flat(theta + deltas[s], x, specs).reshape(-1)
    return out


def quadratic_forms(theta, deltas, x, specs):
    """q[s, i] = delta_s^T H_i delta_s for every test point i."""
    S, D = deltas.shape[0], x.shape[0]
    q = torch.zeros(S, D)
    for s in range(S):
        d = deltas[s]

        def g(th):
            return jvp(lambda t: forward_flat(t, x, specs).reshape(-1), (th,), (d,))[1]

        _, q[s] = jvp(g, (theta,), (d,))
    return q


# --------------------------------------------------------------------------
# Core experiment
# --------------------------------------------------------------------------


def run_config(cfg):
    sigma_prior, alpha, widths, steps, n_int, seed, n_samples = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=sigma_prior, seed=seed, n_int=n_int)
    fit = train_pinn(p, widths=widths, steps=steps)
    specs = layer_specs(fit.model)
    theta = fit.theta

    # sanity: functional forward must reproduce the module
    assert torch.allclose(
        forward_flat(theta, X_TEST, specs).reshape(-1),
        fit.model(X_TEST).reshape(-1),
        atol=1e-10,
    ), "forward_flat does not match the module"

    j_test = output_jacobian(fit.model, X_TEST)
    f_star = fit.model(X_TEST).reshape(-1).detach()

    # rank of the residual Jacobian -> number of constrained directions
    jr = fit.j_res
    rank = int(torch.linalg.matrix_rank(jr))
    n_params = theta.numel()

    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed + 77)
    z = torch.randn(n_samples, n_params, generator=gen)
    deltas = (z @ L.T) * math.sqrt(alpha)

    jd = deltas @ j_test.T                       # (S, D) first-order term
    q = quadratic_forms(theta, deltas, X_TEST, specs)
    f_exact = exact_samples(theta, deltas, X_TEST, specs)

    f1 = f_star.unsqueeze(0) + jd
    f2 = f_star.unsqueeze(0) + jd + 0.5 * q

    def stats(f):
        c = covariance(f)
        return c

    c_ex, c1, c2 = stats(f_exact), stats(f1), stats(f2)
    e1 = float(torch.linalg.norm(f_exact - f1, dim=1).mean())
    e2 = float(torch.linalg.norm(f_exact - f2, dim=1).mean())
    el = float(torch.linalg.norm(jd, dim=1).mean())

    def rel(a, b):
        return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))

    # null-space decomposition of delta
    U, S, Vh = torch.linalg.svd(jr, full_matrices=False)
    Vr = Vh[:rank]
    d_par = (deltas @ Vr.T) @ Vr
    d_perp = deltas - d_par
    f_par = exact_samples(theta, d_par, X_TEST, specs) - f_star
    f_perp = exact_samples(theta, d_perp, X_TEST, specs) - f_star
    lin_par = float(torch.linalg.norm(d_par @ j_test.T, dim=1).mean())
    lin_perp = float(torch.linalg.norm(d_perp @ j_test.T, dim=1).mean())

    return {
        "sigma_prior": sigma_prior,
        "alpha": alpha,
        "widths": list(widths),
        "n_params": n_params,
        "rank_J": rank,
        "null_dim": n_params - rank,
        "tau_1st": e1 / el,
        "tau_2nd": e2 / el,
        "cov_err_1st": rel(c1, c_ex),
        "cov_err_2nd": rel(c2, c_ex),
        "lin_sd_over_signal": float(torch.sqrt(torch.diag(c1)).mean()) / SIGNAL_RMS,
        "nl_sd_over_signal": float(torch.sqrt(torch.diag(c_ex)).mean()) / SIGNAL_RMS,
        "sd2_over_signal": float(torch.sqrt(torch.diag(c2)).mean()) / SIGNAL_RMS,
        "func_change_rowspace": float(torch.linalg.norm(f_par, dim=1).mean()),
        "func_change_nullspace": float(torch.linalg.norm(f_perp, dim=1).mean()),
        "linear_rowspace": lin_par,
        "linear_nullspace": lin_perp,
        "max_err": fit.max_err,
    }


def part_mechanism(priors, alphas, steps, n_int, workers):
    print("\n" + "=" * 78, flush=True)
    print("Q1a - second-order push-forward and the null-space mechanism", flush=True)
    print("=" * 78, flush=True)
    cfgs = [(sp, a, (16, 16), steps, n_int, 3, 300) for sp in priors for a in alphas]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_config, cfgs):
            rows.append(r)
            print(
                f"  sp={r['sigma_prior']:<5g} a={r['alpha']:<7g} "
                f"rank={r['rank_J']:3d}/{r['n_params']:3d} "
                f"tau1={r['tau_1st']:7.2f} tau2={r['tau_2nd']:7.3f} "
                f"coverr1={r['cov_err_1st']:9.2f} coverr2={r['cov_err_2nd']:7.3f} "
                f"sd1/sig={r['lin_sd_over_signal']:5.2f} sd2/sig={r['sd2_over_signal']:6.2f} "
                f"sd_ex/sig={r['nl_sd_over_signal']:6.2f}",
                flush=True,
            )
    return rows


def part_nullspace(priors, steps, n_int, workers):
    print("\n" + "=" * 78, flush=True)
    print("Q1b - where does the function change come from?", flush=True)
    print("=" * 78, flush=True)
    print("  delta split into row(J) and null(J); f* shift measured separately", flush=True)
    cfgs = [(sp, 1.0, (16, 16), steps, n_int, 3, 300) for sp in priors]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_config, cfgs):
            rows.append(r)
            print(
                f"  sp={r['sigma_prior']:<5g} rank={r['rank_J']:3d} null={r['null_dim']:3d}  "
                f"|Df| row={r['func_change_rowspace']:.4f} null={r['func_change_nullspace']:.4f}  "
                f"|Jd| row={r['linear_rowspace']:.4f} null={r['linear_nullspace']:.2e}",
                flush=True,
            )
    return rows


# --------------------------------------------------------------------------
# Q1c - does the second-order predictive restore calibration?
# --------------------------------------------------------------------------


def _one_cal(cfg):
    d, sigma_prior, widths, steps, n_int, sigma_y = cfg
    torch.set_num_threads(1)
    p = Problem(n_obs=20, sigma_prior=sigma_prior, sigma_y=sigma_y,
                seed=100 + d, noise_seed=1000 + d, n_int=n_int)
    fit = train_pinn(p, widths=widths, steps=steps)
    specs = layer_specs(fit.model)
    theta = fit.theta
    j_test = output_jacobian(fit.model, X_TEST)
    f_star = fit.model(X_TEST).reshape(-1).detach()

    S = 300
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(900 + d)
    z = torch.randn(S, theta.numel(), generator=gen)
    deltas = z @ L.T

    jd = deltas @ j_test.T
    q = quadratic_forms(theta, deltas, X_TEST, specs)
    f1 = f_star.unsqueeze(0) + jd
    f2 = f_star.unsqueeze(0) + jd + 0.5 * q

    rng = np.random.default_rng(5000 + d)
    y = exact_u(X_TEST.numpy().ravel()) + sigma_y * rng.standard_normal(41)

    ZQ = {0.5: 0.6744897501960817, 0.8: 1.2815515655446004, 0.95: 1.959963984540054}

    out = {"d": d, "methods": {}}
    for name, f in (("1st", f1), ("2nd", f2)):
        mu = f.mean(0).numpy()
        var = np.diag(covariance(f).numpy()) + sigma_y**2
        s = np.sqrt(var)
        out["methods"][name] = {
            "cov": {str(k): float(np.mean(np.abs(y - mu) <= zq * s)) for k, zq in ZQ.items()},
            "width95": float(np.mean(2 * ZQ[0.95] * s)),
            "nll": float(np.mean(0.5 * np.log(2 * np.pi * var) + (y - mu) ** 2 / (2 * var))),
        }
    return out


def part_calibration(sigma_prior, steps, n_int, n_datasets, sigma_y, workers):
    print("\n" + "=" * 78, flush=True)
    print(f"Q1c - calibration of 1st vs 2nd order (sigma_y={sigma_y})", flush=True)
    print("=" * 78, flush=True)
    cfgs = [(d, sigma_prior, (16, 16), steps, n_int, sigma_y) for d in range(n_datasets)]
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_one_cal, cfgs)):
            res.append(r)
            if (i + 1) % max(1, n_datasets // 4) == 0:
                print(f"    ... {i + 1}/{n_datasets}", flush=True)
    out = {"sigma_prior": sigma_prior, "sigma_y": sigma_y, "methods": {}}
    for m in ("1st", "2nd"):
        cov = {k: float(np.mean([r["methods"][m]["cov"][k] for r in res])) for k in ("0.5", "0.8", "0.95")}
        out["methods"][m] = {
            "coverage": cov,
            "width95": float(np.mean([r["methods"][m]["width95"] for r in res])),
            "nll": float(np.mean([r["methods"][m]["nll"] for r in res])),
        }
        print(f"  {m} order  cov50={cov['0.5']:.3f} cov80={cov['0.8']:.3f} "
              f"cov95={cov['0.95']:.3f} width95={out['methods'][m]['width95']:.4f} "
              f"nll={out['methods'][m]['nll']:.2f}", flush=True)
    return out


def _one_rank(cfg):
    widths, n_int, steps, seed = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=0.2, seed=seed, n_int=n_int)
    fit = train_pinn(p, widths=widths, steps=steps)
    s = torch.linalg.svdvals(fit.j_res)
    s0 = float(s[0])
    r8 = int(torch.linalg.matrix_rank(fit.j_res, tol=s0 * 1e-8))
    r6 = int(torch.linalg.matrix_rank(fit.j_res, tol=s0 * 1e-6))
    return {
        "width": widths[0],
        "n_int": n_int,
        "n_rows": int(fit.j_res.shape[0]),
        "n_params": fit.n_params,
        "rank_tol1e8": r8,
        "rank_tol1e6": r6,
        "null_dim": fit.n_params - r8,
        "s5_over_s0": float(s[min(4, len(s) - 1)] / s0),
        "max_err": fit.max_err,
    }


def part_rank(widths_list, n_ints, steps, workers):
    print("\n" + "=" * 78, flush=True)
    print("Q1d - how many directions do the data actually constrain?", flush=True)
    print("=" * 78, flush=True)
    cfgs = [((w, w), n, steps, 3) for w in widths_list for n in n_ints]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one_rank, cfgs):
            rows.append(r)
            print(
                f"  width={r['width']:3d} n_int={r['n_int']:4d} rows={r['n_rows']:4d} "
                f"params={r['n_params']:5d} rank={r['rank_tol1e8']:3d} "
                f"(tol1e-6: {r['rank_tol1e6']:3d}) null={r['null_dim']:5d} "
                f"fit={r['max_err']:.1e}",
                flush=True,
            )
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--datasets", type=int, default=20)
    ap.add_argument("--priors", type=float, nargs="+", default=[0.05, 0.2])
    ap.add_argument("--alphas", type=float, nargs="+", default=[1e-2, 1e-1, 1.0])
    ap.add_argument("--sigma-y", type=float, default=0.001)
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()

    t0 = time.time()
    out = {"config": vars(a)}
    if "a" not in a.skip:
        out["mechanism"] = part_mechanism(a.priors, a.alphas, a.steps, a.n_int, a.workers)
    if "b" not in a.skip:
        out["nullspace"] = part_nullspace(a.priors, a.steps, a.n_int, a.workers)
    if "c" not in a.skip:
        out["calibration"] = part_calibration(0.2, a.steps, a.n_int, a.datasets,
                                              a.sigma_y, a.workers)
    if "d" not in a.skip:
        out["rank"] = part_rank([8, 16, 32], [60, 120, 300], a.steps, a.workers)
    out["runtime_s"] = time.time() - t0
    path = OUT / "second_order_results.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}   ({out['runtime_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
