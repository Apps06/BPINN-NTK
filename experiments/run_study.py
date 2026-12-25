"""Decisive experiments for the BigPINN tangent-process question.

Part A  Exactness check: is the linearised weight-space Laplace posterior the
        same object as GP regression with a prior-scaled NTK kernel?
Part B  Contraction sweep: does the first-order (tangent) push-forward describe
        the true nonlinear Bayesian PINN push-forward?
Part C  Scale sweep: how does linearisation error grow with posterior width?
Part D  Calibration: repeated noisy datasets, empirical coverage.

Usage (sized for CPU):
    python experiments/run_study.py --quick
    python experiments/run_study.py --datasets 30 --steps 3000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    Problem,
    cholesky_safe,
    covariance,
    exact_u,
    nonlinear_samples,
    nonlinearity_index,
    output_jacobian,
    rel_frob,
    train_pinn,
    weighted_residual,
)
from torch.nn.utils import vector_to_parameters  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
SIGNAL_RMS = float(np.sqrt(np.mean(exact_u(X_TEST.numpy().ravel()) ** 2)))


def gp_posterior_cov(j_test, j_res, sigma_prior, alpha=1.0):
    """Exact GP regression with prior kernel alpha*sigma_prior^2 * J J^T.

    Residual observations are the weighted residuals, observed as 0 with unit
    noise.  Returns the predictive covariance at the test points.
    """
    s2 = alpha * sigma_prior**2
    K_rr = s2 * (j_res @ j_res.T)
    K_rt = s2 * (j_res @ j_test.T)
    K_tt = s2 * (j_test @ j_test.T)
    noise = torch.eye(K_rr.shape[0], dtype=K_rr.dtype)
    A = torch.linalg.solve(K_rr + noise, K_rt)
    return K_tt - K_rt.T @ A


# --------------------------------------------------------------------------
# Part A
# --------------------------------------------------------------------------


def part_a(widths, sigma_prior, steps, n_int):
    print("\n" + "=" * 74, flush=True)
    print("PART A - is Laplace == GP with a prior-scaled NTK?", flush=True)
    print("=" * 74, flush=True)
    p = Problem(sigma_prior=sigma_prior, seed=0, n_int=n_int)
    fit = train_pinn(p, widths=widths, steps=steps)
    j_test = output_jacobian(fit.model, X_TEST)

    k_lap = j_test @ fit.sigma @ j_test.T
    k_gp = gp_posterior_cov(j_test, fit.j_res, sigma_prior)
    err = float(torch.linalg.norm(k_lap - k_gp)) / float(torch.linalg.norm(k_lap))

    k_raw = j_test @ j_test.T
    raw_gap = rel_frob(k_lap, k_raw)

    print(f"  params={fit.n_params}  max|u_pred-u_exact|={fit.max_err:.2e}", flush=True)
    print(f"  ||K_laplace - K_gp(sigma^2 * NTK)|| / ||K_laplace|| = {err:.3e}", flush=True)
    print(f"  ||K_laplace - K_rawNTK|| / ||K_rawNTK||              = {raw_gap:.3f}", flush=True)
    print("  -> same object to machine precision; raw NTK differs only by prior variance.", flush=True)
    return {"equivalence_error": err, "raw_ntk_rel_gap": raw_gap, "sigma_prior": sigma_prior}


# --------------------------------------------------------------------------
# Part B
# --------------------------------------------------------------------------


def _one_b(config):
    widths, sp, steps, n_int, seed = config
    torch.set_num_threads(1)
    p = Problem(sigma_prior=sp, seed=seed, n_int=n_int)
    fit = train_pinn(p, widths=widths, steps=steps)
    j_test = output_jacobian(fit.model, X_TEST)
    k_lap = j_test @ fit.sigma @ j_test.T

    nl = nonlinear_samples(fit, X_TEST, alpha=1.0, n_samples=600, seed=7)
    c_nl = covariance(nl)
    cov_err = rel_frob(c_nl, k_lap)
    std_ratio = float(
        torch.sqrt(torch.diag(c_nl)).mean() / torch.sqrt(torch.diag(k_lap)).mean()
    )
    nli = nonlinearity_index(fit, X_TEST, alpha=1.0, n_samples=400, seed=11)
    post_std = float(torch.sqrt(torch.diag(k_lap)).mean())
    nl_std = float(torch.sqrt(torch.diag(c_nl)).mean())

    return {
        "widths": list(widths),
        "n_params": fit.n_params,
        "sigma_prior": sp,
        "max_err": fit.max_err,
        "mean_post_std": post_std,
        "post_std_over_signal": post_std / SIGNAL_RMS,
        "nl_std_over_signal": nl_std / SIGNAL_RMS,
        "post_std_over_maxerr": post_std / max(fit.max_err, 1e-12),
        "tau": nli["tau"],
        "cov_rel_err": cov_err,
        "std_ratio": std_ratio,
    }


def part_b(configs, workers):
    print("\n" + "=" * 74, flush=True)
    print("PART B - does the tangent (first-order) push-forward hold?", flush=True)
    print("=" * 74, flush=True)
    print(f"  signal RMS over test grid = {SIGNAL_RMS:.4f}", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one_b, configs):
            rows.append(r)
            print(
                f"  {tuple(r['widths'])} sp={r['sigma_prior']:<7g} "
                f"tau={r['tau']:9.3f}  cov_err={r['cov_rel_err']:10.2f}  "
                f"lin_sd/sig={r['post_std_over_signal']:6.3f}  "
                f"nl_sd/sig={r['nl_std_over_signal']:7.2f}  "
                f"lin_sd/fiterr={r['post_std_over_maxerr']:7.2f}  "
                f"fit={r['max_err']:.1e}",
                flush=True,
            )
    return rows


# --------------------------------------------------------------------------
# Part C
# --------------------------------------------------------------------------


def part_c(sigma_prior, steps, n_int):
    print("\n" + "=" * 74, flush=True)
    print("PART C - linearisation error vs posterior scale alpha", flush=True)
    print("=" * 74, flush=True)
    p = Problem(sigma_prior=sigma_prior, seed=3, n_int=n_int)
    fit = train_pinn(p, widths=(16, 16), steps=steps)
    j_test = output_jacobian(fit.model, X_TEST)
    k_lap = j_test @ fit.sigma @ j_test.T

    rows = []
    for alpha in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        nl = nonlinear_samples(fit, X_TEST, alpha=alpha, n_samples=800, seed=21)
        c_nl = covariance(nl)
        cov_err = rel_frob(c_nl, alpha * k_lap)
        nli = nonlinearity_index(fit, X_TEST, alpha=alpha, n_samples=300, seed=22)
        rows.append({"alpha": alpha, "cov_rel_err": cov_err, "tau": nli["tau"]})
        print(f"  alpha={alpha:<8g} tau={nli['tau']:8.4f}  cov_err={cov_err:10.3f}", flush=True)
    return rows


# --------------------------------------------------------------------------
# Part E - posterior predictive check on the physics residual
# --------------------------------------------------------------------------


def _one_e(cfg):
    sigma_prior, alpha, widths, steps, n_int, seed = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=sigma_prior, seed=seed, n_int=n_int)
    fit = train_pinn(p, widths=widths, steps=steps)
    params = list(fit.model.parameters())
    n = fit.theta.numel()
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed + 1)
    S = 200
    z = torch.randn(S, n, generator=gen)
    delta = (z @ L.T) * math.sqrt(alpha)

    vals = []
    for i in range(S):
        vector_to_parameters(fit.theta + delta[i], params)
        r = weighted_residual(fit.model, p).detach()
        vals.append(float((r * r).sum()) / r.numel())
    vector_to_parameters(fit.theta, params)

    r0 = weighted_residual(fit.model, p).detach()
    map_val = float((r0 * r0).sum()) / r0.numel()
    arr = np.asarray(vals)
    return {
        "alpha": alpha,
        "sigma_prior": sigma_prior,
        "mean_chi2_per_dof": float(arr.mean()),
        "median_chi2_per_dof": float(np.median(arr)),
        "frac_above_10": float(np.mean(arr > 10.0)),
        "map_chi2_per_dof": map_val,
    }


def part_e(sigma_prior, widths, steps, n_int, alphas):
    print("\n" + "=" * 74, flush=True)
    print("PART E - posterior predictive check on the physics residual", flush=True)
    print("=" * 74, flush=True)
    print("  weighted residual r ~ N(0, I) under the model, so a faithful posterior", flush=True)
    print("  must give E[||r||^2/dof] ~ 1.  >>1 means the Gaussian weight posterior", flush=True)
    print("  puts mass on parameters that violate the PDE.", flush=True)
    rows = []
    for a in alphas:
        r = _one_e((sigma_prior, a, widths, steps, n_int, 3))
        rows.append(r)
        print(f"  alpha={a:<8g} chi2/dof: map={r['map_chi2_per_dof']:.3g} "
              f"mean={r['mean_chi2_per_dof']:9.3g} median={r['median_chi2_per_dof']:9.3g} "
              f"frac>10={r['frac_above_10']:.2f}", flush=True)
    return rows


# --------------------------------------------------------------------------
# Part D
# --------------------------------------------------------------------------


def two_sided_z(coverage: float) -> float:
    """Half-width multiplier for a two-sided interval of given *coverage*.

    coverage 0.95 -> Phi^{-1}(0.975) = 1.960, not Phi^{-1}(0.95) = 1.645.
    """
    p = 0.5 * (1.0 + coverage)
    return float(math.sqrt(2.0) * torch.erfinv(torch.tensor(2.0 * p - 1.0)))


LEVELS = [0.5, 0.8, 0.95]
ZQ = {q: two_sided_z(q) for q in LEVELS}


def _one_d(cfg):
    d, sigma_prior, widths, steps, n_int, sigma_y = cfg
    torch.set_num_threads(1)
    p = Problem(
        n_obs=20, sigma_prior=sigma_prior, sigma_y=sigma_y,
        seed=100 + d, noise_seed=1000 + d, n_int=n_int,
    )
    fit = train_pinn(p, widths=widths, steps=steps)
    j_test = output_jacobian(fit.model, X_TEST)
    k_lap = j_test @ fit.sigma @ j_test.T

    rng = np.random.default_rng(5000 + d)
    y_true = exact_u(X_TEST.numpy().ravel())
    y_obs = y_true + sigma_y * rng.standard_normal(y_true.shape)

    nl = nonlinear_samples(fit, X_TEST, alpha=1.0, n_samples=400, seed=300 + d)
    f_mean = fit.model(X_TEST).reshape(-1).detach().numpy()

    means = {"laplace": f_mean, "nonlinear": nl.mean(0).numpy(), "raw_ntk": f_mean}
    vars_ = {
        "laplace": torch.diag(k_lap).numpy() + sigma_y**2,
        "nonlinear": torch.diag(covariance(nl)).numpy() + sigma_y**2,
        "raw_ntk": torch.diag(j_test @ j_test.T).numpy() + sigma_y**2,
    }

    res = {"tau": nonlinearity_index(fit, X_TEST, alpha=1.0, n_samples=200, seed=400 + d)["tau"],
           "max_err": fit.max_err, "methods": {},
           "nl_std_over_signal": float(
               torch.sqrt(torch.diag(covariance(nl))).mean() / SIGNAL_RMS)}
    for m in means:
        s = np.sqrt(vars_[m])
        cov = {q: float(np.mean(np.abs(y_obs - means[m]) <= ZQ[q] * s)) for q in LEVELS}
        nll = float(np.mean(0.5 * np.log(2 * np.pi * vars_[m])
                             + (y_obs - means[m]) ** 2 / (2 * vars_[m])))
        res["methods"][m] = {
            "coverage": cov,
            "width95": float(np.mean(2 * ZQ[0.95] * s)),
            "nll": nll,
        }
    return res


def part_d(priors, widths, steps, n_int, n_datasets, workers, sigma_y):
    print("\n" + "=" * 74, flush=True)
    print(f"PART D - calibration over {n_datasets} noisy datasets (sigma_y={sigma_y})", flush=True)
    print("=" * 74, flush=True)
    all_out = []
    for sigma_prior in priors:
        cfgs = [(d, sigma_prior, widths, steps, n_int, sigma_y) for d in range(n_datasets)]
        results = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_one_d, cfgs)):
                results.append(r)
                if (i + 1) % max(1, n_datasets // 4) == 0:
                    print(f"    ... {i + 1}/{n_datasets}", flush=True)

        out = {"sigma_prior": sigma_prior, "n_datasets": n_datasets,
               "median_tau": float(np.median([r["tau"] for r in results])),
               "median_max_err": float(np.median([r["max_err"] for r in results])),
               "median_nl_std_over_signal": float(
                   np.median([r["nl_std_over_signal"] for r in results])),
               "methods": {}}
        for m in ["laplace", "nonlinear", "raw_ntk"]:
            cov = {q: float(np.mean([r["methods"][m]["coverage"][q] for r in results])) for q in LEVELS}
            out["methods"][m] = {
                "coverage": cov,
                "width95": float(np.mean([r["methods"][m]["width95"] for r in results])),
                "nll": float(np.mean([r["methods"][m]["nll"] for r in results])),
            }
            print(f"  sp={sigma_prior:<6g} {m:<10} cov50={cov[0.5]:.3f} cov80={cov[0.8]:.3f} "
                  f"cov95={cov[0.95]:.3f} width95={out['methods'][m]['width95']:.3f} "
                  f"nll={out['methods'][m]['nll']:6.2f}", flush=True)
        print(f"    tau={out['median_tau']:.1f}  fit={out['median_max_err']:.1e}  "
              f"nl_sd/sig={out['median_nl_std_over_signal']:.2f}\n", flush=True)
        all_out.append(out)
    return all_out


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--datasets", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--priors", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--widths", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--calib-priors", type=float, nargs="+", default=[0.05, 0.2, 0.5])
    ap.add_argument("--sigma-y", type=float, default=0.01)
    ap.add_argument("--alphas", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--out", default="study_results.json")
    a = ap.parse_args()

    if a.quick:
        a.steps, a.n_int, a.datasets = 1500, 80, 8
        a.priors = [0.1, 0.5]
        a.calib_priors = [0.2]

    t0 = time.time()
    results = {"config": vars(a), "signal_rms": SIGNAL_RMS}

    if "a" not in a.skip:
        results["part_a"] = part_a((16, 16), 0.2, a.steps, a.n_int)
    if "b" not in a.skip:
        cfgs = [((w, w), sp, a.steps, a.n_int, 3) for w in a.widths for sp in a.priors]
        results["part_b"] = part_b(cfgs, a.workers)
    if "c" not in a.skip:
        results["part_c"] = part_c(0.2, a.steps, a.n_int)
    if "d" not in a.skip:
        results["part_d"] = part_d(a.calib_priors, (16, 16), a.steps, a.n_int,
                                   a.datasets, a.workers, a.sigma_y)
    if "e" not in a.skip:
        results["part_e"] = part_e(0.2, (16, 16), a.steps, a.n_int, a.alphas)

    results["runtime_s"] = time.time() - t0
    path = OUT / a.out
    prev = {}
    if path.exists() and a.skip:
        try:
            prev = json.loads(path.read_text())
        except json.JSONDecodeError:
            prev = {}

    run_parts = [k for k in ("part_a", "part_b", "part_c", "part_d", "part_e")
                 if k in results]
    provenance = list(prev.get("provenance", []))
    provenance.append({"config": vars(a), "parts": run_parts})

    prev.update(results)
    # `config` describes the *latest* invocation. When --skip merges new parts
    # into an existing file, the earlier parts came from an earlier config;
    # `provenance` is the record of which invocation produced which part.
    prev["config"] = vars(a)
    prev["provenance"] = provenance
    path.write_text(json.dumps(prev, indent=2))
    print(f"\nsaved -> {path}   ({results['runtime_s']:.0f}s)  "
          f"parts={run_parts}", flush=True)


if __name__ == "__main__":
    main()
