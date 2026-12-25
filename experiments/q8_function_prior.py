"""Q8: can a Gaussian function-space prior fix the null-space problem? (No.)

Q1 established that ~86% of the function change under posterior draws comes
from directions in null(J_res), where J_res is the residual Jacobian at the
MAP. Those directions are also first-order invisible to the output map:
because the linearised PDE determines delta-u from delta-u'' and the boundary
values, rowspace(J_u) is a subspace of rowspace(J_res). Hence

    null(J_res)  subset  null(J_u)  subset  null(J_u')  ...

to numerical precision. A Gaussian prior with a function-space precision
D^T D (D = d(field)/d theta for field = u, u', ...) is therefore *zero* on the
null space, and can only reweight directions the likelihood already sees.

This script measures that claim three ways:

  A. lambda sweep with an H^1 prior: the posterior and the PPC do not move.
  B. overlap of D^T D with null(J_res), for field = u, u', u''.
  C. positive control: an *oracle* prior that penalises null(J_res) directly
     does move the PPC, which localises the failure and shows it is not
     unfixable in principle -- only unfixable by a Gaussian function-space
     prior. Calibration under the oracle prior is measured too.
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
    MLP,
    Problem,
    cholesky_safe,
    covariance,
    jacobian,
    output_jacobian,
    weighted_residual,
)
from second_order import forward_flat, layer_specs, quadratic_forms  # noqa: E402
from torch.nn.utils import parameters_to_vector, vector_to_parameters  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
ZQ = {0.5: 0.6744897501960817, 0.8: 1.2815515655446004, 0.95: 1.959963984540054}


# --------------------------------------------------------------------------
# Training (optionally with an H^1 function-space penalty)
# --------------------------------------------------------------------------


def _derivatives(model, p, order=2):
    """u and its x-derivatives up to `order` at the collocation points."""
    x = p.x_int.clone().detach().requires_grad_(True)
    ds = [model(x)]
    for _ in range(order):
        ds.append(torch.autograd.grad(
            ds[-1], x, torch.ones_like(ds[-1]), create_graph=True)[0])
    return ds


def _residual_and_field(model, p, field_order=1):
    d = _derivatives(model, p, order=max(2, field_order))
    u, du, d2u = d[0], d[1], d[2]
    parts = [
        (-d2u - p.source(p.x_int)).reshape(-1) / p.sigma_pde,
        model(p.x_bc).reshape(-1) / p.sigma_bc,
    ]
    if p.n_obs > 0:
        parts.append((model(p.x_obs).reshape(-1) - p.y_obs.reshape(-1)) / p.sigma_y)
    return torch.cat(parts), d[field_order].reshape(-1)


def field_fn(model, p, order=1):
    return _residual_and_field(model, p, field_order=order)[1]


def train_fs(p, widths=(16, 16), steps=2500, lr=3e-3, lam=0.0, field_order=1):
    torch.manual_seed(p.seed)
    model = MLP(widths)
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        r, field = _residual_and_field(model, p, field_order)
        loss = (
            0.5 * (r * r).sum()
            + 0.5 * sum((q * q).sum() for q in params) / p.sigma_prior**2
            + 0.5 * lam * (field * field).sum() / p.sigma_prior**2
        )
        loss.backward()
        opt.step()
        sched.step()

    r = weighted_residual(model, p)
    j_res = jacobian(lambda: weighted_residual(model, p), params, r.numel())
    d = jacobian(lambda: field_fn(model, p, field_order), params, p.x_int.numel())

    n = parameters_to_vector(params).numel()
    prec = (j_res.T @ j_res + torch.eye(n) / p.sigma_prior**2
            + (lam / p.sigma_prior**2) * (d.T @ d))
    prec = 0.5 * (prec + prec.T)
    sigma = torch.linalg.inv(prec)
    sigma = 0.5 * (sigma + sigma.T)

    with torch.no_grad():
        pred = model(X_TEST).reshape(-1).numpy()
    truth = p.exact(X_TEST.numpy().ravel())
    return {
        "model": model,
        "theta": parameters_to_vector(params).detach().clone(),
        "sigma": sigma,
        "j_res": j_res,
        "j_test": output_jacobian(model, X_TEST),
        "f_star": model(X_TEST).reshape(-1).detach(),
        "max_err": float(np.abs(pred - truth).max()),
        "n_params": n,
    }


# --------------------------------------------------------------------------
# Shared diagnostics
# --------------------------------------------------------------------------


def null_projector(j_res, tol=1e-8):
    s = torch.linalg.svdvals(j_res)
    rank = int(torch.linalg.matrix_rank(j_res, tol=float(s[0]) * tol))
    _, _, Vh = torch.linalg.svd(j_res, full_matrices=False)
    Vr = Vh[:rank]
    n = j_res.shape[1]
    return torch.eye(n) - Vr.T @ Vr, rank


def ppc(sigma, theta, model, p, n_samples=200, seed=0):
    params = list(model.parameters())
    L = cholesky_safe(sigma)
    n = theta.numel()
    gen = torch.Generator().manual_seed(seed)
    delta = torch.randn(n_samples, n, generator=gen) @ L.T
    vals = []
    for i in range(n_samples):
        vector_to_parameters(theta + delta[i], params)
        r = weighted_residual(model, p).detach()
        vals.append(float((r * r).sum()) / r.numel())
    vector_to_parameters(theta, params)
    r0 = weighted_residual(model, p).detach()
    arr = np.asarray(vals)
    return {
        "map_chi2_per_dof": float((r0 * r0).sum()) / r0.numel(),
        "mean_chi2_per_dof": float(arr.mean()),
        "median_chi2_per_dof": float(np.median(arr)),
        "frac_above_10": float(np.mean(arr > 10.0)),
    }


def func_change_split(fit, j_res=None, n_samples=200, seed=0):
    """Fraction of second-order function variation from null(J_res)."""
    jr = fit["j_res"] if j_res is None else j_res
    Pn, rank = null_projector(jr)
    Vr = torch.eye(jr.shape[1]) - Pn

    L = cholesky_safe(fit["sigma"])
    n = fit["theta"].numel()
    gen = torch.Generator().manual_seed(seed)
    delta = torch.randn(n_samples, n, generator=gen) @ L.T
    d_par = delta @ Vr.T @ Vr
    d_perp = delta @ Pn

    specs = layer_specs(fit["model"])
    theta, f0 = fit["theta"], fit["f_star"]

    def change(dd):
        tot = 0.0
        for i in range(dd.shape[0]):
            with torch.no_grad():
                fi = forward_flat(theta + dd[i], X_TEST, specs).reshape(-1)
            tot += float(torch.linalg.norm(fi - f0))
        return tot / dd.shape[0]

    par, perp = change(d_par), change(d_perp)
    return {"rank_1e8": rank,
            "func_change_rowspace": par,
            "func_change_nullspace": perp,
            "null_share": perp**2 / (par**2 + perp**2)}


# --------------------------------------------------------------------------
# A. lambda sweep with a genuine function-space (H^1) prior
# --------------------------------------------------------------------------


def _one_lambda(cfg):
    lam, sigma_prior, steps, n_int, seed = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=sigma_prior, seed=seed, n_int=n_int)
    fit = train_fs(p, (16, 16), steps, lam=lam, field_order=1)
    out = {"lam": lam, "max_err": fit["max_err"],
           "trace_sigma": float(torch.diag(fit["sigma"]).sum())}
    out.update(ppc(fit["sigma"], fit["theta"], fit["model"], p, seed=seed + 1))
    return out


def part_lambda(lams, sigma_prior, steps, n_int, seed, workers):
    print("\n" + "=" * 78, flush=True)
    print("Q8a - H^1 function-space prior: lambda sweep", flush=True)
    print("=" * 78, flush=True)
    cfgs = [(lam, sigma_prior, steps, n_int, seed) for lam in lams]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one_lambda, cfgs):
            rows.append(r)
            print(f"  lam={r['lam']:<9g} fit={r['max_err']:.1e} "
                  f"chi2/dof={r['mean_chi2_per_dof']:10.4g} "
                  f"frac>10={r['frac_above_10']:.2f} "
                  f"tr(Sigma)={r['trace_sigma']:.6g}", flush=True)
    return rows


# --------------------------------------------------------------------------
# B. overlap of function-space precisions with null(J_res)
# --------------------------------------------------------------------------


def _one_overlap(cfg):
    order, sigma_prior, steps, n_int, seed = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=sigma_prior, seed=seed, n_int=n_int)
    fit = train_fs(p, (16, 16), steps, lam=0.0)
    params = list(fit["model"].parameters())
    Pn, rank = null_projector(fit["j_res"])

    D = jacobian(lambda: field_fn(fit["model"], p, order), params, p.x_int.numel())
    # ||D Pn||_F^2 / ||D||_F^2  = fraction of the penalty energy in null(J_res)
    num = float(torch.linalg.norm(D @ Pn) ** 2)
    den = float(torch.linalg.norm(D) ** 2)
    return {"field_order": order, "rank_1e8": rank,
            "energy_in_null": num / den, "energy_total": den}


def part_overlap(sigma_prior, steps, n_int, seed, workers):
    print("\n" + "=" * 78, flush=True)
    print("Q8b - fraction of function-space prior energy inside null(J_res)", flush=True)
    print("=" * 78, flush=True)
    names = {0: "u", 1: "u'", 2: "u''"}
    cfgs = [(o, sigma_prior, steps, n_int, seed) for o in (0, 1, 2)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one_overlap, cfgs):
            rows.append(r)
            print(f"  field={names[r['field_order']]:<3} "
                  f"rank(J_res)={r['rank_1e8']:3d}  "
                  f"energy in null = {r['energy_in_null']:.3e}", flush=True)
    return rows


# --------------------------------------------------------------------------
# C. positive control: oracle prior that penalises null(J_res) directly
# --------------------------------------------------------------------------


def oracle_sigma(fit, p, lam):
    Pn, _ = null_projector(fit["j_res"])
    n = fit["n_params"]
    prec = (fit["j_res"].T @ fit["j_res"]
            + (torch.eye(n) + lam * Pn) / p.sigma_prior**2)
    prec = 0.5 * (prec + prec.T)
    return torch.linalg.inv(prec)


def _one_oracle(cfg):
    lam, sigma_prior, steps, n_int, seed = cfg
    torch.set_num_threads(1)
    p = Problem(sigma_prior=sigma_prior, seed=seed, n_int=n_int)
    fit = train_fs(p, (16, 16), steps, lam=0.0)
    sig = oracle_sigma(fit, p, lam)
    out = {"lam": lam, "max_err": fit["max_err"],
           "sd_ratio_vs_baseline": float(
               torch.sqrt(torch.diag(sig)).mean()
               / torch.sqrt(torch.diag(fit["sigma"])).mean())}
    out.update(ppc(sig, fit["theta"], fit["model"], p, seed=seed + 1))
    out.update(func_change_split({**fit, "sigma": sig}, seed=seed + 2))
    return out


def part_oracle(lams, sigma_prior, steps, n_int, seed, workers):
    print("\n" + "=" * 78, flush=True)
    print("Q8c - positive control: oracle prior on null(J_res) (NOT a valid prior)", flush=True)
    print("=" * 78, flush=True)
    cfgs = [(lam, sigma_prior, steps, n_int, seed) for lam in lams]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one_oracle, cfgs):
            rows.append(r)
            print(f"  lam={r['lam']:<8g} sd/baseline={r['sd_ratio_vs_baseline']:.3f} "
                  f"chi2/dof={r['mean_chi2_per_dof']:9.4g} "
                  f"frac>10={r['frac_above_10']:.2f} "
                  f"null_share={r['null_share']:.2f}", flush=True)
    return rows


# --------------------------------------------------------------------------
# C2. calibration under the oracle prior (does 1st order stay "calibrated"?)
# --------------------------------------------------------------------------


def _one_oracle_cal(cfg):
    d, lam, sigma_prior, steps, n_int, sigma_y = cfg
    torch.set_num_threads(1)
    p = Problem(n_obs=20, sigma_prior=sigma_prior, sigma_y=sigma_y,
                seed=100 + d, noise_seed=1000 + d, n_int=n_int)
    fit = train_fs(p, (16, 16), steps, lam=0.0)
    sig = oracle_sigma(fit, p, lam)
    theta, model = fit["theta"], fit["model"]
    specs = layer_specs(model)

    S = 300
    L = cholesky_safe(sig)
    gen = torch.Generator().manual_seed(900 + d)
    deltas = torch.randn(S, theta.numel(), generator=gen) @ L.T
    jd = deltas @ fit["j_test"].T
    q = quadratic_forms(theta, deltas, X_TEST, specs)
    f1 = fit["f_star"].unsqueeze(0) + jd
    f2 = fit["f_star"].unsqueeze(0) + jd + 0.5 * q

    rng = np.random.default_rng(5000 + d)
    y = p.exact(X_TEST.numpy().ravel()) + sigma_y * rng.standard_normal(41)
    out = {"d": d, "lam": lam, "methods": {}}
    for name, f in (("1st", f1), ("2nd", f2)):
        mu = f.mean(0).numpy()
        var = np.diag(covariance(f).numpy()) + sigma_y**2
        s = np.sqrt(var)
        out["methods"][name] = {
            "cov": {str(k): float(np.mean(np.abs(y - mu) <= zq * s))
                    for k, zq in ZQ.items()},
            "width95": float(np.mean(2 * ZQ[0.95] * s)),
            "nll": float(np.mean(0.5 * np.log(2 * np.pi * var)
                                + (y - mu) ** 2 / (2 * var))),
        }
    return out


def part_oracle_cal(lams, sigma_prior, steps, n_int, n_datasets, sigma_y, workers):
    print("\n" + "=" * 78, flush=True)
    print(f"Q8d - calibration under the oracle prior (sigma_y={sigma_y})", flush=True)
    print("=" * 78, flush=True)
    out = []
    for lam in lams:
        cfgs = [(d, lam, sigma_prior, steps, n_int, sigma_y)
                for d in range(n_datasets)]
        res = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_one_oracle_cal, cfgs):
                res.append(r)
        rec = {"lam": lam, "methods": {}}
        for m in ("1st", "2nd"):
            cov = {k: float(np.mean([r["methods"][m]["cov"][k] for r in res]))
                   for k in ("0.5", "0.8", "0.95")}
            rec["methods"][m] = {
                "coverage": cov,
                "width95": float(np.mean([r["methods"][m]["width95"] for r in res])),
                "nll": float(np.mean([r["methods"][m]["nll"] for r in res])),
            }
        out.append(rec)
        for m in ("1st", "2nd"):
            c = rec["methods"][m]["coverage"]
            print(f"  lam={lam:<7g} {m} cov50={c['0.5']:.3f} cov80={c['0.8']:.3f} "
                  f"cov95={c['0.95']:.3f} width95={rec['methods'][m]['width95']:.4f}",
                  flush=True)
    return out


# --------------------------------------------------------------------------


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--datasets", type=int, default=12)
    ap.add_argument("--sigma-prior", type=float, default=0.2)
    ap.add_argument("--sigma-y", type=float, default=0.001)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 1.0, 10.0, 100.0, 1000.0])
    ap.add_argument("--oracle-lams", type=float, nargs="+", default=[0.0, 10.0, 100.0, 1000.0])
    ap.add_argument("--cal-lams", type=float, nargs="+", default=[0.0, 100.0])
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--out", default="q8_function_prior.json")
    a = ap.parse_args()

    t0 = time.time()
    out = {"config": vars(a)}
    if "a" not in a.skip:
        out["lambda_sweep"] = part_lambda(
            a.lams, a.sigma_prior, a.steps, a.n_int, 3, a.workers)
    if "b" not in a.skip:
        out["overlap"] = part_overlap(
            a.sigma_prior, a.steps, a.n_int, 3, a.workers)
    if "c" not in a.skip:
        out["oracle"] = part_oracle(
            a.oracle_lams, a.sigma_prior, a.steps, a.n_int, 3, a.workers)
    if "d" not in a.skip:
        out["oracle_calibration"] = part_oracle_cal(
            a.cal_lams, a.sigma_prior, a.steps, a.n_int,
            a.datasets, a.sigma_y, a.workers)
    out["runtime_s"] = time.time() - t0
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
