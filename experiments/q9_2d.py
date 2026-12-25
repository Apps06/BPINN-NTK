"""Q9 in 2D: does the initialisation null-space prior still act on null(J_res)?

Confirmatory version of the Q9 1D result on the Q11 Poisson problem

    -Laplacian u = sqrt(2) sin(k pi x) sin(k pi y),  u|boundary = 0,

with the same tanh MLP and the same diagnostics.  The candidate is built from
null(J_physics(theta0)) exactly as in 1D; the oracle is null(J_res) at the
base MAP and is diagnostic only.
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
from torch.nn.utils import parameters_to_vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    Fit,
    MLP,
    jacobian,
    kappa_from_sweep,
    nullspace_split,
    ppc_stats,
    pushforward_stats,
)
from pde2d import (  # noqa: E402
    Problem2D,
    test_grid,
    weighted_residual_2d,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = test_grid(21)
METHODS = ["base", "insp1", "insp3", "insp10", "oracle", "random", "iso012"]


def null_projector(j: torch.Tensor, tol: float = 1e-8) -> tuple[torch.Tensor, int]:
    s = torch.linalg.svdvals(j)
    rank = int(torch.linalg.matrix_rank(j, tol=float(s[0]) * tol))
    _, _, Vh = torch.linalg.svd(j, full_matrices=False)
    Vr = Vh[:rank]
    Pn = torch.eye(j.shape[1], dtype=j.dtype) - Vr.T @ Vr
    return 0.5 * (Pn + Pn.T), rank


def init_null_projector(p: Problem2D) -> tuple[torch.Tensor, int]:
    torch.manual_seed(p.seed)
    model = MLP((16, 16), in_dim=2)
    r = weighted_residual_2d(model, p)
    j = jacobian(lambda: weighted_residual_2d(model, p), list(model.parameters()), r.numel())
    return null_projector(j)


def random_basis(P: torch.Tensor, seed: int = 0) -> torch.Tensor:
    ev, _ = torch.linalg.eigh(P)
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(P.shape[0], P.shape[0], generator=g))
    Pr = (Q * ev) @ Q.T
    Pr = 0.5 * (Pr + Pr.T)
    return Pr / float(torch.diag(Pr).mean())


def train_2d(
    p: Problem2D,
    P: torch.Tensor | None = None,
    lam: float = 0.0,
    sigma_prior: float | None = None,
    steps: int = 2000,
    lbfgs_iters: int = 1200,
) -> dict:
    sp = p.sigma_prior if sigma_prior is None else sigma_prior
    torch.manual_seed(p.seed)
    model = MLP((16, 16), in_dim=2)
    params = list(model.parameters())
    theta0 = parameters_to_vector(params).detach().clone()
    n = theta0.numel()
    base = 1.0 / sp**2

    def loss_fn() -> torch.Tensor:
        r = weighted_residual_2d(model, p)
        theta = parameters_to_vector(params)
        loss = 0.5 * (r * r).sum() + 0.5 * base * (theta * theta).sum()
        if P is not None and lam > 0:
            d = theta - theta0
            loss = loss + 0.5 * lam * base * (d @ P @ d)
        return loss

    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=1.5e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()

    opt2 = torch.optim.LBFGS(
        params, lr=1.0, max_iter=lbfgs_iters, history_size=50,
        tolerance_grad=1e-12, tolerance_change=1e-14,
        line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt2.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        return loss

    opt2.step(closure)

    theta = parameters_to_vector(params).detach().clone()
    r = weighted_residual_2d(model, p)
    jr = jacobian(lambda: weighted_residual_2d(model, p), params, r.numel())
    prec_prior = base * torch.eye(n, dtype=theta.dtype)
    if P is not None and lam > 0:
        prec_prior = prec_prior + lam * base * P
    prec = jr.T @ jr + prec_prior
    prec = 0.5 * (prec + prec.T)
    evp = torch.linalg.eigvalsh(prec)
    psd = bool(float(evp[0]) > 0)
    if not psd:
        ev, U = torch.linalg.eigh(prec)
        prec = (U * ev.clamp_min(1e-10 * float(ev[-1]))) @ U.T
        prec = 0.5 * (prec + prec.T)
    sigma = torch.linalg.inv(prec)
    sigma = 0.5 * (sigma + sigma.T)

    xg = test_grid(31)
    pred = model(xg).reshape(-1).detach().numpy()
    truth = p.exact(xg.numpy())
    fit = Fit(model=model, theta=theta, sigma=sigma, j_res=jr,
              train_loss=float(loss_fn().detach()),
              max_err=float(np.abs(pred - truth).max()),
              rmse=float(np.sqrt(np.mean((pred - truth) ** 2))),
              n_params=n)
    return {"fit": fit, "prior_prec": prec_prior,
            "prior_var": torch.linalg.inv(prec_prior),
            "psd": psd, "q": float((theta - theta0) @ (P @ (theta - theta0)))
            if P is not None else 0.0}


def one(cfg: tuple[str, int, int, int, int, int]) -> dict:
    method, seed, n_int, n_bc, steps, lbfgs_iters = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    p = Problem2D(n_int=n_int, n_bc=n_bc, sigma_prior=0.2, seed=seed, mode=1)
    Pn0, rank0 = init_null_projector(p)

    if method == "base":
        res = train_2d(p, steps=steps, lbfgs_iters=lbfgs_iters)
    elif method.startswith("insp"):
        lam = float(method.replace("insp", ""))
        res = train_2d(p, Pn0, lam, steps=steps, lbfgs_iters=lbfgs_iters)
    elif method == "random":
        res = train_2d(p, random_basis(Pn0, seed=seed + 11), 3.0,
                       steps=steps, lbfgs_iters=lbfgs_iters)
    elif method == "iso012":
        res = train_2d(p, steps=steps, lbfgs_iters=lbfgs_iters, sigma_prior=0.12)
    elif method == "oracle":
        base = train_2d(p, steps=steps, lbfgs_iters=lbfgs_iters)
        Pn_map, _ = null_projector(base["fit"].j_res)
        res = train_2d(p, Pn_map, 3.0, steps=steps, lbfgs_iters=lbfgs_iters)
    else:
        raise ValueError(method)

    fit = res["fit"]
    Pn_map, rank = null_projector(fit.j_res)
    n = fit.theta.numel()
    Pr = torch.eye(n, dtype=Pn_map.dtype) - Pn_map
    null_dim = n - rank
    postN = float(torch.trace(Pn_map @ fit.sigma)) / null_dim
    postR = float(torch.trace(Pr @ fit.sigma)) / rank
    priorN = float(torch.trace(Pn_map @ res["prior_var"])) / null_dim
    priorR = float(torch.trace(Pr @ res["prior_var"])) / rank
    energyN = float(torch.trace(Pn_map @ res["prior_prec"])) / float(torch.trace(res["prior_prec"]))
    overlap = float(torch.trace(Pn0 @ Pn_map)) / null_dim

    signal_rms = float(np.sqrt(np.mean(p.exact(X_TEST.numpy()) ** 2)))
    sp = torch.linalg.svdvals(fit.j_res)
    kap = kappa_from_sweep(fit, X_TEST, alphas=(1e-3, 1e-2, 1e-1, 1.0),
                           n_samples=200, seed=seed + 8)
    ns = nullspace_split(fit, X_TEST, alpha=1.0, n_samples=100, seed=seed + 7)
    pc = ppc_stats(fit, lambda m: weighted_residual_2d(m, p),
                   n_samples=100, seed=seed + 5)
    pf = pushforward_stats(fit, X_TEST, alpha=1.0, n_samples=120,
                           seed=seed + 6)
    return {
        "method": method,
        "seed": seed,
        "fit_over_signal": fit.max_err / signal_rms,
        "rmse_over_signal": fit.rmse / signal_rms,
        "ppc": pc["mean_chi2_per_dof"],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "null_share": ns["null_share"],
        "cov1": pf["cov_err_1st"],
        "cov2": pf["cov_err_2nd"],
        "n_params": n,
        "n_residual_rows": int(fit.j_res.shape[0]),
        "rank": rank,
        "null_dim": null_dim,
        "post_var_null": postN,
        "post_var_row": postR,
        "post_var_ratio": postN / postR,
        "prior_var_null": priorN,
        "prior_var_row": priorR,
        "prior_var_ratio": priorN / priorR,
        "prior_energy_null": energyN,
        "prior_energy_uniform": null_dim / n,
        "init_null_overlap": overlap,
        "psd": res["psd"],
        "q": res["q"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--n-int", type=int, default=20)
    ap.add_argument("--n-bc", type=int, default=40)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lbfgs-iters", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="q9_2d.json")
    a = ap.parse_args()

    t0 = time.time()
    cfgs = [(m, s, a.n_int, a.n_bc, a.steps, a.lbfgs_iters)
            for m in METHODS for s in a.seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(one, cfgs)):
            rows.append(r)
            print(f"  {i + 1}/{len(cfgs)}  {r['method']:8s} seed={r['seed']}  "
                  f"fit/sig={r['fit_over_signal']:.3f}  PPC={r['ppc']:8.1f}  "
                  f"kappa={r['kappa']:7.1f}  a*={r['alpha_star']:.2e}  "
                  f"null={r['null_share']:.2f}", flush=True)

    out = {
        "config": vars(a),
        "provenance": [{
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "part": "2d",
            "seeds": a.seeds,
            "steps": a.steps,
            "n_int": a.n_int,
        }],
        "rows": rows,
        "runtime_s": time.time() - t0,
    }
    agg = {}
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        agg[m] = {
            "fit_over_signal": float(np.mean([r["fit_over_signal"] for r in rs])),
            "ppc": float(np.mean([r["ppc"] for r in rs])),
            "kappa": float(np.mean([r["kappa"] for r in rs])),
            "alpha_star": float(np.mean([r["alpha_star"] for r in rs])),
            "null_share": float(np.mean([r["null_share"] for r in rs])),
            "post_var_ratio": float(np.mean([r["post_var_ratio"] for r in rs])),
            "prior_var_ratio": float(np.mean([r["prior_var_ratio"] for r in rs])),
            "prior_energy_uniform": float(np.mean([r["prior_energy_uniform"] for r in rs])),
            "prior_energy_null": float(np.mean([r["prior_energy_null"] for r in rs])),
            "init_null_overlap": float(np.mean([r["init_null_overlap"] for r in rs])),
        }
    out["summary"] = agg
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")
    for m in METHODS:
        r = agg[m]
        print(f"{m:8s} fit/sig={r['fit_over_signal']:.3f} PPC={r['ppc']:8.1f} "
              f"kappa={r['kappa']:7.1f} a*={r['alpha_star']:.2e} "
              f"null={r['null_share']:.2f} postN/R={r['post_var_ratio']:.2f} "
              f"E_N/u={r['prior_energy_null']/r['prior_energy_uniform']:.2f} "
              f"overlap={r['init_null_overlap']:.3f}")


if __name__ == "__main__":
    main()
