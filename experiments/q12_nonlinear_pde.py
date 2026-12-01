"""Q12: Nonlinear PDE (1D steady viscous Burgers) — mechanism + INSP repair.

Tests whether the tangent-Gaussian failure, null-space geometry, function-space
prior blindness, second-order covariance repair, and INSP partial repair
survive a genuinely nonlinear PDE:

    -nu * u''(x) + u(x) * u'(x) = f(x),   x in (0, 1),   u(0) = u(1) = 0

with nu = 0.05 and manufactured exact solution u(x) = sin(pi * x), so:

    f(x) = nu * pi^2 * sin(pi * x) + pi * sin(pi * x) * cos(pi * x).

At nu = 0.05, the nonlinear advection term u*u' has peak ~1.57 vs linear
diffusion -nu*u'' peak ~0.49 (~3.2x stronger nonlinearity than diffusion).

We run 5 seeds across the Q9 method suite:
  base, u_prior, H1_prior, insp1, insp3, insp10, oracle, random, iso012
and measure the full diagnostic battery plus function-space prior energy in
null(J_res).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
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
    spectrum_stats,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
METHODS = [
    "base",
    "u_prior",
    "H1_prior",
    "insp1",
    "insp3",
    "insp10",
    "oracle",
    "random",
    "iso012",
]


@dataclass
class BurgersProblem:
    nu: float = 0.05
    n_int: int = 120
    sigma_pde: float = 0.05
    sigma_bc: float = 0.01
    sigma_prior: float = 0.2
    seed: int = 0

    def __post_init__(self) -> None:
        self.x_int = torch.linspace(0.0, 1.0, self.n_int + 2)[1:-1].reshape(-1, 1)
        self.x_bc = torch.tensor([[0.0], [1.0]])

    def exact(self, x: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x)

    def source(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.nu * (math.pi ** 2) * torch.sin(math.pi * x)
            + math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * x)
        )


def burgers_residual(model: MLP, p: BurgersProblem) -> torch.Tensor:
    """Weighted nonlinear Burgers PDE + Dirichlet BC residual."""
    x = p.x_int.clone().detach().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
    r_pde = (-p.nu * d2u + u * du - p.source(x)).reshape(-1) / p.sigma_pde
    r_bc = model(p.x_bc).reshape(-1) / p.sigma_bc
    return torch.cat([r_pde, r_bc])


def field_jacobian(model: MLP, x_grid: torch.Tensor, order: int = 0) -> torch.Tensor:
    """Jacobian of u (order=0), u' (order=1), or u'' (order=2) wrt parameters."""
    params = list(model.parameters())

    def fn() -> torch.Tensor:
        x = x_grid.clone().detach().requires_grad_(order > 0)
        u = model(x)
        if order == 0:
            return u.reshape(-1)
        du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        if order == 1:
            return du.reshape(-1)
        d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
        return d2u.reshape(-1)

    return jacobian(fn, params, x_grid.shape[0])


def null_projector(j: torch.Tensor, tol: float = 1e-8) -> tuple[torch.Tensor, int]:
    s = torch.linalg.svdvals(j)
    rank = int(torch.linalg.matrix_rank(j, tol=float(s[0]) * tol))
    _, _, Vh = torch.linalg.svd(j, full_matrices=False)
    Vr = Vh[:rank]
    Pn = torch.eye(j.shape[1], dtype=j.dtype) - Vr.T @ Vr
    return 0.5 * (Pn + Pn.T), rank


def init_null_projector(p: BurgersProblem, widths=(16, 16)) -> tuple[torch.Tensor, int]:
    torch.manual_seed(p.seed)
    model = MLP(widths)
    r = burgers_residual(model, p)
    j = jacobian(lambda: burgers_residual(model, p), list(model.parameters()), r.numel())
    return null_projector(j)


def random_basis(P: torch.Tensor, seed: int = 0) -> torch.Tensor:
    ev, _ = torch.linalg.eigh(P)
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(P.shape[0], P.shape[0], generator=g))
    Pr = (Q * ev) @ Q.T
    Pr = 0.5 * (Pr + Pr.T)
    return Pr / float(torch.diag(Pr).mean())


def train_burgers(
    p: BurgersProblem,
    widths=(16, 16),
    P: torch.Tensor | None = None,
    lam: float = 0.0,
    sigma_prior: float | None = None,
    field_prior_order: int | None = None,
    field_prior_lam: float = 0.0,
    steps: int = 2000,
    lbfgs_iters: int = 1000,
) -> dict:
    sp = p.sigma_prior if sigma_prior is None else sigma_prior
    torch.manual_seed(p.seed)
    model = MLP(widths)
    params = list(model.parameters())
    theta0 = parameters_to_vector(params).detach().clone()
    n = theta0.numel()
    base = 1.0 / sp ** 2
    x_fp = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)

    def loss_fn() -> torch.Tensor:
        r = burgers_residual(model, p)
        theta = parameters_to_vector(params)
        loss = 0.5 * (r * r).sum() + 0.5 * base * (theta * theta).sum()
        if P is not None and lam > 0:
            d = theta - theta0
            loss = loss + 0.5 * lam * base * (d @ P @ d)
        if field_prior_order is not None and field_prior_lam > 0:
            x = x_fp.clone().detach().requires_grad_(field_prior_order > 0)
            u = model(x)
            if field_prior_order == 0:
                val = u
            else:
                val = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
            loss = loss + 0.5 * field_prior_lam * (val * val).mean()
        return loss

    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()

    opt2 = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=lbfgs_iters,
        history_size=50,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        opt2.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        return loss

    opt2.step(closure)

    theta = parameters_to_vector(params).detach().clone()
    r = burgers_residual(model, p)
    jr = jacobian(lambda: burgers_residual(model, p), params, r.numel())

    prec_prior = base * torch.eye(n, dtype=theta.dtype)
    if P is not None and lam > 0:
        prec_prior = prec_prior + lam * base * P
    if field_prior_order is not None and field_prior_lam > 0:
        jf = field_jacobian(model, x_fp, order=field_prior_order)
        prec_prior = prec_prior + (field_prior_lam / x_fp.shape[0]) * (jf.T @ jf)

    prec = jr.T @ jr + prec_prior
    prec = 0.5 * (prec + prec.T)
    evp = torch.linalg.eigvalsh(prec)
    if float(evp[0]) <= 0:
        ev, U = torch.linalg.eigh(prec)
        prec = (U * ev.clamp_min(1e-10 * float(ev[-1]))) @ U.T
        prec = 0.5 * (prec + prec.T)
    sigma = torch.linalg.inv(prec)
    sigma = 0.5 * (sigma + sigma.T)

    xg = torch.linspace(0.0, 1.0, 201).reshape(-1, 1)
    pred = model(xg).reshape(-1).detach().numpy()
    truth = p.exact(xg.numpy().ravel())
    fit = Fit(
        model=model,
        theta=theta,
        sigma=sigma,
        j_res=jr,
        train_loss=float(loss_fn().detach()),
        max_err=float(np.abs(pred - truth).max()),
        rmse=float(np.sqrt(np.mean((pred - truth) ** 2))),
        n_params=n,
    )
    return {"fit": fit, "prior_prec": prec_prior}


def null_energy_fractions(fit: Fit, Pn_map: torch.Tensor) -> dict:
    """Fraction of ||J_f||_F^2 that lies inside null(J_res) for u, u', u''."""
    out = {}
    for name, order in (("u", 0), ("du", 1), ("d2u", 2)):
        jf = field_jacobian(fit.model, X_TEST, order=order)
        total = float((jf * jf).sum())
        in_null = float(((jf @ Pn_map) ** 2).sum())
        out[name] = in_null / max(total, 1e-30)
    return out


def run_one(cfg: tuple[str, int, int, int, int]) -> dict:
    method, seed, n_int, steps, lbfgs_iters = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    p = BurgersProblem(n_int=n_int, seed=seed)
    Pn0, rank0 = init_null_projector(p)
    signal_rms = float(np.sqrt(np.mean(p.exact(X_TEST.numpy().ravel()) ** 2)))

    t0 = time.time()
    if method == "base":
        res = train_burgers(p, steps=steps, lbfgs_iters=lbfgs_iters)
    elif method == "u_prior":
        res = train_burgers(
            p, field_prior_order=0, field_prior_lam=10.0,
            steps=steps, lbfgs_iters=lbfgs_iters,
        )
    elif method == "H1_prior":
        res = train_burgers(
            p, field_prior_order=1, field_prior_lam=10.0,
            steps=steps, lbfgs_iters=lbfgs_iters,
        )
    elif method.startswith("insp"):
        lam = float(method.replace("insp", ""))
        res = train_burgers(p, P=Pn0, lam=lam, steps=steps, lbfgs_iters=lbfgs_iters)
    elif method == "random":
        res = train_burgers(
            p, P=random_basis(Pn0, seed=seed + 11), lam=3.0,
            steps=steps, lbfgs_iters=lbfgs_iters,
        )
    elif method == "iso012":
        res = train_burgers(p, sigma_prior=0.12, steps=steps, lbfgs_iters=lbfgs_iters)
    elif method == "oracle":
        base_res = train_burgers(p, steps=steps, lbfgs_iters=lbfgs_iters)
        Pn_map_b, _ = null_projector(base_res["fit"].j_res)
        res = train_burgers(p, P=Pn_map_b, lam=3.0, steps=steps, lbfgs_iters=lbfgs_iters)
    else:
        raise ValueError(method)
    train_s = time.time() - t0

    fit = res["fit"]
    sp = spectrum_stats(fit.j_res)
    Pn_map, rank = null_projector(fit.j_res)
    n = fit.n_params
    null_dim = n - rank
    overlap = float((Pn0 * Pn_map).sum() / max(null_dim, 1))

    kap = kappa_from_sweep(
        fit, X_TEST, alphas=(1e-3, 1e-2, 1e-1, 1.0), n_samples=200, seed=seed + 11
    )
    pf = pushforward_stats(
        fit, X_TEST, alpha=1.0, n_samples=150, seed=seed + 21, with_second_order=True
    )
    ns = nullspace_split(fit, X_TEST, alpha=1.0, n_samples=120, seed=seed + 31)
    pc = ppc_stats(
        fit, lambda m: burgers_residual(m, p), alpha=1.0, n_samples=120, seed=seed + 41
    )

    row = {
        "method": method,
        "seed": seed,
        "n_params": n,
        "train_s": round(train_s, 2),
        "signal_rms": signal_rms,
        "fit_max_err": fit.max_err,
        "fit_over_signal": fit.max_err / signal_rms,
        "rank_init": rank0,
        "rank_1e8": sp["rank_1e8"],
        "null_dim": null_dim,
        "init_map_overlap": overlap,
        "participation_ratio": sp["participation_ratio"],
        "decay_per_index": sp["decay_per_index"],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "tau_at_1": kap["tau_at_1"],
        "cov_err_1st": pf["cov_err_1st"],
        "cov_err_2nd": pf["cov_err_2nd"],
        "lin_sd_over_signal": pf["lin_sd"] / signal_rms,
        "exact_sd_over_signal": pf["exact_sd"] / signal_rms,
        "sd2_over_signal": pf["sd2"] / signal_rms,
        "null_share": ns["null_share"],
        "linear_nullspace": ns["linear_nullspace"],
        "ppc_mean": pc["mean_chi2_per_dof"],
        "ppc_frac_gt10": pc["frac_above_10"],
        "ppc_map": pc["map_chi2_per_dof"],
    }
    if method == "base":
        row["null_energy"] = null_energy_fractions(fit, Pn_map)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lbfgs-iters", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="q12_nonlinear_pde.json")
    a = ap.parse_args()

    print("=" * 84)
    print("Q12 - Nonlinear PDE (1D steady viscous Burgers, nu=0.05) + INSP repair")
    print("=" * 84)
    cfgs = [(m, s, a.n_int, a.steps, a.lbfgs_iters) for m in METHODS for s in a.seeds]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_one, cfgs):
            rows.append(r)

    summary = {}
    for m in METHODS:
        sub = [r for r in rows if r["method"] == m]
        keys = [
            "fit_max_err", "fit_over_signal", "rank_1e8", "init_map_overlap",
            "participation_ratio", "decay_per_index", "kappa", "kappa_slope",
            "alpha_star", "cov_err_1st", "cov_err_2nd", "null_share",
            "ppc_mean", "ppc_frac_gt10", "lin_sd_over_signal",
            "exact_sd_over_signal", "sd2_over_signal",
        ]
        summary[m] = {k: float(np.mean([r[k] for r in sub])) for k in keys}
        summary[m]["kappa_sd"] = float(np.std([r["kappa"] for r in sub]))
        if m == "base":
            for fk in ("u", "du", "d2u"):
                summary[m][f"null_energy_{fk}"] = float(
                    np.mean([r["null_energy"][fk] for r in sub])
                )
        s = summary[m]
        print(
            f"  {m:9s}  fit={s['fit_max_err']:.2e}  rank={s['rank_1e8']:4.1f}  "
            f"ovl={s['init_map_overlap']:.3f}  kap={s['kappa']:6.1f}  "
            f"cov2={s['cov_err_2nd']:.3f}  null={s['null_share']:.3f}  "
            f"PPC={s['ppc_mean']:7.1f}  >10={s['ppc_frac_gt10']:.2f}",
            flush=True,
        )

    b = summary["base"]
    print(
        f"\n  base null-space energy: u={b['null_energy_u']:.2e}  "
        f"u'={b['null_energy_du']:.2e}  u''={b['null_energy_d2u']:.2e}"
    )

    out = {
        "config": vars(a),
        "runtime_s": round(time.time() - t0, 2),
        "summary": summary,
        "rows": rows,
    }
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"saved -> {path}  ({out['runtime_s']:.1f}s)")


if __name__ == "__main__":
    main()
