"""Q9: can a valid, data-independent prior act on null(J_res)?

Q8 showed that a first-order Gaussian function-space prior is blind to the
residual-Jacobian null space: at first order the field does not change along
those directions, so a prior on u, u', ... cannot reweight them. This script
asks whether a prior that is *not* built from the realised solution can.

Candidate (INSP, initialisation null-space prior).  At the initial parameters
theta0, form the weighted physics residual r(theta0) = [PDE; BC] (no data)
and its Jacobian J0.  Let P0 be the orthogonal projector onto null(J0).  Use

    Pi_prior = (1/sigma_p^2) * (I + lam * P0)

as a Gaussian prior precision, or the corresponding Student-t scale mixture.
P0 depends on theta0, the collocation points and the PDE, but not on the
observations or the fitted solution.  At the MAP the null space of J_res is
not identical to null(J0), so the overlap is measured, not assumed.

Controls, so that "it works" is not just "the posterior shrank":
  base      isotropic weight prior (the conventional Laplace prior)
  u_prior   first-order Gaussian function-space prior on u (field_order=0)
  H1_prior  Gaussian function-space prior on u' (field_order=1)
  oracle    projector onto null(J_res) at the base MAP (diagnostic only)
  insp*     candidate, lam = 1, 3, 10
  insp_t    Student-t version of the candidate (nu=4, lam=3)
  g2        inverse second-order output Gram at theta0 (Q9 prototype)
  random    same spectrum as g2, random eigenbasis
  iso012    stronger isotropic prior, matched posterior null variance

Parts:
  A. prior-only diagnostics at the MAP (Q9.3)
  B. posterior metrics (Q9.4)
  C. calibration across synthetic datasets (the honest predictive test)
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
from torch.func import functional_call, hessian
from torch.nn.utils import parameters_to_vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    Fit,
    MLP,
    Problem,
    cholesky_safe,
    covariance,
    functional_eval,
    jacobian,
    kappa_from_sweep,
    nullspace_split,
    output_jacobian,
    ppc_stats,
    pushforward_stats,
    weighted_residual,
)
from second_order import layer_specs, quadratic_forms  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
ZQ = {0.5: 0.6744897501960817, 0.8: 1.2815515655446004, 0.95: 1.959963984540054}

METHODS = [
    "base",
    "u_prior",
    "H1_prior",
    "oracle",
    "insp1",
    "insp3",
    "insp10",
    "insp_t4",
    "g2",
    "random",
    "iso012",
]
CAL_METHODS = [
    "base",
    "u_prior",
    "H1_prior",
    "oracle",
    "insp1",
    "insp3",
    "insp10",
    "random",
    "iso012",
]


# --------------------------------------------------------------------------
# Priors
# --------------------------------------------------------------------------


def physics_residual(model: MLP, p: Problem) -> torch.Tensor:
    """Weighted PDE + BC residual only; never touches observations."""
    x = p.x_int.clone().detach().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
    return torch.cat([
        (-d2u - p.source(x)).reshape(-1) / p.sigma_pde,
        model(p.x_bc).reshape(-1) / p.sigma_bc,
    ])


def null_projector(j: torch.Tensor, tol: float = 1e-8) -> torch.Tensor:
    s = torch.linalg.svdvals(j)
    rank = int(torch.linalg.matrix_rank(j, tol=float(s[0]) * tol))
    _, _, Vh = torch.linalg.svd(j, full_matrices=False)
    Vr = Vh[:rank]
    Pn = torch.eye(j.shape[1], dtype=j.dtype) - Vr.T @ Vr
    return 0.5 * (Pn + Pn.T), rank


def init_null_projector(p: Problem, widths=(16, 16)) -> tuple[torch.Tensor, int]:
    """P_null(J_physics(theta0)): data-independent, physics-aware."""
    torch.manual_seed(p.seed)
    model = MLP(widths)
    r = physics_residual(model, p)
    j = jacobian(lambda: physics_residual(model, p), list(model.parameters()), r.numel())
    return null_projector(j)


def g2_inverse_prior(p: Problem, widths=(16, 16), n_anchor=15, eps=0.01,
                     init_seed=None) -> torch.Tensor:
    """Inverse second-order output Gram at theta0 (Q9 prototype prior)."""
    seed = p.seed if init_seed is None else init_seed
    torch.manual_seed(seed)
    model = MLP(widths)
    theta0 = parameters_to_vector(model.parameters()).detach().clone()

    def scalar_u(t, x):
        return functional_call(model, theta_to_params(t, model), (x,)).reshape(())

    idx = torch.linspace(0, len(p.x_int) - 1, n_anchor).long()
    xs = p.x_int[idx].clone()
    Hs = [hessian(scalar_u)(theta0, x) for x in xs]
    G2 = sum(H @ H for H in Hs) / len(Hs)
    G2 = 0.5 * (G2 + G2.T)
    scale = float(torch.diag(G2).mean())
    ev, U = torch.linalg.eigh(G2 / scale)
    P0 = (U * (1.0 / (ev.clamp_min(0) + eps))) @ U.T
    P0 = 0.5 * (P0 + P0.T)
    P = P0 / float(torch.diag(P0).mean())
    return 0.5 * (P + P.T)


def theta_to_params(theta: torch.Tensor, model: torch.nn.Module) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    i = 0
    for name, q in model.named_parameters():
        n = q.numel()
        out[name] = theta[i:i + n].reshape(q.shape)
        i += n
    return out


def random_basis(P: torch.Tensor, seed: int = 0) -> torch.Tensor:
    ev, _ = torch.linalg.eigh(P)
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(P.shape[0], P.shape[0], generator=g))
    Pr = (Q * ev) @ Q.T
    Pr = 0.5 * (Pr + Pr.T)
    return Pr / float(torch.diag(Pr).mean())


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def train_with_prior(
    p: Problem,
    P: torch.Tensor | None = None,
    lam: float = 0.0,
    nu: float | None = None,
    widths: tuple[int, ...] = (16, 16),
    steps: int = 2500,
    lr: float = 3e-3,
    sigma_prior: float | None = None,
) -> dict:
    """Adam training with + 0.5 lam base delta^T P delta, or its Student-t NLL."""
    sp = p.sigma_prior if sigma_prior is None else sigma_prior
    torch.manual_seed(p.seed)
    model = MLP(widths)
    params = list(model.parameters())
    theta0 = parameters_to_vector(params).detach().clone()
    n = theta0.numel()
    base = 1.0 / sp**2

    def prior_nll(theta: torch.Tensor) -> torch.Tensor:
        if P is None or lam == 0.0:
            return torch.zeros((), dtype=theta.dtype)
        d = theta - theta0
        q = d @ P @ d
        if nu is None:
            return 0.5 * lam * base * q
        c = 0.5 * (nu + n)
        om = (2.0 * nu / (nu + n)) * base
        return om * c * torch.log1p(lam * q / nu)

    def loss_fn() -> torch.Tensor:
        r = weighted_residual(model, p)
        theta = parameters_to_vector(params)
        return (0.5 * (r * r).sum() + 0.5 * base * (theta * theta).sum()
                + prior_nll(theta))

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()

    theta = parameters_to_vector(params).detach().clone()
    r = weighted_residual(model, p)
    jr = jacobian(lambda: weighted_residual(model, p), params, r.numel())
    d = theta - theta0
    q = float(d @ P @ d) if P is not None else 0.0

    if P is None or lam == 0.0:
        prec_prior = base * torch.eye(n, dtype=theta.dtype)
    elif nu is None:
        prec_prior = base * (torch.eye(n, dtype=theta.dtype) + lam * P)
    else:
        om = (2.0 * nu / (nu + n)) * base
        c = 0.5 * (nu + n)
        s = 1.0 + lam * q / nu
        Pd = P @ d
        Hp = om * (2 * c / nu) * (lam * P / s
                                  - (2.0 / nu) * torch.outer(lam * Pd, lam * Pd) / s**2)
        prec_prior = base * torch.eye(n, dtype=theta.dtype) + Hp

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

    with torch.no_grad():
        pred = model(X_TEST).reshape(-1).numpy()
    truth = p.exact(X_TEST.numpy().ravel())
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
    return {
        "fit": fit,
        "theta0": theta0,
        "prior_prec": prec_prior,
        "prior_var": torch.linalg.inv(prec_prior),
        "q": q,
        "psd": psd,
        "prec_eig_min": float(evp[0]),
        "prec_eig_max": float(evp[-1]),
    }


def function_prior_precision(
    model: MLP, p: Problem, lam: float, order: int, sigma_prior: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precision and field Jacobian of the u/u' function-space prior at the MAP."""
    x = p.x_int.clone().detach().requires_grad_(True)
    u = model(x)
    d = u
    for _ in range(order):
        d = torch.autograd.grad(d, x, torch.ones_like(d), create_graph=True)[0]
    d = d.reshape(-1)
    params = list(model.parameters())
    D = jacobian(lambda: d, params, d.numel())
    I = torch.eye(D.shape[1], dtype=D.dtype)
    prec = I / sigma_prior**2 + (lam / sigma_prior**2) * (D.T @ D)
    return 0.5 * (prec + prec.T), D


def train_function_prior(
    p: Problem,
    order: int,
    lam: float = 10.0,
    steps: int = 2500,
    lr: float = 3e-3,
    widths: tuple[int, ...] = (16, 16),
) -> dict:
    """Mirror of q8.train_fs, returning a Fit plus the field Jacobian."""
    torch.manual_seed(p.seed)
    model = MLP(widths)
    params = list(model.parameters())

    def field() -> torch.Tensor:
        x = p.x_int.clone().detach().requires_grad_(True)
        d = model(x)
        for _ in range(order):
            d = torch.autograd.grad(d, x, torch.ones_like(d), create_graph=True)[0]
        return d.reshape(-1)

    def loss_fn() -> torch.Tensor:
        r = weighted_residual(model, p)
        f = field()
        return (0.5 * (r * r).sum()
                + 0.5 * sum((q * q).sum() for q in params) / p.sigma_prior**2
                + 0.5 * lam * (f * f).sum() / p.sigma_prior**2)

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()

    r = weighted_residual(model, p)
    jr = jacobian(lambda: weighted_residual(model, p), params, r.numel())
    prec_prior, D = function_prior_precision(model, p, lam, order, p.sigma_prior)
    prec = jr.T @ jr + prec_prior
    prec = 0.5 * (prec + prec.T)
    sigma = torch.linalg.inv(prec)
    sigma = 0.5 * (sigma + sigma.T)

    with torch.no_grad():
        pred = model(X_TEST).reshape(-1).numpy()
    truth = p.exact(X_TEST.numpy().ravel())
    fit = Fit(
        model=model,
        theta=parameters_to_vector(params).detach().clone(),
        sigma=sigma,
        j_res=jr,
        train_loss=float(loss_fn().detach()),
        max_err=float(np.abs(pred - truth).max()),
        rmse=float(np.sqrt(np.mean((pred - truth) ** 2))),
        n_params=parameters_to_vector(params).numel(),
    )
    return {"fit": fit, "prior_prec": prec_prior, "field_jac": D,
            "prior_var": torch.linalg.inv(prec_prior)}


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def split_stats(mat: torch.Tensor, Pn: torch.Tensor, Pr: torch.Tensor,
                null_dim: int, rank: int) -> tuple[float, float]:
    return (float(torch.trace(Pn @ mat)) / null_dim,
            float(torch.trace(Pr @ mat)) / rank)


def prior_diagnostics(res: dict, p: Problem, Pn_map: torch.Tensor,
                      rank_map: int, overlap_init: float | None) -> dict:
    n = res["fit"].theta.numel()
    Pr = torch.eye(n, dtype=Pn_map.dtype) - Pn_map
    null_dim = n - rank_map
    prec = res["prior_prec"]
    var = res["prior_var"]
    vN, vR = split_stats(var, Pn_map, Pr, null_dim, rank_map)
    eN = float(torch.trace(Pn_map @ prec)) / float(torch.trace(prec))
    ev = torch.linalg.eigvalsh(0.5 * (prec + prec.T))
    out = {
        "prior_var_null": vN,
        "prior_var_row": vR,
        "prior_var_ratio": vN / vR,
        "prior_energy_null": eN,
        "prior_energy_uniform": null_dim / n,
        "prior_energy_ratio": eN / (null_dim / n),
        "prec_eig_min": float(ev[0]),
        "prec_eig_max": float(ev[-1]),
        "proper": bool(float(ev[0]) > 0),
        "null_dim": null_dim,
        "rank": rank_map,
    }
    if overlap_init is not None:
        out["init_null_overlap"] = overlap_init
    D = res.get("field_jac")
    if D is not None:
        GD = D.T @ D
        out["field_energy_null"] = (float(torch.trace(Pn_map @ GD))
                                    / float(torch.trace(GD)))
    return out


def posterior_metrics(fit: Fit, p: Problem) -> dict:
    pc = ppc_stats(fit, lambda m: weighted_residual(m, p), n_samples=100, seed=5)
    pf = pushforward_stats(fit, X_TEST, alpha=1.0, n_samples=80, seed=6)
    ns = nullspace_split(fit, X_TEST, alpha=1.0, n_samples=60, seed=7)
    kap = kappa_from_sweep(fit, X_TEST, alphas=(1e-2, 1e-1, 1.0), n_samples=60, seed=8)
    kap_loc = kappa_from_sweep(fit, X_TEST, alphas=(1e-4, 1e-3, 1e-2),
                               n_samples=60, seed=8)
    return {
        "ppc": pc["mean_chi2_per_dof"],
        "ppc_map": pc["map_chi2_per_dof"],
        "cov1": pf["cov_err_1st"],
        "cov2": pf["cov_err_2nd"],
        "tau1": pf["tau_1st"],
        "tau2": pf["tau_2nd"],
        "null_share": ns["null_share"],
        "func_change_null": ns["func_change_nullspace"],
        "func_change_row": ns["func_change_rowspace"],
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star": kap["alpha_star"],
        "kappa_local": kap_loc["kappa"],
        "kappa_local_slope": kap_loc["slope"],
        "alpha_star_local": kap_loc["alpha_star"],
        "max_err": fit.max_err,
        "rmse": fit.rmse,
    }


def coverage(fit: Fit, y: np.ndarray, specs, n_samples: int = 150,
             seed: int = 0) -> dict:
    """Posterior predictive coverage at alpha=1 for 1st, 2nd and exact maps."""
    theta = fit.theta
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed)
    deltas = torch.randn(n_samples, theta.numel(), generator=gen) @ L.T
    j_test = output_jacobian(fit.model, X_TEST)
    f_star = fit.model(X_TEST).reshape(-1).detach()
    jd = deltas @ j_test.T
    q = quadratic_forms(theta, deltas, X_TEST, specs)
    f_ex = torch.stack([
        functional_eval(theta + deltas[i], fit.model, X_TEST).reshape(-1).detach()
        for i in range(n_samples)
    ])
    out = {}
    for name, f in (("1st", f_star.unsqueeze(0) + jd),
                    ("2nd", f_star.unsqueeze(0) + jd + 0.5 * q),
                    ("exact", f_ex)):
        mu = f.mean(0).numpy()
        var = np.diag(covariance(f).numpy()) + 0.001**2
        s = np.sqrt(var)
        out[name] = {
            "coverage": {str(k): float(np.mean(np.abs(y - mu) <= zq * s))
                         for k, zq in ZQ.items()},
            "width95": float(np.mean(2 * ZQ[0.95] * s)),
            "nll": float(np.mean(0.5 * np.log(2 * np.pi * var)
                                + (y - mu) ** 2 / (2 * var))),
        }
    return out


# --------------------------------------------------------------------------
# One-task workers
# --------------------------------------------------------------------------


def one_main(cfg: tuple[str, int, int, int, float]) -> dict:
    method, seed, n_int, steps, fs_lam = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    p = Problem(sigma_prior=0.2, seed=seed, n_int=n_int)

    P_init = None
    init_overlap = None
    Pn0, rank0 = init_null_projector(p)

    if method == "base":
        res = train_with_prior(p, steps=steps)
    elif method == "insp1":
        res = train_with_prior(p, Pn0, 1.0, steps=steps)
    elif method == "insp3":
        res = train_with_prior(p, Pn0, 3.0, steps=steps)
    elif method == "insp10":
        res = train_with_prior(p, Pn0, 10.0, steps=steps)
    elif method == "insp_t4":
        res = train_with_prior(p, Pn0, 3.0, nu=4.0, steps=steps)
    elif method == "g2":
        P_init = g2_inverse_prior(p)
        res = train_with_prior(p, P_init, 10.0, steps=steps)
    elif method == "random":
        P_init = random_basis(g2_inverse_prior(p), seed=seed + 11)
        res = train_with_prior(p, P_init, 10.0, steps=steps)
    elif method == "iso012":
        res = train_with_prior(p, steps=steps, sigma_prior=0.12)
    elif method in ("u_prior", "H1_prior"):
        order = 0 if method == "u_prior" else 1
        res = train_function_prior(p, order, lam=fs_lam, steps=steps)
    elif method == "oracle":
        base = train_with_prior(p, steps=steps)
        Pn_map, _ = null_projector(base["fit"].j_res)
        res = train_with_prior(p, Pn_map, 3.0, steps=steps)
    else:
        raise ValueError(method)

    fit = res["fit"]
    Pn_map, rank_map = null_projector(fit.j_res)
    init_overlap = float(torch.trace(Pn0 @ Pn_map)) / (fit.theta.numel() - rank_map)
    diag = prior_diagnostics(res, p, Pn_map, rank_map, init_overlap)
    post = posterior_metrics(fit, p)
    n = fit.theta.numel()
    Pr_map = torch.eye(n, dtype=Pn_map.dtype) - Pn_map
    postN, postR = split_stats(fit.sigma, Pn_map, Pr_map,
                               n - rank_map, rank_map)
    post["post_var_null"] = postN
    post["post_var_row"] = postR
    post["post_var_ratio"] = postN / postR

    # spread of variance *within* the null subspace: is the shrinkage uniform?
    _, _, Vh = torch.linalg.svd(fit.j_res, full_matrices=False)
    Vn = Vh[rank_map:].T

    def null_spread(S: torch.Tensor) -> tuple[float, float, float]:
        A = Vn.T @ S @ Vn
        ev = torch.linalg.eigvalsh(0.5 * (A + A.T))
        mean = float(ev.mean())
        return (float(ev[-1]), float(ev[len(ev) // 2]),
                float(ev[-1] / mean) if mean > 0 else float("inf"))

    pmax, pmed, pspread = null_spread(fit.sigma)
    qmax, qmed, qspread = null_spread(res["prior_var"])
    post["post_null_max"] = pmax
    post["post_null_median"] = pmed
    post["post_null_spread"] = pspread
    diag["prior_null_max"] = qmax
    diag["prior_null_median"] = qmed
    diag["prior_null_spread"] = qspread
    return {
        "method": method,
        "seed": seed,
        "prior": diag,
        "posterior": post,
        "psd": res.get("psd", True),
        "q": res.get("q", 0.0),
    }


def one_cal(cfg: tuple[str, int, int, int, float, float]) -> dict:
    method, d, n_int, steps, sigma_y, fs_lam = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    p = Problem(n_obs=20, sigma_prior=0.2, sigma_y=sigma_y,
                seed=100 + d, noise_seed=1000 + d, n_int=n_int)

    if method == "base":
        res = train_with_prior(p, steps=steps)
    elif method == "insp1":
        Pn0, _ = init_null_projector(p)
        res = train_with_prior(p, Pn0, 1.0, steps=steps)
    elif method == "insp3":
        Pn0, _ = init_null_projector(p)
        res = train_with_prior(p, Pn0, 3.0, steps=steps)
    elif method == "insp10":
        Pn0, _ = init_null_projector(p)
        res = train_with_prior(p, Pn0, 10.0, steps=steps)
    elif method == "random":
        P = random_basis(g2_inverse_prior(p), seed=100 + d + 11)
        res = train_with_prior(p, P, 10.0, steps=steps)
    elif method == "iso012":
        res = train_with_prior(p, steps=steps, sigma_prior=0.12)
    elif method in ("u_prior", "H1_prior"):
        order = 0 if method == "u_prior" else 1
        res = train_function_prior(p, order, lam=fs_lam, steps=steps)
    elif method == "oracle":
        base = train_with_prior(p, steps=steps)
        Pn_map, _ = null_projector(base["fit"].j_res)
        res = train_with_prior(p, Pn_map, 3.0, steps=steps)
    else:
        raise ValueError(method)

    fit = res["fit"]
    rng = np.random.default_rng(5000 + d)
    y = p.exact(X_TEST.numpy().ravel()) + sigma_y * rng.standard_normal(X_TEST.shape[0])
    cov = coverage(fit, y, layer_specs(fit.model), seed=900 + d)
    return {"method": method, "d": d, "max_err": fit.max_err, "coverage": cov}


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def _mean(xs):
    return float(np.mean(xs))


def aggregate_main(rows: list[dict], methods: list[str]) -> dict:
    out = {}
    keys_p = ["prior_var_null", "prior_var_row", "prior_var_ratio",
              "prior_energy_null", "prior_energy_uniform", "prior_energy_ratio",
              "prec_eig_min", "prec_eig_max", "field_energy_null",
              "init_null_overlap", "prior_null_max", "prior_null_median",
              "prior_null_spread"]
    keys_q = ["ppc", "ppc_map", "cov1", "cov2", "tau1", "tau2", "null_share",
              "func_change_null", "func_change_row", "kappa", "kappa_slope",
              "alpha_star", "kappa_local", "kappa_local_slope",
              "alpha_star_local", "max_err", "rmse",
              "post_var_null", "post_var_row", "post_var_ratio",
              "post_null_max", "post_null_median", "post_null_spread"]
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        rec = {"n_seeds": len(rs), "prior": {}, "posterior": {}}
        for k in keys_p:
            vals = [r["prior"][k] for r in rs if k in r["prior"]]
            if vals:
                rec["prior"][k] = _mean(vals)
        for k in keys_q:
            vals = [r["posterior"][k] for r in rs]
            rec["posterior"][k] = _mean(vals)
        rec["posterior"]["max_err"] = {
            "mean": _mean([r["posterior"]["max_err"] for r in rs]),
            "min": float(np.min([r["posterior"]["max_err"] for r in rs])),
            "max": float(np.max([r["posterior"]["max_err"] for r in rs])),
        }
        rec["posterior"]["rmse"] = {
            "mean": _mean([r["posterior"]["rmse"] for r in rs]),
            "min": float(np.min([r["posterior"]["rmse"] for r in rs])),
            "max": float(np.max([r["posterior"]["rmse"] for r in rs])),
        }
        rec["posterior"]["alpha_star"] = {
            "mean": _mean([r["posterior"]["alpha_star"] for r in rs]),
            "min": float(np.min([r["posterior"]["alpha_star"] for r in rs])),
            "max": float(np.max([r["posterior"]["alpha_star"] for r in rs])),
        }
        rec["posterior"]["kappa"] = {
            "mean": _mean([r["posterior"]["kappa"] for r in rs]),
            "min": float(np.min([r["posterior"]["kappa"] for r in rs])),
            "max": float(np.max([r["posterior"]["kappa"] for r in rs])),
        }
        rec["psd_all"] = all(r["psd"] for r in rs)
        out[m] = rec
    return out


def aggregate_cal(rows: list[dict], methods: list[str], n_datasets: int) -> dict:
    out = {}
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        rec = {"n_datasets": len(rs), "methods": {}}
        for order in ("1st", "2nd", "exact"):
            rec["methods"][order] = {
                "coverage": {
                    k: _mean([r["coverage"][order]["coverage"][k] for r in rs])
                    for k in ("0.5", "0.8", "0.95")
                },
                "width95": _mean([r["coverage"][order]["width95"] for r in rs]),
                "nll": _mean([r["coverage"][order]["nll"] for r in rs]),
            }
        rec["max_err"] = _mean([r["max_err"] for r in rs])
        out[m] = rec
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--datasets", type=int, default=6)
    ap.add_argument("--sigma-y", type=float, default=0.001)
    ap.add_argument("--fs-lam", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--part", choices=["main", "cal", "all"], default="all")
    ap.add_argument("--out", default="q9_non_gaussian.json")
    a = ap.parse_args()

    t0 = time.time()
    out = {
        "config": vars(a),
        "provenance": [{
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "part": a.part,
            "seeds": a.seeds,
            "datasets": a.datasets,
            "steps": a.steps,
            "n_int": a.n_int,
            "fs_lam": a.fs_lam,
        }],
    }

    if a.part in ("main", "all"):
        cfgs = [(m, s, a.n_int, a.steps, a.fs_lam)
                for m in METHODS for s in a.seeds]
        rows = []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for i, r in enumerate(ex.map(one_main, cfgs)):
                rows.append(r)
                if (i + 1) % 11 == 0:
                    print(f"  main {i + 1}/{len(cfgs)}", flush=True)
        out["main_rows"] = rows
        out["main"] = aggregate_main(rows, METHODS)

    if a.part in ("cal", "all"):
        cfgs = [(m, d, a.n_int, a.steps, a.sigma_y, a.fs_lam)
                for m in CAL_METHODS for d in range(a.datasets)]
        rows = []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for i, r in enumerate(ex.map(one_cal, cfgs)):
                rows.append(r)
                if (i + 1) % 9 == 0:
                    print(f"  cal {i + 1}/{len(cfgs)}", flush=True)
        out["cal_rows"] = rows
        out["calibration"] = aggregate_cal(rows, CAL_METHODS, a.datasets)

    out["runtime_s"] = time.time() - t0
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")
    _print_summary(out)


def _print_summary(out: dict):
    if "main" in out:
        print("\nmethod       fit        PPC      kappa     alpha*     null  "
              "postN/postR  vN/vR  E_N/uniform  overlap")
        for m in METHODS:
            r = out["main"][m]
            q, pr = r["posterior"], r["prior"]
            print(f"{m:12s} {q['max_err']['mean']:.2e} {q['ppc']:9.2f} "
                  f"{q['kappa']['mean']:9.2f} {q['alpha_star']['mean']:.2e} "
                  f"{q['null_share']:5.2f}  {q['post_var_ratio']:10.2f}  "
                  f"{pr['prior_var_ratio']:5.2f}  "
                  f"{pr['prior_energy_ratio']:6.2f}     "
                  f"{pr.get('init_null_overlap', float('nan')):6.3f}")
    if "calibration" in out:
        print("\nmethod        order  cov50  cov80  cov95  width95    nll")
        for m in CAL_METHODS:
            for order in ("1st", "2nd", "exact"):
                c = out["calibration"][m]["methods"][order]
                print(f"{m:12s}  {order:5s}  {c['coverage']['0.5']:.3f}  "
                      f"{c['coverage']['0.8']:.3f}  {c['coverage']['0.95']:.3f}  "
                      f"{c['width95']:.4f}  {c['nll']:8.3f}")


if __name__ == "__main__":
    main()
