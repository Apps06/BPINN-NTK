"""Q15: Homotopy Predictor-Corrector Manifold Laplace, PDE Parameter Inversion,
and Non-Laplace B-PINN Baselines (Deep Ensembles & Mean-Field VI) vs HMC.

Addresses three NeurIPS-level gaps:
1. Homotopy-MC: Replaces single-jump 6-step LM retraction (which struggled on
   stiff Burgers and had outliers on Poisson in Q13) with a K-step predictor-
   corrector homotopy continuation along t in [0, 1] with adaptive halving.
2. True PDE Inverse Problem (`inverse_burgers`): Jointly infers both the field
   u(x) and an unknown physical viscosity nu = exp(eta) (true nu = 0.05, prior
   centered off-truth at log(0.08)) from 15 noisy interior sensors (sigma_y=0.02).
3. Non-Laplace B-PINN Baselines: Benchmarks 5-member PINN Deep Ensembles and
   Mean-Field Variational Inference (MFVI / Bayes-by-Backprop, Yang et al. 2021)
   head-to-head against converged multi-chain HMC, LLA, Homotopy-MC, Single-MC,
   and Euclidean Laplace across all 5 PDE regimes.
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
from torch.func import functional_call
from torch.nn.utils import parameters_to_vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    MLP,
    Problem,
    cholesky_safe,
    covariance,
    jacobian,
    output_jacobian,
    rel_frob,
    theta_to_params,
    weighted_residual,
)
from q12_nonlinear_pde import BurgersProblem, burgers_residual  # noqa: E402
from q13_hmc_reference import (  # noqa: E402
    FlatModel,
    ess_bulk,
    hmc_chain,
    mc_retract,
    split_rhat,
    summarise,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
Z95 = 1.959963984540054


# --------------------------------------------------------------------------
# Joint Inverse Burgers Problem: unknown viscosity nu = exp(eta)
# --------------------------------------------------------------------------


class InverseBurgersProblem:
    def __init__(self, n_int: int = 80, n_obs: int = 15, sigma_y: float = 0.02,
                 nu_true: float = 0.05, nu_prior_mean: float = 0.08,
                 eta_prior_sd: float = 0.5, sigma_prior: float = 0.2,
                 seed: int = 3, noise_seed: int = 0):
        self.nu_true = nu_true
        self.eta_prior_mean = math.log(nu_prior_mean)
        self.eta_prior_sd = eta_prior_sd
        self.sigma_prior = sigma_prior
        self.sigma_pde = 0.05
        self.sigma_bc = 0.01
        self.sigma_y = sigma_y
        self.seed = seed
        self.noise_seed = noise_seed

        self.x_int = torch.linspace(0.0, 1.0, n_int + 2)[1:-1].reshape(-1, 1)
        self.x_bc = torch.tensor([[0.0], [1.0]])
        self.x_obs = torch.linspace(0.05, 0.95, n_obs).reshape(-1, 1)
        rng = np.random.default_rng(noise_seed + 500)
        clean = self.exact(self.x_obs.numpy().ravel())
        self.y_obs = torch.tensor(clean + sigma_y * rng.standard_normal(clean.shape)).reshape(-1, 1)

    def exact(self, x: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x)

    def source(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.nu_true * (math.pi ** 2) * torch.sin(math.pi * x)
            + math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * x)
        )


def make_setting(setting: str, seed: int, noise_seed: int, n_int: int):
    if setting == "poisson":
        p = Problem(n_int=n_int, n_obs=10, sigma_y=0.01, sigma_prior=0.2,
                    seed=seed, noise_seed=noise_seed)
        return p, False, (lambda m, eta: weighted_residual(m, p))
    if setting == "illposed":
        p = Problem(n_int=n_int, n_obs=8, sigma_y=0.01, sigma_prior=0.2,
                    seed=seed, noise_seed=noise_seed)
        p.x_bc = torch.tensor([[0.0]])
        p.x_obs = torch.linspace(0.05, 0.45, 8).reshape(-1, 1)
        rng = np.random.default_rng(noise_seed)
        clean = p.exact(p.x_obs.numpy().ravel())
        p.y_obs = torch.tensor(clean + p.sigma_y * rng.standard_normal(clean.shape)).reshape(-1, 1)
        return p, False, (lambda m, eta: weighted_residual(m, p))
    if setting == "underdet":
        p = Problem(n_int=n_int, n_obs=0, sigma_prior=0.2, seed=seed, noise_seed=noise_seed)
        p.x_bc = torch.tensor([[0.0]])
        return p, False, (lambda m, eta: weighted_residual(m, p))
    if setting == "burgers":
        p = BurgersProblem(n_int=n_int, seed=seed)
        return p, False, (lambda m, eta: burgers_residual(m, p))
    if setting == "inverse_burgers":
        p = InverseBurgersProblem(n_int=n_int, seed=seed, noise_seed=noise_seed)

        def res_inv(m, eta):
            nu = torch.exp(eta)
            x = p.x_int.clone().detach().requires_grad_(True)
            u = m(x)
            du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
            d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
            r_pde = (-nu * d2u + u * du - p.source(x)).reshape(-1) / p.sigma_pde
            r_bc = m(p.x_bc).reshape(-1) / p.sigma_bc
            r_obs = (m(p.x_obs).reshape(-1) - p.y_obs.reshape(-1)) / p.sigma_y
            return torch.cat([r_pde, r_bc, r_obs])

        return p, True, res_inv
    raise ValueError(setting)


# --------------------------------------------------------------------------
# Unified Joint Parameter Helpers (theta_nn, optional eta = log nu)
# --------------------------------------------------------------------------


def prior_vec(n_nn: int, p, is_inverse: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (prior_mean, prior_inv_var) of length P."""
    mu = torch.zeros(n_nn + (1 if is_inverse else 0))
    iv = torch.full((n_nn + (1 if is_inverse else 0),), 1.0 / p.sigma_prior ** 2)
    if is_inverse:
        mu[-1] = p.eta_prior_mean
        iv[-1] = 1.0 / p.eta_prior_sd ** 2
    return mu, iv


def eval_residual(flat: FlatModel, res_fn, full_theta: torch.Tensor, is_inverse: bool) -> torch.Tensor:
    if is_inverse:
        flat.theta = full_theta[:-1]
        return res_fn(flat, full_theta[-1])
    flat.theta = full_theta
    return res_fn(flat, None)


def eval_field(flat: FlatModel, full_theta: torch.Tensor, is_inverse: bool, x=X_TEST) -> torch.Tensor:
    flat.theta = full_theta[:-1] if is_inverse else full_theta
    with torch.no_grad():
        return flat(x).reshape(-1)


def jac_full(flat: FlatModel, res_fn, full_theta: torch.Tensor, is_inverse: bool) -> torch.Tensor:
    th = full_theta.clone().requires_grad_(True)
    m = eval_residual(flat, res_fn, th, is_inverse).numel()
    return jacobian(lambda: eval_residual(flat, res_fn, th, is_inverse), [th], m)


def train_map_joint(p, is_inverse: bool, res_fn, seed: int, widths=(16, 16),
                    steps: int = 2000, lbfgs_iters: int = 800) -> tuple[MLP, torch.Tensor]:
    torch.manual_seed(seed)
    model = MLP(widths)
    params = list(model.parameters())
    n_nn = sum(q.numel() for q in params)
    mu_p, iv_p = prior_vec(n_nn, p, is_inverse)
    eta = torch.tensor(p.eta_prior_mean, requires_grad=True) if is_inverse else None
    opt_params = params + ([eta] if is_inverse else [])

    def loss_fn() -> torch.Tensor:
        r = res_fn(model, eta)
        th = parameters_to_vector(params)
        if is_inverse:
            th = torch.cat([th, eta.unsqueeze(0)])
        d = th - mu_p
        return 0.5 * (r * r).sum() + 0.5 * (iv_p * d * d).sum()

    opt = torch.optim.Adam(opt_params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()

    opt2 = torch.optim.LBFGS(opt_params, lr=1.0, max_iter=lbfgs_iters, history_size=50,
                             tolerance_grad=1e-12, tolerance_change=1e-14,
                             line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt2.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        return loss

    opt2.step(closure)
    th = parameters_to_vector(params).detach().clone()
    if is_inverse:
        th = torch.cat([th, eta.detach().clone().unsqueeze(0)])
    return model, th


# --------------------------------------------------------------------------
# Homotopy Predictor-Corrector Manifold Retraction
# --------------------------------------------------------------------------


def homotopy_mc_retract(
    flat: FlatModel,
    res_fn,
    theta_star: torch.Tensor,
    r_star: torch.Tensor,
    j_star: torch.Tensor,
    delta: torch.Tensor,
    is_inverse: bool,
    n_steps: int = 6,
    max_corr: int = 5,
    tol_chi2: float = 1e-4,
) -> tuple[torch.Tensor, float]:
    """Predictor-corrector homotopy continuation onto R(theta) = R* + t * J* delta.

    Marches t from 0 -> 1 in adaptive increments (halving on failure), keeping
    each predictor jump inside the local Gauss-Newton basin of M_phys.
    """
    th = theta_star.clone()
    jd = j_star @ delta
    M = r_star.numel()
    t = 0.0
    dt = 1.0 / n_steps
    min_dt = 1.0 / 32.0

    def solve_corr(th_init: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, float]:
        cur = th_init
        r = eval_residual(flat, res_fn, cur, is_inverse).detach() - target
        nr = float(r @ r)
        mu_scale = 1e-7
        for _ in range(max_corr):
            if nr / M < tol_chi2:
                break
            J = jac_full(flat, res_fn, cur, is_inverse)
            G = J @ J.T
            mu = mu_scale * max(float(torch.trace(G)) / G.shape[0], 1e-12)
            step = -J.T @ torch.linalg.solve(G + mu * torch.eye(G.shape[0]), r)
            cand = cur + step
            r_new = eval_residual(flat, res_fn, cand, is_inverse).detach() - target
            n_new = float(r_new @ r_new)
            if n_new < nr:
                cur, r, nr = cand, r_new, n_new
                mu_scale = max(mu_scale / 10.0, 1e-12)
            else:
                mu_scale *= 50.0
        return cur, nr / M

    last_chi2 = 0.0
    while t < 1.0 - 1e-12:
        step_dt = min(dt, 1.0 - t)
        t_next = t + step_dt
        pred = th + step_dt * delta
        target = r_star + t_next * jd
        cand, chi2 = solve_corr(pred, target)
        if chi2 <= 0.25 or step_dt <= min_dt:
            th, t, last_chi2 = cand, t_next, chi2
            if chi2 < 1e-2:
                dt = min(dt * 1.5, 1.0 / n_steps)
        else:
            dt = max(step_dt * 0.5, min_dt)

    return th, last_chi2


# --------------------------------------------------------------------------
# Non-Laplace Baselines: 5-PINN Deep Ensemble & Mean-Field VI (MFVI)
# --------------------------------------------------------------------------


def run_deep_ensemble(p, is_inverse: bool, res_fn, base_seed: int, n_members: int = 5,
                      widths=(16, 16)) -> tuple[torch.Tensor, torch.Tensor, float]:
    t0 = time.time()
    thetas = []
    fs = []
    for k in range(n_members):
        m, th = train_map_joint(p, is_inverse, res_fn, seed=base_seed + 100 * (k + 1),
                                widths=widths, steps=1500, lbfgs_iters=500)
        flat = FlatModel(m)
        thetas.append(th)
        fs.append(eval_field(flat, th, is_inverse))
    return torch.stack(thetas), torch.stack(fs), time.time() - t0


def run_mfvi(p, is_inverse: bool, res_fn, model_map: MLP, theta_star: torch.Tensor,
             vi_steps: int = 1200, n_mc: int = 4, n_eval: int = 200,
             seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Mean-Field Variational Inference (factorized Gaussian ELBO, initialized at MAP)."""
    t0 = time.time()
    P = theta_star.numel()
    n_nn = P - (1 if is_inverse else 0)
    mu_p, iv_p = prior_vec(n_nn, p, is_inverse)
    flat = FlatModel(model_map)

    mu = theta_star.clone().detach().requires_grad_(True)
    # Initialize log_sd small so ELBO starts in a stable basin near MAP
    log_sd = torch.full((P,), math.log(0.01), requires_grad=True)
    opt = torch.optim.Adam([mu, log_sd], lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=vi_steps, eta_min=5e-4)
    gen = torch.Generator().manual_seed(seed + 777)

    for _ in range(vi_steps):
        opt.zero_grad(set_to_none=True)
        sd = torch.exp(log_sd.clamp(-10.0, 1.0))
        nll_sum = 0.0
        for _ in range(n_mc):
            eps = torch.randn(P, generator=gen)
            th = mu + sd * eps
            r = eval_residual(flat, res_fn, th, is_inverse)
            nll_sum = nll_sum + 0.5 * (r * r).sum()
        nll = nll_sum / n_mc
        # Closed-form KL(N(mu, diag(sd^2)) || N(mu_p, diag(1/iv_p)))
        kl = 0.5 * (iv_p * (sd * sd + (mu - mu_p) ** 2) - 1.0 - torch.log(iv_p) - 2.0 * log_sd.clamp(-10.0, 1.0)).sum()
        loss = nll + kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_([mu, log_sd], 50.0)
        opt.step()
        sched.step()

    sd = torch.exp(log_sd.detach().clamp(-10.0, 1.0))
    mu_d = mu.detach()
    g2 = torch.Generator().manual_seed(seed + 888)
    thetas = mu_d.unsqueeze(0) + torch.randn(n_eval, P, generator=g2) * sd.unsqueeze(0)
    fs = torch.stack([eval_field(flat, th, is_inverse) for th in thetas])
    return thetas, fs, time.time() - t0


# --------------------------------------------------------------------------
# One Job = (setting, dataset)
# --------------------------------------------------------------------------


def ppc_joint(flat: FlatModel, res_fn, thetas: torch.Tensor, is_inverse: bool) -> dict:
    vals = []
    for th in thetas:
        r = eval_residual(flat, res_fn, th, is_inverse).detach()
        vals.append(float((r * r).sum()) / r.numel())
    arr = np.asarray(vals)
    return {"ppc_mean": float(arr.mean()), "ppc_median": float(np.median(arr)),
            "ppc_frac_gt10": float(np.mean(arr > 10.0))}


def nu_stats(thetas: torch.Tensor, nu_true: float, hmc_nu_sd: float | None = None) -> dict:
    nus = torch.exp(thetas[:, -1]).numpy()
    mean = float(nus.mean())
    sd = float(nus.std(ddof=1)) if len(nus) > 1 else 0.0
    out = {
        "nu_mean": mean,
        "nu_sd": sd,
        "nu_abs_err": abs(mean - nu_true),
        "nu_in_95ci": float(abs(mean - nu_true) <= Z95 * sd),
    }
    if hmc_nu_sd is not None and hmc_nu_sd > 0:
        out["nu_sd_over_hmc"] = sd / hmc_nu_sd
    return out


def run_job(cfg: dict) -> dict:
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    setting, seed, noise_seed = cfg["setting"], cfg["seed"], cfg["noise_seed"]
    p, is_inv, res_fn = make_setting(setting, seed, noise_seed, cfg["n_int"])

    t0 = time.time()
    model, theta_star = train_map_joint(p, is_inv, res_fn, seed=seed, widths=(16, 16))
    P = theta_star.numel()
    n_nn = P - (1 if is_inv else 0)
    mu_p, iv_p = prior_vec(n_nn, p, is_inv)
    flat = FlatModel(model)

    r_star = eval_residual(flat, res_fn, theta_star, is_inv).detach()
    j_star = jac_full(flat, res_fn, theta_star, is_inv)
    H_ggn = j_star.T @ j_star + torch.diag(iv_p)
    Sigma = torch.linalg.inv(0.5 * (H_ggn + H_ggn.T))
    Sigma = 0.5 * (Sigma + Sigma.T)
    L = cholesky_safe(Sigma)

    j_u_nn = output_jacobian(model, X_TEST)
    j_u = torch.cat([j_u_nn, torch.zeros(X_TEST.shape[0], 1)], dim=1) if is_inv else j_u_nn
    f_star = eval_field(flat, theta_star, is_inv)
    truth = p.exact(X_TEST.numpy().ravel())
    train_s = time.time() - t0

    # ---- Gold-standard HMC ----
    t1 = time.time()

    def Ug(w: torch.Tensor):
        w = w.detach().requires_grad_(True)
        th = theta_star + L @ w
        r = eval_residual(flat, res_fn, th, is_inv)
        d = th - mu_p
        U = 0.5 * (r * r).sum() + 0.5 * (iv_p * d * d).sum()
        g, = torch.autograd.grad(U, w)
        return float(U.detach()), g.detach()

    gen = torch.Generator().manual_seed(2000 + noise_seed)
    chains = []
    for c in range(cfg["chains"]):
        w0 = torch.randn(P, generator=gen)
        chains.append(hmc_chain(Ug, w0, cfg["warm"], cfg["samp"], cfg["thin"],
                                seed=20_000 * (noise_seed + 1) + c, traj=1.5))
    hmc_s = time.time() - t1
    W = torch.cat([ch["w"] for ch in chains])
    thetas_hmc = theta_star.unsqueeze(0) + W @ L.T
    F_hmc_ch = [torch.stack([eval_field(flat, theta_star + L @ w, is_inv) for w in ch["w"]]) for ch in chains]
    F_hmc = torch.cat(F_hmc_ch)
    rhat_f = [split_rhat(np.stack([fc[:, i].numpy() for fc in F_hmc_ch])) for i in (10, 20, 30)]
    ess_f = [ess_bulk(np.stack([fc[:, i].numpy() for fc in F_hmc_ch])) for i in (10, 20, 30)]
    ref_mean, ref_sd, ref_cov = F_hmc.mean(0), F_hmc.std(0), covariance(F_hmc)
    hmc_nu_sd = float(torch.exp(thetas_hmc[:, -1]).std(unbiased=True)) if is_inv else None

    # ---- Laplace variants ----
    S = cfg["n_lap"]
    g2 = torch.Generator().manual_seed(77 + noise_seed)
    delta = torch.randn(S, P, generator=g2) @ L.T
    F_lla = f_star.unsqueeze(0) + delta @ j_u.T
    thetas_lap = theta_star.unsqueeze(0) + delta
    F_lap = torch.stack([eval_field(flat, th, is_inv) for th in thetas_lap])

    # Single-jump MC ablation
    n_mc = cfg["n_mc"]
    t_s = time.time()
    smc_thetas = []
    for d in delta[:n_mc]:
        if is_inv:
            # reuse homotopy with n_steps=1, no halving equivalent via simple LM
            th, _ = homotopy_mc_retract(flat, res_fn, theta_star, r_star, j_star, d, True,
                                        n_steps=1, max_corr=6, tol_chi2=1e-6)
        else:
            th, _ = mc_retract(flat, lambda m: res_fn(m, None), theta_star, r_star, j_star, d, iters=6)
        smc_thetas.append(th)
    thetas_smc = torch.stack(smc_thetas)
    F_smc = torch.stack([eval_field(flat, th, is_inv) for th in thetas_smc])
    smc_s = time.time() - t_s

    # Homotopy Predictor-Corrector MC (our improved method)
    t_h = time.time()
    hmc_mc_thetas, hmc_mc_resids = [], []
    for d in delta[:n_mc]:
        th, rr = homotopy_mc_retract(flat, res_fn, theta_star, r_star, j_star, d, is_inv,
                                     n_steps=6, max_corr=5, tol_chi2=1e-4)
        hmc_mc_thetas.append(th)
        hmc_mc_resids.append(rr)
    thetas_hom = torch.stack(hmc_mc_thetas)
    F_hom = torch.stack([eval_field(flat, th, is_inv) for th in thetas_hom])
    hom_s = time.time() - t_h

    # Non-Laplace baselines: 5-PINN Deep Ensemble & MFVI
    thetas_ens, F_ens, ens_s = run_deep_ensemble(p, is_inv, res_fn, base_seed=seed + 10 * noise_seed, n_members=5)
    thetas_vi, F_vi, vi_s = run_mfvi(p, is_inv, res_fn, model, theta_star, vi_steps=1000, n_eval=200, seed=noise_seed)

    ref = dict(ref_mean=ref_mean, ref_sd=ref_sd, ref_cov=ref_cov)
    methods = {
        "hmc": summarise(F_hmc, truth),
        "lla": summarise(F_lla, truth, **ref),
        "homotopy_mc": summarise(F_hom, truth, **ref),
        "single_mc": summarise(F_smc, truth, **ref),
        "deep_ensemble": summarise(F_ens, truth, **ref),
        "mfvi": summarise(F_vi, truth, **ref),
        "laplace": summarise(F_lap, truth, **ref),
    }
    methods["hmc"].update(ppc_joint(flat, res_fn, thetas_hmc[:: max(1, len(thetas_hmc) // 120)], is_inv))
    lin_r = r_star.unsqueeze(0) + delta[:120] @ j_star.T
    methods["lla"]["ppc_mean"] = float(((lin_r ** 2).sum(1) / lin_r.shape[1]).mean())
    methods["homotopy_mc"].update(ppc_joint(flat, res_fn, thetas_hom, is_inv))
    methods["single_mc"].update(ppc_joint(flat, res_fn, thetas_smc, is_inv))
    methods["deep_ensemble"].update(ppc_joint(flat, res_fn, thetas_ens, is_inv))
    methods["mfvi"].update(ppc_joint(flat, res_fn, thetas_vi[:120], is_inv))
    methods["laplace"].update(ppc_joint(flat, res_fn, thetas_lap[:120], is_inv))

    if is_inv:
        methods["hmc"].update(nu_stats(thetas_hmc, p.nu_true))
        methods["lla"].update(nu_stats(thetas_lap, p.nu_true, hmc_nu_sd))
        methods["homotopy_mc"].update(nu_stats(thetas_hom, p.nu_true, hmc_nu_sd))
        methods["single_mc"].update(nu_stats(thetas_smc, p.nu_true, hmc_nu_sd))
        methods["deep_ensemble"].update(nu_stats(thetas_ens, p.nu_true, hmc_nu_sd))
        methods["mfvi"].update(nu_stats(thetas_vi, p.nu_true, hmc_nu_sd))
        methods["laplace"].update(nu_stats(thetas_lap, p.nu_true, hmc_nu_sd))

    return {
        "setting": setting,
        "noise_seed": noise_seed,
        "n_params": P,
        "train_s": round(train_s, 1),
        "hmc_s": round(hmc_s, 1),
        "homotopy_mc_s": round(hom_s, 1),
        "single_mc_s": round(smc_s, 1),
        "ensemble_s": round(ens_s, 1),
        "mfvi_s": round(vi_s, 1),
        "hmc_diag": {
            "max_rhat_f": float(max(rhat_f)),
            "min_ess_f": float(min(ess_f)),
            "divergences": int(sum(ch["divergences"] for ch in chains)),
            "mean_accept": float(np.mean([ch["accept"] for ch in chains])),
        },
        "methods": methods,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+",
                    default=["poisson", "illposed", "underdet", "burgers", "inverse_burgers"])
    ap.add_argument("--datasets", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--n-int", type=int, default=80)
    ap.add_argument("--chains", type=int, default=3)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--samp", type=int, default=300)
    ap.add_argument("--thin", type=int, default=2)
    ap.add_argument("--n-lap", type=int, default=300)
    ap.add_argument("--n-mc", type=int, default=40)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="q15_homotopy_baselines.json")
    a = ap.parse_args()

    cfgs = [
        dict(setting=s, seed=a.seed, noise_seed=k, n_int=a.n_int, chains=a.chains,
             warm=a.warm, samp=a.samp, thin=a.thin, n_lap=a.n_lap, n_mc=a.n_mc)
        for s in a.settings for k in range(a.datasets)
    ]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_job, cfgs):
            rows.append(r)
            hd = r["hmc_diag"]
            print(
                f"[{r['setting']:15s} ds={r['noise_seed']}] rhat={hd['max_rhat_f']:.3f} "
                f"ess={hd['min_ess_f']:.0f} div={hd['divergences']} "
                f"(hmc={r['hmc_s']}s hom={r['homotopy_mc_s']}s ens={r['ensemble_s']}s vi={r['mfvi_s']}s)",
                flush=True,
            )
            for m, s in r["methods"].items():
                nu_str = f" nu={s['nu_mean']:.4f}±{s['nu_sd']:.4f}" if "nu_mean" in s else ""
                print(
                    f"    {m:13s} sd/hmc={s.get('sd_ratio_vs_hmc', 1.0):6.3f} "
                    f"covErr={s.get('cov_err_vs_hmc', 0.0):7.3f} "
                    f"ppc={s.get('ppc_mean', float('nan')):8.2f}{nu_str}",
                    flush=True,
                )

    summary = {}
    for s in a.settings:
        sub = [r for r in rows if r["setting"] == s]
        summary[s] = {}
        for m in sub[0]["methods"]:
            keys = sub[0]["methods"][m].keys()
            summary[s][m] = {k: float(np.mean([r["methods"][m][k] for r in sub])) for k in keys}
        summary[s]["hmc_diag"] = {
            "max_rhat_f": float(max(r["hmc_diag"]["max_rhat_f"] for r in sub)),
            "min_ess_f": float(min(r["hmc_diag"]["min_ess_f"] for r in sub)),
            "total_divergences": int(sum(r["hmc_diag"]["divergences"] for r in sub)),
        }

    out = {"config": vars(a), "runtime_s": round(time.time() - t0, 1),
           "summary": summary, "rows": rows}
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"saved -> {path} ({out['runtime_s']:.1f}s)")


if __name__ == "__main__":
    main()
