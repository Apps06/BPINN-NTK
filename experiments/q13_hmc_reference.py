"""Q13: HMC ground truth vs Laplace variants on PINN posteriors.

The central question every earlier experiment left open: what does the *true*
posterior look like?  All prior diagnostics compared the Laplace Gaussian with
its own linearisation.  Here we sample the actual posterior

    p(theta | D) ∝ exp(-1/2 ||R(theta)||^2 - 1/2 ||theta||^2 / sigma_p^2)

with preconditioned HMC (whitened by the GGN Laplace covariance, dual-averaging
step size, overdispersed starts drawn from the Laplace Gaussian itself) and
compare its function-space predictive with:

    lla       linearised Laplace, f* + J_u delta           (closed form)
    laplace   Euclidean Laplace pushed through the net     f(theta* + delta)
    hess_lla  linearised Laplace with the *exact* Hessian
    hess_nl   exact-Hessian Laplace pushed through the net
    rs        row-space projected Laplace, f(theta* + P_row delta)
    mc        residual-matched retraction: theta* + delta, then LM steps so
              that R(theta) = R* + J* delta (nonlinear residual excursion
              removed; null component of delta kept to first order)

Settings:
    poisson     -u''=1, u(0)=u(1)=0, 10 noisy obs        (well-posed forward)
    illposed    -u''=1, u(0)=0 only, 8 noisy obs on [0.05, 0.45]  (ill-posed)
    burgers     -nu u'' + u u' = f, u(0)=u(1)=0           (nonlinear PDE)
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

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
X_TEST = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
Z95 = 1.959963984540054


# --------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------


def make_problem(setting: str, seed: int, noise_seed: int, n_int: int):
    if setting == "poisson":
        p = Problem(n_int=n_int, n_obs=10, sigma_y=0.01, sigma_prior=0.2,
                    seed=seed, noise_seed=noise_seed)
        return p, (lambda m: weighted_residual(m, p))
    if setting == "illposed":
        p = Problem(n_int=n_int, n_obs=8, sigma_y=0.01, sigma_prior=0.2,
                    seed=seed, noise_seed=noise_seed)
        p.x_bc = torch.tensor([[0.0]])
        p.x_obs = torch.linspace(0.05, 0.45, 8).reshape(-1, 1)
        rng = np.random.default_rng(noise_seed)
        clean = p.exact(p.x_obs.numpy().ravel())
        p.y_obs = torch.tensor(clean + p.sigma_y * rng.standard_normal(clean.shape)).reshape(-1, 1)
        return p, (lambda m: weighted_residual(m, p))
    if setting == "underdet":
        # u(0)=0 only, no data: the slope mode u = x(1-x)/2 + c x is fixed by
        # the weight prior alone, so row(J_u) is NOT inside row(J_res).
        p = Problem(n_int=n_int, n_obs=0, sigma_prior=0.2, seed=seed, noise_seed=noise_seed)
        p.x_bc = torch.tensor([[0.0]])
        return p, (lambda m: weighted_residual(m, p))
    if setting == "burgers":
        p = BurgersProblem(n_int=n_int, seed=seed)
        return p, (lambda m: burgers_residual(m, p))
    raise ValueError(setting)


class FlatModel(torch.nn.Module):
    """Evaluate `base` at an externally supplied flat parameter vector."""

    def __init__(self, base: torch.nn.Module):
        super().__init__()
        self.base = base
        self.theta: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functional_call(self.base, theta_to_params(self.theta, self.base), (x,))


def train_map(residual_fn, sigma_prior: float, seed: int, widths=(16, 16),
              steps: int = 2500, lbfgs_iters: int = 1000) -> MLP:
    torch.manual_seed(seed)
    model = MLP(widths)
    params = list(model.parameters())
    base = 1.0 / sigma_prior ** 2

    def loss_fn() -> torch.Tensor:
        r = residual_fn(model)
        th = parameters_to_vector(params)
        return 0.5 * (r * r).sum() + 0.5 * base * (th * th).sum()

    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()
    opt2 = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_iters, history_size=50,
                             tolerance_grad=1e-12, tolerance_change=1e-14,
                             line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt2.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        return loss

    opt2.step(closure)
    return model


# --------------------------------------------------------------------------
# HMC in whitened coordinates  theta = theta* + L w,  Sigma = L L^T
# --------------------------------------------------------------------------


def make_potential(flat: FlatModel, residual_fn, theta_star, L, sigma_prior):
    inv_var = 1.0 / sigma_prior ** 2

    def U_and_grad(w: torch.Tensor):
        w = w.detach().requires_grad_(True)
        theta = theta_star + L @ w
        flat.theta = theta
        r = residual_fn(flat)
        U = 0.5 * (r * r).sum() + 0.5 * inv_var * (theta * theta).sum()
        g, = torch.autograd.grad(U, w)
        return float(U.detach()), g.detach()

    return U_and_grad


def hmc_chain(Ug, w0: torch.Tensor, n_warm: int, n_samp: int, thin: int, seed: int,
              traj: float = 1.5, max_leap: int = 200, target: float = 0.8) -> dict:
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    dim = w0.numel()
    w = w0.clone()
    U, g = Ug(w)
    eps = 0.05
    mu, gamma, t0, kap = math.log(10 * eps), 0.05, 10.0, 0.75
    h_bar, log_eps_bar = 0.0, 0.0
    samples, energies, accepts, n_div, n_grad = [], [], [], 0, 0

    for it in range(n_warm + n_samp):
        e = eps * float(rng.uniform(0.9, 1.1))
        n_leap = int(min(max_leap, max(1, math.ceil(traj / e))))
        p0 = torch.randn(dim, generator=gen)
        H0 = U + 0.5 * float(p0 @ p0)
        wn, pn, gn = w.clone(), p0 - 0.5 * e * g, g
        Un, div = U, False
        for l_i in range(n_leap):
            wn = wn + e * pn
            Un, gn = Ug(wn)
            n_grad += 1
            if not math.isfinite(Un) or Un - H0 > 1000.0:
                div = True
                break
            if l_i < n_leap - 1:
                pn = pn - e * gn
        if div:
            acc = 0.0
            n_div += it >= n_warm
        else:
            pn = pn - 0.5 * e * gn
            dH = Un + 0.5 * float(pn @ pn) - H0
            acc = float(min(1.0, math.exp(min(0.0, -dH)))) if math.isfinite(dH) else 0.0
            if rng.uniform() < acc:
                w, U, g = wn, Un, gn
        if it < n_warm:
            m = it + 1
            h_bar = (1 - 1 / (m + t0)) * h_bar + (target - acc) / (m + t0)
            log_eps = mu - math.sqrt(m) / gamma * h_bar
            eta = m ** (-kap)
            log_eps_bar = eta * log_eps + (1 - eta) * log_eps_bar
            eps = math.exp(log_eps)
            if it == n_warm - 1:
                eps = math.exp(log_eps_bar)
        else:
            accepts.append(acc)
            if (it - n_warm) % thin == 0:
                samples.append(w.clone())
                energies.append(U)
    return {
        "w": torch.stack(samples),
        "U": np.asarray(energies),
        "accept": float(np.mean(accepts)),
        "eps": eps,
        "n_leap": int(min(max_leap, max(1, math.ceil(traj / eps)))),
        "divergences": int(n_div),
        "n_grad": n_grad,
    }


def split_rhat(chains: np.ndarray) -> float:
    """chains: (n_chains, n_draws). Split-R-hat (Gelman et al. 2013)."""
    c, n = chains.shape
    h = n // 2
    s = np.concatenate([chains[:, :h], chains[:, h:2 * h]], axis=0)
    m, nn = s.shape
    means = s.mean(axis=1)
    W = s.var(axis=1, ddof=1).mean()
    B = nn * means.var(ddof=1)
    var = (nn - 1) / nn * W + B / nn
    return float(np.sqrt(var / W)) if W > 0 else float("nan")


def ess_bulk(chains: np.ndarray) -> float:
    """Crude multi-chain ESS from lag autocorrelation (Geyer initial positive)."""
    c, n = chains.shape
    x = chains - chains.mean(axis=1, keepdims=True)
    var = x.var()
    if var <= 0:
        return float("nan")
    rho_sum = 0.0
    for lag in range(1, n // 2):
        r = np.mean([np.mean(x[i, :-lag] * x[i, lag:]) for i in range(c)]) / var
        if r < 0.05:
            break
        rho_sum += r
    return float(c * n / (1 + 2 * rho_sum))


# --------------------------------------------------------------------------
# Laplace variants
# --------------------------------------------------------------------------


def exact_hessian(flat: FlatModel, residual_fn, theta_star, sigma_prior) -> torch.Tensor:
    th = theta_star.clone().requires_grad_(True)
    flat.theta = th
    r = residual_fn(flat)
    U = 0.5 * (r * r).sum() + 0.5 * (th * th).sum() / sigma_prior ** 2
    g, = torch.autograd.grad(U, th, create_graph=True)
    rows = [torch.autograd.grad(g[i], th, retain_graph=True)[0] for i in range(th.numel())]
    H = torch.stack(rows).detach()
    return 0.5 * (H + H.T)


def residual_at(flat, residual_fn, theta) -> torch.Tensor:
    flat.theta = theta
    return residual_fn(flat).detach()


def jac_at(flat, residual_fn, theta) -> torch.Tensor:
    th = theta.clone().requires_grad_(True)
    flat.theta = th
    m = residual_fn(flat).numel()
    return jacobian(lambda: residual_fn(flat), [th], m)


def f_at(flat, theta, x=X_TEST) -> torch.Tensor:
    flat.theta = theta
    with torch.no_grad():
        return flat(x).reshape(-1)


def mc_retract(flat, residual_fn, theta_star, r_star, j_star, delta, iters: int = 6):
    """LM retraction so that R(theta) ~= R* + J* delta (min-norm steps)."""
    target = r_star + j_star @ delta
    th = theta_star + delta
    r = residual_at(flat, residual_fn, th) - target
    nr = float(r @ r)
    mu_scale = 1e-8
    for _ in range(iters):
        J = jac_at(flat, residual_fn, th)
        G = J @ J.T
        mu = mu_scale * float(torch.trace(G)) / G.shape[0]
        step = -J.T @ torch.linalg.solve(G + mu * torch.eye(G.shape[0]), r)
        th_new = th + step
        r_new = residual_at(flat, residual_fn, th_new) - target
        n_new = float(r_new @ r_new)
        if n_new < nr:
            th, r, nr = th_new, r_new, n_new
            mu_scale = max(mu_scale / 10, 1e-12)
        else:
            mu_scale *= 100
    return th, nr / r.numel()


def summarise(F: torch.Tensor, truth: np.ndarray, ref_mean=None, ref_sd=None, ref_cov=None) -> dict:
    mean = F.mean(0)
    sd = F.std(0)
    t = torch.tensor(truth)
    out = {
        "mean_sd": float(sd.mean()),
        "cov95": float(((t - mean).abs() <= Z95 * sd).double().mean()),
        "rmse_mean": float(torch.sqrt(((mean - t) ** 2).mean())),
        "nll": float(torch.mean(0.5 * ((t - mean) / sd) ** 2 + torch.log(sd)
                                + 0.5 * math.log(2 * math.pi))),
    }
    if ref_sd is not None:
        out["sd_ratio_vs_hmc"] = float((sd / ref_sd).mean())
        out["log_sd_ratio_abs"] = float(torch.log(sd / ref_sd).abs().mean())
        out["mean_shift_vs_hmc"] = float(((mean - ref_mean).abs() / ref_sd).mean())
        out["cov_err_vs_hmc"] = rel_frob(covariance(F), ref_cov)
    return out


def ppc(flat, residual_fn, thetas) -> dict:
    vals = []
    for th in thetas:
        r = residual_at(flat, residual_fn, th)
        vals.append(float((r * r).sum()) / r.numel())
    a = np.asarray(vals)
    return {"ppc_mean": float(a.mean()), "ppc_median": float(np.median(a)),
            "ppc_frac_gt10": float(np.mean(a > 10))}


# --------------------------------------------------------------------------
# One job = one (setting, dataset)
# --------------------------------------------------------------------------


def run_job(cfg: dict) -> dict:
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    setting, seed, noise_seed = cfg["setting"], cfg["seed"], cfg["noise_seed"]
    p, residual_fn = make_problem(setting, seed, noise_seed, cfg["n_int"])
    sp = p.sigma_prior
    t0 = time.time()
    model = train_map(residual_fn, sp, seed, widths=tuple(cfg["widths"]))
    params = list(model.parameters())
    theta_star = parameters_to_vector(params).detach().clone()
    n = theta_star.numel()
    flat = FlatModel(model)

    r_star = residual_at(flat, residual_fn, theta_star)
    j_star = jac_at(flat, residual_fn, theta_star)
    H_ggn = j_star.T @ j_star + torch.eye(n) / sp ** 2
    Sigma = torch.linalg.inv(0.5 * (H_ggn + H_ggn.T))
    Sigma = 0.5 * (Sigma + Sigma.T)
    L = cholesky_safe(Sigma)
    j_u = output_jacobian(model, X_TEST)
    f_star = f_at(flat, theta_star)
    truth = p.exact(X_TEST.numpy().ravel())
    train_s = time.time() - t0

    # ---- HMC -----------------------------------------------------------
    t1 = time.time()
    Ug = make_potential(flat, residual_fn, theta_star, L, sp)
    gen = torch.Generator().manual_seed(1000 + noise_seed)
    chains = []
    for c in range(cfg["chains"]):
        w0 = torch.randn(n, generator=gen)          # overdispersed: a Laplace draw
        chains.append(hmc_chain(Ug, w0, cfg["warm"], cfg["samp"], cfg["thin"],
                                seed=10_000 * (noise_seed + 1) + c, traj=cfg["traj"]))
    hmc_s = time.time() - t1
    W = torch.cat([ch["w"] for ch in chains])
    thetas_hmc = theta_star.unsqueeze(0) + W @ L.T
    F_hmc_ch = [torch.stack([f_at(flat, theta_star + L @ w) for w in ch["w"]]) for ch in chains]
    F_hmc = torch.cat(F_hmc_ch)
    probe = [10, 20, 30]
    rhat_f = [split_rhat(np.stack([fc[:, i].numpy() for fc in F_hmc_ch])) for i in probe]
    ess_f = [ess_bulk(np.stack([fc[:, i].numpy() for fc in F_hmc_ch])) for i in probe]
    rhat_U = split_rhat(np.stack([ch["U"] for ch in chains]))
    ref_mean, ref_sd, ref_cov = F_hmc.mean(0), F_hmc.std(0), covariance(F_hmc)

    # weight-space geometry of HMC draws vs Laplace draws
    s0 = float(torch.linalg.svdvals(j_star)[0])
    rank = int(torch.linalg.matrix_rank(j_star, tol=s0 * 1e-8))
    _, _, Vh = torch.linalg.svd(j_star, full_matrices=False)
    Vr = Vh[:rank]
    P_row = Vr.T @ Vr
    P_null = torch.eye(n) - P_row
    D_hmc = thetas_hmc - theta_star

    # ---- Laplace variants ----------------------------------------------
    S = cfg["n_lap"]
    g2 = torch.Generator().manual_seed(77 + noise_seed)
    delta = torch.randn(S, n, generator=g2) @ L.T
    F_lap = torch.stack([f_at(flat, theta_star + d) for d in delta])
    F_rs = torch.stack([f_at(flat, theta_star + P_row @ d) for d in delta])
    lla_cov = j_u @ Sigma @ j_u.T
    F_lla = f_star.unsqueeze(0) + delta @ j_u.T

    H_ex = exact_hessian(flat, residual_fn, theta_star, sp)
    ev = torch.linalg.eigvalsh(H_ex)
    hess_neg = int((ev <= 0).sum())
    ev_c, U_c = torch.linalg.eigh(H_ex)
    H_pd = (U_c * ev_c.clamp_min(1.0 / sp ** 2 * 1e-3)) @ U_c.T
    Sigma_h = torch.linalg.inv(0.5 * (H_pd + H_pd.T))
    Sigma_h = 0.5 * (Sigma_h + Sigma_h.T)
    Lh = cholesky_safe(Sigma_h)
    delta_h = torch.randn(S, n, generator=g2) @ Lh.T
    F_hnl = torch.stack([f_at(flat, theta_star + d) for d in delta_h])
    F_hlla = f_star.unsqueeze(0) + delta_h @ j_u.T

    t2 = time.time()
    n_mc = cfg["n_mc"]
    mc_thetas, mc_resid = [], []
    for d in delta[:n_mc]:
        th, rr = mc_retract(flat, residual_fn, theta_star, r_star, j_star, d)
        mc_thetas.append(th)
        mc_resid.append(rr)
    F_mc = torch.stack([f_at(flat, th) for th in mc_thetas])
    mc_s = time.time() - t2

    ref = dict(ref_mean=ref_mean, ref_sd=ref_sd, ref_cov=ref_cov)
    methods = {
        "hmc": summarise(F_hmc, truth),
        "lla": summarise(F_lla, truth, **ref),
        "laplace": summarise(F_lap, truth, **ref),
        "hess_lla": summarise(F_hlla, truth, **ref),
        "hess_nl": summarise(F_hnl, truth, **ref),
        "rs": summarise(F_rs, truth, **ref),
        "mc": summarise(F_mc, truth, **ref),
    }
    methods["lla"]["cov_err_vs_hmc_exact"] = rel_frob(lla_cov, ref_cov)
    methods["hmc"].update(ppc(flat, residual_fn, thetas_hmc[:: max(1, len(thetas_hmc) // 200)]))
    methods["laplace"].update(ppc(flat, residual_fn, theta_star + delta[:200]))
    methods["rs"].update(ppc(flat, residual_fn, theta_star + delta[:200] @ P_row))
    methods["hess_nl"].update(ppc(flat, residual_fn, theta_star + delta_h[:200]))
    methods["mc"].update(ppc(flat, residual_fn, mc_thetas))
    lin_r = r_star.unsqueeze(0) + delta[:200] @ j_star.T
    methods["lla"]["ppc_mean"] = float(((lin_r ** 2).sum(1) / lin_r.shape[1]).mean())

    return {
        "setting": setting,
        "seed": seed,
        "noise_seed": noise_seed,
        "n_params": n,
        "n_rows": int(r_star.numel()),
        "rank_1e8": rank,
        "map_fit_max_err": float(np.abs(f_star.numpy() - truth).max()),
        "signal_rms": float(np.sqrt(np.mean(truth ** 2))),
        "train_s": round(train_s, 1),
        "hmc_s": round(hmc_s, 1),
        "mc_s": round(mc_s, 1),
        "hmc": {
            "accept": [ch["accept"] for ch in chains],
            "eps": [ch["eps"] for ch in chains],
            "n_leap": [ch["n_leap"] for ch in chains],
            "divergences": [ch["divergences"] for ch in chains],
            "n_grad": int(sum(ch["n_grad"] for ch in chains)),
            "n_draws": int(F_hmc.shape[0]),
            "rhat_f": rhat_f,
            "ess_f": ess_f,
            "rhat_U": rhat_U,
            "null_norm_mean": float(torch.linalg.norm(D_hmc @ P_null, dim=1).mean()),
            "row_norm_mean": float(torch.linalg.norm(D_hmc @ P_row, dim=1).mean()),
            "lap_null_norm_mean": float(torch.linalg.norm(delta @ P_null, dim=1).mean()),
            "lap_row_norm_mean": float(torch.linalg.norm(delta @ P_row, dim=1).mean()),
            "theta_norm_mean": float(torch.linalg.norm(thetas_hmc, dim=1).mean()),
            "theta_star_norm": float(torch.linalg.norm(theta_star)),
        },
        "hessian": {
            "n_negative_eigs": hess_neg,
            "min_eig": float(ev[0]),
            "rel_diff_vs_ggn": float(torch.linalg.norm(H_ex - H_ggn) / torch.linalg.norm(H_ggn)),
        },
        "mc_resid_chi2_mean": float(np.mean(mc_resid)),
        "methods": methods,
    }


def bench():
    torch.set_default_dtype(torch.float64)
    p, rf = make_problem("poisson", 0, 0, 120)
    model = train_map(rf, 0.2, 0, steps=300, lbfgs_iters=50)
    th = parameters_to_vector(model.parameters()).detach().clone()
    flat = FlatModel(model)
    L = torch.eye(th.numel()) * 0.01
    Ug = make_potential(flat, rf, th, L, 0.2)
    w = torch.zeros(th.numel())
    t = time.time()
    for _ in range(50):
        Ug(w)
    print(f"grad eval: {(time.time() - t) / 50 * 1e3:.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+",
                    default=["poisson", "illposed", "underdet", "burgers"])
    ap.add_argument("--datasets", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--n-int", type=int, default=120)
    ap.add_argument("--widths", type=int, nargs="+", default=[16, 16])
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--warm", type=int, default=400)
    ap.add_argument("--samp", type=int, default=800)
    ap.add_argument("--thin", type=int, default=4)
    ap.add_argument("--traj", type=float, default=1.5)
    ap.add_argument("--n-lap", type=int, default=400)
    ap.add_argument("--n-mc", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out", default="q13_hmc_reference.json")
    a = ap.parse_args()
    if a.bench:
        bench()
        return

    cfgs = [dict(setting=s, seed=a.seed, noise_seed=k, n_int=a.n_int, widths=a.widths,
                 chains=a.chains, warm=a.warm, samp=a.samp, thin=a.thin, traj=a.traj,
                 n_lap=a.n_lap, n_mc=a.n_mc)
            for s in a.settings for k in range(a.datasets)]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_job, cfgs):
            rows.append(r)
            h = r["hmc"]
            print(f"[{r['setting']:8s} ds={r['noise_seed']}] acc={np.mean(h['accept']):.2f} "
                  f"eps={np.mean(h['eps']):.3f} L={int(np.mean(h['n_leap']))} "
                  f"div={sum(h['divergences'])} rhat_f={max(h['rhat_f']):.3f} "
                  f"ess={min(h['ess_f']):.0f} ({r['hmc_s']:.0f}s)", flush=True)
            for m, s in r["methods"].items():
                extra = ""
                if "sd_ratio_vs_hmc" in s:
                    extra = (f" sd/hmc={s['sd_ratio_vs_hmc']:8.3f} shift={s['mean_shift_vs_hmc']:6.2f}"
                             f" covErr={s['cov_err_vs_hmc']:8.3f}")
                print(f"     {m:9s} sd={s['mean_sd']:.2e} cov95={s['cov95']:.2f} "
                      f"ppc={s.get('ppc_mean', float('nan')):10.2f}{extra}", flush=True)

    summary = {}
    for s in a.settings:
        sub = [r for r in rows if r["setting"] == s]
        summary[s] = {}
        for m in sub[0]["methods"]:
            keys = sub[0]["methods"][m].keys()
            summary[s][m] = {k: float(np.mean([r["methods"][m][k] for r in sub])) for k in keys}
        summary[s]["hmc_diag"] = {
            "max_rhat_f": float(max(max(r["hmc"]["rhat_f"]) for r in sub)),
            "max_rhat_U": float(max(r["hmc"]["rhat_U"] for r in sub)),
            "min_ess_f": float(min(min(r["hmc"]["ess_f"]) for r in sub)),
            "total_divergences": int(sum(sum(r["hmc"]["divergences"]) for r in sub)),
            "mean_accept": float(np.mean([np.mean(r["hmc"]["accept"]) for r in sub])),
            "null_norm_hmc": float(np.mean([r["hmc"]["null_norm_mean"] for r in sub])),
            "null_norm_lap": float(np.mean([r["hmc"]["lap_null_norm_mean"] for r in sub])),
            "row_norm_hmc": float(np.mean([r["hmc"]["row_norm_mean"] for r in sub])),
            "row_norm_lap": float(np.mean([r["hmc"]["lap_row_norm_mean"] for r in sub])),
        }
        summary[s]["hessian"] = {
            "max_negative_eigs": int(max(r["hessian"]["n_negative_eigs"] for r in sub)),
            "mean_rel_diff_vs_ggn": float(np.mean([r["hessian"]["rel_diff_vs_ggn"] for r in sub])),
        }
    out = {"config": vars(a), "runtime_s": round(time.time() - t0, 1),
           "summary": summary, "rows": rows}
    (OUT / a.out).write_text(json.dumps(out, indent=2))
    print(f"saved -> {OUT / a.out} ({out['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
