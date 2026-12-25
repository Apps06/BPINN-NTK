"""Core utilities for the BigPINN tangent-process study.

Model problem (1D Poisson, Dirichlet BC):

    -u''(x) = f(x),  x in (0, 1),   u(0) = u(1) = 0

with f = 1 and exact solution u(x) = x(1 - x) / 2.

A tanh MLP is trained on a weighted least-squares objective

    L(theta) = 1/2 || W^{1/2} R(theta) ||^2 + 1/(2 sigma_prior^2) ||theta||^2

where R stacks the PDE residual, the boundary residual and (optionally)
noisy point observations of u.  The Gauss-Newton (generalised Gauss-Newton,
GGN) approximation to the Hessian at the MAP is

    H = J_R^T J_R + I / sigma_prior^2,     Sigma = H^{-1}.

Everything here is float64 CPU so that the linear-algebra checks are
meaningful down to ~1e-10.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.func import functional_call, jvp
from torch.nn.utils import parameters_to_vector, vector_to_parameters

torch.set_default_dtype(torch.float64)


# --------------------------------------------------------------------------
# Problem definition
# --------------------------------------------------------------------------


def exact_u(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 - x)


def source_term(x: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(x)


def sine_u(x, k: int):
    """Unit-source-RMS sine solution: -u'' has RMS 1, u(0)=u(1)=0."""
    return np.sqrt(2.0) * np.sin(k * np.pi * x) / (k * np.pi) ** 2


def sine_source(x, k: int):
    return np.sqrt(2.0) * np.sin(k * np.pi * x)


@dataclass
class Problem:
    n_int: int = 300
    n_obs: int = 0
    sigma_pde: float = 0.05
    sigma_bc: float = 0.005
    sigma_y: float = 0.01
    sigma_prior: float = 0.2
    seed: int = 0
    noise_seed: int = 0
    solution: str = "quadratic"
    mode: int = 1

    x_int: torch.Tensor = field(init=False)
    x_bc: torch.Tensor = field(init=False)
    x_obs: torch.Tensor = field(init=False)
    y_obs: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.x_int = torch.linspace(
            1.0 / (self.n_int + 1), self.n_int / (self.n_int + 1), self.n_int
        ).reshape(-1, 1)
        self.x_bc = torch.tensor([[0.0], [1.0]])
        if self.n_obs > 0:
            self.x_obs = torch.linspace(0.05, 0.95, self.n_obs).reshape(-1, 1)
            rng = np.random.default_rng(self.noise_seed)
            clean = self.exact(self.x_obs.numpy().ravel())
            noisy = clean + self.sigma_y * rng.standard_normal(clean.shape)
            self.y_obs = torch.tensor(noisy).reshape(-1, 1)
        else:
            self.x_obs = torch.zeros(0, 1)
            self.y_obs = torch.zeros(0, 1)

    def exact(self, x: np.ndarray) -> np.ndarray:
        if self.solution == "sine":
            return sine_u(x, self.mode)
        return exact_u(x)

    def source(self, x: torch.Tensor) -> torch.Tensor:
        if self.solution == "sine":
            return math.sqrt(2.0) * torch.sin(self.mode * math.pi * x)
        return source_term(x)


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------


class MLP(torch.nn.Module):
    def __init__(self, widths: tuple[int, ...] = (16, 16), in_dim: int = 1):
        super().__init__()
        layers: list[torch.nn.Module] = []
        d = in_dim
        for w in widths:
            layers += [torch.nn.Linear(d, w), torch.nn.Tanh()]
            d = w
        layers += [torch.nn.Linear(d, 1)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourierMLP(torch.nn.Module):
    """Tanh MLP on fixed random Fourier features of the input.

    gamma(x) = [sin(2 pi B x), cos(2 pi B x)],  B ~ N(0, scale^2).

    The feature matrix B is a fixed buffer, not a trained parameter, so the
    only Bayesian parameters are the MLP weights.  This isolates the effect of
    the input representation from the effect of the prior over weights.
    """

    def __init__(
        self,
        widths: tuple[int, ...] = (16, 16),
        n_features: int = 16,
        scale: float = 1.0,
        feature_seed: int = 0,
    ):
        super().__init__()
        if n_features % 2:
            raise ValueError("n_features must be even")
        g = torch.Generator().manual_seed(feature_seed)
        half = n_features // 2
        self.register_buffer("B", torch.randn(1, half, generator=g) * scale)

        layers: list[torch.nn.Module] = []
        d = n_features
        for w in widths:
            layers += [torch.nn.Linear(d, w), torch.nn.Tanh()]
            d = w
        layers += [torch.nn.Linear(d, 1)]
        self.net = torch.nn.Sequential(*layers)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        z = 2.0 * math.pi * (x @ self.B)
        return torch.cat([torch.sin(z), torch.cos(z)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.features(x))


# --------------------------------------------------------------------------
# Residuals and Jacobians
# --------------------------------------------------------------------------


def weighted_residual(model: MLP, p: Problem) -> torch.Tensor:
    """Weighted residual vector, shaped (R,).  PDE | BC | data."""
    parts: list[torch.Tensor] = []

    x = p.x_int.clone().detach().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
    parts.append((-d2u - p.source(x)).reshape(-1) / p.sigma_pde)
    parts.append(model(p.x_bc).reshape(-1) / p.sigma_bc)

    if p.n_obs > 0:
        parts.append((model(p.x_obs).reshape(-1) - p.y_obs.reshape(-1)) / p.sigma_y)

    return torch.cat(parts)


def jacobian(fn, params: list[torch.Tensor], n_rows: int) -> torch.Tensor:
    """Dense Jacobian of fn(params) (a length-n_rows vector) wrt params."""
    out = fn()
    rows = []
    for i in range(n_rows):
        grads = torch.autograd.grad(
            out[i], params, retain_graph=True, create_graph=False, allow_unused=True
        )
        rows.append(
            torch.cat(
                [
                    (g if g is not None else torch.zeros_like(q)).reshape(-1)
                    for g, q in zip(grads, params)
                ]
            ).detach()
        )
    return torch.stack(rows, dim=0)


def output_jacobian(model: MLP, x: torch.Tensor) -> torch.Tensor:
    """Jacobian of the scalar field u(x) wrt parameters, shape (len(x), P)."""
    params = list(model.parameters())
    net_out = model(x).reshape(-1)
    rows = []
    for i in range(net_out.numel()):
        grads = torch.autograd.grad(
            net_out[i], params, retain_graph=True, create_graph=False
        )
        rows.append(torch.cat([g.reshape(-1) for g in grads]).detach())
    return torch.stack(rows, dim=0)


def laplace_sigma(j_res: torch.Tensor, sigma_prior: float) -> torch.Tensor:
    n = j_res.shape[1]
    H = j_res.T @ j_res + torch.eye(n, dtype=j_res.dtype) / sigma_prior**2
    H = 0.5 * (H + H.T)
    sigma = torch.linalg.inv(H)
    return 0.5 * (sigma + sigma.T)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


@dataclass
class Fit:
    model: MLP
    theta: torch.Tensor
    sigma: torch.Tensor
    j_res: torch.Tensor
    train_loss: float
    max_err: float
    rmse: float
    n_params: int


def train_pinn(
    p: Problem,
    widths: tuple[int, ...] = (16, 16),
    steps: int = 6000,
    lr: float = 3e-3,
    model: MLP | None = None,
    optimizer: str = "adam",
    lbfgs_iters: int = 1000,
    adam_warmup: int = 0,
) -> Fit:
    torch.manual_seed(p.seed)
    if model is None:
        model = MLP(widths)
    params = list(model.parameters())
    n_params = sum(q.numel() for q in params)

    loss_val = float("nan")

    def loss_fn() -> torch.Tensor:
        r = weighted_residual(model, p)
        return 0.5 * (r * r).sum() + 0.5 * sum(
            (q * q).sum() for q in params
        ) / p.sigma_prior**2

    if optimizer not in ("adam", "lbfgs", "adam+lbfgs"):
        raise ValueError(f"unknown optimizer {optimizer!r}")

    def run_adam(n_steps: int) -> None:
        nonlocal loss_val
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=n_steps, eta_min=lr * 0.05
        )
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss.backward()
            opt.step()
            sched.step()
            loss_val = float(loss.detach())

    def run_lbfgs(n_iters: int) -> None:
        nonlocal loss_val
        opt = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=n_iters,
            history_size=50,
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            nonlocal loss_val
            opt.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss.backward()
            loss_val = float(loss.detach())
            return loss

        opt.step(closure)

    if optimizer == "adam":
        run_adam(steps)
    elif optimizer == "lbfgs":
        run_lbfgs(lbfgs_iters)
    else:
        run_adam(max(1, adam_warmup) if adam_warmup else steps)
        run_lbfgs(lbfgs_iters)

    r = weighted_residual(model, p)
    j_res = jacobian(lambda: weighted_residual(model, p), params, r.numel())
    sigma = laplace_sigma(j_res, p.sigma_prior)

    with torch.no_grad():
        xg = torch.linspace(0.0, 1.0, 201).reshape(-1, 1)
        pred = model(xg).reshape(-1).numpy()
        truth = p.exact(xg.numpy().ravel())
        max_err = float(np.abs(pred - truth).max())
        rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))

    return Fit(
        model=model,
        theta=parameters_to_vector(params).detach().clone(),
        sigma=sigma,
        j_res=j_res,
        train_loss=loss_val,
        max_err=max_err,
        rmse=rmse,
        n_params=n_params,
    )


# --------------------------------------------------------------------------
# Push-forward diagnostics
# --------------------------------------------------------------------------


def cholesky_safe(sigma: torch.Tensor) -> torch.Tensor:
    n = sigma.shape[0]
    jitter = 1e-12 * float(torch.diag(sigma).mean())
    return torch.linalg.cholesky(sigma + jitter * torch.eye(n, dtype=sigma.dtype))


@torch.no_grad()
def nonlinear_samples(
    fit: Fit,
    x: torch.Tensor,
    alpha: float = 1.0,
    n_samples: int = 1000,
    seed: int = 0,
) -> torch.Tensor:
    """Draw theta ~ N(theta*, alpha * Sigma) and evaluate the *nonlinear* net."""
    params = list(fit.model.parameters())
    n = fit.theta.numel()
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(n_samples, n, generator=gen)
    delta = (z @ L.T) * math.sqrt(alpha)

    out = torch.empty(n_samples, x.shape[0])
    for i in range(n_samples):
        vector_to_parameters(fit.theta + delta[i], params)
        out[i] = fit.model(x).reshape(-1)
    vector_to_parameters(fit.theta, params)
    return out


def linearized_samples(
    fit: Fit,
    j_test: torch.Tensor,
    alpha: float = 1.0,
    n_samples: int = 1000,
    seed: int = 0,
) -> torch.Tensor:
    """Exact samples from the first-order Gaussian push-forward."""
    n = fit.theta.numel()
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed + 10_000)
    z = torch.randn(n_samples, n, generator=gen)
    delta = (z @ L.T) * math.sqrt(alpha)
    return delta @ j_test.T


def covariance(samples: torch.Tensor) -> torch.Tensor:
    """Unbiased sample covariance (S, D) -> (D, D)."""
    s = samples - samples.mean(dim=0, keepdim=True)
    return (s.T @ s) / (samples.shape[0] - 1)


def rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))


def nonlinearity_index(
    fit: Fit,
    x: torch.Tensor,
    alpha: float = 1.0,
    n_samples: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Scale-free test of the first-order push-forward.

    For delta ~ N(0, alpha Sigma) define
        e_nl  = || f(theta*+delta) - f(theta*) - J delta ||_2
        e_lin = || J delta ||_2
    and report mean(e_nl) / mean(e_lin).  Values << 1 mean the linearised
    (tangent-process) model is an adequate description of the push-forward.
    """
    j_test = output_jacobian(fit.model, x)
    params = list(fit.model.parameters())
    n = fit.theta.numel()
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(n_samples, n, generator=gen)
    delta = (z @ L.T) * math.sqrt(alpha)
    lin = delta @ j_test.T

    with torch.no_grad():
        base = fit.model(x).reshape(-1)
        nl = torch.empty(n_samples, x.shape[0])
        for i in range(n_samples):
            vector_to_parameters(fit.theta + delta[i], params)
            nl[i] = fit.model(x).reshape(-1)
        vector_to_parameters(fit.theta, params)

    residual = nl - base - lin
    e_nl = torch.linalg.norm(residual, dim=1).mean()
    e_lin = torch.linalg.norm(lin, dim=1).mean()
    return {
        "tau": float(e_nl / e_lin),
        "mean_e_nl": float(e_nl),
        "mean_e_lin": float(e_lin),
    }


# --------------------------------------------------------------------------
# Architecture-agnostic push-forward utilities
# --------------------------------------------------------------------------
#
# `functional_call` lets us evaluate the same module at a flat parameter
# vector.  This is what the Fourier-feature and 2D experiments need: their
# forward maps are not covered by the hand-unrolled `forward_flat` in
# second_order.py, but they are ordinary torch modules.


def theta_to_params(theta: torch.Tensor, model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Unflatten a parameter vector into the dict `functional_call` expects."""
    out: dict[str, torch.Tensor] = {}
    i = 0
    for name, q in model.named_parameters():
        n = q.numel()
        out[name] = theta[i : i + n].reshape(q.shape)
        i += n
    if i != theta.numel():
        raise ValueError(f"theta has {theta.numel()} entries, model has {i}")
    return out


def functional_eval(theta: torch.Tensor, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Evaluate `model` at flat parameters `theta`, without mutating it."""
    return functional_call(model, theta_to_params(theta, model), (x,))


def quadratic_form_flat(
    theta: torch.Tensor,
    model: torch.nn.Module,
    x: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """q_i = delta^T H_i delta for every output i, at flat parameters theta."""

    def f(t: torch.Tensor) -> torch.Tensor:
        return functional_eval(t, model, x).reshape(-1)

    def g(t: torch.Tensor) -> torch.Tensor:
        return jvp(f, (t,), (delta,))[1]

    return jvp(g, (theta,), (delta,))[1]


def spectrum_stats(j: torch.Tensor, lead: int = 15) -> dict:
    """Tolerance-aware summary of a Jacobian's singular-value spectrum."""
    s = torch.linalg.svdvals(j)
    s0 = float(s[0])
    sn = (s / s[0]).numpy()
    ranks = {str(tol): int((sn > tol).sum())
             for tol in (1e-4, 1e-6, 1e-8, 1e-10)}
    pr = float((sn.sum() ** 2) / (sn ** 2).sum())
    m = min(lead, len(sn))
    decay = float(np.exp(np.polyfit(np.arange(m), np.log(sn[:m]), 1)[0]))
    return {
        "shape": list(j.shape),
        "s0": s0,
        "ranks": ranks,
        "rank_1e8": ranks[str(1e-8)],
        "participation_ratio": pr,
        "decay_per_index": decay,
        "spectrum_top22": [float(v) for v in sn[:22]],
    }


def pushforward_stats(
    fit: Fit,
    x: torch.Tensor,
    alpha: float = 1.0,
    n_samples: int = 300,
    seed: int = 0,
    with_second_order: bool = True,
) -> dict:
    """Covariance error and scale of 1st/2nd-order push-forwards vs exact.

    Works for any `torch.nn.Module` and is the generic replacement for the
    MLP-specific machinery in second_order.py.
    """
    model = fit.model
    theta = fit.theta
    j_test = output_jacobian(model, x)
    f_star = functional_eval(theta, model, x).reshape(-1).detach()

    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(n_samples, theta.numel(), generator=gen)
    deltas = (z @ L.T) * math.sqrt(alpha)

    jd = deltas @ j_test.T
    f1 = f_star.unsqueeze(0) + jd
    f_ex = torch.empty(n_samples, x.shape[0])
    for i in range(n_samples):
        f_ex[i] = functional_eval(theta + deltas[i], model, x).reshape(-1).detach()

    c_ex, c1 = covariance(f_ex), covariance(f1)
    out = {
        "alpha": alpha,
        "n_samples": n_samples,
        "tau_1st": float(torch.linalg.norm(f_ex - f1, dim=1).mean()
                        / torch.linalg.norm(jd, dim=1).mean()),
        "cov_err_1st": rel_frob(c1, c_ex),
        "lin_sd": float(torch.sqrt(torch.diag(c1)).mean()),
        "exact_sd": float(torch.sqrt(torch.diag(c_ex)).mean()),
    }
    if with_second_order:
        q = torch.stack([
            quadratic_form_flat(theta, model, x, deltas[i])
            for i in range(n_samples)
        ])
        f2 = f_star.unsqueeze(0) + jd + 0.5 * q
        c2 = covariance(f2)
        e2 = float(torch.linalg.norm(f_ex - f2, dim=1).mean())
        out.update({
            "tau_2nd": e2 / float(torch.linalg.norm(jd, dim=1).mean()),
            "cov_err_2nd": rel_frob(c2, c_ex),
            "sd2": float(torch.sqrt(torch.diag(c2)).mean()),
        })
    return out


def nullspace_split(
    fit: Fit,
    x: torch.Tensor,
    alpha: float = 1.0,
    n_samples: int = 200,
    seed: int = 0,
    tol: float = 1e-8,
) -> dict:
    """Share of nonlinear function change contributed by null(J_res).

    Projects posterior draws onto row(J_res) and null(J_res), then evaluates
    the *exact* network at both projected draws.  Also reports the first-order
    response in the null space, which must vanish for a linearised PDE.
    """
    jr = fit.j_res
    s0 = float(torch.linalg.svdvals(jr)[0])
    rank = int(torch.linalg.matrix_rank(jr, tol=s0 * tol))
    _, _, Vh = torch.linalg.svd(jr, full_matrices=False)
    Vr = Vh[:rank]
    n = fit.theta.numel()
    d_par = Vr.T @ Vr          # projector onto row space
    d_perp = torch.eye(n) - d_par

    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed)
    delta = (torch.randn(n_samples, n, generator=gen) @ L.T) * math.sqrt(alpha)

    j_test = output_jacobian(fit.model, x)
    f0 = functional_eval(fit.theta, fit.model, x).reshape(-1).detach()

    def change(dd: torch.Tensor) -> float:
        tot = 0.0
        for i in range(dd.shape[0]):
            fi = functional_eval(fit.theta + dd[i], fit.model, x).reshape(-1)
            tot += float(torch.linalg.norm(fi - f0))
        return tot / dd.shape[0]

    par = change(delta @ d_par)
    perp = change(delta @ d_perp)
    return {
        "rank_1e8": rank,
        "null_dim": n - rank,
        "func_change_rowspace": par,
        "func_change_nullspace": perp,
        "null_share": perp**2 / (par**2 + perp**2),
        "linear_nullspace": float(torch.linalg.norm((delta @ d_perp) @ j_test.T, dim=1).mean()),
        "linear_rowspace": float(torch.linalg.norm((delta @ d_par) @ j_test.T, dim=1).mean()),
    }


def ppc_stats(
    fit: Fit,
    residual_fn,
    alpha: float = 1.0,
    n_samples: int = 200,
    seed: int = 0,
) -> dict:
    """Posterior predictive check on an arbitrary weighted residual."""
    model = fit.model
    theta = fit.theta
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed)
    delta = (torch.randn(n_samples, theta.numel(), generator=gen) @ L.T) * math.sqrt(alpha)

    vals = []
    for i in range(n_samples):
        vector_to_parameters(theta + delta[i], list(model.parameters()))
        r = residual_fn(model).detach()
        vals.append(float((r * r).sum()) / r.numel())
    vector_to_parameters(theta, list(model.parameters()))

    r0 = residual_fn(model).detach()
    arr = np.asarray(vals)
    return {
        "alpha": alpha,
        "map_chi2_per_dof": float((r0 * r0).sum()) / r0.numel(),
        "mean_chi2_per_dof": float(arr.mean()),
        "median_chi2_per_dof": float(np.median(arr)),
        "frac_above_10": float(np.mean(arr > 10.0)),
    }


def kappa_from_sweep(
    fit: Fit,
    x: torch.Tensor,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0),
    n_samples: int = 400,
    seed: int = 0,
) -> dict:
    """Fit tau(alpha) = kappa * alpha^slope and report the validity radius."""
    taus = []
    for a in alphas:
        taus.append(nonlinearity_index(
            fit, x, alpha=a, n_samples=n_samples, seed=seed)["tau"])
    la, lt = np.log(np.asarray(alphas)), np.log(np.asarray(taus))
    slope, intercept = np.polyfit(la, lt, 1)
    kappa = float(np.exp(intercept))
    return {
        "alphas": list(alphas),
        "taus": [float(t) for t in taus],
        "slope": float(slope),
        "kappa": kappa,
        "alpha_star": 1.0 / kappa**2,
        "tau_at_1": float(taus[-1]) if alphas[-1] == 1.0 else None,
    }
