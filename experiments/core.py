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
    def __init__(self, widths: tuple[int, ...] = (16, 16)):
        super().__init__()
        layers: list[torch.nn.Module] = []
        d = 1
        for w in widths:
            layers += [torch.nn.Linear(d, w), torch.nn.Tanh()]
            d = w
        layers += [torch.nn.Linear(d, 1)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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
) -> Fit:
    torch.manual_seed(p.seed)
    if model is None:
        model = MLP(widths)
    params = list(model.parameters())
    n_params = sum(q.numel() for q in params)

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    loss_val = float("nan")
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        r = weighted_residual(model, p)
        loss = 0.5 * (r * r).sum() + 0.5 * sum(
            (q * q).sum() for q in params
        ) / p.sigma_prior**2
        loss.backward()
        opt.step()
        sched.step()
        loss_val = float(loss.detach())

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
