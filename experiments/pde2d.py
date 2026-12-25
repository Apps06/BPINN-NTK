"""2D Poisson problem for Q11.

    -Laplacian u(x,y) = sqrt(2) sin(k pi x) sin(k pi y),   u = 0 on the boundary

whose exact solution is

    u(x,y) = sqrt(2) sin(k pi x) sin(k pi y) / (2 (k pi)^2).

The source has unit RMS on the unit square, so `fit / signal` is comparable
to the 1D Q7 study.  Everything else (tanh MLP, isotropic Gaussian prior,
GGN Laplace posterior) is the same machinery as the 1D experiments.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import Fit, MLP, jacobian, laplace_sigma  # noqa: E402

torch.set_default_dtype(torch.float64)


def exact_2d(x: np.ndarray, mode: int) -> np.ndarray:
    k = mode * math.pi
    return (math.sqrt(2.0) * np.sin(k * x[:, 0]) * np.sin(k * x[:, 1])
            / (2.0 * k * k))


@dataclass
class Problem2D:
    n_int: int = 20          # interior grid is n_int x n_int
    n_bc: int = 40           # points per edge
    sigma_pde: float = 0.05
    sigma_bc: float = 0.005
    sigma_prior: float = 0.2
    seed: int = 0
    mode: int = 1

    x_int: torch.Tensor = field(init=False)
    x_bc: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        h = torch.linspace(1.0 / (self.n_int + 1), self.n_int / (self.n_int + 1),
                           self.n_int)
        yy, xx = torch.meshgrid(h, h, indexing="ij")
        self.x_int = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

        t = torch.linspace(0.0, 1.0, self.n_bc)
        zeros, ones = torch.zeros_like(t), torch.ones_like(t)
        edges = [
            torch.stack([t, zeros], dim=1),
            torch.stack([t, ones], dim=1),
            torch.stack([zeros, t], dim=1),
            torch.stack([ones, t], dim=1),
        ]
        self.x_bc = torch.cat(edges, dim=0)

    def source(self, x: torch.Tensor) -> torch.Tensor:
        k = self.mode * math.pi
        return math.sqrt(2.0) * torch.sin(k * x[:, 0]) * torch.sin(k * x[:, 1])

    def exact(self, x: np.ndarray) -> np.ndarray:
        return exact_2d(x, self.mode)


def test_grid(n: int = 21) -> torch.Tensor:
    h = torch.linspace(0.0, 1.0, n)
    yy, xx = torch.meshgrid(h, h, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


def weighted_residual_2d(model: torch.nn.Module, p: Problem2D) -> torch.Tensor:
    x = p.x_int.clone().detach().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    # Differentiate each component separately and take the matching diagonal.
    # Summing both components first would add the mixed derivative twice.
    lap = torch.zeros_like(u.reshape(-1))
    for c in range(x.shape[1]):
        d2 = torch.autograd.grad(
            du[:, c].sum(), x, create_graph=True)[0][:, c]
        lap = lap + d2

    parts = [
        (-lap - p.source(x)).reshape(-1) / p.sigma_pde,
        model(p.x_bc).reshape(-1) / p.sigma_bc,
    ]
    return torch.cat(parts)


def train_pinn_2d(
    p: Problem2D,
    widths: tuple[int, ...] = (16, 16),
    steps: int = 3000,
    lr: float = 3e-3,
    model: torch.nn.Module | None = None,
    optimizer: str = "adam",
    lbfgs_iters: int = 800,
    adam_warmup: int = 0,
) -> Fit:
    torch.manual_seed(p.seed)
    if model is None:
        model = MLP(widths, in_dim=p.x_int.shape[1])
    params = list(model.parameters())
    n_params = sum(q.numel() for q in params)

    loss_val = float("nan")

    def loss_fn() -> torch.Tensor:
        r = weighted_residual_2d(model, p)
        return 0.5 * (r * r).sum() + 0.5 * sum(
            (q * q).sum() for q in params
        ) / p.sigma_prior**2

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
            params, lr=1.0, max_iter=n_iters, history_size=50,
            tolerance_grad=1e-12, tolerance_change=1e-14,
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
    elif optimizer == "adam+lbfgs":
        run_adam(max(1, adam_warmup) if adam_warmup else steps)
        run_lbfgs(lbfgs_iters)
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}")

    r = weighted_residual_2d(model, p)
    j_res = jacobian(lambda: weighted_residual_2d(model, p), params, r.numel())
    sigma = laplace_sigma(j_res, p.sigma_prior)

    with torch.no_grad():
        xg = test_grid(31)
        pred = model(xg).reshape(-1).numpy()
        truth = p.exact(xg.numpy())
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
