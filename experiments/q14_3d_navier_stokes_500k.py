"""Q14: 500k-Parameter 3D Incompressible Navier-Stokes PINN & Scalable Laplace.

Closes the scale and PDE-dimensionality gap by testing the curved-manifold /
null-space mechanism on 3D steady incompressible Navier-Stokes (ABC Beltrami
vortex flow) on [0, 1]^3:

    (u . grad) u + grad p - nu * Laplacian u = f(x, y, z),
    div u = 0,

with nu = 0.05 (Re ~ 20; 3D nonlinear inertial advection |(u.grad)u| ~ pi is
~6.4x stronger than viscous diffusion |-nu * Laplacian u| ~ nu * pi^2), 4
coupled output fields (u, v, w, p), and 4-hidden-layer tanh MLPs under fan-in
(Neal / NNGP) Gaussian weight priors sigma_l = sigma_0 / sqrt(fan_in_l) across
three orders of magnitude in parameter count:

    W =  32  ->    3,428 parameters
    W = 128  ->   50,564 parameters
    W = 256  ->  199,428 parameters
    W = 410  ->  508,814 parameters (> 500k)

Using the exact dual-space (Woodbury / Matheron) identity on the prior-whitened
residual Jacobian, we compute the *exact* full-network GGN Laplace posterior at
P = 508,814 without approximations (verified against dense inversion to <1e-11
at small P), and compare it head-to-head at 508k parameters against scalable
structured approximations used in practice:
    - exact_lla     exact full-network Linearised Laplace (J_out Sigma J_out^T)
    - exact_ggn_nl  exact full-network GGN Laplace nonlinear weight sampling
    - rs_laplace    post-hoc row-space subspace Laplace (zero fit cost)
    - kfac_lla      Kronecker-factored (KFAC) GGN, linearised
    - kfac_nl       Kronecker-factored (KFAC) GGN, nonlinear weight sampling
    - diag_lla      Diagonal GGN, linearised
    - diag_nl       Diagonal GGN, nonlinear weight sampling
    - last_layer    Last-layer Laplace (final Linear(W, 4) only)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jacrev, jvp, vmap
from torch.nn.utils import parameters_to_vector

torch.set_default_dtype(torch.float64)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


# --------------------------------------------------------------------------
# 3D Incompressible Navier-Stokes (ABC Vortex Flow)
# --------------------------------------------------------------------------


@dataclass
class NavierStokes3D:
    nu: float = 0.05
    n_int: int = 210       # 210 x 4 = 840 PDE residual rows
    n_bc: int = 90         #  90 x 4 = 360 boundary residual rows (1,200 total)
    sigma_pde: float = 0.05
    sigma_bc: float = 0.01
    sigma_0: float = 1.0   # standard unit NNGP fan-in prior: sigma_l = 1 / sqrt(fan_in)
    seed: int = 3

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed + 100)
        # quasi-uniform Sobol/stratified interior points in (0, 1)^3
        sobol = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=self.seed)
        self.x_int = 0.02 + 0.96 * sobol.draw(self.n_int).to(torch.float64)

        # balanced points across the 6 faces of [0, 1]^3
        per_face = max(1, self.n_bc // 6)
        faces = []
        for axis in range(3):
            for val in (0.0, 1.0):
                pts = rng.uniform(0.0, 1.0, size=(per_face, 3))
                pts[:, axis] = val
                faces.append(pts)
        self.x_bc = torch.tensor(np.vstack(faces), dtype=torch.float64)

        # 3D evaluation grid: 5x5x5 = 125 points x 4 fields = 500 outputs
        g = torch.linspace(0.1, 0.9, 5, dtype=torch.float64)
        gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
        self.x_test = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=1)

    def exact_torch(self, x: torch.Tensor) -> torch.Tensor:
        px = math.pi * x[:, 0]
        py = math.pi * x[:, 1]
        pz = math.pi * x[:, 2]
        u = torch.sin(pz) + torch.cos(py)
        v = torch.sin(px) + torch.cos(pz)
        w = torch.sin(py) + torch.cos(px)
        p = -0.5 * (u * u + v * v + w * w) + 1.5
        return torch.stack([u, v, w, p], dim=1)

    def force_torch(self, x: torch.Tensor) -> torch.Tensor:
        # For ABC flow with wavenumber pi: (u.grad)u + grad p = 0 and
        # -nu * Laplacian u = nu * pi^2 * u.
        uvwp = self.exact_torch(x)
        return self.nu * (math.pi ** 2) * uvwp[:, :3]


class MLP3D(torch.nn.Module):
    def __init__(self, width: int = 128, depth: int = 4, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        layers: list[torch.nn.Module] = []
        d = 3
        for _ in range(depth):
            lin = torch.nn.Linear(d, width)
            torch.nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(d))
            torch.nn.init.zeros_(lin.bias)
            layers += [lin, torch.nn.Tanh()]
            d = width
        last = torch.nn.Linear(d, 4)
        torch.nn.init.normal_(last.weight, mean=0.0, std=1.0 / math.sqrt(d))
        torch.nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def prior_std_vector(model: torch.nn.Module, sigma_0: float) -> torch.Tensor:
    """Fan-in (Neal/NNGP) prior std per parameter: sigma_0 / sqrt(fan_in) on weights, sigma_0 on biases."""
    parts = []
    for name, q in model.named_parameters():
        if q.ndim == 2:
            fan_in = q.shape[1]
            parts.append(torch.full((q.numel(),), sigma_0 / math.sqrt(fan_in), dtype=q.dtype))
        else:
            parts.append(torch.full((q.numel(),), sigma_0, dtype=q.dtype))
    return torch.cat(parts)


def theta_to_dict(theta: torch.Tensor, model: torch.nn.Module) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    i = 0
    for name, q in model.named_parameters():
        n = q.numel()
        out[name] = theta[i : i + n].reshape(q.shape)
        i += n
    return out


# --------------------------------------------------------------------------
# 3D Navier-Stokes residuals (batched autograd for training; per-point for vmap Jacobian)
# --------------------------------------------------------------------------


def ns_residual_batch(model: torch.nn.Module, prob: NavierStokes3D) -> torch.Tensor:
    x = prob.x_int.clone().detach().requires_grad_(True)
    out = model(x)
    u, v, w, p = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    ones = torch.ones_like(u)

    gu = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    gv = torch.autograd.grad(v, x, ones, create_graph=True)[0]
    gw = torch.autograd.grad(w, x, ones, create_graph=True)[0]
    gp = torch.autograd.grad(p, x, ones, create_graph=True)[0]

    lap_u = sum(torch.autograd.grad(gu[:, i], x, ones, create_graph=True)[0][:, i] for i in range(3))
    lap_v = sum(torch.autograd.grad(gv[:, i], x, ones, create_graph=True)[0][:, i] for i in range(3))
    lap_w = sum(torch.autograd.grad(gw[:, i], x, ones, create_graph=True)[0][:, i] for i in range(3))

    adv_u = u * gu[:, 0] + v * gu[:, 1] + w * gu[:, 2]
    adv_v = u * gv[:, 0] + v * gv[:, 1] + w * gv[:, 2]
    adv_w = u * gw[:, 0] + v * gw[:, 1] + w * gw[:, 2]
    f = prob.force_torch(prob.x_int)

    rx = (adv_u + gp[:, 0] - prob.nu * lap_u - f[:, 0]) / prob.sigma_pde
    ry = (adv_v + gp[:, 1] - prob.nu * lap_v - f[:, 1]) / prob.sigma_pde
    rz = (adv_w + gp[:, 2] - prob.nu * lap_w - f[:, 2]) / prob.sigma_pde
    rc = (gu[:, 0] + gv[:, 1] + gw[:, 2]) / prob.sigma_pde
    r_pde = torch.stack([rx, ry, rz, rc], dim=1).reshape(-1)

    bc_pred = model(prob.x_bc)
    bc_true = prob.exact_torch(prob.x_bc)
    r_bc = ((bc_pred - bc_true) / prob.sigma_bc).reshape(-1)
    return torch.cat([r_pde, r_bc])


def compute_full_jacobian(
    model: torch.nn.Module,
    prob: NavierStokes3D,
    chunk_pde: int = 25,
    chunk_bc: int = 30,
) -> torch.Tensor:
    """Exact (M, P) residual Jacobian via chunked vmap(jacrev), low peak RAM."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    names = list(params.keys())

    def eval_pt(pd: dict[str, torch.Tensor], xi: torch.Tensor) -> torch.Tensor:
        return functional_call(model, pd, (xi.unsqueeze(0),)).squeeze(0)

    def pde_pt(pd: dict[str, torch.Tensor], xi: torch.Tensor, fi: torch.Tensor) -> torch.Tensor:
        val = eval_pt(pd, xi)
        u, v, w = val[0], val[1], val[2]
        J1 = jacrev(eval_pt, argnums=1)(pd, xi)               # (4, 3)
        H2 = jacrev(jacrev(eval_pt, argnums=1), argnums=1)(pd, xi)  # (4, 3, 3)
        lap = H2[:3].diagonal(dim1=-2, dim2=-1).sum(-1)       # (3,)
        vel = torch.stack([u, v, w])
        adv = J1[:3] @ vel                                    # (3,)
        mom = (adv + J1[3] - prob.nu * lap - fi) / prob.sigma_pde
        div = (J1[0, 0] + J1[1, 1] + J1[2, 2]).unsqueeze(0) / prob.sigma_pde
        return torch.cat([mom, div])

    def bc_pt(pd: dict[str, torch.Tensor], xi: torch.Tensor, yi: torch.Tensor) -> torch.Tensor:
        return (eval_pt(pd, xi) - yi) / prob.sigma_bc

    jac_pde = vmap(jacrev(pde_pt, argnums=0), in_dims=(None, 0, 0))
    jac_bc = vmap(jacrev(bc_pt, argnums=0), in_dims=(None, 0, 0))

    rows = []
    f_all = prob.force_torch(prob.x_int)
    for start in range(0, prob.x_int.shape[0], chunk_pde):
        xb = prob.x_int[start : start + chunk_pde]
        fb = f_all[start : start + chunk_pde]
        jd = jac_pde(params, xb, fb)
        flat = torch.cat([jd[k].reshape(xb.shape[0] * 4, -1) for k in names], dim=1).detach()
        rows.append(flat)

    y_bc = prob.exact_torch(prob.x_bc)
    for start in range(0, prob.x_bc.shape[0], chunk_bc):
        xb = prob.x_bc[start : start + chunk_bc]
        yb = y_bc[start : start + chunk_bc]
        jd = jac_bc(params, xb, yb)
        flat = torch.cat([jd[k].reshape(xb.shape[0] * 4, -1) for k in names], dim=1).detach()
        rows.append(flat)

    return torch.cat(rows, dim=0)


def compute_output_jacobian(
    model: torch.nn.Module, x_test: torch.Tensor, chunk: int = 35
) -> torch.Tensor:
    params = {k: v.detach() for k, v in model.named_parameters()}
    names = list(params.keys())

    def eval_pt(pd: dict[str, torch.Tensor], xi: torch.Tensor) -> torch.Tensor:
        return functional_call(model, pd, (xi.unsqueeze(0),)).squeeze(0)

    jac_fn = vmap(jacrev(eval_pt, argnums=0), in_dims=(None, 0))
    rows = []
    for start in range(0, x_test.shape[0], chunk):
        xb = x_test[start : start + chunk]
        jd = jac_fn(params, xb)
        flat = torch.cat([jd[k].reshape(xb.shape[0] * 4, -1) for k in names], dim=1).detach()
        rows.append(flat)
    return torch.cat(rows, dim=0)


# --------------------------------------------------------------------------
# Exact Dual-SVD GGN Laplace + Structured Baselines (KFAC, Diagonal, Last-Layer)
# --------------------------------------------------------------------------


@dataclass
class DualLaplace:
    s0: torch.Tensor          # (P,) prior std vector
    s_vals: torch.Tensor      # (r,) singular values of prior-whitened J
    V_tilde: torch.Tensor     # (r, P) orthonormal right singular vectors of whitened J
    rank_1e8: int
    rank_whitened_1e8: int
    participation_ratio: float
    decay_per_index: float

    def sample_deltas(
        self, n_samples: int, alpha: float = 1.0, seed: int = 0, mode: str = "full"
    ) -> torch.Tensor:
        """Exact samples from N(0, alpha * Sigma) in O(r * P) without P x P matrices."""
        P = self.s0.numel()
        gen = torch.Generator().manual_seed(seed)
        z = torch.randn(n_samples, P, dtype=self.s0.dtype, generator=gen)
        proj = z @ self.V_tilde.T  # (S, r)
        inv_sqrt = 1.0 / torch.sqrt(self.s_vals ** 2 + 1.0)
        r = min(self.rank_whitened_1e8, self.V_tilde.shape[0])
        if mode == "full":
            z_post = z + (proj * (inv_sqrt - 1.0)) @ self.V_tilde
        elif mode == "row":
            z_post = (proj[:, :r] * inv_sqrt[:r]) @ self.V_tilde[:r]
        elif mode == "null":
            z_full = z + (proj * (inv_sqrt - 1.0)) @ self.V_tilde
            z_row = (proj[:, :r] * inv_sqrt[:r]) @ self.V_tilde[:r]
            z_post = z_full - z_row
        else:
            raise ValueError(mode)
        return (z_post * self.s0.unsqueeze(0)) * math.sqrt(alpha)

    def lla_covariance(self, j_out: torch.Tensor) -> torch.Tensor:
        """Exact J_out Sigma J_out^T in O(M_out * P * r) without forming Sigma."""
        jw = j_out * self.s0.unsqueeze(0)          # (D, P)
        proj = jw @ self.V_tilde.T                 # (D, r)
        shrink = 1.0 - 1.0 / (self.s_vals ** 2 + 1.0)
        return jw @ jw.T - (proj * shrink.unsqueeze(0)) @ proj.T


def build_dual_laplace(j_res: torch.Tensor, s0: torch.Tensor) -> DualLaplace:
    jw = j_res * s0.unsqueeze(0)                   # (M, P) prior-whitened Jacobian
    G = jw @ jw.T                                  # (M, M) tiny Gram matrix
    G = 0.5 * (G + G.T)
    evals, U = torch.linalg.eigh(G)
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx]
    U = U[:, idx]
    keep = evals > max(float(evals[0]) * 1e-24, 1e-30)
    s_vals = torch.sqrt(evals[keep])
    U_k = U[:, keep]
    V_tilde = (U_k.T @ jw) / s_vals.unsqueeze(1)   # (r, P), orthonormal rows
    del jw, G, U, U_k
    gc.collect()
    rank_whitened_1e8 = int(((s_vals / s_vals[0]) > 1e-8).sum())

    # Spectrum stats of unwhitened J_res via J_res @ J_res^T
    G_raw = j_res @ j_res.T
    G_raw = 0.5 * (G_raw + G_raw.T)
    ev_raw = torch.clamp(torch.linalg.eigvalsh(G_raw), min=0.0)
    s_raw = torch.sqrt(torch.sort(ev_raw, descending=True).values)
    sn = (s_raw / s_raw[0]).numpy()
    sn_pos = sn[sn > 0]
    rank_1e8 = int((sn > 1e-8).sum())
    pr = float((sn.sum() ** 2) / (sn ** 2).sum())
    m = min(15, len(sn_pos))
    decay = float(np.exp(np.polyfit(np.arange(m), np.log(sn_pos[:m]), 1)[0]))
    return DualLaplace(
        s0=s0,
        s_vals=s_vals,
        V_tilde=V_tilde,
        rank_1e8=rank_1e8,
        rank_whitened_1e8=rank_whitened_1e8,
        participation_ratio=pr,
        decay_per_index=decay,
    )


def randomized_nystrom_lla(
    j_res: torch.Tensor,
    j_out: torch.Tensor,
    s0: torch.Tensor,
    sketch_k: int = 250,
    seed: int = 0,
) -> tuple[torch.Tensor, float]:
    """Rank-k Randomized SVD / Nystrom Dual-SVD LLA (O(k*P) memory vs O(M*P)).

    Uses k randomized probes Omega in R^{M x k}: Y = J_tilde^T Omega (P x k),
    QR(Y) -> Q, B = J_tilde Q (M x k), thin SVD of B -> top-k whitened singular
    vectors without forming the M x M Gram matrix.
    """
    t0 = time.time()
    M, P = j_res.shape
    k = min(sketch_k, M)
    gen = torch.Generator().manual_seed(seed)
    Omega = torch.randn(M, k, dtype=s0.dtype, generator=gen)
    jw = j_res * s0.unsqueeze(0)
    Y = jw.T @ Omega                               # (P, k)
    Q, _ = torch.linalg.qr(Y, mode="reduced")      # (P, k)
    B = jw @ Q                                     # (M, k)
    del jw, Y, Omega
    gc.collect()
    _, s_hat, Vh_B = torch.linalg.svd(B, full_matrices=False)
    V_hat = Vh_B @ Q.T                             # (k, P) orthonormal rows

    jow = j_out * s0.unsqueeze(0)
    proj = jow @ V_hat.T
    shrink = 1.0 - 1.0 / (s_hat ** 2 + 1.0)
    c_hat = jow @ jow.T - (proj * shrink.unsqueeze(0)) @ proj.T
    return c_hat, time.time() - t0


def verify_dual_against_dense() -> float:
    """Self-test: check DualLaplace covariance & lla_covariance match dense inv to <1e-11."""
    prob = NavierStokes3D(n_int=12, n_bc=12, seed=0)
    model = MLP3D(width=8, depth=2, seed=0)
    s0 = prior_std_vector(model, prob.sigma_0)
    jr = compute_full_jacobian(model, prob)
    jo = compute_output_jacobian(model, prob.x_test[:10])
    dual = build_dual_laplace(jr, s0)

    H_dense = jr.T @ jr + torch.diag(1.0 / (s0 ** 2))
    Sigma_dense = torch.linalg.inv(0.5 * (H_dense + H_dense.T))
    c_dense = jo @ Sigma_dense @ jo.T
    c_dual = dual.lla_covariance(jo)
    err = float(torch.linalg.norm(c_dual - c_dense) / torch.linalg.norm(c_dense))
    assert err < 1e-11, f"Dual-SVD self-test failed: rel_err={err}"
    return err


def sample_diagonal_ggn(
    j_res: torch.Tensor, s0: torch.Tensor, n_samples: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    diag_prec = (j_res * j_res).sum(dim=0) + 1.0 / (s0 ** 2)
    diag_sd = 1.0 / torch.sqrt(diag_prec)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(n_samples, s0.numel(), dtype=s0.dtype, generator=gen)
    return z * diag_sd.unsqueeze(0), diag_sd


def sample_kfac_ggn(
    model: torch.nn.Module,
    j_res: torch.Tensor,
    s0: torch.Tensor,
    n_samples: int,
    seed: int = 0,
) -> tuple[torch.Tensor, callable]:
    """Trace-matched Kronecker-factored GGN per Linear layer [W, b], exact damped eig-inverse."""
    params = list(model.named_parameters())
    M = j_res.shape[0]
    gen = torch.Generator().manual_seed(seed)
    blocks = []
    offset = 0
    li = 0
    while li < len(params):
        w_name, w = params[li]
        b_name, b = params[li + 1]
        nw, nb = w.numel(), b.numel()
        d_out, d_in = w.shape
        gw = j_res[:, offset : offset + nw].reshape(M, d_out, d_in)
        gb = j_res[:, offset + nw : offset + nw + nb].reshape(M, d_out, 1)
        G_aug = torch.cat([gw, gb], dim=2)  # (M, d_out, d_in + 1)
        # Prior-whiten per column so prior precision is isotropic I inside the layer block
        sw = s0[offset : offset + nw].reshape(d_out, d_in)[0]      # (d_in,)
        sb = s0[offset + nw : offset + nw + nb][:1]                # (1,)
        s_col = torch.cat([sw, sb])                                # (d_in + 1,)
        Gw = G_aug * s_col.view(1, 1, -1)

        L = torch.einsum("moi,mpi->op", Gw, Gw)                    # (d_out, d_out)
        R = torch.einsum("moi,moj->ij", Gw, Gw)                    # (d_in+1, d_in+1)
        L = 0.5 * (L + L.T)
        R = 0.5 * (R + R.T)
        tau = max(float(torch.trace(L)), 1e-30)
        ev_L, U_L = torch.linalg.eigh(L)
        ev_R, U_R = torch.linalg.eigh(R)
        ev_L = ev_L.clamp_min(0.0)
        ev_R = ev_R.clamp_min(0.0)
        # Eigenvalues of whitened Kronecker precision K_tilde + I:
        eig_grid = (ev_L.unsqueeze(1) * ev_R.unsqueeze(0)) / tau + 1.0
        inv_sqrt_grid = 1.0 / torch.sqrt(eig_grid)
        inv_grid = 1.0 / eig_grid

        Z = torch.randn(n_samples, d_out, d_in + 1, dtype=s0.dtype, generator=gen)
        # Apply (U_L x U_R) diag(inv_sqrt_grid) (U_L^T x U_R^T) Z
        Z_rot = torch.einsum("oi,sij,pj->sop", U_L.T, Z, U_R.T)
        Z_scaled = Z_rot * inv_sqrt_grid.unsqueeze(0)
        D_whitened = torch.einsum("oi,sij,pj->sop", U_L, Z_scaled, U_R)
        D_param = D_whitened * s_col.view(1, 1, -1)
        dw = D_param[:, :, :d_in].reshape(n_samples, nw)
        db = D_param[:, :, d_in:].reshape(n_samples, nb)
        blocks.append((offset, nw, nb, d_out, d_in, s_col, U_L, U_R, inv_grid, dw, db))
        offset += nw + nb
        li += 2

    deltas = torch.cat([torch.cat([b[9], b[10]], dim=1) for b in blocks], dim=1)

    def apply_sigma(mat: torch.Tensor) -> torch.Tensor:
        """Compute mat @ Sigma_kfac for mat of shape (D, P)."""
        D = mat.shape[0]
        out_parts = []
        for (off, nw, nb, d_out, d_in, s_col, U_L, U_R, inv_grid, _, _) in blocks:
            mw = mat[:, off : off + nw].reshape(D, d_out, d_in)
            mb = mat[:, off + nw : off + nw + nb].reshape(D, d_out, 1)
            m_aug = torch.cat([mw, mb], dim=2) * s_col.view(1, 1, -1)
            m_rot = torch.einsum("oi,dij,pj->dop", U_L.T, m_aug, U_R.T)
            m_sc = m_rot * inv_grid.unsqueeze(0)
            m_unrot = torch.einsum("oi,dij,pj->dop", U_L, m_sc, U_R) * s_col.view(1, 1, -1)
            out_parts.append(m_unrot[:, :, :d_in].reshape(D, nw))
            out_parts.append(m_unrot[:, :, d_in:].reshape(D, nb))
        return torch.cat(out_parts, dim=1)

    return deltas, apply_sigma


def sample_last_layer(
    model: torch.nn.Module,
    j_res: torch.Tensor,
    s0: torch.Tensor,
    n_samples: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    params = list(model.parameters())
    n_ll = params[-2].numel() + params[-1].numel()
    P = s0.numel()
    j_ll = j_res[:, P - n_ll :]
    s_ll = s0[P - n_ll :]
    H_ll = j_ll.T @ j_ll + torch.diag(1.0 / (s_ll ** 2))
    Sigma_ll = torch.linalg.inv(0.5 * (H_ll + H_ll.T))
    Sigma_ll = 0.5 * (Sigma_ll + Sigma_ll.T)
    L_ll = torch.linalg.cholesky(
        Sigma_ll + 1e-12 * float(torch.diag(Sigma_ll).mean()) * torch.eye(n_ll)
    )
    gen = torch.Generator().manual_seed(seed)
    d_ll = torch.randn(n_samples, n_ll, dtype=s0.dtype, generator=gen) @ L_ll.T
    deltas = torch.zeros(n_samples, P, dtype=s0.dtype)
    deltas[:, P - n_ll :] = d_ll
    return deltas, Sigma_ll


# --------------------------------------------------------------------------
# Training & Evaluation
# --------------------------------------------------------------------------


def train_ns3d(
    prob: NavierStokes3D,
    width: int,
    depth: int = 4,
    steps: int = 1000,
    lbfgs_iters: int = 500,
    lr: float = 3e-3,
) -> tuple[MLP3D, torch.Tensor, float]:
    model = MLP3D(width=width, depth=depth, seed=prob.seed)
    params = list(model.parameters())
    s0 = prior_std_vector(model, prob.sigma_0)
    inv_var = 1.0 / (s0 ** 2)

    def loss_fn() -> torch.Tensor:
        r = ns_residual_batch(model, prob)
        th = parameters_to_vector(params)
        return 0.5 * (r * r).sum() + 0.5 * (inv_var * th * th).sum()

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    loss_val = float("nan")
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()
        loss_val = float(loss.detach())

    if lbfgs_iters > 0:
        opt2 = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=lbfgs_iters,
            history_size=25,
            tolerance_grad=1e-10,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            nonlocal loss_val
            opt2.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss.backward()
            loss_val = float(loss.detach())
            return loss

        opt2.step(closure)

    return model, s0, loss_val


def eval_deltas(
    model: torch.nn.Module,
    theta_star: torch.Tensor,
    prob: NavierStokes3D,
    f_star: torch.Tensor,
    j_out: torch.Tensor,
    deltas: torch.Tensor,
    n_ppc: int = 40,
) -> dict:
    """Evaluate nonlinear outputs, 1st-order outputs, tau, cov error, and 3D NS PPC."""
    S = deltas.shape[0]
    jd = deltas @ j_out.T
    f1 = f_star.unsqueeze(0) + jd
    f_nl = torch.empty_like(f1)
    with torch.no_grad():
        for i in range(S):
            pd = theta_to_dict(theta_star + deltas[i], model)
            f_nl[i] = functional_call(model, pd, (prob.x_test,)).reshape(-1)

    e_nl = float(torch.linalg.norm(f_nl - f1, dim=1).mean())
    e_lin = float(torch.linalg.norm(jd, dim=1).mean())
    tau = e_nl / max(e_lin, 1e-30)

    def cov(X: torch.Tensor) -> torch.Tensor:
        Xc = X - X.mean(0, keepdim=True)
        return (Xc.T @ Xc) / (X.shape[0] - 1)

    c_nl, c1 = cov(f_nl), cov(f1)
    cov_err_1st = float(torch.linalg.norm(c1 - c_nl) / max(float(torch.linalg.norm(c_nl)), 1e-30))

    # PPC on a subset (requires grad wrt x_int)
    orig_state = {k: v.detach().clone() for k, v in model.named_parameters()}
    ppc_vals = []
    for i in range(min(n_ppc, S)):
        pd = theta_to_dict(theta_star + deltas[i], model)
        for name, q in model.named_parameters():
            q.data.copy_(pd[name])
        r = ns_residual_batch(model, prob).detach()
        ppc_vals.append(float((r * r).sum()) / r.numel())
    for name, q in model.named_parameters():
        q.data.copy_(orig_state[name])

    arr = np.asarray(ppc_vals)
    return {
        "tau": tau,
        "lin_sd": float(f1.std(0).mean()),
        "nl_sd": float(f_nl.std(0).mean()),
        "nl_over_lin_sd": float(f_nl.std(0).mean() / max(float(f1.std(0).mean()), 1e-30)),
        "cov_err_1st": cov_err_1st,
        "ppc_mean": float(arr.mean()),
        "ppc_median": float(np.median(arr)),
        "ppc_frac_gt10": float(np.mean(arr > 10.0)),
    }


def second_order_cov_err(
    model: torch.nn.Module,
    theta_star: torch.Tensor,
    x_test: torch.Tensor,
    f_star: torch.Tensor,
    j_out: torch.Tensor,
    deltas: torch.Tensor,
) -> float:
    S = deltas.shape[0]
    jd = deltas @ j_out.T
    f1 = f_star.unsqueeze(0) + jd
    f_nl = torch.empty_like(f1)
    q2 = torch.empty_like(f1)

    def f_flat(t: torch.Tensor) -> torch.Tensor:
        return functional_call(model, theta_to_dict(t, model), (x_test,)).reshape(-1)

    for i in range(S):
        d = deltas[i]
        with torch.no_grad():
            f_nl[i] = f_flat(theta_star + d)
        g = lambda t: jvp(f_flat, (t,), (d,))[1]
        q2[i] = jvp(g, (theta_star,), (d,))[1].detach()

    f2 = f1 + 0.5 * q2

    def cov(X: torch.Tensor) -> torch.Tensor:
        Xc = X - X.mean(0, keepdim=True)
        return (Xc.T @ Xc) / (X.shape[0] - 1)

    c_nl, c2 = cov(f_nl), cov(f2)
    return float(torch.linalg.norm(c2 - c_nl) / torch.linalg.norm(c_nl))


def run_width(
    prob: NavierStokes3D,
    width: int,
    steps: int,
    lbfgs_iters: int,
    n_samples: int,
    full_methods: bool,
) -> dict:
    t0 = time.time()
    model, s0, train_loss = train_ns3d(
        prob, width=width, depth=4, steps=steps, lbfgs_iters=lbfgs_iters
    )
    train_s = time.time() - t0
    theta_star = parameters_to_vector(model.parameters()).detach().clone()
    P = theta_star.numel()

    with torch.no_grad():
        f_star = model(prob.x_test).reshape(-1)
        f_true = prob.exact_torch(prob.x_test).reshape(-1)
        signal_rms = float(torch.sqrt((f_true * f_true).mean()))
        rmse = float(torch.sqrt(((f_star - f_true) ** 2).mean()))
        max_err = float((f_star - f_true).abs().max())
    r0 = ns_residual_batch(model, prob).detach()
    map_ppc = float((r0 * r0).sum()) / r0.numel()

    t1 = time.time()
    j_res = compute_full_jacobian(model, prob)
    j_out = compute_output_jacobian(model, prob.x_test)
    dual = build_dual_laplace(j_res, s0)
    jac_s = time.time() - t1

    # Alpha sweep for tau(alpha) = kappa * alpha^slope (fit in pre-saturation regime <=1e-2)
    alphas = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    taus = []
    for a in alphas:
        da = dual.sample_deltas(60, alpha=a, seed=prob.seed + 11, mode="full")
        jd = da @ j_out.T
        fnl = torch.stack([
            functional_call(model, theta_to_dict(theta_star + d, model), (prob.x_test,)).reshape(-1).detach()
            for d in da
        ])
        e_nl = float(torch.linalg.norm(fnl - (f_star.unsqueeze(0) + jd), dim=1).mean())
        e_lin = float(torch.linalg.norm(jd, dim=1).mean())
        taus.append(e_nl / e_lin)
    slope, intercept = np.polyfit(np.log(np.asarray(alphas[:4])), np.log(np.asarray(taus[:4])), 1)
    kappa = float(np.exp(intercept))

    # Null-space vs row-space nonlinear change
    d_row = dual.sample_deltas(60, alpha=1.0, seed=prob.seed + 21, mode="row")
    d_null = dual.sample_deltas(60, alpha=1.0, seed=prob.seed + 21, mode="null")
    with torch.no_grad():
        ch_row = float(np.mean([
            float(torch.linalg.norm(functional_call(model, theta_to_dict(theta_star + d, model), (prob.x_test,)).reshape(-1) - f_star))
            for d in d_row
        ]))
        ch_null = float(np.mean([
            float(torch.linalg.norm(functional_call(model, theta_to_dict(theta_star + d, model), (prob.x_test,)).reshape(-1) - f_star))
            for d in d_null
        ]))
    null_share = (ch_null ** 2) / (ch_row ** 2 + ch_null ** 2)
    lin_null = float(torch.linalg.norm(d_null @ j_out.T, dim=1).mean())

    d_full = dual.sample_deltas(n_samples, alpha=1.0, seed=prob.seed + 31, mode="full")
    exact_stats = eval_deltas(model, theta_star, prob, f_star, j_out, d_full)
    cov2_err = second_order_cov_err(model, theta_star, prob.x_test, f_star, j_out, d_full[:60])

    row = {
        "width": width,
        "depth": 4,
        "n_params": P,
        "n_res_rows": int(j_res.shape[0]),
        "train_s": round(train_s, 1),
        "jac_s": round(jac_s, 1),
        "signal_rms": signal_rms,
        "rmse": rmse,
        "rmse_over_signal": rmse / signal_rms,
        "max_err": max_err,
        "map_ppc": map_ppc,
        "rank_1e8": dual.rank_1e8,
        "null_dim": P - dual.rank_1e8,
        "null_fraction_of_params": (P - dual.rank_1e8) / P,
        "participation_ratio": dual.participation_ratio,
        "decay_per_index": dual.decay_per_index,
        "kappa": kappa,
        "kappa_slope": float(slope),
        "alpha_star": 1.0 / (kappa ** 2),
        "taus": [float(t) for t in taus],
        "null_share": null_share,
        "linear_nullspace": lin_null,
        "cov_err_1st": exact_stats["cov_err_1st"],
        "cov_err_2nd": cov2_err,
        "lla_sd_over_signal": exact_stats["lin_sd"] / signal_rms,
        "ggn_nl_sd_over_signal": exact_stats["nl_sd"] / signal_rms,
        "nl_over_lla_sd": exact_stats["nl_over_lin_sd"],
        "ppc_mean": exact_stats["ppc_mean"],
        "ppc_frac_gt10": exact_stats["ppc_frac_gt10"],
    }

    if full_methods:
        c_lla = dual.lla_covariance(j_out)
        lla_sd_vec = torch.sqrt(torch.diag(c_lla).clamp_min(1e-30))

        def lla_cov_err(c_approx: torch.Tensor) -> tuple[float, float]:
            sd_a = torch.sqrt(torch.diag(c_approx).clamp_min(1e-30))
            return (
                float(torch.linalg.norm(c_approx - c_lla) / torch.linalg.norm(c_lla)),
                float((sd_a / lla_sd_vec).mean()),
            )

        # 1. Row-space subspace Laplace
        d_rs = dual.sample_deltas(n_samples, alpha=1.0, seed=prob.seed + 41, mode="row")
        rs_stats = eval_deltas(model, theta_star, prob, f_star, j_out, d_rs)

        # 2. Diagonal GGN Laplace
        d_diag, diag_sd = sample_diagonal_ggn(j_res, s0, n_samples, seed=prob.seed + 51)
        diag_stats = eval_deltas(model, theta_star, prob, f_star, j_out, d_diag)
        c_diag_lla = (j_out * (diag_sd ** 2).unsqueeze(0)) @ j_out.T
        diag_lla_err, diag_lla_ratio = lla_cov_err(c_diag_lla)
        diag_stats["lla_cov_err_vs_exact_lla"] = diag_lla_err
        diag_stats["lla_sd_ratio_vs_exact_lla"] = diag_lla_ratio

        # 3. KFAC GGN Laplace
        d_kfac, apply_kfac = sample_kfac_ggn(model, j_res, s0, n_samples, seed=prob.seed + 61)
        kfac_stats = eval_deltas(model, theta_star, prob, f_star, j_out, d_kfac)
        c_kfac_lla = apply_kfac(j_out) @ j_out.T
        kfac_lla_err, kfac_lla_ratio = lla_cov_err(c_kfac_lla)
        kfac_stats["lla_cov_err_vs_exact_lla"] = kfac_lla_err
        kfac_stats["lla_sd_ratio_vs_exact_lla"] = kfac_lla_ratio

        # 4. Last-Layer Laplace
        d_ll, sigma_ll = sample_last_layer(model, j_res, s0, n_samples, seed=prob.seed + 71)
        ll_stats = eval_deltas(model, theta_star, prob, f_star, j_out, d_ll)
        n_ll = sigma_ll.shape[0]
        j_out_ll = j_out[:, P - n_ll :]
        c_ll = j_out_ll @ sigma_ll @ j_out_ll.T
        ll_lla_err, ll_lla_ratio = lla_cov_err(c_ll)
        ll_stats["lla_cov_err_vs_exact_lla"] = ll_lla_err
        ll_stats["lla_sd_ratio_vs_exact_lla"] = ll_lla_ratio

        # 5. Matrix-Free Randomized Nystrom Dual-SVD sketches (k=250, k=400)
        nystrom_stats = {}
        for sk in (250, 400):
            c_nys, nys_s = randomized_nystrom_lla(j_res, j_out, s0, sketch_k=sk, seed=prob.seed + sk)
            n_err, n_rat = lla_cov_err(c_nys)
            nystrom_stats[f"nystrom_k{sk}"] = {
                "sketch_k": sk,
                "time_s": round(nys_s, 2),
                "lla_cov_err_vs_exact_lla": n_err,
                "lla_sd_ratio_vs_exact_lla": n_rat,
            }

        row["scalable_methods"] = {
            "exact_ggn": exact_stats,
            "rs_subspace": rs_stats,
            "kfac_ggn": kfac_stats,
            "diag_ggn": diag_stats,
            "last_layer": ll_stats,
            **nystrom_stats,
        }

    del j_res, j_out, dual
    gc.collect()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs="+", default=[32, 128, 256, 410])
    ap.add_argument("--seeds", type=int, nargs="+", default=[3])
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--lbfgs-iters", type=int, default=400)
    ap.add_argument("--n-samples", type=int, default=80)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="q14_3d_navier_stokes_500k_v2.json")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    t0 = time.time()
    dual_err = verify_dual_against_dense()
    print("=" * 88)
    print(f"Q14 - 3D Incompressible Navier-Stokes up to >500k params (dual-SVD self-test: {dual_err:.2e})")
    print("=" * 88, flush=True)

    rows = []
    max_w = max(a.widths)
    path = OUT / a.out
    for w in a.widths:
        for sd in a.seeds:
            prob = NavierStokes3D(seed=sd)
            r = run_width(
                prob, width=w, steps=a.steps, lbfgs_iters=a.lbfgs_iters,
                n_samples=a.n_samples, full_methods=(w == max_w),
            )
            r["seed"] = sd
            rows.append(r)
            path.write_text(json.dumps({
                "config": vars(a),
                "dual_svd_selftest_rel_err": dual_err,
                "runtime_s": round(time.time() - t0, 1),
                "rows": rows,
            }, indent=2))
            print(
                f"  W={w:3d} s={sd} P={r['n_params']:7d} M={r['n_res_rows']} "
                f"rmse/sig={r['rmse_over_signal']:.4f} map_ppc={r['map_ppc']:.2f} "
                f"rank={r['rank_1e8']:4d} ({100*r['null_fraction_of_params']:.2f}% null) "
                f"kap={r['kappa']:6.2f} (slope={r['kappa_slope']:.3f}) "
                f"null_sh={r['null_share']:.3f} nl/lla={r['nl_over_lla_sd']:5.1f}x "
                f"PPC={r['ppc_mean']:7.1f} ({r['train_s']}s+{r['jac_s']}s)",
                flush=True,
            )
            if "scalable_methods" in r:
                print(f"\n  --- Scalable Laplace comparison at P = {r['n_params']:,} (seed={sd}) ---", flush=True)
                for m, s in r["scalable_methods"].items():
                    if m.startswith("nystrom"):
                        print(
                            f"    {m:12s}  k={s['sketch_k']:3d}  t={s['time_s']:5.2f}s  "
                            f"lla_sd/exact={s['lla_sd_ratio_vs_exact_lla']:.4f}  "
                            f"lla_covErr={s['lla_cov_err_vs_exact_lla']:.4f}",
                            flush=True,
                        )
                        continue
                    extra = ""
                    if "lla_cov_err_vs_exact_lla" in s:
                        extra = (
                            f"  lla_sd/exact={s['lla_sd_ratio_vs_exact_lla']:.3f}"
                            f"  lla_covErr={s['lla_cov_err_vs_exact_lla']:.3f}"
                        )
                    print(
                        f"    {m:12s}  tau={s['tau']:6.2f}  nl/lin={s['nl_over_lin_sd']:6.2f}x  "
                        f"PPC={s['ppc_mean']:8.2f} (>10: {s['ppc_frac_gt10']:.2f}){extra}",
                        flush=True,
                    )

    summary_by_width = {}
    for w in a.widths:
        sub = [r for r in rows if r["width"] == w]
        summary_by_width[str(w)] = {
            "n_params": sub[0]["n_params"],
            "n_res_rows": sub[0]["n_res_rows"],
            "n_seeds": len(sub),
            "rmse_over_signal_mean": float(np.mean([r["rmse_over_signal"] for r in sub])),
            "map_ppc_mean": float(np.mean([r["map_ppc"] for r in sub])),
            "kappa_mean": float(np.mean([r["kappa"] for r in sub])),
            "kappa_sd": float(np.std([r["kappa"] for r in sub])),
            "kappa_slope_mean": float(np.mean([r["kappa_slope"] for r in sub])),
            "null_share_mean": float(np.mean([r["null_share"] for r in sub])),
            "nl_over_lla_sd_mean": float(np.mean([r["nl_over_lla_sd"] for r in sub])),
            "ppc_mean": float(np.mean([r["ppc_mean"] for r in sub])),
        }

    out = {
        "config": vars(a),
        "dual_svd_selftest_rel_err": dual_err,
        "runtime_s": round(time.time() - t0, 1),
        "summary_by_width": summary_by_width,
        "rows": rows,
    }
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.1f}s)")


if __name__ == "__main__":
    main()
