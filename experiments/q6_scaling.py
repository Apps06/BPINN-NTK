"""Q6: validate the kappa scaling law before expanding the sweep.

The earlier evidence is a set of point estimates from different experiments
(prior sweeps, widths, optimisers, architectures, dimensions).  Those runs
share confounds: prior scale changes fit quality, width changes both prior
mass and parameter count, and collocation density changes both the residual
system and the fit.  Q6 therefore does four things.

A. Regression diagnostics for every stratum: OLS coefficients with HC3
   standard errors, 95% t intervals, predictor correlations, variance
   inflation factors, residual summaries, Cook's distance and leave-one-out
   coefficient sensitivity.

B. A matched prior-scale experiment.  One architecture, one collocation grid,
   one optimiser, several seeds, prior scale varied alone.  Tests

       log kappa = c + gamma_sigma log sigma_prior.

C. A factorial design over width (parameter count), collocation density and
   prior scale, plus separate optimiser and NTK-parameterisation strata.
   Fits

       log kappa = b0 + g_p log n_p + g_sigma log sigma_prior
                       + g_N log N_int + g_f log E_fit

   and reports whether gamma_sigma stays near 2 once n_p, N_int and fit
   quality are controlled.

D. An independent validity-radius measurement.  kappa_from_sweep defines
   alpha* = kappa^-2, so comparing the two is circular.  Here alpha* is
   measured separately as the crossing tau(alpha) = 1 on a fixed fine grid,
   and the ratio alpha*_measured / kappa^-2 is reported per run and stratum.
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
from torch.nn.utils import vector_to_parameters

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    Problem,
    cholesky_safe,
    kappa_from_sweep,
    output_jacobian,
    ppc_stats,
    spectrum_stats,
    train_pinn,
    weighted_residual,
)
from pde2d import (  # noqa: E402
    Problem2D,
    test_grid,
    train_pinn_2d,
    weighted_residual_2d,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

X1 = torch.linspace(0.0, 1.0, 41).reshape(-1, 1)
X2 = test_grid(21)
ALPHAS_KAPPA = (1e-3, 1e-2, 1e-1, 1.0)
ALPHAS_FINE = tuple(float(a) for a in np.logspace(-8.0, -1.0, 15))


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def tau_curve(fit, x, alphas, n_samples: int = 100, seed: int = 0) -> list[float]:
    """Nonlinearity index at several posterior scales, reusing one sample set.

    This mirrors core.nonlinearity_index exactly (same estimator, same seed
    convention) but draws z once and rescales, so a 15-point alpha sweep costs
    one Cholesky and one output Jacobian rather than fifteen.
    """
    model = fit.model
    theta = fit.theta
    n = theta.numel()
    j_test = output_jacobian(model, x)
    f_star = model(x).reshape(-1).detach()
    L = cholesky_safe(fit.sigma)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(n_samples, n, generator=gen)
    unit = z @ L.T
    params = list(model.parameters())
    taus: list[float] = []
    with torch.no_grad():
        for a in alphas:
            delta = unit * math.sqrt(a)
            lin = delta @ j_test.T
            nl = torch.empty(n_samples, x.shape[0])
            for i in range(n_samples):
                vector_to_parameters(theta + delta[i], params)
                nl[i] = model(x).reshape(-1)
            vector_to_parameters(theta, params)
            e_nl = torch.linalg.norm(nl - f_star - lin, dim=1).mean()
            e_lin = torch.linalg.norm(lin, dim=1).mean()
            taus.append(float(e_nl / e_lin))
    return taus


def crossing(alphas, taus) -> float:
    """Interpolate the alpha where tau = 1 on a log-log grid."""
    la, lt = np.log(alphas), np.log(np.asarray(taus))
    for i in range(len(la) - 1):
        if (lt[i] - 0.0) * (lt[i + 1] - 0.0) <= 0.0:
            frac = (0.0 - lt[i]) / (lt[i + 1] - lt[i])
            return float(np.exp(la[i] + frac * (la[i + 1] - la[i])))
    return float("nan")


def local_slope(alphas, taus, lo: float = 0.2, hi: float = 5.0) -> float:
    """Slope of log tau vs log alpha near the crossing."""
    a = np.asarray(alphas, dtype=float)
    t = np.asarray(taus, dtype=float)
    m = (t >= lo) & (t <= hi)
    if m.sum() < 3:
        m = np.ones_like(t, dtype=bool)
    return float(np.polyfit(np.log(a[m]), np.log(t[m]), 1)[0])


def measure(fit, x, p, dim: int, seed: int) -> dict:
    kap = kappa_from_sweep(
        fit, x, alphas=ALPHAS_KAPPA, n_samples=200, seed=seed + 8)
    taus = tau_curve(fit, x, ALPHAS_FINE, n_samples=100, seed=seed + 9)
    a_meas = crossing(ALPHAS_FINE, taus)
    a_pred = 1.0 / kap["kappa"] ** 2
    spec = spectrum_stats(fit.j_res)
    if dim == 1:
        residual = lambda m: weighted_residual(m, p)  # noqa: E731
        exact = p.exact(X1.numpy().ravel())
    else:
        residual = lambda m: weighted_residual_2d(m, p)  # noqa: E731
        exact = p.exact(X2.numpy())
    sig = float(np.sqrt(np.mean(exact ** 2)))
    pc = ppc_stats(fit, residual, n_samples=60, seed=seed + 5)
    return {
        "signal_rms": sig,
        "fit_over_signal": fit.max_err / sig,
        "rmse_over_signal": fit.rmse / sig,
        "kappa": kap["kappa"],
        "kappa_slope": kap["slope"],
        "alpha_star_fit": a_pred,
        "alpha_star_measured": a_meas,
        "validity_ratio": a_meas / a_pred if a_pred > 0 else float("nan"),
        "tau_slope_local": local_slope(ALPHAS_FINE, taus),
        "taus_fine": taus,
        "ppc": pc["mean_chi2_per_dof"],
        "rank_1e8": spec["rank_1e8"],
        "participation_ratio": spec["participation_ratio"],
        "decay_per_index": spec["decay_per_index"],
        "n_params": fit.n_params,
        "n_residual_rows": int(fit.j_res.shape[0]),
    }


def one(cfg: tuple) -> dict:
    (part, dim, seed, sigma_prior, width, n_int,
     optimizer, regime, steps, lbfgs_iters) = cfg
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)

    if dim == 1:
        p = Problem(sigma_prior=sigma_prior, seed=seed, n_int=n_int)
        fit = train_pinn(p, (width, width), steps=steps,
                         optimizer=optimizer, lbfgs_iters=lbfgs_iters)
        base = measure(fit, X1, p, 1, seed)
    else:
        p = Problem2D(n_int=n_int, n_bc=40, sigma_prior=sigma_prior,
                      seed=seed, mode=1)
        fit = train_pinn_2d(p, (width, width), steps=steps,
                            optimizer=optimizer, lbfgs_iters=lbfgs_iters)
        base = measure(fit, X2, p, 2, seed)

    return {
        "part": part,
        "dim": dim,
        "seed": seed,
        "sigma_prior": sigma_prior,
        "width": width,
        "n_int": n_int,
        "optimizer": optimizer,
        "regime": regime,
        "steps": steps,
        "lbfgs_iters": lbfgs_iters,
        **base,
    }


# --------------------------------------------------------------------------
# OLS with HC3, t intervals, VIF, Cook's distance, leave-one-out
# --------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    maxit, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_ppf(p: float, df: int) -> float:
    lo, hi = -80.0, 80.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


PREDICTORS = {
    "log_sigma": ("log sigma_prior", lambda r: math.log(r["sigma_prior"])),
    "log_np": ("log n_p", lambda r: math.log(r["n_params"])),
    "log_nint": ("log N_int", lambda r: math.log(r["n_int"])),
    "log_fit": ("log E_fit", lambda r: math.log(r["fit_over_signal"])),
    "log_width": ("log width", lambda r: math.log(r["width"])),
    "ntk": ("NTK regime", lambda r: 1.0 if r["regime"] == "ntk" else 0.0),
    "lbfgs": ("L-BFGS", lambda r: 1.0 if r["optimizer"] == "lbfgs" else 0.0),
    "dim2": ("2D", lambda r: 1.0 if r["dim"] == 2 else 0.0),
}


def _rows_for(rows, **cond):
    out = []
    for r in rows:
        if all(r[k] == v for k, v in cond.items()):
            out.append(r)
    return out


def ols(rows: list[dict], keys: list[str], label: str) -> dict:
    y = np.array([math.log(r["kappa"]) for r in rows])
    cols = [np.array([PREDICTORS[k][1](r) for r in rows]) for k in keys]
    X = np.column_stack([np.ones(len(rows))] + cols)
    names = ["intercept"] + [PREDICTORS[k][0] for k in keys]
    n, k = X.shape
    if n <= k:
        return {"label": label, "n": n, "k": k,
                "insufficient": True,
                "note": "n <= k; no residual degrees of freedom"}
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    fitted = X @ beta
    resid = y - fitted
    dof = n - k
    s2 = float(resid @ resid / dof)
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    u = resid / np.clip(1.0 - h, 1e-12, None)
    meat = (X * (u ** 2)[:, None]).T @ X
    cov_hc3 = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov_hc3), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        tvals = beta / np.where(se > 0.0, se, np.nan)
    pvals = np.array([2.0 * (1.0 - t_cdf(abs(t), dof)) for t in tvals])
    tcrit = t_ppf(0.975, dof)
    ci = np.column_stack([beta - tcrit * se, beta + tcrit * se])
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    adj = 1.0 - (1.0 - r2) * (n - 1) / dof

    # predictor correlation and VIF
    corr = np.corrcoef(X[:, 1:], rowvar=False) if k > 2 else np.array([[1.0]])
    corr = np.atleast_2d(corr)
    vif = {}
    for j in range(1, k):
        others = np.column_stack([np.ones(n)] + [X[:, i] for i in range(1, k) if i != j])
        bj = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        rj = X[:, j] - others @ bj
        r2j = 1.0 - float(rj @ rj) / float(((X[:, j] - X[:, j].mean()) ** 2).sum())
        vif[names[j]] = 1.0 / max(1.0 - r2j, 1e-12)

    # residual shape
    sd = math.sqrt(s2)
    std_resid = resid / (sd * np.sqrt(np.clip(1.0 - h, 1e-12, None)))
    z = (std_resid - std_resid.mean()) / max(std_resid.std(ddof=1), 1e-12)
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4) - 3.0)
    dw = float(np.sum(np.diff(resid) ** 2) / max(np.sum(resid ** 2), 1e-12))

    # Cook's distance and leave-one-out
    cooks = (resid ** 2 / (k * s2)) * h / np.clip((1.0 - h) ** 2, 1e-12, None)
    loo = {}
    for j, name in enumerate(names):
        deltas, betas = [], []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            bi = np.linalg.lstsq(X[mask], y[mask], rcond=None)[0]
            betas.append(bi[j])
            deltas.append(abs(bi[j] - beta[j]))
        betas = np.asarray(betas)
        loo[name] = {
            "max_abs_delta": float(max(deltas)),
            "argmax_row": int(np.argmax(deltas)),
            "jackknife_se": float(math.sqrt((n - 1) / n * np.sum((betas - betas.mean()) ** 2))),
        }

    out = {
        "label": label,
        "n": n,
        "k": k,
        "dof": dof,
        "predictors": names,
        "beta": {name: float(v) for name, v in zip(names, beta)},
        "se_hc3": {name: float(v) for name, v in zip(names, se)},
        "t": {name: float(v) for name, v in zip(names, tvals)},
        "p": {name: float(v) for name, v in zip(names, pvals)},
        "ci95": {name: [float(ci[i, 0]), float(ci[i, 1])]
                 for i, name in enumerate(names)},
        "r2": float(r2),
        "adj_r2": float(adj),
        "resid_sd": sd,
        "corr_labels": names[1:],
        "corr": corr.tolist(),
        "vif": vif,
        "resid": {
            "sharpio_like_skew": skew,
            "excess_kurtosis": kurt,
            "max_abs_std": float(np.max(np.abs(std_resid))),
            "durbin_watson": dw,
        },
        "cooks": {
            "max": float(np.max(cooks)),
            "argmax_row": int(np.argmax(cooks)),
            "n_above_4_over_n": int((cooks > 4.0 / n).sum()),
            "threshold": 4.0 / n,
        },
        "leave_one_out": loo,
        "residuals": [float(v) for v in resid],
        "fitted": [float(v) for v in fitted],
        "std_residuals": [float(v) for v in std_resid],
        "cooks_distance": [float(v) for v in cooks],
        "row_seeds": [int(r["seed"]) for r in rows],
        "row_sigma": [float(r["sigma_prior"]) for r in rows],
    }
    if "log sigma_prior" in names:
        j = names.index("log sigma_prior")
        delta = beta[j] - 2.0
        tt = delta / se[j]
        out["gamma_sigma_equals_2"] = {
            "estimate": float(beta[j]),
            "se": float(se[j]),
            "difference": float(delta),
            "t": float(tt),
            "p": float(2.0 * (1.0 - t_cdf(abs(tt), dof))),
            "ci95": [float(beta[j] - tcrit * se[j]),
                     float(beta[j] + tcrit * se[j])],
            "contains_2": bool(ci[j, 0] <= 2.0 <= ci[j, 1]),
        }
    if "log E_fit" in names:
        j = names.index("log E_fit")
        out["fit_quality_test"] = {
            "estimate": float(beta[j]),
            "se": float(se[j]),
            "ci95": [float(ci[j, 0]), float(ci[j, 1])],
            "p": float(pvals[j]),
            "corr_with_log_sigma": float(
                np.corrcoef(X[:, names.index("log sigma_prior")], X[:, j])[0, 1])
            if "log sigma_prior" in names else float("nan"),
            "vif": float(vif.get("log E_fit", float("nan"))),
            "substantially_negative": bool(ci[j, 1] < -0.10),
            "note": ("Q6-C: does the apparent fit-quality dependence survive "
                     "after controlling for prior scale?"),
        }
    return out


def config_means(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["part"], r["dim"], r["sigma_prior"], r["width"], r["n_int"],
               r["optimizer"], r["regime"])
        groups.setdefault(key, []).append(r)
    out = []
    for rs in groups.values():
        m = dict(rs[0])
        m["seed"] = -1
        for key in ("fit_over_signal", "rmse_over_signal", "kappa",
                    "kappa_slope", "alpha_star_fit", "alpha_star_measured",
                    "validity_ratio", "tau_slope_local", "ppc"):
            vals = [r[key] for r in rs if math.isfinite(r[key])]
            m[key] = float(np.mean(vals)) if vals else float("nan")
        out.append(m)
    return out


# --------------------------------------------------------------------------
# Validity-radius summary
# --------------------------------------------------------------------------


def validity_summary(rows: list[dict], label: str) -> dict:
    rr = [r for r in rows if math.isfinite(r["validity_ratio"])]
    if len(rr) < 3:
        return {"label": label, "n": len(rr)}
    ratios = np.array([r["validity_ratio"] for r in rr])
    lk = np.log([r["kappa"] for r in rr])
    la = np.log([r["alpha_star_measured"] for r in rr])
    slope, intercept = np.polyfit(lk, la, 1)
    X = np.column_stack([np.ones(len(lk)), lk])
    resid = la - (intercept + slope * lk)
    n, k = X.shape
    s2 = float(resid @ resid / (n - k))
    xtx_inv = np.linalg.inv(X.T @ X)
    se_slope = math.sqrt(s2 * xtx_inv[1, 1])
    dof = n - k
    tcrit = t_ppf(0.975, dof)
    lr = np.log(ratios)
    rslope, rinter = np.polyfit(lk, lr, 1)
    rresid = lr - (rinter + rslope * lk)
    rs2 = float(rresid @ rresid / dof)
    rse = math.sqrt(max(rs2 * xtx_inv[1, 1], 0.0))
    return {
        "label": label,
        "n": int(n),
        "ratio_mean": float(ratios.mean()),
        "ratio_median": float(np.median(ratios)),
        "ratio_sd": float(ratios.std(ddof=1)) if n > 1 else float("nan"),
        "ratio_min": float(ratios.min()),
        "ratio_max": float(ratios.max()),
        "fraction_within_10pct": float(np.mean(np.abs(ratios - 1) <= 0.10)),
        "fraction_within_20pct": float(np.mean(np.abs(ratios - 1) <= 0.20)),
        "log_alpha_vs_log_kappa_slope": float(slope),
        "slope_se": float(se_slope),
        "slope_ci95": [float(slope - tcrit * se_slope),
                       float(slope + tcrit * se_slope)],
        "slope_equals_minus2_p": float(2.0 * (1.0 - t_cdf(
            abs((slope + 2.0) / se_slope), dof))),
        # Systematic drift of the measured/predicted ratio with kappa.
        "ratio_vs_kappa_slope": float(rslope),
        "ratio_vs_kappa_se": float(rse),
        "tau_slope_mean": float(np.mean([r["tau_slope_local"] for r in rr])),
        "tau_slope_sd": float(np.std([r["tau_slope_local"] for r in rr], ddof=1)),
    }


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------


def build_configs(a) -> list[tuple]:
    cfgs: list[tuple] = []
    mseeds = a.seeds if a.matched_seeds is None else a.matched_seeds
    for seed in range(mseeds):
        for sp in a.matched_sigmas:
            cfgs.append(("matched", 1, seed, sp, 16, 120, "adam", "fixed",
                         a.steps, a.lbfgs_iters))
    for seed in range(a.seeds):
        for w in a.widths:
            for n in a.nints:
                for sp in a.factorial_sigmas:
                    cfgs.append(("factorial", 1, seed, sp, w, n, "adam", "fixed",
                                 a.steps, a.lbfgs_iters))
        for w in a.param_widths:
            for regime in ("fixed", "ntk"):
                sp = 0.2 if regime == "fixed" else 0.2 * math.sqrt(16.0 / w)
                # At w=16 the NTK prior scale equals the fixed one, so the
                # cell would duplicate the fixed run exactly.
                if regime == "ntk" and abs(sp - 0.2) < 1e-12:
                    continue
                cfgs.append(("param", 1, seed, sp, w, 120, "adam", regime,
                             a.param_steps, a.lbfgs_iters))
        for opt in ("adam", "lbfgs"):
            for sp in a.optim_sigmas:
                cfgs.append(("optim", 1, seed, sp, 16, 120, opt, "fixed",
                             a.steps, a.lbfgs_iters))
    for seed in a.dim2_seeds:
        for sp in a.factorial_sigmas:
            cfgs.append(("dim2", 2, seed, sp, 16, 20, "adam+lbfgs", "fixed",
                         a.dim2_steps, a.dim2_lbfgs))
    return cfgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3,
                    help="seeds per cell for factorial/param/optim")
    ap.add_argument("--matched-seeds", type=int, default=5,
                    help="seeds for the matched sweep")
    ap.add_argument("--matched-sigmas", type=float, nargs="+",
                    default=[0.05, 0.1, 0.2, 0.4, 0.8])
    ap.add_argument("--factorial-sigmas", type=float, nargs="+",
                    default=[0.1, 0.2, 0.4])
    ap.add_argument("--optim-sigmas", type=float, nargs="+",
                    default=[0.1, 0.2, 0.4])
    ap.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--nints", type=int, nargs="+", default=[60, 120, 240])
    ap.add_argument("--param-widths", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--dim2-seeds", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--param-steps", type=int, default=4000)
    ap.add_argument("--dim2-steps", type=int, default=2000)
    ap.add_argument("--lbfgs-iters", type=int, default=1000)
    ap.add_argument("--dim2-lbfgs", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="q6_scaling.json")
    a = ap.parse_args()

    cfgs = build_configs(a)
    print(f"Q6: {len(cfgs)} runs, {a.workers} workers", flush=True)
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(one, cfgs)):
            rows.append(r)
            print(f"  {i + 1:3d}/{len(cfgs)}  {r['part']:9s} seed={r['seed']} "
                  f"sp={r['sigma_prior']:.3f} w={r['width']:2d} n={r['n_int']:3d} "
                  f"fit={r['fit_over_signal']:7.3f} kappa={r['kappa']:8.2f} "
                  f"a*ratio={r['validity_ratio']:6.3f}", flush=True)

    reg: dict[str, dict] = {}
    matched = _rows_for(rows, part="matched")
    reg["matched_sigma"] = ols(matched, ["log_sigma"], "matched: log kappa ~ log sigma")
    reg["matched_sigma_configmeans"] = ols(
        config_means(matched), ["log_sigma"], "matched (seed means): log kappa ~ log sigma")

    fac = _rows_for(rows, part="factorial")
    for w in a.widths:
        for n in a.nints:
            cell = [r for r in fac if r["width"] == w and r["n_int"] == n]
            reg[f"factorial_w{w}_n{n}"] = ols(
                cell, ["log_sigma"], f"factorial cell w={w}, n_int={n}")
    reg["factorial_sigma"] = ols(fac, ["log_sigma"], "factorial: log kappa ~ log sigma")
    reg["factorial_sigma_np_nint"] = ols(
        fac, ["log_sigma", "log_np", "log_nint"],
        "factorial: + log n_p + log N_int")
    reg["factorial_full"] = ols(
        fac, ["log_sigma", "log_np", "log_nint", "log_fit"],
        "factorial: + log E_fit")
    reg["factorial_full_configmeans"] = ols(
        config_means(fac), ["log_sigma", "log_np", "log_nint", "log_fit"],
        "factorial (seed means): + log E_fit")

    opt = _rows_for(rows, part="optim")
    reg["optim_adam"] = ols(_rows_for(opt, optimizer="adam"), ["log_sigma"],
                            "optim Adam: log kappa ~ log sigma")
    reg["optim_lbfgs"] = ols(_rows_for(opt, optimizer="lbfgs"), ["log_sigma"],
                             "optim L-BFGS: log kappa ~ log sigma")
    reg["optim_pooled"] = ols(opt, ["log_sigma", "lbfgs", "log_fit"],
                              "optim: + L-BFGS + log E_fit")

    par = _rows_for(rows, part="param")
    reg["param_fixed_width"] = ols(_rows_for(par, regime="fixed"), ["log_width"],
                                   "param fixed: log kappa ~ log width")
    reg["param_ntk_width"] = ols(_rows_for(par, regime="ntk"), ["log_width"],
                                 "param NTK: log kappa ~ log width")
    reg["param_pooled"] = ols(par, ["log_sigma", "log_np", "ntk", "log_fit"],
                              "param: log sigma + log n_p + NTK + log E_fit")

    d2 = _rows_for(rows, part="dim2")
    reg["dim2_sigma"] = ols(d2, ["log_sigma"], "2D: log kappa ~ log sigma")

    # Dimension and collocation are confounded (all 2D runs use n_int=20), so
    # N_int is dropped from this diagnostic rather than fitted as a separator.
    pooled_1d2d = matched + d2
    reg["pooled_1d2d_diagnostic"] = ols(
        pooled_1d2d, ["log_sigma", "log_np", "log_fit", "dim2"],
        "POOLED 1D+2D (diagnostic only): + dimension, no N_int")

    # Implied gamma_sigma from the two width regimes.
    bf = reg["param_fixed_width"]["beta"]["log width"]
    bn = reg["param_ntk_width"]["beta"]["log width"]
    sf = reg["param_fixed_width"]["se_hc3"]["log width"]
    sn = reg["param_ntk_width"]["se_hc3"]["log width"]
    implied = 2.0 * (bf - bn)
    implied_se = 2.0 * math.sqrt(sf ** 2 + sn ** 2)
    reg["implied_gamma_from_width_regimes"] = {
        "gamma_sigma_implied": float(implied),
        "se": float(implied_se),
        "ci95": [float(implied - 1.96 * implied_se),
                 float(implied + 1.96 * implied_se)],
        "fixed_gamma_width": float(bf),
        "ntk_gamma_width": float(bn),
        "note": ("In the NTK regime sigma_prior = 0.2 sqrt(16/w), so "
                 "gamma_w,ntk = gamma_w,fixed - gamma_sigma/2. "
                 "Solving gives gamma_sigma = 2(gamma_w,fixed - gamma_w,ntk). "
                 "The NTK slope uses widths 32 and 64 only: at w=16 the NTK "
                 "prior scale equals the fixed one, so that cell is shared."),
    }

    # Validity-radius comparison, per stratum and overall.
    val = {"overall": validity_summary(rows, "all runs")}
    for part in ("matched", "factorial", "param", "optim", "dim2"):
        val[part] = validity_summary(_rows_for(rows, part=part), part)
    for w in a.widths:
        for n in a.nints:
            cell = [r for r in fac if r["width"] == w and r["n_int"] == n]
            val[f"factorial_w{w}_n{n}"] = validity_summary(
                cell, f"factorial w={w}, n_int={n}")

    out = {
        "config": vars(a),
        "provenance": [{
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_runs": len(rows),
            "workers": a.workers,
        }],
        "rows": rows,
        "regressions": reg,
        "validity": val,
        "runtime_s": time.time() - t0,
    }
    path = OUT / a.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}  ({out['runtime_s']:.0f}s)")

    print("\n== matched prior-scale ==")
    m = reg["matched_sigma"]
    if "gamma_sigma_equals_2" in m:
        g = m["gamma_sigma_equals_2"]
        print(f"gamma_sigma = {g['estimate']:.3f} +/- {g['se']:.3f} "
              f"(95% CI {g['ci95'][0]:.3f}..{g['ci95'][1]:.3f}), "
              f"2 inside CI: {g['contains_2']}")
    print("\n== factorial ==")
    for key in ("factorial_sigma", "factorial_sigma_np_nint", "factorial_full",
                "factorial_full_configmeans"):
        r = reg[key]
        if "gamma_sigma_equals_2" not in r:
            continue
        g = r["gamma_sigma_equals_2"]
        print(f"{key:34s} gamma_sigma={g['estimate']:6.3f} +/- {g['se']:.3f} "
              f"CI[{g['ci95'][0]:.3f},{g['ci95'][1]:.3f}] R2={r['r2']:.3f}")
    print("\n== implied gamma from width regimes ==")
    im = reg["implied_gamma_from_width_regimes"]
    print(f"gamma_sigma = {im['gamma_sigma_implied']:.3f} +/- {im['se']:.3f} "
          f"CI[{im['ci95'][0]:.3f},{im['ci95'][1]:.3f}]")
    print("\n== validity radius ==")
    for key in ("overall", "matched", "factorial", "dim2"):
        v = val[key]
        if "ratio_mean" not in v:
            continue
        print(f"{key:10s} ratio mean={v['ratio_mean']:.3f} "
              f"[{v['ratio_min']:.3f},{v['ratio_max']:.3f}]  "
              f"within10%={v['fraction_within_10pct']:.2f}  "
              f"slope={v['log_alpha_vs_log_kappa_slope']:.3f} "
              f"(p(-2)={v['slope_equals_minus2_p']:.1e})")
    print("\n== fit quality after prior scale (Q6-C) ==")
    for key in ("factorial_full", "factorial_full_configmeans", "optim_pooled"):
        t = reg[key].get("fit_quality_test")
        if not t:
            continue
        print(f"{key:28s} beta_Efit={t['estimate']:+.3f} "
              f"+/-{t['se']:.3f} CI[{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}] "
              f"p={t['p']:.2f} VIF={t['vif']:.1f} "
              f"corr(sigma,fit)={t['corr_with_log_sigma']:+.2f}")
    print("\n== diagnostics (factorial, + controls) ==")
    r = reg["factorial_full"]
    if "vif" in r:
        print("VIF:", {k: round(v, 2) for k, v in r["vif"].items()})
        print("max Cook's D:", round(r["cooks"]["max"], 3),
              "threshold:", round(r["cooks"]["threshold"], 3))


if __name__ == "__main__":
    main()
