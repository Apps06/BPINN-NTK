"""Figures from experiments/results/study_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).resolve().parent / "results"
DATA = json.loads((RES / "study_results.json").read_text())
Q1 = json.loads((RES / "second_order_results.json").read_text())
SPEC = json.loads((RES / "diag_rank.json").read_text())


def fig_validity_radius(d):
    rows = d["part_c"]
    alpha = [r["alpha"] for r in rows]
    tau = [r["tau"] for r in rows]
    err = [r["cov_rel_err"] for r in rows]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(alpha, tau, "o-", lw=1.6, label="measured")
    slope, intercept = np.polyfit(np.log(alpha), np.log(tau), 1)
    aa = np.array(alpha)
    ax[0].loglog(aa, np.exp(intercept) * aa ** slope, "k--", lw=1.0,
                 label=rf"fit: $\tau\propto\alpha^{{{slope:.3f}}}$")
    ax[0].axhline(1.0, color="crimson", ls="--", lw=1.2, label=r"$\tau=1$")
    ax[0].set_xlabel(r"posterior scale $\alpha$  ($\Sigma_\alpha=\alpha\Sigma$)")
    ax[0].set_ylabel(r"nonlinearity index $\tau(\alpha)$")
    ax[0].set_title(r"$\tau(\alpha)=\kappa\sqrt{\alpha}$,  $\alpha^*=\kappa^{-2}$")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(True, which="both", alpha=0.25)

    ax[1].loglog(alpha, err, "s-", color="darkorange", lw=1.6)
    ax[1].set_xlabel(r"posterior scale $\alpha$")
    ax[1].set_ylabel(r"$\|C_{\rm nl}-\alpha J\Sigma J^\top\|_F/\|\alpha J\Sigma J^\top\|_F$")
    ax[1].set_title("Covariance error of the linearised push-forward")
    ax[1].grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig1_validity_radius.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_contraction(d):
    rows = d["part_b"]
    widths = sorted({tuple(r["widths"]) for r in rows})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    for w in widths:
        sub = sorted([r for r in rows if tuple(r["widths"]) == w], key=lambda r: r["sigma_prior"])
        sp = [r["sigma_prior"] for r in sub]
        ax[0].loglog(sp, [r["tau"] for r in sub], "o-", lw=1.6, label=f"{w[0]}x{w[1]}")
        ax[1].loglog(sp, [r["nl_std_over_signal"] for r in sub], "o--", lw=1.4,
                     label=f"{w[0]}x{w[1]} nonlinear")
        ax[1].loglog(sp, [r["post_std_over_signal"] for r in sub], "o-", lw=1.2,
                     label=f"{w[0]}x{w[1]} linearised")

    ax[0].axhline(1.0, color="crimson", ls="--", lw=1.2, label=r"$\tau=1$")
    ax[0].set_xlabel(r"prior scale $\sigma_{\rm prior}$")
    ax[0].set_ylabel(r"$\tau$ at nominal posterior")
    ax[0].set_title("Larger prior -> more nonlinear")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(True, which="both", alpha=0.25)

    ax[1].axhline(1.0, color="grey", ls=":", lw=1.0)
    ax[1].set_xlabel(r"prior scale $\sigma_{\rm prior}$")
    ax[1].set_ylabel("predictive std / signal RMS")
    ax[1].set_title("Linearised vs nonlinear predictive width")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig2_contraction.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_reliability(d):
    runs = d.get("part_d", [])
    if not runs:
        return
    nominal = np.array([0.5, 0.8, 0.95])
    colors = {"laplace": "#1f77b4", "nonlinear": "#d62728", "raw_ntk": "#7f7f7f"}
    labels = {"laplace": "Laplace / $J\\Sigma J^\\top$",
              "nonlinear": "nonlinear push-forward",
              "raw_ntk": "raw NTK"}

    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 4.0), squeeze=False)
    for ax, run in zip(axes[0], runs):
        ax.plot([0, 1], [0, 1], color="k", ls=":", lw=1, label="ideal")
        for m, col in colors.items():
            cov = [run["methods"][m]["coverage"][str(q)] if str(q) in run["methods"][m]["coverage"]
                   else run["methods"][m]["coverage"][q] for q in nominal]
            ax.plot(nominal, cov, "o-", color=col, lw=1.6, ms=5, label=labels[m])
        ax.set_xlim(0.4, 1.0)
        ax.set_ylim(0.4, 1.02)
        ax.set_title(f"$\\sigma_{{\\rm prior}}$={run['sigma_prior']:g}, "
                     f"$\\tau$={run['median_tau']:.1f}", fontsize=10)
        ax.set_xlabel("nominal coverage")
        ax.set_ylabel("empirical coverage")
        ax.grid(alpha=0.25)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Reliability of predictive intervals (noisy held-out data)")
    fig.tight_layout()
    fig.savefig(RES / "fig3_reliability.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_ppc(d):
    rows = d.get("part_e", [])
    if not rows:
        return
    alpha = [r["alpha"] for r in rows]
    mean = [r["mean_chi2_per_dof"] for r in rows]
    mapv = rows[0]["map_chi2_per_dof"]

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.loglog(alpha, mean, "o-", lw=1.7, label="mean over posterior draws")
    ax.axhline(1.0, color="crimson", ls="--", lw=1.2, label="calibrated ($\\chi^2/\\mathrm{dof}=1$)")
    ax.axhline(mapv, color="grey", ls=":", lw=1.2, label=f"MAP ({mapv:.2g}, over-fit)")
    ax.set_xlabel(r"posterior scale $\alpha$")
    ax.set_ylabel(r"$\mathbb{E}\,\|r\|^2/\mathrm{dof}$")
    ax.set_title("Posterior predictive check on the PDE residual")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RES / "fig4_ppc.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_second_order(q1, spec):
    mech = q1.get("mechanism", [])
    if not mech:
        return
    priors = sorted({r["sigma_prior"] for r in mech})
    colors = {priors[0]: "#1f77b4", priors[-1]: "#d62728"}

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.0))

    for sp in priors:
        sub = sorted([r for r in mech if r["sigma_prior"] == sp], key=lambda r: r["alpha"])
        a = [r["alpha"] for r in sub]
        ax[0].loglog(a, [r["tau_1st"] for r in sub], "o-", color=colors[sp],
                     lw=1.6, label=rf"$\tau_1$, $\sigma_p$={sp:g}")
        ax[0].loglog(a, [r["tau_2nd"] for r in sub], "s--", color=colors[sp],
                     lw=1.4, label=rf"$\tau_2$, $\sigma_p$={sp:g}")
        ax[1].loglog(a, [r["cov_err_1st"] for r in sub], "o-", color=colors[sp],
                     lw=1.6, label=rf"1st, $\sigma_p$={sp:g}")
        ax[1].loglog(a, [r["cov_err_2nd"] for r in sub], "s--", color=colors[sp],
                     lw=1.4, label=rf"2nd, $\sigma_p$={sp:g}")

    aa = np.array(sorted({r["alpha"] for r in mech}))
    ax[0].loglog(aa, aa ** 0.5, "k:", lw=1.0, label=r"$\alpha^{1/2}$")
    ax[0].loglog(aa, aa ** 1.0, "k-.", lw=1.0, label=r"$\alpha^{1}$")
    ax[0].set_xlabel(r"posterior scale $\alpha$")
    ax[0].set_ylabel(r"nonlinearity index $\tau_k$")
    ax[0].set_title(r"each order buys half a power of $\alpha$")
    ax[0].legend(frameon=False, fontsize=7, ncol=1)
    ax[0].grid(True, which="both", alpha=0.25)

    ax[1].axhline(1.0, color="crimson", ls="--", lw=1.0)
    ax[1].set_xlabel(r"posterior scale $\alpha$")
    ax[1].set_ylabel(r"$\|C-C_{\rm exact}\|_F/\|C_{\rm exact}\|_F$")
    ax[1].set_title("Covariance error vs exact push-forward")
    ax[1].legend(frameon=False, fontsize=7)
    ax[1].grid(True, which="both", alpha=0.25)

    for rec in spec:
        if rec["tag"].startswith("trained"):
            label = rec["tag"].replace("trained ", "").replace("=", " = ")
            ax[2].semilogy(np.arange(1, len(rec["spectrum_top22"]) + 1),
                           rec["spectrum_top22"], "o-", ms=3, lw=1.3, label=label)
    ax[2].set_xlabel("singular-value index")
    ax[2].set_ylabel(r"$s_i/s_0$")
    ax[2].set_title("Residual Jacobian: geometric decay, no cliff")
    ax[2].legend(frameon=False, fontsize=7)
    ax[2].grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig5_second_order.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_validity_radius(DATA)
    fig_contraction(DATA)
    fig_reliability(DATA)
    fig_ppc(DATA)
    fig_second_order(Q1, SPEC)
    print("wrote", sorted(p.name for p in RES.glob("fig*.png")))
