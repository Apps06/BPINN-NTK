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


def _load(name: str):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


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


def fig_robustness(q2, q3, q4, q11):
    """One panel per generalisation axis: seed/optimiser, prior scaling,
    architecture, dimension."""
    if not all((q2, q3, q4, q11)):
        return

    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.0))

    # A: Q2, kappa by seed and optimiser
    colors = {"adam": "#1f77b4", "lbfgs": "#d62728"}
    for opt in ("adam", "lbfgs"):
        sub = [r for r in q2["rows"] if r["optimizer"] == opt]
        ax[0, 0].plot([r["seed"] for r in sub], [r["kappa"] for r in sub],
                      "o-", color=colors[opt], lw=1.5, label=opt.upper())
        med = np.median([r["kappa"] for r in sub])
        ax[0, 0].axhline(med, color=colors[opt], ls=":", lw=0.9)
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xticks(sorted({r["seed"] for r in q2["rows"]}))
    ax[0, 0].set_xlabel("random seed")
    ax[0, 0].set_ylabel(r"$\kappa$")
    ax[0, 0].set_title("Q2: seeds and optimisers")
    ax[0, 0].legend(frameon=False, fontsize=8)
    ax[0, 0].grid(True, which="both", alpha=0.25)

    # B: Q3, kappa vs width under fixed and NTK prior scaling
    for regime, col in (("fixed", "#1f77b4"), ("ntk", "#2ca02c")):
        sub = sorted([r for r in q3["rows"] if r["regime"] == regime],
                     key=lambda r: r["width"])
        ax[0, 1].plot([r["width"] for r in sub], [r["kappa"] for r in sub],
                      "o-", color=col, lw=1.5,
                      label=r"fixed $\sigma_p$" if regime == "fixed"
                      else r"$\sigma_p \propto 1/\sqrt{\rm fan\ in}$")
        for r in sub:
            ax[0, 1].annotate(f"{100 * r['fit_over_signal']:.2f}%",
                              (r["width"], r["kappa"]), fontsize=7,
                              xytext=(3, 4), textcoords="offset points")
    ax[0, 1].set_xscale("log", base=2)
    ax[0, 1].set_yscale("log")
    ax[0, 1].margins(y=0.14)
    ax[0, 1].set_xlabel("hidden width")
    ax[0, 1].set_ylabel(r"$\kappa$")
    ax[0, 1].set_title(r"Q3: prior scaling (labels = fit error / signal)")
    ax[0, 1].legend(frameon=False, fontsize=8)
    ax[0, 1].grid(True, which="both", alpha=0.25)

    # C: Q4, kappa for tanh vs Fourier features.
    # Scatter, not bars: on a log axis a bar chart implies a zero baseline
    # and exaggerates differences between values that all sit near 70-90.
    rows4 = sorted(q4["rows"], key=lambda r: (r["arch"] != "tanh",
                                              r["n_features"], r["feature_scale"]))
    labels = ["tanh" if r["arch"] == "tanh"
              else f"FF {r['n_features']}\ns={r['feature_scale']:g}" for r in rows4]
    idx = np.arange(len(rows4))
    kap = [r["kappa"] for r in rows4]
    pr = [r["participation_ratio"] for r in rows4]
    cols = ["#7f7f7f" if r["arch"] == "tanh" else "#9467bd" for r in rows4]
    ax[1, 0].scatter(idx, kap, s=90, c=cols, zorder=3)
    for i, (k, p) in enumerate(zip(kap, pr)):
        ax[1, 0].annotate(f"PR {p:.1f}", (i, k), fontsize=7,
                          xytext=(0, 7), textcoords="offset points", ha="center")
    ax[1, 0].axhline(np.median(kap), color="grey", ls=":", lw=0.9)
    ax[1, 0].set_ylim(0.9 * min(kap), 1.08 * max(kap))
    ax[1, 0].set_xticks(idx)
    ax[1, 0].set_xticklabels(labels, fontsize=7)
    ax[1, 0].set_ylabel(r"$\kappa$")
    ax[1, 0].set_title("Q4: tanh MLP vs Fourier features (log y)")
    ax[1, 0].set_yscale("log")
    ax[1, 0].grid(True, which="both", axis="y", alpha=0.25)

    # D: Q11, rank and PR vs 2D mode.
    # k=4 is underfit (1.6x signal); plot it as an open marker and break the
    # line so it cannot be read as an asymptotic point.
    resolved = [r for r in q11["rows"] if r["mode"] in (1, 2)]
    underfit = [r for r in q11["rows"] if r["mode"] not in (1, 2)]
    ax2 = ax[1, 1].twinx()
    ax[1, 1].plot([r["mode"] for r in resolved], [r["rank_1e8"] for r in resolved],
                  "o-", color="#1f77b4", lw=1.5, label="rank @1e-8 (resolved)")
    ax2.plot([r["mode"] for r in resolved],
             [r["participation_ratio"] for r in resolved],
             "s--", color="#ff7f0e", lw=1.4, label="participation ratio (resolved)")
    for r in underfit:
        ax[1, 1].plot(r["mode"], r["rank_1e8"], "o", mfc="white", mec="#1f77b4",
                      ms=8, mew=1.5, zorder=4)
        ax2.plot(r["mode"], r["participation_ratio"], "s", mfc="white",
                 mec="#ff7f0e", ms=8, mew=1.5, zorder=4)
        ax[1, 1].annotate(f"underfit\nfit {r['fit_over_signal']:.2f}×",
                          (r["mode"], r["rank_1e8"]), fontsize=7,
                          xytext=(-8, -28), textcoords="offset points", ha="right")
    for r in resolved:
        ax[1, 1].annotate(f"fit {r['fit_over_signal']:.2f}×",
                          (r["mode"], r["rank_1e8"]), fontsize=7,
                          xytext=(4, -12), textcoords="offset points")
    ax[1, 1].set_xlabel("2D spatial mode k")
    ax[1, 1].set_ylabel("rank @1e-8", color="#1f77b4")
    ax2.set_ylabel("participation ratio", color="#ff7f0e")
    ax[1, 1].set_title("Q11: 2D Poisson (open = underfit, not asymptotic)")
    ax[1, 1].grid(True, which="both", alpha=0.25)
    h1, l1 = ax[1, 1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1, 1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(RES / "fig6_robustness.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_q9_prior(q9, q9_2d):
    """Q9: a valid data-independent prior reaches the null space, partially.

    Panels:
      A. PPC vs fit error for every prior (the trade-off).
      B. 1st-order vs exact predictive width (the over-dispersion that remains).
      C. prior vs posterior null/row variance ratio (what the prior actually
         does to the null space).
      D. 2D confirmation on the Q11 Poisson problem.
    """
    if not q9:
        return

    main = q9["main"]
    cal = q9.get("calibration", {})

    names = ["base", "u_prior", "H1_prior", "oracle", "insp1", "insp3",
             "insp10", "insp_t4", "g2", "random", "iso012"]
    pretty = {
        "base": "base", "u_prior": r"$u$ prior", "H1_prior": r"$H^1$ prior",
        "oracle": "oracle", "insp1": r"INSP $\lambda$=1",
        "insp3": r"INSP $\lambda$=3", "insp10": r"INSP $\lambda$=10",
        "insp_t4": r"Student-t INSP", "g2": "G2 inverse curvature",
        "random": "random basis", "iso012": r"iso $\sigma_p$=0.12",
    }
    colour = {
        "base": "#7f7f7f", "u_prior": "#9467bd", "H1_prior": "#c5b0d5",
        "oracle": "#111111", "insp1": "#1f77b4", "insp3": "#1f77b4",
        "insp10": "#1f77b4", "insp_t4": "#17becf", "g2": "#ff7f0e",
        "random": "#d62728", "iso012": "#8c564b",
    }
    marker = {"oracle": "s", "g2": "^", "random": "D", "iso012": "v",
              "u_prior": "P", "H1_prior": "X", "insp_t4": "*"}

    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))

    # A. PPC vs fit
    for m in names:
        r = main[m]["posterior"]
        ax[0, 0].scatter(r["max_err"]["mean"], r["ppc"],
                         s=90, color=colour[m], marker=marker.get(m, "o"),
                         zorder=3)
        ax[0, 0].annotate(pretty[m], (r["max_err"]["mean"], r["ppc"]),
                          fontsize=7, xytext=(5, 4), textcoords="offset points")
    insp = [main[m]["posterior"] for m in ("base", "insp1", "insp3", "insp10")]
    ax[0, 0].plot([r["max_err"]["mean"] for r in insp],
                  [r["ppc"] for r in insp], "-", color="#1f77b4",
                  lw=1.0, alpha=0.6, zorder=2)
    ax[0, 0].set_xscale("log")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xlabel("fit error (max abs)")
    ax[0, 0].set_ylabel(r"PPC  $\mathbb{E}\|r\|^2/\mathrm{dof}$")
    ax[0, 0].set_title("A. Every prior buys PPC at a fit cost")
    ax[0, 0].grid(True, which="both", alpha=0.25)

    # B. 1st-order vs exact predictive width
    order = sorted([m for m in cal if m in pretty],
                   key=lambda m: cal[m]["methods"]["exact"]["width95"])
    y = np.arange(len(order))
    for i, m in enumerate(order):
        w1 = cal[m]["methods"]["1st"]["width95"]
        w2 = cal[m]["methods"]["exact"]["width95"]
        ax[0, 1].plot([w1, w2], [i, i], "-", color=colour.get(m, "grey"),
                      lw=1.4, alpha=0.7, zorder=1)
        ax[0, 1].scatter(w1, i, s=55, facecolor="white", edgecolor=colour.get(m, "grey"),
                         zorder=2)
        ax[0, 1].scatter(w2, i, s=60, color=colour.get(m, "grey"), zorder=3)
    ax[0, 1].axvline(0.0042, color="#1f77b4", ls=":", lw=1.0,
                     label="first-order width (all methods)")
    ax[0, 1].set_yticks(y)
    ax[0, 1].set_yticklabels([pretty[m] for m in order], fontsize=8)
    ax[0, 1].set_xscale("log")
    ax[0, 1].set_xlabel("95% predictive width")
    ax[0, 1].set_title("B. Exact width is reduced, not fixed (filled = exact)")
    ax[0, 1].legend(frameon=False, fontsize=8, loc="lower right")
    ax[0, 1].grid(True, which="both", axis="x", alpha=0.25)

    # C. prior vs posterior null/row variance ratio
    for m in names:
        pr = main[m]["prior"]
        po = main[m]["posterior"]
        ax[1, 0].scatter(pr["prior_var_ratio"], po["post_var_ratio"],
                         s=90, color=colour[m], marker=marker.get(m, "o"),
                         zorder=3)
        ax[1, 0].annotate(pretty[m], (pr["prior_var_ratio"], po["post_var_ratio"]),
                          fontsize=7, xytext=(5, 3), textcoords="offset points")
    lim = [0.2, 2.2]
    ax[1, 0].plot(lim, lim, "k:", lw=1.0, label=r"prior $=$ posterior ratio")
    ax[1, 0].set_xlim(lim)
    ax[1, 0].set_ylim([0.5, 2.2])
    ax[1, 0].set_xlabel("prior variance  null / row")
    ax[1, 0].set_ylabel("posterior variance  null / row")
    ax[1, 0].set_title("C. Function-space priors stay at 1 (blind); INSP moves")
    ax[1, 0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1, 0].grid(alpha=0.25)

    # D. 2D confirmation
    if q9_2d:
        summ = q9_2d["summary"]
        order2 = ["base", "insp1", "insp3", "insp10", "oracle", "random", "iso012"]
        col2 = {"base": "#7f7f7f", "insp1": "#1f77b4", "insp3": "#1f77b4",
                "insp10": "#1f77b4", "oracle": "#111111",
                "random": "#d62728", "iso012": "#8c564b"}
        for m in order2:
            r = summ[m]
            ax[1, 1].scatter(r["fit_over_signal"], r["kappa"], s=90,
                             color=col2[m], marker="s" if m == "oracle" else "o",
                             zorder=3)
            ax[1, 1].annotate(pretty.get(m, m), (r["fit_over_signal"], r["kappa"]),
                              fontsize=8, xytext=(5, 3), textcoords="offset points")
        ax[1, 1].set_yscale("log")
        ax[1, 1].set_xlabel("fit error / signal")
        ax[1, 1].set_ylabel(r"$\kappa$")
        ax[1, 1].set_title("D. 2D Poisson: same trade-off, larger $\\kappa$")
        ax[1, 1].grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig7_q9_prior.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_q6_scaling(q6):
    """Q6: validate the kappa scaling law and the validity-radius relation.

    A. matched prior-scale sweep with the OLS fit.
    B. gamma_sigma across strata with 95% CIs (reference line at 2).
    C. factorial-model residuals vs fitted.
    D. normal QQ plot of those residuals.
    E. Cook's distance with the 4/n threshold.
    F. measured validity radius / (kappa^-2) for every run.
    """
    if not q6:
        return

    from statistics import NormalDist

    reg = q6["regressions"]
    rows = q6["rows"]
    fig, ax = plt.subplots(3, 2, figsize=(12.6, 13.4))
    ax = ax.ravel()

    # A. matched prior-scale sweep
    matched = [r for r in rows if r["part"] == "matched"]
    seeds = sorted({r["seed"] for r in matched})
    cmap = plt.get_cmap("tab10")
    for i, seed in enumerate(seeds):
        sub = [r for r in matched if r["seed"] == seed]
        ax[0].scatter([np.log(r["sigma_prior"]) for r in sub],
                      [np.log(r["kappa"]) for r in sub],
                      s=35, color=cmap(i % 10), label=f"seed {seed}", zorder=3)
    m = reg["matched_sigma"]
    xs = np.linspace(min(np.log(r["sigma_prior"]) for r in matched),
                     max(np.log(r["sigma_prior"]) for r in matched), 50)
    b0 = m["beta"]["intercept"]
    b1 = m["beta"]["log sigma_prior"]
    ax[0].plot(xs, b0 + b1 * xs, "k-", lw=1.6,
               label=rf"$\gamma_\sigma$={b1:.2f} "
                     rf"[{m['gamma_sigma_equals_2']['ci95'][0]:.2f}, "
                     rf"{m['gamma_sigma_equals_2']['ci95'][1]:.2f}]")
    ax[0].set_xlabel(r"$\log\sigma_{\rm prior}$")
    ax[0].set_ylabel(r"$\log\kappa$")
    ax[0].set_title("A. Matched prior-scale experiment (1D)")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].grid(alpha=0.25)

    # B. gamma_sigma across strata
    curated = [
        ("matched_sigma", r"matched"),
        ("matched_sigma_configmeans", r"matched, seed means"),
        ("factorial_sigma", r"factorial: $\sigma$ only"),
        ("factorial_sigma_np_nint", r"factorial: $+\ n_p,\ N_{\rm int}$"),
        ("factorial_full", r"factorial: $+\ E_{\rm fit}$"),
        ("factorial_full_configmeans", r"factorial, seed means"),
        ("optim_adam", r"Adam"),
        ("optim_lbfgs", r"L-BFGS"),
        ("optim_pooled", r"optimiser + $E_{\rm fit}$"),
        ("dim2_sigma", r"2D"),
        ("param_pooled", r"width/prior parameterisation"),
    ]
    items = [(lab, reg[key]) for key, lab in curated
             if key in reg and "gamma_sigma_equals_2" in reg[key]]
    y = np.arange(len(items))
    for i, (lab, r) in enumerate(items):
        g = r["gamma_sigma_equals_2"]
        ax[1].plot(g["ci95"], [i, i], "-", color="#1f77b4", lw=1.6)
        ax[1].scatter(g["estimate"], i, s=45, color="#1f77b4", zorder=3)
    # factorial cells as unlabelled small points
    cell_keys = [k for k in reg if k.startswith("factorial_w")]
    for k in cell_keys:
        if "gamma_sigma_equals_2" in reg[k]:
            g = reg[k]["gamma_sigma_equals_2"]
            ax[1].scatter(g["estimate"], -1, s=16, color="#bbbbbb", zorder=2)
    im = reg.get("implied_gamma_from_width_regimes")
    if im:
        ax[1].scatter(im["gamma_sigma_implied"], -2, s=70, marker="D",
                      color="#d62728", zorder=3)
        ax[1].plot(im["ci95"], [-2, -2], "-", color="#d62728", lw=1.4)
    labels = [lab for lab, _ in items] + \
             [f"{len(cell_keys)} factorial cells"] + ["implied by width regimes"]
    ticks = list(y) + [-1, -2]
    ax[1].set_yticks(ticks)
    ax[1].set_yticklabels(labels, fontsize=7)
    ax[1].axvline(2.0, color="crimson", ls="--", lw=1.1, label=r"$\gamma_\sigma=2$")
    ax[1].set_xlabel(r"$\gamma_\sigma$ (95% CI)")
    ax[1].set_title(r"B. Does $\gamma_\sigma\approx2$ survive controls?")
    ax[1].legend(frameon=False, fontsize=7, loc="lower right")
    ax[1].grid(alpha=0.25, axis="x")

    # C. residuals vs fitted
    r = reg["factorial_full"]
    if "fitted" in r:
        ax[2].scatter(r["fitted"], r["residuals"], s=22, color="#1f77b4")
        ax[2].axhline(0.0, color="k", ls=":", lw=1.0)
        ax[2].set_xlabel("fitted $\\log\\kappa$")
        ax[2].set_ylabel("residual")
        ax[2].set_title(r"C. Factorial residuals ($+\ \sigma, n_p, N_{\rm int}, E_{\rm fit}$)")
        ax[2].grid(alpha=0.25)

        # D. QQ plot
        sr = np.sort(np.asarray(r["std_residuals"]))
        n = len(sr)
        q = [NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)]
        ax[3].scatter(q, sr, s=22, color="#1f77b4")
        lim = [min(q[0], sr[0]) - 0.3, max(q[-1], sr[-1]) + 0.3]
        ax[3].plot(lim, lim, "k:", lw=1.0)
        ax[3].set_xlabel("normal quantile")
        ax[3].set_ylabel("standardised residual")
        ax[3].set_title("D. Residual QQ")
        ax[3].grid(alpha=0.25)

        # E. Cook's distance
        cooks = np.asarray(r["cooks_distance"])
        ax[4].bar(np.arange(len(cooks)), cooks, color="#1f77b4")
        thr = r["cooks"]["threshold"]
        ax[4].axhline(thr, color="crimson", ls="--", lw=1.0,
                      label=f"4/n = {thr:.3f}")
        ax[4].set_xlabel("observation (run)")
        ax[4].set_ylabel("Cook's distance")
        ax[4].set_title("E. Leave-one-out influence")
        ax[4].legend(frameon=False, fontsize=7)
        ax[4].grid(alpha=0.25)

    # F. validity radius vs kappa
    part_col = {"matched": "#1f77b4", "factorial": "#2ca02c",
                "param": "#9467bd", "optim": "#ff7f0e", "dim2": "#d62728"}
    for part, col in part_col.items():
        sub = [r for r in rows if r["part"] == part
               and np.isfinite(r["validity_ratio"])]
        ax[5].scatter([r["kappa"] for r in sub],
                      [r["validity_ratio"] for r in sub],
                      s=20, color=col, alpha=0.7, label=part)
    v = q6["validity"]["overall"]
    ax[5].set_xscale("log")
    ax[5].axhline(1.0, color="k", ls=":", lw=1.0)
    ax[5].axhline(v["ratio_mean"], color="crimson", ls="--", lw=1.0,
                  label=rf"mean {v['ratio_mean']:.2f}, "
                        rf"slope {v['log_alpha_vs_log_kappa_slope']:.2f}")
    ax[5].set_xlabel(r"$\kappa$")
    ax[5].set_ylabel(r"$\alpha^*_{\rm meas}/\kappa^{-2}$")
    ax[5].set_title("F. Validity radius vs the $\\kappa^{-2}$ prediction")
    ax[5].legend(frameon=False, fontsize=7, ncol=2)
    ax[5].grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig8_q6_scaling.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_hmc_and_nonlinear(q13, q12):
    if q13 is None:
        return
    settings = [s for s in ("poisson", "illposed", "underdet", "burgers")
                if s in q13["summary"]]
    methods = ["lla", "hess_lla", "rs", "mc", "laplace", "hess_nl"]
    labels = {
        "lla": "LLA (GGN)",
        "hess_lla": "LLA (Exact Hess)",
        "rs": "RS-Laplace",
        "mc": "MC-Retraction",
        "laplace": "Euclidean Laplace",
        "hess_nl": "Exact-Hess NL",
    }
    colors = {
        "lla": "#1f77b4",
        "hess_lla": "#17becf",
        "rs": "#ff7f0e",
        "mc": "#2ca02c",
        "laplace": "#d62728",
        "hess_nl": "#9467bd",
    }

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3))
    x = np.arange(len(settings))
    w = 0.13

    for i, m in enumerate(methods):
        off = (i - (len(methods) - 1) / 2) * w
        vals = [q13["summary"][s][m]["sd_ratio_vs_hmc"] for s in settings]
        ax[0].bar(x + off, vals, width=w, color=colors[m], label=labels[m])
    ax[0].axhline(1.0, color="k", ls="--", lw=1.0)
    ax[0].set_yscale("log")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(settings)
    ax[0].set_ylabel("predictive std / HMC std")
    ax[0].set_title("A. Predictive scale vs HMC ground truth")
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[0].grid(True, axis="y", which="both", alpha=0.25)

    for i, m in enumerate(methods):
        off = (i - (len(methods) - 1) / 2) * w
        vals = [q13["summary"][s][m]["cov_err_vs_hmc"] for s in settings]
        ax[1].bar(x + off, vals, width=w, color=colors[m], label=labels[m])
    ax[1].set_yscale("log")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(settings)
    ax[1].set_ylabel(r"$\|C - C_{\rm HMC}\|_F / \|C_{\rm HMC}\|_F$")
    ax[1].set_title("B. Full covariance error vs HMC")
    ax[1].grid(True, axis="y", which="both", alpha=0.25)

    ppc_methods = ["hmc", "lla", "mc", "rs", "laplace", "hess_nl"]
    ppc_colors = {"hmc": "#222222", **colors}
    ppc_labels = {"hmc": "HMC (truth)", **labels}
    for i, m in enumerate(ppc_methods):
        off = (i - (len(ppc_methods) - 1) / 2) * w
        vals = [q13["summary"][s][m]["ppc_mean"] for s in settings]
        ax[2].bar(x + off, vals, width=w, color=ppc_colors[m], label=ppc_labels[m])
    ax[2].axhline(1.0, color="k", ls="--", lw=1.0)
    ax[2].set_yscale("log")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(settings)
    ax[2].set_ylabel(r"PDE residual PPC ($\chi^2/\mathrm{dof}$)")
    ax[2].set_title("C. Physics violation (oracle-free PPC)")
    ax[2].legend(frameon=False, fontsize=7, ncol=2)
    ax[2].grid(True, axis="y", which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig9_hmc_reference.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_3d_navier_stokes_500k(q14):
    if q14 is None:
        return
    rows = q14["rows"]
    params = [r["n_params"] for r in rows]
    kappas = [r["kappa"] for r in rows]
    nl_ratios = [r["nl_over_lla_sd"] for r in rows]

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3))

    ax[0].loglog(params, kappas, "o-", color="#1f77b4", lw=1.8, label=r"$\kappa$ (pre-sat)")
    ax[0].loglog(params, nl_ratios, "s--", color="#d62728", lw=1.6,
                 label="NL / LLA std at $\\alpha=1$")
    ax[0].set_xlabel("parameter count $P$ (4-layer 3D Navier–Stokes PINN)")
    ax[0].set_ylabel("scale factor")
    ax[0].set_title(r"A. 3D Navier–Stokes ($3.4\mathrm{k} \to 508.8\mathrm{k}$ params)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(True, which="both", alpha=0.25)

    alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    for r in rows:
        ax[1].loglog(
            alphas, r["taus"], "o-", lw=1.4,
            label=f"$P={r['n_params']:,}$ (slope {r['kappa_slope']:.3f})",
        )
    ax[1].axhline(1.0, color="crimson", ls="--", lw=1.1)
    ax[1].set_xlabel(r"posterior scale $\alpha$")
    ax[1].set_ylabel(r"nonlinearity index $\tau(\alpha)$")
    ax[1].set_title(r"B. $\tau(\alpha)=\kappa\sqrt{\alpha}$ holds at $P=508{,}814$")
    ax[1].legend(frameon=False, fontsize=7)
    ax[1].grid(True, which="both", alpha=0.25)

    sm = rows[-1].get("scalable_methods", {})
    if sm:
        m_keys = ["exact_ggn", "rs_subspace", "kfac_ggn", "diag_ggn", "last_layer"]
        m_labs = ["Exact GGN\n(NL)", "Row-Space\n(NL)", "KFAC\n(NL / LLA)",
                  "Diagonal\n(NL / LLA)", "Last-Layer\n(NL=LLA)"]
        ppcs = [sm[k]["ppc_mean"] for k in m_keys]
        lla_rat = [
            1.0,
            1.0,
            sm["kfac_ggn"]["lla_sd_ratio_vs_exact_lla"],
            sm["diag_ggn"]["lla_sd_ratio_vs_exact_lla"],
            sm["last_layer"]["lla_sd_ratio_vs_exact_lla"],
        ]
        xx = np.arange(len(m_keys))
        w = 0.35
        ax[2].bar(xx - w / 2, ppcs, width=w, color="#d62728", label="3D NS PPC ($\\chi^2$/dof)")
        ax[2].bar(xx + w / 2, lla_rat, width=w, color="#1f77b4", label="LLA std / Exact LLA")
        ax[2].axhline(1.0, color="k", ls="--", lw=1.0)
        ax[2].set_yscale("log")
        ax[2].set_xticks(xx)
        ax[2].set_xticklabels(m_labs, fontsize=7.5)
        ax[2].set_ylabel("metric (log scale)")
        ax[2].set_title(f"C. Scalable approximations at $P={rows[-1]['n_params']:,}$")
        ax[2].legend(frameon=False, fontsize=7.5)
        ax[2].grid(True, axis="y", which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig10_3d_navier_stokes_500k.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_homotopy_inverse_baselines(q15):
    if q15 is None:
        return
    settings = [s for s in ("poisson", "illposed", "underdet", "burgers", "inverse_burgers")
                if s in q15["summary"]]
    s_labs = ["Poisson", "Ill-Posed", "Underdet.", "Burgers", "Inverse\nBurgers"]
    methods = ["lla", "homotopy_mc", "single_mc", "deep_ensemble", "mfvi", "laplace"]
    labels = {
        "lla": "LLA",
        "homotopy_mc": "Homotopy-MC (ours)",
        "single_mc": "Single-MC",
        "deep_ensemble": "Deep Ensemble (5)",
        "mfvi": "MFVI",
        "laplace": "Euclidean Laplace",
    }
    colors = {
        "lla": "#1f77b4",
        "homotopy_mc": "#2ca02c",
        "single_mc": "#17becf",
        "deep_ensemble": "#ff7f0e",
        "mfvi": "#9467bd",
        "laplace": "#d62728",
    }

    fig, ax = plt.subplots(1, 3, figsize=(15.2, 4.4))
    x = np.arange(len(settings))
    w = 0.13

    for i, m in enumerate(methods):
        off = (i - (len(methods) - 1) / 2) * w
        vals = [q15["summary"][s][m]["cov_err_vs_hmc"] for s in settings]
        ax[0].bar(x + off, vals, width=w, color=colors[m], label=labels[m])
    ax[0].set_yscale("log")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(s_labs, fontsize=8.5)
    ax[0].set_ylabel(r"$\|C - C_{\rm HMC}\|_F / \|C_{\rm HMC}\|_F$")
    ax[0].set_title("A. Covariance error vs HMC (lower is better)")
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[0].grid(True, axis="y", which="both", alpha=0.25)

    for i, m in enumerate(methods):
        off = (i - (len(methods) - 1) / 2) * w
        vals = [q15["summary"][s][m]["sd_ratio_vs_hmc"] for s in settings]
        ax[1].bar(x + off, vals, width=w, color=colors[m], label=labels[m])
    ax[1].axhline(1.0, color="k", ls="--", lw=1.0)
    ax[1].set_yscale("log")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(s_labs, fontsize=8.5)
    ax[1].set_ylabel("predictive std / HMC std")
    ax[1].set_title("B. Predictive scale vs HMC (1.0 = exact)")
    ax[1].grid(True, axis="y", which="both", alpha=0.25)

    ppc_m = ["hmc", "homotopy_mc", "single_mc", "deep_ensemble", "mfvi", "laplace"]
    ppc_c = {"hmc": "#222222", **colors}
    ppc_l = {"hmc": "HMC (truth)", **labels}
    for i, m in enumerate(ppc_m):
        off = (i - (len(ppc_m) - 1) / 2) * w
        vals = [q15["summary"][s][m]["ppc_mean"] for s in settings]
        ax[2].bar(x + off, vals, width=w, color=ppc_c[m], label=ppc_l[m])
    ax[2].axhline(1.0, color="k", ls="--", lw=1.0)
    ax[2].set_yscale("log")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(s_labs, fontsize=8.5)
    ax[2].set_ylabel(r"PDE residual PPC ($\chi^2/\mathrm{dof}$)")
    ax[2].set_title("C. Physics consistency (oracle-free PPC)")
    ax[2].legend(frameon=False, fontsize=7, ncol=2)
    ax[2].grid(True, axis="y", which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES / "fig11_homotopy_inverse_baselines.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_validity_radius(DATA)
    fig_contraction(DATA)
    fig_reliability(DATA)
    fig_ppc(DATA)
    fig_second_order(Q1, SPEC)
    fig_robustness(_load("q2_seeds.json"), _load("q3_ntk_scaling.json"),
                   _load("q4_fourier.json"), _load("q11_2d.json"))
    fig_q9_prior(_load("q9_non_gaussian.json"), _load("q9_2d.json"))
    fig_q6_scaling(_load("q6_scaling.json"))
    fig_hmc_and_nonlinear(_load("q13_hmc_reference.json"),
                          _load("q12_nonlinear_pde.json"))
    fig_3d_navier_stokes_500k(_load("q14_3d_navier_stokes_500k.json"))
    fig_homotopy_inverse_baselines(_load("q15_homotopy_baselines.json"))
    print("wrote", sorted(p.name for p in RES.glob("fig*.png")))
