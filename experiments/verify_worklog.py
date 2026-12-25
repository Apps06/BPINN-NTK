"""Cross-check the numbers quoted in WORKLOG.md against the JSON results."""
import json
import sys

main = json.load(open("experiments/results/study_results.json"))
low = json.load(open("experiments/results/study_results_sigmay001.json"))
q1 = json.load(open("experiments/results/second_order_results.json"))
spec = json.load(open("experiments/results/diag_rank.json"))

checks = []


def chk(label, got, want, tol=0.02):
    ok = abs(got - want) <= tol * max(abs(want), 1e-12)
    checks.append((ok, label, got, want))


# Part A
chk("E002 equivalence error ~1.13e-11", main["part_a"]["equivalence_error"], 1.131e-11, 0.05)
chk("E002 raw NTK gap", main["part_a"]["raw_ntk_rel_gap"], 1.0)

# Part B
b16 = {(round(r["sigma_prior"], 4), r["widths"][0]): r for r in main["part_b"]}
chk("E004 tau sp=0.1 w16", b16[(0.1, 16)]["tau"], 17.636, 0.01)
chk("E004 tau sp=1.0 w16", b16[(1.0, 16)]["tau"], 781.328, 0.01)
chk("E004 tau sp=0.1 w32", b16[(0.1, 32)]["tau"], 31.022, 0.01)
chk("E004 fit sp=0.01 w16", b16[(0.01, 16)]["max_err"], 0.24, 0.05)

# Part C / E006
c = {round(r["alpha"], 8): r for r in main["part_c"]}
chk("E006 tau alpha=1", c[1.0]["tau"], 74.43, 0.01)
chk("E006 tau alpha=1e-3", c[0.001]["tau"], 2.519, 0.01)

# Part E
e = {round(r["alpha"], 8): r for r in main["part_e"]}
chk("E005 chi2 alpha=1", e[1.0]["mean_chi2_per_dof"], 109, 0.02)
chk("E005 frac>10 alpha=1", e[1.0]["frac_above_10"], 0.98, 0.02)
chk("E005 chi2 alpha=1e-3", e[0.001]["mean_chi2_per_dof"], 0.08, 0.05)

# Part D main
d0 = {round(r["sigma_prior"], 4): r for r in main["part_d"]}
chk("E004 D cov95 sp=0.2 laplace", d0[0.2]["methods"]["laplace"]["coverage"]["0.95"], 0.945, 0.01)
chk("E004 D width95 sp=0.2 laplace", d0[0.2]["methods"]["laplace"]["width95"], 0.040, 0.05)

# Part D low noise
d1 = {round(r["sigma_prior"], 4): r for r in low["part_d"]}
chk("E005 low cov95 sp=0.05", d1[0.05]["methods"]["laplace"]["coverage"]["0.95"], 0.909, 0.01)
chk("E005 low cov95 sp=0.2", d1[0.2]["methods"]["laplace"]["coverage"]["0.95"], 0.929, 0.01)
chk("E005 low nl width sp=0.2", d1[0.2]["methods"]["nonlinear"]["width95"], 1.141, 0.01)

# ---------------------------------------------------------------------------
# E007 — second-order push-forward, null-space split, spectrum
# ---------------------------------------------------------------------------

mech = {(round(r["sigma_prior"], 4), round(r["alpha"], 8)): r
        for r in q1["mechanism"]}
m1 = mech[(0.2, 1.0)]
chk("E007 tau1 sp=0.2 a=1", m1["tau_1st"], 68.58, 0.01)
chk("E007 tau2 sp=0.2 a=1", m1["tau_2nd"], 25.46, 0.01)
chk("E007 cov_err1 sp=0.2 a=1", m1["cov_err_1st"], 1.00, 0.01)
chk("E007 cov_err2 sp=0.2 a=1", m1["cov_err_2nd"], 0.238, 0.01)
chk("E007 sd2/signal sp=0.2 a=1", m1["sd2_over_signal"], 3.90, 0.01)
chk("E007 sd_exact/signal sp=0.2 a=1", m1["nl_sd_over_signal"], 3.52, 0.02)
chk("E007 sd1/signal sp=0.2 a=1", m1["lin_sd_over_signal"], 0.0478, 0.02)

# tau2 exponent: decade ratios 10.0, 9.7
t2 = [mech[(0.2, a)]["tau_2nd"] for a in (0.01, 0.1, 1.0)]
chk("E007 tau2 decade ratio 1", t2[1] / t2[0], 10.0, 0.02)
chk("E007 tau2 decade ratio 2", t2[2] / t2[1], 9.7, 0.05)

# null-space decomposition
ns = {round(r["sigma_prior"], 4): r for r in q1["nullspace"]}
chk("E007 |Df| null sp=0.2", ns[0.2]["func_change_nullspace"], 1.553, 0.01)
chk("E007 |Df| row sp=0.2", ns[0.2]["func_change_rowspace"], 0.270, 0.01)
assert ns[0.2]["linear_nullspace"] < 1e-12
checks.append((True, "E007 |Jd| null sp=0.2 is 0", ns[0.2]["linear_nullspace"], 0.0))
# 86% of the function change comes from the null space
frac = ns[0.2]["func_change_nullspace"] ** 2 / (
    ns[0.2]["func_change_nullspace"] ** 2 + ns[0.2]["func_change_rowspace"] ** 2)
chk("E007 null-space share of |Df|^2 ~ 0.97", frac, 0.971, 0.02)

# calibration, 1st vs 2nd order
cal = q1["calibration"]["methods"]
chk("E007 cov50 1st", cal["1st"]["coverage"]["0.5"], 0.489, 0.01)
chk("E007 cov80 1st", cal["1st"]["coverage"]["0.8"], 0.800, 0.01)
chk("E007 cov95 1st", cal["1st"]["coverage"]["0.95"], 0.930, 0.01)
chk("E007 cov95 2nd", cal["2nd"]["coverage"]["0.95"], 1.000, 0.001)
chk("E007 width95 1st", cal["1st"]["width95"], 0.0042, 0.02)
chk("E007 width95 2nd", cal["2nd"]["width95"], 1.2906, 0.01)

# rank grid: 13-14 everywhere, independent of width and n_int
ranks = {(r["width"], r["n_int"]): r["rank_tol1e8"] for r in q1["rank"]}
for w in (8, 16, 32):
    for n in (60, 120, 300):
        assert 13 <= ranks[(w, n)] <= 14, (w, n, ranks[(w, n)])
checks.append((True, "E007 rank in 13-14 for all 9 (width,n_int)",
               float(min(ranks.values())), 13.0))

# spectrum: decay rate and participation ratio (width 16, n_int 120)
trained = [r for r in spec if r["tag"].startswith("trained")]
chk("E007 decay/index seed3", trained[0]["decay_per_index"], 0.21, 0.05)
prs = [r["participation_ratio"] for r in trained]
assert all(3.2 <= p <= 3.9 for p in prs), prs
checks.append((True, "E007 participation ratio 3.3-3.8", float(prs[0]), 3.3))
chk("E007 s[20]/s0 seed3", trained[0]["spectrum_top22"][20], 3.06e-15, 0.1)
init = next(r for r in spec if r["tag"] == "init")
chk("E007 init decay/index", init["decay_per_index"], 0.14, 0.05)

# ---------------------------------------------------------------------------
# E008 — effective dimension vs field complexity
# ---------------------------------------------------------------------------

q7 = json.load(open("experiments/results/q7_complexity.json"))
q7w32 = json.load(open("experiments/results/q7_w32.json"))
q7w64 = json.load(open("experiments/results/q7_w64.json"))


def by_mode(doc):
    return {r["mode"]: r for r in doc["rows"]}


m16, m32, m64 = by_mode(q7), by_mode(q7w32), by_mode(q7w64)
chk("E008 k=1 rank", m16[1]["rank_1e8"], 16, 0.0)
chk("E008 k=4 rank", m16[4]["rank_1e8"], 22, 0.0)
chk("E008 k=1 PR", m16[1]["participation_ratio"], 4.26, 0.02)
chk("E008 k=4 PR", m16[4]["participation_ratio"], 5.82, 0.02)
chk("E008 k=4 fit/signal", m16[4]["fit_over_signal"], 0.087, 0.05)
chk("E008 width independence: k=4 w32 rank", m32[4]["rank_1e8"], 22, 0.0)
chk("E008 k=8 w64 rank", m64[8]["rank_1e8"], 29, 0.0)
chk("E008 k=8 w64 PR", m64[8]["participation_ratio"], 8.74, 0.02)
chk("E008 k=16 w64 rank", m64[16]["rank_1e8"], 48, 0.0)
chk("E008 k=16 w64 PR", m64[16]["participation_ratio"], 12.43, 0.02)
chk("E008 k=16 w64 fit/signal", m64[16]["fit_over_signal"], 0.336, 0.03)
# rank increases monotonically with complexity where the fit is good
assert m16[1]["rank_1e8"] < m16[2]["rank_1e8"] < m16[4]["rank_1e8"], "rank not monotone"
checks.append((True, "E008 rank monotone in k (1<2<4)",
               float(m16[4]["rank_1e8"]), 22.0))

# ---------------------------------------------------------------------------
# E009 — function-space prior cannot reach null(J_res)
# ---------------------------------------------------------------------------

q8 = json.load(open("experiments/results/q8_function_prior.json"))
lam = {round(r["lam"], 10): r for r in q8["lambda_sweep"]}
chk("E009 H1 lam=0 PPC", lam[0.0]["mean_chi2_per_dof"], 108.9, 0.01)
chk("E009 H1 lam=1000 PPC", lam[1000.0]["mean_chi2_per_dof"], 334.7, 0.02)
chk("E009 H1 lam=0 trace Sigma", lam[0.0]["trace_sigma"], 12.5742, 1e-4)
chk("E009 H1 lam=1000 trace Sigma", lam[1000.0]["trace_sigma"], 12.5654, 1e-4)

ov = {r["field_order"]: r["energy_in_null"] for r in q8["overlap"]}
assert ov[0] < 1e-18, ov
assert ov[1] < 1e-15, ov
assert ov[2] < 1e-13, ov
checks.append((True, "E009 prior energy in null < 1e-13 for u,u',u''",
               max(ov.values()), 1e-13))

orc = {round(r["lam"], 10): r for r in q8["oracle"]}
chk("E009 oracle lam=0 PPC", orc[0.0]["mean_chi2_per_dof"], 108.9, 0.01)
chk("E009 oracle lam=100 PPC", orc[100.0]["mean_chi2_per_dof"], 3.876, 0.02)
chk("E009 oracle lam=1000 PPC", orc[1000.0]["mean_chi2_per_dof"], 3.408, 0.02)
chk("E009 oracle lam=100 null_share", orc[100.0]["null_share"], 0.0126, 0.02)
chk("E009 oracle lam=1000 sd/baseline", orc[1000.0]["sd_ratio_vs_baseline"], 0.102, 0.03)

ocal = {round(r["lam"], 10): r for r in q8["oracle_calibration"]}
chk("E009 oracle cal lam=0 1st cov95",
    ocal[0.0]["methods"]["1st"]["coverage"]["0.95"], 0.939, 0.01)
chk("E009 oracle cal lam=100 1st cov95",
    ocal[100.0]["methods"]["1st"]["coverage"]["0.95"], 0.937, 0.01)
chk("E009 oracle cal 1st width invariant (lam=0)",
    ocal[0.0]["methods"]["1st"]["width95"], 0.0042, 0.01)
chk("E009 oracle cal 1st width invariant (lam=100)",
    ocal[100.0]["methods"]["1st"]["width95"], 0.0042, 0.01)
chk("E009 oracle cal lam=0 2nd width95",
    ocal[0.0]["methods"]["2nd"]["width95"], 1.2827, 0.01)
chk("E009 oracle cal lam=100 2nd width95",
    ocal[100.0]["methods"]["2nd"]["width95"], 0.1312, 0.01)

# ---------------------------------------------------------------------------
# E011 — Q2: seeds and optimisers
# ---------------------------------------------------------------------------

q2 = json.load(open("experiments/results/q2_seeds.json"))
q2_rows = {(r["optimizer"], r["seed"]): r for r in q2["rows"]}
q2_sum = q2["summary"]

chk("E011 Q2 Adam kappa median", q2_sum["adam"]["kappa"]["median"], 64.86, 0.01)
chk("E011 Q2 LBFGS kappa median", q2_sum["lbfgs"]["kappa"]["median"], 55.04, 0.01)
chk("E011 Q2 Adam kappa min", q2_sum["adam"]["kappa"]["min"], 56.94, 0.01)
chk("E011 Q2 Adam kappa max", q2_sum["adam"]["kappa"]["max"], 76.40, 0.01)
chk("E011 Q2 LBFGS kappa min", q2_sum["lbfgs"]["kappa"]["min"], 54.22, 0.01)
chk("E011 Q2 LBFGS kappa max", q2_sum["lbfgs"]["kappa"]["max"], 67.73, 0.01)

kappas = [r["kappa"] for r in q2["rows"]]
alphas = [r["alpha_star"] for r in q2["rows"]]
assert max(kappas) / min(kappas) < 1.5, (min(kappas), max(kappas))
checks.append((True, "E011 Q2 kappa spread < 1.5x all runs",
               max(kappas) / min(kappas), 1.34))
assert max(alphas) < 1e-3
checks.append((True, "E011 Q2 alpha* < 1e-3 in all runs", max(alphas), 3.4e-4))

slopes = [r["kappa_slope"] for r in q2["rows"]]
assert 0.48 < min(slopes) and max(slopes) < 0.52, slopes
checks.append((True, "E011 Q2 exponent in [0.48, 0.52]",
               float(min(slopes)), 0.489))
chk("E011 Q2 Adam seed0 slope", q2_rows[("adam", 0)]["kappa_slope"], 0.4925, 0.01)
chk("E011 Q2 LBFGS seed3 slope", q2_rows[("lbfgs", 3)]["kappa_slope"], 0.5145, 0.01)
chk("E011 Q2 max cov_err_1st", max(r["cov_err_1st"] for r in q2["rows"]), 1.00, 0.01)
chk("E011 Q2 max cov_err_2nd", max(r["cov_err_2nd"] for r in q2["rows"]), 0.163, 0.05)
chk("E011 Q2 min PPC", min(r["ppc_mean"] for r in q2["rows"]), 57.9, 0.01)
chk("E011 Q2 max PPC", max(r["ppc_mean"] for r in q2["rows"]), 119.1, 0.01)
chk("E011 Q2 max fit/signal", max(r["fit_over_signal"] for r in q2["rows"]), 0.008, 0.1)
assert all(r["rank_1e8"] in (11, 13, 14) for r in q2["rows"])
checks.append((True, "E011 Q2 rank 11 (LBFGS) / 13-14 (Adam)",
               float(min(r["rank_1e8"] for r in q2["rows"])), 11.0))

# ---------------------------------------------------------------------------
# E012 — Q3: NTK parameterisation
# ---------------------------------------------------------------------------

q3 = json.load(open("experiments/results/q3_ntk_scaling.json"))
q3r = {(r["regime"], r["width"]): r for r in q3["rows"]}
chk("E012 Q3 fixed w16 kappa", q3r[("fixed", 16)]["kappa"], 74.59, 0.01)
chk("E012 Q3 fixed w32 kappa", q3r[("fixed", 32)]["kappa"], 103.18, 0.01)
chk("E012 Q3 fixed w64 kappa", q3r[("fixed", 64)]["kappa"], 171.04, 0.01)
chk("E012 Q3 ntk w32 kappa", q3r[("ntk", 32)]["kappa"], 41.50, 0.01)
chk("E012 Q3 ntk w64 kappa", q3r[("ntk", 64)]["kappa"], 38.16, 0.01)
chk("E012 Q3 fixed w64 alpha*", q3r[("fixed", 64)]["alpha_star"], 3.42e-5, 0.02)
chk("E012 Q3 ntk w64 alpha*", q3r[("ntk", 64)]["alpha_star"], 6.87e-4, 0.02)
chk("E012 Q3 ntk w64 sigma_prior", q3r[("ntk", 64)]["sigma_prior"], 0.1, 1e-9)
chk("E012 Q3 fixed w64 PPC", q3r[("fixed", 64)]["ppc_mean"], 533.1, 0.02)
chk("E012 Q3 ntk w64 PPC", q3r[("ntk", 64)]["ppc_mean"], 32.4, 0.02)
assert all(r["fit_over_signal"] < 0.02 for r in q3["rows"])
checks.append((True, "E012 Q3 all fits < 2% of signal",
               max(r["fit_over_signal"] for r in q3["rows"]), 0.018))
assert all(r["cov_err_1st"] > 0.99 for r in q3["rows"])
checks.append((True, "E012 Q3 1st-order cov error ~1 everywhere",
               min(r["cov_err_1st"] for r in q3["rows"]), 1.0))

# ---------------------------------------------------------------------------
# E013 — Q4: Fourier features
# ---------------------------------------------------------------------------

q4 = json.load(open("experiments/results/q4_fourier.json"))


def q4row(feat, scale, arch="fourier"):
    if arch == "tanh":
        return next(r for r in q4["rows"] if r["arch"] == "tanh")
    return next(r for r in q4["rows"]
                if r["arch"] == arch and r["n_features"] == feat
                and abs(r["feature_scale"] - scale) < 1e-12)


t4 = q4row(0, 0, arch="tanh")
chk("E013 Q4 tanh kappa", t4["kappa"], 75.43, 0.01)
f1 = q4row(16, 1.0)
chk("E013 Q4 FF16 s1 kappa", f1["kappa"], 83.59, 0.01)
chk("E013 Q4 FF16 s1 rank", f1["rank_1e8"], 37, 0.0)
chk("E013 Q4 FF16 s1 PR", f1["participation_ratio"], 6.09, 0.02)
chk("E013 Q4 FF16 s1 null share", f1["null_share"], 0.97, 0.02)
f2 = q4row(32, 2.0)
chk("E013 Q4 FF32 s2 rank", f2["rank_1e8"], 74, 0.0)
chk("E013 Q4 FF32 s2 PR", f2["participation_ratio"], 10.76, 0.02)
chk("E013 Q4 FF32 s2 null share", f2["null_share"], 0.95, 0.02)
chk("E013 Q4 FF32 s2 PPC", f2["ppc_mean"], 1.456e6, 0.02)
chk("E013 Q4 min null share", min(r["null_share"] for r in q4["rows"]), 0.95, 0.01)
chk("E013 Q4 max cov_err_2nd", max(r["cov_err_2nd"] for r in q4["rows"]), 0.34, 0.05)
assert all(r["cov_err_1st"] > 0.99 for r in q4["rows"])
checks.append((True, "E013 Q4 1st-order cov error ~1 everywhere",
               min(r["cov_err_1st"] for r in q4["rows"]), 1.0))

# ---------------------------------------------------------------------------
# E014 — Q11: 2D Poisson
# ---------------------------------------------------------------------------

q11 = json.load(open("experiments/results/q11_2d.json"))
q11r = {r["mode"]: r for r in q11["rows"]}

chk("E014 Q11 k=1 fit/signal", q11r[1]["fit_over_signal"], 0.038, 0.05)
chk("E014 Q11 k=2 fit/signal", q11r[2]["fit_over_signal"], 0.132, 0.02)
chk("E014 Q11 k=4 fit/signal > 1 (underfit)", q11r[4]["fit_over_signal"], 1.632, 0.02)
chk("E014 Q11 k=1 rank", q11r[1]["rank_1e8"], 69, 0.0)
chk("E014 Q11 k=2 rank", q11r[2]["rank_1e8"], 99, 0.0)
chk("E014 Q11 n_params", q11r[1]["n_params"], 337, 0.0)
chk("E014 Q11 k=1 PR", q11r[1]["participation_ratio"], 5.59, 0.01)
chk("E014 Q11 k=2 PR", q11r[2]["participation_ratio"], 8.63, 0.01)
chk("E014 Q11 k=1 kappa", q11r[1]["kappa"], 384.21, 0.01)
chk("E014 Q11 k=2 kappa", q11r[2]["kappa"], 350.51, 0.01)
chk("E014 Q11 k=1 alpha*", q11r[1]["alpha_star"], 6.77e-6, 0.02)
chk("E014 Q11 k=2 alpha*", q11r[2]["alpha_star"], 8.14e-6, 0.02)
chk("E014 Q11 k=1 tau 1st", q11r[1]["tau_1st"], 347.55, 0.01)
chk("E014 Q11 k=1 tau 2nd", q11r[1]["tau_2nd"], 135.94, 0.01)
chk("E014 Q11 k=1 cov 2nd", q11r[1]["cov_err_2nd"], 0.04, 0.25)
chk("E014 Q11 k=2 cov 2nd", q11r[2]["cov_err_2nd"], 0.10, 0.2)
chk("E014 Q11 k=1 null share", q11r[1]["null_share"], 0.88, 0.02)
chk("E014 Q11 k=2 null share", q11r[2]["null_share"], 0.81, 0.02)
chk("E014 Q11 k=1 PPC", q11r[1]["ppc_mean"], 933.1, 0.01)
chk("E014 Q11 k=2 PPC", q11r[2]["ppc_mean"], 1176.0, 0.01)
assert all(r["cov_err_1st"] > 0.99 for r in q11["rows"])
checks.append((True, "E014 Q11 1st-order cov error ~1 everywhere",
               min(r["cov_err_1st"] for r in q11["rows"]), 1.0))
assert all(r["linear_nullspace"] < 1e-6 for r in q11["rows"])
checks.append((True, "E014 Q11 first-order null response < 1e-6",
               max(r["linear_nullspace"] for r in q11["rows"]), 7.9e-8))
slopes = [r["kappa_slope"] for r in q11["rows"]]
assert all(0.48 < s < 0.52 for s in slopes), slopes
checks.append((True, "E014 Q11 exponent in [0.48, 0.52]",
               min(slopes), 0.4936))

coll = {r["n_int"]: r for r in q11["collocation"]}
chk("E014 Q11 colloc n=16 rows", coll[16]["n_residual_rows"], 448, 0.0)
chk("E014 Q11 colloc n=20 rows", coll[20]["n_residual_rows"], 592, 0.0)
chk("E014 Q11 colloc n=24 rows", coll[24]["n_residual_rows"], 768, 0.0)
chk("E014 Q11 colloc n=16 rank", coll[16]["rank_1e8"], 91, 0.0)
chk("E014 Q11 colloc n=20 rank", coll[20]["rank_1e8"], 108, 0.0)
chk("E014 Q11 colloc n=24 rank", coll[24]["rank_1e8"], 99, 0.0)
chk("E014 Q11 colloc n=16 PR", coll[16]["participation_ratio"], 7.25, 0.01)
chk("E014 Q11 colloc n=24 PR", coll[24]["participation_ratio"], 8.63, 0.01)

# ---------------------------------------------------------------------------
# E016 — Q9: a valid data-independent null-space prior
# ---------------------------------------------------------------------------

q9 = json.load(open("experiments/results/q9_non_gaussian.json"))
q9m = q9["main"]
q9c = q9["calibration"]

# function-space priors leave every posterior metric at the base value
for name, want_ppc in (("u_prior", 108.85), ("H1_prior", 109.03)):
    chk(f"E016 {name} PPC", q9m[name]["posterior"]["ppc"], want_ppc, 0.001)
    assert abs(q9m[name]["posterior"]["post_var_ratio"]
               - q9m["base"]["posterior"]["post_var_ratio"]) < 1e-3
checks.append((True, "E016 u/H1 posterior null/row ratio equals base",
               q9m["u_prior"]["posterior"]["post_var_ratio"],
               q9m["base"]["posterior"]["post_var_ratio"]))
assert abs(q9m["u_prior"]["prior"]["field_energy_null"]) < 1e-15
assert abs(q9m["H1_prior"]["prior"]["field_energy_null"]) < 1e-14
checks.append((True, "E016 function-space prior energy in null ~ 0",
               abs(q9m["H1_prior"]["prior"]["field_energy_null"]), 0.0))

chk("E016 base PPC", q9m["base"]["posterior"]["ppc"], 108.88, 0.001)
chk("E016 base kappa", q9m["base"]["posterior"]["kappa"]["mean"], 61.74, 0.01)
chk("E016 base alpha*", q9m["base"]["posterior"]["alpha_star"]["mean"],
    2.70e-4, 0.02)
chk("E016 base fit", q9m["base"]["posterior"]["max_err"]["mean"], 6.40e-4, 0.02)
chk("E016 base post null/row", q9m["base"]["posterior"]["post_var_ratio"],
    1.94, 0.01)

chk("E016 oracle PPC", q9m["oracle"]["posterior"]["ppc"], 13.61, 0.01)
chk("E016 oracle kappa", q9m["oracle"]["posterior"]["kappa"]["mean"],
    20.91, 0.01)
chk("E016 oracle alpha*", q9m["oracle"]["posterior"]["alpha_star"]["mean"],
    2.34e-3, 0.02)
chk("E016 oracle fit", q9m["oracle"]["posterior"]["max_err"]["mean"],
    5.86e-4, 0.02)

chk("E016 INSP3 PPC", q9m["insp3"]["posterior"]["ppc"], 13.23, 0.01)
chk("E016 INSP3 kappa", q9m["insp3"]["posterior"]["kappa"]["mean"],
    20.08, 0.01)
chk("E016 INSP3 alpha*", q9m["insp3"]["posterior"]["alpha_star"]["mean"],
    2.50e-3, 0.02)
chk("E016 INSP3 fit", q9m["insp3"]["posterior"]["max_err"]["mean"],
    9.21e-4, 0.02)
chk("E016 INSP3 post null/row", q9m["insp3"]["posterior"]["post_var_ratio"],
    1.23, 0.01)
chk("E016 INSP3 prior null/row", q9m["insp3"]["prior"]["prior_var_ratio"],
    0.55, 0.01)
chk("E016 INSP3 init/MAP null overlap",
    q9m["insp3"]["prior"]["init_null_overlap"], 0.975, 0.002)

chk("E016 INSP1 PPC", q9m["insp1"]["posterior"]["ppc"], 36.00, 0.01)
chk("E016 INSP1 kappa", q9m["insp1"]["posterior"]["kappa"]["mean"],
    34.37, 0.01)
chk("E016 INSP10 PPC", q9m["insp10"]["posterior"]["ppc"], 4.45, 0.01)
chk("E016 INSP10 kappa", q9m["insp10"]["posterior"]["kappa"]["mean"],
    10.57, 0.01)
chk("E016 Student-t INSP PPC", q9m["insp_t4"]["posterior"]["ppc"],
    15.77, 0.01)
chk("E016 Student-t INSP kappa", q9m["insp_t4"]["posterior"]["kappa"]["mean"],
    22.23, 0.01)
chk("E016 G2 PPC", q9m["g2"]["posterior"]["ppc"], 72.69, 0.01)
chk("E016 G2 prior null/row", q9m["g2"]["prior"]["prior_var_ratio"],
    0.36, 0.01)
chk("E016 random PPC", q9m["random"]["posterior"]["ppc"], 8.32, 0.01)
chk("E016 iso012 PPC", q9m["iso012"]["posterior"]["ppc"], 14.05, 0.01)
chk("E016 random post row variance",
    q9m["random"]["posterior"]["post_var_row"], 5.45e-3, 0.02)
chk("E016 iso012 post row variance",
    q9m["iso012"]["posterior"]["post_var_row"], 7.63e-3, 0.02)
chk("E016 INSP3 post row variance",
    q9m["insp3"]["posterior"]["post_var_row"], 8.64e-3, 0.02)

# first-order predictive invariant, exact predictive reduced not fixed
for name in ("base", "u_prior", "H1_prior", "insp3"):
    chk(f"E016 {name} 1st width95",
        q9c[name]["methods"]["1st"]["width95"], 0.0042, 0.01)
chk("E016 base 1st cov95", q9c["base"]["methods"]["1st"]["coverage"]["0.95"],
    0.935, 0.005)
chk("E016 base exact width95", q9c["base"]["methods"]["exact"]["width95"],
    1.1345, 0.01)
chk("E016 u exact width95", q9c["u_prior"]["methods"]["exact"]["width95"],
    1.1346, 0.01)
chk("E016 H1 exact width95", q9c["H1_prior"]["methods"]["exact"]["width95"],
    1.1344, 0.01)
chk("E016 INSP3 exact width95", q9c["insp3"]["methods"]["exact"]["width95"],
    0.3890, 0.01)
chk("E016 oracle exact width95", q9c["oracle"]["methods"]["exact"]["width95"],
    0.3789, 0.01)
chk("E016 INSP3 exact NLL", q9c["insp3"]["methods"]["exact"]["nll"],
    -1.3839, 0.01)
chk("E016 oracle exact NLL", q9c["oracle"]["methods"]["exact"]["nll"],
    -1.4143, 0.01)
chk("E016 random 1st cov95",
    q9c["random"]["methods"]["1st"]["coverage"]["0.95"], 0.919, 0.005)
chk("E016 iso012 1st cov95",
    q9c["iso012"]["methods"]["1st"]["coverage"]["0.95"], 0.931, 0.005)

# the kappa exponent is unchanged by the prior
for name, want in (("base", 0.4879), ("insp3", 0.4898), ("oracle", 0.4913)):
    chk(f"E016 {name} kappa slope", q9m[name]["posterior"]["kappa_slope"],
        want, 0.005)
    chk(f"E016 {name} local kappa slope",
        q9m[name]["posterior"]["kappa_local_slope"], 0.4994, 0.002)

q92 = json.load(open("experiments/results/q9_2d.json"))
q92s = q92["summary"]
chk("E016 2D base kappa", q92s["base"]["kappa"], 344.07, 0.01)
chk("E016 2D base alpha*", q92s["base"]["alpha_star"], 8.49e-6, 0.02)
chk("E016 2D base fit/signal", q92s["base"]["fit_over_signal"], 0.0389, 0.02)
chk("E016 2D INSP1 kappa", q92s["insp1"]["kappa"], 222.43, 0.01)
chk("E016 2D INSP1 fit/signal", q92s["insp1"]["fit_over_signal"],
    0.0399, 0.02)
chk("E016 2D INSP3 kappa", q92s["insp3"]["kappa"], 160.05, 0.01)
chk("E016 2D INSP3 alpha*", q92s["insp3"]["alpha_star"], 3.91e-5, 0.02)
chk("E016 2D INSP3 fit/signal", q92s["insp3"]["fit_over_signal"],
    0.0619, 0.02)
chk("E016 2D INSP3 overlap", q92s["insp3"]["init_null_overlap"], 0.897, 0.005)
chk("E016 2D oracle kappa", q92s["oracle"]["kappa"], 166.42, 0.01)

# ---------------------------------------------------------------------------
# E017 — Q6: validating the kappa scaling law
# ---------------------------------------------------------------------------

q6 = json.load(open("experiments/results/q6_scaling.json"))
q6r = q6["regressions"]
q6v = q6["validity"]

# Q6-B: matched prior-scale sweep, the cleanest test
ms = q6r["matched_sigma"]
chk("E017 matched gamma_sigma", ms["beta"]["log sigma_prior"], 1.86354, 0.002)
chk("E017 matched gamma_sigma se", ms["se_hc3"]["log sigma_prior"], 0.02598, 0.05)
chk("E017 matched R2", ms["r2"], 0.99634, 0.001)
chk("E017 matched VIF", ms["vif"]["log sigma_prior"], 1.0, 0.01)
checks.append((not ms["gamma_sigma_equals_2"]["contains_2"],
               "E017 matched gamma_sigma=2 rejected",
               ms["gamma_sigma_equals_2"]["p"], 1e-3))
chk("E017 matched gamma_sigma seed means",
    q6r["matched_sigma_configmeans"]["beta"]["log sigma_prior"], 1.8631, 0.005)

# Q6-A: diagnostics on the factorial model with all controls
ff = q6r["factorial_full"]
chk("E017 factorial_full gamma_sigma", ff["beta"]["log sigma_prior"], 1.91393, 0.002)
chk("E017 factorial_full R2", ff["r2"], 0.99074, 0.001)
chk("E017 factorial_full VIF sigma", ff["vif"]["log sigma_prior"], 12.1054, 0.01)
chk("E017 factorial_full VIF fit", ff["vif"]["log E_fit"], 12.3183, 0.01)
chk("E017 factorial_full corr(sigma,fit)", ff["corr"][0][3], -0.94949, 0.002)
chk("E017 factorial_full Cook max", ff["cooks"]["max"], 0.104658, 0.01)
chk("E017 factorial_full Cook threshold", ff["cooks"]["threshold"], 0.0493827, 0.001)
chk("E017 factorial_full LOO max delta gamma",
    ff["leave_one_out"]["log sigma_prior"]["max_abs_delta"], 0.035314, 0.01)
chk("E017 factorial_full residual kurtosis",
    ff["resid"]["excess_kurtosis"], -0.59203, 0.01)

# Q6-C: does fit quality stay associated with kappa after prior scale?
fit = ff["fit_quality_test"]
chk("E017 gamma_fit estimate", fit["estimate"], -0.0014138, 0.05)
chk("E017 gamma_fit CI upper (not negative)", fit["ci95"][1], 0.10840, 0.01)
checks.append((not fit["substantially_negative"],
               "E017 gamma_fit not substantially negative", fit["estimate"], 0.0))
chk("E017 gamma_fit seed means",
    q6r["factorial_full_configmeans"]["fit_quality_test"]["estimate"],
    -0.045903, 0.05)

# parameter count and collocation density
fn = q6r["factorial_sigma_np_nint"]
chk("E017 factorial gamma_sigma with n_p,N_int",
    fn["beta"]["log sigma_prior"], 1.91597, 0.002)
chk("E017 beta_parameter_count", fn["beta"]["log n_p"], 0.41437, 0.005)
chk("E017 beta_collocation", fn["beta"]["log N_int"], 0.0093645, 0.05)
chk("E017 factorial VIF n_p", fn["vif"]["log n_p"], 1.0, 0.01)

# optimiser and dimension strata
chk("E017 Adam gamma_sigma", q6r["optim_adam"]["beta"]["log sigma_prior"],
    1.93325, 0.002)
chk("E017 L-BFGS gamma_sigma", q6r["optim_lbfgs"]["beta"]["log sigma_prior"],
    2.02468, 0.002)
chk("E017 2D gamma_sigma", q6r["dim2_sigma"]["beta"]["log sigma_prior"],
    1.88610, 0.002)

# Q6-D: independent validity radius
vo = q6v["overall"]
chk("E017 validity ratio mean", vo["ratio_mean"], 0.99211, 0.002)
chk("E017 validity ratio median", vo["ratio_median"], 1.02500, 0.002)
chk("E017 validity within 10pct", vo["fraction_within_10pct"], 0.17241, 0.01)
chk("E017 validity within 20pct", vo["fraction_within_20pct"], 0.51034, 0.01)
chk("E017 validity slope", vo["log_alpha_vs_log_kappa_slope"], -2.14273, 0.002)
chk("E017 validity slope se", vo["slope_se"], 0.015609, 0.02)
chk("E017 validity matched ratio mean", q6v["matched"]["ratio_mean"],
    0.92659, 0.005)
chk("E017 validity local tau slope", vo["tau_slope_mean"], 0.50007, 0.002)
assert vo["slope_equals_minus2_p"] < 1e-6
checks.append((True, "E017 validity slope = -2 rejected",
               vo["slope_equals_minus2_p"], 1e-6))

# width-based inference is inconsistent with the matched estimate
im = q6r["implied_gamma_from_width_regimes"]
chk("E017 implied gamma from width regimes", im["gamma_sigma_implied"],
    2.52970, 0.002)
chk("E017 implied gamma se", im["se"], 0.20192, 0.02)
assert im["ci95"][0] > 2.0
checks.append((True, "E017 width-inferred gamma excludes matched 1.86",
               im["ci95"][0], 2.0))

# Derived from rows (no rerun): alpha* inherits the prior-scale law directly.
# matched design varies sigma_prior alone, so the slope of log alpha* on
# log sigma_prior is a direct measurement of the validity-radius scaling.
import math as _math

_matched = [r for r in q6["rows"] if r["part"] == "matched"]
_lx = [_math.log(r["sigma_prior"]) for r in _matched]
_ly = [_math.log(r["alpha_star_measured"]) for r in _matched]
_n = len(_lx)
_mx = sum(_lx) / _n
_my = sum(_ly) / _n
_sxx = sum((x - _mx) ** 2 for x in _lx)
_sxy = sum((x - _mx) * (y - _my) for x, y in zip(_lx, _ly))
_slope = _sxy / _sxx
_intercept = _my - _slope * _mx
_resid = [y - (_intercept + _slope * x) for x, y in zip(_lx, _ly)]
_s2 = sum(e ** 2 for e in _resid) / (_n - 2)
_slope_se = _math.sqrt(_s2 / _sxx)

chk("E017 d log alpha* / d log sigma (matched)", _slope, -4.0543, 0.001)
chk("E017 d log alpha* / d log sigma se", _slope_se, 0.0367, 0.05)
# Consistency: gamma_sigma x (log alpha* vs log kappa slope) should reproduce it.
chk("E017 alpha* slope implied by gamma x kappa slope",
    q6r["matched_sigma"]["beta"]["log sigma_prior"]
    * q6v["matched"]["log_alpha_vs_log_kappa_slope"], -4.0438, 0.002)

# ---------------------------------------------------------------------------
# E018 — Nonlinear PDE (Q12), Fourier INSP, constant-SNR Q7, HMC reference (Q13)
# ---------------------------------------------------------------------------

q12 = json.load(open("experiments/results/q12_nonlinear_pde.json"))["summary"]
chk("E018 Q12 Burgers base kappa", q12["base"]["kappa"], 55.3, 0.01)
chk("E018 Q12 Burgers base slope", q12["base"]["kappa_slope"], 0.498, 0.01)
chk("E018 Q12 Burgers base null_share", q12["base"]["null_share"], 0.986, 0.01)
chk("E018 Q12 Burgers base cov_err_2nd", q12["base"]["cov_err_2nd"], 0.090, 0.02)
chk("E018 Q12 Burgers base PPC", q12["base"]["ppc_mean"], 181.2, 0.01)
assert q12["base"]["null_energy_u"] < 1e-18
assert q12["base"]["null_energy_d2u"] < 1e-15
checks.append((True, "E018 Q12 Burgers null energy u,u',u'' < 1e-15",
               q12["base"]["null_energy_d2u"], 1e-15))
chk("E018 Q12 Burgers H1_prior kappa unchanged", q12["H1_prior"]["kappa"], 55.4, 0.01)
chk("E018 Q12 Burgers insp3 kappa", q12["insp3"]["kappa"], 23.1, 0.01)
chk("E018 Q12 Burgers iso012 kappa", q12["iso012"]["kappa"], 20.1, 0.01)

q9f = json.load(open("experiments/results/q9_fourier.json"))["summary"]
chk("E018 Q9 Fourier base kappa", q9f["base"]["kappa"], 82.4, 0.01)
chk("E018 Q9 Fourier base null_share", q9f["base"]["null_share"], 0.993, 0.01)
chk("E018 Q9 Fourier H1_prior kappa unchanged", q9f["H1_prior"]["kappa"], 81.5, 0.01)
chk("E018 Q9 Fourier insp3 kappa", q9f["insp3"]["kappa"], 33.7, 0.01)
chk("E018 Q9 Fourier random kappa", q9f["random"]["kappa"], 24.3, 0.01)

q7f = json.load(open("experiments/results/q7_fixed.json"))["rows"]
q7f_map = {(r["sigma_prior"], r["width"], r["mode"]): r for r in q7f}
for sp in (0.2, 1.0):
    for w in (32, 64):
        for k in (1, 2, 4, 8):
            assert q7f_map[(sp, w, k)]["well_fit"], (sp, w, k)
checks.append((True, "E018 Q7 fixed all 16 k<=8 runs well_fit (<10%)", 16.0, 16.0))
chk("E018 Q7 fixed sp=0.2 w=32 k=8 rank", q7f_map[(0.2, 32, 8)]["rank_1e8"], 55, 0.02)
chk("E018 Q7 fixed sp=0.2 w=64 k=8 rank", q7f_map[(0.2, 64, 8)]["rank_1e8"], 57, 0.02)

q13 = json.load(open("experiments/results/q13_hmc_reference.json"))["summary"]
for s in ("poisson", "illposed", "underdet", "burgers"):
    assert q13[s]["hmc_diag"]["total_divergences"] == 0, s
    assert q13[s]["hmc_diag"]["max_rhat_f"] < 1.03, s
checks.append((True, "E018 Q13 HMC 0 divergences & R-hat<1.03 all 4 settings",
               max(q13[s]["hmc_diag"]["max_rhat_f"] for s in q13), 1.03))
chk("E018 Q13 Poisson LLA sd/hmc", q13["poisson"]["lla"]["sd_ratio_vs_hmc"], 1.019, 0.01)
chk("E018 Q13 Poisson Laplace sd/hmc", q13["poisson"]["laplace"]["sd_ratio_vs_hmc"], 90.96, 0.01)
chk("E018 Q13 Illposed LLA sd/hmc", q13["illposed"]["lla"]["sd_ratio_vs_hmc"], 0.985, 0.01)
chk("E018 Q13 Illposed MC sd/hmc", q13["illposed"]["mc"]["sd_ratio_vs_hmc"], 1.046, 0.01)
chk("E018 Q13 Underdet LLA sd/hmc (under-covers)", q13["underdet"]["lla"]["sd_ratio_vs_hmc"], 0.681, 0.01)
chk("E018 Q13 Underdet Hess-LLA sd/hmc", q13["underdet"]["hess_lla"]["sd_ratio_vs_hmc"], 0.542, 0.01)
chk("E018 Q13 Underdet MC cov_err_vs_hmc", q13["underdet"]["mc"]["cov_err_vs_hmc"], 0.398, 0.02)
chk("E018 Q13 Burgers LLA sd/hmc", q13["burgers"]["lla"]["sd_ratio_vs_hmc"], 1.090, 0.01)
chk("E018 Q13 Burgers Laplace sd/hmc", q13["burgers"]["laplace"]["sd_ratio_vs_hmc"], 71.29, 0.01)
assert q13["burgers"]["hessian"]["max_negative_eigs"] >= 10
checks.append((True, "E018 Q13 Burgers exact Hessian indefinite (>=10 neg eigs)",
               float(q13["burgers"]["hessian"]["max_negative_eigs"]), 10.0))

# ---------------------------------------------------------------------------
# E019 — 508k-parameter 3D Incompressible Navier-Stokes & scalable Laplace (Q14)
# ---------------------------------------------------------------------------

q14 = json.load(open("experiments/results/q14_3d_navier_stokes_500k.json"))
assert q14["dual_svd_selftest_rel_err"] < 1e-11
checks.append((True, "E019 Q14 dual-SVD exactness < 1e-11",
               q14["dual_svd_selftest_rel_err"], 1e-11))
q14_by_w = {r["width"]: r for r in q14["rows"]}
assert q14_by_w[410]["n_params"] == 508814
checks.append((True, "E019 Q14 max scale P = 508,814 (>500k)",
               float(q14_by_w[410]["n_params"]), 508814.0))
for w in (32, 128, 256, 410):
    assert 0.495 <= q14_by_w[w]["kappa_slope"] <= 0.505, (w, q14_by_w[w]["kappa_slope"])
    assert q14_by_w[w]["rmse_over_signal"] < 0.04, (w, q14_by_w[w]["rmse_over_signal"])
checks.append((True, "E019 Q14 sqrt(alpha) slope in [0.495,0.505] all 4 scales (3.4k-508.8k)",
               q14_by_w[410]["kappa_slope"], 0.5))
chk("E019 Q14 508k rmse/signal", q14_by_w[410]["rmse_over_signal"], 0.0334, 0.02)
chk("E019 Q14 508k kappa", q14_by_w[410]["kappa"], 993.2, 0.01)
chk("E019 Q14 508k null_share", q14_by_w[410]["null_share"], 0.970, 0.01)
chk("E019 Q14 508k nl/lla sd ratio", q14_by_w[410]["nl_over_lla_sd"], 425.8, 0.01)
chk("E019 Q14 508k exact GGN PPC", q14_by_w[410]["ppc_mean"], 65625.6, 0.01)
sm508 = q14_by_w[410]["scalable_methods"]
chk("E019 Q14 508k KFAC NL PPC", sm508["kfac_ggn"]["ppc_mean"], 55884.1, 0.01)
chk("E019 Q14 508k KFAC LLA sd/exact", sm508["kfac_ggn"]["lla_sd_ratio_vs_exact_lla"], 1.970, 0.01)
chk("E019 Q14 508k Diag LLA sd/exact", sm508["diag_ggn"]["lla_sd_ratio_vs_exact_lla"], 38.21, 0.01)
chk("E019 Q14 508k Last-Layer LLA sd/exact", sm508["last_layer"]["lla_sd_ratio_vs_exact_lla"], 0.452, 0.01)

# ---------------------------------------------------------------------------
# E020 — Q15 Homotopy-MC, Inverse Burgers, Deep Ensemble/MFVI & Q14 v2 (M=1200)
# ---------------------------------------------------------------------------

q15 = json.load(open("experiments/results/q15_homotopy_baselines.json"))["summary"]
for s in ("poisson", "illposed", "underdet", "burgers", "inverse_burgers"):
    assert q15[s]["hmc_diag"]["total_divergences"] == 0, s
    assert q15[s]["hmc_diag"]["max_rhat_f"] < 1.03, s
checks.append((True, "E020 Q15 HMC 0 divergences & R-hat<1.03 all 5 regimes",
               max(q15[s]["hmc_diag"]["max_rhat_f"] for s in q15), 1.03))
chk("E020 Q15 Poisson Homotopy-MC covErr", q15["poisson"]["homotopy_mc"]["cov_err_vs_hmc"], 0.128, 0.05)
chk("E020 Q15 Poisson DeepEnsemble sd/hmc (under-covers)", q15["poisson"]["deep_ensemble"]["sd_ratio_vs_hmc"], 0.042, 0.05)
chk("E020 Q15 Underdet Homotopy-MC beats LLA covErr", q15["underdet"]["homotopy_mc"]["cov_err_vs_hmc"], 0.384, 0.05)
assert q15["underdet"]["homotopy_mc"]["cov_err_vs_hmc"] < q15["underdet"]["lla"]["cov_err_vs_hmc"]
checks.append((True, "E020 Q15 Underdet Homotopy-MC < LLA covErr",
               q15["underdet"]["homotopy_mc"]["cov_err_vs_hmc"], q15["underdet"]["lla"]["cov_err_vs_hmc"]))
chk("E020 Q15 Burgers Homotopy-MC PPC matches HMC", q15["burgers"]["homotopy_mc"]["ppc_mean"], 0.22, 0.05)
chk("E020 Q15 Burgers Homotopy-MC sd/hmc", q15["burgers"]["homotopy_mc"]["sd_ratio_vs_hmc"], 1.151, 0.02)
assert q15["burgers"]["homotopy_mc"]["cov_err_vs_hmc"] < 0.02 * q15["burgers"]["single_mc"]["cov_err_vs_hmc"]
checks.append((True, "E020 Q15 Burgers Homotopy-MC >50x lower covErr than Single-MC",
               q15["burgers"]["homotopy_mc"]["cov_err_vs_hmc"], q15["burgers"]["single_mc"]["cov_err_vs_hmc"]))
chk("E020 Q15 InverseBurgers HMC nu_mean", q15["inverse_burgers"]["hmc"]["nu_mean"], 0.05205, 0.01)
chk("E020 Q15 InverseBurgers Homotopy-MC nu_mean", q15["inverse_burgers"]["homotopy_mc"]["nu_mean"], 0.05205, 0.01)
chk("E020 Q15 InverseBurgers Homotopy-MC covErr", q15["inverse_burgers"]["homotopy_mc"]["cov_err_vs_hmc"], 0.255, 0.05)
chk("E020 Q15 InverseBurgers DeepEnsemble nu_sd (10x+ overconfident)", q15["inverse_burgers"]["deep_ensemble"]["nu_sd"], 0.00005, 0.5)

q14v2 = json.load(open("experiments/results/q14_3d_navier_stokes_500k_v2.json"))
r508v2 = [r for r in q14v2["rows"] if r["width"] == 410][0]
chk("E020 Q14v2 M=1200 508k rmse/signal", r508v2["rmse_over_signal"], 0.0165, 0.02)
chk("E020 Q14v2 M=1200 508k slope", r508v2["kappa_slope"], 0.500, 0.01)
chk("E020 Q14v2 M=1200 508k Nystrom k=400 lla_sd/exact",
    r508v2["scalable_methods"]["nystrom_k400"]["lla_sd_ratio_vs_exact_lla"], 1.824, 0.02)

# ---------------------------------------------------------------------------
# E021 — Q16 Applied GW LIGO/Virgo BPINN & Frontend Asset/Benchmark Integrity
# ---------------------------------------------------------------------------

import base64
import re
from pathlib import Path

q16 = json.load(open("experiments/results/q16_gw_ligo.json"))
for fam in ("imr", "qnm"):
    mb = q16["models"][f"{fam}_base"]
    mi = q16["models"][f"{fam}_insp"]
    assert mb["kappa"] > 1.0 and mb["alpha_star"] < 1.0, (fam, mb["kappa"], mb["alpha_star"])
    assert 0.45 <= mb["kappa_slope"] <= 0.55, (fam, mb["kappa_slope"])
    assert mb["null_share"] > 0.90, (fam, mb["null_share"])
    assert mi["kappa"] < mb["kappa"] and mi["alpha_star"] > 2.0 * mb["alpha_star"], (fam, mi, mb)
    checks.append((True, f"E021 Q16 {fam} base kappa>1, slope~0.5, null_share>90%", mb["null_share"], 0.95))
    checks.append((True, f"E021 Q16 {fam} INSP reduces kappa & expands alpha* (>2x)", mi["alpha_star"] / mb["alpha_star"], 2.0))

for suite in ("ligo_imr", "kerr_ringdown"):
    s = q16["summary"][suite]
    assert s["dual_svd"]["ppc"] < 2.2 and s["homotopy"]["ppc"] < 2.2, (suite, s)
    assert s["euclidean"]["ppc"] > 10.0 * s["dual_svd"]["ppc"], (suite, s)
    assert s["insp"]["ppc"] < s["euclidean"]["ppc"], (suite, s)
    assert 0.88 <= s["dual_svd"]["cov95"] <= 0.99, (suite, s["dual_svd"]["cov95"])
    checks.append((True, f"E021 Q16 {suite} Dual-SVD/Homotopy on M_phys vs Euclidean off-manifold", s["euclidean"]["ppc"] / s["dual_svd"]["ppc"], 10.0))
    checks.append((True, f"E021 Q16 {suite} Dual-SVD calibrated 95% coverage", s["dual_svd"]["cov95"], 0.94))

# Verify frontend/data/benchmarks.json matches experiments/results/*.json
sys.path.insert(0, str(Path("scripts").resolve()))
import sync_frontend_benchmarks as _sfb
_bench_want = json.dumps(_sfb.build_benchmarks(), indent=2) + "\n"
_bench_got = Path("frontend/data/benchmarks.json").read_text(encoding="utf-8")
assert _bench_got == _bench_want, "frontend/data/benchmarks.json is out of sync with experiments/results/*.json"
checks.append((True, "E021 Frontend benchmarks.json 100% synced with experiments/results/*.json", 1.0, 1.0))

# Verify all 8 exported model bundles decode to exact byte lengths & INSP != base
_model_ids = [
    "dual_svd_imr", "homotopy_imr", "insp_imr", "euclidean_imr",
    "dual_svd_qnm", "homotopy_qnm", "insp_qnm", "euclidean_qnm",
]
_raw_m = {}
for _mid in _model_ids:
    _g = json.loads(Path(f"frontend/models/{_mid}.json").read_text(encoding="utf-8"))
    _b = base64.b64decode(Path(f"frontend/models/{_mid}.b64.txt").read_text(encoding="ascii"))
    assert len(_b) == _g["n"] * 4, (_mid, len(_b), _g["n"] * 4)
    _raw_m[_mid] = _b
assert _raw_m["insp_imr"] != _raw_m["dual_svd_imr"] and _raw_m["insp_qnm"] != _raw_m["dual_svd_qnm"]
checks.append((True, "E021 All 8 browser model bundles valid & INSP weights distinct", 8.0, 8.0))

# Verify sample archives & gallery/research images exist
for _asset in (
    "frontend/samples/ligo_gwosc_events.zip.b64.txt",
    "frontend/samples/kerr_ringdown_suite.tar.gz.b64.txt",
    *[f"frontend/img/gw{i}.jpg" for i in range(1, 9)],
    "frontend/img/fig1_validity_radius.png",
    "frontend/img/fig4_ppc.png",
    "frontend/img/fig7_q9_prior.png",
    "frontend/img/fig9_hmc_reference.png",
    "frontend/img/fig10_3d_navier_stokes_500k.png",
    "frontend/img/fig11_homotopy_inverse_baselines.png",
):
    assert Path(_asset).exists() and Path(_asset).stat().st_size > 100, _asset
checks.append((True, "E021 All 16 frontend sample & image assets present", 16.0, 16.0))

# Verify frontend/index.html has no duplicate IDs and no stale paths/terms
_html = Path("frontend/index.html").read_text(encoding="utf-8")
_ids = re.findall(r'\bid="([^"]+)"', _html)
assert len(_ids) == len(set(_ids)), f"Duplicate HTML IDs: {[x for x in _ids if _ids.count(x) > 1]}"
for _bad in ("bpinn/laplace.py", "q1_q2_contraction.py", "q4_ppc_diagnostic.py", "Implicit Null-Space Prior"):
    assert _bad not in _html, f"Stale string in index.html: {_bad}"
checks.append((True, "E021 index.html unique IDs & zero stale paths/terms", float(len(_ids)), float(len(_ids))))

bad = [c for c in checks if not c[0]]
for ok, label, got, want in checks:
    print(("PASS " if ok else "FAIL ") + f"{label}: got {got:.6g}, want {want:.6g}")
print()
print(f"{len(checks) - len(bad)}/{len(checks)} checks passed")
sys.exit(1 if bad else 0)
