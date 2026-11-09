"""Cross-check the numbers quoted in WORKLOG.md against the JSON results."""
import json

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

bad = [c for c in checks if not c[0]]
for ok, label, got, want in checks:
    print(("PASS " if ok else "FAIL ") + f"{label}: got {got:.6g}, want {want:.6g}")
print()
print(f"{len(checks) - len(bad)}/{len(checks)} checks passed")
