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

bad = [c for c in checks if not c[0]]
for ok, label, got, want in checks:
    print(("PASS " if ok else "FAIL ") + f"{label}: got {got:.6g}, want {want:.6g}")
print()
print(f"{len(checks) - len(bad)}/{len(checks)} checks passed")
