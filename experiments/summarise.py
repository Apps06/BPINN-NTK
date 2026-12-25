import json
import numpy as np

d = json.load(open("experiments/results/study_results.json"))
r = d["part_c"]
a = np.array([x["alpha"] for x in r])
t = np.array([x["tau"] for x in r])
sl = np.polyfit(np.log(a), np.log(t), 1)
print("log-log slope =", round(sl[0], 4), " kappa = tau(alpha=1) =", round(np.exp(sl[1]), 2))
print("ratio per decade:", [round(t[i + 1] / t[i], 3) for i in range(len(t) - 1)],
      " sqrt(10) =", round(10 ** 0.5, 3))
print()
for x in d["part_b"]:
    print("%s sp=%-5g kappa=%-8.2f alpha*=%.2e fit=%.1e" % (
        tuple(x["widths"]), x["sigma_prior"], x["tau"], 1.0 / x["tau"] ** 2, x["max_err"]))
print()
print("Part E:")
for x in d["part_e"]:
    print("  alpha=%-7g mean_chi2/dof=%-9.3g frac>10=%.2f" % (
        x["alpha"], x["mean_chi2_per_dof"], x["frac_above_10"]))
