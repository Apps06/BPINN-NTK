"""Diagnostic: is the residual-Jacobian rank a real gap or a threshold artifact?

If rank ~ 14 is a genuine structural bound, the singular-value spectrum must
show a clear cliff. If it decays smoothly, 'rank' is just where the tolerance
landed and the claim is meaningless.

Writes results/diag_rank.json so the numbers quoted in WORKLOG/NOTES can be
cross-checked by verify_worklog.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    MLP,
    Problem,
    jacobian,
    output_jacobian,
    train_pinn,
    weighted_residual,
)

torch.set_num_threads(4)
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

RECORDS = []


def analyse(tag, j):
    s = torch.linalg.svdvals(j)
    s = (s / s[0]).numpy()
    ranks = {f"{tol:g}": int((s > tol).sum())
             for tol in (1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10)}
    # threshold-free effective dimension
    pr = float((s.sum() ** 2) / (s ** 2).sum())
    # geometric decay rate from the leading 15
    lead = s[:15]
    ratio = float(np.exp(np.polyfit(np.arange(15), np.log(lead), 1)[0]))
    rec = {
        "tag": tag,
        "shape": list(j.shape),
        "ranks": ranks,
        "participation_ratio": pr,
        "decay_per_index": ratio,
        "spectrum_top22": [float(v) for v in s[:22]],
    }
    RECORDS.append(rec)
    top = " ".join(f"{v:.1e}" for v in s[:22])
    print(f"{tag:28s} shape={tuple(j.shape)}")
    print(f"  rank@tol {ranks}")
    print(f"  participation ratio={pr:.2f}   geometric decay/index={ratio:.2f}")
    print(f"  s/s0[:22] {top}")
    print()
    return rec


print("=" * 78)
print("Residual-Jacobian spectrum, width 16, n_int 120")
print("=" * 78)

p = Problem(sigma_prior=0.2, seed=3, n_int=120)

# at initialisation
torch.manual_seed(3)
m0 = MLP((16, 16))
params0 = list(m0.parameters())
r0 = weighted_residual(m0, p)
j0 = jacobian(lambda: weighted_residual(m0, p), params0, r0.numel())
analyse("init", j0)

# at the MAP, several seeds
for seed in (3, 4):
    pp = Problem(sigma_prior=0.2, seed=seed, n_int=120)
    fit = train_pinn(pp, (16, 16), steps=2500)
    rec = analyse(f"trained seed={seed}", fit.j_res)
    rec["fit_max_err"] = fit.max_err
    s = np.array(rec["spectrum_top22"])
    print(f"  trained fit={fit.max_err:.2e}  s[13]/s0={s[13]:.2e}  s[20]/s0={s[20]:.2e}")
    print()

# does the output Jacobian (41 x P) have the same structure?
fit = train_pinn(Problem(sigma_prior=0.2, seed=3, n_int=120), (16, 16), steps=2500)
x = torch.linspace(0, 1, 41).reshape(-1, 1)
jo = output_jacobian(fit.model, x)
analyse("output Jacobian (trained)", jo)

path = OUT / "diag_rank.json"
path.write_text(json.dumps(RECORDS, indent=2))
print(f"saved -> {path}")
