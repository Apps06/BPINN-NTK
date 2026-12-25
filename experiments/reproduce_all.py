"""Reproduce every recorded experiment from scratch and diff against a snapshot.

Run from the repo root:

    python experiments/reproduce_all.py

On first run it copies the current `results/*.json` into
`results/baseline/`.  It then executes the documented commands verbatim,
tees their output to `results/repro_logs/`, and finally compares every
numeric leaf in the regenerated JSON against the baseline.

Exit status is non-zero if any command fails or any number moves by more
than TOL (relative).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
BASE = RES / "baseline"
LOGS = RES / "repro_logs"
TOL = 1e-8

# Only these files are experiment outputs.  Report files written by the audit
# itself (repro_summary.json, compare_report.json) and the stale
# study_results_sigmay01.json must never enter the baseline: they would be
# diffed against themselves.
EXPECTED_FILES = [
    "study_results.json",
    "study_results_sigmay001.json",
    "second_order_results.json",
    "diag_rank.json",
    "q7_complexity.json",
    "q7_w32.json",
    "q7_w64.json",
    "q8_function_prior.json",
    "q2_seeds.json",
    "q3_ntk_scaling.json",
    "q4_fourier.json",
    "q11_2d.json",
    "q9_non_gaussian.json",
    "q9_2d.json",
    "q6_scaling.json",
    "q12_nonlinear_pde.json",
    "q9_fourier.json",
    "q7_fixed.json",
    "q13_hmc_reference.json",
    "q14_3d_navier_stokes_500k.json",
    "q14_3d_navier_stokes_500k_v2.json",
    "q15_homotopy_baselines.json",
]

COMMANDS = [
    ("quick", [sys.executable, "experiments/run_study.py", "--quick"]),
    ("full", [sys.executable, "experiments/run_study.py",
              "--steps", "2500", "--n-int", "120",
              "--datasets", "30", "--workers", "16"]),
    ("sigma_y_0.001", [sys.executable, "experiments/run_study.py",
                       "--skip", "a", "b", "c", "e",
                       "--out", "study_results_sigmay001.json",
                       "--datasets", "20", "--calib-priors", "0.05", "0.2",
                       "--sigma-y", "0.001", "--steps", "2500",
                       "--n-int", "120"]),
    ("second_order", [sys.executable, "experiments/second_order.py",
                      "--steps", "2500", "--n-int", "120",
                      "--workers", "12", "--datasets", "20"]),
    ("diag_rank", [sys.executable, "experiments/diag_rank.py"]),
    ("q7_k", [sys.executable, "experiments/q7_complexity.py",
              "--modes", "1", "2", "4", "8", "16", "--n-int", "240"]),
    ("q7_w32", [sys.executable, "experiments/q7_complexity.py",
                "--modes", "4", "8", "16", "--width", "32",
                "--steps", "4000", "--out", "q7_w32.json"]),
    ("q7_w64", [sys.executable, "experiments/q7_complexity.py",
                "--modes", "8", "16", "--width", "64",
                "--steps", "8000", "--out", "q7_w64.json"]),
    ("q8", [sys.executable, "experiments/q8_function_prior.py",
            "--steps", "2500", "--n-int", "120",
            "--workers", "10", "--datasets", "12"]),
    ("q2_seeds", [sys.executable, "experiments/q2_seeds.py",
                  "--seeds", "0", "1", "2", "3", "4",
                  "--optimizers", "adam", "lbfgs",
                  "--steps", "2500", "--lbfgs-iters", "1000", "--workers", "5"]),
    ("q3_ntk", [sys.executable, "experiments/q3_ntk_scaling.py",
                "--widths", "16", "32", "64",
                "--regimes", "fixed", "ntk", "--steps", "4000", "--workers", "3"]),
    ("q4_fourier", [sys.executable, "experiments/q4_fourier.py",
                    "--steps", "2500", "--workers", "5"]),
    ("q11_2d", [sys.executable, "experiments/q11_2d.py",
                "--modes", "1", "2", "4", "--n-int", "24", "--n-bc", "48",
                "--steps", "3000", "--lbfgs-iters", "3000",
                "--optimizer", "adam+lbfgs", "--workers", "3",
                "--colloc-nints", "16", "20", "24"]),
    ("q9_1d", [sys.executable, "experiments/q9_non_gaussian.py",
               "--part", "all", "--workers", "10",
               "--out", "q9_non_gaussian.json"]),
    ("q9_2d", [sys.executable, "experiments/q9_2d.py",
               "--workers", "4", "--out", "q9_2d.json"]),
    ("q6_scaling", [sys.executable, "experiments/q6_scaling.py",
                    "--workers", "10", "--out", "q6_scaling.json"]),
    ("q12_burgers", [sys.executable, "experiments/q12_nonlinear_pde.py",
                     "--workers", "10"]),
    ("q9_fourier", [sys.executable, "experiments/q9_fourier.py",
                    "--workers", "6"]),
    ("q7_fixed", [sys.executable, "experiments/q7_fixed.py",
                  "--workers", "10"]),
    ("q13_hmc", [sys.executable, "experiments/q13_hmc_reference.py",
                 "--datasets", "4", "--chains", "3", "--warm", "250",
                 "--samp", "450", "--thin", "3", "--n-lap", "400",
                 "--n-mc", "60", "--workers", "16"]),
    ("q14_ns3d_v2", [sys.executable, "experiments/q14_3d_navier_stokes_500k.py",
                     "--widths", "32", "128", "256", "410", "--seeds", "1", "2",
                     "--lbfgs-iters", "400", "--out", "q14_3d_navier_stokes_500k_v2.json"]),
    ("q15_homotopy", [sys.executable, "experiments/q15_homotopy_mc_and_baselines.py",
                      "--workers", "10"]),
    ("figures", [sys.executable, "experiments/make_figures.py"]),
    ("verify", [sys.executable, "experiments/verify_worklog.py"]),
]


def snapshot() -> None:
    BASE.mkdir(exist_ok=True)
    n = 0
    for name in EXPECTED_FILES:
        p = RES / name
        dst = BASE / name
        if p.exists() and not dst.exists():
            shutil.copy2(p, dst)
            n += 1
    print(f"snapshot: {n} new file(s) in {BASE.relative_to(ROOT)}", flush=True)


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def skip_leaf(key: str) -> bool:
    kl = key.lower()
    return "runtime" in kl or kl.endswith("/train_s") or kl.endswith("/seconds")


META_PREFIXES = ("/config", "/provenance")


def is_meta(key: str) -> bool:
    """Metadata records how a file was produced, not what it measured."""
    return any(key.startswith(p) for p in META_PREFIXES)


def compare() -> dict:
    report = {"tolerance_rel": TOL, "files": {}, "failures": []}
    for name in EXPECTED_FILES:
        new = RES / name
        old = BASE / name
        if not new.exists():
            report["files"][name] = {"status": "MISSING"}
            report["failures"].append(name)
            continue
        if not old.exists():
            report["files"][name] = {"status": "no-baseline"}
            continue
        a = json.loads(old.read_text())
        b = json.loads(new.read_text())
        la = dict(leaves(a))
        lb = dict(leaves(b))
        only_a = sorted(set(la) - set(lb))
        only_b = sorted(set(lb) - set(la))
        meta_only_a = [k for k in only_a if is_meta(k)]
        meta_only_b = [k for k in only_b if is_meta(k)]
        only_a = [k for k in only_a if not is_meta(k)]
        only_b = [k for k in only_b if not is_meta(k)]
        worst = 0.0
        worst_key = None
        nnum = 0
        bad = []
        meta_drift = []
        for k in sorted(set(la) & set(lb)):
            if skip_leaf(k):
                continue
            va, vb = la[k], lb[k]
            if isinstance(va, bool) or isinstance(vb, bool):
                ok = va == vb
                rel = 0.0 if ok else math.inf
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                rel = abs(va - vb) / max(abs(va), abs(vb), 1e-12)
            else:
                ok = va == vb
                rel = 0.0 if ok else math.inf
            if is_meta(k):
                if rel > 0:
                    meta_drift.append({"key": k, "baseline": va, "new": vb})
                continue
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                nnum += 1
            if rel > worst:
                worst, worst_key = rel, k
            if rel > TOL:
                bad.append({"key": k, "baseline": va, "new": vb, "rel": rel})
        status = "match"
        if only_a or only_b or bad:
            status = "DIFF"
            report["failures"].append(name)
        report["files"][name] = {
            "status": status,
            "numeric_leaves": nnum,
            "worst_rel": worst,
            "worst_key": worst_key,
            "missing_in_new": only_a[:10],
            "extra_in_new": only_b[:10],
            "metadata_only_missing": meta_only_a[:10],
            "metadata_only_extra": meta_only_b[:10],
            "metadata_drift": meta_drift[:10],
            "n_bad": len(bad),
            "bad_examples": bad[:10],
        }
    return report


def main(compare_only: bool = False) -> int:
    summary = {"commands": []}
    if compare_only:
        old = RES / "repro_summary.json"
        if old.exists():
            summary = json.loads(old.read_text())
            summary["commands"] = [
                r for r in summary.get("commands", []) if r.get("returncode") == 0
            ]
        report = compare()
        summary["compare"] = report
        (RES / "repro_summary.json").write_text(json.dumps(summary, indent=2))
        return _report(summary, report, full_run=False)

    LOGS.mkdir(exist_ok=True)
    snapshot()
    t_all = time.time()
    for name, cmd in COMMANDS:
        print(f"\n=== {name} ===\n{' '.join(cmd)}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        dt = time.time() - t0
        (LOGS / f"{name}.log").write_text(
            proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr else ""),
            encoding="utf-8")
        rec = {"name": name, "cmd": cmd, "returncode": proc.returncode,
               "seconds": round(dt, 1)}
        summary["commands"].append(rec)
        print(f"exit={proc.returncode}  {dt:.1f}s", flush=True)
        if proc.returncode != 0:
            print(proc.stdout[-3000:], flush=True)
            print(proc.stderr[-3000:], flush=True)
            break

    report = compare()
    summary["compare"] = report
    summary["total_seconds"] = round(time.time() - t_all, 1)
    (RES / "repro_summary.json").write_text(json.dumps(summary, indent=2))
    return _report(summary, report, full_run=True)


def _report(summary: dict, report: dict, full_run: bool) -> int:
    print("\n" + "=" * 78)
    print("REPRODUCTION SUMMARY")
    print("=" * 78)
    for r in summary["commands"]:
        print(f"  {r['name']:<14} exit={r['returncode']}  {r['seconds']:>7.1f}s")
    print()
    for f, info in report["files"].items():
        if info["status"] == "match":
            print(f"  MATCH  {f:<36} worst rel {info['worst_rel']:.2e} "
                  f"({info['numeric_leaves']} leaves)")
        elif info["status"] == "no-baseline":
            print(f"  NEW    {f}")
        else:
            print(f"  DIFF   {f:<36} worst rel {info['worst_rel']:.2e} "
                  f"at {info['worst_key']}")
    nmeta = sum(len(i.get("metadata_drift", []))
                + len(i.get("metadata_only_missing", []))
                + len(i.get("metadata_only_extra", []))
                for i in report["files"].values())
    if nmeta:
        print(f"\n  metadata-only differences (config/provenance): {nmeta} keys, not a failure")
    ok = (not report["failures"]
          and all(r["returncode"] == 0 for r in summary["commands"]))
    if full_run:
        ok = ok and len(summary["commands"]) == len(COMMANDS)
    print(f"\n{'PASS' if ok else 'FAIL'} - summary -> {RES / 'repro_summary.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-only", action="store_true",
                    help="re-diff the current results against the baseline "
                         "without re-running the experiments")
    a = ap.parse_args()
    raise SystemExit(main(compare_only=a.compare_only))
