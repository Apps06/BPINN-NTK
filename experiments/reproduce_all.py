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
    ("figures", [sys.executable, "experiments/make_figures.py"]),
    ("verify", [sys.executable, "experiments/verify_worklog.py"]),
]


def snapshot() -> None:
    BASE.mkdir(exist_ok=True)
    n = 0
    for p in sorted(RES.glob("*.json")):
        dst = BASE / p.name
        if not dst.exists():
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


def skip_key(path: str) -> bool:
    return "runtime" in path.lower()


def compare() -> dict:
    report = {"tolerance_rel": TOL, "files": {}, "failures": []}
    for new in sorted(RES.glob("*.json")):
        old = BASE / new.name
        if not old.exists():
            report["files"][new.name] = {"status": "no-baseline"}
            continue
        a = json.loads(old.read_text())
        b = json.loads(new.read_text())
        la = dict(leaves(a))
        lb = dict(leaves(b))
        only_a = sorted(set(la) - set(lb))
        only_b = sorted(set(lb) - set(la))
        worst = 0.0
        worst_key = None
        nnum = 0
        bad = []
        for k in sorted(set(la) & set(lb)):
            if skip_key(k):
                continue
            va, vb = la[k], lb[k]
            if isinstance(va, bool) or isinstance(vb, bool):
                ok = va == vb
                rel = 0.0 if ok else math.inf
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                nnum += 1
                denom = max(abs(va), abs(vb), 1e-12)
                rel = abs(va - vb) / denom
            else:
                ok = va == vb
                rel = 0.0 if ok else math.inf
            if rel > worst:
                worst, worst_key = rel, k
            if rel > TOL:
                bad.append({"key": k, "baseline": va, "new": vb, "rel": rel})
        status = "match"
        if only_a or only_b or bad:
            status = "DIFF"
            report["failures"].append(new.name)
        report["files"][new.name] = {
            "status": status,
            "numeric_leaves": nnum,
            "worst_rel": worst,
            "worst_key": worst_key,
            "missing_in_new": only_a[:10],
            "extra_in_new": only_b[:10],
            "n_bad": len(bad),
            "bad_examples": bad[:10],
        }
    return report


def main() -> int:
    LOGS.mkdir(exist_ok=True)
    snapshot()
    summary = {"commands": []}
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
    ok = (not report["failures"]
          and all(r["returncode"] == 0 for r in summary["commands"])
          and len(summary["commands"]) == len(COMMANDS))
    print(f"\n{'PASS' if ok else 'FAIL'} - summary -> {RES / 'repro_summary.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
