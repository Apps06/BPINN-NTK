"""Compare regenerated JSON against the pre-audit snapshot, expected files only.

`reproduce_all.py` compares every JSON present in results/, which means a file
that was never regenerated (e.g. a stale leftover) trivially "matches" itself.
This script restricts the comparison to the documented outputs and also checks
that each one was actually written during the audit (mtime), so a stale file
cannot pass silently.

    python experiments/compare_results.py [--start ISO8601]

If --start is omitted, the mtime of results/baseline/ is used as the boundary.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
BASE = RES / "baseline"
TOL = 1e-8

EXPECTED = [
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
]

IGNORE_KEYS = ("runtime",)
TIMING_SUFFIXES = ("/train_s", "/seconds")
META_PREFIXES = ("/config", "/provenance")


def is_meta(key: str) -> bool:
    return any(key.startswith(p) for p in META_PREFIXES)


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def compare_one(name: str, start_ts: float) -> dict:
    new = RES / name
    old = BASE / name
    rec = {"file": name}
    if not new.exists():
        return {**rec, "status": "MISSING"}
    rec["written_during_audit"] = new.stat().st_mtime >= start_ts
    if not old.exists():
        return {**rec, "status": "NO_BASELINE"}
    a = json.loads(old.read_text())
    b = json.loads(new.read_text())
    la, lb = dict(leaves(a)), dict(leaves(b))
    bad = []
    meta_drift = []
    worst, worst_key = 0.0, None
    n = 0
    for k in sorted(set(la) & set(lb)):
        if any(t in k.lower() for t in IGNORE_KEYS) or k.endswith(TIMING_SUFFIXES):
            continue
        va, vb = la[k], lb[k]
        if isinstance(va, bool) or isinstance(vb, bool) or not isinstance(va, (int, float)) or not isinstance(vb, (int, float)):
            rel = 0.0 if va == vb else math.inf
        else:
            n += 1
            rel = abs(va - vb) / max(abs(va), abs(vb), 1e-12)
        if is_meta(k):
            if rel > 0:
                meta_drift.append((k, va, vb))
            continue
        if rel > worst:
            worst, worst_key = rel, k
        if rel > TOL:
            bad.append((k, va, vb, rel))
    missing = [k for k in sorted(set(la) - set(lb)) if not is_meta(k)]
    extra = [k for k in sorted(set(lb) - set(la)) if not is_meta(k)]
    status = "MATCH"
    if bad or missing or extra or not rec["written_during_audit"]:
        status = "DIFF"
    return {**rec, "status": status, "numeric_leaves": n,
            "worst_rel": worst, "worst_key": worst_key,
            "n_bad": len(bad), "bad_examples": bad[:8],
            "missing_in_new": missing[:8], "extra_in_new": extra[:8],
            "metadata_drift": meta_drift[:8]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None,
                    help="ISO timestamp; defaults to the baseline directory mtime")
    a = ap.parse_args()
    if a.start:
        start_ts = dt.datetime.fromisoformat(a.start).timestamp()
    else:
        start_ts = BASE.stat().st_mtime
    print(f"audit boundary: {dt.datetime.fromtimestamp(start_ts)}")
    rows = [compare_one(n, start_ts) for n in EXPECTED]
    ok = True
    for r in rows:
        flag = r["status"]
        if flag != "MATCH":
            ok = False
        line = f"  {flag:<12} {r['file']:<32}"
        if flag == "MATCH":
            line += f" worst rel {r['worst_rel']:.2e} ({r['numeric_leaves']} leaves)"
        else:
            line += f" written={r.get('written_during_audit')} bad={r.get('n_bad')}"
        print(line)
        for k, va, vb, rel in r.get("bad_examples", []):
            print(f"      {k}: {va!r} -> {vb!r}  rel={rel:.2e}")
        if r.get("missing_in_new"):
            print(f"      missing: {r['missing_in_new']}")
        if r.get("extra_in_new"):
            print(f"      extra:   {r['extra_in_new']}")
        if r.get("metadata_drift"):
            for k, va, vb in r["metadata_drift"]:
                print(f"      metadata: {k}: {va!r} -> {vb!r}")
    print(f"\n{'PASS' if ok else 'FAIL'} - {sum(r['status']=='MATCH' for r in rows)}/{len(rows)} expected outputs match")
    (RES / "compare_report.json").write_text(json.dumps(rows, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
