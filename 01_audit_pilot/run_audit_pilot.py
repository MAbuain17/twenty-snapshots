"""Verify raw IPIN 2025 Track 7 HDF5 files and reproduce the training-only pilot."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "pilot"
RUNS_PILOT = ROOT / "runs" / "pilot"


def compare_audit(new_audit: dict, ref_audit: dict) -> list[str]:
    issues: list[str] = []
    for key, ref in ref_audit["audit"].items():
        cur = new_audit["audit"].get(key)
        if cur is None:
            issues.append(f"Missing audit key: {key}")
            continue
        for field in ("rows", "seconds", "median_ms", "max_ms", "suspect_quaternions", "zero_cir_pct"):
            if cur[field] != ref[field]:
                issues.append(f"{key}.{field}: got {cur[field]}, expected {ref[field]}")
    nr, rr = new_audit["training_only"], ref_audit["training_only"]
    if nr["n"] != rr["n"]:
        issues.append(f"training_only.n: got {nr['n']}, expected {rr['n']}")
    for m in ("median_m", "p95_m"):
        if abs(nr[m] - rr[m]) > 0.01:
            issues.append(f"training_only.{m}: diff {abs(nr[m] - rr[m]):.4f} m > 0.01 m")
    for m in ("under2_pct", "over5_pct"):
        if abs(nr[m] - rr[m]) > 0.05:
            issues.append(f"training_only.{m}: diff {abs(nr[m] - rr[m]):.4f} pp > 0.05 pp")
    return issues


def compare_burst(new_burst: dict, ref_burst: dict) -> list[str]:
    issues: list[str] = []
    for k, ref in ref_burst.items():
        cur = new_burst.get(k)
        if cur is None:
            issues.append(f"Missing burst length {k}")
            continue
        if cur["n"] != ref["n"]:
            issues.append(f"burst[{k}].n: got {cur['n']}, expected {ref['n']}")
        for m in ("median_m", "p95_m"):
            if abs(cur[m] - ref[m]) > 0.01:
                issues.append(f"burst[{k}].{m}: diff {abs(cur[m] - ref[m]):.4f} m > 0.01 m")
        if abs(cur["over5_pct"] - ref["over5_pct"]) > 0.05:
            issues.append(f"burst[{k}].over5_pct: diff {abs(cur['over5_pct'] - ref['over5_pct']):.4f} pp > 0.05 pp")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--mode", choices=("audit", "both"), default="both")
    args = parser.parse_args()

    RUNS_PILOT.mkdir(parents=True, exist_ok=True)
    args.data.mkdir(parents=True, exist_ok=True)

    audit_out = RUNS_PILOT / "audit.json"
    res = subprocess.run(
        [sys.executable, str(PILOT_DIR / "check.py"), str(args.data)],
        capture_output=True,
        text=True,
        check=True,
    )
    audit_out.write_text(res.stdout, encoding="utf-8")
    new_audit = json.loads(res.stdout)
    ref_audit = json.loads((PILOT_DIR / "audit.json").read_text(encoding="utf-8"))
    issues = compare_audit(new_audit, ref_audit)

    summary = {"audit_match": len(issues) == 0, "audit_issues": issues}

    if args.mode == "both":
        burst_out = RUNS_PILOT / "burst.json"
        res_b = subprocess.run(
            [sys.executable, str(PILOT_DIR / "burst.py"), str(args.data)],
            capture_output=True,
            text=True,
            check=True,
        )
        burst_out.write_text(res_b.stdout, encoding="utf-8")
        new_burst = json.loads(res_b.stdout)
        ref_burst = json.loads((PILOT_DIR / "burst.json").read_text(encoding="utf-8"))
        b_issues = compare_burst(new_burst, ref_burst)
        summary["burst_match"] = len(b_issues) == 0
        summary["burst_issues"] = b_issues
        issues.extend(b_issues)

    (RUNS_PILOT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
