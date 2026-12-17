"""Inspect official evaluation JSON; coverage is NOT a competition score."""
import argparse
import json
import math
from pathlib import Path

KERNEL_SHAPES = {
    "conv1d_prefill": ("64x512", "1x16384"),
    "conv1d_decode": ("512", "64"),
    "gdn_prefill": ("64x512", "1x16384"),
    "gdn_decode": ("512", "64"),
    "gated_rmsnorm": ("1048576", "1024"),
}
E2E_SCENARIOS = (
    "prefill_b1_t4096", "prefill_b8_t512", "prefill_b8_t4096",
    "decode_b1_ctx4096", "decode_b64_ctx1024",
)


def normalize(value):
    return str(value).lower().replace("×", "x").replace(",", "").replace(" ", "")


def valid_timing(row):
    try:
        return all(math.isfinite(float(row[k])) and float(row[k]) > 0
                   for k in ("baseline_ms", "submission_ms")) and not row.get("error")
    except (KeyError, ValueError, TypeError):
        return False


def inspect(report, scope="all", slots=None):
    selected = slots or tuple(KERNEL_SHAPES)
    failures, missing, rows = [], [], []
    if scope != "e2e":
        for slot in selected:
            result = report.get("kernels", {}).get(slot, {})
            if result.get("provided") is not True or result.get("passed") is not True:
                failures.append(slot + ": missing or failed")
            timings = result.get("timing", [])
            if not timings or any(not valid_timing(row) for row in timings):
                failures.append(slot + ": missing or invalid timing")
            observed = {normalize(row.get("shape")) for row in timings if valid_timing(row)}
            missing.extend(f"{slot}:{s}" for s in KERNEL_SHAPES[slot] if s not in observed)
            rows.extend((slot, str(row.get("shape")), row) for row in timings)
    if scope != "kernels":
        e = report.get("e2e", {})
        correctness = e.get("correctness", {})
        if correctness.get("passed") is not True or e.get("error"):
            failures.append("e2e: correctness failed or missing")
        timings = e.get("timing", [])
        if not timings or any(not valid_timing(row) for row in timings):
            failures.append("e2e: missing or invalid timing")
        observed = {row.get("scenario") for row in timings if valid_timing(row)}
        missing.extend("e2e:" + s for s in E2E_SCENARIOS if s not in observed)
        rows.extend(("e2e", row.get("scenario"), row) for row in timings)
        for key in ("top1", "top1_strict", "kl_mean", "mismatches"):
            if key in correctness:
                print(f"{key}: {correctness[key]}")
    print(f"GPU: {report.get('gpu', 'unknown')}")
    print(f"{'component':18} {'case':25} {'base ms':>12} {'ours ms':>12} {'ratio':>9}  unit")
    for component, case, row in rows:
        if valid_timing(row):
            base, ours = float(row["baseline_ms"]), float(row["submission_ms"])
            print(f"{component:18} {str(case):25} {base:12.5f} {ours:12.5f} {base/ours:8.3f}x  {row.get('unit', '')}")
    print("Correctness/timing gate:", "FAIL" if failures else "PASS")
    for f in failures:
        print("  FAIL", f)
    print("Missing announced workload labels:", ", ".join(missing) or "none")
    print("Coverage is label-based only; verify official decode rounds/units and evaluator version.")
    return failures, missing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--scope", choices=("all", "kernels", "e2e"), default="all")
    p.add_argument("--slots", help="comma-separated kernel names")
    p.add_argument("--require-scoring-shapes", action="store_true")
    a = p.parse_args()
    slots = a.slots.split(",") if a.slots else None
    failures, missing = inspect(json.loads(a.report.read_text()), a.scope, slots)
    raise SystemExit(bool(failures or (a.require_scoring_shapes and missing)))


if __name__ == "__main__":
    main()
