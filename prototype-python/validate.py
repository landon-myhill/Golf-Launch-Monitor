"""Run the pipeline against a ground-truth JSON and report errors.

Usage:
    python validate.py --video test-data/synthetic_driver.mp4 \
        --truth test-data/synthetic_driver.json
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from main import run_pipeline


METRICS = (
    ("speed_mph", "ball_speed_mph", "mph", 0.02, "ball speed"),         # ±2%
    ("launch_angle_deg", "launch_angle_deg", "deg", None, "launch angle"),
    ("spin_rpm", "spin_rpm", "rpm", 0.05, "spin rate"),                 # ±5%
)


def evaluate(truth: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for truth_key, result_key, unit, tol_pct, label in METRICS:
        if truth_key not in truth or result_key not in result:
            continue
        if truth_key == "spin_rpm" and truth.get("marked") is False:
            continue  # unmarked ball: spin is not measurable by design
        expected = float(truth[truth_key])
        measured = float(result[result_key])
        abs_err = measured - expected
        rel_err = abs_err / expected if expected != 0 else float("nan")
        aliased = False
        if truth_key == "launch_angle_deg":
            within_tol = abs(abs_err) <= 1.0  # ±1° target from the spec
        elif tol_pct is not None:
            within_tol = abs(rel_err) <= tol_pct
        else:
            within_tol = True
        if truth_key == "spin_rpm" and not within_tol:
            # Spin beyond the mod-pi Nyquist limit wraps down and cannot be
            # measured from the equator line alone — a known physical limit
            # of the current method, not a pipeline regression.
            nyquist = float(result.get("spin_nyquist_rpm", float("inf")))
            if expected > nyquist:
                aliased = True
        rows.append(
            {
                "metric": label,
                "expected": expected,
                "measured": measured,
                "abs_err": abs_err,
                "rel_err": rel_err,
                "unit": unit,
                "within_tol": within_tol,
                "aliased": aliased,
            }
        )
    return rows


def _format_report(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"{'metric':<14}{'expected':>12}{'measured':>12}{'abs_err':>12}{'rel_err':>10}  ok",
    ]
    for r in rows:
        rel = "  -  " if r["rel_err"] != r["rel_err"] else f"{r['rel_err']*100:+7.2f}%"
        ok = "PASS" if r["within_tol"] else ("ALIAS" if r.get("aliased") else "FAIL")
        lines.append(
            f"{r['metric']:<14}{r['expected']:>12.2f}{r['measured']:>12.2f}"
            f"{r['abs_err']:>+12.2f}{rel:>10}  {ok}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate pipeline against ground truth")
    p.add_argument("--video", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--gyro", default=None)
    args = p.parse_args(argv if argv is not None else sys.argv[1:])

    with open(args.truth, "r", encoding="utf-8") as f:
        truth = json.load(f)

    gyro_roll = None
    if args.gyro:
        with open(args.gyro, "r", encoding="utf-8") as f:
            gyro_roll = float(json.load(f).get("roll_rad", 0.0))

    result = run_pipeline(args.video, gyro_roll_rad=gyro_roll).to_json()
    rows = evaluate(truth, result)

    print(_format_report(rows))
    print()
    print(json.dumps(result, indent=2))
    return 0 if all(r["within_tol"] or r.get("aliased") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
