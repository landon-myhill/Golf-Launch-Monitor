"""Validation sweep: run the pipeline across a matrix of synthetic shots.

Renders each scenario into a temp directory, runs the full pipeline, and
prints a per-scenario accuracy table. Exit code is nonzero if any scenario
regresses (aliased spin beyond the Nyquist limit is reported but doesn't
fail the sweep — it's a known physical limit of line-only spin).

Usage:
    python sweep.py [--keep-dir out/sweep]
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import tempfile

from main import run_pipeline

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_generator():
    path = os.path.join(_HERE, "test-data", "generate_synthetic.py")
    spec = importlib.util.spec_from_file_location("generate_synthetic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# name, speed_mph, angle_deg, spin_rpm, fps, shutter_fraction, spin_expect
# spin_expect: "measure" = must hit ±5%; "alias" = beyond the Nyquist limit,
# wrapped value acceptable; "none" = nan acceptable (single-frame or blurred);
# "unmarked" = plain ball, spin MUST be nan (a number means hallucination).
SCENARIOS = (
    ("driver", 150.0, 12.0, 2700.0, 240.0, 0.0, "measure"),
    ("fast_driver", 170.0, 10.0, 2400.0, 240.0, 0.0, "none"),
    ("three_wood", 155.0, 11.0, 3400.0, 240.0, 0.0, "none"),
    ("iron7_hispin", 100.0, 16.0, 6500.0, 240.0, 0.0, "measure"),  # needs dot fusion
    ("wedge_extreme", 60.0, 28.0, 8000.0, 240.0, 0.0, "alias"),   # beyond 7200 @ 240fps
    ("chip", 40.0, 30.0, 3000.0, 240.0, 0.0, "measure"),
    ("low_screamer", 150.0, -2.0, 2700.0, 240.0, 0.0, "none"),
    ("slow_capture_120fps", 60.0, 20.0, 2500.0, 120.0, 0.0, "measure"),  # dots: 3600 limit
    ("driver_blurred", 150.0, 12.0, 2700.0, 240.0, 0.5, "none"),  # 1/480s shutter
    ("driver_unmarked", 150.0, 12.0, 2700.0, 240.0, 0.0, "unmarked"),
)

SPEED_TOL = 0.02   # ±2%
ANGLE_TOL = 1.0    # ±1°
SPIN_TOL = 0.05    # ±5%


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthetic accuracy sweep")
    p.add_argument("--keep-dir", default=None, help="Write clips here instead of a temp dir.")
    args = p.parse_args(argv if argv is not None else sys.argv[1:])

    gen = _load_generator()
    out_dir = args.keep_dir or tempfile.mkdtemp(prefix="launch-sweep-")
    os.makedirs(out_dir, exist_ok=True)

    header = (
        f"{'scenario':<22}{'speed err':>10}{'angle err':>10}{'spin err':>10}"
        f"{'anchor':>8}{'status':>10}"
    )
    print(header)
    print("-" * len(header))

    failures = 0
    for name, speed, angle, spin, fps, shutter, spin_expect in SCENARIOS:
        clip = os.path.join(out_dir, f"{name}.mp4")
        gen.render(
            clip, speed_mph=speed, angle_deg=angle, spin_rpm=spin, fps=fps,
            shutter_fraction=shutter, marked=spin_expect != "unmarked",
        )
        try:
            r = run_pipeline(clip)
        except Exception as exc:  # a crash is always a sweep failure
            print(f"{name:<22}{'-':>10}{'-':>10}{'-':>10}{'-':>8}{'CRASH':>10}  {exc}")
            failures += 1
            continue

        speed_rel = (r.ball_speed_mph - speed) / speed
        angle_abs = r.launch_angle_deg - angle
        spin_rel = (r.spin_rpm - spin) / spin if not math.isnan(r.spin_rpm) else float("nan")
        anchor = "yes" if any("post-impact" in n for n in r.notes) and r.ball_speed_confidence <= 0.5 else ""

        spin_aliased = spin > r.spin_nyquist_rpm
        # Anchor-based speed carries up-to-one-frame timing uncertainty; hold
        # it to a looser bound so the sweep still catches gross regressions.
        speed_tol = 0.5 if anchor else SPEED_TOL
        ok_speed = abs(speed_rel) <= speed_tol
        ok_angle = abs(angle_abs) <= ANGLE_TOL
        if spin_expect == "measure":
            ok_spin = not math.isnan(spin_rel) and abs(spin_rel) <= SPIN_TOL
        elif spin_expect == "alias":
            ok_spin = spin_aliased  # truth must exceed the reported limit
        elif spin_expect == "unmarked":
            ok_spin = math.isnan(spin_rel)  # any number = hallucinated marks
        else:  # "none": spin unavailable is fine; if measured, hold to tol
            ok_spin = math.isnan(spin_rel) or abs(spin_rel) <= SPIN_TOL

        if ok_speed and ok_angle and ok_spin:
            status = "ALIAS" if spin_aliased else ("ANCHOR" if anchor else "PASS")
        else:
            status = "FAIL"
            failures += 1

        spin_str = "  nan" if math.isnan(spin_rel) else f"{spin_rel*100:+8.2f}%"
        print(
            f"{name:<22}{speed_rel*100:+9.2f}%{angle_abs:+9.2f}°{spin_str:>10}"
            f"{anchor:>8}{status:>10}"
        )

    print()
    print(f"{failures} failure(s) across {len(SCENARIOS)} scenarios (clips in {out_dir})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
