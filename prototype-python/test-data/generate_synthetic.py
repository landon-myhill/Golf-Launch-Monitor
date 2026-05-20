"""Synthetic 240fps clip generator for end-to-end pipeline validation.

Renders a marked golf ball at rest for a baseline period, then launches it
at a configurable speed/angle/spin and writes:

  <out>.mp4   — the video
  <out>.json  — ground truth metadata the validator compares against

Limitations: 2D side-view render only — no real 3D pose, no motion blur, no
lens distortion. Good enough to exercise the whole pipeline (detection,
impact, calibration, metrics) without real footage. Real-video validation
still required before any accuracy claims.

Usage:
    python -m test-data.generate_synthetic \
        --out test-data/synthetic_driver.mp4 \
        --speed-mph 150 --angle-deg 12 --spin-rpm 2700
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np


BALL_DIAMETER_MM = 42.67
MPS_PER_MPH = 0.44704


def render(
    out_path: str,
    *,
    speed_mph: float = 150.0,
    angle_deg: float = 12.0,
    spin_rpm: float = 2700.0,
    fps: float = 240.0,
    width: int = 1280,
    height: int = 720,
    ball_radius_px: int = 36,
    baseline_frames: int = 30,
    post_impact_frames: int = 24,
) -> dict:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    mm_per_px = BALL_DIAMETER_MM / (2 * ball_radius_px)
    speed_mps = speed_mph * MPS_PER_MPH
    speed_px_per_frame = (speed_mps / mm_per_px * 1000.0) / fps  # mm/s -> px/frame

    angle_rad = math.radians(angle_deg)
    vx = speed_px_per_frame * math.cos(angle_rad)
    vy = -speed_px_per_frame * math.sin(angle_rad)  # image-y grows down

    spin_rad_per_frame = (spin_rpm / 60.0) * 2.0 * math.pi / fps

    # Start near the left so the ball stays in-frame for the tracking window.
    x0 = width * 0.25
    y0 = height * 0.65

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open {out_path} for writing")

    rng = np.random.default_rng(7)

    for i in range(baseline_frames + post_impact_frames):
        frame = _background(width, height, rng)
        if i < baseline_frames:
            cx, cy = x0, y0
            line_angle = 0.0  # at rest
        else:
            k = i - baseline_frames
            cx = x0 + vx * k
            cy = y0 + vy * k
            line_angle = spin_rad_per_frame * k
        _draw_ball(frame, cx, cy, ball_radius_px, line_angle)
        writer.write(frame)
    writer.release()

    truth = {
        "video": os.path.basename(out_path),
        "fps": fps,
        "width": width,
        "height": height,
        "ball_radius_px": ball_radius_px,
        "mm_per_pixel": mm_per_px,
        "speed_mph": speed_mph,
        "speed_mps": speed_mps,
        "launch_angle_deg": angle_deg,
        "spin_rpm": spin_rpm,
        "impact_frame_index": baseline_frames,
        "baseline_frames": baseline_frames,
        "post_impact_frames": post_impact_frames,
    }
    truth_path = os.path.splitext(out_path)[0] + ".json"
    with open(truth_path, "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=2)
    return truth


def _background(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    # Mid-gray with light noise — emulates net + indoor lighting.
    base = np.full((height, width, 3), 110, dtype=np.uint8)
    noise = rng.integers(-2, 3, size=(height, width, 1), dtype=np.int16)
    out = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return out


def _draw_ball(frame: np.ndarray, cx: float, cy: float, r: int, line_angle_rad: float) -> None:
    cxi, cyi = int(round(cx)), int(round(cy))
    cv2.circle(frame, (cxi, cyi), r, (240, 240, 240), -1, lineType=cv2.LINE_AA)
    # Equator line — thick black band across the ball.
    dx = math.cos(line_angle_rad)
    dy = -math.sin(line_angle_rad)  # math-frame angle -> image-frame direction
    p1 = (int(round(cx - dx * r)), int(round(cy - dy * r)))
    p2 = (int(round(cx + dx * r)), int(round(cy + dy * r)))
    cv2.line(frame, p1, p2, (20, 20, 20), thickness=max(3, r // 8), lineType=cv2.LINE_AA)
    # Two dots, 90° from line plane (perpendicular to the line direction).
    perp_x, perp_y = -dy, dx
    dot_r = max(2, r // 6)
    for sign in (-1, 1):
        # Offset toward the ball surface but stay inside so the dot is visible.
        ox = int(round(cx + perp_x * r * 0.55 * sign))
        oy = int(round(cy + perp_y * r * 0.55 * sign))
        cv2.circle(frame, (ox, oy), dot_r, (20, 20, 20), -1, lineType=cv2.LINE_AA)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render a synthetic 240fps launch clip.")
    p.add_argument("--out", required=True)
    p.add_argument("--speed-mph", type=float, default=150.0)
    p.add_argument("--angle-deg", type=float, default=12.0)
    p.add_argument("--spin-rpm", type=float, default=2700.0)
    p.add_argument("--fps", type=float, default=240.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--ball-radius-px", type=int, default=36)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    truth = render(
        args.out,
        speed_mph=args.speed_mph,
        angle_deg=args.angle_deg,
        spin_rpm=args.spin_rpm,
        fps=args.fps,
        width=args.width,
        height=args.height,
        ball_radius_px=args.ball_radius_px,
    )
    print(json.dumps(truth, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
