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
    shutter_fraction: float = 0.0,
    marked: bool = True,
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
        if i < baseline_frames:
            frame = _background(width, height, rng)
            _draw_ball(frame, x0, y0, ball_radius_px, 0.0, marked=marked)  # at rest
        else:
            k = i - baseline_frames
            if shutter_fraction <= 0.0:
                frame = _background(width, height, rng)
                _draw_ball(
                    frame, x0 + vx * k, y0 + vy * k, ball_radius_px,
                    spin_rad_per_frame * k, marked=marked,
                )
            else:
                # Motion blur: average sub-frame renders across the exposure
                # window, centered on the frame timestamp so the streak
                # centroid coincides with the crisp-frame ball position.
                n_sub = 9
                acc = np.zeros((height, width, 3), dtype=np.float32)
                for j in range(n_sub):
                    t = k + shutter_fraction * (j / (n_sub - 1) - 0.5)
                    sub = _background(width, height, rng)
                    _draw_ball(
                        sub, x0 + vx * t, y0 + vy * t, ball_radius_px,
                        spin_rad_per_frame * t, marked=marked,
                    )
                    acc += sub
                frame = (acc / n_sub).astype(np.uint8)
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
        "shutter_fraction": shutter_fraction,
        "marked": marked,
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


def _draw_ball(
    frame: np.ndarray,
    cx: float,
    cy: float,
    r: int,
    line_angle_rad: float,
    marked: bool = True,
) -> dict | None:
    """Render the marked ball with sub-pixel accuracy.

    Naive cv2.circle at integer centers puts the half-coverage edge near
    r + 0.5 px and quantizes the ball position to whole pixels, which
    poisons the ground truth (speed/scale errors >1%). We instead draw a
    supersampled ROI and box-downsample it, and shrink the drawn radius by
    half a supersampled pixel to cancel the coverage bias, so the rendered
    edge lands at exactly r and the center at exactly (cx, cy).
    """
    ss = 8  # supersampling factor
    h, w = frame.shape[:2]
    pad = r + max(3, r // 8) + 4
    x0 = max(0, int(math.floor(cx - pad)))
    y0 = max(0, int(math.floor(cy - pad)))
    x1 = min(w, int(math.ceil(cx + pad)) + 1)
    y1 = min(h, int(math.ceil(cy + pad)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None  # ball fully out of frame

    roi = frame[y0:y1, x0:x1]
    hi = cv2.resize(roi, ((x1 - x0) * ss, (y1 - y0) * ss), interpolation=cv2.INTER_NEAREST)

    def to_hi(px: float, py: float) -> tuple[int, int]:
        # Low-res pixel center u maps to hi-res coordinate u*ss + (ss-1)/2.
        return (
            int(round((px - x0) * ss + (ss - 1) / 2)),
            int(round((py - y0) * ss + (ss - 1) / 2)),
        )

    center_hi = to_hi(cx, cy)
    r_hi = int(round(r * ss - 0.5))
    cv2.circle(hi, center_hi, r_hi, (240, 240, 240), -1, lineType=cv2.LINE_AA)

    if not marked:
        roi[:] = cv2.resize(hi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        return {"cx": cx, "cy": cy, "radius_px": float(r), "dots": {}}

    # Equator line — thick black band across the ball.
    dx = math.cos(line_angle_rad)
    dy = -math.sin(line_angle_rad)  # math-frame angle -> image-frame direction
    p1 = to_hi(cx - dx * r, cy - dy * r)
    p2 = to_hi(cx + dx * r, cy + dy * r)
    cv2.line(hi, p1, p2, (20, 20, 20), thickness=max(3, r // 8) * ss, lineType=cv2.LINE_AA)

    # Two dots of DIFFERENT sizes, 90° from the line plane (perpendicular to
    # the line direction). The size asymmetry breaks the 180° rotational
    # symmetry — see shared/ball-marking-spec. Primary (+perp) is the big one.
    perp_x, perp_y = -dy, dx
    dots = {}
    for sign, key, dot_r_lo in ((1, "primary", max(3, r // 5)), (-1, "secondary", max(2, r // 9))):
        # Offset toward the ball surface but stay inside so the dot is visible.
        dot_x = cx + perp_x * r * 0.55 * sign
        dot_y = cy + perp_y * r * 0.55 * sign
        cv2.circle(hi, to_hi(dot_x, dot_y), dot_r_lo * ss, (20, 20, 20), -1, lineType=cv2.LINE_AA)
        dots[key] = {"cx": dot_x, "cy": dot_y, "radius_px": dot_r_lo}

    roi[:] = cv2.resize(hi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return {"cx": cx, "cy": cy, "radius_px": float(r), "dots": dots}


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
    p.add_argument(
        "--unmarked",
        action="store_true",
        help="Render a plain white ball with no line/dot markings "
        "(speed/angle only; spin should come back NaN).",
    )
    p.add_argument(
        "--shutter-fraction",
        type=float,
        default=0.0,
        help="Exposure time as a fraction of the frame interval (0 = crisp; "
        "0.5 emulates a 1/480s shutter at 240fps and produces motion blur).",
    )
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
        shutter_fraction=args.shutter_fraction,
        marked=not args.unmarked,
    )
    print(json.dumps(truth, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
