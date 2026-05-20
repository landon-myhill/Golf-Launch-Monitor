"""End-to-end launch monitor pipeline.

Usage:
    python main.py --video test-data/sample.mp4 --out out/result.json \
        [--gyro path/to/gyro.json] [--debug-video out/debug.mp4]

Pipeline:
    1. Load video frames and FPS.
    2. Detect impact frame (motion onset).
    3. Detect ball + marks in N post-impact frames.
    4. Build scale calibration from pre-impact ball diameters.
    5. Compute ball speed, launch angle, spin rate.
    6. Emit JSON; optionally render an annotated debug video.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from calibration import ScaleCalibration, scale_from_ball, tilt_from_gyro
from detection import ClassicalDetector, FrameDetection
from metrics import compute_ball_speed, compute_launch_angle, compute_spin_rate
from tracking import find_impact_frame, track_post_impact


@dataclass
class PipelineResult:
    ball_speed_mph: float
    ball_speed_mps: float
    ball_speed_confidence: float
    launch_angle_deg: float
    launch_angle_confidence: float
    spin_rpm: float
    spin_confidence: float
    spin_aliasing_suspected: bool
    impact_frame_index: int
    frames_used: list[int]
    fps: float
    scale_mm_per_px: float
    notes: list[str]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def run_pipeline(
    video_path: str,
    *,
    gyro_roll_rad: float | None = None,
    debug_video_path: str | None = None,
) -> PipelineResult:
    frames, fps = _load_video(video_path)
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")

    notes: list[str] = []
    if fps < 200:
        notes.append(
            f"video fps={fps:.1f} is below the 240fps the pipeline is tuned for; "
            "accuracy may degrade and spin aliasing is more likely."
        )

    detector = ClassicalDetector()
    impact_index = find_impact_frame(frames)
    tracking = track_post_impact(frames, impact_index, detector)

    pre_diameters = [
        2.0 * d.ball.radius_px
        for d in tracking.pre_impact_detections
        if d.ball is not None
    ]
    if not pre_diameters:
        # Fall back to the impact-frame detection if the ball wasn't visible
        # before motion (rare; usually means the ball is on a tee far from
        # the camera). Use the first post-impact detection instead.
        for det in tracking.detections:
            if det.ball is not None:
                pre_diameters.append(2.0 * det.ball.radius_px)
                break
        notes.append(
            "no pre-impact ball detection; scale calibrated from first "
            "post-impact frame, which may be slightly motion-blurred."
        )
    if not pre_diameters:
        raise RuntimeError("ball never detected; cannot calibrate scale")

    scale = scale_from_ball(pre_diameters)
    tilt = tilt_from_gyro(gyro_roll_rad)
    if abs(tilt.roll_rad) > 0.785:  # ~45°
        notes.append(
            f"gyro roll of {tilt.roll_rad:.2f} rad is unusually large; verify "
            "the camera was held roughly upright."
        )

    speed = compute_ball_speed(tracking.detections, scale, fps)
    angle = compute_launch_angle(tracking.detections, tilt)
    spin = compute_spin_rate(tracking.detections, fps)

    if spin.aliasing_suspected:
        notes.append(
            f"spin rate {spin.spin_rpm:.0f} rpm exceeds the unambiguous range "
            "for this fps; result may be wrapped."
        )

    if debug_video_path:
        _render_debug_video(
            frames=frames,
            fps=fps,
            tracking_detections=tracking.detections,
            speed_mph=speed.speed_mph,
            angle_deg=angle.angle_deg,
            spin_rpm=spin.spin_rpm,
            impact_index=impact_index,
            output_path=debug_video_path,
        )

    return PipelineResult(
        ball_speed_mph=speed.speed_mph,
        ball_speed_mps=speed.speed_mps,
        ball_speed_confidence=speed.confidence,
        launch_angle_deg=angle.angle_deg,
        launch_angle_confidence=angle.confidence,
        spin_rpm=spin.spin_rpm,
        spin_confidence=spin.confidence,
        spin_aliasing_suspected=spin.aliasing_suspected,
        impact_frame_index=impact_index,
        frames_used=list(tracking.frames_used),
        fps=fps,
        scale_mm_per_px=scale.mm_per_pixel,
        notes=notes,
    )


# --------------------------------------------------------------------- I/O

def _load_video(path: str) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def _load_gyro(path: str | None) -> float | None:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data.get("roll_rad")) if "roll_rad" in data else None


def _render_debug_video(
    *,
    frames: list[np.ndarray],
    fps: float,
    tracking_detections: tuple[FrameDetection, ...],
    speed_mph: float,
    angle_deg: float,
    spin_rpm: float,
    impact_index: int,
    output_path: str,
) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    detect_by_idx = {d.frame_index: d for d in tracking_detections}

    overlay_lines = [
        f"speed: {speed_mph:5.1f} mph",
        f"angle: {angle_deg:5.1f} deg",
        f"spin : {spin_rpm:6.0f} rpm",
    ]

    for i, frame in enumerate(frames):
        out = frame.copy()
        if i == impact_index:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)
        det = detect_by_idx.get(i)
        if det and det.ball is not None:
            b = det.ball
            cv2.circle(out, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius_px)), (0, 255, 0), 2)
            cv2.circle(out, (int(round(b.cx)), int(round(b.cy))), 2, (0, 255, 255), -1)
            if det.line is not None:
                _draw_line_overlay(out, b.cx, b.cy, b.radius_px, det.line.angle_rad)
        y0 = 30
        for j, line in enumerate(overlay_lines):
            cv2.putText(out, line, (10, y0 + j * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(out)
    writer.release()


def _draw_line_overlay(img: np.ndarray, cx: float, cy: float, r: float, angle_rad_math: float) -> None:
    # Math-frame angle (y-up) -> image-frame direction.
    import math as _m
    dx = _m.cos(angle_rad_math)
    dy = -_m.sin(angle_rad_math)
    p1 = (int(round(cx - dx * r)), int(round(cy - dy * r)))
    p2 = (int(round(cx + dx * r)), int(round(cy + dy * r)))
    cv2.line(img, p1, p2, (255, 0, 255), 2)


# --------------------------------------------------------------------- CLI

def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Golf launch monitor — Python prototype")
    p.add_argument("--video", required=True, help="Path to 240fps video.")
    p.add_argument("--out", required=True, help="Output JSON path.")
    p.add_argument("--gyro", default=None, help="Optional gyro metadata JSON with roll_rad.")
    p.add_argument("--debug-video", default=None, help="Optional annotated MP4 output.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    result = run_pipeline(
        args.video,
        gyro_roll_rad=_load_gyro(args.gyro),
        debug_video_path=args.debug_video,
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result.to_json(), f, indent=2)
    print(json.dumps(result.to_json(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
