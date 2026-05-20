"""Ball speed from tracked centroids.

Linear-fit displacement across the first N post-impact frames where the ball
was detected, convert pixels -> meters via the scale calibration, divide by
the inter-frame interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibration.scale import ScaleCalibration
from detection.types import FrameDetection

MPS_TO_MPH = 2.23693629


@dataclass
class BallSpeedResult:
    speed_mph: float
    speed_mps: float
    frames_used: tuple[int, ...]
    confidence: float  # 0..1, derived from the linear fit residuals


def compute_ball_speed(
    detections: tuple[FrameDetection, ...],
    scale: ScaleCalibration,
    fps: float,
    *,
    max_frames: int = 5,
) -> BallSpeedResult:
    pts = _stack(detections, max_frames)
    if pts is None:
        raise ValueError("need at least 2 ball detections to compute speed")

    indices, xs, ys = pts
    t = indices / fps  # seconds, relative origin doesn't matter for speed

    # Linear fits in each axis; speed = sqrt(vx^2 + vy^2) in pixels/sec.
    vx_px, rx = _linfit(t, xs)
    vy_px, ry = _linfit(t, ys)
    v_px_per_s = float(np.hypot(vx_px, vy_px))

    speed_mps = v_px_per_s * scale.mm_per_pixel * 1e-3
    speed_mph = speed_mps * MPS_TO_MPH

    # Confidence shrinks with normalized residual error.
    span = max(1e-6, float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())))
    confidence = float(max(0.0, 1.0 - (rx + ry) / span))

    return BallSpeedResult(
        speed_mph=speed_mph,
        speed_mps=speed_mps,
        frames_used=tuple(int(i) for i in indices),
        confidence=confidence,
    )


def _stack(
    detections: tuple[FrameDetection, ...], max_frames: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    indices: list[int] = []
    xs: list[float] = []
    ys: list[float] = []
    for det in detections[:max_frames]:
        if det.ball is None:
            continue
        indices.append(det.frame_index)
        xs.append(det.ball.cx)
        ys.append(det.ball.cy)
    if len(indices) < 2:
        return None
    return np.asarray(indices, dtype=np.float64), np.asarray(xs), np.asarray(ys)


def _linfit(t: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Return (slope, mean residual abs in v-units)."""
    A = np.vstack([t, np.ones_like(t)]).T
    (m, b), *_ = np.linalg.lstsq(A, v, rcond=None)
    resid = float(np.mean(np.abs(v - (m * t + b))))
    return float(m), resid
