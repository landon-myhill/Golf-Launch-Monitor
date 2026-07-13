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
    used_anchor: bool = False  # True when the pre-impact rest anchor was needed


def compute_ball_speed(
    detections: tuple[FrameDetection, ...],
    scale: ScaleCalibration,
    fps: float,
    *,
    max_frames: int = 5,
    anchor: tuple[float, float, float] | None = None,
) -> BallSpeedResult:
    """Speed from a linear fit of tracked centroids.

    `anchor` is an optional (frame_index, x, y) fallback point — typically
    the ball's pre-impact rest position stamped at impact_index - 0.5 —
    used when fewer than 2 post-impact detections exist (fast shots exit
    the field of view within a frame or two). The half-frame timestamp
    carries up to ±0.5 frame of timing uncertainty, so anchor-based speeds
    are capped at 0.5 confidence.
    """
    pts = _stack(detections, max_frames)
    used_anchor = False
    if pts is None and anchor is not None:
        single = _stack(detections, max_frames, min_points=1)
        if single is not None:
            ai, ax, ay = anchor
            indices = np.concatenate([[ai], single[0]])
            xs = np.concatenate([[ax], single[1]])
            ys = np.concatenate([[ay], single[2]])
            pts = (indices, xs, ys)
            used_anchor = True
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
    if used_anchor:
        confidence = min(confidence, 0.5)

    return BallSpeedResult(
        speed_mph=speed_mph,
        speed_mps=speed_mps,
        frames_used=tuple(int(i) for i in indices),
        confidence=confidence,
        used_anchor=used_anchor,
    )


def _stack(
    detections: tuple[FrameDetection, ...], max_frames: int, min_points: int = 2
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
    if len(indices) < min_points:
        return None
    return np.asarray(indices, dtype=np.float64), np.asarray(xs), np.asarray(ys)


def _linfit(t: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Return (slope, mean residual abs in v-units)."""
    A = np.vstack([t, np.ones_like(t)]).T
    (m, b), *_ = np.linalg.lstsq(A, v, rcond=None)
    resid = float(np.mean(np.abs(v - (m * t + b))))
    return float(m), resid
