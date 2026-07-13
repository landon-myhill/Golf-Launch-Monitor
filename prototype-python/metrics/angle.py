"""Launch angle from tracked centroids.

Image y grows downward, so a positive launch angle (ball rising) corresponds
to negative dy in image space. We flip y before fitting so the returned
angle is the natural "degrees above horizontal" convention.

We also apply gyro roll correction so a tilted camera doesn't bias the
result; pitch/yaw are not corrected (a single side camera can't recover
them from gyro alone).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from calibration.tilt import TiltCorrection
from detection.types import FrameDetection


@dataclass
class LaunchAngleResult:
    angle_deg: float
    frames_used: tuple[int, ...]
    confidence: float


def compute_launch_angle(
    detections: tuple[FrameDetection, ...],
    tilt: TiltCorrection,
    *,
    max_frames: int = 5,
    anchor: tuple[float, float] | None = None,
) -> LaunchAngleResult:
    """Launch angle from a linear fit of tracked centroids.

    `anchor` is an optional (x, y) fallback point — the ball's pre-impact
    rest position — used when only one post-impact detection exists.
    Unlike speed, angle needs no timing, so the anchor costs nothing in
    accuracy beyond the rest-detection's centroid noise.
    """
    indices: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    for det in detections[:max_frames]:
        if det.ball is None:
            continue
        indices.append(det.frame_index)
        xs.append(det.ball.cx)
        ys.append(det.ball.cy)
    if len(indices) == 1 and anchor is not None:
        indices.insert(0, indices[0] - 1)
        xs.insert(0, anchor[0])
        ys.insert(0, anchor[1])
    if len(indices) < 2:
        raise ValueError("need at least 2 ball detections to compute launch angle")

    xs_arr = np.asarray(xs)
    ys_arr = np.asarray(ys)

    # Apply tilt correction in image-space displacement, then flip y so
    # "up" is positive before the angle atan.
    dx_raw = xs_arr - xs_arr[0]
    dy_raw = ys_arr - ys_arr[0]
    dx_rot, dy_rot = _rotate_array(dx_raw, dy_raw, tilt)
    # Flip y for math frame.
    dy_math = -dy_rot

    # Linear fit dy_math = m * dx_rot + b; m is tan(launch_angle).
    A = np.vstack([dx_rot, np.ones_like(dx_rot)]).T
    (m, b), *_ = np.linalg.lstsq(A, dy_math, rcond=None)
    angle_rad = math.atan2(
        float(np.sum(dy_math * dx_rot)),
        float(np.sum(dx_rot * dx_rot)) + 1e-9,
    )
    # atan2 of weighted sums is equivalent to the slope direction; use it
    # because it stays well-defined when dx is near zero.
    angle_deg = math.degrees(angle_rad)

    # Confidence: 1 - normalized residual.
    pred = m * dx_rot + b
    span = max(1e-6, float(np.hypot(dx_rot.max() - dx_rot.min(),
                                    dy_math.max() - dy_math.min())))
    resid = float(np.mean(np.abs(dy_math - pred)))
    confidence = float(max(0.0, 1.0 - resid / span))

    return LaunchAngleResult(
        angle_deg=angle_deg,
        frames_used=tuple(int(i) for i in indices),
        confidence=confidence,
    )


def _rotate_array(dx: np.ndarray, dy: np.ndarray, tilt: TiltCorrection) -> tuple[np.ndarray, np.ndarray]:
    c = math.cos(-tilt.roll_rad)
    s = math.sin(-tilt.roll_rad)
    return c * dx - s * dy, s * dx + c * dy
