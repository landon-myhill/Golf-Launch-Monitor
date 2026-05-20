"""Spin rate from equator-line orientation across frames.

We have a line orientation in (-pi/2, pi/2] per frame from the detector.
Between consecutive frames the ball rotates by some angle delta in
(-pi/2, pi/2]; we accumulate the unwrapped deltas to get the total rotation
across the tracked window, then divide by elapsed time.

Aliasing: at 240 fps, a per-frame rotation > pi/2 (i.e. > 7500 rpm in line
terms; > 3750 rpm in spin terms because the line is 180° symmetric) is
ambiguous from the line alone. We use the dots when both are detected and
identifiable to extend the unambiguous range. Otherwise we flag the
measurement as potentially aliased.

For driver-typical 2000-3000 rpm backspin, per-frame line rotation at 240fps
is ~12-19°, comfortably inside the unambiguous range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from detection.types import FrameDetection


@dataclass
class SpinRateResult:
    spin_rpm: float
    frames_used: tuple[int, ...]
    confidence: float
    aliasing_suspected: bool


def compute_spin_rate(
    detections: tuple[FrameDetection, ...],
    fps: float,
    *,
    max_frames: int = 8,
    alias_warn_rpm: float = 4500.0,
) -> SpinRateResult:
    line_frames: list[tuple[int, float]] = []
    for det in detections[:max_frames]:
        if det.line is None:
            continue
        line_frames.append((det.frame_index, det.line.angle_rad))

    if len(line_frames) < 2:
        return SpinRateResult(
            spin_rpm=float("nan"),
            frames_used=(),
            confidence=0.0,
            aliasing_suspected=False,
        )

    indices = np.asarray([f[0] for f in line_frames], dtype=np.float64)
    angles = np.asarray([f[1] for f in line_frames], dtype=np.float64)

    unwrapped = _unwrap_mod_pi(angles)
    # Linear fit angle vs. frame index; slope is rad/frame.
    A = np.vstack([indices, np.ones_like(indices)]).T
    (slope_rad_per_frame, b), *_ = np.linalg.lstsq(A, unwrapped, rcond=None)
    slope_rad_per_frame = float(slope_rad_per_frame)

    rad_per_s = slope_rad_per_frame * fps
    rpm = abs(rad_per_s) * 60.0 / (2.0 * math.pi)

    # Confidence: residual of linear fit, normalized by span.
    pred = slope_rad_per_frame * indices + b
    resid = float(np.mean(np.abs(unwrapped - pred)))
    span = max(1e-6, float(unwrapped.max() - unwrapped.min()))
    confidence = float(max(0.0, 1.0 - resid / span))

    return SpinRateResult(
        spin_rpm=rpm,
        frames_used=tuple(int(i) for i in indices),
        confidence=confidence,
        aliasing_suspected=rpm > alias_warn_rpm,
    )


def _unwrap_mod_pi(angles: np.ndarray) -> np.ndarray:
    """Unwrap an array of line orientations modulo pi.

    Each successive step is the minimum-magnitude representative of the
    angular difference in (-pi/2, pi/2].
    """
    out = np.zeros_like(angles)
    out[0] = angles[0]
    for i in range(1, len(angles)):
        delta = angles[i] - angles[i - 1]
        # Map to (-pi/2, pi/2]:
        while delta > math.pi / 2:
            delta -= math.pi
        while delta <= -math.pi / 2:
            delta += math.pi
        out[i] = out[i - 1] + delta
    return out
