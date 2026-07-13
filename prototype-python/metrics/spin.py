"""Spin rate from equator-line orientation across frames.

We have a line orientation in (-pi/2, pi/2] per frame from the detector.
Between consecutive frames the ball rotates by some angle delta in
(-pi/2, pi/2]; we accumulate the unwrapped deltas to get the total rotation
across the tracked window, then divide by elapsed time.

Aliasing: the line is 180°-symmetric, so per-frame rotation is only
unambiguous while |delta| < pi/2 — a Nyquist limit of fps/4 rev/s, i.e.
15 * fps rpm (3600 rpm at 240 fps). Spin above that limit wraps DOWN to a
plausible-looking low value.

Dot disambiguation: the marking spec places a large primary dot and a small
secondary dot on opposite poles. When both are detected and distinguishable
by area, the primary dot's bearing from the ball center rotates with full
2π period. The dot bearing is noisy (a few degrees) but only has to select
which half-turn branch (delta, delta±pi) the precise line measurement is
on, so the fused estimate keeps line precision while doubling the
unambiguous range to 30 * fps rpm (7200 rpm at 240 fps). Spin beyond THAT
(extreme wedges at 8000-10000+ rpm) still wraps and needs >240 fps capture.

For driver-typical 2000-3000 rpm backspin, per-frame line rotation at 240fps
is ~12-19°, comfortably inside even the line-only range.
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
    nyquist_rpm: float = float("nan")  # max unambiguous spin at this fps


def compute_spin_rate(
    detections: tuple[FrameDetection, ...],
    fps: float,
    *,
    max_frames: int = 8,
    alias_margin: float = 0.8,
    dot_area_ratio: float = 1.4,  # min primary/secondary area to trust dot ID
) -> SpinRateResult:
    # Line symmetry is mod pi, so |delta| < pi/2 per frame is the line-only
    # limit (15 * fps rpm). With an identified primary dot every step, the
    # branch ambiguity is broken up to |delta| < pi (30 * fps rpm).
    line_nyquist_rpm = 15.0 * fps

    samples: list[tuple[int, float, float | None]] = []  # (idx, line, dot bearing)
    for det in detections[:max_frames]:
        if det.line is None:
            continue
        samples.append((det.frame_index, det.line.angle_rad, _primary_dot_bearing(det, dot_area_ratio)))

    if len(samples) < 2:
        return SpinRateResult(
            spin_rpm=float("nan"),
            frames_used=(),
            confidence=0.0,
            aliasing_suspected=False,
            nyquist_rpm=line_nyquist_rpm,
        )

    indices = np.asarray([s[0] for s in samples], dtype=np.float64)

    unwrapped, dots_used_every_step = _unwrap_fused(samples)
    nyquist_rpm = 30.0 * fps if dots_used_every_step else line_nyquist_rpm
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
        # Measurements near the Nyquist limit may be wrapped; spin above the
        # limit wraps down and is undetectable from the line alone.
        aliasing_suspected=rpm > alias_margin * nyquist_rpm,
        nyquist_rpm=nyquist_rpm,
    )


def _primary_dot_bearing(det: FrameDetection, area_ratio: float) -> float | None:
    """Bearing (math-frame, mod 2π) of the identified primary dot, or None.

    Identification requires both dots visible with a clear size gap; a lone
    dot could be either pole, and near-equal areas mean the ID would be a
    coin flip that corrupts the branch selection.
    """
    if det.ball is None or len(det.dots) < 2:
        return None
    ranked = sorted(det.dots, key=lambda d: d.area_px, reverse=True)
    if ranked[0].area_px < area_ratio * max(1e-6, ranked[1].area_px):
        return None
    primary = ranked[0]
    return math.atan2(-(primary.cy - det.ball.cy), primary.cx - det.ball.cx)


def _unwrap_fused(
    samples: list[tuple[int, float, float | None]],
) -> tuple[np.ndarray, bool]:
    """Unwrap line orientations, using dot bearings to pick the ±π branch.

    Per step the line gives delta in (-pi/2, pi/2] up to a multiple of π.
    When both endpoints have a primary-dot bearing, the bearing delta
    (mod 2π) selects k ∈ {-1, 0, 1} in `delta + kπ`. The dot bearing is
    coarse but only needs to be within π/2 of the truth to pick correctly.
    Returns the cumulative angles and whether every step was dot-guided.
    """
    out = np.zeros(len(samples))
    out[0] = samples[0][1]
    dots_every_step = True
    for i in range(1, len(samples)):
        delta = samples[i][1] - samples[i - 1][1]
        # Map to (-pi/2, pi/2]:
        while delta > math.pi / 2:
            delta -= math.pi
        while delta <= -math.pi / 2:
            delta += math.pi

        prev_bearing = samples[i - 1][2]
        cur_bearing = samples[i][2]
        if prev_bearing is not None and cur_bearing is not None:
            dot_delta = cur_bearing - prev_bearing
            while dot_delta > math.pi:
                dot_delta -= 2.0 * math.pi
            while dot_delta <= -math.pi:
                dot_delta += 2.0 * math.pi
            delta = min(
                (delta + k * math.pi for k in (-1, 0, 1)),
                key=lambda d: abs(d - dot_delta),
            )
        else:
            dots_every_step = False
        out[i] = out[i - 1] + delta
    return out, dots_every_step


def _unwrap_mod_pi(angles: np.ndarray) -> np.ndarray:
    """Line-only unwrap (mod π); kept for tests and as the no-dots baseline."""
    unwrapped, _ = _unwrap_fused([(i, float(a), None) for i, a in enumerate(angles)])
    return unwrapped
