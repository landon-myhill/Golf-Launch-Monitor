"""Pixel-to-real-world scale from the known ball diameter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

BALL_DIAMETER_MM = 42.67  # USGA conforming golf ball, 1.68"


@dataclass(frozen=True)
class ScaleCalibration:
    mm_per_pixel: float
    source_diameters_px: tuple[float, ...]

    def px_to_mm(self, px: float) -> float:
        return px * self.mm_per_pixel

    def px_to_m(self, px: float) -> float:
        return px * self.mm_per_pixel * 1e-3


def scale_from_ball(ball_diameters_px: Iterable[float]) -> ScaleCalibration:
    """Median-pixel-diameter -> mm/px scale.

    Median is used (not mean) so a single bad detection at the edge of the
    blur cone doesn't drag the calibration. We expect 2-5 stable detections
    from the pre-impact frames.
    """
    diameters = tuple(float(d) for d in ball_diameters_px if d > 0)
    if not diameters:
        raise ValueError("scale_from_ball needs at least one positive diameter")
    sorted_d = sorted(diameters)
    n = len(sorted_d)
    median = sorted_d[n // 2] if n % 2 else 0.5 * (sorted_d[n // 2 - 1] + sorted_d[n // 2])
    return ScaleCalibration(
        mm_per_pixel=BALL_DIAMETER_MM / median,
        source_diameters_px=diameters,
    )
