"""Shared detection result types.

These types are the contract between detection backends and the rest of the
pipeline. Both the classical fallback and the (future) YOLO backend produce
the same `FrameDetection` so downstream modules don't care which ran.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BallDetection:
    cx: float            # sub-pixel x
    cy: float            # sub-pixel y
    radius_px: float     # detected radius
    confidence: float    # 0..1
    # True when the ball was recovered from a motion-blur streak rather than
    # a crisp circle. The centroid/radius are still usable (streak centroid =
    # mid-exposure position), but surface marks are smeared, so line/dot
    # detection is skipped on blurred detections.
    blurred: bool = False


@dataclass(frozen=True)
class LineDetection:
    """Equator line within the ball's bounding box.

    angle_rad is measured CCW from the image x-axis (standard math
    convention, after flipping image-y), in the range [-pi/2, pi/2). Two
    line orientations 180° apart are indistinguishable from the line alone;
    the dot detections (when available) break the ambiguity.
    """
    angle_rad: float
    confidence: float


@dataclass(frozen=True)
class DotDetection:
    cx: float
    cy: float
    confidence: float
    # Component area in px². The marking spec uses two different dot sizes;
    # the larger ("primary") dot is identified by area so its bearing can be
    # tracked through full 2π rotations.
    area_px: float = 0.0


@dataclass(frozen=True)
class FrameDetection:
    frame_index: int
    ball: BallDetection | None
    line: LineDetection | None = None
    dots: tuple[DotDetection, ...] = field(default_factory=tuple)

    @property
    def has_ball(self) -> bool:
        return self.ball is not None
