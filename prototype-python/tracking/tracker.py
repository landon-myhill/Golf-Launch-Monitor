"""Post-impact ball tracker.

Runs the detector on each of the N frames following impact, returning the
ordered list of FrameDetections. The detector itself does sub-pixel centroid
refinement; this layer just orchestrates and trims.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from detection.types import FrameDetection


class _Detector(Protocol):
    def detect_frame(self, frame_bgr: np.ndarray, frame_index: int) -> FrameDetection: ...


@dataclass
class TrackingResult:
    impact_index: int
    frames_used: tuple[int, ...]
    detections: tuple[FrameDetection, ...]
    pre_impact_detections: tuple[FrameDetection, ...]


def track_post_impact(
    frames: list[np.ndarray],
    impact_index: int,
    detector: _Detector,
    *,
    num_frames: int = 8,
    pre_impact_frames: int = 5,
) -> TrackingResult:
    """Detect the ball in the impact frame and the `num_frames - 1` after it.

    Also runs the detector on a few pre-impact frames so the calibration
    layer can read a stable ball diameter before motion blur kicks in.
    """
    if not 0 <= impact_index < len(frames):
        raise ValueError(f"impact_index {impact_index} out of range")

    end = min(len(frames), impact_index + num_frames)
    post = tuple(
        detector.detect_frame(frames[i], i) for i in range(impact_index, end)
    )

    pre_start = max(0, impact_index - pre_impact_frames)
    pre = tuple(
        detector.detect_frame(frames[i], i) for i in range(pre_start, impact_index)
    )

    return TrackingResult(
        impact_index=impact_index,
        frames_used=tuple(range(impact_index, end)),
        detections=post,
        pre_impact_detections=pre,
    )
