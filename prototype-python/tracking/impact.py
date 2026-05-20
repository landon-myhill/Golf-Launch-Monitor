"""Detect the impact frame.

We don't assume the ball is at any fixed position — the user might place the
ball anywhere in the frame. So we look for motion *onset*: the first frame
where the inter-frame difference jumps well above the resting noise floor.

The ball's motion is localized: only a few thousand pixels (the ball plus
its destination) actually change. Whole-frame mean-abs-difference dilutes
that signal against ambient sensor noise, so we instead compute the
max mean-abs-diff over a coarse tile grid and threshold that.

The frame whose tile-max MAD first spikes above baseline is `impact_index`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ImpactDetectorConfig:
    baseline_frames: int = 15      # frames assumed to be "ball at rest"
    spike_sigma: float = 6.0       # how many σ above baseline to call impact
    min_absolute_mad: float = 4.0  # floor on tile-max MAD (0-255 scale)
    tile_rows: int = 6             # grid resolution for localizing motion
    tile_cols: int = 10


def find_impact_frame(frames: list[np.ndarray], cfg: ImpactDetectorConfig | None = None) -> int:
    """Return the 0-based index of the first frame after the ball leaves rest.

    Raises ValueError if no impact is found (e.g. video has no shot).
    """
    cfg = cfg or ImpactDetectorConfig()
    if len(frames) < cfg.baseline_frames + 2:
        raise ValueError(
            f"need at least {cfg.baseline_frames + 2} frames to detect impact"
        )

    mads = _tile_max_mad_series(frames, cfg.tile_rows, cfg.tile_cols)
    baseline = mads[: cfg.baseline_frames]
    mu = float(np.mean(baseline))
    sigma = float(np.std(baseline)) + 1e-6
    threshold = max(cfg.min_absolute_mad, mu + cfg.spike_sigma * sigma)

    for i in range(cfg.baseline_frames, len(mads)):
        if mads[i] > threshold:
            return i
    raise ValueError("no motion spike found; video may be empty or pre-impact only")


def _tile_max_mad_series(
    frames: list[np.ndarray], tile_rows: int, tile_cols: int
) -> np.ndarray:
    """Per-frame max tile mean-abs-diff vs. previous frame (0..255 scale).

    Localized motion (a ball) lights up one tile strongly; ambient sensor
    noise averages out across tiles. Tile-max is therefore a much sharper
    onset signal than full-frame MAD.
    """
    out = np.zeros(len(frames), dtype=np.float32)
    prev_gray: np.ndarray | None = None
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if prev_gray is None:
            out[i] = 0.0
        else:
            diff = np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).astype(np.float32)
            h, w = diff.shape
            th = h // tile_rows
            tw = w // tile_cols
            if th < 2 or tw < 2:
                out[i] = float(np.mean(diff))
            else:
                # Reshape into tiles and take the per-tile mean, then max.
                cropped = diff[: th * tile_rows, : tw * tile_cols]
                tiles = cropped.reshape(tile_rows, th, tile_cols, tw).mean(axis=(1, 3))
                out[i] = float(tiles.max())
        prev_gray = gray
    return out
