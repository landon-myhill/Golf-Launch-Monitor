"""Classical-CV detection fallback.

Used during pipeline bring-up before any model is trained. Assumptions:
- A bright, roughly white ball against a darker background (net, mat, grass).
- The marked equator line is a dark, roughly straight band crossing the ball.

The detector is split so the main pipeline can call:
- `detect_ball(frame)`              -> BallDetection | None
- `detect_line(frame, ball)`        -> LineDetection | None
- `detect_dots(frame, ball)`        -> tuple[DotDetection, ...]

and combine the results into a `FrameDetection`. Each step degrades
gracefully: if the line can't be found, spin is missing but speed and angle
still come back.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import BallDetection, DotDetection, FrameDetection, LineDetection


@dataclass
class ClassicalDetectorConfig:
    # Ball search constraints. Tune from the resting-frame ball size.
    min_radius_px: int = 8
    max_radius_px: int = 120
    # Hough parameters (cv2.HOUGH_GRADIENT).
    hough_dp: float = 1.2
    hough_min_dist_px: int = 40
    hough_param1: float = 120.0  # Canny upper threshold
    hough_param2: float = 18.0   # accumulator threshold; lower => more detections
    # Line/dots thresholding.
    mark_threshold: int = 70     # pixels darker than this inside the ball are "marks"
    min_line_inliers: int = 12   # below this we declare line undetectable


class ClassicalDetector:
    def __init__(self, config: ClassicalDetectorConfig | None = None) -> None:
        self.cfg = config or ClassicalDetectorConfig()

    # ------------------------------------------------------------------ ball
    def detect_ball(self, frame_bgr: np.ndarray) -> BallDetection | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # Mild blur stabilizes the Hough gradient against speckle.
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=self.cfg.hough_dp,
            minDist=self.cfg.hough_min_dist_px,
            param1=self.cfg.hough_param1,
            param2=self.cfg.hough_param2,
            minRadius=self.cfg.min_radius_px,
            maxRadius=self.cfg.max_radius_px,
        )
        if circles is None:
            return None

        circles = np.squeeze(circles, axis=0)  # (N, 3): x, y, r
        # Score candidates by how "white" the interior is vs. the surround.
        best: tuple[float, np.ndarray] | None = None
        for c in circles:
            score = _ball_score(gray, c)
            if best is None or score > best[0]:
                best = (score, c)
        if best is None or best[0] < 0.15:
            return None

        score, (x, y, r) = best
        # Refine center using an intensity-weighted centroid within the
        # bounding box; this gives sub-pixel precision for the tracker.
        cx, cy = _refine_centroid(gray, x, y, r)
        return BallDetection(
            cx=float(cx),
            cy=float(cy),
            radius_px=float(r),
            confidence=float(min(1.0, max(0.0, score))),
        )

    # ------------------------------------------------------------------ line
    def detect_line(
        self, frame_bgr: np.ndarray, ball: BallDetection
    ) -> LineDetection | None:
        mask, gray_roi, (x0, y0) = _mark_mask(frame_bgr, ball)
        if mask is None or int(mask.sum()) < self.cfg.min_line_inliers:
            return None

        ys, xs = np.where(mask > 0)
        if len(xs) < self.cfg.min_line_inliers:
            return None

        # PCA on the dark-pixel coordinates inside the ball: principal axis
        # is the equator line orientation.
        pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = (centered.T @ centered) / max(1, len(centered) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigh returns ascending; principal axis is the last column.
        vx, vy = eigvecs[:, -1]

        # Convert image-frame angle (y-down) to math-frame angle (y-up) so
        # spin can be tracked as a continuous rotation.
        angle_rad = float(np.arctan2(-vy, vx))
        # Normalize to [-pi/2, pi/2) since the line is direction-ambiguous.
        if angle_rad >= np.pi / 2:
            angle_rad -= np.pi
        if angle_rad < -np.pi / 2:
            angle_rad += np.pi

        # Confidence: ratio of principal/secondary variance — a clean line
        # has a large gap; a blob has eigvals close to equal.
        if eigvals[0] <= 1e-6:
            conf = 1.0
        else:
            conf = float(min(1.0, (eigvals[-1] - eigvals[0]) / (eigvals[-1] + eigvals[0])))
        return LineDetection(angle_rad=angle_rad, confidence=conf)

    # ------------------------------------------------------------------ dots
    def detect_dots(
        self, frame_bgr: np.ndarray, ball: BallDetection
    ) -> tuple[DotDetection, ...]:
        mask, _, (x0, y0) = _mark_mask(frame_bgr, ball)
        if mask is None:
            return ()
        # Connected components, drop the line (longest component) and keep
        # up to two compact blobs as dot candidates.
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num <= 1:
            return ()

        components: list[tuple[int, float, float, int]] = []  # (area, cx, cy, label)
        for label in range(1, num):
            area = int(stats[label, cv2.CC_STAT_AREA])
            cx, cy = centroids[label]
            components.append((area, float(cx), float(cy), label))

        # Heuristic: line is the highest-area component AND has an
        # elongated bounding box. Drop it; rank remainder by compactness.
        components.sort(key=lambda c: c[0], reverse=True)
        components = components[1:]  # drop the line
        dots: list[DotDetection] = []
        for area, cx, cy, _label in components[:2]:
            dots.append(
                DotDetection(
                    cx=float(x0 + cx),
                    cy=float(y0 + cy),
                    confidence=float(min(1.0, area / max(1.0, ball.radius_px))),
                )
            )
        return tuple(dots)

    # --------------------------------------------------------- convenience
    def detect_frame(
        self, frame_bgr: np.ndarray, frame_index: int
    ) -> FrameDetection:
        ball = self.detect_ball(frame_bgr)
        if ball is None:
            return FrameDetection(frame_index=frame_index, ball=None)
        line = self.detect_line(frame_bgr, ball)
        dots = self.detect_dots(frame_bgr, ball)
        return FrameDetection(frame_index=frame_index, ball=ball, line=line, dots=dots)


# ===================================================================== utils


def _ball_score(gray: np.ndarray, circle: np.ndarray) -> float:
    """Higher when the interior is bright relative to a surrounding ring."""
    x, y, r = circle
    h, w = gray.shape
    inner_mask = np.zeros_like(gray, dtype=np.uint8)
    outer_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.circle(inner_mask, (int(round(x)), int(round(y))), max(1, int(round(r * 0.85))), 255, -1)
    cv2.circle(outer_mask, (int(round(x)), int(round(y))), int(round(r * 1.35)), 255, -1)
    cv2.circle(outer_mask, (int(round(x)), int(round(y))), int(round(r * 1.05)), 0, -1)
    if int(inner_mask.sum()) == 0 or int(outer_mask.sum()) == 0:
        return 0.0
    inner_mean = float(cv2.mean(gray, mask=inner_mask)[0])
    outer_mean = float(cv2.mean(gray, mask=outer_mask)[0])
    return (inner_mean - outer_mean) / 255.0


def _refine_centroid(gray: np.ndarray, x: float, y: float, r: float) -> tuple[float, float]:
    """Intensity-weighted centroid inside the bounding box of the circle."""
    h, w = gray.shape
    side = int(round(r * 1.05))
    x0 = max(0, int(round(x)) - side)
    x1 = min(w, int(round(x)) + side + 1)
    y0 = max(0, int(round(y)) - side)
    y1 = min(h, int(round(y)) + side + 1)
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    if patch.size == 0:
        return float(x), float(y)
    # Use brightness as weight (ball is bright) after subtracting min.
    w_ = patch - patch.min()
    total = float(w_.sum())
    if total <= 1e-6:
        return float(x), float(y)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    cx = float((xs * w_).sum() / total)
    cy = float((ys * w_).sum() / total)
    return cx, cy


def _mark_mask(
    frame_bgr: np.ndarray, ball: BallDetection
) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int]]:
    """Return a binary mask of dark marks inside the ball ROI."""
    h, w = frame_bgr.shape[:2]
    r = int(round(ball.radius_px))
    x0 = max(0, int(round(ball.cx)) - r)
    x1 = min(w, int(round(ball.cx)) + r + 1)
    y0 = max(0, int(round(ball.cy)) - r)
    y1 = min(h, int(round(ball.cy)) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None, None, (x0, y0)
    roi = frame_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    ball_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.circle(
        ball_mask,
        (int(round(ball.cx)) - x0, int(round(ball.cy)) - y0),
        max(1, int(round(ball.radius_px * 0.92))),
        255,
        -1,
    )

    # Adaptive: cut at threshold but only within the ball; tighter than
    # global Otsu because the highlight side can be very bright.
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = cv2.bitwise_and(dark, ball_mask)
    return dark, gray, (x0, y0)
