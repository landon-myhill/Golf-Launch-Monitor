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
    min_line_inliers: int = 12       # below this we declare line undetectable
    # Otsu always finds a split, so an UNMARKED ball would yield a "dark"
    # mask from shading noise and hallucinate a line (and therefore spin).
    # Real ink marks must be far darker than the ball and cover a small,
    # bounded fraction of it.
    mark_min_contrast: int = 50      # ball median minus mark mean, 0-255 scale
    mark_max_fraction: float = 0.45  # marks can't cover half the ball (shadow)
    mark_min_fraction: float = 0.02  # or nearly none of it (noise speckle)
    # Reject balls whose circle extends past the frame edge: the visible
    # sliver's centroid is systematically biased and poisons speed/angle.
    border_margin_px: int = 2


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
            return self._detect_ball_blurred(gray)

        circles = np.squeeze(circles, axis=0)  # (N, 3): x, y, r
        # Score candidates by how "white" the interior is vs. the surround.
        best: tuple[float, np.ndarray] | None = None
        for c in circles:
            score = _ball_score(gray, c)
            if best is None or score > best[0]:
                best = (score, c)
        if best is None or best[0] < 0.15:
            # No crisp circle scored well; the ball may be a motion-blur
            # streak (Hough can latch onto a streak end with a poor score).
            return self._detect_ball_blurred(gray)

        score, (x, y, r) = best
        # A marginal score often means Hough latched onto the semicircular
        # END of a motion-blur streak — its center is offset from the true
        # ball position by up to half the streak length. If the bright
        # component under the circle is elongated, trust the streak instead.
        if score < 0.3:
            streak = self._streak_at(gray, float(x), float(y))
            if streak is not None:
                return streak
        # A partially out-of-frame ball yields a clipped centroid; drop it
        # so the metrics layer falls back to its rest-position anchor
        # instead of ingesting a biased point.
        h, w = gray.shape
        m = self.cfg.border_margin_px
        if x - r < -m or y - r < -m or x + r > w - 1 + m or y + r > h - 1 + m:
            return None
        # Refine center using an intensity-weighted centroid within the
        # bounding box; this gives sub-pixel precision for the tracker.
        cx, cy = _refine_centroid(gray, x, y, r)
        # Refine radius to sub-pixel: the Hough radius is quantized and
        # biased, and it feeds the mm/px scale, so any radius error becomes
        # a proportional speed error.
        r_refined = _refine_radius(gray, cx, cy, float(r))
        return BallDetection(
            cx=float(cx),
            cy=float(cy),
            radius_px=float(r_refined),
            confidence=float(min(1.0, max(0.0, score))),
        )

    def _detect_ball_blurred(self, gray: np.ndarray) -> BallDetection | None:
        """Recover a fast-moving ball from its motion-blur streak.

        A blurred ball is a bright elongated blob. Its centroid is the ball's
        mid-exposure position (exact for a symmetric exposure window, and any
        constant offset cancels in the velocity fit), and the streak's minor
        axis equals the ball diameter. Surface marks are smeared, so callers
        must not run line/dot detection on the result (`blurred=True`).
        """
        labels, stats, centroids, frame_median = self._bright_components(gray)
        best: tuple[float, BallDetection] | None = None
        for label in range(1, stats.shape[0]):
            det = self._component_ball(gray, labels, stats, centroids, label, frame_median)
            if det is None:
                continue
            area = float(stats[label, cv2.CC_STAT_AREA])
            if best is None or area > best[0]:
                best = (area, det)
        return best[1] if best else None

    def _streak_at(self, gray: np.ndarray, x: float, y: float) -> BallDetection | None:
        """If the bright component under (x, y) is an elongated streak,
        return its centroid-based detection; None if compact or invalid."""
        labels, stats, centroids, frame_median = self._bright_components(gray)
        xi = int(round(x))
        yi = int(round(y))
        h, w = gray.shape
        if not (0 <= xi < w and 0 <= yi < h):
            return None
        label = int(labels[yi, xi])
        if label == 0:
            return None
        det = self._component_ball(gray, labels, stats, centroids, label, frame_median)
        if det is None or not det.blurred:
            return None
        return det

    def _bright_components(self, gray: np.ndarray):
        _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # The smeared ball marks carve dark holes/bands through the streak,
        # splitting it into fragments whose centroids are badly biased.
        # Close with a mark-scale kernel so the streak is one solid blob.
        k = 2 * self.cfg.min_radius_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
        return labels, stats, centroids, float(np.median(gray))

    def _component_ball(
        self,
        gray: np.ndarray,
        labels: np.ndarray,
        stats: np.ndarray,
        centroids: np.ndarray,
        label: int,
        frame_median: float,
    ) -> BallDetection | None:
        h, w = gray.shape
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < np.pi * self.cfg.min_radius_px**2:
            return None
        x, y, bw, bh = (int(stats[label, k]) for k in (
            cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        m = self.cfg.border_margin_px
        if x <= m or y <= m or x + bw >= w - m or y + bh >= h - m:
            return None  # clipped streak has a biased centroid
        comp_mask = (labels == label)
        comp_mean = float(gray[comp_mask].mean())
        if comp_mean - frame_median < 15.0:
            return None  # not bright enough to be the ball
        pts = np.column_stack(np.nonzero(comp_mask)[::-1]).astype(np.float32)
        (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(pts)
        minor, major = sorted((rw, rh))
        radius = minor / 2.0
        if not (self.cfg.min_radius_px <= radius <= self.cfg.max_radius_px):
            return None
        return BallDetection(
            cx=float(centroids[label][0]),
            cy=float(centroids[label][1]),
            radius_px=float(radius),
            confidence=0.4,
            blurred=major > 1.3 * max(1.0, minor),
        )

    # ------------------------------------------------------------------ line
    def detect_line(
        self, frame_bgr: np.ndarray, ball: BallDetection
    ) -> LineDetection | None:
        mask, gray_roi, (x0, y0) = _mark_mask(frame_bgr, ball, self.cfg)
        if mask is None or int(mask.sum()) < self.cfg.min_line_inliers:
            return None

        # The mask contains the line AND the two dots; the dots sit
        # perpendicular to the line and can drag the PCA axis by tens of
        # degrees. Keep only the largest connected component — the line has
        # more area than either dot.
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num > 2:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = np.where(labels == largest, mask, 0).astype(np.uint8)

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
        mask, _, (x0, y0) = _mark_mask(frame_bgr, ball, self.cfg)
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

        # Heuristic: line is the highest-area component. Drop it; keep up to
        # two remaining blobs (largest first, so dots[0] is the primary dot
        # under the two-size marking spec) after a noise floor on area.
        components.sort(key=lambda c: c[0], reverse=True)
        components = components[1:]  # drop the line
        dots: list[DotDetection] = []
        for area, cx, cy, _label in components[:2]:
            if area < 8:
                continue  # speckle, not a dot
            dots.append(
                DotDetection(
                    cx=float(x0 + cx),
                    cy=float(y0 + cy),
                    confidence=float(min(1.0, area / max(1.0, ball.radius_px))),
                    area_px=float(area),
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
        if ball.blurred:
            # Surface marks are smeared across the streak; line/dot angles
            # extracted from them would be garbage.
            return FrameDetection(frame_index=frame_index, ball=ball)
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


def _refine_radius(gray: np.ndarray, cx: float, cy: float, r0: float) -> float:
    """Sub-pixel radius via radial edge-crossing, median over many rays.

    For each of 72 rays from the (refined) center we sample the intensity
    profile out to 1.5*r0 and find where it first drops below the midpoint
    between the ball's interior brightness and the surround, interpolating
    between samples for sub-pixel precision. The median over rays makes the
    estimate robust to the dark equator line/dots (which darken only a few
    rays) and to the highlight gradient.

    Falls back to r0 whenever the profile is too ambiguous to trust.
    """
    h, w = gray.shape
    n_rays = 72
    step = 0.25  # px between radial samples
    radii = np.arange(r0 * 0.5, r0 * 1.5, step, dtype=np.float32)
    if len(radii) < 8:
        return r0
    thetas = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)

    # Sample all rays with bilinear interpolation via cv2.remap.
    xs = cx + np.outer(np.cos(thetas), radii)
    ys = cy + np.outer(np.sin(thetas), radii)
    valid_rays = (
        (xs.min(axis=1) >= 0) & (xs.max(axis=1) <= w - 1)
        & (ys.min(axis=1) >= 0) & (ys.max(axis=1) <= h - 1)
    )
    if valid_rays.sum() < n_rays // 3:
        return r0
    profiles = cv2.remap(
        gray.astype(np.float32),
        xs.astype(np.float32),
        ys.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    inner = float(np.median(profiles[valid_rays][:, : len(radii) // 4]))
    outer = float(np.median(profiles[valid_rays][:, -len(radii) // 8 :]))
    if inner - outer < 20.0:  # not enough contrast to place an edge
        return r0
    mid = 0.5 * (inner + outer)

    crossings: list[float] = []
    for ray_idx in np.flatnonzero(valid_rays):
        p = profiles[ray_idx]
        below = p < mid
        # First crossing beyond 0.6*r0 (skip interior marks near the center).
        start = int((r0 * 0.6 - radii[0]) / step)
        for j in range(max(1, start), len(p)):
            if below[j] and not below[j - 1]:
                # Linear interpolation between samples j-1 and j.
                frac = (p[j - 1] - mid) / max(1e-6, p[j - 1] - p[j])
                crossings.append(float(radii[j - 1] + frac * step))
                break
    if len(crossings) < n_rays // 4:
        return r0
    refined = float(np.median(crossings))
    # Reject wild refinements; the Hough estimate is coarse but sane.
    if not (0.7 * r0 <= refined <= 1.3 * r0):
        return r0
    return refined


def _mark_mask(
    frame_bgr: np.ndarray,
    ball: BallDetection,
    cfg: ClassicalDetectorConfig | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int]]:
    """Return a binary mask of dark marks inside the ball ROI.

    Returns (None, None, origin) when no *genuine* marks are present —
    an unmarked ball must yield no mask, not a shading-noise mask.
    """
    cfg = cfg or ClassicalDetectorConfig()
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

    # Reject hallucinated marks: Otsu splits ANY distribution, so validate
    # that the "marks" are truly dark ink on a bright ball, not shading.
    ball_pixels = gray[ball_mask > 0]
    dark_pixels = gray[dark > 0]
    if ball_pixels.size == 0 or dark_pixels.size == 0:
        return None, None, (x0, y0)
    fraction = dark_pixels.size / ball_pixels.size
    contrast = float(np.median(ball_pixels)) - float(dark_pixels.mean())
    if (
        contrast < cfg.mark_min_contrast
        or not (cfg.mark_min_fraction <= fraction <= cfg.mark_max_fraction)
    ):
        return None, None, (x0, y0)
    return dark, gray, (x0, y0)
