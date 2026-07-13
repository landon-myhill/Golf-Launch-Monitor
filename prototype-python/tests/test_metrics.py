"""Unit tests for the metrics layer (no video decoding needed)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from calibration.scale import ScaleCalibration, scale_from_ball
from calibration.tilt import TiltCorrection, tilt_from_gyro
from detection.types import BallDetection, DotDetection, FrameDetection, LineDetection
from metrics.angle import compute_launch_angle
from metrics.speed import compute_ball_speed
from metrics.spin import compute_spin_rate, _unwrap_mod_pi


def _ball_track(
    *,
    start=(100.0, 400.0),
    vx: float = 30.0,
    vy: float = -8.0,
    n: int = 5,
    first_index: int = 10,
    spin_rad_per_frame: float | None = None,
    with_dots: bool = False,
) -> tuple[FrameDetection, ...]:
    dets = []
    for k in range(n):
        cx = start[0] + vx * k
        cy = start[1] + vy * k
        line = None
        dots: tuple[DotDetection, ...] = ()
        if spin_rad_per_frame is not None:
            angle = spin_rad_per_frame * k
            # Detector reports line orientation folded into [-pi/2, pi/2).
            folded = math.remainder(angle, math.pi)
            if folded >= math.pi / 2:
                folded -= math.pi
            if folded < -math.pi / 2:
                folded += math.pi
            line = LineDetection(angle_rad=folded, confidence=1.0)
            if with_dots:
                # Primary dot perpendicular to the line (math frame), mod 2pi;
                # image y is flipped. Secondary is opposite and smaller.
                bearing = angle + math.pi / 2
                dots = tuple(
                    DotDetection(
                        cx=cx + 20.0 * math.cos(bearing + off),
                        cy=cy - 20.0 * math.sin(bearing + off),
                        confidence=1.0,
                        area_px=area,
                    )
                    for off, area in ((0.0, 150.0), (math.pi, 50.0))
                )
        dets.append(
            FrameDetection(
                frame_index=first_index + k,
                ball=BallDetection(cx=cx, cy=cy, radius_px=36.0, confidence=1.0),
                line=line,
                dots=dots,
            )
        )
    return tuple(dets)


# ------------------------------------------------------------------- scale

def test_scale_median_odd_and_even():
    assert scale_from_ball([70.0, 72.0, 74.0]).mm_per_pixel == pytest.approx(42.67 / 72.0)
    assert scale_from_ball([70.0, 74.0]).mm_per_pixel == pytest.approx(42.67 / 72.0)


def test_scale_median_resists_outlier():
    cal = scale_from_ball([72.0, 72.2, 71.8, 140.0])
    assert cal.mm_per_pixel == pytest.approx(42.67 / 72.1, rel=1e-3)


def test_scale_rejects_empty_and_nonpositive():
    with pytest.raises(ValueError):
        scale_from_ball([])
    with pytest.raises(ValueError):
        scale_from_ball([0.0, -5.0])


# ------------------------------------------------------------------- speed

def test_speed_matches_synthetic_track():
    fps = 240.0
    scale = ScaleCalibration(mm_per_pixel=0.6, source_diameters_px=(71.1,))
    track = _ball_track(vx=40.0, vy=-10.0)
    result = compute_ball_speed(track, scale, fps)
    v_px = math.hypot(40.0, -10.0) * fps
    assert result.speed_mps == pytest.approx(v_px * 0.6 * 1e-3, rel=1e-9)
    assert not result.used_anchor
    assert result.confidence > 0.9


def test_speed_requires_two_points_without_anchor():
    scale = ScaleCalibration(mm_per_pixel=0.6, source_diameters_px=(71.1,))
    track = _ball_track(n=1)
    with pytest.raises(ValueError):
        compute_ball_speed(track, scale, 240.0)


def test_speed_anchor_fallback_used_and_capped():
    fps = 240.0
    scale = ScaleCalibration(mm_per_pixel=0.6, source_diameters_px=(71.1,))
    track = _ball_track(n=1, first_index=31, start=(600.0, 350.0))
    # Rest anchor half a frame before the single detection.
    result = compute_ball_speed(track, scale, fps, anchor=(30.5, 100.0, 400.0))
    assert result.used_anchor
    assert result.confidence <= 0.5
    v_px = math.hypot(500.0, -50.0) / 0.5 * fps  # displacement over 0.5 frames
    assert result.speed_mps == pytest.approx(v_px * 0.6 * 1e-3, rel=1e-6)


# ------------------------------------------------------------------- angle

def test_launch_angle_flips_image_y():
    track = _ball_track(vx=30.0, vy=-30.0)  # rising in image space
    result = compute_launch_angle(track, TiltCorrection(roll_rad=0.0))
    assert result.angle_deg == pytest.approx(45.0, abs=1e-6)


def test_launch_angle_roll_correction():
    # Convention (see calibration.tilt): positive roll_rad means measured
    # angles read low, and the correction adds the roll back. A true 12deg
    # launch that appears at 7deg is recovered with roll_rad=+5deg.
    roll = math.radians(5.0)
    apparent = math.radians(12.0) - roll
    track = _ball_track(vx=30.0 * math.cos(apparent), vy=-30.0 * math.sin(apparent))
    result = compute_launch_angle(track, tilt_from_gyro(roll))
    assert result.angle_deg == pytest.approx(12.0, abs=0.05)


def test_launch_angle_anchor_fallback():
    track = _ball_track(n=1, start=(400.0, 300.0))
    result = compute_launch_angle(
        track, TiltCorrection(roll_rad=0.0), anchor=(300.0, 400.0)
    )
    assert result.angle_deg == pytest.approx(45.0, abs=1e-6)


# -------------------------------------------------------------------- spin

def test_unwrap_mod_pi_continuous_rotation():
    per_frame = math.radians(20.0)
    raw = []
    for k in range(8):
        a = per_frame * k
        folded = math.remainder(a, math.pi)
        if folded >= math.pi / 2:
            folded -= math.pi
        if folded < -math.pi / 2:
            folded += math.pi
        raw.append(folded)
    unwrapped = _unwrap_mod_pi(np.asarray(raw))
    assert unwrapped[-1] == pytest.approx(per_frame * 7, abs=1e-9)


def test_spin_rate_recovered_below_nyquist():
    fps = 240.0
    rpm = 2700.0
    spin_rad_per_frame = rpm / 60.0 * 2.0 * math.pi / fps
    track = _ball_track(n=8, spin_rad_per_frame=spin_rad_per_frame)
    result = compute_spin_rate(track, fps)
    assert result.spin_rpm == pytest.approx(rpm, rel=1e-6)
    assert not result.aliasing_suspected
    assert result.nyquist_rpm == pytest.approx(3600.0)


def test_spin_aliasing_flag_fires_near_nyquist():
    fps = 240.0
    rpm = 3400.0  # inside the limit but past the 0.8 margin
    spin_rad_per_frame = rpm / 60.0 * 2.0 * math.pi / fps
    track = _ball_track(n=8, spin_rad_per_frame=spin_rad_per_frame)
    result = compute_spin_rate(track, fps)
    assert result.spin_rpm == pytest.approx(rpm, rel=1e-6)
    assert result.aliasing_suspected


def test_spin_beyond_nyquist_wraps_down():
    # Documents the physical limitation: 8000 rpm at 240fps reads low.
    fps = 240.0
    spin_rad_per_frame = 8000.0 / 60.0 * 2.0 * math.pi / fps
    track = _ball_track(n=8, spin_rad_per_frame=spin_rad_per_frame)
    result = compute_spin_rate(track, fps)
    assert result.spin_rpm < result.nyquist_rpm


def test_spin_without_lines_returns_nan_not_crash():
    track = _ball_track(n=4)
    result = compute_spin_rate(track, 240.0)
    assert math.isnan(result.spin_rpm)
    assert result.confidence == 0.0


def test_dot_fusion_doubles_nyquist_and_recovers_high_spin():
    fps = 240.0
    rpm = 6500.0  # aliases line-only (3600 limit); measurable with dots (7200)
    spin_rad_per_frame = rpm / 60.0 * 2.0 * math.pi / fps
    track = _ball_track(n=8, spin_rad_per_frame=spin_rad_per_frame, with_dots=True)
    result = compute_spin_rate(track, fps)
    assert result.nyquist_rpm == pytest.approx(7200.0)
    assert result.spin_rpm == pytest.approx(rpm, rel=1e-6)


def test_dot_fusion_requires_distinguishable_dots():
    fps = 240.0
    rpm = 6500.0
    spin_rad_per_frame = rpm / 60.0 * 2.0 * math.pi / fps
    track = _ball_track(n=8, spin_rad_per_frame=spin_rad_per_frame, with_dots=True)
    # Rebuild with near-equal dot areas: identification must be refused and
    # the estimator must fall back to the line-only Nyquist.
    ambiguous = tuple(
        FrameDetection(
            frame_index=d.frame_index,
            ball=d.ball,
            line=d.line,
            dots=tuple(
                DotDetection(cx=dot.cx, cy=dot.cy, confidence=1.0, area_px=100.0)
                for dot in d.dots
            ),
        )
        for d in track
    )
    result = compute_spin_rate(ambiguous, fps)
    assert result.nyquist_rpm == pytest.approx(3600.0)
    assert result.spin_rpm != pytest.approx(rpm, rel=0.05)  # wrapped, as expected


def test_dot_fusion_handles_negative_spin_direction():
    fps = 240.0
    rpm = 5000.0
    spin_rad_per_frame = -(rpm / 60.0) * 2.0 * math.pi / fps
    track = _ball_track(n=8, spin_rad_per_frame=spin_rad_per_frame, with_dots=True)
    result = compute_spin_rate(track, fps)
    assert result.spin_rpm == pytest.approx(rpm, rel=1e-6)
