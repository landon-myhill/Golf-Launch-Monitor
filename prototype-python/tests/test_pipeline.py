"""End-to-end tests: synthetic clip -> pipeline -> metrics within tolerance.

These render small clips into tmp_path, so they take a few seconds each but
exercise detection, impact finding, calibration, and metrics together.
"""

from __future__ import annotations

import importlib.util
import math
import os

import pytest

from main import run_pipeline

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_generator():
    path = os.path.join(_HERE, "test-data", "generate_synthetic.py")
    spec = importlib.util.spec_from_file_location("generate_synthetic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN = _load_generator()


def test_driver_within_tolerance(tmp_path):
    out = str(tmp_path / "driver.mp4")
    truth = GEN.render(out, speed_mph=150.0, angle_deg=12.0, spin_rpm=2700.0)
    result = run_pipeline(out)
    assert result.ball_speed_mph == pytest.approx(150.0, rel=0.02)
    assert result.launch_angle_deg == pytest.approx(12.0, abs=1.0)
    assert result.spin_rpm == pytest.approx(2700.0, rel=0.05)
    assert result.impact_frame_index == pytest.approx(truth["impact_frame_index"], abs=2)
    assert not result.spin_aliasing_suspected
    # Carry from measured launch conditions: ~255yd for this driver anchor.
    assert not result.carry_spin_assumed
    assert result.carry_yd == pytest.approx(255.0, rel=0.06)


def test_wedge_low_speed_high_angle(tmp_path):
    out = str(tmp_path / "wedge.mp4")
    GEN.render(out, speed_mph=60.0, angle_deg=28.0, spin_rpm=3000.0)
    result = run_pipeline(out)
    assert result.ball_speed_mph == pytest.approx(60.0, rel=0.02)
    assert result.launch_angle_deg == pytest.approx(28.0, abs=1.0)
    assert result.spin_rpm == pytest.approx(3000.0, rel=0.05)


def test_fast_driver_uses_anchor_instead_of_crashing(tmp_path):
    out = str(tmp_path / "fast.mp4")
    GEN.render(out, speed_mph=170.0, angle_deg=10.0)
    result = run_pipeline(out)
    # Only one post-impact frame contains the ball, so the rest-position
    # anchor kicks in: the result exists, is flagged, and is at least the
    # right order of magnitude (timing uncertainty is up to ±0.5 frame).
    assert math.isfinite(result.ball_speed_mph)
    assert result.ball_speed_confidence <= 0.5
    assert any("post-impact" in n for n in result.notes)


def test_high_spin_recovered_via_dot_disambiguation(tmp_path):
    out = str(tmp_path / "iron.mp4")
    GEN.render(out, speed_mph=100.0, angle_deg=16.0, spin_rpm=6500.0)
    result = run_pipeline(out)
    # 6500 rpm aliases with the line alone (3600 limit); the primary-dot
    # bearing doubles the range to 7200 and recovers it.
    assert result.spin_nyquist_rpm == pytest.approx(7200.0)
    assert result.spin_rpm == pytest.approx(6500.0, rel=0.05)


def test_spin_beyond_dot_nyquist_still_wraps(tmp_path):
    out = str(tmp_path / "hispin.mp4")
    GEN.render(out, speed_mph=90.0, angle_deg=24.0, spin_rpm=8000.0)
    result = run_pipeline(out)
    # 8000 rpm exceeds even the dot-fused 7200 limit at 240fps; the pipeline
    # must expose the limit so callers can tell the value wrapped.
    assert result.spin_nyquist_rpm <= 7200.0
    assert result.spin_rpm < 8000.0


def test_motion_blur_speed_survives_spin_degrades(tmp_path):
    out = str(tmp_path / "blur.mp4")
    GEN.render(out, speed_mph=150.0, angle_deg=12.0, spin_rpm=2700.0, shutter_fraction=0.5)
    result = run_pipeline(out)
    # Streak centroids preserve speed/angle; marks smear so spin is gone.
    assert result.ball_speed_mph == pytest.approx(150.0, rel=0.02)
    assert result.launch_angle_deg == pytest.approx(12.0, abs=1.0)
    assert math.isnan(result.spin_rpm)
    assert any("motion blur" in n for n in result.notes)


def test_unmarked_ball_measures_speed_angle_never_spin(tmp_path):
    out = str(tmp_path / "unmarked.mp4")
    GEN.render(out, speed_mph=140.0, angle_deg=14.0, spin_rpm=2700.0, marked=False)
    result = run_pipeline(out)
    assert result.ball_speed_mph == pytest.approx(140.0, rel=0.02)
    assert result.launch_angle_deg == pytest.approx(14.0, abs=1.0)
    # The critical property: no hallucinated spin from shading noise.
    assert math.isnan(result.spin_rpm)
    assert result.spin_confidence == 0.0
    assert any("no equator line" in n for n in result.notes)
    # Carry still estimated, from assumed spin, with an honest band.
    assert result.carry_spin_assumed
    assert result.carry_low_yd <= result.carry_yd <= result.carry_high_yd
    assert any("assumed" in n for n in result.notes)


def test_no_shot_raises_clear_error(tmp_path):
    out = str(tmp_path / "still.mp4")
    GEN.render(out, speed_mph=0.0, angle_deg=0.0, spin_rpm=0.0)
    with pytest.raises(ValueError, match="no motion spike"):
        run_pipeline(out)
