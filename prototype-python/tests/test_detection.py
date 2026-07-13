"""Unit tests for the classical detector and impact finder on rendered frames."""

from __future__ import annotations

import importlib.util
import math
import os

import numpy as np
import pytest

from detection.classical import ClassicalDetector
from tracking.impact import find_impact_frame

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_generator():
    path = os.path.join(_HERE, "test-data", "generate_synthetic.py")
    spec = importlib.util.spec_from_file_location("generate_synthetic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN = _load_generator()


def _frame_with_ball(cx=320.0, cy=240.0, r=36, line_angle=0.0):
    rng = np.random.default_rng(3)
    frame = GEN._background(640, 480, rng)
    GEN._draw_ball(frame, cx, cy, r, line_angle)
    return frame


def test_ball_detection_subpixel_accuracy():
    frame = _frame_with_ball(cx=320.4, cy=240.7)
    det = ClassicalDetector().detect_ball(frame)
    assert det is not None
    assert det.cx == pytest.approx(320.4, abs=0.5)
    assert det.cy == pytest.approx(240.7, abs=0.5)
    assert det.radius_px == pytest.approx(36.0, abs=0.4)


def test_line_angle_detection():
    detector = ClassicalDetector()
    for truth_deg in (0.0, 25.0, -40.0, 80.0):
        frame = _frame_with_ball(line_angle=math.radians(truth_deg))
        ball = detector.detect_ball(frame)
        assert ball is not None
        line = detector.detect_line(frame, ball)
        assert line is not None, f"line not found at {truth_deg} deg"
        assert math.degrees(line.angle_rad) == pytest.approx(truth_deg, abs=3.0)


def test_unmarked_ball_yields_no_line_or_dots():
    rng = np.random.default_rng(3)
    frame = GEN._background(640, 480, rng)
    GEN._draw_ball(frame, 320.0, 240.0, 36, 0.0, marked=False)
    detector = ClassicalDetector()
    ball = detector.detect_ball(frame)
    assert ball is not None
    # Otsu always splits, so without the contrast guard these would
    # hallucinate marks from shading noise.
    assert detector.detect_line(frame, ball) is None
    assert detector.detect_dots(frame, ball) == ()


def test_no_ball_returns_none():
    rng = np.random.default_rng(3)
    frame = GEN._background(640, 480, rng)
    assert ClassicalDetector().detect_ball(frame) is None


def test_impact_frame_found_on_motion_onset():
    frames = []
    for i in range(40):
        cx = 200.0 if i < 25 else 200.0 + 30.0 * (i - 24)
        frames.append(_frame_with_ball(cx=cx))
    idx = find_impact_frame(frames)
    assert idx == 25


def test_impact_requires_minimum_frames():
    frames = [_frame_with_ball() for _ in range(5)]
    with pytest.raises(ValueError):
        find_impact_frame(frames)
