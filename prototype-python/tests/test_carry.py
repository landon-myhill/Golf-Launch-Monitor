"""Carry flight-model tests.

Anchor values are published launch-monitor averages (PGA Tour radar data);
the model was fit to match them within a few percent, and these tests pin
that behavior so coefficient changes that break realism fail loudly.
"""

from __future__ import annotations

import math

import pytest

from metrics.carry import assumed_spin_rpm, compute_carry

MPH = 0.44704  # -> m/s


def _carry(speed_mph, angle_deg, spin_rpm, spin_confidence=1.0):
    return compute_carry(
        speed_mph * MPH, angle_deg, spin_rpm, spin_confidence=spin_confidence
    )


# ------------------------------------------------------------------ anchors

@pytest.mark.parametrize(
    "speed_mph, angle_deg, spin_rpm, expected_yd",
    [
        (150.0, 12.0, 2700.0, 255.0),   # solid amateur driver
        (167.0, 10.9, 2686.0, 275.0),   # PGA-average driver
        (120.0, 16.3, 7097.0, 172.0),   # PGA-average 7-iron
        (102.0, 24.2, 9304.0, 136.0),   # PGA-average pitching wedge
    ],
)
def test_carry_matches_launch_monitor_anchors(speed_mph, angle_deg, spin_rpm, expected_yd):
    result = _carry(speed_mph, angle_deg, spin_rpm)
    assert result.carry_yd == pytest.approx(expected_yd, rel=0.05)
    assert not result.spin_assumed


# ------------------------------------------------------------- physics sanity

def test_more_ball_speed_carries_farther():
    carries = [_carry(v, 12.0, 2700.0).carry_yd for v in (100.0, 125.0, 150.0, 170.0)]
    assert carries == sorted(carries)


def test_apex_and_flight_time_are_plausible_for_driver():
    result = _carry(150.0, 12.0, 2700.0)
    assert 60.0 < result.apex_ft < 140.0
    assert 4.5 < result.flight_time_s < 8.5


def test_excess_spin_balloons_and_costs_carry():
    normal = _carry(150.0, 12.0, 2700.0)
    ballooned = _carry(150.0, 12.0, 5500.0)
    assert ballooned.apex_ft > normal.apex_ft
    assert ballooned.carry_yd < normal.carry_yd


# ------------------------------------------------------------ assumed spin

def test_assumed_spin_curve_is_sane():
    assert 8000.0 <= assumed_spin_rpm(60.0) <= 10000.0   # wedge speeds spin high
    assert 2400.0 <= assumed_spin_rpm(155.0) <= 3200.0   # driver speeds spin low
    assert assumed_spin_rpm(100.0) > assumed_spin_rpm(150.0)


def test_nan_spin_uses_assumption_and_widens_band():
    measured = _carry(150.0, 12.0, 2700.0)
    unmarked = _carry(150.0, 12.0, float("nan"))
    assert unmarked.spin_assumed
    assert not math.isnan(unmarked.carry_yd)
    # Nominal carry should be in the same neighborhood as measured-spin.
    assert unmarked.carry_yd == pytest.approx(measured.carry_yd, rel=0.10)
    # Band must be honest: wider than the measured-spin band and containing
    # the nominal value.
    measured_band = measured.carry_high_yd - measured.carry_low_yd
    unmarked_band = unmarked.carry_high_yd - unmarked.carry_low_yd
    assert unmarked_band > measured_band
    assert unmarked.carry_low_yd <= unmarked.carry_yd <= unmarked.carry_high_yd


def test_low_confidence_spin_treated_as_unmeasured():
    result = _carry(150.0, 12.0, 2700.0, spin_confidence=0.05)
    assert result.spin_assumed
