"""Carry distance from launch conditions via a 2D ball-flight model.

The camera only sees the first meter of flight, so carry is ESTIMATED by
flying the measured speed/angle/spin through a drag + Magnus-lift model
(flat ground, still air, sea level).

Aerodynamics: spin ratio S = ωr/v with empirical fits
    Cd = 0.18 + 0.35·S        (drag)
    Cl = 0.45 · S^0.45        (lift)
plus ~4%/s spin decay. Coefficients were grid-fit to published launch-monitor
anchors (PGA-average driver/7-iron/PW and a 150mph amateur driver) on carry
AND apex/flight-time, matching carries within ~4% with realistic trajectory
shapes. This is an estimate for feedback, not a measurement — wind,
altitude, and turf are not modeled.

When spin was not measured (unmarked ball), a full-swing-typical spin is
assumed from ball speed and the result carries a wide low/high band from
flying plausible spin extremes; with measured spin the band tightens to the
spin measurement uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Ball constants (USGA) and environment.
_MASS_KG = 0.04593
_RADIUS_M = 0.021335
_RHO = 1.225  # air density, sea level, kg/m^3
_AREA = math.pi * _RADIUS_M**2
_K = 0.5 * _RHO * _AREA / _MASS_KG
_G = 9.81
_M_TO_YD = 1.0936133

_CD0, _CD_S = 0.18, 0.35
_CL_K, _CL_P = 0.45, 0.45
_SPIN_DECAY_PER_S = 0.04

# Full-swing-typical backspin vs ball speed (mph -> rpm), used when spin was
# not measured. Piecewise-linear; between a chip and a tour driver.
_ASSUMED_SPIN_CURVE = (
    (40.0, 6000.0),
    (60.0, 9000.0),
    (80.0, 8500.0),
    (100.0, 7000.0),
    (120.0, 5700.0),
    (140.0, 3800.0),
    (155.0, 2800.0),
    (185.0, 2300.0),
)


@dataclass
class CarryResult:
    carry_yd: float
    carry_low_yd: float   # plausible band, dominated by spin uncertainty
    carry_high_yd: float
    apex_ft: float
    flight_time_s: float
    spin_rpm_used: float
    spin_assumed: bool    # True when spin came from the typical-spin curve


def assumed_spin_rpm(speed_mph: float) -> float:
    pts = _ASSUMED_SPIN_CURVE
    if speed_mph <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if speed_mph <= x1:
            f = (speed_mph - x0) / (x1 - x0)
            return y0 + f * (y1 - y0)
    return pts[-1][1]


def compute_carry(
    speed_mps: float,
    launch_angle_deg: float,
    spin_rpm: float,
    *,
    spin_confidence: float = 0.0,
) -> CarryResult:
    """Estimate carry. `spin_rpm` may be NaN (unmarked ball)."""
    speed_mph = speed_mps / 0.44704
    spin_assumed = math.isnan(spin_rpm) or spin_confidence < 0.2
    if spin_assumed:
        spin_used = assumed_spin_rpm(speed_mph)
        # Real full-swing spins scatter widely around the typical curve.
        spin_band = (0.6 * spin_used, 1.6 * spin_used)
    else:
        spin_used = spin_rpm
        spin_band = (0.9 * spin_used, 1.1 * spin_used)

    carry_m, apex_m, t = _fly(speed_mps, launch_angle_deg, spin_used)
    band = sorted(
        _fly(speed_mps, launch_angle_deg, s)[0] for s in spin_band
    )
    # Spin affects carry non-monotonically (lift vs drag); include the
    # nominal value so the band always contains it.
    low = min(band[0], carry_m)
    high = max(band[1], carry_m)

    return CarryResult(
        carry_yd=carry_m * _M_TO_YD,
        carry_low_yd=low * _M_TO_YD,
        carry_high_yd=high * _M_TO_YD,
        apex_ft=apex_m * 3.2808399,
        flight_time_s=t,
        spin_rpm_used=spin_used,
        spin_assumed=spin_assumed,
    )


def _fly(speed_mps: float, angle_deg: float, spin_rpm: float) -> tuple[float, float, float]:
    """Integrate the trajectory; return (carry_m, apex_m, flight_time_s)."""
    ang = math.radians(angle_deg)
    vx = speed_mps * math.cos(ang)
    vy = speed_mps * math.sin(ang)
    omega = spin_rpm * 2.0 * math.pi / 60.0
    x = y = t = apex = 0.0
    dt = 0.002
    while t < 20.0:
        sp = math.hypot(vx, vy)
        if sp < 1e-6:
            break
        s_ratio = omega * _RADIUS_M / sp
        cd = _CD0 + _CD_S * s_ratio
        cl = _CL_K * (max(0.0, s_ratio) ** _CL_P) if s_ratio > 0 else 0.0
        ax = -_K * sp * (cd * vx + cl * vy)
        ay = -_G + _K * sp * (cl * vx - cd * vy)
        vx += ax * dt
        vy += ay * dt
        x += vx * dt
        y += vy * dt
        omega *= 1.0 - _SPIN_DECAY_PER_S * dt
        apex = max(apex, y)
        t += dt
        if y < 0.0 and vy < 0.0:
            break
    return x, apex, t
