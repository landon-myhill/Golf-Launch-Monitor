"""Camera tilt correction from device gyroscope.

We expect the iOS app to record, for the capture moment, the device's roll
(rotation about the optical axis) in radians. The Python prototype accepts it
as metadata.

Roll is the only component the side-camera setup can correct purely from
gyro: pitch/yaw shift the world horizon but a single side camera has no depth
cue to back them out, so we only flag obvious mis-orientation and apply the
roll rotation to image-plane vectors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TiltCorrection:
    # Camera roll about the optical axis, radians. Sign convention:
    # positive roll_rad means the camera is tilted such that measured launch
    # angles read LOW, and the correction adds roll_rad back to the measured
    # angle. The device-side sign mapping (CoreMotion attitude -> roll_rad)
    # gets pinned down with a physical calibration shot when the iOS capture
    # app lands.
    roll_rad: float

    def rotate_vector(self, dx_px: float, dy_px: float) -> tuple[float, float]:
        """Rotate a pixel-space displacement into a level-horizon frame.

        Image y grows downward, so a positive launch angle (ball going up)
        corresponds to negative dy. The rotation is applied in the standard
        image frame; sign conventions are handled in the metrics layer.
        """
        c = math.cos(-self.roll_rad)
        s = math.sin(-self.roll_rad)
        return (c * dx_px - s * dy_px, s * dx_px + c * dy_px)


def tilt_from_gyro(roll_rad: float | None) -> TiltCorrection:
    """Return a TiltCorrection. Missing/None gyro means no correction."""
    if roll_rad is None or not math.isfinite(roll_rad):
        return TiltCorrection(roll_rad=0.0)
    # Soft sanity check; we don't refuse correction, but huge rolls suggest
    # the gyro data is bogus and we'd rather not silently rotate by 90°.
    if abs(roll_rad) > math.radians(45):
        # Caller will see the unmodified roll in the returned object; the
        # main pipeline logs a warning when the magnitude exceeds threshold.
        pass
    return TiltCorrection(roll_rad=float(roll_rad))
