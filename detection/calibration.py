"""
detection/calibration.py

Road-plane calibration for fixed-camera speed estimation.

Two supported methods
---------------------
1. HOMOGRAPHY  – user clicks four ground-plane points on the image and
   provides the real-world width × length of that rectangular region.
   A perspective-to-metric homography is computed with OpenCV.

2. TWO-GATE    – user draws two parallel crossing lines and enters the known
   separation in metres.  Speed is calculated from crossing times.

Limitations are documented in-code and surfaced to the caller so that the
frontend can display honest warnings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CalibMethod(str, Enum):
    HOMOGRAPHY = "homography"
    TWO_GATE   = "two_gate"
    NONE       = "none"


@dataclass
class HomographyCalibration:
    """
    Parameters for the homography method.

    image_points : list of (x, y) pixel coordinates – exactly 4 points,
        clicked in order: top-left, top-right, bottom-right, bottom-left
        (i.e. the corners of the road reference rectangle, going clockwise
        from the top-left when looking toward the vanishing point).
    real_width_m  : width  of the reference rectangle in metres.
    real_length_m : length of the reference rectangle in metres.
    """

    image_points: List[Tuple[float, float]] = field(default_factory=list)
    real_width_m: float = 0.0
    real_length_m: float = 0.0

    # Computed by compute()
    H: Optional[np.ndarray] = field(default=None, repr=False)
    is_valid: bool = False
    error_message: str = ""

    def compute(self) -> bool:
        """
        Compute homography matrix H that maps image pixels → real-world metres.

        Returns True on success, False (and sets error_message) on failure.
        """
        import cv2  # type: ignore

        if len(self.image_points) != 4:
            self.error_message = "Exactly 4 image points are required."
            self.is_valid = False
            return False

        if self.real_width_m <= 0 or self.real_length_m <= 0:
            self.error_message = "Real-world dimensions must be positive."
            self.is_valid = False
            return False

        w, l_ = self.real_width_m, self.real_length_m

        # Real-world destinations: origin at top-left of the reference rectangle
        dst_pts = np.float32([
            [0,  0],
            [w,  0],
            [w,  l_],
            [0,  l_],
        ])
        src_pts = np.float32(self.image_points)

        try:
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        except cv2.error as exc:
            self.error_message = f"OpenCV homography failed: {exc}"
            self.is_valid = False
            return False

        if H is None:
            self.error_message = (
                "Homography could not be computed — the four selected points "
                "may be collinear or too close together.  Please select "
                "well-separated corners of a rectangular road region."
            )
            self.is_valid = False
            return False

        # Sanity check: reprojection error on the four corners
        src_h = src_pts.reshape(-1, 1, 2)
        dst_proj = cv2.perspectiveTransform(src_h, H).reshape(-1, 2)
        err = np.linalg.norm(dst_proj - dst_pts, axis=1).max()
        if err > 2.0:  # metres — coarse sanity threshold
            logger.warning("Homography reprojection error %.3f m (large; calibration may be poor).", err)

        self.H = H
        self.is_valid = True
        self.error_message = ""
        logger.info(
            "Homography calibration OK (%.1f × %.1f m, max repr. err %.4f m).",
            w, l_, err,
        )
        return True

    def transform_point(self, x: float, y: float) -> Tuple[float, float]:
        """Map a single image point to real-world metres."""
        import cv2  # type: ignore
        if not self.is_valid or self.H is None:
            raise RuntimeError("Calibration is not valid; call compute() first.")
        pt = np.float32([[[x, y]]])
        real = cv2.perspectiveTransform(pt, self.H)[0][0]
        return float(real[0]), float(real[1])

    def transform_points(self, points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Batch-transform a list of image points to real-world metres."""
        return [self.transform_point(x, y) for x, y in points]


@dataclass
class TwoGateCalibration:
    """
    Parameters for the two-gate (virtual loop) method.

    gate_a_y, gate_b_y : pixel y-coordinates of the two horizontal crossing lines.
    separation_m       : known distance between the two gates in metres.

    Limitation note
    ---------------
    This method assumes that the crossing lines span the same set of lanes and
    that the camera perspective is close to orthographic in the y direction.
    For strongly perspective-distorted footage, the true distance between
    crossings may differ from separation_m.  The frontend must surface this
    warning to the user.
    """

    gate_a_y: float = 0.0
    gate_b_y: float = 0.0
    separation_m: float = 0.0
    is_valid: bool = False
    error_message: str = ""

    def validate(self) -> bool:
        if self.separation_m <= 0:
            self.error_message = "Gate separation must be positive."
            self.is_valid = False
            return False
        if abs(self.gate_a_y - self.gate_b_y) < 5:
            self.error_message = "The two gates are too close together."
            self.is_valid = False
            return False
        self.is_valid = True
        self.error_message = ""
        return True

    def compute_speed_kmh(self, time_a: float, time_b: float) -> Optional[float]:
        """
        Calculate speed given crossing timestamps.

        Returns km/h or None if the time interval is too small.
        """
        dt = abs(time_b - time_a)
        if dt < 1e-4:
            return None
        speed_ms = self.separation_m / dt
        return speed_ms * 3.6


# ---------------------------------------------------------------------------
# Top-level calibration container
# ---------------------------------------------------------------------------


@dataclass
class Calibration:
    """
    Holds whichever calibration method the user chose and exposes a unified API.
    """

    method: CalibMethod = CalibMethod.NONE
    homography: Optional[HomographyCalibration] = None
    two_gate: Optional[TwoGateCalibration] = None

    @property
    def is_valid(self) -> bool:
        if self.method == CalibMethod.HOMOGRAPHY:
            return self.homography is not None and self.homography.is_valid
        if self.method == CalibMethod.TWO_GATE:
            return self.two_gate is not None and self.two_gate.is_valid
        return False

    @property
    def status_message(self) -> str:
        if self.method == CalibMethod.NONE or not self.is_valid:
            return "No valid calibration — speed will be marked as unavailable."
        if self.method == CalibMethod.HOMOGRAPHY:
            c = self.homography
            return (
                f"Homography calibration active "
                f"({c.real_width_m:.1f} × {c.real_length_m:.1f} m reference region)."
            )
        if self.method == CalibMethod.TWO_GATE:
            c = self.two_gate
            return (
                f"Two-gate calibration active "
                f"({c.separation_m:.1f} m separation)."
            )
        return "Unknown calibration state."

    def to_dict(self) -> dict:
        d: dict = {"method": self.method.value, "is_valid": self.is_valid}
        if self.method == CalibMethod.HOMOGRAPHY and self.homography:
            hc = self.homography
            d["image_points"] = hc.image_points
            d["real_width_m"] = hc.real_width_m
            d["real_length_m"] = hc.real_length_m
            d["error_message"] = hc.error_message
        elif self.method == CalibMethod.TWO_GATE and self.two_gate:
            tg = self.two_gate
            d["gate_a_y"] = tg.gate_a_y
            d["gate_b_y"] = tg.gate_b_y
            d["separation_m"] = tg.separation_m
            d["error_message"] = tg.error_message
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        """Reconstruct from a serialised dict (e.g., stored as JSON in the job)."""
        method_str = data.get("method", "none")
        try:
            method = CalibMethod(method_str)
        except ValueError:
            method = CalibMethod.NONE

        calib = cls(method=method)

        if method == CalibMethod.HOMOGRAPHY:
            hc = HomographyCalibration(
                image_points=[tuple(p) for p in data.get("image_points", [])],
                real_width_m=float(data.get("real_width_m", 0)),
                real_length_m=float(data.get("real_length_m", 0)),
            )
            hc.compute()
            calib.homography = hc

        elif method == CalibMethod.TWO_GATE:
            tg = TwoGateCalibration(
                gate_a_y=float(data.get("gate_a_y", 0)),
                gate_b_y=float(data.get("gate_b_y", 0)),
                separation_m=float(data.get("separation_m", 0)),
            )
            tg.validate()
            calib.two_gate = tg

        return calib
