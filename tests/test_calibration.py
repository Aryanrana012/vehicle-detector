"""
tests/test_calibration.py

Unit tests for calibration logic.
No GPU inference required — all tests run on pure Python/NumPy/OpenCV.
"""

import math
import pytest

from detection.calibration import (
    Calibration,
    CalibMethod,
    HomographyCalibration,
    TwoGateCalibration,
)


# ---------------------------------------------------------------------------
# HomographyCalibration tests
# ---------------------------------------------------------------------------


class TestHomographyCalibration:
    """Tests for the perspective-based homography calibration."""

    def _square_points(self):
        """Four corners of a 100×100 pixel square in image space."""
        return [(100, 100), (200, 100), (200, 200), (100, 200)]

    def test_valid_calibration_succeeds(self):
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=10.0,
            real_length_m=10.0,
        )
        ok = hc.compute()
        assert ok, f"Expected success but got: {hc.error_message}"
        assert hc.is_valid
        assert hc.H is not None
        assert hc.H.shape == (3, 3)

    def test_transform_corner_maps_to_origin(self):
        """Top-left selected point should map close to (0, 0) in real space."""
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=10.0,
            real_length_m=10.0,
        )
        hc.compute()
        rx, ry = hc.transform_point(100, 100)
        assert abs(rx) < 0.1, f"rx={rx}"
        assert abs(ry) < 0.1, f"ry={ry}"

    def test_transform_opposite_corner(self):
        """Bottom-right selected point should map close to (10, 10)."""
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=10.0,
            real_length_m=10.0,
        )
        hc.compute()
        rx, ry = hc.transform_point(200, 200)
        assert abs(rx - 10.0) < 0.2, f"rx={rx}"
        assert abs(ry - 10.0) < 0.2, f"ry={ry}"

    def test_too_few_points_fails(self):
        hc = HomographyCalibration(
            image_points=[(0, 0), (100, 0), (100, 100)],  # only 3
            real_width_m=10.0,
            real_length_m=10.0,
        )
        ok = hc.compute()
        assert not ok
        assert not hc.is_valid
        assert hc.error_message != ""

    def test_zero_dimensions_fails(self):
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=0.0,
            real_length_m=10.0,
        )
        ok = hc.compute()
        assert not ok
        assert not hc.is_valid

    def test_negative_dimensions_fails(self):
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=-5.0,
            real_length_m=10.0,
        )
        ok = hc.compute()
        assert not ok

    def test_collinear_points_fails_or_warns(self):
        """Collinear points should not produce a valid homography."""
        hc = HomographyCalibration(
            image_points=[(0, 0), (50, 0), (100, 0), (150, 0)],  # all on x-axis
            real_width_m=5.0,
            real_length_m=10.0,
        )
        ok = hc.compute()
        # Either it fails outright or produces is_valid=False
        assert not ok or not hc.is_valid

    def test_transform_without_compute_raises(self):
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=10.0,
            real_length_m=10.0,
        )
        with pytest.raises(RuntimeError):
            hc.transform_point(150, 150)

    def test_batch_transform(self):
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=10.0,
            real_length_m=10.0,
        )
        hc.compute()
        pts = hc.transform_points([(100, 100), (200, 200)])
        assert len(pts) == 2

    def test_serialise_and_restore(self):
        hc = HomographyCalibration(
            image_points=self._square_points(),
            real_width_m=7.5,
            real_length_m=15.0,
        )
        hc.compute()
        calib = Calibration(method=CalibMethod.HOMOGRAPHY, homography=hc)
        d = calib.to_dict()
        restored = Calibration.from_dict(d)
        assert restored.is_valid
        assert restored.method == CalibMethod.HOMOGRAPHY
        rx, ry = restored.homography.transform_point(100, 100)
        assert abs(rx) < 0.2


# ---------------------------------------------------------------------------
# TwoGateCalibration tests
# ---------------------------------------------------------------------------


class TestTwoGateCalibration:
    def test_valid_gate(self):
        tg = TwoGateCalibration(gate_a_y=100.0, gate_b_y=300.0, separation_m=15.0)
        ok = tg.validate()
        assert ok
        assert tg.is_valid

    def test_zero_separation_fails(self):
        tg = TwoGateCalibration(gate_a_y=100.0, gate_b_y=300.0, separation_m=0.0)
        ok = tg.validate()
        assert not ok

    def test_negative_separation_fails(self):
        tg = TwoGateCalibration(gate_a_y=100.0, gate_b_y=300.0, separation_m=-10.0)
        ok = tg.validate()
        assert not ok

    def test_gates_too_close_fails(self):
        tg = TwoGateCalibration(gate_a_y=200.0, gate_b_y=202.0, separation_m=10.0)
        ok = tg.validate()
        assert not ok

    def test_speed_calculation(self):
        tg = TwoGateCalibration(gate_a_y=100.0, gate_b_y=300.0, separation_m=10.0)
        tg.validate()
        # 10 m in 1 s = 10 m/s = 36 km/h
        speed = tg.compute_speed_kmh(0.0, 1.0)
        assert abs(speed - 36.0) < 0.01

    def test_speed_calculation_reversed_order(self):
        tg = TwoGateCalibration(gate_a_y=100.0, gate_b_y=300.0, separation_m=10.0)
        tg.validate()
        # Same result regardless of gate crossing order
        speed = tg.compute_speed_kmh(1.0, 0.0)
        assert abs(speed - 36.0) < 0.01

    def test_zero_time_interval_returns_none(self):
        tg = TwoGateCalibration(gate_a_y=100.0, gate_b_y=300.0, separation_m=10.0)
        tg.validate()
        speed = tg.compute_speed_kmh(5.0, 5.0)
        assert speed is None

    def test_serialise_and_restore(self):
        tg = TwoGateCalibration(gate_a_y=120.0, gate_b_y=380.0, separation_m=20.0)
        tg.validate()
        calib = Calibration(method=CalibMethod.TWO_GATE, two_gate=tg)
        d = calib.to_dict()
        restored = Calibration.from_dict(d)
        assert restored.is_valid
        speed = restored.two_gate.compute_speed_kmh(0.0, 2.0)
        assert abs(speed - 36.0) < 0.01  # 20 m / 2 s = 10 m/s = 36 km/h


# ---------------------------------------------------------------------------
# Calibration container tests
# ---------------------------------------------------------------------------


class TestCalibration:
    def test_none_calibration_is_not_valid(self):
        c = Calibration(method=CalibMethod.NONE)
        assert not c.is_valid

    def test_invalid_homography_is_not_valid(self):
        hc = HomographyCalibration()
        c = Calibration(method=CalibMethod.HOMOGRAPHY, homography=hc)
        assert not c.is_valid

    def test_status_message_no_calibration(self):
        c = Calibration()
        assert "unavailable" in c.status_message.lower()

    def test_from_dict_unknown_method(self):
        c = Calibration.from_dict({"method": "laser_beam"})
        assert c.method == CalibMethod.NONE
        assert not c.is_valid
