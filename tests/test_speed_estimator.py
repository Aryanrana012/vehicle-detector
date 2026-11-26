"""
tests/test_speed_estimator.py

Unit tests for speed estimation logic.
Models are mocked — no GPU or downloaded weights required.
"""

import pytest
from unittest.mock import MagicMock, patch

from detection.calibration import Calibration, CalibMethod, HomographyCalibration, TwoGateCalibration
from detection.speed_estimator import SpeedEstimator
from detection.vehicle_tracker import VehicleTrack


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_homography_calib(w=10.0, l=20.0):
    """Build a valid square homography calibration (100px = w×l m)."""
    hc = HomographyCalibration(
        image_points=[(0, 0), (100, 0), (100, 100), (0, 100)],
        real_width_m=w,
        real_length_m=l,
    )
    hc.compute()
    return Calibration(method=CalibMethod.HOMOGRAPHY, homography=hc)


def _make_two_gate_calib(ga=100, gb=300, sep=10.0):
    tg = TwoGateCalibration(gate_a_y=ga, gate_b_y=gb, separation_m=sep)
    tg.validate()
    return Calibration(method=CalibMethod.TWO_GATE, two_gate=tg)


def _make_track(track_id=1, positions=None):
    track = VehicleTrack(track_id=track_id, class_id=2, class_name="car")
    for ts, bx, by in (positions or []):
        track.positions.append((ts, bx, by))
        track.boxes.append((ts, bx - 30, by - 60, bx + 30, by, 0.9))
    return track


# ---------------------------------------------------------------------------
# Homography speed tests
# ---------------------------------------------------------------------------


class TestHomographySpeed:
    def test_insufficient_frames_returns_none(self):
        calib = _make_homography_calib()
        est = SpeedEstimator(calib, min_track_frames=10)
        track = _make_track(positions=[(i * 0.04, 50, i * 2) for i in range(5)])
        speed = est.update(track)
        assert speed is None

    def test_stationary_vehicle_near_zero_speed(self):
        """A vehicle that doesn't move should report near-zero speed."""
        calib = _make_homography_calib(w=10.0, l=10.0)
        est = SpeedEstimator(calib, min_track_frames=5)
        # 15 frames, vehicle stays at (50, 50)
        positions = [(i * 0.04, 50.0, 50.0) for i in range(15)]
        track = _make_track(positions=positions)
        speed = est.update(track)
        # Should be effectively 0 km/h (or None if filter rejects)
        if speed is not None:
            assert speed < 5.0

    def test_moving_vehicle_produces_speed(self):
        """A vehicle moving at constant velocity should produce a finite speed."""
        calib = _make_homography_calib(w=10.0, l=10.0)
        est = SpeedEstimator(calib, min_track_frames=5)
        # Move 50 px in y over 15 frames at 25 fps → Δt = 0.6 s
        # 50 px → 5 m (scale: 100px = 10m)  → 5/0.6 = 8.33 m/s ≈ 30 km/h
        positions = [(i * 0.04, 50.0, i * (50.0 / 14)) for i in range(15)]
        track = _make_track(positions=positions)
        speed = est.update(track)
        assert speed is not None
        assert 5.0 < speed < 100.0

    def test_no_calibration_returns_none(self):
        calib = Calibration(method=CalibMethod.NONE)
        est = SpeedEstimator(calib)
        positions = [(i * 0.04, 50.0, i * 2.0) for i in range(15)]
        track = _make_track(positions=positions)
        speed = est.update(track)
        assert speed is None

    def test_implausible_speed_filtered(self):
        """A sudden impossible displacement should not appear in the output."""
        calib = _make_homography_calib(w=10.0, l=10.0)
        est = SpeedEstimator(calib, min_track_frames=5, smoothing_window=3)
        # Mostly stationary, then a huge jump (noise / tracking glitch)
        positions = [(i * 0.04, 50.0, 50.0) for i in range(14)]
        positions.append((14 * 0.04, 50.0, 5000.0))  # huge jump — implausible
        track = _make_track(positions=positions)
        speed = est.update(track)
        # Speed should either be None or a reasonable value (< 250)
        if speed is not None:
            assert speed < 250.0


# ---------------------------------------------------------------------------
# Two-gate speed tests
# ---------------------------------------------------------------------------


class TestTwoGateSpeed:
    def test_no_crossing_returns_none(self):
        calib = _make_two_gate_calib(ga=200, gb=400, sep=10.0)
        est = SpeedEstimator(calib, min_track_frames=2)
        # Vehicle never crosses either gate
        positions = [(i * 0.04, 50.0, 100.0) for i in range(5)]
        track = _make_track(positions=positions)
        speed = est.update(track)
        assert speed is None

    def test_single_crossing_returns_none(self):
        calib = _make_two_gate_calib(ga=200, gb=400, sep=10.0)
        est = SpeedEstimator(calib, min_track_frames=2)
        # Cross gate A but not gate B
        positions = [
            (0.0,  50.0, 150.0),
            (0.04, 50.0, 210.0),  # crosses gate A (y=200)
            (0.08, 50.0, 250.0),
        ]
        track = _make_track(positions=positions)
        speed = est.update(track)
        assert speed is None

    def test_both_crossings_produces_speed(self):
        calib = _make_two_gate_calib(ga=200, gb=400, sep=10.0)
        est = SpeedEstimator(calib, min_track_frames=2)
        # Cross gate A at t=0.2, gate B at t=1.2 → 10 m / 1 s = 36 km/h
        positions = [
            (0.0,  50.0, 150.0),
            (0.2,  50.0, 210.0),  # crosses gate A
            (1.2,  50.0, 410.0),  # crosses gate B
            (1.3,  50.0, 430.0),
        ]
        track = _make_track(positions=positions)
        speed = est.update(track)
        assert speed is not None
        assert abs(speed - 36.0) < 2.0


# ---------------------------------------------------------------------------
# Moving camera
# ---------------------------------------------------------------------------


class TestMovingCamera:
    def test_moving_camera_marks_unavailable(self):
        calib = _make_homography_calib()
        est = SpeedEstimator(calib)
        positions = [(i * 0.04, 50.0, i * 2.0) for i in range(20)]
        track = _make_track(positions=positions)
        est.camera_type_unavailable(track)
        assert track.current_speed_kmh is None
