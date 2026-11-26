"""
tests/test_vehicle_tracker.py

Unit tests for the VehicleTracker class.
No model inference required.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock

from detection.vehicle_tracker import VehicleTrack, VehicleTracker


# ---------------------------------------------------------------------------
# VehicleTrack tests
# ---------------------------------------------------------------------------


class TestVehicleTrack:
    def test_add_position_records_bottom_centre(self):
        track = VehicleTrack(track_id=1, class_id=2, class_name='car')
        track.add_position(ts=0.0, x1=10, y1=20, x2=90, y2=100, conf=0.9)
        ts, bx, by = track.positions[0]
        assert bx == 50.0   # (10+90)/2
        assert by == 100.0  # y2

    def test_first_last_seen(self):
        track = VehicleTrack(track_id=1, class_id=2, class_name='car')
        track.add_position(ts=1.0, x1=0, y1=0, x2=100, y2=100, conf=0.9)
        track.add_position(ts=2.5, x1=10, y1=10, x2=110, y2=110, conf=0.8)
        assert track.first_seen == 1.0
        assert track.last_seen  == 2.5

    def test_first_last_seen_empty(self):
        track = VehicleTrack(track_id=1, class_id=2, class_name='car')
        assert track.first_seen is None
        assert track.last_seen  is None

    def test_add_plate_keeps_best_confidence(self):
        track = VehicleTrack(track_id=1, class_id=2, class_name='car')
        track.add_plate('ABC123', 0.70)
        track.add_plate('ABX123', 0.85)
        track.add_plate('ABCXXX', 0.60)
        assert track.best_plate_text == 'ABX123'
        assert track.best_plate_confidence == 0.85

    def test_best_plate_keeps_its_crop_and_detection_confidence(self):
        track = VehicleTrack(track_id=1, class_id=2, class_name='car')
        crop = np.ones((12, 24, 3), dtype=np.uint8)
        track.add_plate('ABC123', 0.85, crop, 0.91)

        assert track.best_plate_crop is crop
        assert track.best_plate_detection_confidence == 0.91

    def test_last_box(self):
        track = VehicleTrack(track_id=1, class_id=2, class_name='car')
        track.add_position(ts=0.0, x1=10, y1=20, x2=90, y2=100, conf=0.9)
        track.add_position(ts=0.1, x1=15, y1=25, x2=95, y2=105, conf=0.8)
        x1, y1, x2, y2 = track.last_box
        assert x1 == 15
        assert y2 == 105

    def test_last_box_empty(self):
        track = VehicleTrack(track_id=1, class_id=2, class_name='car')
        assert track.last_box is None


# ---------------------------------------------------------------------------
# VehicleTracker tests
# ---------------------------------------------------------------------------


class _MockItem:
    def __init__(self, val):
        self._val = val
    def item(self):
        return self._val
    def tolist(self):
        return list(self._val)


def _make_results(track_ids, class_ids, boxes, confs):
    """Build a mock Ultralytics Results list."""
    result = MagicMock()
    result.boxes = MagicMock()
    result.boxes.id   = [_MockItem(v) for v in track_ids]
    result.boxes.cls  = [_MockItem(v) for v in class_ids]
    result.boxes.conf = [_MockItem(v) for v in confs]
    result.boxes.xyxy = [_MockItem(v) for v in boxes]
    result.boxes.__len__ = lambda self: len(track_ids)
    return [result]


class TestVehicleTracker:
    def test_new_track_created_on_first_update(self):
        tracker = VehicleTracker()
        results = _make_results([42], [2], [[10, 20, 90, 100]], [0.9])
        active = tracker.update(results, timestamp=0.0)
        assert 42 in active
        assert 42 in tracker.tracks
        assert tracker.tracks[42].class_name == 'car'

    def test_same_track_accumulates_positions(self):
        tracker = VehicleTracker()
        for i in range(5):
            results = _make_results([1], [2], [[i*10, 0, i*10+80, 100]], [0.9])
            tracker.update(results, timestamp=i * 0.04)

        track = tracker.tracks[1]
        assert len(track.positions) == 5

    def test_no_id_in_results_returns_empty(self):
        result = MagicMock()
        result.boxes = MagicMock()
        result.boxes.id = None
        tracker = VehicleTracker()
        active = tracker.update([result], timestamp=0.0)
        assert active == []

    def test_reset_clears_tracks(self):
        tracker = VehicleTracker()
        results = _make_results([1], [2], [[0, 0, 100, 100]], [0.9])
        tracker.update(results, timestamp=0.0)
        assert len(tracker.tracks) == 1
        tracker.reset()
        assert len(tracker.tracks) == 0

    def test_multiple_vehicles_tracked(self):
        tracker = VehicleTracker()
        results = _make_results(
            [1, 2, 3],
            [2, 3, 5],
            [[0, 0, 80, 100], [100, 0, 180, 100], [200, 0, 280, 100]],
            [0.9, 0.85, 0.8],
        )
        active = tracker.update(results, timestamp=0.0)
        assert set(active) == {1, 2, 3}
        assert tracker.tracks[1].class_name == 'car'
        assert tracker.tracks[2].class_name == 'motorcycle'
        assert tracker.tracks[3].class_name == 'bus'
