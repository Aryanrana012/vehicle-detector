"""
detection/speed_estimator.py

Speed estimation module.

Supports
--------
* Homography (fixed camera) – transforms bottom-centre ground contacts to
  metric road-plane coordinates and calculates displacement over time.
* Two-gate (fixed camera) – timestamps when a vehicle crosses each gate line
  and divides gate separation by elapsed time.
* Moving camera / unknown – marks speed as UNAVAILABLE; does NOT fabricate km/h.

The speed_history is smoothed with a rolling median to reduce position noise
without masking genuine speed changes.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .calibration import Calibration, CalibMethod
from .vehicle_tracker import VehicleTrack

logger = logging.getLogger(__name__)

UNAVAILABLE = None  # sentinel for "speed cannot be calculated"


def _rolling_median(values: List[float], window: int) -> float:
    """Compute a rolling median over the last *window* values."""
    if not values:
        return 0.0
    arr = np.array(values[-window:])
    return float(np.median(arr))


class SpeedEstimator:
    """
    Estimates vehicle speeds given a Calibration object.

    Parameters
    ----------
    calibration : Calibration
    smoothing_window : int
        Number of frames to use in the rolling median speed smoother.
    min_track_frames : int
        Minimum position history length before a speed estimate is emitted.
    """

    def __init__(
        self,
        calibration: Calibration,
        smoothing_window: int = 7,
        min_track_frames: int = 10,
    ) -> None:
        self.calibration = calibration
        self.smoothing_window = smoothing_window
        self.min_track_frames = min_track_frames

        # For two-gate: per-track gate crossing times {track_id: [time_A, time_B]}
        self._gate_crossings: Dict[int, List[Optional[float]]] = {}

        # Speed history buffers {track_id: deque of (ts, speed_kmh)}
        self._speed_buffers: Dict[int, Deque[Tuple[float, float]]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, track: VehicleTrack) -> Optional[float]:
        """
        Update speed estimate for a single VehicleTrack.

        Returns the smoothed speed in km/h, or None if unavailable.
        Updates track.current_speed_kmh in-place.
        """
        if not self.calibration.is_valid:
            track.current_speed_kmh = UNAVAILABLE
            return UNAVAILABLE

        if self.calibration.method == CalibMethod.HOMOGRAPHY:
            speed = self._update_homography(track)
        elif self.calibration.method == CalibMethod.TWO_GATE:
            speed = self._update_two_gate(track)
        else:
            speed = UNAVAILABLE

        track.current_speed_kmh = speed
        if speed is not None:
            ts = track.last_seen or 0.0
            track.speed_history.append((ts, speed))
        return speed

    def camera_type_unavailable(self, track: VehicleTrack) -> None:
        """
        Explicitly mark a track as having no speed estimate because the camera
        type is 'moving' or 'unknown' and no valid metric calibration exists.
        """
        track.current_speed_kmh = UNAVAILABLE

    # ------------------------------------------------------------------
    # Homography method
    # ------------------------------------------------------------------

    def _update_homography(self, track: VehicleTrack) -> Optional[float]:
        positions = track.positions  # list of (ts, bx, by)
        if len(positions) < self.min_track_frames:
            return UNAVAILABLE

        hc = self.calibration.homography
        if hc is None or not hc.is_valid:
            return UNAVAILABLE

        # Transform the last N positions to metric coordinates
        window = min(len(positions), self.smoothing_window * 2 + 1)
        recent = positions[-window:]

        try:
            real_pts = [
                hc.transform_point(bx, by) for _, bx, by in recent
            ]
        except Exception as exc:
            logger.debug("Homography transform failed: %s", exc)
            return UNAVAILABLE

        # Calculate per-step speeds
        raw_speeds: List[float] = []
        for i in range(1, len(recent)):
            ts_prev, _, _ = recent[i - 1]
            ts_cur,  _, _ = recent[i]
            dt = ts_cur - ts_prev
            if dt < 1e-4:
                continue
            dx = real_pts[i][0] - real_pts[i - 1][0]
            dy = real_pts[i][1] - real_pts[i - 1][1]
            dist_m = np.sqrt(dx ** 2 + dy ** 2)
            speed_ms = dist_m / dt
            speed_kmh = speed_ms * 3.6
            # Reject physically implausible values (> 250 km/h)
            if 0 < speed_kmh < 250:
                raw_speeds.append(speed_kmh)

        if not raw_speeds:
            return UNAVAILABLE

        # Buffer and smooth
        tid = track.track_id
        if tid not in self._speed_buffers:
            self._speed_buffers[tid] = deque(maxlen=self.smoothing_window * 3)
        self._speed_buffers[tid].extend(raw_speeds)

        smoothed = _rolling_median(list(self._speed_buffers[tid]), self.smoothing_window)
        return round(smoothed, 1)

    # ------------------------------------------------------------------
    # Two-gate method
    # ------------------------------------------------------------------

    def _check_gate_crossing(
        self, by: float, gate_y: float, prev_by: Optional[float]
    ) -> bool:
        """Returns True if the vehicle crossed gate_y between prev_by and by."""
        if prev_by is None:
            return False
        return (prev_by - gate_y) * (by - gate_y) <= 0

    def _update_two_gate(self, track: VehicleTrack) -> Optional[float]:
        tg = self.calibration.two_gate
        if tg is None or not tg.is_valid:
            return UNAVAILABLE

        positions = track.positions
        if len(positions) < 2:
            return UNAVAILABLE

        tid = track.track_id
        if tid not in self._gate_crossings:
            self._gate_crossings[tid] = [None, None]

        crossings = self._gate_crossings[tid]
        gate_a_y = tg.gate_a_y
        gate_b_y = tg.gate_b_y

        for i in range(1, len(positions)):
            ts_prev, _, by_prev = positions[i - 1]
            ts_cur,  _, by_cur  = positions[i]

            if crossings[0] is None and self._check_gate_crossing(by_cur, gate_a_y, by_prev):
                crossings[0] = ts_cur
                logger.debug("Track %d crossed gate A at t=%.3f s", tid, ts_cur)

            if crossings[1] is None and self._check_gate_crossing(by_cur, gate_b_y, by_prev):
                crossings[1] = ts_cur
                logger.debug("Track %d crossed gate B at t=%.3f s", tid, ts_cur)

            if crossings[0] is not None and crossings[1] is not None:
                break

        if crossings[0] is not None and crossings[1] is not None:
            speed = tg.compute_speed_kmh(crossings[0], crossings[1])
            return round(speed, 1) if speed is not None else UNAVAILABLE

        return UNAVAILABLE  # still waiting for second crossing
