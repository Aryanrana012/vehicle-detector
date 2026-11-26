"""
detection/vehicle_tracker.py

Maintains per-vehicle state: position history, timestamp history, and
the best plate reading collected so far.

This module does NOT run YOLO inference itself.  Instead it consumes raw
Ultralytics Results objects (returned by VehicleDetector.detect_with_tracking)
and extracts track IDs, class labels, and bounding boxes.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class VehicleTrack:
    """Accumulated state for a single tracked vehicle."""

    track_id: int
    class_id: int
    class_name: str

    # List of (timestamp_seconds, bottom_centre_x, bottom_centre_y)
    positions: List[Tuple[float, float, float]] = field(default_factory=list)

    # List of (timestamp_seconds, x1, y1, x2, y2, confidence)
    boxes: List[Tuple[float, float, float, float, float, float]] = field(default_factory=list)

    # OCR results: list of (text, confidence)
    plate_readings: List[Tuple[str, float]] = field(default_factory=list)

    # Best plate reading selected by max confidence
    best_plate_text: Optional[str] = None
    best_plate_confidence: float = 0.0
    best_plate_detection_confidence: Optional[float] = None
    best_plate_crop: Optional[np.ndarray] = None

    # Speed estimates: list of (timestamp_seconds, speed_kmh)
    speed_history: List[Tuple[float, float]] = field(default_factory=list)
    current_speed_kmh: Optional[float] = None

    def add_position(
        self, ts: float, x1: float, y1: float, x2: float, y2: float, conf: float
    ) -> None:
        bx = (x1 + x2) / 2.0
        by = y2  # bottom-centre ground contact point
        self.positions.append((ts, bx, by))
        self.boxes.append((ts, x1, y1, x2, y2, conf))

    def add_plate(
        self,
        text: str,
        confidence: float,
        crop: Optional[np.ndarray] = None,
        detection_confidence: Optional[float] = None,
    ) -> None:
        self.plate_readings.append((text, confidence))
        if confidence > self.best_plate_confidence:
            self.best_plate_text = text
            self.best_plate_confidence = confidence
            self.best_plate_crop = crop
            self.best_plate_detection_confidence = detection_confidence

    @property
    def first_seen(self) -> Optional[float]:
        return self.positions[0][0] if self.positions else None

    @property
    def last_seen(self) -> Optional[float]:
        return self.positions[-1][0] if self.positions else None

    @property
    def last_box(self) -> Optional[Tuple[float, float, float, float]]:
        """Return (x1, y1, x2, y2) of the most recent bounding box."""
        if self.boxes:
            _, x1, y1, x2, y2, _ = self.boxes[-1]
            return (x1, y1, x2, y2)
        return None


# ---------------------------------------------------------------------------
# Tracker manager
# ---------------------------------------------------------------------------


class VehicleTracker:
    """
    Maintains a dictionary of VehicleTrack objects indexed by tracking ID.

    Usage
    -----
    tracker = VehicleTracker()
    for frame, ts in video_stream():
        results = detector.detect_with_tracking(frame, ...)
        active_ids = tracker.update(results, ts)
    """

    def __init__(self) -> None:
        self.tracks: Dict[int, VehicleTrack] = {}
        self._class_names: Dict[int, str] = {
            2: "car", 3: "motorcycle", 5: "bus", 7: "truck"
        }

    def update(self, results, timestamp: float) -> List[int]:
        """
        Ingest a single Ultralytics Results object and update internal state.

        Parameters
        ----------
        results : list[ultralytics.engine.results.Results]
            Raw output from YOLO.track().
        timestamp : float
            Timestamp of this frame in seconds.

        Returns
        -------
        list[int]
            Track IDs visible in this frame.
        """
        active_ids: List[int] = []

        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes

            if boxes.id is None:
                # Tracking not yet initialised for this frame (e.g. first frame)
                continue

            for i in range(len(boxes)):
                track_id = int(boxes.id[i].item())
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                class_name = self._class_names.get(cls_id, f"class_{cls_id}")

                if track_id not in self.tracks:
                    self.tracks[track_id] = VehicleTrack(
                        track_id=track_id,
                        class_id=cls_id,
                        class_name=class_name,
                    )

                self.tracks[track_id].add_position(ts=timestamp, x1=x1, y1=y1, x2=x2, y2=y2, conf=conf)
                active_ids.append(track_id)

        return active_ids

    def get_track(self, track_id: int) -> Optional[VehicleTrack]:
        return self.tracks.get(track_id)

    def all_tracks(self) -> List[VehicleTrack]:
        return list(self.tracks.values())

    def reset(self) -> None:
        self.tracks.clear()
