"""
detection/video_processor.py

Frame-by-frame video processing pipeline.

Pipeline steps (per frame)
--------------------------
1. Read frame & compute timestamp.
2. Run YOLO tracking → update VehicleTracker.
3. For each active track:
   a. Detect number plate (if model available).
   b. Run OCR on plate crop (if plate detector fired).
   c. Update speed estimate.
4. Draw annotations.
5. Write annotated frame to output video.
6. Update progress callback.

After all frames:
7. Finalize output video.
8. Generate CSV report.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .calibration import Calibration, CalibMethod
from .plate_detector import PlateDetector
from .plate_ocr import PlateOCR
from .speed_estimator import SpeedEstimator
from .vehicle_detector import VehicleDetector
from .vehicle_tracker import VehicleTrack, VehicleTracker

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

_COLORS = {
    "car":        (86,  180, 233),
    "motorcycle": (230, 159,   0),
    "bus":        (0,   158, 115),
    "truck":      (213,  94,   0),
}
_DEFAULT_COLOR = (204, 204, 204)
_PLATE_COLOR   = (255, 220,   0)


def _color_for(class_name: str) -> Tuple[int, int, int]:
    return _COLORS.get(class_name, _DEFAULT_COLOR)


def associate_plate_to_track(plate_box, vehicle_boxes: Dict[int, Tuple[float, float, float, float]]) -> Optional[int]:
    """Associate a plate box with the vehicle having the strongest overlap."""
    px1, py1, px2, py2 = plate_box
    parea = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    best_id = None
    best_score = 0.0
    for track_id, box in vehicle_boxes.items():
        vx1, vy1, vx2, vy2 = box
        ix1, iy1 = max(px1, vx1), max(py1, vy1)
        ix2, iy2 = min(px2, vx2), min(py2, vy2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if parea <= 0:
            continue
        contained = intersection / parea
        if contained > best_score:
            best_score = contained
            best_id = track_id
    return best_id if best_score >= 0.50 else None


def _draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int],
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    # Background rectangle
    cv2.rectangle(frame, (x, y - h - baseline - 2), (x + w + 4, y + baseline), (20, 20, 20), -1)
    cv2.putText(frame, text, (x + 2, y - 2), font, font_scale, color, thickness, cv2.LINE_AA)


def _annotate_frame(
    frame: np.ndarray,
    tracks: List[VehicleTrack],
    active_ids: List[int],
    calibration: Optional[Calibration] = None,
    gate_a_y: Optional[float] = None,
    gate_b_y: Optional[float] = None,
) -> np.ndarray:
    annotated = frame.copy()

    # Draw gate lines for two-gate calibration
    if gate_a_y is not None:
        cv2.line(annotated, (0, int(gate_a_y)), (frame.shape[1], int(gate_a_y)), (0, 255, 255), 2)
        _draw_label(annotated, "Gate A", 5, int(gate_a_y) - 5, (0, 255, 255))
    if gate_b_y is not None:
        cv2.line(annotated, (0, int(gate_b_y)), (frame.shape[1], int(gate_b_y)), (0, 255, 255), 2)
        _draw_label(annotated, "Gate B", 5, int(gate_b_y) - 5, (0, 255, 255))

    for track_id in active_ids:
        track = next((t for t in tracks if t.track_id == track_id), None)
        if track is None:
            continue

        box = track.last_box
        if box is None:
            continue

        x1, y1, x2, y2 = (int(v) for v in box)
        color = _color_for(track.class_name)

        # Vehicle bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Label: ID + class + speed
        speed_str = (
            f"{track.current_speed_kmh:.0f} km/h"
            if track.current_speed_kmh is not None
            else "spd: N/A"
        )
        label = f"#{track.track_id} {track.class_name} | {speed_str}"
        _draw_label(annotated, label, x1, y1, color)

        # Plate text
        if track.best_plate_text:
            plate_label = f"[{track.best_plate_text}]"
            _draw_label(annotated, plate_label, x1, y2 + 16, _PLATE_COLOR, font_scale=0.5)

    return annotated


# ---------------------------------------------------------------------------
# VideoProcessor
# ---------------------------------------------------------------------------


class ProcessingError(Exception):
    pass


class VideoProcessor:
    """
    Orchestrates the full detection → tracking → OCR → speed → output pipeline.

    Parameters
    ----------
    vehicle_detector : VehicleDetector
    plate_detector   : PlateDetector
    ocr              : PlateOCR
    calibration      : Calibration
    camera_type      : 'fixed' | 'moving' | 'unknown'
    frame_skip       : int  – process every Nth frame (1 = every frame).
    smoothing_window : int  – speed smoother window size.
    min_track_frames : int  – frames before speed is reported.
    progress_callback: callable(pct: int, message: str) | None
    """

    def __init__(
        self,
        vehicle_detector: VehicleDetector,
        plate_detector: PlateDetector,
        ocr: PlateOCR,
        calibration: Calibration,
        camera_type: str = "unknown",
        frame_skip: int = 1,
        smoothing_window: int = 7,
        min_track_frames: int = 10,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> None:
        self.vehicle_detector = vehicle_detector
        self.plate_detector   = plate_detector
        self.ocr              = ocr
        self.calibration      = calibration
        self.camera_type      = camera_type
        self.frame_skip       = max(1, frame_skip)
        self.progress_callback = progress_callback

        self.tracker = VehicleTracker()
        self.plate_crops: List[np.ndarray] = []
        self.speed_estimator = SpeedEstimator(
            calibration=calibration,
            smoothing_window=smoothing_window,
            min_track_frames=min_track_frames,
        )

        self._tracker_yaml = "bytetrack.yaml"  # default

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path,
        output_codec: str = "mp4v",
    ) -> Dict:
        """
        Process *input_path* and write annotated video to *output_path*.

        Returns a summary dict with per-track results.
        """
        input_path  = Path(input_path)
        output_path = Path(output_path)

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ProcessingError(f"Cannot open video: {input_path}")

        fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            "Processing '%s': %dx%d @ %.2f fps, %d frames.",
            input_path.name, width, height, fps, total_frames,
        )

        # Build video writer
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*output_codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            # Fallback codec
            logger.warning("Codec '%s' failed; trying 'XVID'.", output_codec)
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            output_path = output_path.with_suffix(".avi")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise ProcessingError("Could not initialise video writer with mp4v or XVID codec.")

        # Gate y-coords for annotation
        gate_a_y = gate_b_y = None
        if (self.calibration.method == CalibMethod.TWO_GATE
                and self.calibration.two_gate is not None):
            gate_a_y = self.calibration.two_gate.gate_a_y
            gate_b_y = self.calibration.two_gate.gate_b_y

        frame_idx = 0
        processed  = 0
        start_time = time.monotonic()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                timestamp = frame_idx / fps

                if frame_idx % self.frame_skip != 0:
                    writer.write(frame)  # pass-through unprocessed frames
                    continue

                processed += 1
                active_ids = self._process_frame(frame, timestamp)

                annotated = _annotate_frame(
                    frame,
                    self.tracker.all_tracks(),
                    active_ids,
                    calibration=self.calibration,
                    gate_a_y=gate_a_y,
                    gate_b_y=gate_b_y,
                )
                writer.write(annotated)

                # Progress
                if total_frames > 0 and self.progress_callback:
                    pct = int(frame_idx / total_frames * 100)
                    elapsed = time.monotonic() - start_time
                    fps_proc = processed / elapsed if elapsed > 0 else 0
                    self.progress_callback(
                        pct,
                        f"Frame {frame_idx}/{total_frames} | "
                        f"{fps_proc:.1f} fps processing",
                    )

        finally:
            cap.release()
            writer.release()

        summary = self._build_summary(input_path.name, output_path)
        logger.info("Processing complete. %d tracks found.", len(self.tracker.all_tracks()))
        return summary

    # ------------------------------------------------------------------
    # Private: per-frame pipeline
    # ------------------------------------------------------------------

    def process_image(
        self,
        input_path: str | Path,
        output_path: str | Path,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict:
        """Detect and annotate a single image without inventing tracking or speed."""
        self.plate_crops = []
        input_path = Path(input_path)
        output_path = Path(output_path)
        frame = cv2.imread(str(input_path))
        if frame is None:
            raise ProcessingError(f"Cannot read image: {input_path}")

        if progress_callback:
            progress_callback(10, "Running vehicle detection …")
        detections = self.vehicle_detector.detect(frame)
        vehicle_boxes: Dict[int, Tuple[float, float, float, float]] = {}
        tracks: List[VehicleTrack] = []

        for index, detection in enumerate(detections, start=1):
            track = VehicleTrack(track_id=index, class_id=detection.class_id,
                                 class_name=detection.class_name)
            track.add_position(ts=0.0, x1=detection.x1, y1=detection.y1,
                               x2=detection.x2, y2=detection.y2,
                               conf=detection.confidence)
            tracks.append(track)
            vehicle_boxes[index] = (detection.x1, detection.y1,
                                    detection.x2, detection.y2)

        if progress_callback:
            progress_callback(35, "Detecting number plates …")

        plate_crops = []
        standalone_plates = []
        if self.plate_detector.is_available:
            plates = self.plate_detector.detect(frame)
            for plate in plates:
                associated_id = associate_plate_to_track(
                    (plate.x1, plate.y1, plate.x2, plate.y2), vehicle_boxes
                )
                if plate.crop is not None and self.ocr.is_available:
                    text, conf = self.ocr.read_plate(plate.crop)
                    if text and associated_id is not None:
                        track = tracks[associated_id - 1]
                        track.add_plate(text, conf, plate.crop.copy(), plate.confidence)
                    elif text:
                        crop_index = len(plate_crops)
                        plate_crops.append(plate.crop.copy())
                        standalone_plates.append({
                            "plate_text": text,
                            "plate_confidence": round(conf, 3),
                            "detection_confidence": round(plate.confidence, 3),
                            "plate_crop_index": crop_index,
                        })
                        x1, y1, x2, y2 = (int(v) for v in (
                            plate.x1, plate.y1, plate.x2, plate.y2
                        ))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), _PLATE_COLOR, 2)
                        _draw_label(frame, f"Plate: {text}", x1, y1, _PLATE_COLOR)
        if progress_callback:
            progress_callback(85, "Writing annotated image …")

        active_ids = [track.track_id for track in tracks]
        annotated = _annotate_frame(frame, tracks, active_ids,
                                    calibration=self.calibration)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), annotated):
            raise ProcessingError(f"Could not write output image: {output_path}")

        if progress_callback:
            progress_callback(100, "Image processing complete.")

        vehicle_results = []
        for track in tracks:
            crop_index = None
            if track.best_plate_text and track.best_plate_crop is not None:
                crop_index = len(plate_crops)
                plate_crops.append(track.best_plate_crop)
            vehicle_results.append({
                "track_id": track.track_id,
                "class_name": track.class_name,
                "first_seen": 0.0,
                "last_seen": 0.0,
                "plate_text": track.best_plate_text,
                "plate_confidence": round(track.best_plate_confidence, 3),
                "plate_detection_confidence": (
                    round(track.best_plate_detection_confidence, 3)
                    if track.best_plate_detection_confidence is not None else None
                ),
                "plate_crop_index": crop_index,
                "speed_kmh": None,
                "speed_method": "none",
                "calibration_valid": False,
                "speed_available": False,
            })

        self.plate_crops = plate_crops
        return {
            "video_name": input_path.name,
            "media_type": "image",
            "output_path": str(output_path),
            "total_vehicles": len(vehicle_results),
            "vehicles": vehicle_results,
            "standalone_plates": standalone_plates,
            "plate_status": self.plate_detector.status_message,
            "ocr_status": self.ocr.status_message,
            "calib_status": "Speed estimation is unavailable for single images.",
        }

    def _process_frame(self, frame: np.ndarray, timestamp: float) -> List[int]:
        """
        Run the full per-frame pipeline.

        Returns the list of track IDs active in this frame.
        """
        # 1. YOLO tracking
        try:
            results = self.vehicle_detector.detect_with_tracking(
                frame,
                tracker=self._tracker_yaml,
                persist=True,
            )
        except Exception as exc:
            logger.warning("Detection failed on frame at t=%.2f: %s", timestamp, exc)
            return []

        # 2. Update tracker state
        active_ids = self.tracker.update(results, timestamp)

        # 3. Per-vehicle: plate + OCR + speed
        for track_id in active_ids:
            track = self.tracker.get_track(track_id)
            if track is None:
                continue

            # Plate detection (throttled: every 5th processed frame to save time)
            if (self.plate_detector.is_available
                    and track.best_plate_confidence < 0.95
                    and len(track.positions) % 5 == 1):
                box = track.last_box
                if box is not None:
                    plates = self.plate_detector.detect(frame, roi=box)
                    for pd in plates:
                        if pd.crop is not None and self.ocr.is_available:
                            text, conf = self.ocr.read_plate(pd.crop)
                            if text:
                                track.add_plate(text, conf, pd.crop.copy(), pd.confidence)

            # Speed estimation
            if self.camera_type == "moving":
                self.speed_estimator.camera_type_unavailable(track)
            else:
                self.speed_estimator.update(track)

        return active_ids

    # ------------------------------------------------------------------
    # Private: result summary
    # ------------------------------------------------------------------

    def _build_summary(self, video_name: str, output_path: Path) -> Dict:
        vehicle_results = []
        plate_crops = []
        for track in self.tracker.all_tracks():
            speed = track.current_speed_kmh
            # Use the last non-None estimate in history if current is None
            if speed is None and track.speed_history:
                speed = track.speed_history[-1][1]

            crop_index = None
            if track.best_plate_text and track.best_plate_crop is not None:
                crop_index = len(plate_crops)
                plate_crops.append(track.best_plate_crop)

            vehicle_results.append({
                "track_id":          track.track_id,
                "class_name":        track.class_name,
                "first_seen":        track.first_seen,
                "last_seen":         track.last_seen,
                "plate_text":        track.best_plate_text,
                "plate_confidence":  round(track.best_plate_confidence, 3),
                "plate_detection_confidence": (
                    round(track.best_plate_detection_confidence, 3)
                    if track.best_plate_detection_confidence is not None else None
                ),
                "plate_crop_index":  crop_index,
                "speed_kmh":         speed,
                "speed_method":      self.calibration.method.value,
                "calibration_valid": self.calibration.is_valid,
                "speed_available":   speed is not None,
            })

        self.plate_crops = plate_crops
        return {
            "video_name":     video_name,
            "output_path":    str(output_path),
            "total_vehicles": len(vehicle_results),
            "vehicles":       vehicle_results,
            "plate_status":   self.plate_detector.status_message,
            "ocr_status":     self.ocr.status_message,
            "calib_status":   self.calibration.status_message,
        }
