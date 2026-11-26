"""
detection/vehicle_detector.py

Wraps Ultralytics YOLO for vehicle detection.

Design decisions
----------------
* The model is loaded ONCE and reused across all frames.
* Only vehicle-class bounding boxes are returned; all other COCO classes
  are filtered out before they reach the caller.
* A clear error is raised (not silently swallowed) when the weights cannot
  be found or downloaded, so the caller can degrade gracefully.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, NamedTuple, Optional

import numpy as np

logger = logging.getLogger(__name__)


class Detection(NamedTuple):
    """Single vehicle detection result."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


class VehicleDetector:
    """
    YOLO-based vehicle detector.

    Parameters
    ----------
    model_path : str | Path
        Path to a YOLO weights file (.pt) or a recognised Ultralytics model
        name such as 'yolo11n.pt'.  If a local path does not exist the
        Ultralytics hub will attempt to download it automatically.
    vehicle_class_ids : list[int]
        COCO class IDs to treat as vehicles (default: car=2, moto=3, bus=5, truck=7).
    confidence : float
        Detection confidence threshold (0-1).
    iou : float
        NMS IoU threshold (0-1).
    """

    def __init__(
        self,
        model_path: str | Path = "yolo11n.pt",
        vehicle_class_ids: Optional[List[int]] = None,
        vehicle_class_names: Optional[dict] = None,
        confidence: float = 0.35,
        iou: float = 0.50,
    ) -> None:
        self.model_path = str(model_path)
        self.vehicle_class_ids = vehicle_class_ids or [2, 3, 5, 7]
        self.vehicle_class_names = vehicle_class_names or {
            2: "car", 3: "motorcycle", 5: "bus", 7: "truck"
        }
        self.confidence = confidence
        self.iou = iou
        self._model = None
        self._load_model()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load the YOLO model; raises RuntimeError with a helpful message on failure."""
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. "
                "Run: pip install ultralytics"
            ) from exc

        local_path = Path(self.model_path)
        if not local_path.exists():
            # If not a local file, Ultralytics will download from its hub.
            logger.info(
                "Model file '%s' not found locally — Ultralytics will attempt to download it.",
                self.model_path,
            )

        try:
            self._model = YOLO(self.model_path)
            logger.info("Vehicle detector loaded: %s", self.model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load vehicle model from '{self.model_path}'. "
                f"Ensure the file exists or internet access is available for download.\n"
                f"Original error: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame and return vehicle detections.

        Parameters
        ----------
        frame : np.ndarray
            BGR image array as returned by OpenCV.

        Returns
        -------
        list[Detection]
        """
        if self._model is None:
            raise RuntimeError("Model is not loaded.")

        results = self._model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou,
            classes=self.vehicle_class_ids,
            verbose=False,
        )

        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                if cls_id not in self.vehicle_class_ids:
                    continue
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                conf = float(boxes.conf[i].item())
                class_name = self.vehicle_class_names.get(cls_id, f"class_{cls_id}")
                detections.append(Detection(x1, y1, x2, y2, conf, cls_id, class_name))

        return detections

    def detect_with_tracking(
        self,
        frame: np.ndarray,
        tracker: str = "bytetrack.yaml",
        persist: bool = True,
    ):
        """
        Run YOLO's built-in tracking (ByteTrack or BoT-SORT) on a single frame.

        Returns the raw Ultralytics Results object so that the caller can
        extract both boxes and track IDs.
        """
        if self._model is None:
            raise RuntimeError("Model is not loaded.")

        results = self._model.track(
            frame,
            conf=self.confidence,
            iou=self.iou,
            classes=self.vehicle_class_ids,
            tracker=tracker,
            persist=persist,
            verbose=False,
        )
        return results

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
