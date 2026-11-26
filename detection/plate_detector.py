"""
detection/plate_detector.py

Wraps a custom YOLO model trained to detect number plates.

Key design decisions
--------------------
* The model is SEPARATE from the vehicle detector — do not substitute one for the other.
* If the checkpoint file does not exist, PlateDetector.is_available returns False
  and detect() returns an empty list.  The calling pipeline must handle this
  gracefully and surface a clear status message to the user.
* Plates are detected in the full frame (or in a cropped vehicle region) and
  the crop is returned so that OCR can run on it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class PlateDetection(NamedTuple):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    crop: Optional[np.ndarray]  # BGR plate crop; None if crop extraction failed


class PlateDetector:
    """
    Custom YOLO number-plate detector.

    Parameters
    ----------
    model_path : str | Path
        Path to the trained plate-detection weights (.pt).
    confidence : float
        Detection confidence threshold.
    padding : int
        Extra pixels added to each side of the detected plate crop.
    """

    STATUS_OK             = "ok"
    STATUS_NOT_FOUND      = "model_not_found"
    STATUS_LOAD_ERROR     = "load_error"
    STATUS_UNAVAILABLE    = "unavailable"

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.30,
        padding: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.padding = padding
        self._model = None
        self.status = self.STATUS_UNAVAILABLE
        self.status_message = "Not yet initialised."
        self._attempt_load()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _attempt_load(self) -> None:
        if not self.model_path.exists():
            self.status = self.STATUS_NOT_FOUND
            self.status_message = (
                f"Plate detector checkpoint not found at '{self.model_path}'. "
                "Vehicle detection and tracking will still work. "
                "To enable plate recognition, provide the supplied models/best.pt "
                "or train a replacement and set PLATE_MODEL_PATH."
            )
            logger.warning(self.status_message)
            return

        try:
            from ultralytics import YOLO  # type: ignore
            self._model = YOLO(str(self.model_path))
            self.status = self.STATUS_OK
            self.status_message = f"Plate detector loaded: {self.model_path}"
            logger.info(self.status_message)
        except Exception as exc:
            self.status = self.STATUS_LOAD_ERROR
            self.status_message = (
                f"Failed to load plate detector from '{self.model_path}': {exc}"
            )
            logger.error(self.status_message)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        return self._model is not None and self.status == self.STATUS_OK

    def detect(
        self,
        frame: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[PlateDetection]:
        """
        Detect number plates in *frame* (or a region of interest within it).

        Parameters
        ----------
        frame : np.ndarray
            Full BGR frame.
        roi : (x1, y1, x2, y2) | None
            If provided, inference runs on the cropped region and coordinates
            are mapped back to full-frame space.

        Returns
        -------
        list[PlateDetection]
        """
        if not self.is_available:
            return []

        if roi is not None:
            rx1, ry1, rx2, ry2 = (int(v) for v in roi)
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2 = min(frame.shape[1], rx2)
            ry2 = min(frame.shape[0], ry2)
            inference_frame = frame[ry1:ry2, rx1:rx2]
            if inference_frame.size == 0:
                return []
            offset_x, offset_y = rx1, ry1
        else:
            inference_frame = frame
            offset_x, offset_y = 0, 0

        results = self._model.predict(
            inference_frame,
            conf=self.confidence,
            verbose=False,
        )

        detections: List[PlateDetection] = []
        for result in results:
            if result.boxes is None:
                continue
            for i in range(len(result.boxes)):
                bx1, by1, bx2, by2 = result.boxes.xyxy[i].tolist()
                conf = float(result.boxes.conf[i].item())

                # Map back to full-frame coordinates
                fx1 = bx1 + offset_x
                fy1 = by1 + offset_y
                fx2 = bx2 + offset_x
                fy2 = by2 + offset_y

                # Extract and pad crop
                crop = self._extract_crop(frame, fx1, fy1, fx2, fy2)
                detections.append(PlateDetection(fx1, fy1, fx2, fy2, conf, crop))

        return detections

    def _extract_crop(
        self, frame: np.ndarray, x1: float, y1: float, x2: float, y2: float
    ) -> Optional[np.ndarray]:
        p = self.padding
        h, w = frame.shape[:2]
        cx1 = max(0, int(x1) - p)
        cy1 = max(0, int(y1) - p)
        cx2 = min(w, int(x2) + p)
        cy2 = min(h, int(y2) + p)
        crop = frame[cy1:cy2, cx1:cx2]
        return crop if crop.size > 0 else None
