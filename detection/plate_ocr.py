"""Official Awiros ANPR OCR integration using PaddleOCR PP-OCRv5."""

from __future__ import annotations

import copy
import logging
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_PLATE_CHARS = re.compile(r"[A-Z0-9]", re.IGNORECASE)
CTC_NUM_CLASSES = 64
NRTR_NUM_CLASSES = 67
MODEL_CONFIG = {
    "Architecture": {
        "model_type": "rec",
        "algorithm": "SVTR_HGNet",
        "Transform": None,
        "Backbone": {"name": "PPHGNetV2_B4", "text_rec": True},
        "Head": {
            "name": "MultiHead",
            "out_channels_list": {
                "CTCLabelDecode": CTC_NUM_CLASSES,
                "NRTRLabelDecode": NRTR_NUM_CLASSES,
            },
            "head_list": [
                {"CTCHead": {"Neck": {"name": "svtr", "dims": 120, "depth": 2,
                                      "hidden_dims": 120, "kernel_size": [1, 3],
                                      "use_guide": True},
                              "Head": {"fc_decay": 1e-05}}},
                {"NRTRHead": {"nrtr_dim": 384, "max_text_length": 25}},
            ],
        },
    },
}
IMAGE_SHAPE = [3, 48, 320]


def _clean_plate_text(raw: str) -> str:
    text = "".join(ch for ch in raw.upper() if _PLATE_CHARS.match(ch))
    return text.strip()


class PlateOCR:
    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu: str = "auto",
        min_confidence: float = 0.40,
        weights_path: str | Path = "models/ocr_num.safetensors",
        dict_path: str | Path = "models/en_dict.txt",
        paddleocr_dir: str | Path = "PaddleOCR",
    ) -> None:
        self.languages = languages or ["en"]
        self._gpu_setting = str(gpu).lower()
        self.min_confidence = min_confidence
        self.weights_path = Path(weights_path)
        self.dict_path = Path(dict_path)
        self.paddleocr_dir = Path(paddleocr_dir)
        self._paddle = None
        self._model = None
        self._post_process = None
        self._available = False
        self._status_message = "Awiros OCR not yet initialised."
        self._initialization_lock = threading.Lock()
        self._inference_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="plate-ocr",
        )

    def _resolve_device(self, paddle) -> str:
        if self._gpu_setting == "true":
            return "gpu" if paddle.is_compiled_with_cuda() else "cpu"
        if self._gpu_setting == "false":
            return "cpu"
        return "gpu" if paddle.is_compiled_with_cuda() else "cpu"

    def _ensure_paddleocr(self) -> Optional[Path]:
        candidates = [self.paddleocr_dir, Path(__file__).resolve().parent.parent / "PaddleOCR"]
        for root in candidates:
            if (root / "ppocr" / "__init__.py").is_file():
                root_str = str(root)
                if root_str not in sys.path:
                    sys.path.insert(0, root_str)
                return root

        clone_target = candidates[1]
        try:
            clone_target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.check_call([
                "git", "clone", "--depth", "1",
                "https://github.com/PaddlePaddle/PaddleOCR.git",
                str(clone_target),
            ])
            if (clone_target / "ppocr" / "__init__.py").is_file():
                sys.path.insert(0, str(clone_target))
                return clone_target
        except Exception as exc:
            logger.warning("Could not auto-clone PaddleOCR: %s", exc)
        return None

    def _ensure_reader(self) -> None:
        if self._available:
            return

        with self._initialization_lock:
            if self._model is not None:
                return
            if not self.weights_path.is_file():
                self._status_message = f"Awiros OCR weights not found: {self.weights_path}"
                return
            if not self.dict_path.is_file():
                self._status_message = f"Awiros OCR dictionary not found: {self.dict_path}"
                return

            try:
                import paddle
                from safetensors.numpy import load_file
            except ImportError as exc:
                self._status_message = (
                    "Awiros OCR dependencies missing. Install PaddlePaddle and safetensors; "
                    f"original error: {exc}"
                )
                logger.warning(self._status_message)
                return

            paddleocr_dir = self._ensure_paddleocr()
            if paddleocr_dir is None:
                self._status_message = (
                    "Official PaddleOCR source is missing. Set PADDLEOCR_DIR or clone "
                    "https://github.com/PaddlePaddle/PaddleOCR.git"
                )
                return

            try:
                from ppocr.modeling.architectures import build_model
                from ppocr.postprocess import build_post_process

                device = self._resolve_device(paddle)
                paddle.set_device(device)
                self._post_process = build_post_process({
                    "name": "CTCLabelDecode",
                    "character_dict_path": str(self.dict_path),
                    "use_space_char": True,
                })
                self._model = build_model(copy.deepcopy(MODEL_CONFIG)["Architecture"])
                self._model.eval()
                np_state = load_file(str(self.weights_path))
                state_dict = {key: paddle.to_tensor(value) for key, value in np_state.items()}
                self._model.set_state_dict(state_dict)
                self._paddle = paddle
                self._available = True
                self._status_message = f"Awiros OCR ready (device={device})."
                logger.info(self._status_message)
            except Exception as exc:
                self._available = False
                self._status_message = f"Awiros OCR failed to initialise: {exc}"
                logger.error(self._status_message)

    @property
    def is_available(self) -> bool:
        self._inference_executor.submit(self._ensure_reader).result()
        return self._available

    @property
    def status_message(self) -> str:
        return self._status_message

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        _, h, w = IMAGE_SHAPE
        ih, iw = crop.shape[:2]
        if ih <= 0 or iw <= 0:
            return np.zeros((h, w, 3), dtype=np.uint8)
        new_w = min(int(iw * (h / ih)), w)
        resized = cv2.resize(crop, (max(1, new_w), h), interpolation=cv2.INTER_CUBIC)
        if new_w < w:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            canvas[:, :new_w] = resized
            resized = canvas
        img = resized.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        return img.transpose((2, 0, 1))

    def read_plate(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        return self._inference_executor.submit(self._read_plate, crop).result()

    def _read_plate(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        self._ensure_reader()
        if not self._available or crop is None or crop.size == 0:
            return None, 0.0
        try:
            tensor = self._paddle.to_tensor(np.expand_dims(self._preprocess(crop), axis=0))
            with self._paddle.no_grad():
                preds = self._model(tensor)
            if isinstance(preds, dict):
                pred_tensor = preds.get("ctc", next(iter(preds.values())))
            elif isinstance(preds, (list, tuple)):
                pred_tensor = preds[0]
            else:
                pred_tensor = preds
            post_result = self._post_process(pred_tensor.numpy())
            if not isinstance(post_result, (list, tuple)) or not post_result:
                return None, 0.0
            text, confidence = post_result[0]
            confidence = float(confidence)
            cleaned = _clean_plate_text(str(text))
            if not cleaned or confidence < self.min_confidence:
                return None, confidence
            return cleaned, confidence
        except Exception as exc:
            logger.exception("Awiros OCR read failed: %s", exc)
            self._status_message = f"Awiros OCR read failed: {exc}"
            return None, 0.0

    def read_plate_multi(self, crops: List[np.ndarray]) -> Tuple[Optional[str], float]:
        best_text, best_conf = None, 0.0
        for crop in crops:
            text, conf = self.read_plate(crop)
            if text and conf > best_conf:
                best_text, best_conf = text, conf
        return best_text, best_conf
