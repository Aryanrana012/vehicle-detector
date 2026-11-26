"""
config.py – Central configuration for Vehicle Intelligence.

All paths, thresholds, and toggles are sourced from environment variables
(with sensible defaults) so that nothing in the code must be edited by hand.
Load a .env file via python-dotenv before importing this module, or set the
variables in the shell.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Base paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER   = BASE_DIR / os.getenv("UPLOAD_FOLDER",  "uploads")
OUTPUT_FOLDER   = BASE_DIR / os.getenv("OUTPUT_FOLDER",  "outputs")
REPORTS_FOLDER  = BASE_DIR / os.getenv("REPORTS_FOLDER", "reports")
MODELS_FOLDER   = BASE_DIR / os.getenv("MODELS_FOLDER",  "models")

# Create directories if they don't exist
for _dir in (UPLOAD_FOLDER, OUTPUT_FOLDER, REPORTS_FOLDER, MODELS_FOLDER):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# File upload settings
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "wmv", "flv", "webm", "m4v"}
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"}
MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "500")) * 1024 * 1024  # bytes

# ---------------------------------------------------------------------------
# AI model paths
# ---------------------------------------------------------------------------
# Vehicle detector: YOLO model (yolo11n or yolo8n from Ultralytics hub)
VEHICLE_MODEL_NAME = os.getenv("VEHICLE_MODEL_NAME", "yolo11n.pt")
VEHICLE_MODEL_PATH = os.getenv(
    "VEHICLE_MODEL_PATH",
    str(MODELS_FOLDER / VEHICLE_MODEL_NAME),
)

# Custom Indian number-plate detector supplied with this project.
PLATE_MODEL_PATH = os.getenv(
    "PLATE_MODEL_PATH",
    str(MODELS_FOLDER / "best.pt"),
)

# Official Awiros ANPR OCR assets.
OCR_WEIGHTS_PATH = os.getenv(
    "OCR_WEIGHTS_PATH",
    str(MODELS_FOLDER / "ocr_num.safetensors"),
)
OCR_DICT_PATH = os.getenv(
    "OCR_DICT_PATH",
    str(MODELS_FOLDER / "en_dict.txt"),
)
PADDLEOCR_DIR = os.getenv("PADDLEOCR_DIR", str(BASE_DIR / "PaddleOCR"))

# ---------------------------------------------------------------------------
# YOLO detection settings
# ---------------------------------------------------------------------------
# COCO class IDs for the vehicle classes we care about:
#   2 = car, 3 = motorcycle, 5 = bus, 7 = truck
VEHICLE_CLASS_IDS = [int(x) for x in os.getenv("VEHICLE_CLASS_IDS", "2,3,5,7").split(",")]
VEHICLE_CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

DETECTION_CONFIDENCE = float(os.getenv("DETECTION_CONFIDENCE", "0.35"))
DETECTION_IOU        = float(os.getenv("DETECTION_IOU",        "0.50"))
PLATE_CONFIDENCE     = float(os.getenv("PLATE_CONFIDENCE",     "0.30"))

# ---------------------------------------------------------------------------
# Tracking settings
# ---------------------------------------------------------------------------
# Supported trackers: "bytetrack", "botsort"
TRACKER_TYPE = os.getenv("TRACKER_TYPE", "bytetrack")

# ---------------------------------------------------------------------------
# OCR settings
# ---------------------------------------------------------------------------
OCR_LANGUAGES        = os.getenv("OCR_LANGUAGES", "en").split(",")
OCR_GPU              = os.getenv("OCR_GPU", "auto")   # "auto" | "true" | "false"
OCR_MIN_CONFIDENCE   = float(os.getenv("OCR_MIN_CONFIDENCE", "0.40"))
OCR_COMBINE_FRAMES   = int(os.getenv("OCR_COMBINE_FRAMES",  "5"))    # best-of-N across frames

# ---------------------------------------------------------------------------
# Video processing settings
# ---------------------------------------------------------------------------
FRAME_SKIP         = int(os.getenv("FRAME_SKIP", "1"))         # process every Nth frame
OUTPUT_CODEC       = os.getenv("OUTPUT_CODEC", "mp4v")         # fourcc codec
OUTPUT_EXTENSION   = os.getenv("OUTPUT_EXTENSION", ".mp4")
MAX_PROCESSING_FPS = int(os.getenv("MAX_PROCESSING_FPS", "30"))

# ---------------------------------------------------------------------------
# Speed estimation settings
# ---------------------------------------------------------------------------
SPEED_SMOOTHING_WINDOW = int(os.getenv("SPEED_SMOOTHING_WINDOW", "7"))  # frames
MIN_TRACK_FRAMES_SPEED = int(os.getenv("MIN_TRACK_FRAMES_SPEED", "10")) # min frames before speed reported

# ---------------------------------------------------------------------------
# Flask settings
# ---------------------------------------------------------------------------
SECRET_KEY       = os.getenv("SECRET_KEY", "change-me-in-production")
DEBUG            = os.getenv("FLASK_DEBUG", "true").lower() == "true"
HOST             = os.getenv("FLASK_HOST", "127.0.0.1")
PORT             = int(os.getenv("FLASK_PORT", "5000"))
