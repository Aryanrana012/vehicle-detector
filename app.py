"""
app.py – Vehicle Intelligence Flask application.

Architecture notes (single-user local demo)
-------------------------------------------
* Processing runs in a daemon Thread per job so that web requests are not
  blocked.  For multi-user production deployment this should be replaced with
  Celery + Redis (or another distributed task queue) because:
    - A single Python process cannot saturate a multi-core GPU with multiple
      threads (GIL).
    - Shared in-memory job state is lost on process restart.
    - Simultaneous uploads and long-running jobs will compete for RAM.
* Job state is held in a module-level dict (JOBS) for simplicity.  A
  lightweight database such as SQLite (via SQLAlchemy) would be the correct
  production choice.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import pandas as pd
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.utils import secure_filename

# Load .env before importing config
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    pass

import config
from detection.calibration import Calibration, CalibMethod, HomographyCalibration, TwoGateCalibration
from detection.plate_detector import PlateDetector
from detection.plate_ocr import PlateOCR
from detection.vehicle_detector import VehicleDetector
from detection.video_processor import VideoProcessor

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"]       = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

# ---------------------------------------------------------------------------
# Global shared objects (loaded once)
# ---------------------------------------------------------------------------
_vehicle_detector: Optional[VehicleDetector] = None
_plate_detector:   Optional[PlateDetector]   = None
_ocr:              Optional[PlateOCR]         = None
_model_load_error: Optional[str]              = None


def _load_shared_models() -> None:
    global _vehicle_detector, _plate_detector, _ocr, _model_load_error
    try:
        logger.info("Loading vehicle detector …")
        _vehicle_detector = VehicleDetector(
            model_path=config.VEHICLE_MODEL_PATH,
            vehicle_class_ids=config.VEHICLE_CLASS_IDS,
            vehicle_class_names=config.VEHICLE_CLASS_NAMES,
            confidence=config.DETECTION_CONFIDENCE,
            iou=config.DETECTION_IOU,
        )
    except Exception as exc:
        _model_load_error = str(exc)
        logger.error("Vehicle detector failed to load: %s", exc)

    # Plate detector – graceful if missing
    _plate_detector = PlateDetector(
        model_path=config.PLATE_MODEL_PATH,
        confidence=config.PLATE_CONFIDENCE,
    )

    # OCR – lazy init
    _ocr = PlateOCR(
        languages=config.OCR_LANGUAGES,
        gpu=config.OCR_GPU,
        min_confidence=config.OCR_MIN_CONFIDENCE,
        weights_path=config.OCR_WEIGHTS_PATH,
        dict_path=config.OCR_DICT_PATH,
        paddleocr_dir=config.PADDLEOCR_DIR,
    )


# Load models in a background thread so the app starts immediately
threading.Thread(target=_load_shared_models, daemon=True, name="model-loader").start()

# ---------------------------------------------------------------------------
# In-memory job store
# ---------------------------------------------------------------------------
JOBS: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _new_job(job_id: str, filename: str, upload_path: str) -> Dict:
    return {
        "job_id":        job_id,
        "filename":      filename,
        "upload_path":   upload_path,
        "status":        "uploaded",   # uploaded | processing | done | error
        "progress":      0,
        "message":       "Waiting to start processing.",
        "error":         None,
        "calibration":   None,
        "camera_type":   "unknown",
        "output_path":   None,
        "report_path":   None,
        "results":       None,
        "plate_crops":   [],
        "created_at":    time.time(),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_EXTENSIONS or ext in config.ALLOWED_IMAGE_EXTENSIONS


def _media_type(filename: str) -> str:
    ext = filename.rsplit(".", 1)[1].lower() if "." in filename else ""
    return "image" if ext in config.ALLOWED_IMAGE_EXTENSIONS else "video"


def _public_results(job: Dict) -> Dict:
    """Return result data with plate crop URLs instead of internal image arrays."""
    results = job.get("results") or {}
    public = {key: value for key, value in results.items() if key != "plate_crops"}
    for collection in ("vehicles", "standalone_plates"):
        records = []
        for record in public.get(collection, []):
            item = dict(record)
            crop_index = item.get("plate_crop_index")
            if isinstance(crop_index, int):
                item["plate_crop_url"] = url_for(
                    "api_plate_crop",
                    job_id=job["job_id"],
                    crop_index=crop_index,
                )
            records.append(item)
        if collection in public:
            public[collection] = records
    return public


def _media_metadata(path: str, media_type: str) -> Dict:
    if media_type == "image":
        image = cv2.imread(path)
        if image is None:
            return {}
        height, width = image.shape[:2]
        return {"fps": None, "width": width, "height": height,
                "frame_count": 1, "duration_s": 0.0}
    return _video_metadata(path)


def _video_metadata(path: str) -> Dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {}
    fps        = cap.get(cv2.CAP_PROP_FPS)
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration   = frame_count / fps if fps > 0 else 0
    cap.release()
    return {
        "fps":        round(fps, 2),
        "width":      width,
        "height":     height,
        "frame_count": frame_count,
        "duration_s": round(duration, 2),
    }


def _generate_csv(job: Dict) -> str:
    """Write a CSV report for the job and return the file path."""
    results = job.get("results") or {}
    vehicles = results.get("vehicles", [])
    rows = []
    for v in vehicles:
        rows.append({
            "job_id":            job["job_id"],
            "video_name":        job["filename"],
            "track_id":          v["track_id"],
            "vehicle_class":     v["class_name"],
            "first_seen_s":      v.get("first_seen", ""),
            "last_seen_s":       v.get("last_seen", ""),
            "plate_text":        v.get("plate_text") or "N/A",
            "ocr_confidence":    v.get("plate_confidence", ""),
            "speed_kmh":         v["speed_kmh"] if v["speed_available"] else "N/A",
            "speed_method":      v.get("speed_method", "none"),
            "calibration_valid": v.get("calibration_valid", False),
            "speed_available":   v["speed_available"],
            "warnings":          "" if v["speed_available"] else "Speed unavailable — see calibration status",
        })
    for plate in results.get("standalone_plates", []):
        rows.append({
            "job_id":            job["job_id"],
            "video_name":        job["filename"],
            "track_id":          "N/A",
            "vehicle_class":     "Not detected",
            "first_seen_s":      "",
            "last_seen_s":       "",
            "plate_text":        plate["plate_text"],
            "ocr_confidence":    plate.get("plate_confidence", ""),
            "speed_kmh":         "N/A",
            "speed_method":      "none",
            "calibration_valid": False,
            "speed_available":   False,
            "warnings":          "Plate read without an associated vehicle detection",
        })
    df = pd.DataFrame(rows)
    report_path = config.REPORTS_FOLDER / f"{job['job_id']}_report.csv"
    df.to_csv(report_path, index=False)
    return str(report_path)


def _run_processing(job_id: str) -> None:
    """Background thread: run the video processing pipeline."""
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return

    def progress(pct: int, msg: str) -> None:
        with _jobs_lock:
            JOBS[job_id]["progress"] = pct
            JOBS[job_id]["message"]  = msg

    try:
        with _jobs_lock:
            JOBS[job_id]["status"]  = "processing"
            JOBS[job_id]["message"] = "Initialising pipeline …"

        if _vehicle_detector is None:
            raise RuntimeError(
                "Vehicle detector is not ready. "
                + (_model_load_error or "Check logs for details.")
            )

        calib_data  = job.get("calibration") or {}
        camera_type = job.get("camera_type", "unknown")

        calibration = Calibration.from_dict(calib_data) if calib_data else Calibration()

        output_name = f"{job_id}_output{config.OUTPUT_EXTENSION}"
        output_path = config.OUTPUT_FOLDER / output_name

        processor = VideoProcessor(
            vehicle_detector=_vehicle_detector,
            plate_detector=_plate_detector,
            ocr=_ocr,
            calibration=calibration,
            camera_type=camera_type,
            frame_skip=config.FRAME_SKIP,
            smoothing_window=config.SPEED_SMOOTHING_WINDOW,
            min_track_frames=config.MIN_TRACK_FRAMES_SPEED,
            progress_callback=progress,
        )

        if job.get("media_type") == "image":
            image_output = config.OUTPUT_FOLDER / f"{job_id}_output.jpg"
            results = processor.process_image(
                input_path=job["upload_path"],
                output_path=image_output,
                progress_callback=progress,
            )
            output_path = image_output
        else:
            results = processor.process(
                input_path=job["upload_path"],
                output_path=output_path,
                output_codec=config.OUTPUT_CODEC,
            )

        plate_crops = processor.plate_crops
        actual_output_path = results.get("output_path", str(output_path))
        with _jobs_lock:
            JOBS[job_id]["results"]     = results
            JOBS[job_id]["output_path"] = actual_output_path
            JOBS[job_id]["plate_crops"] = plate_crops

        # CSV report
        report_path = _generate_csv(JOBS[job_id])
        with _jobs_lock:
            JOBS[job_id]["report_path"] = report_path
            JOBS[job_id]["status"]      = "done"
            JOBS[job_id]["progress"]    = 100
            JOBS[job_id]["message"]     = "Processing complete."

    except Exception as exc:
        logger.exception("Processing failed for job %s", job_id)
        with _jobs_lock:
            JOBS[job_id]["status"]  = "error"
            JOBS[job_id]["error"]   = str(exc)
            JOBS[job_id]["message"] = f"Error: {exc}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Overall application status: model availability."""
    return jsonify({
        "vehicle_detector": _vehicle_detector is not None and _vehicle_detector.is_loaded,
        "plate_detector":   _plate_detector.status if _plate_detector else "not_initialised",
        "plate_available":  _plate_detector is not None and _plate_detector.is_available,
        "ocr_available":    _ocr is not None and _ocr.is_available,
        "model_load_error": _model_load_error,
    })


@app.route("/api/jobs")
def api_jobs():
    """Return safe summaries for the jobs held by this application process."""
    with _jobs_lock:
        jobs = sorted(
            JOBS.values(),
            key=lambda job: job.get("created_at", 0),
            reverse=True,
        )

    summaries = []
    for job in jobs:
        results = job.get("results") or {}
        output_path = job.get("output_path")
        report_path = job.get("report_path")
        summaries.append({
            "job_id": job["job_id"],
            "filename": job["filename"],
            "status": job["status"],
            "progress": job.get("progress", 0),
            "message": job.get("message", ""),
            "created_at": job.get("created_at"),
            "media_type": job.get("media_type", "video"),
            "camera_type": job.get("camera_type", "unknown"),
            "calibration": job.get("calibration"),
            "total_vehicles": results.get("total_vehicles"),
            "vehicles": _public_results(job).get("vehicles", []),
            "standalone_plates": _public_results(job).get("standalone_plates", []),
            "plate_status": results.get("plate_status"),
            "ocr_status": results.get("ocr_status"),
            "calib_status": results.get("calib_status"),
            "has_output": bool(output_path and Path(output_path).is_file()),
            "has_report": bool(report_path and Path(report_path).is_file()),
        })

    return jsonify({"jobs": summaries})


# ------------------------------------------------------------------
# Upload
# ------------------------------------------------------------------

@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("file") or request.files.get("video")
    if f is None:
        return jsonify({"error": "No video or image file in request."}), 400

    if f.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    if not _allowed_file(f.filename):
        exts = ", ".join(sorted(config.ALLOWED_EXTENSIONS | config.ALLOWED_IMAGE_EXTENSIONS))
        return jsonify({"error": f"Unsupported format. Allowed: {exts}"}), 400

    job_id   = str(uuid.uuid4())
    filename = secure_filename(f.filename)
    save_name = f"{job_id}_{filename}"
    save_path = config.UPLOAD_FOLDER / save_name
    f.save(str(save_path))

    media_type = _media_type(filename)
    meta = _media_metadata(str(save_path), media_type)
    if not meta:
        save_path.unlink(missing_ok=True)
        return jsonify({"error": "Uploaded file is not a valid video or image."}), 400

    job = _new_job(job_id, filename, str(save_path))
    job["media_type"] = media_type
    job["metadata"] = meta
    with _jobs_lock:
        JOBS[job_id] = job

    logger.info("Job %s created for '%s'.", job_id, filename)
    return jsonify({"job_id": job_id, "filename": filename, "metadata": meta}), 201


# ------------------------------------------------------------------
# Job status
# ------------------------------------------------------------------

@app.route("/api/jobs/<job_id>")
def api_job_status(job_id: str):
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404

    safe = {k: v for k, v in job.items() if k not in ("upload_path", "plate_crops")}
    return jsonify(safe)


# ------------------------------------------------------------------
# Calibration
# ------------------------------------------------------------------

@app.route("/api/jobs/<job_id>/calibrate", methods=["POST"])
def api_calibrate(job_id: str):
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404

    data = request.get_json(force=True, silent=True) or {}
    method = data.get("method", "none")

    if method == "homography":
        pts  = data.get("image_points", [])
        rw   = float(data.get("real_width_m", 0))
        rl   = float(data.get("real_length_m", 0))

        if len(pts) != 4:
            return jsonify({"error": "Exactly 4 image_points required."}), 400
        if rw <= 0 or rl <= 0:
            return jsonify({"error": "real_width_m and real_length_m must be positive."}), 400

        hc = HomographyCalibration(
            image_points=[(p[0], p[1]) for p in pts],
            real_width_m=rw,
            real_length_m=rl,
        )
        ok = hc.compute()
        if not ok:
            return jsonify({"error": hc.error_message}), 400

        calib_dict = {
            "method":        "homography",
            "image_points":  hc.image_points,
            "real_width_m":  hc.real_width_m,
            "real_length_m": hc.real_length_m,
        }

    elif method == "two_gate":
        ga = float(data.get("gate_a_y", 0))
        gb = float(data.get("gate_b_y", 0))
        sep = float(data.get("separation_m", 0))

        tg = TwoGateCalibration(gate_a_y=ga, gate_b_y=gb, separation_m=sep)
        ok = tg.validate()
        if not ok:
            return jsonify({"error": tg.error_message}), 400

        calib_dict = {
            "method":       "two_gate",
            "gate_a_y":     ga,
            "gate_b_y":     gb,
            "separation_m": sep,
        }

    else:
        calib_dict = {"method": "none"}

    with _jobs_lock:
        JOBS[job_id]["calibration"] = calib_dict

    return jsonify({"ok": True, "calibration": calib_dict})


# ------------------------------------------------------------------
# Processing
# ------------------------------------------------------------------

@app.route("/api/jobs/<job_id>/process", methods=["POST"])
def api_process(job_id: str):
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404

    if job["status"] in ("processing", "done"):
        return jsonify({"error": f"Job is already in state '{job['status']}'."}), 409

    data = request.get_json(force=True, silent=True) or {}
    camera_type = data.get("camera_type", job.get("camera_type", "unknown"))
    with _jobs_lock:
        JOBS[job_id]["camera_type"] = camera_type
        JOBS[job_id]["status"]      = "queued"

    t = threading.Thread(
        target=_run_processing,
        args=(job_id,),
        daemon=True,
        name=f"proc-{job_id[:8]}",
    )
    t.start()

    return jsonify({"ok": True, "message": "Processing started."})


# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------

@app.route("/api/jobs/<job_id>/results")
def api_results(job_id: str):
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404

    if job["status"] != "done":
        return jsonify({"error": f"Job status is '{job['status']}', not 'done'."}), 400

    output_path = job.get("output_path")
    output_exists = output_path is not None and Path(output_path).exists()
    return jsonify({
        "job_id":   job_id,
        "results":  _public_results(job),
        "media_type": job.get("media_type", "video"),
        "has_output": output_exists,
        "has_video": output_exists and job.get("media_type", "video") == "video",
        "has_image": output_exists and job.get("media_type") == "image",
        "has_report": job.get("report_path") is not None and Path(job["report_path"]).exists(),
    })


@app.route("/api/jobs/<job_id>/plate-crops/<int:crop_index>")
def api_plate_crop(job_id: str, crop_index: int):
    with _jobs_lock:
        job = JOBS.get(job_id)
        crop = (
            job.get("plate_crops", [])[crop_index]
            if job is not None and 0 <= crop_index < len(job.get("plate_crops", []))
            else None
        )
    if job is None:
        return jsonify({"error": "Job not found."}), 404
    if crop is None or crop.size == 0:
        return jsonify({"error": "Plate crop not available."}), 404

    height, width = crop.shape[:2]
    if width > 640:
        scale = 640 / width
        crop = cv2.resize(crop, (640, max(1, int(height * scale))))
    encoded, buffer = cv2.imencode(
        ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82]
    )
    if not encoded:
        logger.error("Could not encode plate crop %d for job %s.", crop_index, job_id)
        return jsonify({"error": "Plate crop encoding failed."}), 500
    return send_file(io.BytesIO(buffer.tobytes()), mimetype="image/jpeg")


# ------------------------------------------------------------------
# Frame extraction for calibration preview
# ------------------------------------------------------------------

@app.route("/api/jobs/<job_id>/frame")
def api_frame(job_id: str):
    """Return the first (or specified) frame of the uploaded video as JPEG."""
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404

    frame_idx = int(request.args.get("idx", 0))
    if job.get("media_type") == "image":
        frame = cv2.imread(job["upload_path"])
        if frame is None:
            return jsonify({"error": "Cannot read uploaded image."}), 500
        h, w = frame.shape[:2]
        if w > 960:
            scale = 960 / w
            frame = cv2.resize(frame, (960, int(h * scale)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return jsonify({"error": "Frame encoding failed."}), 500
        return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg", as_attachment=False)

    cap = cv2.VideoCapture(job["upload_path"])
    if not cap.isOpened():
        return jsonify({"error": "Cannot open video."}), 500

    if frame_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    ret, frame = cap.read()
    cap.release()
    if not ret:
        return jsonify({"error": "Cannot read frame."}), 500

    # Downscale for preview (max 960 wide)
    h, w = frame.shape[:2]
    if w > 960:
        scale  = 960 / w
        frame  = cv2.resize(frame, (960, int(h * scale)))

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return jsonify({"error": "Frame encoding failed."}), 500

    return send_file(
        io.BytesIO(buf.tobytes()),
        mimetype="image/jpeg",
        as_attachment=False,
    )


# ------------------------------------------------------------------
# Downloads
# ------------------------------------------------------------------

@app.route("/api/jobs/<job_id>/download/image")
def api_download_image(job_id: str):
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404
    path = job.get("output_path")
    if not path or not Path(path).exists():
        return jsonify({"error": "Output image not available."}), 404
    return send_file(path, as_attachment=True,
                     download_name=f"vehicle_intelligence_{job_id[:8]}.jpg")


@app.route("/api/jobs/<job_id>/download/video")
def api_download_video(job_id: str):
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404

    path = job.get("output_path")
    if not path or not Path(path).exists():
        return jsonify({"error": "Output video not available."}), 404

    return send_file(
        path,
        as_attachment=True,
        download_name=f"vehicle_intelligence_{job_id[:8]}.mp4",
    )


@app.route("/api/jobs/<job_id>/download/report")
def api_download_report(job_id: str):
    with _jobs_lock:
        job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404

    path = job.get("report_path")
    if not path or not Path(path).exists():
        return jsonify({"error": "Report not available."}), 404

    return send_file(
        path,
        as_attachment=True,
        download_name=f"vehicle_report_{job_id[:8]}.csv",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
