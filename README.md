# Vehicle Intelligence

AI-powered web application for vehicle detection, number-plate recognition, and speed estimation from traffic videos.

---
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/82924340-2e55-4e4e-bdd1-7740bd137c5c" />
<img width="1920" height="891" alt="image" src="https://github.com/user-attachments/assets/dfe3c8e7-c46b-47bb-9666-e40c2ea432cb" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/3c1f1a70-a59d-4383-a1b0-6a88a2c3dd1e" />

## Project Overview

Vehicle Intelligence processes raw traffic footage and produces:

- Detected and tracked vehicles (car, motorcycle, bus, truck) with unique IDs
- Number plate text via OCR (when a trained plate-detection model is available)
- Speed estimates in km/h (when valid calibration is provided)
- Annotated output video
- Downloadable CSV report

### Architecture

```
app.py                  Flask web application and API routes
config.py               Centralised configuration (env-variable driven)
detection/
  vehicle_detector.py   YOLO vehicle detector wrapper
  vehicle_tracker.py    Per-vehicle state management
  plate_detector.py     Custom YOLO plate detector (separate model)
  plate_ocr.py          Official Awiros PaddleOCR PP-OCRv5 integration
  speed_estimator.py    Homography and two-gate speed estimation
  calibration.py        Calibration data models and perspective transform
  video_processor.py    Frame-by-frame pipeline orchestrator
templates/index.html    Single-page dashboard
static/css/style.css    Dark-themed UI
static/js/script.js     Vanilla JS frontend logic
training/               Custom plate model training workflow
tests/                  Pytest test suite
models/                 Model weight directory (weights not committed)
uploads/ outputs/ reports/  Runtime directories (not committed)
```

---

## Prerequisites

| Requirement | Version |
|-------------|---------|
| Python      | 3.10 or later |
| pip         | latest |
| Git         | any |
| CUDA (optional) | 11.8+ for GPU inference |

---

## Windows PowerShell Setup

```powershell
# 1. Clone the repository
git clone https://github.com/your-org/vehicle-intelligence.git
Set-Location vehicle-intelligence

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Copy and edit the environment file (optional)
Copy-Item .env.example .env
# Edit .env if you want to change ports, paths, or thresholds
```

---

## Model Weight Setup

### Vehicle detector (auto-downloaded)
`yolo11n.pt` is downloaded automatically from the Ultralytics hub on first run
if it is not present in `models/`. An internet connection is required.

To pre-download manually:
```powershell
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

### Supplied Indian number-plate models

- `models/best.pt` is the supplied custom YOLO11m plate detector.
- `models/ocr_num.safetensors` is the supplied Awiros PP-OCRv5 recognition checkpoint.
- `models/en_dict.txt` is the restored official character dictionary.

The project also requires the official PaddleOCR source tree and a compatible
PaddlePaddle build. The OCR runtime dependencies are included in
`requirements.txt`:

```powershell
git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git
pip install -r requirements.txt
```

Set `PADDLEOCR_DIR=PaddleOCR` in `.env` if it is outside the project default.

The CPU runtime was verified with Python 3.13 and PaddlePaddle 3.3.1. It will
use CPU inference unless a CUDA-enabled PaddlePaddle build is installed for
your hardware.

---

## Running the Application

```powershell
# With virtual environment active:
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## Using the Application

### 1. Upload a video
Drag and drop a video file or click **Browse File**.
Supported formats: MP4, AVI, MOV, MKV, WMV, WebM (up to 500 MB).

### 2. Select camera type
- **Fixed camera** — enables speed calibration.
- **Moving camera** — disables speed estimation; detection still runs.
- **Unknown** — detection runs; speed is marked unavailable.

### 3. Calibrate speed (fixed camera only)

**Homography (recommended):**
1. Click 4 corners of a real rectangular road region on the frame preview,
   going clockwise from top-left.
2. Enter the real-world width and length of that rectangle in metres.
3. Click **Apply Calibration**.

**Two-gate:**
1. Enter the pixel Y-coordinates of two horizontal gate lines visible in the video.
2. Enter the known real-world separation in metres.
3. Click **Apply Gate Calibration**.

> ⚠ Speed estimation is only as accurate as your calibration inputs. Always
> verify against known reference measurements before trusting reported values.

### 4. Start processing
Click **Start Processing**. Progress is shown in real time.

### 5. View results
- Summary statistics (vehicles detected, average/max speed).
- Per-vehicle table (class, plate, speed, calibration status).
- Annotated video preview and download.
- CSV report download.

---

## Speed Estimation — Limitations

| Scenario | Speed available? |
|----------|-----------------|
| Fixed camera + homography calibration | ✓ Yes (metric road plane required) |
| Fixed camera + two-gate calibration | ✓ Yes (single-lane; perspective caveats apply) |
| Moving / dashcam footage | ✗ No — camera motion compensation does not provide metric scale |
| No calibration provided | ✗ No — marked as unavailable in output |
| Fewer than 10 tracked frames | ✗ Not reported — insufficient history |

---

## Training the Plate Detector

See **[training/README.md](training/README.md)** for full instructions.

**Quick summary (Google Colab):**

```python
!pip install ultralytics pyyaml
!python training/train_plate_detector.py \
    --data training/plate_dataset.yaml \
    --model yolo11n.pt \
    --epochs 100 \
    --imgsz 640 \
    --batch 32
# Then download runs/plate_training/plate_detector/weights/best.pt
```

Copy the checkpoint to `models/plate_detector.pt` and restart the application.

---

## Running Tests

```powershell
# From the project root with virtual environment active:
pytest tests/ -v
```

Tests that require PyTorch (tracker tests) are automatically skipped if torch
is not installed. No GPU, model downloads, or real video files are needed.

What the tests cover:
- Homography and two-gate calibration (valid, invalid, edge cases)
- Speed calculation and plausibility filtering
- Vehicle tracker state management
- Flask API upload validation
- Calibration endpoint validation
- CSV generation with unavailable speed / plate
- PlateDetector graceful degradation when checkpoint is missing

What tests do **not** cover (requires real hardware/data):
- GPU inference accuracy
- Full video processing pipeline on real footage
- Browser video playback
- Awiros OCR accuracy on real plate images

---

## Known Limitations

1. **Background threading** — processing runs in a Python daemon thread.
   For production multi-user deployment, replace with Celery + Redis.

2. **In-memory job store** — jobs are lost on server restart. Use SQLite or
   a proper database for persistence.

3. **Plate model** — must be trained separately. No pre-trained plate model is
   bundled (licensing and dataset availability vary by region).

4. **Speed accuracy** — depends entirely on calibration quality. A poorly
   selected 4-point region or incorrect real-world dimensions will produce
   inaccurate speeds with no automatic correction.

5. **Dashcam / moving camera** — absolute speed estimation is not supported.
   Camera-motion compensation is not implemented.

6. **Codec compatibility** — `mp4v` is used by default. Some browsers may not
   support in-browser playback; use the download button in that case.

   7. **Awiros OCR runtime** — PaddlePaddle and the official PaddleOCR source tree
   must be installed. OCR is disabled until both dependencies and model assets are available.

---

## Dataset Preparation

- Annotate plate images in YOLO format (one `.txt` per image).
- Use LabelImg, Roboflow, or CVAT for labelling.
- Split into `train/` and `val/` directories.
- Public datasets: Roboflow Universe, CCPD (Chinese), UFPR-ALPR (Brazilian).
- Review each dataset's license before redistribution.

---

## Licensing Notice

> Ultralytics YOLO is licensed under the **GNU AGPL-3.0** for open-source,
> research, and personal use. If you intend to use this project in a
> **commercial product or service**, you must obtain an
> [Ultralytics Enterprise License](https://ultralytics.com/license).
> This also applies to any fine-tuned models derived from Ultralytics weights.
> Review `ultralytics/LICENSE` and consult a legal advisor as appropriate.
