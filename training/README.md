# Training — Custom Number-Plate Detector

## Overview

The vehicle detection model (YOLO pre-trained on COCO) does not detect number plates.
A separate model must be trained or downloaded for plate detection.

---

## Option A — Google Colab (recommended for GPU training)

1. Open Google Colab: https://colab.research.google.com
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU).
3. Upload your dataset, then run:

```python
# Install dependencies
!pip install ultralytics pyyaml

# Clone your repo (or upload files manually)
!git clone https://github.com/your-org/vehicle-intelligence.git
%cd vehicle-intelligence

# Upload plate_dataset.yaml with correct paths
# Then train:
!python training/train_plate_detector.py \
    --data training/plate_dataset.yaml \
    --model yolo11n.pt \
    --epochs 100 \
    --imgsz 640 \
    --batch 32

# Download the best checkpoint
from google.colab import files
files.download('runs/plate_training/plate_detector/weights/best.pt')
```

4. Copy `best.pt` to `models/plate_detector.pt` in your local project.

---

## Option B — Local GPU training

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install training extras
pip install ultralytics pyyaml

# Edit training/plate_dataset.yaml with your dataset path, then:
python training/train_plate_detector.py `
    --data training/plate_dataset.yaml `
    --model yolo11n.pt `
    --epochs 50 `
    --device 0   # GPU index, or 'cpu'

# Copy checkpoint
copy runs\plate_training\plate_detector\weights\best.pt models\plate_detector.pt
```

---

## Dataset Preparation

### Format
Ultralytics YOLO detection format:
- One `.txt` file per image (same stem name).
- Each line: `<class_id> <cx> <cy> <width> <height>` (normalised 0–1).
- For plate detection: class_id is always `0`.

### Structure
```
dataset/
  images/train/    ← JPEG/PNG images
  images/val/
  labels/train/    ← .txt annotation files
  labels/val/
```

### Public datasets (check licenses before use)
- **Roboflow Universe**: search "license plate detection" — many free datasets in YOLO format.
- **UFPR-ALPR**: Brazilian plates dataset (research use).
- **CCPD**: Chinese plates (research use).
- Custom-labelled footage with LabelImg or Roboflow.

---

## Expected Performance

On a well-curated dataset of 2000+ images:
- mAP50 > 0.90 is achievable with yolo11n.
- Larger models (yolo11s, yolo11m) will improve recall on small/blurry plates.

**Do not report invented accuracy figures.** Always evaluate on a held-out test set.

---

## Licensing

- Ultralytics YOLO is licensed under **AGPL-3.0** for open-source use.
- Commercial deployment requires an **Ultralytics Enterprise** licence.
- Review dataset licences individually before redistribution.
