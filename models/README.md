  # Disclaimer 🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧
Model best.pt and ocr_num.safetensors were failed to upload in github due to size issues i will add them in the releases download them and add in the models and don,t change the name 
# 🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧🚧





# Models directory

Place pre-trained or fine-tuned model weights here.

## Required files

| File | Purpose | Status |
|------|---------|--------|
| `best.pt` | Supplied custom Indian number-plate detector (YOLO11m) | Included |
| `ocr_num.safetensors` | Supplied Awiros ANPR OCR (PP-OCRv5) weights | Included |
| `en_dict.txt` | Official Awiros character dictionary | Restored from the official model release |

## Optional / auto-downloaded

| File | Purpose |
|------|---------|
| `yolo11n.pt` | Vehicle detector (YOLO11 nano). Downloaded automatically by Ultralytics on first run if not present. |

## Notes

- **Do not commit large `.pt` files to Git.** They are listed in `.gitignore`.
- The vehicle detector (`yolo11n.pt`) will be downloaded automatically from the
  Ultralytics hub on first run if not present locally.
- The plate detector (`best.pt`) is supplied with this project. Set
  `PLATE_MODEL_PATH` only if using a replacement checkpoint.
- Ultralytics YOLO is licensed under AGPL-3.0 for open-source use. A commercial
  licence is required for commercial deployment. See https://ultralytics.com/license.
