"""
training/train_plate_detector.py

Fine-tune a YOLO model on a custom number-plate detection dataset.

Usage (local or Google Colab)
------------------------------
  python train_plate_detector.py \
      --data plate_dataset.yaml \
      --model yolo11n.pt \
      --epochs 50 \
      --imgsz 640 \
      --batch 16 \
      --output-dir ./runs/plate_training

After training, copy the best checkpoint to the application's model directory:
  cp runs/plate_training/weights/best.pt ../models/plate_detector.pt

Google Colab quick-start
------------------------
  !git clone <your-repo>
  %cd vehicle-intelligence
  !pip install ultralytics
  !python training/train_plate_detector.py --data training/plate_dataset.yaml --epochs 50

See training/README.md for dataset preparation instructions.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune a YOLO model for number-plate detection."
    )
    p.add_argument("--data",       required=True, help="Path to the dataset YAML file.")
    p.add_argument("--model",      default="yolo11n.pt",
                   help="Pretrained YOLO model name or path (default: yolo11n.pt).")
    p.add_argument("--epochs",     type=int, default=50,  help="Training epochs.")
    p.add_argument("--imgsz",      type=int, default=640, help="Input image size.")
    p.add_argument("--batch",      type=int, default=16,  help="Batch size.")
    p.add_argument("--patience",   type=int, default=10,
                   help="Early-stopping patience (epochs without improvement).")
    p.add_argument("--output-dir", default="runs/plate_training",
                   help="Directory to save training artefacts.")
    p.add_argument("--device",     default="",
                   help="Device: '' for auto, '0' for GPU 0, 'cpu' for CPU.")
    return p.parse_args()


def validate_dataset(data_yaml: Path) -> None:
    """Basic sanity checks on the dataset YAML before training."""
    import yaml  # pyyaml

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    nc = cfg.get("nc")
    names = cfg.get("names", [])

    if nc is None:
        raise ValueError("Dataset YAML must specify 'nc' (number of classes).")
    if len(names) != nc:
        raise ValueError(f"'names' list length ({len(names)}) != nc ({nc}).")
    if nc != 1 or (names and names[0].lower() not in ("license_plate", "plate", "numberplate")):
        logger.warning(
            "Expected a single 'license_plate' class but found: %s. "
            "Training will proceed — verify your dataset configuration.",
            names,
        )

    train_path = cfg.get("train")
    if not train_path:
        raise ValueError("Dataset YAML must specify a 'train' path.")

    logger.info("Dataset YAML validated: nc=%d, names=%s", nc, names)


def train(args: argparse.Namespace) -> Path:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        logger.error("Ultralytics is not installed. Run: pip install ultralytics")
        sys.exit(1)

    data_yaml = Path(args.data).resolve()
    validate_dataset(data_yaml)

    logger.info("Loading base model: %s", args.model)
    model = YOLO(args.model)

    logger.info(
        "Starting training: epochs=%d, imgsz=%d, batch=%d, patience=%d",
        args.epochs, args.imgsz, args.batch, args.patience,
    )

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=args.output_dir,
        name="plate_detector",
        exist_ok=True,
        device=args.device if args.device else None,
        verbose=True,
    )

    best_pt = Path(args.output_dir) / "plate_detector" / "weights" / "best.pt"
    if best_pt.exists():
        logger.info("Best checkpoint saved at: %s", best_pt)
    else:
        # Ultralytics may nest under a numbered run
        candidates = list(Path(args.output_dir).rglob("best.pt"))
        if candidates:
            best_pt = candidates[0]
            logger.info("Best checkpoint found at: %s", best_pt)
        else:
            logger.warning("Could not locate best.pt — check %s", args.output_dir)

    return best_pt


def evaluate(model_path: Path, data_yaml: str) -> None:
    from ultralytics import YOLO  # type: ignore
    logger.info("Evaluating %s …", model_path)
    model = YOLO(str(model_path))
    metrics = model.val(data=data_yaml, verbose=True)
    logger.info("mAP50: %.4f", metrics.box.map50)
    logger.info("mAP50-95: %.4f", metrics.box.map)


def main() -> None:
    args = parse_args()
    best_pt = train(args)

    if best_pt and best_pt.exists():
        evaluate(best_pt, args.data)
        print()
        print("=" * 60)
        print("Training complete!")
        print(f"Best checkpoint: {best_pt}")
        print()
        print("To use in the application:")
        print(f"  copy \"{best_pt}\" models\\plate_detector.pt")
        print("=" * 60)
    else:
        print("Training finished but best.pt was not found.")
        print(f"Check the output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
