"""
Fine-tunes a YOLO11 model on the MERGED dataset (fire, smoke, and PPE classes together
in one model). Run scripts/merge_datasets.py first to produce datasets/merged/.

Usage:
    python train_merged.py
    python train_merged.py --model yolo11n.pt --epochs 30   # quick pipeline test
    python train_merged.py --model yolo11s.pt --epochs 200  # real training run

Notes:
- Check scripts/class_distribution.py output before training. If any class is
  flagged as heavily underrepresented, consider re-running merge_datasets.py with
  a higher --oversample-ppe value before training seriously.
- Because this model has to learn 10 visually different classes across two very
  different domains (fire scenes vs. construction sites) in one network, expect it
  to need more epochs than either single-purpose model to reach comparable mAP —
  budget for a longer training run and don't judge it against the separate-model
  numbers after just a short test run.
- After training, check the confusion matrix specifically for confusion BETWEEN
  the fire/smoke classes and the PPE classes (e.g. smoke being confused with dust
  around machinery) — that's the class of error unique to the merged approach that
  the separate-models approach can't produce.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).parent
DEFAULT_DATA_YAML = SCRIPT_DIR.parent / "configs" / "merged_data.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train the merged multi-class YOLO model")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML))
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", type=str, default="merged_v1")
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()

    print(f"Loading base model: {args.model}")
    model = YOLO(args.model)

    print(f"Training on: {args.data}")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        patience=args.patience,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    print("\nTraining complete.")
    print(f"Best weights: runs/detect/{args.name}/weights/best.pt")
    print("Next, check per-class metrics carefully (not just overall mAP) —")
    print(f"  yolo val model=runs/detect/{args.name}/weights/best.pt data={args.data}")


if __name__ == "__main__":
    main()
