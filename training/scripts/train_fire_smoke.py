"""
Fine-tunes a YOLO11 model on the fire/smoke dataset.

Usage:
    python train_fire_smoke.py
    python train_fire_smoke.py --model yolo11n.pt --epochs 50   # quick test run
    python train_fire_smoke.py --model yolo11s.pt --epochs 150  # fuller run for better accuracy

Notes:
- Start with --epochs 30-50 on yolo11n.pt just to confirm the pipeline works end to end
  (data loads, training runs, a model gets saved). Then do your real run with more epochs
  and a bigger model size once you know everything works.
- yolo11s (small) generally gets meaningfully better mAP/recall than yolo11n (nano) at the
  cost of slower training/inference — worth it if your machine has a GPU.
- Results, weights, and plots are saved under runs/detect/<name>/
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).parent
DEFAULT_DATA_YAML = SCRIPT_DIR.parent / "configs" / "fire_smoke_data.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train the fire/smoke YOLO model")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML),
                         help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo11s.pt",
                         help="Base pretrained checkpoint to fine-tune from")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", type=str, default="fire_smoke_v1",
                         help="Run name — results saved to runs/detect/<name>/")
    parser.add_argument("--patience", type=int, default=25,
                         help="Early stopping patience (epochs with no improvement)")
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
        # Augmentation nudges aimed at improving recall (per the recall gap
        # identified in the baseline dataset metrics):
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
    print("Next: run validation to check final metrics —")
    print(f"  yolo val model=runs/detect/{args.name}/weights/best.pt data={args.data}")


if __name__ == "__main__":
    main()
