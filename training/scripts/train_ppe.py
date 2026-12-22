"""
Fine-tunes a YOLO11 model on the (trimmed, 8-class) PPE dataset.

IMPORTANT: run scripts/trim_ppe_classes.py on your downloaded PPE dataset BEFORE
running this script, or your labels will still reference the removed
machinery/vehicle classes and won't match configs/ppe_data.yaml (nc=8).

Usage:
    python train_ppe.py
    python train_ppe.py --model yolo11n.pt --epochs 50   # quick test run
    python train_ppe.py --model yolo11s.pt --epochs 200  # matches the original repo's config

Notes:
- The original VoxDroid repo trained YOLOv8s for 200 epochs and got mAP@50 0.8767 /
  recall 0.7975. Matching or slightly exceeding those numbers on YOLO11 is a
  reasonable target for your Capstone 2 checkpoint.
- The validation set here is small (114 images) — don't over-read small mAP swings
  between runs as meaningful without also checking the confusion matrix.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).parent
DEFAULT_DATA_YAML = SCRIPT_DIR.parent / "configs" / "ppe_data.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train the PPE YOLO model")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML),
                         help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo11s.pt",
                         help="Base pretrained checkpoint to fine-tune from")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--batch",
        type=float,
        default=16,
        help="Batch size. Integer, -1 for AutoBatch, or 0.90 to use 90%% of GPU VRAM.",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", type=str, default="ppe_v1",
                         help="Run name — results saved to runs/detect/<name>/")
    parser.add_argument("--patience", type=int, default=25,
                         help="Early stopping patience (epochs with no improvement)")
    args = parser.parse_args()

    batch = int(args.batch) if args.batch >= 1 or args.batch == -1 else args.batch

    print(f"Loading base model: {args.model}")
    model = YOLO(args.model)

    print(f"Training on: {args.data}  batch={batch}")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        workers=args.workers,
        name=args.name,
        patience=args.patience,
        plots=False,
        save_period=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        close_mosaic=20,
        cls=1.0,
    )

    print("\nTraining complete.")
    print(f"Best weights: runs/detect/{args.name}/weights/best.pt")
    print("Next: run validation to check final metrics —")
    print(f"  yolo val model=runs/detect/{args.name}/weights/best.pt data={args.data}")


if __name__ == "__main__":
    main()
