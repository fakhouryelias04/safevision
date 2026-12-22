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
    parser.add_argument(
        "--batch",
        type=float,
        default=16,
        help="Batch size. Integer, -1 for AutoBatch, or 0.90 to use 90%% of GPU VRAM.",
    )
    parser.add_argument("--name", type=str, default="merged_v1")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="DataLoader workers (8 is Ultralytics default; 2 avoids hangs on slow disks)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt of --name run")
    parser.add_argument("--plots", action="store_true", default=False)
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial LR (use 0.001 for fine-tune)")
    parser.add_argument("--optimizer", type=str, default="auto")
    parser.add_argument("--val", action="store_true", help="Run validation each epoch")
    args = parser.parse_args()

    # Ultralytics: int = fixed batch, -1 = AutoBatch, 0<x<1 = fraction of GPU memory.
    batch = int(args.batch) if args.batch >= 1 or args.batch == -1 else args.batch

    if args.resume:
        last = SCRIPT_DIR.parent / "runs" / "detect" / args.name / "weights" / "last.pt"
        # Ultralytics default project dir on the GPU server is /root/safevision/runs
        if not last.exists():
            last = Path("/root/safevision/runs/detect") / args.name / "weights" / "last.pt"
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        # val=False: per-epoch val hung this GPU for 8+ hours. Validate once after training.
        model.train(resume=True, plots=False, workers=args.workers, save_period=5, val=False)
        return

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
        save_period=5,
        val=args.val,
        lr0=args.lr0,
        optimizer=args.optimizer,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        close_mosaic=15,
        cls=1.5,
    )

    print("\nTraining complete.")
    print(f"Best weights: runs/detect/{args.name}/weights/best.pt")
    print("Next, check per-class metrics carefully (not just overall mAP) —")
    print(f"  yolo val model=runs/detect/{args.name}/weights/best.pt data={args.data}")


if __name__ == "__main__":
    main()
