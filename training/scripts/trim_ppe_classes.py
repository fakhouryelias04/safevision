"""
Removes the 'machinery' (class id 8) and 'vehicle' (class id 9) annotations from the
PPE dataset's YOLO label files, since they're out of scope for this project.

Because those two classes are the LAST two ids in the original 10-class list
(['Hardhat','Mask','NO-Hardhat','NO-Mask','NO-Safety Vest','Person','Safety Cone',
'Safety Vest','machinery','vehicle']), the remaining classes 0-7 keep their original
ids — no renumbering needed, which keeps this script simple and low-risk.

If an image's label file becomes empty after trimming (i.e. it ONLY contained
machinery/vehicle boxes), the file is kept as an empty label file. In YOLO training,
an empty label file means "this image has no objects of interest" — a valid and
useful negative example — so we do NOT delete the image.

Usage:
    python trim_ppe_classes.py /path/to/datasets/ppe

Expects the standard structure:
    ppe/train/labels/*.txt
    ppe/valid/labels/*.txt
    ppe/test/labels/*.txt
"""

import sys
from pathlib import Path

CLASSES_TO_REMOVE = {8, 9}  # machinery, vehicle
SPLITS = ["train", "valid", "test"]


def trim_label_file(label_path: Path) -> tuple[int, int]:
    """Rewrites one YOLO label file, dropping lines for removed classes.
    Returns (lines_kept, lines_removed)."""
    lines = label_path.read_text().splitlines()
    kept = []
    removed = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        class_id = int(stripped.split()[0])
        if class_id in CLASSES_TO_REMOVE:
            removed += 1
        else:
            kept.append(line)
    label_path.write_text("\n".join(kept) + ("\n" if kept else ""))
    return len(kept), removed


def main():
    if len(sys.argv) != 2:
        print("Usage: python trim_ppe_classes.py /path/to/datasets/ppe")
        sys.exit(1)

    dataset_root = Path(sys.argv[1])
    if not dataset_root.exists():
        print(f"Error: {dataset_root} does not exist.")
        sys.exit(1)

    total_files = 0
    total_kept = 0
    total_removed = 0

    for split in SPLITS:
        labels_dir = dataset_root / split / "labels"
        if not labels_dir.exists():
            print(f"  (skipping {split}: {labels_dir} not found)")
            continue

        label_files = sorted(labels_dir.glob("*.txt"))
        print(f"{split}: trimming {len(label_files)} label files...")

        for label_path in label_files:
            kept, removed = trim_label_file(label_path)
            total_files += 1
            total_kept += kept
            total_removed += removed

    print("\nDone.")
    print(f"  Label files processed : {total_files}")
    print(f"  Boxes kept            : {total_kept}")
    print(f"  Boxes removed (machinery/vehicle): {total_removed}")
    print("\nRemember: nc=8 and the trimmed class list are already set in "
          "configs/ppe_data.yaml — no further edits needed there.")


if __name__ == "__main__":
    main()
