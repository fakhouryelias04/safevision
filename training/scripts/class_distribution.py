"""
Counts how many labeled instances of each class exist in a dataset, per split.
Run this after merge_datasets.py to see how balanced (or not) the result is.

Usage:
    python class_distribution.py ../datasets/merged
"""

import sys
from pathlib import Path
from collections import Counter

CLASS_NAMES = ['Fire', 'Smoke', 'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask',
               'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest',
               'Cigarette', 'E-Cigarette']
SPLITS = ["train", "valid", "test"]


def count_split(labels_dir: Path) -> Counter:
    counts = Counter()
    if not labels_dir.exists():
        return counts
    for label_path in labels_dir.glob("*.txt"):
        for line in label_path.read_text().splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            class_id = int(stripped.split()[0])
            counts[class_id] += 1
    return counts


def main():
    if len(sys.argv) != 2:
        print("Usage: python class_distribution.py <dataset_root>")
        sys.exit(1)

    dataset_root = Path(sys.argv[1])
    total = Counter()

    for split in SPLITS:
        labels_dir = dataset_root / split / "labels"
        counts = count_split(labels_dir)
        if not counts:
            continue
        print(f"\n{split}:")
        for class_id in sorted(counts):
            name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"id_{class_id}"
            print(f"  {name:<16} {counts[class_id]}")
        total.update(counts)

    print("\n--- TOTAL across all splits ---")
    if not total:
        print("No labels found — check the dataset path.")
        return

    max_count = max(total.values())
    for class_id in sorted(total):
        name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"id_{class_id}"
        count = total[class_id]
        ratio = max_count / count if count else float("inf")
        flag = "  <-- underrepresented" if ratio >= 3 else ""
        print(f"  {name:<16} {count:>7}   ({ratio:.1f}x fewer than the largest class){flag}")


if __name__ == "__main__":
    main()
