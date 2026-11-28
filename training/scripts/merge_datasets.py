"""
Merges the fire/smoke dataset and the PPE dataset into ONE combined dataset with a
single unified class list, matching configs/merged_data.yaml:

    0 Fire, 1 Smoke, 2 Hardhat, 3 Mask, 4 NO-Hardhat, 5 NO-Mask,
    6 NO-Safety Vest, 7 Person, 8 Safety Cone, 9 Safety Vest

'machinery' and 'vehicle' from the PPE dataset are dropped (out of scope), matching
the separate-models approach.

Fire/smoke label ids (0=Fire, 1=Smoke) already match the merged layout, so those
labels are copied as-is. PPE label ids are remapped: +2 to every id except
machinery(8) and vehicle(9), which are dropped entirely.

Filenames are prefixed ('fs_' / 'ppe_') to avoid collisions between the two source
datasets when copied into the same folder.

WHY THIS MATTERS FOR YOUR RESULTS: the fire/smoke dataset has ~3.5x more images
than the PPE dataset. Left as-is, a model trained on the raw merge will lean toward
fire/smoke performance and under-serve the PPE classes. Use --oversample-ppe to
duplicate PPE images (with their labels) N times to roughly balance the class
distribution — a simple, standard workaround since Ultralytics' train() doesn't
expose a native per-source sampling weight.

Usage:
    python merge_datasets.py \
        --fire-smoke ../datasets/fire_smoke \
        --ppe ../datasets/ppe \
        --output ../datasets/merged \
        --oversample-ppe 3

Run scripts/trim_ppe_classes.py is NOT required before this script — this script
does its own remapping and dropping of machinery/vehicle directly, independent of
whether you've already trimmed a separate copy of the PPE dataset for the
separate-models approach.
"""

import argparse
import shutil
from pathlib import Path

SPLITS = ["train", "valid", "test"]

# PPE original id -> merged id. 8 (machinery) and 9 (vehicle) are dropped (mapped to None).
PPE_ID_REMAP = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: None, 9: None}


def copy_fire_smoke(src_split_dir: Path, dst_images: Path, dst_labels: Path) -> int:
    """Fire/smoke ids already match the merged layout (0=Fire, 1=Smoke) — copy as-is."""
    images_dir = src_split_dir / "images"
    labels_dir = src_split_dir / "labels"
    if not images_dir.exists():
        return 0

    count = 0
    for img_path in images_dir.glob("*.*"):
        new_name = f"fs_{img_path.name}"
        shutil.copy2(img_path, dst_images / new_name)

        label_path = labels_dir / (img_path.stem + ".txt")
        new_label_path = dst_labels / (Path(new_name).stem + ".txt")
        if label_path.exists():
            shutil.copy2(label_path, new_label_path)
        else:
            new_label_path.write_text("")  # negative example, no objects
        count += 1
    return count


def remap_ppe_label(label_path: Path) -> str:
    """Returns the remapped label content, dropping machinery/vehicle lines."""
    if not label_path.exists():
        return ""
    out_lines = []
    for line in label_path.read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        orig_id = int(parts[0])
        new_id = PPE_ID_REMAP.get(orig_id)
        if new_id is None:
            continue  # machinery or vehicle — dropped
        out_lines.append(" ".join([str(new_id)] + parts[1:]))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def copy_ppe(src_split_dir: Path, dst_images: Path, dst_labels: Path, repeat: int) -> int:
    images_dir = src_split_dir / "images"
    labels_dir = src_split_dir / "labels"
    if not images_dir.exists():
        return 0

    count = 0
    for img_path in images_dir.glob("*.*"):
        label_path = labels_dir / (img_path.stem + ".txt")
        remapped_content = remap_ppe_label(label_path)

        for rep in range(repeat):
            suffix = f"_dup{rep}" if rep > 0 else ""
            new_name = f"ppe_{img_path.stem}{suffix}{img_path.suffix}"
            shutil.copy2(img_path, dst_images / new_name)

            new_label_path = dst_labels / (Path(new_name).stem + ".txt")
            new_label_path.write_text(remapped_content)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Merge fire/smoke + PPE datasets into one")
    parser.add_argument("--fire-smoke", type=str, required=True,
                         help="Path to the fire/smoke dataset root (contains train/valid/test)")
    parser.add_argument("--ppe", type=str, required=True,
                         help="Path to the PPE dataset root (contains train/valid/test)")
    parser.add_argument("--output", type=str, required=True,
                         help="Path to write the merged dataset to")
    parser.add_argument("--oversample-ppe", type=int, default=1,
                         help="Duplicate PPE images this many times to reduce class "
                              "imbalance vs. the larger fire/smoke set. Only applied "
                              "to the train split — never duplicate valid/test data.")
    args = parser.parse_args()

    fire_smoke_root = Path(args.fire_smoke)
    ppe_root = Path(args.ppe)
    output_root = Path(args.output)

    for split in SPLITS:
        dst_images = output_root / split / "images"
        dst_labels = output_root / split / "labels"
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        repeat = args.oversample_ppe if split == "train" else 1

        fs_count = copy_fire_smoke(fire_smoke_root / split, dst_images, dst_labels)
        ppe_count = copy_ppe(ppe_root / split, dst_images, dst_labels, repeat=repeat)

        print(f"{split}: {fs_count} fire/smoke images + {ppe_count} PPE images "
              f"(oversample x{repeat}) = {fs_count + ppe_count} total")

    print(f"\nMerged dataset written to: {output_root}")
    print("Next: python class_distribution.py ../datasets/merged  "
          "(check how balanced the result actually is)")
    print("Then: python train_merged.py")


if __name__ == "__main__":
    main()
