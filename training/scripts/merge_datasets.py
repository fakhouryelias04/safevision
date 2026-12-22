"""
Merges N source datasets (fire/smoke, PPE, cigarette/smoking) into ONE combined
dataset with a single unified class list, matching configs/merged_data.yaml:

    0 Fire             (from fire_smoke dataset)
    1 Smoke            (from fire_smoke dataset AND cigarette dataset — both feed
                         the same class, so the model learns large ambient smoke
                         AND small handheld/cigarette smoke as the same concept)
    2 Hardhat          (from ppe dataset)
    3 Mask             (from ppe dataset)
    4 NO-Hardhat       (from ppe dataset)
    5 NO-Mask          (from ppe dataset)
    6 NO-Safety Vest   (from ppe dataset)
    7 Person           (from ppe dataset AND cigarette dataset — same class)
    8 Safety Cone      (from ppe dataset)
    9 Safety Vest      (from ppe dataset)
    10 Cigarette       (from cigarette dataset)
    11 E-Cigarette     (from cigarette dataset)

'machinery' and 'vehicle' from the PPE dataset are dropped (out of scope).

IMPORTANT — how remapping works: this script does NOT hardcode each source
dataset's original class-id order, because that varies between Roboflow
exports and is easy to get wrong silently. Instead, for every source it reads
that source's own data.yaml (written by Roboflow/HF when you download the
dataset) to get the authoritative `names` list, and remaps purely by NAME
against MERGED_CLASSES below. A source class whose name isn't in
MERGED_CLASSES (e.g. machinery, vehicle) is dropped, with a printed warning
the first time it's seen, so nothing is silently misrouted.

If your downloaded dataset's names differ in spelling/casing from what's
expected (e.g. "no-hardhat" vs "NO-Hardhat"), either rename them in that
source's data.yaml, or add an alias in NAME_ALIASES below — don't just
assume it'll match.

Filenames are prefixed per source ('fs_' / 'ppe_' / 'cig_') to avoid
collisions between source datasets when copied into the same output folder.

WHY OVERSAMPLING MATTERS FOR YOUR RESULTS: the three source datasets are very
different sizes (fire/smoke ~41k images, PPE a few thousand, cigarette
typically a few hundred to a couple thousand). Left as-is, a raw merge will
lean toward whichever source has the most images and under-serve the rest.
Use --oversample-ppe and --oversample-cigarette to duplicate those sources'
images (with their labels) N times each to roughly balance the class
distribution — check the result with class_distribution.py afterward and
adjust.

Usage:
    python merge_datasets.py \
        --fire-smoke ../datasets/fire_smoke \
        --ppe ../datasets/ppe \
        --cigarette ../datasets/cigarette \
        --output ../datasets/merged \
        --oversample-ppe 3 \
        --oversample-cigarette 5

The --cigarette argument is optional — omit it (and --oversample-cigarette)
to merge just fire/smoke + PPE as before, e.g. while the cigarette dataset
is still downloading.
"""

import argparse
import shutil
import warnings
from pathlib import Path

import yaml

SPLITS = ["train", "valid", "test"]

# Fixed, authoritative output class order — must match configs/merged_data.yaml exactly.
MERGED_CLASSES = [
    "Fire", "Smoke", "Hardhat", "Mask", "NO-Hardhat", "NO-Mask",
    "NO-Safety Vest", "Person", "Safety Cone", "Safety Vest",
    "Cigarette", "E-Cigarette",
]
MERGED_ID = {name: i for i, name in enumerate(MERGED_CLASSES)}

# Add entries here if a source dataset spells a class differently than above,
# e.g. "no-hardhat": "NO-Hardhat". Keys are matched case-sensitively as read
# from the source's data.yaml.
NAME_ALIASES = {
    "NO-SafetyVest": "NO-Safety Vest",
    "SafetyVest": "Safety Vest",
    "SafetyCone": "Safety Cone",
    "E-cigarette": "E-Cigarette",
    "e-cigarette": "E-Cigarette",
    "ECigarette": "E-Cigarette",
    "vape": "E-Cigarette",
    "Vape": "E-Cigarette",
    # Older cigarette_detection v1 exports used lowercase class names.
    "cigarette": "Cigarette",
    "person": "Person",
}


def load_source_names(source_root: Path) -> list:
    """Reads the source dataset's own data.yaml to get its authoritative class order."""
    data_yaml = source_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"No data.yaml found in {source_root} — this script reads the source "
            f"dataset's own data.yaml to know its class order. Re-download if missing."
        )
    with open(data_yaml) as f:
        data = yaml.safe_load(f)
    names = data.get("names")
    if isinstance(names, dict):  # some exports use {0: 'Fire', 1: 'Smoke', ...}
        names = [names[i] for i in sorted(names)]
    if not names:
        raise ValueError(f"{data_yaml} has no usable 'names' list.")
    return names


def build_remap(source_names: list, tag: str) -> dict:
    """Maps this source's original class id -> merged class id, or None to drop."""
    remap = {}
    warned = set()
    for orig_id, raw_name in enumerate(source_names):
        name = NAME_ALIASES.get(raw_name, raw_name)
        merged_id = MERGED_ID.get(name)
        if merged_id is None:
            if raw_name not in warned:
                warnings.warn(
                    f"[{tag}] source class '{raw_name}' (id {orig_id}) is not in "
                    f"MERGED_CLASSES and will be DROPPED from every label. If this "
                    f"is unexpected, add it to NAME_ALIASES or MERGED_CLASSES."
                )
                warned.add(raw_name)
            remap[orig_id] = None
        else:
            remap[orig_id] = merged_id
    return remap


def remap_label(label_path: Path, remap: dict) -> str:
    if not label_path.exists():
        return ""
    out_lines = []
    for line in label_path.read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        orig_id = int(parts[0])
        new_id = remap.get(orig_id)
        if new_id is None:
            continue  # out-of-scope class for this project — dropped
        out_lines.append(" ".join([str(new_id)] + parts[1:]))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def copy_source(src_split_dir: Path, dst_images: Path, dst_labels: Path,
                 remap: dict, tag: str, repeat: int) -> int:
    images_dir = src_split_dir / "images"
    labels_dir = src_split_dir / "labels"
    if not images_dir.exists():
        return 0

    count = 0
    for img_path in images_dir.glob("*.*"):
        label_path = labels_dir / (img_path.stem + ".txt")
        remapped_content = remap_label(label_path, remap)

        for rep in range(repeat):
            suffix = f"_dup{rep}" if rep > 0 else ""
            new_name = f"{tag}_{img_path.stem}{suffix}{img_path.suffix}"
            shutil.copy2(img_path, dst_images / new_name)

            new_label_path = dst_labels / (Path(new_name).stem + ".txt")
            new_label_path.write_text(remapped_content)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Merge fire/smoke + PPE + cigarette datasets into one")
    parser.add_argument("--fire-smoke", type=str, required=True,
                         help="Path to the fire/smoke dataset root (contains train/valid/test + data.yaml)")
    parser.add_argument("--ppe", type=str, required=True,
                         help="Path to the PPE dataset root (contains train/valid/test + data.yaml)")
    parser.add_argument("--cigarette", type=str, default=None,
                         help="Path to the cigarette/smoking dataset root (optional — "
                              "contains train/valid/test + data.yaml)")
    parser.add_argument("--output", type=str, required=True,
                         help="Path to write the merged dataset to")
    parser.add_argument("--oversample-ppe", type=int, default=1,
                         help="Duplicate PPE images this many times (train split only).")
    parser.add_argument("--oversample-cigarette", type=int, default=1,
                         help="Duplicate cigarette images this many times (train split only).")
    args = parser.parse_args()

    sources = [("fs", Path(args.fire_smoke), 1)]
    sources.append(("ppe", Path(args.ppe), args.oversample_ppe))
    if args.cigarette:
        sources.append(("cig", Path(args.cigarette), args.oversample_cigarette))

    output_root = Path(args.output)

    # Build each source's remap once up front (reads each data.yaml once).
    remaps = {}
    for tag, root, _ in sources:
        names = load_source_names(root)
        remaps[tag] = build_remap(names, tag)
        print(f"[{tag}] source classes: {names}")

    for split in SPLITS:
        dst_images = output_root / split / "images"
        dst_labels = output_root / split / "labels"
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        counts = {}
        for tag, root, oversample in sources:
            repeat = oversample if split == "train" else 1
            counts[tag] = copy_source(root / split, dst_images, dst_labels,
                                       remaps[tag], tag, repeat=repeat)

        summary = ", ".join(f"{counts[t]} {t}" for t, _, _ in sources)
        print(f"{split}: {summary} = {sum(counts.values())} total")

    print(f"\nMerged dataset written to: {output_root}")
    print("Next: python class_distribution.py ../datasets/merged  "
          "(check how balanced the result actually is)")
    print("Then: python train_merged.py")


if __name__ == "__main__":
    main()
