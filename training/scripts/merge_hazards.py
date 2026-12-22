"""Merge fire/smoke + cigarette into a 5-class hazard dataset (no PPE)."""
import argparse
import shutil
import warnings
from pathlib import Path

import yaml

SPLITS = ["train", "valid", "test"]
CLASSES = ["Fire", "Smoke", "Person", "Cigarette", "E-Cigarette"]
CLASS_ID = {n: i for i, n in enumerate(CLASSES)}
ALIASES = {
    "cigarette": "Cigarette",
    "person": "Person",
    "E-cigarette": "E-Cigarette",
    "e-cigarette": "E-Cigarette",
    "vape": "E-Cigarette",
    "Vape": "E-Cigarette",
}


def load_names(root: Path) -> list:
    data = yaml.safe_load((root / "data.yaml").read_text())
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    return names


def remap_for(names: list, tag: str) -> dict:
    remap = {}
    for orig_id, raw in enumerate(names):
        name = ALIASES.get(raw, raw)
        remap[orig_id] = CLASS_ID.get(name)
        if remap[orig_id] is None:
            warnings.warn(f"[{tag}] dropping class {raw}")
    return remap


def copy_source(src: Path, dst_images: Path, dst_labels: Path, remap: dict, tag: str, repeat: int) -> int:
    images_dir = src / "images"
    labels_dir = src / "labels"
    if not images_dir.exists():
        return 0
    count = 0
    for img in images_dir.glob("*.*"):
        label = labels_dir / (img.stem + ".txt")
        lines = []
        if label.exists():
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                new_id = remap.get(int(parts[0]))
                if new_id is None:
                    continue
                lines.append(" ".join([str(new_id)] + parts[1:]))
        body = ("\n".join(lines) + "\n") if lines else ""
        for rep in range(repeat):
            suffix = f"_dup{rep}" if rep else ""
            new_name = f"{tag}_{img.stem}{suffix}{img.suffix}"
            shutil.copy2(img, dst_images / new_name)
            (dst_labels / (Path(new_name).stem + ".txt")).write_text(body)
            count += 1
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fire-smoke", required=True)
    p.add_argument("--cigarette", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--oversample-cigarette", type=int, default=8)
    args = p.parse_args()

    sources = [
        ("fs", Path(args.fire_smoke), 1),
        ("cig", Path(args.cigarette), args.oversample_cigarette),
    ]
    remaps = {}
    for tag, root, _ in sources:
        names = load_names(root)
        remaps[tag] = remap_for(names, tag)
        print(f"[{tag}] {names}")

    out = Path(args.output)
    for split in SPLITS:
        di, dl = out / split / "images", out / split / "labels"
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        for tag, root, ov in sources:
            n = copy_source(root / split, di, dl, remaps[tag], tag, ov if split == "train" else 1)
            print(f"{split} {tag}: {n}")


if __name__ == "__main__":
    main()
