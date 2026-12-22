"""Add D-Fire (YOLO: 0=smoke, 1=fire) into the 5-class hazards dataset.

D-Fire is a different source than the Hugging Face fire set (~17k train / ~4k
test), which is what can actually move Fire accuracy.
"""
import argparse
import shutil
from pathlib import Path

# hazards: Fire=0, Smoke=1, Person=2, Cigarette=3, E-Cigarette=4
DFIRE_TO_HAZARDS = {0: 1, 1: 0}  # smoke->Smoke, fire->Fire


def remap_label(src: Path) -> str:
    if not src.exists() or src.suffix.lower() != ".txt":
        return ""
    try:
        text = src.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        try:
            new_id = DFIRE_TO_HAZARDS.get(int(parts[0]))
        except ValueError:
            continue
        if new_id is None:
            continue
        out.append(" ".join([str(new_id)] + parts[1:]))
    return ("\n".join(out) + "\n") if out else ""


def copy_split(src_root: Path, split_name: str, dst_images: Path, dst_labels: Path) -> int:
    images = src_root / split_name / "images"
    labels = src_root / split_name / "labels"
    if not images.exists():
        return 0
    n = 0
    for img in images.glob("*"):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        body = remap_label(labels / (img.stem + ".txt"))
        new_name = f"df_{img.name}"
        shutil.copy2(img, dst_images / new_name)
        (dst_labels / (Path(new_name).stem + ".txt")).write_text(body)
        n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dfire", required=True, help="Extracted D-Fire root (train/ and test/)")
    p.add_argument("--hazards", required=True, help="Existing hazards dataset root")
    args = p.parse_args()
    src, dst = Path(args.dfire), Path(args.hazards)
    mapping = [("train", "train"), ("test", "valid")]
    for src_split, dst_split in mapping:
        di, dl = dst / dst_split / "images", dst / dst_split / "labels"
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        n = copy_split(src, src_split, di, dl)
        print(f"{src_split} -> {dst_split}: {n} D-Fire images")


if __name__ == "__main__":
    main()
