"""
Draws bounding boxes from YOLO label files onto their images and saves them,
so you can eyeball whether the annotations actually line up with real objects
before you spend time training on them.

Usage:
    python verify_labels.py ../datasets/fire_smoke/train 10
    python verify_labels.py ../datasets/ppe/train 10

Args:
    dataset_split_dir : folder containing images/ and labels/ subfolders
    n                 : how many random images to check (default 10)
"""

import sys
import random
from pathlib import Path
import cv2

COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0),
    (0, 128, 255), (128, 255, 0), (255, 0, 128), (0, 255, 128),
]  # 12 distinct colors, enough for the full 12-class merged scheme


def draw_boxes(image_path: Path, label_path: Path, out_path: Path):
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  Could not read image: {image_path}")
        return
    h, w = img.shape[:2]

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            color = COLORS[cls_id % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, str(cls_id), (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(str(out_path), img)


def main():
    if len(sys.argv) < 2:
        print("Usage: python verify_labels.py <dataset_split_dir> [n]")
        sys.exit(1)

    split_dir = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    out_dir = split_dir / "_label_check"
    out_dir.mkdir(exist_ok=True)

    image_files = list(images_dir.glob("*.*"))
    if not image_files:
        print(f"No images found in {images_dir}")
        sys.exit(1)

    sample = random.sample(image_files, min(n, len(image_files)))
    for img_path in sample:
        label_path = labels_dir / (img_path.stem + ".txt")
        out_path = out_dir / img_path.name
        draw_boxes(img_path, label_path, out_path)

    print(f"Wrote {len(sample)} annotated preview images to: {out_dir}")
    print("Open a few of these and confirm the boxes actually match real objects.")


if __name__ == "__main__":
    main()
