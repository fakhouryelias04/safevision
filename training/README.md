# Safe Vision — Model Training Project

This project now supports **two approaches** — pick one section below depending on
which direction you're currently building:

- **Merged approach (current focus)** — one YOLO11 model, 10 classes, fire/smoke +
  PPE combined. See "Approach B: Merged model" below.
- **Separate models approach** — two independent models (fire/smoke, PPE). Kept in
  this project too, in case you want to compare results side by side. See
  "Approach A: Separate models" below.

Known risk with the merged approach, carried over from earlier assessment: the two
source datasets come from different visual domains with no natural class overlap.
Fire-scene images have unlabeled people in them (with or without PPE) that the
model will implicitly learn as "no object here," which can quietly hurt PPE
detection. There's no fully automated fix for this — after merging, spot-check a
sample of fire/smoke images (`scripts/verify_labels.py`) for any people wearing or
missing hardhats/vests, and if you find several, consider removing those specific
images from the merged set.

## Project structure

```
safevision_training/
  configs/
    fire_smoke_data.yaml     # data.yaml for the standalone fire/smoke model
    ppe_data.yaml             # data.yaml for the standalone PPE model (trimmed classes)
    merged_data.yaml          # data.yaml for the MERGED 10-class model
  scripts/
    trim_ppe_classes.py       # [Approach A] trims PPE dataset in place for the standalone PPE model
    merge_datasets.py         # [Approach B] merges both datasets into one, with class remapping
    class_distribution.py     # [Approach B] reports per-class instance counts after merging
    verify_labels.py          # spot-check that annotations line up with objects (either approach)
    train_fire_smoke.py       # [Approach A] trains the standalone fire/smoke model
    train_ppe.py               # [Approach A] trains the standalone PPE model
    train_merged.py           # [Approach B] trains the merged 10-class model
  datasets/                   # you create this — see step 2 below
    fire_smoke/
    ppe/
    merged/                    # created by merge_datasets.py
  requirements.txt
  README.md
```

## Step 1 — Set up your environment

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A GPU (even a modest one) will make training dramatically faster. If your machine has none, use Google Colab (free GPU) — upload this whole folder, or clone your repo, and run the same scripts there.

## Step 2 — Download the datasets

### Fire & Smoke
Go to the dataset page, sign in, and use the "Download Dataset" option, choosing **YOLO11** or **YOLOv8** format:
`https://universe.roboflow.com/fire-and-smoke-detection-yolo/fire-and-smoke-detection-o4uhv`

Or via the Roboflow Python package (get a free API key from your Roboflow account settings):
```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("fire-and-smoke-detection-yolo").project("fire-and-smoke-detection-o4uhv")
dataset = project.version(2).download("yolov11", location="datasets/fire_smoke")
```

### PPE
Either pull the dataset folder directly from the VoxDroid GitHub repo (`Model-Training/Dataset/`), or download fresh from the original Roboflow source in YOLO format:
`https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety`

Either way, place it so you end up with:
```
datasets/ppe/train/images, train/labels
datasets/ppe/valid/images, valid/labels
datasets/ppe/test/images,  test/labels
```

You now have `datasets/fire_smoke/` and `datasets/ppe/` (both raw, unmodified) — the
starting point for either approach below.

---

## Approach B: Merged model (current focus)

### Step 3 — Merge the two datasets into one

```bash
cd scripts
python merge_datasets.py \
    --fire-smoke ../datasets/fire_smoke \
    --ppe ../datasets/ppe \
    --output ../datasets/merged \
    --oversample-ppe 3
```

This creates `datasets/merged/` with all images combined, PPE label ids remapped to
`+2` (to sit after Fire=0, Smoke=1), and `machinery`/`vehicle` dropped. `--oversample-ppe 3`
duplicates PPE **training** images 3x to partially offset the ~3.5:1 image-count
imbalance between the two source datasets (validation/test are never duplicated —
you always want to evaluate on real, non-duplicated data).

### Step 4 — Check how balanced the merge actually turned out

```bash
python class_distribution.py ../datasets/merged
```

This prints per-class instance counts and flags any class that's still heavily
underrepresented after oversampling. If something is flagged, re-run Step 3 with a
higher `--oversample-ppe` value, or accept the imbalance and note it explicitly as
a limitation in your report.

### Step 5 — Sanity-check labels, and specifically check for the cross-domain risk

```bash
python verify_labels.py ../datasets/merged/train 15
```

Open the annotated previews in `datasets/merged/train/_label_check/`. Beyond the
usual "do boxes match objects" check, specifically look through the `fs_*` (fire/smoke)
images for any visible people — if several show workers with or without visible
PPE that isn't boxed, that's the domain-mismatch risk turning real. Document what
you find either way; it's a legitimate part of your dataset assessment.

### Step 6 — Train the merged model

Quick pipeline test first:
```bash
python train_merged.py --model yolo11n.pt --epochs 30
```

Then the real run — budget more epochs than the single-purpose models, since this
model has to learn two visually distinct domains at once:
```bash
python train_merged.py --model yolo11s.pt --epochs 250
```

### Step 7 — Check results, paying attention to per-class and cross-domain confusion

```bash
yolo val model=runs/detect/merged_v1/weights/best.pt data=../configs/merged_data.yaml
```

Look at `confusion_matrix.png` — specifically check whether fire/smoke classes are
ever confused with PPE classes (they shouldn't be, visually, but it's worth
confirming), and compare each class's individual precision/recall against the
standalone-model baselines (fire/smoke: 86.1% / 78.8%; PPE classes averaged: ~95% / 80%)
to see what the merge cost you, if anything.

### Step 8 — Export

```bash
yolo export model=runs/detect/merged_v1/weights/best.pt format=onnx
```

---

## Approach A: Separate models (kept for comparison)

### Step 3 — Trim the PPE dataset (separate copy, not the merged one)

```bash
cd scripts
python trim_ppe_classes.py ../datasets/ppe
```

This removes all `machinery`/`vehicle` boxes directly from `datasets/ppe/` in place.
Note: this modifies the same `datasets/ppe/` folder used above for merging — if you
want to run both approaches side by side, copy `datasets/ppe/` to a second folder
first, or run this trim step on a copy.

### Step 4 — Sanity-check labels

```bash
python verify_labels.py ../datasets/fire_smoke/train 10
python verify_labels.py ../datasets/ppe/train 10
```

### Step 5 — Train

```bash
python train_fire_smoke.py --model yolo11n.pt --epochs 30   # quick test
python train_ppe.py --model yolo11n.pt --epochs 30            # quick test

python train_fire_smoke.py --model yolo11s.pt --epochs 150   # real run
python train_ppe.py --model yolo11s.pt --epochs 200            # real run
```

### Step 6 — Check results

```bash
yolo val model=runs/detect/fire_smoke_v1/weights/best.pt data=../configs/fire_smoke_data.yaml
yolo val model=runs/detect/ppe_v1/weights/best.pt data=../configs/ppe_data.yaml
```

### Step 7 — Export

```bash
yolo export model=runs/detect/fire_smoke_v1/weights/best.pt format=onnx
yolo export model=runs/detect/ppe_v1/weights/best.pt format=onnx
```
