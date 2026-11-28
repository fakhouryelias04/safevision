# Safe Vision — Model Training Project

This project now supports **two approaches** — pick one section below depending on
which direction you're currently building:

- **Merged approach (current focus)** — one YOLO11 model, 12 classes, fire/smoke +
  PPE + cigarette/smoking combined. See "Approach B: Merged model" below.
- **Separate models approach** — independent models (fire/smoke, PPE). Kept in
  this project too, in case you want to compare results side by side. See
  "Approach A: Separate models" below.

**Three source datasets, chosen 2026-11-28 after an explicit dataset review:**
1. `configs/fire_smoke_data.yaml` — HF `jojomoi-meme/fog_fire_detection`, ~40,900
   images, 2 classes (Fire, Smoke). Picked over smaller/undocumented Roboflow
   fire-smoke community dumps for scale.
2. `configs/ppe_data.yaml` — Roboflow `roboflow-universe-projects/construction-site-safety`
   (10-class classic PPE set), trimmed to 8 in-scope classes.
3. `configs/cigarette_data.yaml` — Roboflow `firstproject-cim81/cigarette_detection-pdmeh`,
   4 classes (Cigarette, E-Cigarette, Person, Smoke). Added specifically because the
   fire/smoke dataset only has large ambient/building-fire smoke — nothing that
   teaches the model what a small, handheld cigarette's smoke looks like, even
   though the project description explicitly calls that out.

Known risk with the merged approach, carried over from earlier assessment: the
source datasets come from different visual domains with no natural class overlap
beyond Smoke/Person (which are intentionally merged — see `merge_datasets.py`).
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
    cigarette_data.yaml       # data.yaml for the standalone cigarette/smoking model
    merged_data.yaml          # data.yaml for the MERGED 12-class model
  scripts/
    trim_ppe_classes.py       # [Approach A] trims PPE dataset in place for the standalone PPE model
    merge_datasets.py         # [Approach B] merges all source datasets into one, with class remapping
    class_distribution.py     # [Approach B] reports per-class instance counts after merging
    verify_labels.py          # spot-check that annotations line up with objects (either approach)
    train_fire_smoke.py       # [Approach A] trains the standalone fire/smoke model
    train_ppe.py               # [Approach A] trains the standalone PPE model
    train_merged.py           # [Approach B] trains the merged 12-class model
  datasets/                   # you create this — see step 2 below
    fire_smoke/
    ppe/
    cigarette/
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

### Fire & Smoke (Hugging Face — no Roboflow key needed)
```bash
pip install huggingface_hub
huggingface-cli download jojomoi-meme/fog_fire_detection --repo-type dataset \
    --local-dir ../datasets/fire_smoke
```
Confirm afterward that you end up with `train/`, `valid/` (rename from `val/` if
needed), `test/` each containing `images/` + `labels/`, plus a `data.yaml` listing
`names: [Fire, Smoke]`. If `data.yaml` is missing, copy `configs/fire_smoke_data.yaml`'s
`nc`/`names` fields into one at `datasets/fire_smoke/data.yaml` — `merge_datasets.py`
reads this file directly, so it has to be present and correct.

### PPE
Download in YOLO format from the original Roboflow source:
`https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety`
(10-class classic version — Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest,
Person, Safety Cone, Safety Vest, machinery, vehicle). `machinery`/`vehicle` get
dropped later (out of scope) — don't filter them out yourself yet.

Or via the Roboflow Python package (get a free API key from your Roboflow account settings):
```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("roboflow-universe-projects").project("construction-site-safety")
dataset = project.version(1).download("yolov11", location="datasets/ppe")
```

### Cigarette / smoking
Download in YOLO format from:
`https://universe.roboflow.com/firstproject-cim81/cigarette_detection-pdmeh`

```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("firstproject-cim81").project("cigarette_detection-pdmeh")
dataset = project.version(1).download("yolov11", location="datasets/cigarette")
```

All three should end up with the same layout:
```
datasets/<name>/train/images, train/labels
datasets/<name>/valid/images, valid/labels
datasets/<name>/test/images,  test/labels
datasets/<name>/data.yaml
```

You now have `datasets/fire_smoke/`, `datasets/ppe/`, and `datasets/cigarette/`
(all raw, unmodified) — the starting point for either approach below. (The
cigarette dataset is only used by Approach B below; Approach A's separate
fire/smoke and PPE models don't need it.)

---

## Approach B: Merged model (current focus)

### Step 3 — Merge the two datasets into one

```bash
cd scripts
python merge_datasets.py \
    --fire-smoke ../datasets/fire_smoke \
    --ppe ../datasets/ppe \
    --cigarette ../datasets/cigarette \
    --output ../datasets/merged \
    --oversample-ppe 10 \
    --oversample-cigarette 15
```

This creates `datasets/merged/` with all three sources combined. The script reads
each source's own `data.yaml` to get its real class order and remaps by name — Fire
and Smoke land at ids 0–1, PPE classes (minus `machinery`/`vehicle`, dropped as
out of scope) at ids 2–9, and Cigarette/E-Cigarette at ids 10–11; the cigarette
dataset's own `Smoke` and `Person` classes fold into the same ids 1 and 7 used by
the other sources rather than becoming separate classes.

The fire/smoke set (~41k images) dwarfs PPE (a few thousand) and cigarette
(typically a few hundred to low thousands), so `--oversample-ppe` and
`--oversample-cigarette` duplicate those **training** images that many times to
partially offset the imbalance (validation/test are never duplicated — you always
want to evaluate on real, non-duplicated data). The numbers above are starting
points, not fixed — check the actual result with Step 4 and adjust.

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
ever confused with PPE or cigarette classes (they shouldn't be, visually, but it's
worth confirming), and whether the merged `Smoke` class performs reasonably on
both large ambient smoke and small cigarette smoke (not just whichever source has
more images). Train the standalone models in Approach A on the same data first if
you want a precision/recall baseline to compare the merged model's per-class
numbers against — don't assume fixed numbers here, since they depend on the
actual datasets and hyperparameters you end up using.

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
