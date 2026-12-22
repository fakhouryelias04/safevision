#!/bin/bash
# Specialist training for deadline: high-accuracy PPE, then fire/smoke/cigarette.
# val=False on the large fire set (per-epoch val hung this GPU for days).
set -u
ROOT=/root/safevision
T=$ROOT/training
LOG=$T/logs/deadline_pipeline.log
mkdir -p "$T/logs" "$ROOT/runs/detect" "$ROOT/deployment/config/model_cache"
exec >>"$LOG" 2>&1
echo "===== deadline pipeline start $(date -u) ====="

cd "$T/scripts"
source "$T/venv/bin/activate"

export PYTHONUNBUFFERED=1

watch_log() {
  local train_log="$1"
  local pattern="$2"
  local miss=0
  while true; do
    if pgrep -f "$pattern" >/dev/null; then
      miss=0
    else
      miss=$((miss+1))
      echo "watch $pattern miss=$miss $(date -u)"
      if [ "$miss" -ge 4 ]; then
        echo "watch $pattern exited $(date -u)"
        return 0
      fi
    fi
    sleep 180
    if [ -f "$train_log" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$train_log") ))
      if [ "$age" -gt 1200 ]; then
        echo "FROZEN $pattern ${age}s $(date -u) — killing so the next stage can start"
        pkill -9 -f "$pattern" || true
        return 1
      fi
    fi
  done
}

echo "=== stop leftover merged workers + free GPU ==="
pkill -9 -f train_merged.py 2>/dev/null || true
docker stop frigate 2>/dev/null || true
sleep 3

echo "=== trim PPE v27 machinery/vehicle ==="
python trim_ppe_classes.py "$T/datasets/ppe"

echo "=== PPE specialist (yolo11m, 150 epochs, small val so val stays ON) ==="
PPE_LOG=$T/logs/train_ppe_v27.log
: > "$PPE_LOG"
python -u train_ppe.py \
  --model "$T/scripts/yolo11m.pt" \
  --data "$T/configs/ppe_data.yaml" \
  --epochs 150 \
  --batch 0.90 \
  --imgsz 640 \
  --workers 2 \
  --patience 30 \
  --name ppe_v27_m \
  >> "$PPE_LOG" 2>&1 &
PPE_PID=$!
echo "ppe pid=$PPE_PID $(date -u)"
# train_ppe is the python file name — watch the log, wait on PID
wait "$PPE_PID"
echo "PPE train finished $(date -u) exit=$?"

echo "=== merge fire+cigarette hazards dataset ==="
python merge_hazards.py \
  --fire-smoke "$T/datasets/fire_smoke" \
  --cigarette "$T/datasets/cigarette" \
  --output "$T/datasets/hazards" \
  --oversample-cigarette 8

echo "=== hazards specialist (val OFF — 8k fire val hung this GPU) ==="
HAZ_LOG=$T/logs/train_hazards.log
: > "$HAZ_LOG"
python -u train_merged.py \
  --model "$T/scripts/yolo11m.pt" \
  --data "$T/configs/hazards_data.yaml" \
  --epochs 80 \
  --batch 0.90 \
  --imgsz 640 \
  --workers 2 \
  --patience 20 \
  --lr0 0.01 \
  --optimizer SGD \
  --name hazards_m \
  >> "$HAZ_LOG" 2>&1 &
echo "hazards pid=$! $(date -u)"
# Freeze watchdog: if the log stops for 20 min, resume from last.pt
(
  while pgrep -f "python.*train_merged.py" >/dev/null; do
    sleep 180
    if [ -f "$HAZ_LOG" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$HAZ_LOG") ))
      if [ "$age" -gt 1200 ]; then
        echo "HAZARDS FROZEN ${age}s $(date -u) — resume"
        pkill -9 -f "train_merged.py" || true
        sleep 4
        python -u train_merged.py --resume --name hazards_m --workers 2 >> "$HAZ_LOG" 2>&1 &
      fi
    fi
  done
) &
while pgrep -f "python.*train_merged.py" >/dev/null; do sleep 30; done
echo "hazards train finished $(date -u)"

echo "=== install onnx + export both specialists ==="
pip install -q onnx onnxruntime-gpu==1.19.2 onnxsim 2>/dev/null || pip install -q onnx onnxruntime onnxsim

export_one() {
  local pt="$1"
  local data="$2"
  local dest="$3"
  python - <<PY
from ultralytics import YOLO
from pathlib import Path
import shutil
pt = Path("$pt")
print("export", pt)
m = YOLO(str(pt))
try:
    m.val(data="$data", plots=False, workers=0)
except Exception as e:
    print("val skipped:", e)
m.export(format="onnx", imgsz=640, simplify=True, opset=12)
src = pt.with_suffix(".onnx")
if not src.exists():
    src = pt.parent / (pt.stem + ".onnx")
print("onnx", src, src.exists())
shutil.copy2(src, "$dest")
print("copied", "$dest")
PY
}

find_pt() {
  local name="$1"
  for d in "$ROOT/runs/detect/$name/weights" "$T/scripts/runs/detect/$name/weights"; do
    if [ -f "$d/best.pt" ]; then echo "$d/best.pt"; return; fi
    if [ -f "$d/last.pt" ]; then echo "$d/last.pt"; return; fi
  done
  echo ""
}
PPE_PT=$(find_pt ppe_v27_m)
HAZ_PT=$(find_pt hazards_m)
echo "PPE_PT=$PPE_PT HAZ_PT=$HAZ_PT"

export_one "$PPE_PT" "$T/configs/ppe_data.yaml" "$ROOT/deployment/config/model_cache/ppe8.onnx"
export_one "$HAZ_PT" "$T/configs/hazards_data.yaml" "$ROOT/deployment/config/model_cache/hazards5.onnx"

# Also copy into the live Frigate config dir
mkdir -p /opt/frigate/config/model_cache
cp -f "$ROOT/deployment/config/model_cache/"*.onnx /opt/frigate/config/model_cache/ 2>/dev/null || true
cp -f "$T/../deployment/config/labelmap_safevision12.txt" /opt/frigate/config/ 2>/dev/null || true

echo "===== deadline pipeline done $(date -u) ====="
ls -lh "$ROOT/deployment/config/model_cache/" || true
ls -lh $ROOT/runs/detect/ppe_v27_m/weights/ $ROOT/runs/detect/hazards_m/weights/ 2>/dev/null || true
