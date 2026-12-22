#!/bin/bash
# Overnight: keep YOLO training alive, then val + ONNX when it exits.
set -u
LOG=/root/safevision/training/logs/overnight_pipeline.log
TRAIN_LOG=/root/safevision/training/logs/train_full_m_resume.log
WEIGHTS=/root/safevision/runs/detect/merged_full_m/weights
exec >>"$LOG" 2>&1

echo "===== watchdog start $(date -u) ====="

cd /root/safevision/training/scripts
source ../venv/bin/activate

restart_train() {
  pkill -9 -f "python train_merged.py" 2>/dev/null || true
  sleep 2
  nohup python train_merged.py --resume --name merged_full_m --workers 2 \
    >> "$TRAIN_LOG" 2>&1 &
  echo "restarted train pid=$! at $(date -u)"
}

if ! pgrep -f "python train_merged.py" >/dev/null; then
  restart_train
fi

# While training runs: if the log freezes > 20 min, restart (the 8-hour hang).
while pgrep -f "python train_merged.py" >/dev/null; do
  sleep 180
  if [ -f "$TRAIN_LOG" ]; then
    now=$(date +%s)
    mt=$(stat -c %Y "$TRAIN_LOG")
    age=$((now - mt))
    if [ "$age" -gt 1200 ]; then
      echo "WATCHDOG: log frozen ${age}s — restarting at $(date -u)"
      restart_train
    fi
  fi
done

echo "===== training process ended $(date -u) ====="
BEST="$WEIGHTS/best.pt"
if [ ! -f "$BEST" ]; then
  BEST="$WEIGHTS/last.pt"
fi
echo "using $BEST"

python - <<PY
from ultralytics import YOLO
from pathlib import Path
w = Path("$BEST")
print("val + export", w)
m = YOLO(str(w))
m.val(data="/root/safevision/training/configs/merged_data.yaml", plots=False, workers=0)
m.export(format="onnx", imgsz=640, simplify=True)
print("export done")
PY

ONNX=$(ls -t "$WEIGHTS"/*.onnx 2>/dev/null | head -1)
if [ -n "$ONNX" ]; then
  mkdir -p /root/safevision/deployment/config/model_cache
  mkdir -p /root/safevision/deployment/config
  cp -f "$ONNX" /root/safevision/deployment/config/model_cache/safevision12.onnx
  cat > /root/safevision/deployment/config/labelmap_safevision12.txt <<'LM'
0 Fire
1 Smoke
2 Hardhat
3 Mask
4 NO-Hardhat
5 NO-Mask
6 NO-Safety Vest
7 Person
8 Safety Cone
9 Safety Vest
10 Cigarette
11 E-Cigarette
LM
  echo "ONNX copied to deployment/config/model_cache/safevision12.onnx"
fi

echo "===== pipeline done $(date -u) ====="
