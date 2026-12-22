#!/bin/bash
# Fine-tune hazards_m on D-Fire + existing fire/smoke/cigarette data.
set -u
ROOT=/root/safevision
T=$ROOT/training
LOG=$T/logs/fire_boost.log
mkdir -p "$T/logs" "$T/datasets/dfire"
exec >>"$LOG" 2>&1
echo "===== fire boost start $(date -u) ====="
cd "$T/scripts"
source "$T/venv/bin/activate"
export PYTHONUNBUFFERED=1

if [ ! -d "$T/datasets/dfire/train/images" ]; then
  mkdir -p "$T/datasets/dfire"
  tar -xf /tmp/dfire_train.tar -C "$T/datasets/dfire"
  tar -xf /tmp/dfire_test.tar -C "$T/datasets/dfire"
fi

python add_dfire.py --dfire "$T/datasets/dfire" --hazards "$T/datasets/hazards"

python -u train_merged.py \
  --model "$ROOT/runs/detect/hazards_m/weights/best.pt" \
  --data "$T/configs/hazards_data.yaml" \
  --epochs 40 \
  --batch 0.90 \
  --imgsz 640 \
  --workers 2 \
  --patience 12 \
  --lr0 0.001 \
  --optimizer SGD \
  --name hazards_dfire \
  >> "$T/logs/train_hazards_dfire.log" 2>&1 &
echo "pid=$! $(date -u)"
wait $! || true
echo "===== fire boost train done $(date -u) ====="
ls -lh "$ROOT/runs/detect/hazards_dfire/weights/" 2>/dev/null || ls -lh "$T/scripts/runs/detect/hazards_dfire/weights/"
