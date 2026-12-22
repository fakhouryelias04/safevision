#!/bin/bash
set -e
echo "=== hostname ==="
hostname
echo "=== GPU ==="
nvidia-smi -L 2>/dev/null || echo "nvidia-smi failed"
echo "=== Docker ==="
docker ps --format 'table {{.Names}}\t{{.Status}}' 2>/dev/null | head -10 || echo "no docker"
echo "=== Repo ==="
for d in /root/safevision "$HOME/safevision"; do
  if [ -d "$d" ]; then
    echo "FOUND $d"
    ls -la "$d"
    git -C "$d" rev-parse --short HEAD 2>/dev/null || true
    git -C "$d" status -sb 2>/dev/null || true
  fi
done
echo "=== Datasets ==="
TRAINING=""
for d in /root/safevision/training "$HOME/safevision/training"; do
  [ -d "$d" ] && TRAINING="$d" && break
done
if [ -z "$TRAINING" ]; then
  echo "No training/ dir found under safevision"
  exit 0
fi
echo "TRAINING=$TRAINING"
ls -la "$TRAINING/datasets" 2>/dev/null || echo "no datasets/"
for name in fire_smoke ppe cigarette merged; do
  imgdir="$TRAINING/datasets/$name/train/images"
  if [ -d "$imgdir" ]; then
    count=$(find "$imgdir" -maxdepth 1 -type f 2>/dev/null | wc -l)
    echo "$name train images: $count"
  else
    echo "$name: missing"
  fi
done