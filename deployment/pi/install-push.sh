#!/bin/bash
# On the Pi, once: sudo bash deployment/pi/install-push.sh
# Starts camera → GPU Tailscale push on boot.
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then
  echo "run as: sudo bash $0" >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
install -m 0644 "$ROOT/deployment/systemd/safevision-push.service" /etc/systemd/system/safevision-push.service
systemctl daemon-reload
systemctl enable --now safevision-push.service
systemctl --no-pager --full status safevision-push.service || true
echo "pusher enabled → http://100.112.208.48:5001/"
