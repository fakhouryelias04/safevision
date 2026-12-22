#!/bin/bash
# NetworkManager dispatcher — /etc/NetworkManager/dispatcher.d/99-travel-uplink.sh
# When a phone USB tether (or USB Ethernet) comes up, it becomes the default
# route. Camera hotspot on wlan0 is left alone.
set -euo pipefail

IFACE="${1:-}"
ACTION="${2:-}"

case "$IFACE" in
  usb0|usb1|eth1|enx*) ;;
  *) exit 0 ;;
esac

if [ "$ACTION" != "up" ]; then
  exit 0
fi

# Shared hotspot already NATs 10.42.0.0/24 out the default route.
# Make sure forwarding stays on so the camera can still phone home if needed.
sysctl -w net.ipv4.ip_forward=1 >/dev/null 2>&1 || true

logger -t safevision-travel "uplink $IFACE $ACTION"
