#!/bin/bash
# Join cafe / campus / phone Wi-Fi on a USB Wi-Fi dongle (wlan1).
# Built-in wlan0 stays the camera hotspot. Do not run this on wlan0.
# Usage: sudo bash join-wifi-uplink.sh 'SSID' 'password'
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "run as: sudo bash $0 'SSID' 'password'" >&2
  exit 1
fi

SSID="${1:-}"
PASS="${2:-}"
if [ -z "$SSID" ] || [ -z "$PASS" ]; then
  echo "usage: sudo bash $0 'SSID' 'password'" >&2
  exit 1
fi

IFACE="$(ls /sys/class/net | grep -E '^wlan[1-9][0-9]*$' | head -n1 || true)"
if [ -z "$IFACE" ]; then
  echo "no USB Wi-Fi dongle found (need wlan1). Plug one in and retry." >&2
  echo "without a dongle, use phone USB tethering instead." >&2
  exit 1
fi

nmcli device wifi rescan ifname "$IFACE" || true
sleep 2
nmcli device wifi connect "$SSID" password "$PASS" ifname "$IFACE"
CON="$(nmcli -t -f NAME,DEVICE connection show --active | awk -F: -v i="$IFACE" '$2==i {print $1; exit}')"
if [ -n "$CON" ]; then
  nmcli connection modify "$CON" connection.autoconnect yes connection.interface-name "$IFACE" ipv4.never-default no
fi
nmcli connection modify Hotspot connection.interface-name wlan0 connection.autoconnect yes || true
echo "uplink $SSID on $IFACE; camera hotspot still on wlan0"
