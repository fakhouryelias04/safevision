#!/bin/bash
# One-time on the Pi: sudo bash deployment/pi/setup-travel-uplink.sh
#
# Keeps wlan0 as the camera hotspot (capstone2hot). Adds a phone USB-tether
# connection so you can demo anywhere without a travel router.
# Plug the phone into a Pi USB port, turn on USB tethering, unplug ethernet.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "run as: sudo bash $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

nmcli connection modify Hotspot connection.autoconnect yes connection.autoconnect-priority 100 || true
# Never steal wlan0 back to home Wi-Fi; the camera would drop.
if nmcli -t -f NAME connection show | grep -qx "netplan-wlan0-FAKHOURY-5G"; then
  nmcli connection modify netplan-wlan0-FAKHOURY-5G connection.autoconnect no
fi

add_tether() {
  local name="$1"
  local match="$2"
  if nmcli -t -f NAME connection show | grep -qx "$name"; then
    nmcli connection modify "$name" \
      match.interface-name "$match" \
      ipv4.method auto ipv6.method disabled \
      connection.autoconnect yes connection.autoconnect-priority 80
  else
    nmcli connection add type ethernet con-name "$name" \
      match.interface-name "$match" \
      ipv4.method auto ipv6.method disabled \
      connection.autoconnect yes connection.autoconnect-priority 80
  fi
}

# Android USB tethering -> usb0/usb1. iPhone -> enx* or eth1 (onboard LAN is eth0).
add_tether phone-tether "usb0,usb1,eth1,enx*"

install -m 0755 "$SCRIPT_DIR/99-travel-uplink.sh" \
  /etc/NetworkManager/dispatcher.d/99-travel-uplink.sh

echo "travel uplink ready"
echo "anywhere: unplug ethernet, plug phone USB, enable USB tethering"
echo "camera stays on capstone2hot — do not join cafe Wi-Fi on wlan0"
echo "optional Wi-Fi uplink: plug a USB Wi-Fi dongle, then"
echo "  sudo bash $SCRIPT_DIR/join-wifi-uplink.sh 'SSID' 'password'"
