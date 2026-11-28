#!/bin/bash
# NetworkManager dispatcher script — lives at:
#   /etc/NetworkManager/dispatcher.d/99-tailscale-hotspot-forward.sh
# on the Raspberry Pi (must be executable: chmod +x).
#
# Problem it solves: NetworkManager's auto-generated "nm-shared-wlan0" nftables
# table (created whenever the Hotspot connection activates) blocks new
# (non-established) forwarded connections by default. That silently breaks the
# Tailscale subnet route from the university supercomputer to the camera on
# the Pi's hotspot subnet (10.42.0.0/24), every time the Pi reboots and the
# hotspot connection is re-created from scratch.
#
# This script re-inserts the accept rule every time wlan0 comes up, retrying
# for up to 30 seconds in case the filter_forward chain hasn't been created by
# NetworkManager yet at the moment this script fires.

IFACE="$1"
ACTION="$2"

if [ "$IFACE" = "wlan0" ] && [ "$ACTION" = "up" ]; then
    for i in $(seq 1 30); do
        if nft list table ip nm-shared-wlan0 2>/dev/null | grep -q filter_forward; then
            nft insert rule ip nm-shared-wlan0 filter_forward iifname "tailscale0" oifname "wlan0" accept 2>/dev/null
            break
        fi
        sleep 1
    done
fi
