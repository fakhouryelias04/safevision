# SafeVision Deployment — Camera → GPU Pipeline

This documents the full working pipeline that gets a live camera feed onto a
GPU-accelerated Frigate instance for AI detection.

## Architecture

```
Tapo C100 camera (RTSP)
        │  Wi-Fi
        ▼
Raspberry Pi 400 ("capstone2")
  - wlan0: hosts a Wi-Fi hotspot (capstone2hot) the camera joins
  - eth0:  home network uplink (internet, SSH access via capstone2.local)
  - advertises the hotspot subnet (10.42.0.0/24) as a Tailscale subnet route
        │  Tailscale (WireGuard-based mesh VPN)
        ▼
University supercomputer ("safevision", Ubuntu 24.04, NVIDIA Quadro GV100)
  - accepts the Pi's advertised subnet route
  - runs Docker + NVIDIA Container Toolkit (GPU passthrough into containers)
  - runs Frigate (stable-tensorrt image) via docker compose
  - Frigate pulls the camera's RTSP stream directly (through the Tailscale
    bridge) and runs GPU-accelerated object detection (ONNX detector, YOLO
    model) on it
```

## Raspberry Pi setup

- Wi-Fi hotspot: `nmcli device wifi hotspot ifname wlan0 ssid capstone2hot password "capstone22"`
- PMF had to be relaxed for the Tapo camera to be able to join:
  `nmcli connection modify Hotspot 802-11-wireless-security.pmf 1`
- IP forwarding enabled (`net.ipv4.ip_forward=1` in `/etc/sysctl.conf`)
- Tailscale installed, advertising the hotspot subnet:
  `sudo tailscale up --advertise-routes=10.42.0.0/24`

### Known gaps fixed with persistence scripts

1. **Hotspot vs. home Wi-Fi race on boot** — NetworkManager would sometimes
   bring `wlan0` up on the home Wi-Fi network instead of the Hotspot
   connection after a reboot. Fixed by disabling autoconnect on the home
   Wi-Fi profile and raising the Hotspot connection's autoconnect priority:
   ```
   nmcli connection modify Hotspot connection.autoconnect yes
   nmcli connection modify Hotspot connection.autoconnect-priority 100
   nmcli connection modify <home-wifi-connection-name> connection.autoconnect no
   ```

2. **Tailscale → hotspot forwarding rule not persisting across reboots** —
   NetworkManager recreates its `nm-shared-wlan0` nftables table (with a
   default-deny forward policy) every time the hotspot connection activates,
   which silently blocks the supercomputer from reaching the camera. Fixed
   with a NetworkManager dispatcher script —
   see `pi/99-tailscale-hotspot-forward.sh` — installed to
   `/etc/NetworkManager/dispatcher.d/` on the Pi (must be `chmod +x`). It
   reinserts the forwarding rule every time `wlan0` comes up.

## Supercomputer setup

- Tailscale installed, configured to accept the Pi's advertised subnet route:
  `sudo tailscale up --accept-routes`
- Docker + Docker Compose (`docker.io`, `docker-compose-v2`)
- NVIDIA Container Toolkit, configured for this environment's constraints:
  - `nvidia-ctk runtime configure --runtime=docker`
  - The host is an LXC container (not a full VM), which blocks the standard
    cgroup-based device filtering Docker's NVIDIA runtime normally uses
    (`bpf_prog_query... operation not permitted`). Fixed by setting
    `no-cgroups = true` under `[nvidia-container-cli]` in
    `/etc/nvidia-container-runtime/config.toml` — this makes the runtime
    mount GPU devices/libraries directly instead of trying to manage cgroup
    device rules.
- Frigate deployed via `docker-compose.yml` (this directory), using the
  `stable-tensorrt` image with `runtime: nvidia`.

### Frigate detector notes

Frigate deprecated the standalone `tensorrt` detector type on amd64/x86
systems. GPU acceleration now goes through the unified `onnx` detector type —
the `-tensorrt` image automatically runs ONNX models through TensorRT under
the hood. Key config gotchas:
- The ONNX detector does **not** auto-download a model — `model.path` must
  point at a real `.onnx` file you've placed under the mounted `config/`
  volume (unlike some other detector types, e.g. Hailo, which do
  auto-download a default model).
- `model_type` must be one of: `dfine`, `rfdetr`, `ssd`, `yolox`, `yolonas`,
  `yolo-generic` — not the literal YOLO version name.
- `input_dtype: float` must be set explicitly for a plain Ultralytics ONNX
  export, or you'll hit `RuntimeError: Unexpected input data type. Actual:
  (tensor(uint8)), expected: (tensor(float))` during the detector's warmup
  pass.

`frigate_config.yml` currently points at a generic COCO model
(`yolov9t.onnx`, exported via Ultralytics) used to validate the GPU pipeline
end-to-end. Once a fire/smoke/PPE model is trained (see `../training/`), swap
`model.path` and `model_type`/`labelmap_path` to point at the new export.

## Still open

- No current automation to re-pull/update the model in Frigate once a new
  one is trained — manual swap of `model.path` + `docker compose up -d`.
