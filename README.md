# SafeVision

Capstone: real-time **fire**, **smoke** (including cigarette smoke), **person**, and **PPE** detection from a live camera.

- **Website (prototype):** https://safevision.it.com/
- **App (prototype):** https://app.safevision.it.com/
- **Live detector:** GPU dashboard over Tailscale (not the public website). Default demo port **5001**.

The website and app are a product mock-up (login console + marketing). They are **not** wired to the GPU. The jury demo is the GPU dashboard: Tapo → Raspberry Pi → Tailscale → YOLO on the university GPU.

## What we built (final)

Two **YOLO11m** specialist models on every live frame (640×640):

| Model | Weights (on the GPU) | Classes |
| --- | --- | --- |
| Hazards | `runs/detect/hazards_dfire-2/weights/best.pt` | Fire, Smoke, Person, Cigarette, E-Cigarette |
| PPE | `runs/detect/ppe_v27_m/weights/best.pt` | Hardhat, Mask, Safety Vest, Safety Cone, NO-Hardhat, NO-Mask, NO-Safety Vest |

A **merged 12-class model** was trained and compared. Mixing fire scenes with PPE scenes hurt accuracy, so the live system uses the two specialists.

Weights are large and are **not** stored in Git (see `.gitignore`). They live on the GPU at the paths above. Training configs and scripts **are** in this repo.

## Live pipeline (what the jury sees)

```
Tapo C100 (RTSP stream2)
        │  2.4 GHz Wi-Fi
        ▼
Raspberry Pi 400
  wlan0 = hotspot for the camera only
  eth0  = internet (home router or travel router)
  pi_push.py grabs JPEGs and POSTs /ingest
        │  Tailscale
        ▼
University GPU (Proxmox LXC, NVIDIA Quadro GV100)
  demo_app.py — both YOLO11m models
  dashboard http://<gpu-tailscale>:5001/
  Frigate remains on :5000 as the earlier NVR path
```

Code:

- Pi pusher: [`deployment/pi_push.py`](deployment/pi_push.py)
- GPU demo: [`deployment/demo_app.py`](deployment/demo_app.py) + [`deployment/demo.html`](deployment/demo.html)
- systemd: [`deployment/systemd/`](deployment/systemd/)

Design choices that landed in the live code:

- Pi does **not** run YOLO (too slow). GPU does inference.
- Dashboard uses an MJPEG **`/stream`** so the picture is not a frozen still.
- Ingest returns quickly; detection runs on the latest frame.
- Person boxes that are head+body are **merged**.
- Fire rejects ceiling lamps; allows **orange/red** (lighter) and **blue** (gas stove).
- Boxes are held ~2.5 s so alerts do not blink.

## Datasets

All training data is public. Raw images are **not** committed (too large). Configs are in [`training/configs/`](training/configs/).

| Role | Source | Classes we use |
| --- | --- | --- |
| Fire / smoke (large plumes) | [Hugging Face `jojomoi-meme/fog_fire_detection`](https://huggingface.co/datasets/jojomoi-meme/fog_fire_detection) (~41k images) | Fire, Smoke |
| Cigarette / small smoke | [Roboflow `cigarette_detection-pdmeh`](https://universe.roboflow.com/firstproject-cim81/cigarette_detection-pdmeh) | Cigarette, E-Cigarette, Person, Smoke |
| PPE | [Roboflow construction-site-safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety) (trimmed) | 8 PPE classes; machinery/vehicle dropped |

Hazards training set = fire/smoke **merged** with the cigarette set (`training/scripts/merge_hazards.py`) → 5 classes. PPE is trained separately (`training/scripts/trim_ppe_classes.py`, `train_ppe.py`).

A merged 12-class experiment is documented in [`training/README.md`](training/README.md) (`merge_datasets.py`, `train_merged.py`). That is **not** the live demo.

## Tools

- Ultralytics YOLO11, OpenCV, FFmpeg, Python 3
- Raspberry Pi 400, Tapo C100, Tailscale
- Proxmox LXC, NVIDIA GV100, CUDA
- Frigate + Docker (pipeline validation; TensorRT/ONNX)
- Roboflow + Hugging Face for data
- GitHub for this repo; Netlify + Supabase for the public prototype only

## Repository layout

```
training/      Dataset configs + train/merge scripts
deployment/    Live Pi → GPU demo, Frigate, systemd, Pi hotspot scripts
```

[`deployment/README.md`](deployment/README.md) is the original camera → Tailscale → Frigate setup. The **jury path** is the ingest demo above.

## How to run the live demo

1. Camera on the Pi hotspot; Pi on ethernet with internet; Tailscale up on Pi and GPU.
2. GPU: `safevision-demo` (`SAFEVISION_INGEST_ONLY=1`).
3. Pi: `safevision-push`.
4. Viewer PC: Tailscale connected, open `http://<gpu-tailscale-ip>:5001/` (**http**, not https). Hard-refresh if the page looks old.

Secrets for devices (camera RTSP, ingest token) live in `deployment/credentials.env` (private repo). Use `credentials.example.env` as the template.

## Status

- Live GPU demo with both trained specialists: **done**
- Frigate GPU pipeline (earlier validation): **done**
- Public website + app prototype: **done**, not connected to the GPU
- Thin cigarette smoke and small indoor flames remain the hardest cases (dataset limits)
