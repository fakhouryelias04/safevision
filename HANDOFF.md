# SafeVision — Handoff for Claude Code

**Jury / current system (Dec 2026):** read [`README.md`](README.md) first.
Live path is **Pi JPEG ingest → two YOLO11m specialists on the GPU**
(`hazards_dfire-2` + `ppe_v27_m`), dashboard port **5001**. Frigate on **5000**
is the older NVR path. README COCO/placeholder text is obsolete.

This file exists so a fresh Claude Code session (no memory of prior chat
sessions) can pick up this project with zero re-explaining. Read
`README.md`, `training/README.md`, and `deployment/README.md` next.

## Repo

`https://github.com/fakhouryelias04/safevision` (private, owner: fakhouryelias04)

```bash
git clone https://github.com/fakhouryelias04/safevision.git
cd safevision
```

Everything needed to continue the project is in this repo. Nothing important
lives only in a chat transcript — if something seems missing here, it hasn't
been decided/done yet, not lost.

## What SafeVision is

An AI camera monitoring system that detects, in real time: fire, smoke
(including cigarette smoke specifically), and missing PPE (hardhats, masks,
safety vests). Pipeline: camera RTSP feed → FFmpeg → Frigate (NVR) → YOLO
model (ONNX, GPU-accelerated via TensorRT) → alerts. Multi-sector target
(restaurants, factories, construction sites, hotels, hospitals, schools).
Also feeds a Thinger.io IoT dashboard with live detection results.

## What is DONE (as of 2026-11-29)

1. **Live pipeline, fully working, end to end** (see `deployment/README.md`
   for exact architecture/commands):
   - Tapo C100 camera → Raspberry Pi 400 (acts as Wi-Fi hotspot the camera
     joins + Tailscale subnet router) → Tailscale mesh → university
     supercomputer ("safevision", Ubuntu 24.04, NVIDIA Quadro GV100, CUDA
     13.0) → Docker + NVIDIA Container Toolkit → Frigate (`stable-tensorrt`
     image) → GPU-accelerated ONNX object detection.
   - User has **visually confirmed** seeing the camera feed with live
     detection in Frigate's UI.
   - Two reboot-persistence bugs were found and fixed (Pi hotspot
     autoconnect race; nftables forwarding rule wiped on hotspot
     reactivation) — both fixes are committed as
     `deployment/pi/99-tailscale-hotspot-forward.sh` plus the nmcli
     autoconnect-priority commands in `deployment/README.md`. Verified by an
     actual Pi reboot + ping test (0% packet loss).
   - Frigate is currently running a **placeholder generic COCO model**
     (`yolov9t.onnx`) just to validate the pipeline — not the real
     fire/smoke/PPE model yet.

2. **Dataset decisions finalized** (explicitly reviewed and chosen on
   2026-11-28, see `training/README.md` for full detail) — three source
   datasets, merged into one 12-class YOLO11 model:
   - Fire/Smoke: Hugging Face `jojomoi-meme/fog_fire_detection` (~41k images)
   - PPE: Roboflow `roboflow-universe-projects/construction-site-safety`
     (10-class classic set, trimmed to 8 in-scope classes)
   - Cigarette smoke: Roboflow `firstproject-cim81/cigarette_detection-pdmeh`
     — added specifically because the fire/smoke dataset only has large
     ambient/building-fire smoke, not small handheld/cigarette smoke, even
     though the project explicitly targets cigarette smoke.
   - `training/scripts/merge_datasets.py` merges all three by reading each
     source's own `data.yaml` and remapping by class name (not hardcoded
     ids) — generalizes cleanly if a 4th source is ever added.

3. **Roboflow account + API key created** (workspace `capstone-2-elias`).
   The user has the private key; it is NOT stored in this repo or in chat
   history — ask the user for it when a script needs it, don't assume it's
   saved anywhere.

4. **GitHub repo structure in place** — `training/` (configs, scripts,
   requirements) and `deployment/` (docker-compose, Frigate config, Pi
   dispatcher script) — see root `README.md` for the layout.

## What is NOT done yet — pick up here

In order:

1. **Download the three datasets onto the supercomputer** into
   `training/datasets/{fire_smoke,ppe,cigarette}/` — commands are in
   `training/README.md` Step 2. (May already be done if the user ran them
   after the last chat session — check `datasets/` on the supercomputer
   before re-downloading.)

2. **Merge + sanity-check**: `merge_datasets.py` → `class_distribution.py`
   (check class balance, adjust `--oversample-ppe`/`--oversample-cigarette`
   if a class is badly underrepresented) → `verify_labels.py` (spot-check
   annotations, and specifically check fire-scene images for unboxed people
   that could quietly hurt PPE detection — this is a known, documented risk
   in `training/README.md`).

3. **Train the merged 12-class model** (`train_merged.py`) — quick test run
   first (`yolo11n.pt`, ~30 epochs) to confirm the pipeline works, then a
   real run (`yolo11s.pt` or larger, 200+ epochs). This needs the
   supercomputer's GPU — see "Connecting to the supercomputer" below.

4. **Validate**: `yolo val` + inspect `confusion_matrix.png`, specifically
   checking (a) fire/smoke vs. PPE/cigarette cross-confusion, (b) whether the
   merged `Smoke` class handles both large ambient smoke and small cigarette
   smoke reasonably well.

5. **Export to ONNX** (`yolo export format=onnx`) and swap it into Frigate:
   update `deployment/frigate_config.yml`'s `model.path`, `model_type`
   (probably still `yolo-generic`), and `labelmap_path` to the new 12-class
   label map (generate one from `training/configs/merged_data.yaml`'s
   `names` list). Restart Frigate (`docker compose up -d`) on the
   supercomputer.

6. **Test live detection end-to-end**: point the camera at real fire/smoke/
   cigarette/PPE scenarios (safely — e.g. a controlled small flame, someone
   smoking, someone with/without a hardhat) and confirm Frigate's live feed
   shows correct, reasonably fast, low-false-positive detections. Tune
   `objects.track` and confidence thresholds as needed.

7. **Wire detections into the Thinger.io dashboard** — this was the original
   project goal (see the user's separate Tapo-camera/Thinger.io work) and
   has NOT been started: Frigate exposes detections over MQTT and HTTP API;
   the Thinger.io dashboard needs to consume one of those and display
   live detected classes/severity. Nothing exists for this yet — it's a new
   integration, not a fix.

8. **Push the trained model weights + final configs back to this repo**
   once training succeeds, so the repo actually contains the "ready models"
   the project description calls for (currently it only has source code —
   no trained weights exist anywhere yet as of this handoff).

## Connecting to the supercomputer

There is no automated/API access to the supercomputer from a cloud Claude
session — it's only reachable from the user's own Mac over Tailscale, via
an existing Terminal/VS Code Remote-SSH session the user already has set up
(per their supervisor's instructions: Tailscale + SSH + ForkLift). If you're
Claude Code running **on the user's own machine**, you likely have direct
shell/SSH access already — try `ssh` to whatever host alias is configured
for "safevision" (university supercomputer). If you're not local to their
machine, you'll need the user to run commands and paste back output, the
same way this was done throughout the chat history that produced this repo.

## Constraints / things not to re-litigate

- Dataset choices above were deliberately reviewed against alternatives
  (smaller/undocumented Roboflow dumps, a 93k-instance academic
  false-positive-focused dataset) — don't swap them without a reason;
  if you do, update `training/README.md`'s "Three source datasets" section
  to explain why.
- Frigate's ONNX detector needs `model_type` from a fixed enum
  (`dfine`/`rfdetr`/`ssd`/`yolox`/`yolonas`/`yolo-generic`), explicit
  `model.path` (no auto-download), and `input_dtype: float` — these are
  documented gotchas in `deployment/README.md`, already solved once.
- The LXC/cgroups NVIDIA Docker workaround (`no-cgroups = true`) is already
  applied on the supercomputer — don't "fix" it back to default cgroup mode.
