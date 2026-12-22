# SafeVision

> **Picking this project up in Claude Code (or anywhere new)?** Read
> [`HANDOFF.md`](HANDOFF.md) first — it has the full current status and the
> exact next steps, written specifically so a fresh session doesn't need to
> re-derive any of this from chat history.

SafeVision is an AI-powered camera monitoring system that detects fire,
smoke (including cigarette smoke), and missing personal protective equipment
(PPE) in real time. Camera feeds are streamed via RTSP, processed with
FFmpeg, managed through Frigate, and analyzed by YOLO models fine-tuned on
fire/smoke/PPE datasets.

## App and website

These are the product prototype (login console + marketing site). They are
**not** the live GPU detector (that runs on Tailscale).

- **Website:** [https://safevision.it.com/](https://safevision.it.com/)
- **App:** [https://app.safevision.it.com/](https://app.safevision.it.com/)

The project aims to replace slow, error-prone traditional sensors and manual
PPE checks with one reliable platform: detect all three hazards accurately,
reduce false alarms by telling real fires apart from cooking flames/steam,
and send instant, severity-ranked alerts. It's designed to work across many
sectors — restaurants, factories, construction sites, hotels, hospitals, and
schools.

## Repository layout

```
safevision/
  training/     # Dataset prep + YOLO training scripts (merged & separate-model approaches)
  deployment/   # Camera → Raspberry Pi → Tailscale → GPU server → Frigate pipeline
```

- **[`training/`](training/)** — everything needed to prepare the actual
  fire/smoke/PPE detection model(s): dataset configs, merge/trim scripts,
  label verification, and training scripts for both a single merged
  10-class model and two separate single-purpose models. Start here if
  you're working on model accuracy.
- **[`deployment/`](deployment/)** — the full working infrastructure that
  gets a live camera feed onto a GPU and into Frigate for real-time
  detection: Raspberry Pi hotspot + Tailscale bridge setup, Docker Compose
  config, and the Frigate config itself. Start here if you're working on the
  live pipeline or swapping in a newly trained model.

## Status

- ✅ Full pipeline working end-to-end: Tapo C100 camera → Raspberry Pi
  hotspot → Tailscale bridge → university supercomputer GPU → Frigate,
  confirmed running GPU-accelerated object detection.
- 🚧 Currently running a generic COCO model to validate the pipeline — the
  actual fire/smoke/PPE model (see `training/`) is in progress.
