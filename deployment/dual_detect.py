#!/usr/bin/env python3
"""Run fire/smoke/cigarette + PPE specialists on one RTSP stream.

Frigate stays the NVR. This process is the high-accuracy detector: two YOLO
ONNX (or .pt) models, one GPU, one annotated window / optional MQTT alerts.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

HAZARD_ALERTS = {"Fire", "Smoke", "Cigarette", "E-Cigarette"}
PPE_ALERTS = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SafeVision dual-model live detect")
    p.add_argument("--source", required=True, help="RTSP URL, video file, or webcam index")
    p.add_argument("--hazards", default="/opt/frigate/config/model_cache/hazards5.onnx")
    p.add_argument("--ppe", default="/opt/frigate/config/model_cache/ppe8.onnx")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", default="", help="Optional output mp4 path")
    return p.parse_args()


def draw(frame, result, color):
    if result.boxes is None:
        return []
    names = result.names
    hits = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        name = names.get(cls_id, str(cls_id))
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        hits.append((name, conf))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name} {conf:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    return hits


def main() -> None:
    args = parse_args()
    for path in (args.hazards, args.ppe):
        if not Path(path).exists():
            raise SystemExit(f"Missing model: {path}")

    hazards = YOLO(args.hazards)
    ppe = YOLO(args.ppe)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 8, (w, h))

    print("dual_detect running. Ctrl+C to stop.")
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.2)
            continue
        hz = hazards.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        pp = ppe.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        h_hits = draw(frame, hz, (0, 0, 255))
        p_hits = draw(frame, pp, (0, 255, 0))
        alerts = [n for n, _ in h_hits if n in HAZARD_ALERTS] + [
            n for n, _ in p_hits if n in PPE_ALERTS
        ]
        if alerts:
            print(f"ALERT {time.strftime('%H:%M:%S')} {alerts}")
        if writer:
            writer.write(frame)
        if args.show:
            cv2.imshow("SafeVision", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
