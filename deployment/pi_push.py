#!/usr/bin/env python3
"""Grab the Tapo on the Pi and POST JPEGs to the GPU demo /ingest over Tailscale."""
from __future__ import annotations

import os
import time
import urllib.error
import urllib.request

import cv2

from load_env import load_credentials

load_credentials()

GPU_URL = os.environ.get("SAFEVISION_GPU_URL", "http://100.112.208.48:5001").rstrip("/")
TOKEN = os.environ.get("SAFEVISION_INGEST_TOKEN", "safevision-ingest")
JPEG_Q = 55
DISPLAY_W = 960
_RTSP_USER = os.environ.get("SAFEVISION_RTSP_USER", "Safevision")
_RTSP_PASS = os.environ.get("SAFEVISION_RTSP_PASS", "")


def _cam(ip: str, stream: str) -> str:
    return f"rtsp://{_RTSP_USER}:{_RTSP_PASS}@{ip}:554/{stream}"


RTSP_CANDIDATES = [
    os.environ.get("SAFEVISION_RTSP", ""),
    _cam("10.42.0.190", "stream2"),
    _cam("10.42.0.191", "stream2"),
    _cam("10.42.0.190", "stream1"),
    _cam("10.42.0.191", "stream1"),
]


def _open():
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
    for url in RTSP_CANDIDATES:
        if not url:
            continue
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                print("rtsp ok", url.split("@")[-1] if "@" in url else url, flush=True)
                return cap
            cap.release()
    return None


def _jpeg(frame):
    h, w = frame.shape[:2]
    if w > DISPLAY_W:
        nh = max(1, int(h * DISPLAY_W / w))
        frame = cv2.resize(frame, (DISPLAY_W, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])
    return buf.tobytes() if ok else b""


def _post(jpg: bytes) -> str:
    req = urllib.request.Request(
        GPU_URL + "/ingest",
        data=jpg,
        method="POST",
        headers={
            "Content-Type": "image/jpeg",
            "X-SafeVision-Token": TOKEN,
            "X-Pinggy-No-Screen": "true",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return resp.read().decode("utf-8", "replace")[:200]


def main():
    if not GPU_URL:
        raise SystemExit("Set SAFEVISION_GPU_URL")
    print("pushing to", GPU_URL, flush=True)
    fail_net = 0
    while True:
        cap = _open()
        if cap is None:
            print("camera offline, retrying", flush=True)
            time.sleep(1.5)
            continue
        while True:
            cap.grab()
            cap.grab()
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            jpg = _jpeg(frame)
            if not jpg:
                continue
            try:
                body = _post(jpg)
                fail_net = 0
                if "Fire" in body or "Smoke" in body or "Cigarette" in body:
                    print(body, flush=True)
            except Exception as e:
                fail_net += 1
                print("post fail", e, flush=True)
                if fail_net > 8:
                    break
                time.sleep(0.4)
        cap.release()
        time.sleep(0.5)


if __name__ == "__main__":
    main()
