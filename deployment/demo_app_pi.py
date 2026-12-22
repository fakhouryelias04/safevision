#!/usr/bin/env python3
"""SafeVision live demo on Raspberry Pi — hazards model, live video not blocked by inference."""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from load_env import load_credentials

load_credentials()

torch.set_num_threads(4)
cv2.setNumThreads(1)

HOST, PORT = "0.0.0.0", 5001
HAZARDS_PT = Path("/home/capstone2est/safevision/weights/hazards.pt")
PPE_PT = Path("/home/capstone2est/safevision/weights/ppe.pt")
CONF = 0.05
MIN_CONF = {
    "Cigarette": 0.08,
    "E-Cigarette": 0.08,
    "Smoke": 0.08,
    "Fire": 0.05,
    "Person": 0.35,
}
IMGSZ = 320
DISPLAY_W = 640
JPEG_Q = 50
ALERT_HOLD = 2.0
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

HAZARD_ALERTS = {"Fire", "Smoke", "Cigarette", "E-Cigarette"}
PPE_ALERTS = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}

METRICS = {
    "ppe": [
        ("Hardhat", "89%"),
        ("Mask", "94%"),
        ("Safety Vest", "90%"),
        ("Safety Cone", "91%"),
        ("Person", "87%"),
        ("NO-Mask", "83%"),
        ("NO-Safety Vest", "83%"),
        ("NO-Hardhat", "74%"),
    ],
    "hazards": [
        ("Person", "95%"),
        ("E-Cigarette", "91%"),
        ("Cigarette", "73%"),
        ("Smoke", "71%"),
        ("Fire", "55%"),
    ],
}

HAZARD_CLASSES = ["Fire", "Smoke", "Person", "Cigarette", "E-Cigarette"]
PPE_CLASSES = ["Hardhat", "Mask", "Safety Vest", "Safety Cone", "NO-Hardhat", "NO-Mask", "NO-Safety Vest"]
ALL_CLASSES = HAZARD_CLASSES + PPE_CLASSES

_models = {}
_model_lock = threading.Lock()
_held_lock = threading.Lock()
_enabled = {name: True for name in ALL_CLASSES}
_live = {"jpg": b"", "hits": [], "ok": False, "msg": "starting"}
_raw = {"frame": None, "t": 0.0}
_held: dict[str, dict] = {}
_rtsp_url = ""


def color_for(name: str):
    if name == "Fire":
        return (0, 0, 255)
    if name in HAZARD_ALERTS:
        return (0, 165, 255)
    if name in PPE_ALERTS:
        return (0, 80, 255)
    if name == "Person":
        return (0, 255, 255)
    return (80, 220, 80)


def load_models():
    print("Loading hazards model on CPU...")
    _models["hazards"] = YOLO(str(HAZARDS_PT))
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    _models["hazards"].predict(dummy, imgsz=IMGSZ, device="cpu", verbose=False)
    print("Models ready.")


def _resize(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= DISPLAY_W:
        return frame
    nh = max(1, int(h * DISPLAY_W / w))
    return cv2.resize(frame, (DISPLAY_W, nh), interpolation=cv2.INTER_AREA)


def _hold_hits(hits: list[dict]) -> list[dict]:
    now = time.time()
    with _held_lock:
        for h in hits:
            prev = _held.get(h["name"], {})
            h = dict(h)
            h["until"] = now + ALERT_HOLD
            if "x1" not in h and prev:
                h.update({k: prev[k] for k in ("x1", "y1", "x2", "y2") if k in prev})
            _held[h["name"]] = h
        for name in [n for n, v in _held.items() if v.get("until", 0) < now]:
            _held.pop(name, None)
        return sorted(_held.values(), key=lambda x: x["name"])


def _draw(frame: np.ndarray, held: list[dict]) -> tuple[bytes, list[dict]]:
    out = _resize(frame)
    h, w = out.shape[:2]
    thick = max(3, int(round(min(h, w) / 240)))
    font = max(0.6, min(h, w) / 1000)
    ft = max(2, thick - 1)
    shown = [item for item in held if _enabled.get(item["name"], True)]
    for item in shown:
        x1, y1, x2, y2 = item.get("x1", 0), item.get("y1", 0), item.get("x2", 0), item.get("y2", 0)
        col = color_for(item["name"])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
        label = f"{item['name']} {item['conf']:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, ft)
        ty = max(th + 10, y1)
        cv2.rectangle(out, (x1, ty - th - 10), (x1 + tw + 10, ty), col, -1)
        cv2.putText(out, label, (x1 + 5, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), ft)
    hud = "  ".join(f"{h['name']} {h['conf']:.0%}" for h in shown) or "no detections"
    cv2.rectangle(out, (0, 0), (w, 36), (0, 0, 0), -1)
    cv2.putText(out, hud, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])
    return (buf.tobytes() if ok else b""), shown


def _bright_fire_hits(frame: np.ndarray) -> list[dict]:
    """Catch a close lighter/candle when the Tapo is in IR night vision."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    _, mask = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
    mask = cv2.medianBlur(mask, 5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    hits = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 35 or area > 0.03 * h * w:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if min(bw, bh) < 6 or max(bw, bh) / max(1, min(bw, bh)) > 4:
            continue
        patch = gray[y : y + bh, x : x + bw]
        if float(patch.mean()) < 215:
            continue
        hits.append({
            "name": "Fire",
            "conf": 0.42,
            "alert": True,
            "x1": int(x), "y1": int(y), "x2": int(x + bw), "y2": int(y + bh),
        })
    return hits


def infer_hits(frame: np.ndarray) -> list[dict]:
    frame = _resize(frame)
    with _model_lock:
        hz = _models["hazards"].predict(frame, conf=CONF, imgsz=IMGSZ, device="cpu", verbose=False)[0]
    hits = []
    names = hz.names
    if hz.boxes is not None:
        for box in hz.boxes:
            name = names.get(int(box.cls[0]), "?")
            if not _enabled.get(name, True):
                continue
            conf = float(box.conf[0])
            if conf < MIN_CONF.get(name, 0.22):
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            hits.append({
                "name": name,
                "conf": round(conf, 3),
                "alert": name in HAZARD_ALERTS or name in PPE_ALERTS,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })
    if _enabled.get("Fire", True) and not any(h["name"] == "Fire" for h in hits):
        hits.extend(_bright_fire_hits(frame))
    return _hold_hits(hits)


def detect(frame: np.ndarray):
    held = infer_hits(frame)
    return _draw(frame, held)


def _open_rtsp():
    global _rtsp_url
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
    for url in RTSP_CANDIDATES:
        if not url:
            continue
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                _rtsp_url = url
                _raw["frame"] = frame
                _raw["t"] = time.time()
                print("rtsp ok", url.split("@")[-1] if "@" in url else url)
                return cap
            cap.release()
    return None


def grabber_loop():
    while True:
        cap = _open_rtsp()
        if cap is None:
            _live.update(ok=False, msg="camera offline, retrying")
            time.sleep(1.5)
            continue
        _live.update(ok=True, msg="live Tapo → hazards")
        fail = 0
        while True:
            cap.grab()
            cap.grab()
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                fail += 1
                if fail > 40:
                    break
                time.sleep(0.01)
                continue
            fail = 0
            _raw["frame"] = frame
            _raw["t"] = time.time()
        cap.release()
        _live.update(ok=False, msg="camera reconnecting")
        time.sleep(0.5)


def detector_loop():
    last_t = 0.0
    while True:
        t = _raw.get("t") or 0.0
        frame = _raw.get("frame")
        if frame is None or t == last_t:
            time.sleep(0.01)
            continue
        last_t = t
        try:
            hits = infer_hits(frame)
            _live["hits"] = hits
        except Exception as e:
            print("detect error", e)
            time.sleep(0.05)


def display_loop():
    last_enc = 0.0
    while True:
        frame = _raw.get("frame")
        if frame is None:
            time.sleep(0.02)
            continue
        now = time.time()
        if now - last_enc < 0.07:
            time.sleep(0.01)
            continue
        last_enc = now
        with _held_lock:
            held = list(_held.values())
        jpg, shown = _draw(frame, held)
        _live.update(jpg=jpg, hits=shown, ok=True, msg="live Tapo → hazards")


def page() -> bytes:
    def rows(items):
        body = "<tr><th>Class</th><th>Accuracy</th></tr>"
        for n, p in items:
            body += f"<tr><td>{n}</td><td class='pct'>{p}</td></tr>"
        return body

    html = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    html = (
        html.replace("__PPE__", rows(METRICS["ppe"]))
        .replace("__HAZ__", rows(METRICS["hazards"]))
        .replace("__HAZ_CLS__", json.dumps(HAZARD_CLASSES))
        .replace("__PPE_CLS__", json.dumps(PPE_CLASSES))
    )
    return html.encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        line = fmt % args
        if any(x in line for x in ("/stream", "/live.jpg", "/status")):
            return
        print(self.address_string(), line)

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            data = page()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return
        self.send_error(404)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, page(), "text/html; charset=utf-8")
            return
        if path == "/status":
            payload = json.dumps({"ok": _live["ok"], "msg": _live["msg"], "hits": _live["hits"], "enabled": dict(_enabled)}).encode()
            self._send(200, payload, "application/json")
            return
        if path == "/classes":
            payload = json.dumps({"enabled": dict(_enabled)}).encode()
            self._send(200, payload, "application/json")
            return
        if path == "/live.jpg":
            jpg = _live["jpg"] or b""
            if not jpg:
                self.send_error(503, "no frame yet")
                return
            self._send(200, jpg, "image/jpeg")
            return
        if path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = b""
            try:
                while True:
                    jpg = _live["jpg"]
                    if jpg and jpg is not last:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                        last = jpg
                    time.sleep(0.04)
            except BrokenPipeError:
                return
            return
        self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/classes":
            n = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(n).decode() or "{}")
            except json.JSONDecodeError:
                self.send_error(400, "bad json")
                return
            if "enabled" in body and isinstance(body["enabled"], dict):
                for name in ALL_CLASSES:
                    if name in body["enabled"]:
                        _enabled[name] = bool(body["enabled"][name])
                    if not _enabled[name]:
                        with _held_lock:
                            _held.pop(name, None)
            elif "all" in body:
                on = bool(body["all"])
                for name in ALL_CLASSES:
                    _enabled[name] = on
                if not on:
                    with _held_lock:
                        _held.clear()
            elif "name" in body:
                name = str(body["name"])
                if name in _enabled:
                    _enabled[name] = bool(body.get("on", True))
                    if not _enabled[name]:
                        with _held_lock:
                            _held.pop(name, None)
            payload = json.dumps({"enabled": dict(_enabled)}).encode()
            self._send(200, payload, "application/json")
            return
        if path != "/detect":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            self.send_error(400, "not an image")
            return
        jpg, hits = detect(frame)
        payload = json.dumps({"image": base64.b64encode(jpg).decode(), "hits": hits}).encode()
        self._send(200, payload, "application/json")


def main():
    load_models()
    threading.Thread(target=grabber_loop, name="grab", daemon=True).start()
    threading.Thread(target=display_loop, name="disp", daemon=True).start()
    threading.Thread(target=detector_loop, name="det", daemon=True).start()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    httpd.daemon_threads = True
    print(f"SafeVision demo http://0.0.0.0:{PORT} (Pi, hazards only)")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
