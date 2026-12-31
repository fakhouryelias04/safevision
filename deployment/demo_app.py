#!/usr/bin/env python3
"""SafeVision live demo — both specialist models on Tapo RTSP, webcam, or upload."""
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
from ultralytics import YOLO

from load_env import load_credentials

load_credentials()

HOST, PORT = "0.0.0.0", 5001
INGEST_ONLY = os.environ.get("SAFEVISION_INGEST_ONLY", "") == "1"
INGEST_TOKEN = os.environ.get("SAFEVISION_INGEST_TOKEN", "safevision-ingest")
HAZARDS_PT = Path("/root/safevision/runs/detect/hazards_dfire-2/weights/best.pt")
PPE_PT = Path("/root/safevision/runs/detect/ppe_v27_m/weights/best.pt")
CONF = 0.04
MIN_CONF = {
    "Cigarette": 0.08,
    "E-Cigarette": 0.08,
    "Smoke": 0.04,
    "Fire": 0.16,
    "Person": 0.35,
}
IMGSZ = 640
DISPLAY_W = 640
JPEG_Q = 55
ALERT_HOLD = 2.5
_RTSP_USER = os.environ.get("SAFEVISION_RTSP_USER", "Safevision")
_RTSP_PASS = os.environ.get("SAFEVISION_RTSP_PASS", "")


def _cam(ip: str, stream: str) -> str:
    return f"rtsp://{_RTSP_USER}:{_RTSP_PASS}@{ip}:554/{stream}"


RTSP_CANDIDATES = [
    os.environ.get("SAFEVISION_RTSP", ""),
    "rtsp://127.0.0.1:8554/tapo_cam",
    _cam("10.42.0.190", "stream2"),
    _cam("10.42.0.191", "stream2"),
    _cam("10.42.0.190", "stream1"),
    _cam("10.42.0.191", "stream1"),
]

HAZARD_ALERTS = {"Fire", "Smoke", "Cigarette", "E-Cigarette"}
PPE_ALERTS = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}
RED = (0, 80, 255)
ORANGE = (0, 140, 255)
GREEN = (80, 200, 80)
BLUE = (220, 160, 40)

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
_lock = threading.Lock()
_enabled = {name: True for name in ALL_CLASSES}
_live = {"jpg": b"", "hits": [], "ok": False, "msg": "starting"}
_raw = {"frame": None, "t": 0.0}
_held: list[dict] = []
_rtsp_url = ""
_pending_frame = None
_pending_lock = threading.Lock()
_ppe_i = 0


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
    print("Loading models on GPU...")
    _models["hazards"] = YOLO(str(HAZARDS_PT))
    _models["ppe"] = YOLO(str(PPE_PT))
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _models["hazards"].predict(dummy, verbose=False)
    _models["ppe"].predict(dummy, verbose=False)
    print("Models ready.")


def _resize(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= DISPLAY_W:
        return frame
    nh = max(1, int(h * DISPLAY_W / w))
    return cv2.resize(frame, (DISPLAY_W, nh), interpolation=cv2.INTER_AREA)


def _hold_hits(hits: list[dict]) -> list[dict]:
    """Keep boxes on screen briefly so they do not blink every frame."""
    global _held
    now = time.time()
    held = [h for h in _held if h.get("until", 0) > now]
    for h in hits:
        matched = False
        for i, k in enumerate(held):
            if h["name"] != k["name"]:
                continue
            if _iou(h, k) >= 0.15 or _contained(h, k) >= 0.4 or _contained(k, h) >= 0.4:
                held[i] = {**h, "until": now + ALERT_HOLD}
                matched = True
                break
        if not matched:
            held.append({**dict(h), "until": now + ALERT_HOLD})
    _held = held
    return list(_held)


def _drop_held(name: str | None = None) -> None:
    global _held
    if name is None:
        _held = []
    else:
        _held = [h for h in _held if h.get("name") != name]


def _area(h: dict) -> float:
    return max(0, h["x2"] - h["x1"]) * max(0, h["y2"] - h["y1"])


def _iou(a: dict, b: dict) -> float:
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _contained(small: dict, big: dict) -> float:
    """How much of small sits inside big (head inside body)."""
    x1 = max(small["x1"], big["x1"])
    y1 = max(small["y1"], big["y1"])
    x2 = min(small["x2"], big["x2"])
    y2 = min(small["y2"], big["y2"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a = _area(small)
    return inter / a if a else 0.0


def _merge_hits(hits: list[dict]) -> list[dict]:
    """One box per object. Head+body both labeled Person become one person."""
    kept: list[dict] = []
    for h in sorted(hits, key=_area, reverse=True):
        drop = False
        for i, k in enumerate(kept):
            if h["name"] != k["name"]:
                continue
            if _iou(h, k) >= 0.25 or _contained(h, k) >= 0.5 or _contained(k, h) >= 0.5:
                if h["conf"] > k["conf"]:
                    kept[i] = {**k, **h, "x1": min(h["x1"], k["x1"]), "y1": min(h["y1"], k["y1"]),
                               "x2": max(h["x2"], k["x2"]), "y2": max(h["y2"], k["y2"])}
                drop = True
                break
        if not drop:
            kept.append(h)
    return kept


def _is_ir_frame(frame: np.ndarray) -> bool:
    """True night-vision is nearly zero saturation. Gray kitchens are not IR."""
    if frame.ndim != 3:
        return True
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if float(hsv[:, :, 1].mean()) > 10:
        return False
    b, g, r = cv2.split(frame)
    return float(np.mean(np.abs(r.astype(np.float32) - g))) < 6 and float(
        np.mean(np.abs(g.astype(np.float32) - b))
    ) < 6


def _flame_mask(hsv: np.ndarray) -> np.ndarray:
    """Orange-red (lighter) or blue (gas). Keep saturation high so tiles/fridge drop out."""
    orange = cv2.inRange(hsv, (0, 100, 100), (20, 255, 255))
    orange |= cv2.inRange(hsv, (165, 100, 100), (180, 255, 255))
    yellow = cv2.inRange(hsv, (16, 90, 110), (36, 255, 255))
    blue = cv2.inRange(hsv, (88, 55, 80), (128, 255, 255))
    return orange | yellow | blue


def _accept_fire(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    """Reject ceiling lamps/windows. Allow lighter orange and stove blue."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return False
    if y1 < 0.10 * h:
        return False
    if bw * bh > 0.18 * h * w:
        return False
    if _is_ir_frame(frame):
        return False
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    if float(sat.mean()) < 50 or float(val.mean()) > 245:
        return False
    flame = _flame_mask(hsv)
    return float(flame.mean()) / 255.0 >= 0.08


def _color_fire_hits(frame: np.ndarray) -> list[dict]:
    """When YOLO misses a stove/lighter: a few saturated flame blobs, not the whole kitchen."""
    if not _enabled.get("Fire", True):
        return []
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = _flame_mask(hsv)
    mask[: int(0.22 * h), :] = 0
    mask = cv2.medianBlur(mask, 5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hits = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 40 or area > 0.10 * h * w:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if y < 0.20 * h:
            continue
        if min(bw, bh) < 8:
            continue
        patch_m = mask[y : y + bh, x : x + bw]
        if float(patch_m.mean()) / 255.0 < 0.18:
            continue
        patch = hsv[y : y + bh, x : x + bw]
        if float(patch[:, :, 1].mean()) < 50 or float(patch[:, :, 2].mean()) < 70:
            continue
        hits.append({
            "name": "Fire",
            "conf": 0.48,
            "alert": True,
            "x1": int(x), "y1": int(y), "x2": int(x + bw), "y2": int(y + bh),
            "area": area,
        })
    hits.sort(key=lambda h: h.get("area", 0), reverse=True)
    out = []
    for hbox in hits[:2]:
        hbox.pop("area", None)
        out.append(hbox)
    return out


def _bright_fire_hits(frame: np.ndarray) -> list[dict]:
    """IR-only: a small hot blob, not ceiling lights at the top of the frame."""
    if not _is_ir_frame(frame):
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    _, mask = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY)
    mask = cv2.medianBlur(mask, 5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    hits = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 40 or area > 0.015 * h * w:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if y < 0.08 * h:
            continue
        if min(bw, bh) < 8 or max(bw, bh) / max(1, min(bw, bh)) > 3:
            continue
        patch = gray[y : y + bh, x : x + bw]
        if float(patch.mean()) < 220:
            continue
        hits.append({
            "name": "Fire",
            "conf": 0.42,
            "alert": True,
            "x1": int(x), "y1": int(y), "x2": int(x + bw), "y2": int(y + bh),
        })
    return hits


def _shown_hits() -> list[dict]:
    now = time.time()
    return [h for h in _held if _enabled.get(h.get("name"), True) and h.get("until", 0) > now]


def _annotate(frame: np.ndarray, hits: list[dict]) -> bytes:
    out = frame.copy()
    h, w = out.shape[:2]
    thick = max(3, int(round(min(h, w) / 240)))
    font = max(0.6, min(h, w) / 1000)
    ft = max(2, thick - 1)
    for item in hits:
        x1, y1, x2, y2 = item.get("x1", 0), item.get("y1", 0), item.get("x2", 0), item.get("y2", 0)
        col = color_for(item["name"])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
        label = f"{item['name']} {item['conf']:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, ft)
        ty = max(th + 10, y1)
        cv2.rectangle(out, (x1, ty - th - 10), (x1 + tw + 10, ty), col, -1)
        cv2.putText(out, label, (x1 + 5, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), ft)
    hud = "  ".join(f"{h['name']} {h['conf']:.0%}" for h in hits) or "no detections"
    cv2.rectangle(out, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(out, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])
    return buf.tobytes() if ok else b""


def detect(frame: np.ndarray):
    frame = _resize(frame)
    with _lock:
        hz = _models["hazards"].predict(frame, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
        pp = _models["ppe"].predict(frame, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
    hits = []
    for result in (hz, pp):
        names = result.names
        if result.boxes is None:
            continue
        for box in result.boxes:
            name = names.get(int(box.cls[0]), "?")
            if not _enabled.get(name, True):
                continue
            conf = float(box.conf[0])
            if conf < MIN_CONF.get(name, 0.22):
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if name == "Fire" and not _accept_fire(frame, x1, y1, x2, y2):
                continue
            hits.append({
                "name": name,
                "conf": round(conf, 3),
                "alert": name in HAZARD_ALERTS or name in PPE_ALERTS,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })
    hits.extend(_color_fire_hits(frame))
    held = _hold_hits(_merge_hits(hits))
    shown = [h for h in held if _enabled.get(h["name"], True)]
    return _annotate(frame, shown), shown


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
                print("rtsp ok")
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
        _live.update(ok=True, msg="live Tapo → both models")
        fail = 0
        while True:
            if not cap.grab():
                fail += 1
                if fail > 40:
                    break
                time.sleep(0.02)
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                fail += 1
                if fail > 40:
                    break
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
            jpg, hits = detect(frame)
            _live.update(jpg=jpg, hits=hits, ok=True, msg="live Tapo → both models")
        except Exception as e:
            print("detect error", e)
            time.sleep(0.05)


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
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-SafeVision-Token")
        self.end_headers()

    def _ingest_ok(self) -> bool:
        if not INGEST_TOKEN:
            return True
        return self.headers.get("X-SafeVision-Token", "") == INGEST_TOKEN

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/ingest":
            if not self._ingest_ok():
                self.send_error(401, "bad token")
                return
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                self.send_error(400, "not an image")
                return
            preview = _resize(frame)
            jpg = _annotate(preview, _shown_hits())
            if jpg:
                _live.update(jpg=jpg, ok=True, msg="live Pi camera → GPU")
            global _pending_frame
            with _pending_lock:
                _pending_frame = frame
            payload = json.dumps({"ok": True, "hits": _live["hits"]}).encode()
            self._send(200, payload, "application/json")
            return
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
                            _drop_held(name)
            elif "all" in body:
                on = bool(body["all"])
                for name in ALL_CLASSES:
                    _enabled[name] = on
                if not on:
                    _drop_held()
            elif "name" in body:
                name = str(body["name"])
                if name in _enabled:
                    _enabled[name] = bool(body.get("on", True))
                    if not _enabled[name]:
                        _drop_held(name)
            payload = json.dumps({"enabled": dict(_enabled)}).encode()
            self._send(200, payload, "application/json")
            threading.Thread(target=_sync_frigate, daemon=True).start()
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


def _sync_frigate() -> None:
    track = [c for c in HAZARD_CLASSES if _enabled.get(c)]
    if not track:
        track = ["Person"]
    body = json.dumps({
        "requires_restart": 0,
        "config_data": {"objects": {"track": track}},
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:5000/api/config/set",
        data=body,
        method="PUT",
        headers={"Content-Type": "application/json", "X-CSRF-TOKEN": "1"},
    )
    try:
        urllib.request.urlopen(req, timeout=4).read()
    except Exception as e:
        print("frigate sync", e)


def ingest_loop():
    global _pending_frame
    while True:
        with _pending_lock:
            frame = _pending_frame
            _pending_frame = None
        if frame is None:
            time.sleep(0.01)
            continue
        try:
            jpg, hits = detect(frame)
            _live.update(jpg=jpg, hits=hits, ok=True, msg="live Pi camera → GPU")
        except Exception as e:
            print("ingest detect", e)


def main():
    load_models()
    if INGEST_ONLY:
        threading.Thread(target=ingest_loop, name="ingest", daemon=True).start()
        print("ingest-only: waiting for Pi frames on POST /ingest")
    else:
        threading.Thread(target=grabber_loop, name="grab", daemon=True).start()
        threading.Thread(target=detector_loop, name="det", daemon=True).start()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    httpd.request_queue_size = 128
    httpd.daemon_threads = True
    print(f"SafeVision demo http://0.0.0.0:{PORT} (Frigate stays on :5000)")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
