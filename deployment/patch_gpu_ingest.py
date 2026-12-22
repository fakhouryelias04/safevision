from pathlib import Path

p = Path("/root/safevision/deployment/demo_app.py")
t = p.read_text()
if 'path == "/ingest"' in t:
    print("already patched")
    raise SystemExit(0)
if "INGEST_ONLY" not in t:
    t = t.replace(
        'HOST, PORT = "0.0.0.0", 5001\n',
        'HOST, PORT = "0.0.0.0", 5001\n'
        'INGEST_ONLY = os.environ.get("SAFEVISION_INGEST_ONLY", "") == "1"\n'
        'INGEST_TOKEN = os.environ.get("SAFEVISION_INGEST_TOKEN", "safevision-ingest")\n',
        1,
    )
t = t.replace(
    'self.send_header("Access-Control-Allow-Headers", "Content-Type")',
    'self.send_header("Access-Control-Allow-Headers", "Content-Type, X-SafeVision-Token")',
    1,
)
old = '        if path != "/detect":\n            self.send_error(404)\n            return'
new = (
    '        if path == "/ingest":\n'
    '            got = self.headers.get("X-SafeVision-Token", "")\n'
    '            if INGEST_TOKEN and got != INGEST_TOKEN:\n'
    '                self.send_error(401, "bad token")\n'
    '                return\n'
    '            n = int(self.headers.get("Content-Length", "0"))\n'
    '            raw = self.rfile.read(n)\n'
    '            arr = np.frombuffer(raw, dtype=np.uint8)\n'
    '            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)\n'
    '            if frame is None:\n'
    '                self.send_error(400, "not an image")\n'
    '                return\n'
    '            jpg, hits = detect(frame)\n'
    '            _live.update(jpg=jpg, hits=hits, ok=True, msg="live Pi camera -> GPU")\n'
    '            self._send(200, json.dumps({"ok": True, "hits": hits}).encode(), "application/json")\n'
    '            return\n'
    '        if path != "/detect":\n'
    '            self.send_error(404)\n'
    '            return'
)
if old not in t:
    raise SystemExit("no detect anchor")
t = t.replace(old, new, 1)
oldm = (
    "    load_models()\n"
    '    threading.Thread(target=grabber_loop, name="grab", daemon=True).start()\n'
    '    threading.Thread(target=detector_loop, name="det", daemon=True).start()'
)
newm = (
    "    load_models()\n"
    "    if INGEST_ONLY:\n"
    '        print("ingest-only: waiting for Pi frames on POST /ingest")\n'
    "    else:\n"
    '        threading.Thread(target=grabber_loop, name="grab", daemon=True).start()\n'
    '        threading.Thread(target=detector_loop, name="det", daemon=True).start()'
)
if oldm not in t:
    raise SystemExit("no main anchor")
t = t.replace(oldm, newm, 1)
p.write_text(t)
print("patched ok")
