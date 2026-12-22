"""Load KEY=VALUE pairs from deployment/credentials.env into os.environ."""
from __future__ import annotations

import os
from pathlib import Path


def load_credentials() -> None:
    path = Path(__file__).with_name("credentials.env")
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
