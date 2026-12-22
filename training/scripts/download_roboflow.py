#!/usr/bin/env python3
"""Download PPE and cigarette datasets from Roboflow (YOLOv11 format)."""
import os
import sys
from pathlib import Path

from roboflow import Roboflow

TRAINING_ROOT = Path(__file__).resolve().parents[1]
DATASETS = TRAINING_ROOT / "datasets"


def main() -> None:
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        print("Set ROBOFLOW_API_KEY in the environment.", file=sys.stderr)
        sys.exit(1)

    rf = Roboflow(api_key=api_key)
    DATASETS.mkdir(parents=True, exist_ok=True)

    print("Downloading PPE (construction-site-safety)...")
    ppe = (
        rf.workspace("roboflow-universe-projects")
        .project("construction-site-safety")
        .version(27)
        .download("yolov11", location=str(DATASETS / "ppe"))
    )
    print("PPE done:", ppe.location)

    print("Downloading cigarette detection...")
    cig = (
        rf.workspace("firstproject-cim81")
        .project("cigarette_detection-pdmeh")
        .version(1)
        .download("yolov11", location=str(DATASETS / "cigarette"))
    )
    print("Cigarette done:", cig.location)


if __name__ == "__main__":
    main()