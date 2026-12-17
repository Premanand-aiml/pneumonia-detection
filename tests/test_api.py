#!/usr/bin/env python3
"""Smoke tests for the Pneumonia Predict AI API (standard library only).

Usage:
    python tests/test_api.py                       # tests http://localhost:8000
    python tests/test_api.py --url https://<host>  # tests a deployed instance
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import uuid
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "docs" / "samples"


def get_json(url: str, timeout: int = 120) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_file(url: str, path: Path, timeout: int = 180) -> dict:
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check(condition: bool, message: str) -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {message}")
    return condition


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    ok = True

    print(f"[1/3] GET {base}/health")
    health = get_json(f"{base}/health")
    ok &= check(health.get("status") == "ok", f"status = {health.get('status')}")
    ok &= check(bool(health.get("model_loaded")), f"model_loaded = {health.get('model_loaded')}")
    print(f"        clip_status = {health.get('clip_status')}")

    for index, (name, expected_positive) in enumerate(
        [("sample-pneumonia.jpeg", True), ("sample-normal.jpeg", False)], start=2
    ):
        path = SAMPLES / name
        print(f"[{index}/3] POST {base}/predict_dicom  ({name})")
        if not path.exists():
            print(f"  FAIL  missing sample {path}")
            ok = False
            continue
        try:
            body = post_file(f"{base}/predict_dicom", path)
        except urllib.error.HTTPError as exc:
            print(f"  FAIL  HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}")
            ok = False
            continue
        except Exception as exc:  # noqa: BLE001 - report any transport error
            print(f"  FAIL  {exc}")
            ok = False
            continue

        ok &= check(body.get("status") == "success", f"status = {body.get('status')}")
        ok &= check(len(body.get("predictions", {})) == 15, "15 disease labels returned")
        ok &= check(bool(body.get("heatmap")), "Grad-CAM heatmap returned")
        conf = float(body.get("pneumonia_confidence", 0.0))
        print(f"        pneumonia_confidence = {conf:.3f}, stage = {body.get('stage')}")
        if expected_positive:
            ok &= check(conf > 0.15, "pneumonia sample flagged positive (confidence > 0.15)")
        else:
            ok &= check(conf <= 0.15, "normal sample below pneumonia threshold")

    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
