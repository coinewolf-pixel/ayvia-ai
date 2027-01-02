"""Learned line-art coloring pages.

Primary path: Informative Drawings on CPU, then threshold / cleanup / print
scale. Inference runs locally when torch and weights exist; otherwise the
AYVIA process asks sd_node ``POST /lineart``. The deterministic photo-ops
pipeline stays as the fallback when the model cannot run.
"""
from __future__ import annotations

import base64
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PRINT_SIDE = 2200

PRESETS = {
    "simple": dict(hard=200, adapt_slack=12, speck=18, min_span=12, close=2, line=3, bg=True),
    "normal": dict(hard=204, adapt_slack=16, speck=10, min_span=8, close=2, line=2, bg=False),
    "detailed": dict(hard=218, adapt_slack=18, speck=5, min_span=6, close=1, line=2, bg=False),
}


def _cv2_np():
    import cv2
    import numpy as np

    return cv2, np


def _load_lineart_mod():
    if "ayvia_lineart" in sys.modules:
        return sys.modules["ayvia_lineart"]
    path = ROOT / "image_node" / "lineart.py"
    spec = importlib.util.spec_from_file_location("ayvia_lineart", path)
    if spec is None or spec.loader is None:
        raise ImportError("lineart module missing")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ayvia_lineart"] = mod
    spec.loader.exec_module(mod)
    return mod


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def local_weights_ready() -> bool:
    try:
        return bool(_load_lineart_mod().weights_ready())
    except Exception:
        return False


def _sd_url() -> str:
    return (os.getenv("SD_NODE_URL") or "http://127.0.0.1:7860").rstrip("/")


def _encode_png_gray(gray) -> bytes:
    cv2, _np = _cv2_np()
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("lineart png encode failed")
    return buf.tobytes()


def _decode_gray(raw: bytes):
    cv2, np = _cv2_np()
    arr = np.frombuffer(raw, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("cannot decode lineart map")
    return gray


def _local_infer(bgr, detail: str) -> dict | None:
    if not torch_available() or not local_weights_ready():
        return None
    mod = _load_lineart_mod()
    return mod.infer_lineart(bgr, detail=detail)


def _remote_infer(bgr, detail: str) -> dict | None:
    if (os.getenv("LINEART_REMOTE") or "1").strip() == "0":
        return None
    cv2, _np = _cv2_np()
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return None
    payload = {
        "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "detail": detail,
        "long_side": 1024,
    }
    timeout = 90.0
    try:
        timeout = float(os.getenv("LINEART_TIMEOUT", "90"))
    except Exception:
        timeout = 90.0
    try:
        import httpx

        response = httpx.post(_sd_url() + "/lineart", json=payload, timeout=timeout)
    except Exception:
        return None
    if response.status_code != 200:
        return None
    ctype = (response.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        data = response.json()
        raw_b64 = str(data.get("image_b64") or "")
        if not raw_b64:
            return None
        gray = _decode_gray(base64.b64decode(raw_b64))
        return {
            "gray": gray,
            "model": data.get("model") or "sd-node-lineart",
            "kind": data.get("kind") or "",
            "seconds": data.get("seconds"),
            "rss_mb": data.get("rss_mb"),
            "source": "sd-node",
        }
    gray = _decode_gray(response.content)
    return {"gray": gray, "model": "sd-node-lineart", "source": "sd-node"}


def line_map_to_page(gray, detail: str = "normal", line_weight: int | None = None, print_side: int = PRINT_SIDE):
    """Turn a line-art map into a printable black-on-white coloring page."""
    cv2, np = _cv2_np()
    detail = (detail or "normal").strip().lower()
    if detail not in PRESETS:
        detail = "normal"
    cfg = dict(PRESETS[detail])
    if line_weight:
        cfg["line"] = max(1, int(line_weight))
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < 127.0:
        gray = 255 - gray
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    strong = (blur < int(cfg["hard"])).astype(np.uint8)
    adapt = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        5 if detail != "simple" else 7,
    )
    slack = int(cfg["adapt_slack"])
    faint = ((adapt > 0) & (blur < min(236, int(cfg["hard"]) + slack))).astype(np.uint8)
    touch = cv2.dilate(strong, np.ones((3, 3), np.uint8), iterations=1)
    ink = np.maximum(strong, (faint & touch))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    h, w = ink.shape
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        span = max(int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        if area < int(cfg["speck"]) or span < int(cfg["min_span"]):
            continue
        if cfg["bg"]:
            ys, xs = np.where(cc == i)
            mean = float(blur[ys, xs].mean()) if len(xs) else 255.0
            if mean > 198 and span < 0.10 * max(h, w) and area < 0.0018 * h * w:
                continue
        keep[cc == i] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, kernel, iterations=int(cfg["close"]))
    weight = int(cfg["line"])
    if weight > 1:
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (weight, weight)))
    scale = print_side / float(max(h, w))
    tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    big = cv2.resize(keep * 255, (tw, th), interpolation=cv2.INTER_CUBIC)
    page = np.where(big > 96, 0, 255).astype(np.uint8)
    return cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)


def coloring_from_lineart(
    image_input: Any,
    detail: str = "normal",
    line_weight: int | None = None,
) -> dict | None:
    """Return a coloring-page result, or None so the caller can fall back."""
    if (os.getenv("LINEART_DISABLE") or "").strip() == "1":
        return None
    import photo_ops

    detail = (detail or "normal").strip().lower()
    if detail not in PRESETS:
        detail = "normal"
    bgr = photo_ops._as_bgr(image_input)
    inferred = None
    source = ""
    try:
        inferred = _local_infer(bgr, detail)
        if inferred is not None:
            source = "local"
    except Exception:
        inferred = None
    if inferred is None:
        try:
            inferred = _remote_infer(bgr, detail)
            if inferred is not None:
                source = inferred.get("source") or "sd-node"
        except Exception:
            inferred = None
    if not inferred or inferred.get("gray") is None:
        return None
    gray = inferred["gray"]
    page = line_map_to_page(gray, detail=detail, line_weight=line_weight)
    ink_frac = float((page[:, :, 0] < 20).mean())
    if ink_frac < 0.004 or ink_frac > 0.55:
        return None
    out = photo_ops._encode_png(page)
    faces = 0
    try:
        faces = len(photo_ops.detect_faces(photo_ops._resize_max(bgr, 960)))
    except Exception:
        faces = 0
    out.update(
        {
            "engine": "photo-ops-coloring",
            "detail": detail,
            "faces": faces,
            "isolated": False,
            "lineart": True,
            "lineart_model": inferred.get("model") or "",
            "lineart_source": source,
            "lineart_seconds": inferred.get("seconds"),
            "answer": "Раскраска готова.",
        }
    )
    return out
