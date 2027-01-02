from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import coloring_lineart
import photo_ops

ROOT = Path(__file__).resolve().parent.parent


def _rgb_png(width: int = 240, height: int = 180, color=(40, 90, 160)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_line_map_to_page_is_binary_print_size():
    gray = np.full((320, 480), 245, np.uint8)
    cv2.rectangle(gray, (40, 30), (200, 260), 40, 3)
    cv2.circle(gray, (340, 150), 50, 30, 3)
    page = coloring_lineart.line_map_to_page(gray, detail="normal")
    assert max(page.shape[:2]) == 2200
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    mid = float(((g > 20) & (g < 235)).mean())
    assert mid < 0.02
    assert float((g < 20).mean()) > 0.005
    simple = coloring_lineart.line_map_to_page(gray, detail="simple")
    detailed = coloring_lineart.line_map_to_page(gray, detail="detailed")
    assert simple.shape == page.shape
    assert detailed.shape == page.shape


def test_line_map_inverts_white_lines_on_black():
    gray = np.zeros((120, 160), np.uint8)
    cv2.line(gray, (10, 10), (140, 100), 240, 2)
    page = coloring_lineart.line_map_to_page(gray, detail="normal")
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    assert float((g > 245).mean()) > 0.7
    assert float((g < 20).mean()) > 0.005


def test_coloring_falls_back_when_lineart_disabled(monkeypatch):
    monkeypatch.setenv("LINEART_DISABLE", "1")
    out = photo_ops.photo_to_coloring(_rgb_png(), detail="normal")
    assert out["engine"] == "photo-ops-coloring"
    assert not out.get("lineart")
    page = cv2.imdecode(np.frombuffer(out["bytes"], np.uint8), cv2.IMREAD_COLOR)
    assert page is not None
    assert max(page.shape[:2]) <= 2200


def test_coloring_falls_back_when_lineart_returns_none(monkeypatch):
    monkeypatch.setattr(coloring_lineart, "coloring_from_lineart", lambda *a, **k: None)
    out = photo_ops.photo_to_coloring(_rgb_png(200, 200, (200, 40, 40)), detail="simple")
    assert out["engine"] == "photo-ops-coloring"
    assert out["detail"] == "simple"


def test_fetch_script_and_sd_node_lineart_endpoint():
    script = (ROOT / "deploy" / "fetch-lineart-models.sh").read_text(encoding="utf-8")
    assert "hf_hub_download" in script
    assert "lllyasviel/Annotators" in script
    assert "sk_model.pth" in script
    assert "sk_model2.pth" in script
    sd = (ROOT / "image_node" / "sd_node.py").read_text(encoding="utf-8")
    assert 'self.path == "/lineart"' in sd
    assert "infer_lineart" in sd
    install = (ROOT / "deploy" / "install-sd-node.sh").read_text(encoding="utf-8")
    assert "lineart.py" in install
    assert "fetch-lineart-models.sh" in install
    update = (ROOT / "update.sh").read_text(encoding="utf-8")
    assert "lineart.py" in update
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "torch" not in req


def test_lineart_module_finds_local_weights_or_reports_missing():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ayvia_lineart_test", ROOT / "image_node" / "lineart.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = mod.status()
    assert "ok" in status
    assert mod.choose_kind("simple") == "fine"
    fine = ROOT / "assets" / "models" / "lineart" / "sk_model.pth"
    if fine.is_file():
        assert mod.weights_ready()
        bgr = np.zeros((96, 128, 3), np.uint8)
        bgr[:] = (30, 80, 140)
        cv2.circle(bgr, (64, 48), 24, (20, 20, 20), -1)
        out = mod.infer_lineart(bgr, detail="normal", long_side=128)
        assert out["gray"].ndim == 2
        assert out["model"] == "sk_model.pth"
        assert out["seconds"] >= 0
