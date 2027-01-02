from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import media
import photo_ops
from tests.conftest import register
from tests.test_async_image_edit import _wait_task

ROOT = Path(__file__).resolve().parent.parent


def _rgb_png(width: int = 240, height: int = 320, color=(40, 90, 160)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _decode(result: dict) -> np.ndarray:
    arr = np.frombuffer(result["bytes"], dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert bgr is not None
    return bgr


def test_coloring_page_is_binary_print_resolution():
    raw = _rgb_png(320, 420, (30, 80, 140))
    # Add a lighter blob so the page is not a single empty field.
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    cv2.circle(bgr, (160, 180), 70, (40, 180, 220), -1)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    out = photo_ops.photo_to_coloring(buf.tobytes(), detail="normal")
    page = _decode(out)
    assert max(page.shape[:2]) <= 2200
    assert max(page.shape[:2]) >= 320
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    mid = float(((gray > 20) & (gray < 235)).mean())
    assert mid < 0.02
    assert set(np.unique(gray)).issubset({0, 255}) or mid < 0.02
    assert out["engine"] == "photo-ops-coloring"
    simple = photo_ops.photo_to_coloring(buf.tobytes(), detail="simple")
    detailed = photo_ops.photo_to_coloring(buf.tobytes(), detail="detailed")
    assert simple["detail"] == "simple"
    assert detailed["detail"] == "detailed"


def test_write_text_supports_armenian_russian_and_latin():
    raw = _rgb_png(480, 320, (20, 20, 20))
    samples = [
        "Բարև AYVIA",
        "Привет, это AYVIA!",
        "Hello from AYVIA",
        "Котик / Կատու / Cat",
    ]
    for text in samples:
        out = photo_ops.write_text_on_image(raw, text, position="bottom")
        page = _decode(out)
        assert page.shape[1] == 480
        # Overlay must change pixels versus the flat source.
        assert int(np.abs(page.astype(np.int16) - 20).sum()) > 500
        assert out["text"] == text
        assert out["engine"] == "photo-ops-text"


def test_coloring_text_is_hollow():
    page = photo_ops.photo_to_coloring(_rgb_png(300, 300, (200, 40, 40)), detail="simple")
    out = photo_ops.write_text_on_image(page["bytes"], "Раскрась", style="coloring")
    assert out["style"] == "coloring"
    bgr = _decode(out)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    assert float((gray >= 245).mean()) > 0.4


def test_face_protect_restores_original_face_pixels():
    src = np.zeros((180, 160, 3), np.uint8)
    src[:] = (40, 80, 120)
    src[40:140, 40:120] = (70, 110, 170)
    edited = np.full_like(src, (0, 0, 255))
    faces = [{
        "box": (40, 40, 120, 140),
        "lms": np.array([[60, 70], [100, 70], [80, 95], [65, 120], [95, 120]], np.float32),
        "score": 0.99,
    }]
    mask = photo_ops._face_protect_mask(src, faces)
    assert mask[90, 80] > 0.9
    composed = (
        src.astype(np.float32) * mask[:, :, None]
        + edited.astype(np.float32) * (1.0 - mask[:, :, None])
    )
    restored = np.clip(composed, 0, 255).astype(np.uint8)
    assert np.array_equal(restored[90, 80], src[90, 80])
    # Crown stays editable so a hat can be added.
    assert restored[20, 80, 2] > 200


def test_add_object_composites_without_calling_when_edit_supplied(monkeypatch):
    src = _rgb_png(160, 180, (30, 60, 90))
    edited = np.full((180, 160, 3), (0, 0, 255), np.uint8)
    monkeypatch.setattr(photo_ops, "detect_faces", lambda _bgr: [])
    out = photo_ops.add_object_to_photo(src, "add a hat", edited_bgr=edited)
    page = _decode(out)
    assert page[10, 10, 2] == 255
    assert out["faces_protected"] == 0


def test_intent_detection_russian_armenian_translit():
    assert photo_ops.detect_edit_intent("sdelay raskrasku", has_image=True)["op"] == "photo_to_coloring"
    assert photo_ops.detect_edit_intent("сделай раскраску", has_image=True)["detail"] == "normal"
    assert photo_ops.detect_edit_intent("простая раскраска", has_image=True)["detail"] == "simple"
    assert photo_ops.detect_edit_intent("подробная раскраска", has_image=True)["detail"] == "detailed"
    write = photo_ops.detect_edit_intent('napishi na nyom "Բարև"', has_image=True)
    assert write["op"] == "write_text_on_image"
    assert write["text"] == "Բարև"
    add = photo_ops.detect_edit_intent("dobav shapku", has_image=True)
    assert add["op"] == "add_object_to_photo"
    hy = photo_ops.detect_edit_intent("նկարիր ներկիր", has_image=True)
    assert hy["op"] == "photo_to_coloring"
    assert photo_ops.detect_edit_intent("опиши это фото", has_image=True) is None
    latest = photo_ops.latest_chat_image([
        {"role": "user", "content": [
            {"type": "text", "text": "вот"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ]},
        {"role": "assistant", "content": "вижу"},
    ])
    assert latest == "data:image/png;base64,abc"


def test_edit_endpoint_routes_coloring_without_sd(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def boom(*_a, **_k):
        raise AssertionError("sd-node edit must not run for coloring pages")

    monkeypatch.setattr(media, "edit_image", boom)
    raw = _data_url(_rgb_png())
    with TestClient(server.app) as client:
        user = register(client, "coloring@example.com", name="Color")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "color"}).json()["session"]["id"]
        queued = client.post(
            "/api/image/edit",
            headers=headers,
            json={
                "image": raw,
                "instruction": "sdelay raskrasku",
                "background": True,
                "session_id": sid,
                "chat_id": sid,
            },
        )
        assert queued.status_code == 200, queued.text
        done = _wait_task(queued.json()["task_id"], timeout=20)
        assert done["status"] == "done", done
        result = done.get("result") or {}
        assert result.get("engine") == "photo-ops-coloring"
        assert result.get("image_b64")


def test_assistant_reuses_latest_chat_photo_for_coloring(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setattr(media, "edit_image", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sd edit")))
    raw = _data_url(_rgb_png())
    with TestClient(server.app) as client:
        user = register(client, "reuse-photo@example.com", name="Reuse")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "reuse"}).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": "вот фото"},
                        {"type": "image_url", "image_url": {"url": raw}},
                    ]},
                    {"role": "assistant", "content": "вижу фото"},
                    {"role": "user", "content": "сделай раскраску"},
                ],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task"
        done = _wait_task(body["task_id"], timeout=20)
        assert done["status"] == "done", done
        assert (done.get("result") or {}).get("engine") == "photo-ops-coloring"


def test_plain_write_request_without_photo_stays_chat(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "план готов")
    with TestClient(server.app) as client:
        user = register(client, "write-plan@example.com", name="Plan")
        headers = user["headers"]
        r = client.post(
            "/assistant",
            headers=headers,
            json={"messages": [{"role": "user", "content": "напиши план обучения на неделю"}]},
        )
        assert r.status_code == 200, r.text
        assert r.json()["type"] == "chat"
        assert "план" in (r.json().get("answer") or "")


def test_sd_node_never_keeps_two_sdxl_pipelines():
    src = (ROOT / "image_node" / "sd_node.py").read_text(encoding="utf-8")
    assert "from_pipe" in src
    assert "OVStableDiffusionXLImg2ImgPipeline.from_pretrained" not in src
    assert "unloading OpenVINO before PyTorch /edit fallback" in src
    assert "unloading PyTorch fallback and restoring OpenVINO" in src
    assert "def _edit_max_side()" in src
    assert "return 1024 if DEVICE == \"cpu\"" in src
    assert "with _lock:" in src
    service = (ROOT / "deploy" / "ayvia-sd-node.service").read_text(encoding="utf-8")
    assert "MemoryHigh=15G" in service
    assert "MemoryMax=18G" in service
    dropin = (ROOT / "deploy" / "ayvia-sd-node.service.d" / "memory.conf").read_text(encoding="utf-8")
    assert "MemoryHigh=22G" in dropin
    assert "MemoryMax=24G" in dropin
    docs = (ROOT / "docs" / "SD_NODE_MEMORY.md").read_text(encoding="utf-8")
    assert "22G" in docs and "24G" in docs
    assert "Do not lower that live drop-in" in docs
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "isLocalPhotoOp" in js
    assert "lastChatImage" in js
    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    assert "app.js?v=20270101-3" in html
