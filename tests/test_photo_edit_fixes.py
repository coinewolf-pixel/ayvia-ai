from __future__ import annotations
import base64
import io
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

import media
import prompt_lang
from image_prep import normalize_image_data_url
from tests.conftest import register
from tests.test_async_image_edit import _PNG_B64, _wait_task

ROOT = Path(__file__).resolve().parent.parent


def _jpeg_data_url(width: int, height: int, quality: int = 92) -> str:
    im = Image.new("RGB", (width, height), (40, 80, 120))
    px = im.load()
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            px[x, y] = ((x * 11) % 256, (y * 5) % 256, (x + y) % 256)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class _Resp:
    def __init__(self, content: bytes, status: int = 200, ctype: str = "image/png"):
        self.content = content
        self.status_code = status
        self.headers = {"content-type": ctype}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")

    def json(self):
        return {}


def test_translate_russian_and_translit_edit_prompts():
    glasses = prompt_lang.translate_photo_text("naden achki")
    assert "glasses" in glasses
    assert "put" in glasses or "wearing" in glasses
    assert "glasses" in prompt_lang.translate_photo_text("надень очки")
    assert "glasses" in prompt_lang.translate_photo_text("ochki naden")
    bg = prompt_lang.translate_photo_text("uberi fon")
    assert "background" in bg
    suit = prompt_lang.translate_photo_text("sdelay v kostyume")
    assert "suit" in suit
    gen = prompt_lang.build_generate_prompt("devushka v ochkah")
    assert "woman" in gen and "glasses" in gen
    edit = prompt_lang.build_edit_prompt("naden achki")
    assert "glasses" in edit
    assert "same face" in edit
    assert prompt_lang.edit_strength("naden achki") >= 0.58
    assert prompt_lang.translation_keeps_request("naden achki", edit)


def test_edit_image_sends_english_glasses_prompt_and_stronger_denoise(iso_env, monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        assert url.endswith("/edit")
        return _Resp(b"\x89PNG" + b"glasses-edit-" + b"x" * 40)

    client = MagicMock()
    client.post.side_effect = fake_post
    monkeypatch.setattr(media, "_http", lambda: client)
    monkeypatch.setattr(media, "chat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("llm down")))

    out = media.edit_image("data:image/png;base64," + _PNG_B64, "naden achki", seed=7)
    assert out["engine"] == "sd-node-7860-edit"
    assert calls
    payload = calls[0]["json"]
    prompt = (payload.get("prompt") or "").lower()
    assert "glasses" in prompt
    assert "naden" not in prompt
    assert "same face" in prompt or "same person" in prompt
    assert float(payload.get("denoise") or 0) >= 0.58
    assert 4 <= int(payload.get("steps") or 0) <= 8
    assert 1.0 <= float(payload.get("cfg") or 0) <= 2.5


def test_generate_translates_translit_before_sd_node(iso_env, monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json})
        return _Resp(b"\x89PNG" + b"y" * 80)

    client = MagicMock()
    client.post.side_effect = fake_post
    monkeypatch.setattr(media, "_http", lambda: client)
    monkeypatch.setattr(media, "_enhance_prompt", lambda p: p)

    media.generate_image("devushka v ochkah", enhance=False, seed=3)
    prompt = (calls[0]["json"].get("prompt") or "").lower()
    assert "glasses" in prompt
    assert "devushka" not in prompt


def test_normalize_large_photo_fits_under_nginx_limit():
    raw = _jpeg_data_url(2200, 2800, quality=95)
    assert len(raw) > 200_000
    out = normalize_image_data_url(raw)
    assert out.startswith("data:image/jpeg;base64,")
    assert len(out) <= 700_000
    assert len(out) < len(raw) or len(raw) < 700_000


def test_attach_image_short_prompt_and_large_photo_queue(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def fake_edit(image, instruction, seed=None, account_id=None, photo_model_id=None):
        return {
            "image_b64": base64.b64encode(b"\x89PNG" + b"edited-" + b"x" * 40).decode(),
            "mime": "image/png",
            "engine": "sd-node-7860-edit",
            "prompt": instruction,
            "type": "image",
        }

    monkeypatch.setattr(media, "edit_image", fake_edit)

    with TestClient(server.app) as client:
        user = register(client, "queue-sexy@example.com", name="Queue")
        headers = user["headers"]
        sess = client.post("/chats", headers=headers, json={"title": "photo"}).json()["session"]
        sid = sess["id"]

        small = client.post(
            "/api/image/edit",
            headers=headers,
            json={
                "image": "data:image/png;base64," + _PNG_B64,
                "instruction": "sexy",
                "background": True,
                "session_id": sid,
                "chat_id": sid,
            },
        )
        assert small.status_code == 200, small.text
        body = small.json()
        assert body["type"] == "task"
        assert body["task"]["kind"] == "image_edit"
        assert body["task_id"]
        done = _wait_task(body["task_id"])
        assert done["status"] == "done", done

        large_src = _jpeg_data_url(2400, 3000, quality=95)
        large = client.post(
            "/api/image/edit",
            headers=headers,
            json={
                "image": large_src,
                "instruction": "sexy",
                "background": True,
                "session_id": sid,
                "chat_id": sid,
            },
        )
        assert large.status_code == 200, large.text
        large_id = large.json()["task_id"]
        stored = client.get(f"/tasks/{user['user_id']}/{large_id}", headers=headers)
        assert stored.status_code == 200
        # в публичном payload картинка скрыта, но задача должна быть принята
        assert stored.json()["task"]["kind"] == "image_edit"
        done_large = _wait_task(large_id)
        assert done_large["status"] == "done", done_large

        bad = client.post(
            "/api/image/edit",
            headers=headers,
            json={
                "image": "data:image/png;base64,@@@@",
                "instruction": "sexy",
                "background": True,
                "session_id": sid,
            },
        )
        assert bad.status_code == 400
        assert "фото" in (bad.json().get("detail") or "").lower() or "изображ" in (bad.json().get("detail") or "").lower()


def test_chat_history_hides_internal_photo_tags(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import chat_persist as cp
    import server

    def fake_edit(image, instruction, seed=None, account_id=None, photo_model_id=None):
        return {
            "image_b64": base64.b64encode(b"\x89PNG" + b"clean-caption-" + b"x" * 40).decode(),
            "mime": "image/png",
            "engine": "sd-node-7860-edit",
            "prompt": instruction,
            "type": "image",
        }

    monkeypatch.setattr(media, "edit_image", fake_edit)

    with TestClient(server.app) as client:
        user = register(client, "caption@example.com", name="Caption")
        headers = user["headers"]
        uid = user["user_id"]
        sid = client.post("/chats", headers=headers, json={"title": "cap"}).json()["session"]["id"]
        queued = client.post(
            "/api/image/edit",
            headers=headers,
            json={
                "image": "data:image/png;base64," + _PNG_B64,
                "instruction": "naden achki",
                "background": True,
                "session_id": sid,
                "chat_id": sid,
            },
        )
        assert queued.status_code == 200, queued.text
        done = _wait_task(queued.json()["task_id"])
        assert done["status"] == "done", done
        chat = client.get(f"/chats/{uid}/{sid}", headers=headers).json()
        assistant = [m for m in chat["messages"] if m["role"] == "assistant"][-1]
        content = str(assistant.get("content") or "")
        assert "[фото:" not in content
        assert "image_edit" not in content
        assert "naden achki" in content
        stored = cp.load_messages(sid)
        assert all("[фото:" not in str(m.get("content") or "") for m in stored)

        js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        assert "visibleCaption" in js
        assert "[фото:" in js
        assert "compressDataUrl" in js
        assert "фото слишком большое" in js
        html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
        assert "app.js?v=20261225-10" in html
