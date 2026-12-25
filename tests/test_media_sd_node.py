from __future__ import annotations
from unittest.mock import MagicMock

import media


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


def test_generate_uses_sd_node_only(iso_env, monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        assert "pollinations" not in url
        assert "fal.run" not in url
        assert ":8188" not in url
        assert url.endswith("/generate")
        return _Resp(b"\x89PNG" + b"x" * 80)

    client = MagicMock()
    client.post.side_effect = fake_post
    monkeypatch.setattr(media, "_http", lambda: client)
    monkeypatch.setattr(media, "_enhance_prompt", lambda p: p)

    out = media.generate_image("рыжий кот на окне", enhance=False, seed=99)
    assert out["engine"] == "sd-node-7860"
    assert out["image_b64"]
    assert calls and calls[0]["json"]["seed"] == 99
    assert 4 <= int(calls[0]["json"]["steps"]) <= 8
    assert 1.0 <= float(calls[0]["json"]["cfg"]) <= 2.5
    assert float(calls[0]["timeout"]) >= 600


def test_named_model_routes_to_edit_when_reference_exists(iso_env, monkeypatch):
    import base64
    import named_photo_models as npm

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    uid = "user_media"
    m = npm.create_model(uid, "Anna", appearance="рыжие волосы", seed=777)
    npm.add_ref(uid, m["id"], base64.b64encode(png).decode())

    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json})
        return _Resp(b"\x89PNG" + b"y" * 80)

    client = MagicMock()
    client.post.side_effect = fake_post
    monkeypatch.setattr(media, "_http", lambda: client)
    monkeypatch.setattr(media, "_enhance_prompt", lambda p: p)

    out = media.generate_image("фото Anna в парке", enhance=False, account_id=uid)
    assert out["engine"] == "sd-node-7860-edit"
    assert calls and calls[0]["url"].endswith("/edit")
    assert calls[0]["json"]["seed"] == 777
    assert calls[0]["json"]["image_b64"]
    assert out.get("photo_model") == "Anna"


def test_generate_does_not_fall_back_when_sd_node_down(iso_env, monkeypatch):
    client = MagicMock()
    client.post.side_effect = RuntimeError("connection refused")
    monkeypatch.setattr(media, "_http", lambda: client)
    monkeypatch.setattr(media, "_enhance_prompt", lambda p: p)
    try:
        media.generate_image("кот", enhance=False)
        assert False, "expected failure"
    except RuntimeError as e:
        assert "sd-node" in str(e)
        assert "pollinations" not in str(e).lower()
        assert "comfy" not in str(e).lower()
