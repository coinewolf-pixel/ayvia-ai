from __future__ import annotations

import sys

from tests.conftest import register
from tests.test_image_intent_routing import _fake_generate
from tests.test_standalone_image_prompt import RU_PROMPT


def test_text_to_image_works_when_cv2_missing(iso_env, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    for name in ("photo_ops", "coloring_pages", "face_trace"):
        sys.modules.pop(name, None)

    import photo_ops

    assert photo_ops.detect_edit_intent(RU_PROMPT, has_image=False) is None
    try:
        photo_ops.photo_to_coloring(b"not-an-image")
        raise AssertionError("coloring must fail without opencv")
    except RuntimeError as e:
        assert "opencv-python-headless" in str(e)

    from fastapi.testclient import TestClient
    import media
    import router
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("chat must not run")))
    monkeypatch.setattr(router, "_oa", lambda: (_ for _ in ()).throw(AssertionError("classify LLM must not run")))

    with TestClient(server.app) as client:
        user = register(client, "nocv2-image@example.com", name="NoCv")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "img"}).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": RU_PROMPT}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task", body
        assert body["task"]["kind"] == "image"
        assert "ModuleNotFoundError" not in queued.text
        assert "cv2" not in queued.text
