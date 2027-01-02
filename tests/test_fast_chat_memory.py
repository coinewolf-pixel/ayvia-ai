from __future__ import annotations

from pathlib import Path

import chat_persist as cp
from context_pack import overflow_summary, pack_messages
from tests.conftest import register

ROOT = Path(__file__).resolve().parent.parent


def test_full_session_history_is_loaded_for_llm(iso_env):
    uid = "user_full_hist"
    sid = None
    for i in range(90):
        sid = cp.record_turn(uid, sid, f"вопрос {i} секрет-{i}", f"ответ {i}")
    packed = cp.packed_for_llm(
        [{"role": "user", "content": "что было в начале?"}],
        uid,
        session_id=sid,
    )
    blob = " ".join(str(m.get("content")) for m in packed)
    assert "секрет-0" in blob
    assert "секрет-89" in blob
    assert "что было в начале?" in blob
    stored = cp.load_messages(sid, limit=0)
    assert len(stored) >= 180


def test_overflow_summary_keeps_early_and_late_turns():
    turns = [{"role": "user", "content": f"ранний факт ALPHA-{i}"} for i in range(8)]
    turns += [{"role": "assistant", "content": f"поздний факт OMEGA-{i}"} for i in range(8)]
    summary = overflow_summary(turns, max_chars=280)
    assert "ALPHA-0" in summary
    assert "OMEGA-7" in summary


def test_pack_messages_injects_real_overflow_not_fake_memory():
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(40):
        msgs.append({"role": "user", "content": ("длинный вопрос " + str(i) + " ") * 40})
        msgs.append({"role": "assistant", "content": ("длинный ответ " + str(i) + " ") * 40})
    packed = pack_messages(msgs, max_chars=4000, max_messages=8, max_msg_chars=200)
    blob = " ".join(str(m.get("content")) for m in packed)
    assert "Ранее в этом чате" in blob
    assert "длинный вопрос 0" in blob
    assert packed[-1]["role"] in ("user", "assistant")


def test_bot_memory_stays_isolated_with_long_history(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    captured = []

    def fake_chat(messages, * _a, **_k):
        captured.append(messages)
        return "помню только свой чат"

    monkeypatch.setattr(server, "chat", fake_chat)
    monkeypatch.setattr("ai_backend.chat", fake_chat)

    with TestClient(server.app) as client:
        user = register(client, "long-bot-mem@example.com", name="Long")
        headers = user["headers"]
        uid = user["user_id"]
        bot_a = client.post("/bots", headers=headers, json={"name": "Lina"}).json()["bot"]
        bot_b = client.post("/bots", headers=headers, json={"name": "Nika"}).json()["bot"]
        sid_a = client.post(
            "/chats", headers=headers, json={"title": "Lina", "bot_id": bot_a["bot_id"]}
        ).json()["session"]["id"]
        sid_b = client.post(
            "/chats", headers=headers, json={"title": "Nika", "bot_id": bot_b["bot_id"]}
        ).json()["session"]["id"]
        cp.record_turn(uid, sid_a, "меня зовут Лина-секрет", "запомнила Лина-секрет", bot_id=bot_a["bot_id"])
        cp.record_turn(uid, sid_b, "меня зовут Ника-секрет", "запомнила Ника-секрет", bot_id=bot_b["bot_id"])
        r = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "как меня зовут?"}],
                "session_id": sid_a,
                "chat_id": sid_a,
                "bot_id": bot_a["bot_id"],
            },
        )
        assert r.status_code == 200, r.text
        blob = " ".join(str(m.get("content")) for m in captured[-1])
        assert "Лина-секрет" in blob
        assert "Ника-секрет" not in blob


def test_assistant_stream_returns_sse_and_persists(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def fake_stream(messages, * _a, **_k):
        yield {"type": "token", "text": "Привет, "}
        yield {"type": "token", "text": "я на связи."}
        yield {"type": "done", "text": "Привет, я на связи."}

    monkeypatch.setattr("ai_backend.chat_stream", fake_stream)

    with TestClient(server.app) as client:
        user = register(client, "stream-chat@example.com", name="Stream")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "stream"}).json()["session"]["id"]
        r = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "привет"}],
                "session_id": sid,
                "chat_id": sid,
                "stream": True,
            },
        )
        assert r.status_code == 200, r.text
        assert "text/event-stream" in (r.headers.get("content-type") or "")
        body = r.text
        assert "event: token" in body
        assert "Привет, " in body
        assert "event: done" in body
        assert "я на связи" in body
        stored = cp.load_messages(sid)
        assert any(m["role"] == "assistant" and "на связи" in str(m.get("content")) for m in stored)


def test_health_reports_chat_and_sd_separately(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import core_api
    import server

    class _Resp:
        def __init__(self, code, text=""):
            self.status_code = code
            self.text = text
            self.content = text.encode("utf-8") if isinstance(text, str) else (text or b"")

        def json(self):
            import json as _json
            return _json.loads(self.text or "{}")

    def fake_get(url, timeout=None):
        if "11434" in str(url) or str(url).endswith("/api/tags"):
            return _Resp(200, '{"models":[]}')
        return _Resp(503, "sd down")

    import httpx
    monkeypatch.setattr(httpx, "get", fake_get)
    with TestClient(server.app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["chat_ok"] is True
        assert body["sd_node"]["ok"] is False


def test_get_chat_strips_base64_when_media_id_exists(iso_env):
    from fastapi.testclient import TestClient
    import media_store
    import server

    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    with TestClient(server.app) as client:
        user = register(client, "media-hist@example.com")
        headers = user["headers"]
        uid = user["user_id"]
        sid = client.post("/chats", headers=headers, json={"title": "img"}).json()["session"]["id"]
        saved = media_store.save_b64(uid, png, mime="image/png", session_id=sid)
        cp.append_message(sid, "user", "фото")
        cp.append_message(
            sid,
            "assistant",
            "[изображение]",
            extra={"image": True, "image_b64": png, "media_id": saved["id"], "mime": "image/png"},
        )
        chat = client.get(f"/chats/{uid}/{sid}", headers=headers).json()
        extra = (chat["messages"][-1].get("extra") or {})
        assert extra.get("media_id") == saved["id"]
        assert extra.get("media_url") == f"/media/{saved['id']}"
        assert "image_b64" not in extra
        raw = cp.load_messages(sid)[-1]["extra"]
        assert raw.get("image_b64") == png


def test_frontend_reconnect_and_compact_history_hooks():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    assert "messagesForRequest" in js
    assert "reconnectStudio" in js
    assert 'window.addEventListener("online"' in js
    assert "visibilitychange" in js
    assert "/media/" in js
    assert "chat_ok" in js
    assert "app.js?v=20270101-3" in html
    assert "stopBtn" in js
    assert "retryBtn" in js
