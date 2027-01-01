from __future__ import annotations

from pathlib import Path

import media
import router
from tests.conftest import register

ROOT = Path(__file__).resolve().parent.parent

DESCRIPTIVE_EN = (
    "Tall woman with long wavy black hair, pale skin, pressed against a dark wall, "
    "one leg raised high, short leather skirt, looking at the camera, "
    "dramatic side lighting, 8k"
)


def test_descriptive_english_prompt_is_image_intent():
    assert router.classify(DESCRIPTIVE_EN) == "image"
    assert router.looks_like_image_prompt(DESCRIPTIVE_EN) is True
    assert router.classify("sexy pozes") == "image"
    assert router.classify("сделай фото кота") == "image"
    assert router.classify("cinematic portrait of a man in a wool coat, 85mm, soft lighting") == "image"


def test_conversational_questions_stay_chat():
    samples = [
        "What is 8k resolution in photography?",
        "How does dramatic lighting work in cinema?",
        "Tell me about a tall woman with long hair in that novel",
        "Can you explain photorealistic rendering?",
        "что такое боке в фотографии?",
        "что такое фото?",
        "I saw a woman with long wavy hair yesterday",
        "looking good today",
        "напиши план обучения на неделю",
    ]
    for text in samples:
        assert router.looks_like_image_prompt(text) is False, text
        assert router.classify(text) == "chat", text


def test_assistant_queues_descriptive_english_photo(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def boom_chat(*_a, **_k):
        raise AssertionError("chat/LLM must not run for descriptive image prompts")

    monkeypatch.setattr(server, "chat", boom_chat)
    monkeypatch.setattr(router, "_oa", boom_chat)

    with TestClient(server.app) as client:
        user = register(client, "intent-en@example.com", name="Intent")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "en"}).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": DESCRIPTIVE_EN}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task"
        assert body["task"]["kind"] == "image"
        assert body["task_id"]
        assert body["user_id"] == user["user_id"]


def test_assistant_chat_still_works_for_normal_questions(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "8k means 7680 pixels wide.")
    monkeypatch.setattr(router, "classify", lambda text: "chat")

    with TestClient(server.app) as client:
        user = register(client, "chat-q@example.com", name="Chat")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "q"}).json()["session"]["id"]
        r = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "What is 8k resolution in photography?"}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["type"] == "chat"
        assert "7680" in body["answer"]


def test_assistant_chat_error_is_json_not_connection_drop(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def slow_fail(*_a, **_k):
        raise TimeoutError("ollama busy")

    monkeypatch.setattr(server, "chat", slow_fail)
    monkeypatch.setattr(router, "classify", lambda text: "chat")

    with TestClient(server.app) as client:
        user = register(client, "chat-err@example.com", name="Err")
        r = client.post(
            "/assistant",
            headers=user["headers"],
            json={
                "messages": [{"role": "user", "content": "привет, как дела?"}],
                "background": True,
            },
        )
        assert r.status_code == 502
        assert "ошибка модели" in (r.json().get("detail") or "")


def test_english_generate_prompt_skips_llm_enhance(iso_env, monkeypatch):
    called = []

    def fake_chat(*_a, **_k):
        called.append(True)
        return "should not rewrite english prompts"

    monkeypatch.setattr(media, "chat", fake_chat)
    out = media._enhance_prompt(DESCRIPTIVE_EN)
    assert called == []
    assert "wavy black hair" in out.lower()
    assert "8k" not in out.lower()
    assert "dramatic side lighting" in out.lower()


def test_frontend_retries_chat_and_reports_timeout():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    assert "fetchRetry" in js
    assert "postAssistant" in js
    assert "readAssistantSse" in js
    assert "netErrText" in js
    assert "Сервер долго не отвечает" in js
    assert "95000" in js
    assert "app.js?v=20270101-1" in html
