from __future__ import annotations

import bot_identity
import intent
import router
from tests.conftest import register
from tests.test_async_image_edit import _wait_task

LIVE_BOT_PHOTO = "Otprvlay tvai sexualualni fotki"
STUDIO_PORTRAIT = (
    "Сделай реалистичный студийный портрет молодой девушки с естественным освещением"
)
PHOTO_PHRASES = [
    LIVE_BOT_PHOTO,
    STUDIO_PORTRAIT,
    "prishli svoyu fotku",
    "sdelay selfi",
    "нарисуй аватар",
    "пришли своё фото",
    "скинь селфи",
    "otprav fotki",
    "pokaji foto",
    "skidivay fotku",
    "сделай портрет",
    "сгенерируй изображение",
    "send me your photos",
    "draw a portrait",
    "fotki",
    "селфи",
]
PLAIN_CHAT = [
    "привет, как дела?",
    "напиши план обучения на неделю",
    "What is 8k resolution in photography?",
    "что такое фото?",
    "что такое портрет?",
    "хочу красивую девушку можешь найти девушку",
]


def test_photo_phrases_classify_as_image_without_ollama(monkeypatch):
    calls = []

    def boom(*_a, **_k):
        calls.append(True)
        raise AssertionError("photo classify must not call the classify LLM")

    monkeypatch.setattr(router, "_oa", boom)
    router._classify_cache.clear()
    for text in PHOTO_PHRASES:
        assert intent.wants_photo_request(text) is True, text
        assert router.classify(text) == "image", text
    assert calls == []


def test_plain_chat_stays_chat_without_ollama(monkeypatch):
    calls = []

    def boom(*_a, **_k):
        calls.append(True)
        raise AssertionError("plain chat must not call the classify LLM")

    monkeypatch.setattr(router, "_oa", boom)
    router._classify_cache.clear()
    for text in PLAIN_CHAT:
        assert intent.wants_photo_request(text) is False, text
        assert router.classify(text) == "chat", text
    assert calls == []


def test_custom_bot_self_photo_phrases_are_self_requests():
    for text in (
        LIVE_BOT_PHOTO,
        "prishli svoyu fotku",
        "пришли своё фото",
        "скинь селфи",
        "sdelay selfi",
    ):
        assert bot_identity.classify_bot_photo_request(text) == "self", text
        assert bot_identity.is_explicit_self_photo(text) is True, text


def _fake_generate(calls):
    def fake_gen(prompt, enhance=True, seed=None, account_id=None, photo_model_id=None):
        calls.append(
            {
                "prompt": prompt,
                "seed": seed,
                "account_id": account_id,
                "photo_model_id": photo_model_id,
            }
        )
        return {
            "image_b64": "A" * 80,
            "mime": "image/png",
            "engine": "sd-node-7860",
            "prompt": prompt,
            "seed": seed,
        }

    return fake_gen


def test_studio_portrait_queues_image_on_assistant(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import media
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("chat must not run")))
    monkeypatch.setattr(router, "_oa", lambda: (_ for _ in ()).throw(AssertionError("classify LLM must not run")))

    with TestClient(server.app) as client:
        user = register(client, "portrait-main@example.com", name="Portrait")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "main"}).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": STUDIO_PORTRAIT}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task"
        assert body["task"]["kind"] == "image"
        done = _wait_task(body["task_id"])
        assert done["status"] == "done", done
        assert calls and calls[0]["account_id"] == user["user_id"]


def test_custom_bot_translit_photo_uses_bot_appearance(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import media
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("chat must not run")))
    monkeypatch.setattr(
        "bots_manager.chat_as_bot",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("bot chat must not run")),
    )

    with TestClient(server.app) as client:
        user = register(client, "liit-photo@example.com", name="LiitOwner")
        headers = user["headers"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={
                "name": "Liit",
                "gender": "male",
                "appearance_prompt": "short dark hair, light stubble",
                "photo_seed": 424242,
            },
        ).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Liit", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": LIVE_BOT_PHOTO}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task", body
        assert body["task"]["kind"] == "image"
        payload = body["task"]["payload"]
        assert payload.get("self_photo") is True
        assert payload.get("seed") == 424242
        prompt = payload.get("prompt") or ""
        assert "Liit" in prompt
        assert "short dark hair" in prompt
        done = _wait_task(body["task_id"])
        assert done["status"] == "done", done
        assert calls and calls[-1]["seed"] == 424242

        api_queued = client.post(
            f"/bots/{user['user_id']}/{bot['bot_id']}/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "пришли своё фото"}]},
        )
        assert api_queued.status_code == 200, api_queued.text
        api_body = api_queued.json()
        assert api_body["type"] == "task", api_body
        assert api_body["task"]["kind"] == "image"
        api_payload = api_body["task"]["payload"]
        assert api_payload.get("self_photo") is True
        assert api_payload.get("seed") == 424242
        assert "Liit" in (api_payload.get("prompt") or "")


def test_custom_bot_plain_chat_stays_text(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "Просто поболтаем.")
    monkeypatch.setattr("ai_backend.chat", lambda *_a, **_k: "Просто поболтаем.")
    monkeypatch.setattr("bots_manager.chat_as_bot", lambda *_a, **_k: "Просто поболтаем.")
    monkeypatch.setattr(router, "_oa", lambda: (_ for _ in ()).throw(AssertionError("classify LLM must not run")))

    with TestClient(server.app) as client:
        user = register(client, "bot-chat-plain@example.com", name="Talk")
        headers = user["headers"]
        bot = client.post("/bots", headers=headers, json={"name": "Liit"}).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Liit", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        r = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "привет, как дела?"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert r.status_code == 200, r.text
        assert r.json()["type"] == "chat"
        assert "поболтаем" in r.json()["answer"]

        api_chat = client.post(
            f"/bots/{user['user_id']}/{bot['bot_id']}/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "привет, как дела?"}]},
        )
        assert api_chat.status_code == 200, api_chat.text
        assert api_chat.json()["type"] == "chat"
        assert "поболтаем" in api_chat.json()["answer"]
