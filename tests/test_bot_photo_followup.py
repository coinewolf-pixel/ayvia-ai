from __future__ import annotations

import bot_identity
from reply_guard import looks_like_fake_media_plan
from tests.conftest import register
from tests.test_async_image_edit import _wait_task
from tests.test_image_intent_routing import LIVE_BOT_PHOTO, _fake_generate

FOLLOWUPS = [
    "a vdushe est",
    "a v dushe",
    "а в душе есть?",
    "a v vannoy",
    "а в ванной",
    "eshche",
    "ещё",
    "a na plyazhe",
    "а на пляже",
]


def test_translit_followups_are_detected():
    for text in FOLLOWUPS:
        assert bot_identity.is_photo_followup(text) is True, text
    assert bot_identity.is_photo_followup("привет, как дела?") is False
    assert bot_identity.is_photo_followup("a kak dela") is False
    assert bot_identity.is_explicit_self_photo("a vdushe est") is False


def test_previous_self_photo_and_shower_scene():
    messages = [
        {"role": "user", "content": LIVE_BOT_PHOTO},
        {"role": "assistant", "content": "фото"},
        {"role": "user", "content": "a vdushe est"},
    ]
    assert bot_identity.previous_was_self_photo(messages, current_text="a vdushe est") is True
    scene = bot_identity.scene_from_request("a vdushe est").lower()
    assert "shower" in scene
    bath = bot_identity.scene_from_request("a v vannoy").lower()
    assert "bath" in bath or "bathroom" in bath
    assert bot_identity.wants_scene_change("a vdushe est") is True


def test_fake_generation_plan_is_detected():
    plan = (
        "План:\n1. Напишу видео-скрипт\n"
        "2. python generate_photo.py --prompt shower\n"
        "3. ffmpeg -i in.mp4 out.mp4"
    )
    assert looks_like_fake_media_plan(plan) is True
    assert looks_like_fake_media_plan("Привет, как дела?") is False


def test_bot_followup_routes_to_self_photo(iso_env, monkeypatch):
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
        user = register(client, "followup-photo@example.com", name="Follow")
        headers = user["headers"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={
                "name": "Liit",
                "gender": "female",
                "appearance_prompt": "long dark hair, green eyes",
                "photo_seed": 515151,
            },
        ).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Liit", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        first = client.post(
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
        assert first.status_code == 200, first.text
        assert first.json()["type"] == "task"
        _wait_task(first.json()["task_id"])

        for phrase in ("a vdushe est", "a v vannoy", "eshche", "a na plyazhe"):
            queued = client.post(
                "/assistant",
                headers=headers,
                json={
                    "messages": [
                        {"role": "user", "content": LIVE_BOT_PHOTO},
                        {"role": "assistant", "content": "вот фото"},
                        {"role": "user", "content": phrase},
                    ],
                    "session_id": sid,
                    "chat_id": sid,
                    "bot_id": bot["bot_id"],
                    "background": True,
                },
            )
            assert queued.status_code == 200, queued.text
            body = queued.json()
            assert body["type"] == "task", (phrase, body)
            payload = body["task"]["payload"]
            assert payload.get("self_photo") is True, phrase
            assert payload.get("seed") == 515151, phrase
            prompt = (payload.get("prompt") or "").lower()
            assert "liit" in prompt
            assert "long dark hair" in prompt
            if "dush" in phrase:
                assert "shower" in prompt
            if "vannoy" in phrase:
                assert "bath" in prompt
            if "plyazh" in phrase:
                assert "beach" in prompt or "plyazh" in prompt or "пляж" in prompt

        api = client.post(
            f"/bots/{user['user_id']}/{bot['bot_id']}/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "a vdushe est"}]},
        )
        assert api.status_code == 200, api.text
        api_body = api.json()
        assert api_body["type"] == "task", api_body
        assert api_body["task"]["payload"].get("self_photo") is True
        assert "shower" in (api_body["task"]["payload"].get("prompt") or "").lower()


def test_fake_plan_after_photo_routes_to_real_tool(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import media
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    fake = (
        "Сейчас сделаю по шагам.\n"
        "1. Видео-скрипт\n"
        "python generate_photo.py --prompt shower\n"
        "ffmpeg -i clip.mp4 out.mp4"
    )
    monkeypatch.setattr("bots_manager.chat_as_bot", lambda *_a, **_k: fake)

    with TestClient(server.app) as client:
        user = register(client, "fake-plan@example.com", name="Guard")
        headers = user["headers"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={"name": "Liit", "appearance_prompt": "short hair", "photo_seed": 77},
        ).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Liit", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        first = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "пришли своё фото"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert first.json()["type"] == "task"
        _wait_task(first.json()["task_id"])

        # Phrase is not a follow-up detector hit, but the model invented a photo plan
        # after a self-photo. The guard must still call the real generator.
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [
                    {"role": "user", "content": "пришли своё фото"},
                    {"role": "assistant", "content": "фото"},
                    {"role": "user", "content": "sdelai video v dushe"},
                ],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task", body
        assert body["task"]["payload"].get("self_photo") is True
        assert "generate_photo.py" not in str(body)
