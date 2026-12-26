from __future__ import annotations

from reply_guard import (
    LANGUAGE_RULE,
    RU_FALLBACK,
    contains_cjk,
    finalize_guarded_reply,
    guard_reply,
    prepare_image_messages,
    strip_cjk_leak,
)
from tests.conftest import register

# 1x1 JPEG
_TINY_JPEG = (
    "data:image/jpeg;base64,"
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////"
    "2wBDAf//////////////////////////////////////////////////////////////////////////////////////wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAb/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIQAxAAAAGcP//Z"
)

LEAKED = (
    "Привет, я на связи. Вы хотели сказать что-то другое?"
    "或许您可以提供更多的信息或重述您的问题，以便我能更好地帮助您。"
)


def test_language_rule_is_in_main_and_bot_prompts(iso_env):
    import bots_manager as bm
    from identity import system_prompt_block

    main = system_prompt_block()
    assert "inch ka" in main
    assert "CJK" in main
    assert "русск" in LANGUAGE_RULE.lower()
    bot = bm.create_bot("user_lang", "Dinulik")
    bot_prompt = bm.system_for_bot("user_lang", bot["bot_id"])
    assert "inch ka" in bot_prompt
    assert "CJK" in bot_prompt
    assert "privet" in bot_prompt


def test_cjk_leak_stripped_for_inch_ka_and_russian():
    cleaned, retry = guard_reply("Inch ka", LEAKED)
    assert retry is False
    assert "Привет" in cleaned
    assert "другое?" in cleaned
    assert not contains_cjk(cleaned)
    assert "或许" not in cleaned

    cleaned_ru, retry_ru = guard_reply("привет, как дела?", LEAKED)
    assert retry_ru is False
    assert not contains_cjk(cleaned_ru)
    assert "связи" in cleaned_ru

    only_zh = "或许您可以提供更多的信息或重述您的问题。"
    empty, needs_retry = guard_reply("Inch ka", only_zh)
    assert empty == ""
    assert needs_retry is True
    assert finalize_guarded_reply("Inch ka", only_zh) == RU_FALLBACK
    assert not contains_cjk(finalize_guarded_reply("Inch ka", only_zh))


def test_cjk_allowed_when_user_wrote_chinese():
    user = "你好，今天怎么样？"
    model = "你好，我很好。今天过得怎么样？"
    cleaned, retry = guard_reply(user, model)
    assert retry is False
    assert cleaned == model
    assert contains_cjk(cleaned)


def test_strip_keeps_russian_prefix_before_cjk_tail():
    assert strip_cjk_leak(LEAKED).endswith("другое?")
    assert "帮助" not in strip_cjk_leak(LEAKED)


def test_stale_image_does_not_count_on_later_text_turn():
    from reply_guard import messages_have_image

    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": ""},
                {"type": "image_url", "image_url": {"url": _TINY_JPEG}},
            ],
        },
        {"role": "assistant", "content": "Не получилось разобрать фото."},
        {"role": "user", "content": "ладно, просто привет"},
    ]
    assert messages_have_image(msgs) is False
    prepared = prepare_image_messages(msgs)
    assert messages_have_image(prepared) is False
    assert all(
        not (
            isinstance(m.get("content"), list)
            and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
        )
        for m in prepared
    )


def test_empty_image_text_gets_describe_prompt():
    msgs = [{
        "role": "user",
        "content": [
            {"type": "text", "text": ""},
            {"type": "image_url", "image_url": {"url": _TINY_JPEG}},
        ],
    }]
    prepared = prepare_image_messages(msgs)
    parts = prepared[0]["content"]
    texts = [p.get("text") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
    assert any("Опиши это фото" in (t or "") for t in texts)
    assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in parts)


def test_chat_image_empty_text_vision_failure_returns_200(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def boom(*_a, **_k):
        raise TimeoutError("ollama vision timeout")

    monkeypatch.setattr(server, "chat", boom)

    with TestClient(server.app) as client:
        user = register(client, "img-empty@example.com", name="Img")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "photo"}).json()["session"]["id"]
        r = client.post(
            "/chat",
            headers=headers,
            json={
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ""},
                        {"type": "image_url", "image_url": {"url": _TINY_JPEG}},
                    ],
                }],
                "session_id": sid,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body.get("ok") is True
        answer = body.get("answer") or ""
        assert answer
        assert "502" not in answer
        assert any(word in answer.lower() for word in ("фото", "зрен", "текст"))

        stored = client.get(f"/chats/{user['user_id']}/{sid}", headers=headers).json()
        blob = " ".join(str(m.get("content")) for m in stored.get("messages") or [])
        assert "data:image" not in blob

        monkeypatch.setattr(server, "chat", lambda *_a, **_k: "Сейчас фото нет, напиши текстом.")
        follow = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "ладно, просто привет"}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert follow.status_code == 200, follow.text
        assert "текстом" in (follow.json().get("answer") or "")


def test_assistant_and_bot_image_vision_failure_return_200(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import ai_backend
    import server

    seen = []

    def boom(messages, *a, **k):
        seen.append(messages)
        raise RuntimeError("vision model missing")

    monkeypatch.setattr(server, "chat", boom)
    monkeypatch.setattr(ai_backend, "chat", boom)

    image_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": ""},
            {"type": "image_url", "image_url": {"url": _TINY_JPEG}},
        ],
    }

    with TestClient(server.app) as client:
        user = register(client, "bot-img@example.com", name="DinulikUser")
        headers = user["headers"]
        bot = client.post("/bots", headers=headers, json={"name": "Dinulik"}).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Dinulik", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]

        assistant = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [image_msg],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert assistant.status_code == 200, assistant.text
        ans = assistant.json().get("answer") or ""
        assert ans
        assert "фото" in ans.lower() or "зрен" in ans.lower()

        api_chat = client.post(
            f"/bots/{user['user_id']}/{bot['bot_id']}/chat",
            headers=headers,
            json={"messages": [image_msg]},
        )
        assert api_chat.status_code == 200, api_chat.text
        bot_ans = api_chat.json().get("answer") or ""
        assert bot_ans
        assert api_chat.json().get("type") == "chat"

        monkeypatch.setattr(server, "chat", lambda *_a, **_k: "На связи, фото уже не нужно.")
        monkeypatch.setattr(ai_backend, "chat", lambda *_a, **_k: "На связи, фото уже не нужно.")
        nxt = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [
                    image_msg,
                    {"role": "assistant", "content": ans},
                    {"role": "user", "content": "ладно, просто привет"},
                ],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert nxt.status_code == 200, nxt.text
        assert "связи" in (nxt.json().get("answer") or "")
        stored = client.get(f"/chats/{user['user_id']}/{sid}", headers=headers).json()
        blob = " ".join(str(m.get("content")) for m in stored.get("messages") or [])
        assert "data:image" not in blob
