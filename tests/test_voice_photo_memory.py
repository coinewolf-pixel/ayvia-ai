from __future__ import annotations

from pathlib import Path

import chat_persist as cp
import intent
import router
import voice_prefs
from tests.conftest import register
from tests.test_async_image_edit import _wait_task

ROOT = Path(__file__).resolve().parent.parent

TRANSLIT_PHOTO = "Est u tebya foto atpravlya"
CONVERSATION = "хочу красивую девушку можешь найти девушку"


def test_voice_commands_parse_russian_and_translit():
    assert voice_prefs.parse_voice_command("измени голос")["action"] == "cycle"
    assert voice_prefs.parse_voice_command("izmin gols")["action"] == "cycle"
    assert voice_prefs.parse_voice_command("izmini golos")["action"] == "cycle"
    assert voice_prefs.parse_voice_command("smeni golos")["action"] == "cycle"
    assert voice_prefs.parse_voice_command("drugoy golos")["action"] == "cycle"
    assert voice_prefs.parse_voice_command("смени голос")["action"] == "cycle"
    assert voice_prefs.parse_voice_command("мужской голос") == {"action": "gender", "gender": "male"}
    assert voice_prefs.parse_voice_command("mujskoy golos")["gender"] == "male"
    assert voice_prefs.parse_voice_command("женский голос")["gender"] == "female"
    assert voice_prefs.parse_voice_command("jenskiy golos")["gender"] == "female"
    assert voice_prefs.parse_voice_command("поставь голос denis")["voice"] == "denis"
    assert voice_prefs.parse_voice_command("привет как дела") is None


def test_translit_photo_requests_are_detected():
    samples = [
        TRANSLIT_PHOTO,
        "atprav foto",
        "otprav foto",
        "skini foto",
        "pokaji foto",
        "day foto",
        "tvoyo foto",
        "prishli foto",
        "sdelay foto",
        "скинь фото",
        "отправь фото",
        "пришли фото",
        "покажи своё фото",
        "есть у тебя фото?",
    ]
    for text in samples:
        assert intent.wants_photo_request(text) is True, text
        assert router.classify(text) == "image", text
    assert intent.wants_photo_request("что такое фото?") is False
    assert router.classify("что такое фото?") == "chat"


def test_conversational_find_girl_stays_chat_not_search():
    assert intent.wants_web_search(CONVERSATION) is False
    assert router.classify(CONVERSATION) == "chat"
    assert router.classify("Найди свежие новости про искусственный интеллект") == "search"


def test_voice_switch_persists_and_isolates_users(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    spoken = []

    def fake_tts(text, lang=None, voice=None):
        spoken.append({"text": text, "voice": voice})
        return {"audio_b64": "QQ==", "mime": "audio/wav", "engine": "piper", "voice": voice, "local": True}

    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "should-not-run")
    monkeypatch.setattr("voice.tts", fake_tts)

    with TestClient(server.app) as client:
        alice = register(client, "alice-voice@example.com", name="Alice")
        bob = register(client, "bob-voice@example.com", name="Bob")
        ha, hb = alice["headers"], bob["headers"]

        first = client.post(
            "/assistant",
            headers=ha,
            json={"messages": [{"role": "user", "content": "izmin gols"}], "background": True},
        )
        assert first.status_code == 200, first.text
        body = first.json()
        assert body["type"] == "chat"
        assert body["voice_changed"] is True
        assert body["voice"]
        assert body["voice"] != "" 
        alice_voice = body["voice"]
        assert "Голос изменён" in body["answer"]
        assert alice_voice in body["answer"] or body.get("voice_label")

        state_a = client.get("/voice", headers=ha).json()
        state_b = client.get("/voice", headers=hb).json()
        assert state_a["voice"] == alice_voice
        assert state_b["voice"] != alice_voice or state_b["user_id"] != state_a["user_id"]
        assert state_b["voice"] == "irina"
        assert client.get("/voice", headers=hb).json()["user_id"] == bob["user_id"]

        male = client.post(
            "/assistant",
            headers=ha,
            json={"messages": [{"role": "user", "content": "mujskoy golos"}]},
        )
        assert male.status_code == 200, male.text
        assert male.json()["voice"] in ("denis", "dmitri", "ruslan", "gor", "lessac")

        tts = client.post("/tts", headers=ha, json={"text": "privet"})
        assert tts.status_code == 200, tts.text
        assert spoken and spoken[-1]["voice"] == male.json()["voice"]
        assert tts.json()["voice"] == male.json()["voice"]

        bob_tts = client.post("/tts", headers=hb, json={"text": "hello"})
        assert bob_tts.status_code == 200
        assert spoken[-1]["voice"] == "irina"

        bot = client.post("/bots", headers=ha, json={"name": "Dinulik", "gender": "female"}).json()["bot"]
        bot_sw = client.post(
            "/assistant",
            headers=ha,
            json={
                "messages": [{"role": "user", "content": "женский голос"}],
                "bot_id": bot["bot_id"],
            },
        )
        assert bot_sw.status_code == 200, bot_sw.text
        bot_voice = bot_sw.json()["voice"]
        bot_state = client.get("/voice", headers=ha, params={"bot_id": bot["bot_id"]}).json()
        assert bot_state["voice"] == bot_voice
        main_state = client.get("/voice", headers=ha).json()
        assert main_state["voice"] == male.json()["voice"]
        assert client.get("/voice", headers=hb, params={"bot_id": bot["bot_id"]}).status_code == 404


def test_translit_photo_queues_sd_node_in_main_and_bot(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import media
    import server

    calls = []

    def fake_gen(prompt, enhance=True, seed=None, account_id=None, photo_model_id=None):
        calls.append({"prompt": prompt, "account_id": account_id, "photo_model_id": photo_model_id})
        return {
            "image_b64": "A" * 80,
            "mime": "image/png",
            "engine": "sd-node-7860",
            "prompt": prompt,
        }

    def boom_chat(*_a, **_k):
        raise AssertionError("LLM must not answer photo requests")

    monkeypatch.setattr(media, "generate_image", fake_gen)
    monkeypatch.setattr(server, "chat", boom_chat)

    with TestClient(server.app) as client:
        user = register(client, "photo-translit@example.com", name="Photo")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "main"}).json()["session"]["id"]
        main = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": TRANSLIT_PHOTO}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert main.status_code == 200, main.text
        assert main.json()["type"] == "task"
        assert main.json()["task"]["kind"] == "image"
        done = _wait_task(main.json()["task_id"])
        assert done["status"] == "done", done
        assert calls and calls[0]["account_id"] == user["user_id"]

        bot = client.post(
            "/bots",
            headers=headers,
            json={"name": "Dinulik", "system_prompt": "рыжие волосы, зелёные глаза", "gender": "female"},
        ).json()["bot"]
        bot_chat = client.post("/chats", headers=headers, json={"title": "Dinulik", "bot_id": bot["bot_id"]}).json()["session"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": TRANSLIT_PHOTO}],
                "session_id": bot_chat["id"],
                "chat_id": bot_chat["id"],
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        assert queued.json()["type"] == "task", queued.json()
        assert queued.json()["task"]["kind"] == "image"
        done_bot = _wait_task(queued.json()["task_id"])
        assert done_bot["status"] == "done", done_bot
        bot_prompt = (done_bot.get("payload") or {}).get("prompt") or ""
        assert "Dinulik" in bot_prompt
        assert "рыжие волосы" in bot_prompt
        assert calls[-1]["account_id"] == user["user_id"]


def test_conversational_text_is_not_left_queued(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "Давай просто поговорим.")
    monkeypatch.setattr(router, "_oa", lambda: (_ for _ in ()).throw(RuntimeError("no llm classify")))

    with TestClient(server.app) as client:
        user = register(client, "chat-queue@example.com", name="Chat")
        headers = user["headers"]
        sid = client.post("/chats", headers=headers, json={"title": "talk"}).json()["session"]["id"]
        r = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": CONVERSATION}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["type"] == "chat"
        assert "поговорим" in body["answer"]
        tasks = client.get("/tasks", headers=headers).json()["tasks"]
        assert all(t["status"] not in ("queued", "running") or t.get("session_id") != sid for t in tasks)


def test_multiturn_history_and_memory_are_sent_to_llm(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    captured = []

    def fake_chat(messages, * _a, **_k):
        captured.append(messages)
        return "Помню прошлый ответ, продолжаю без интро."

    monkeypatch.setattr(server, "chat", fake_chat)
    monkeypatch.setattr("ai_backend.chat", fake_chat)
    monkeypatch.setattr(router, "classify", lambda text: "chat")

    with TestClient(server.app) as client:
        user = register(client, "memory-turns@example.com", name="Mem")
        headers = user["headers"]
        uid = user["user_id"]
        sid = client.post("/chats", headers=headers, json={"title": "turns"}).json()["session"]["id"]
        cp.record_turn(uid, sid, "меня зовут Мария", "Привет, Мария. Я Ayvia.")
        cp.remember(uid, "city", "Ереван")

        r = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "как меня зовут и какой город?"}],
                "session_id": sid,
                "chat_id": sid,
                "background": True,
            },
        )
        assert r.status_code == 200, r.text
        assert captured, "LLM was not called"
        blob = " ".join(str(m.get("content")) for m in captured[-1])
        assert "Мария" in blob
        assert "Привет, Мария" in blob
        assert "Ереван" in blob
        assert "как меня зовут" in blob
        intros = blob.lower().count("я ayvia")
        assert intros <= 1

        bot = client.post(
            "/bots",
            headers=headers,
            json={"name": "Dinulik", "system_prompt": "флирт-ассистент"},
        ).json()["bot"]
        bot_sid = client.post(
            "/chats", headers=headers, json={"title": "Dinulik", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        cp.record_turn(uid, bot_sid, "Chto mojesh delat", "Могу болтать и помочь с фото.", bot_id=bot["bot_id"])
        captured.clear()
        r2 = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "а что ты уже сказала?"}],
                "session_id": bot_sid,
                "chat_id": bot_sid,
                "bot_id": bot["bot_id"],
            },
        )
        assert r2.status_code == 200, r2.text
        assert captured
        bot_blob = " ".join(str(m.get("content")) for m in captured[-1])
        assert "Chto mojesh delat" in bot_blob
        assert "Могу болтать" in bot_blob
        assert "а что ты уже сказала?" in bot_blob
        assert "не представляйся снова" in bot_blob.lower() or "НЕ представляйся" in bot_blob


def test_ollama_repeat_penalty_and_frontend_recovery_hooks():
    backend = (ROOT / "ai_backend.py").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    assert "repeat_penalty" in backend
    assert "1.18" in backend
    assert "repeat_last_n" in backend
    assert "chat_stream" in backend
    assert "keep_alive" in backend
    assert "recoverSessionTasks" in js
    assert "reconnectStudio" in js
    assert "messagesForRequest" in js
    assert "syncTaskBubbles" in js
    assert "data-task-id" in js
    assert 'JSON.stringify({ text: t, voice: currentVoice, bot_id: currentBotId })' in js
    assert "app.js?v=20270101-1" in html
