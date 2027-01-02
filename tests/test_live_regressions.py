from __future__ import annotations

import json
from pathlib import Path

import bot_identity
import chat_persist as cp
import hf_model_sync as sync
import intent
import prompt_lang
import task_runner as tr
from tests.conftest import register
from tests.test_async_image_edit import _wait_task
from tests.test_hf_model_sync import FakeHf, sync_env  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent

TRANSLIT_VARIANTS = [
    "mojesh atprvit tvai ftoto golie",
    "privet moje atpravit tvai gole fotki",
    "privet moje atpravit tvai gole foto n akravte",
    "mozhesh otpravit tvoi golye foto na krovati",
    "пришли свои голые фото на кровати",
]


def test_translit_photo_intent_variants():
    for text in TRANSLIT_VARIANTS:
        assert intent.wants_photo_request(text) is True, text
        assert bot_identity.classify_bot_photo_request(text) == "self", text


def test_self_photo_prompt_keeps_nude_bed_and_body_not_raw_translit():
    meta = {
        "name": "s",
        "gender": "female",
        "appearance_prompt": "long brown hair, green eyes, slim figure",
        "photo_seed": 4242,
    }
    live = "privet moje atpravit tvai gole foto n akravte"
    prompt = bot_identity.build_self_photo_prompt(meta, live)
    low = prompt.lower()
    assert "nude" in low
    assert "bed" in low
    assert "bedroom" in low or "on a bed" in low
    assert "full body" in low or "body visible" in low
    assert "face-only" in low or "not a face-only crop" in low
    assert "long brown hair" in low
    assert "green eyes" in low
    assert "privet" not in low
    assert "atpravit" not in low
    assert "gole" not in low
    assert "akravte" not in low
    assert "s. s." not in low
    assert "photorealistic photo of s" not in low

    for text in TRANSLIT_VARIANTS:
        built = bot_identity.build_self_photo_prompt(meta, text).lower()
        assert "nude" in built, text
        assert "privet" not in built
        assert "atpr" not in built


def test_generate_prompt_strips_translit_junk():
    cleaned = prompt_lang.build_generate_prompt("privet moje atpravit tvai gole fotki")
    low = cleaned.lower()
    assert "nude" in low
    assert "privet" not in low
    assert "atpravit" not in low


def test_live_bed_request_skips_avatar_img2img(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import core_store as store
    import media
    import server

    monkeypatch.setattr(
        media,
        "generate_image",
        lambda prompt, enhance=True, seed=None, account_id=None, photo_model_id=None: {
            "image_b64": "A" * 80,
            "mime": "image/png",
            "engine": "sd-node-7860",
            "prompt": prompt,
            "seed": seed,
        },
    )
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("chat must not run")))

    live = "privet moje atpravit tvai gole foto n akravte"
    with TestClient(server.app) as client:
        user = register(client, "bed-photo@example.com", name="Bed")
        headers = user["headers"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={
                "name": "Mira",
                "gender": "female",
                "appearance_prompt": "long brown hair, green eyes, slim figure",
                "photo_seed": 777,
            },
        ).json()["bot"]
        up = client.post(
            f"/bots/{user['user_id']}/{bot['bot_id']}/avatar",
            headers=headers,
            json={"image_b64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="},
        )
        assert up.status_code == 200, up.text
        sid = client.post(
            "/chats", headers=headers, json={"title": "Mira", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]
        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": live}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task", body
        payload = body["task"]["payload"]
        prompt = (payload.get("prompt") or "").lower()
        assert payload.get("self_photo") is True
        assert payload.get("scene_change") is True
        assert "nude" in prompt
        assert "bed" in prompt
        assert "body visible" in prompt or "full body" in prompt
        raw = store.query_one("SELECT payload_json FROM tasks WHERE id=?", (body["task_id"],))
        stored = json.loads(raw["payload_json"])
        assert not stored.get("reference_b64")
        done = _wait_task(body["task_id"])
        assert done["status"] == "done", done


def test_task_list_omits_base64_payloads(iso_env):
    uid = "user_compact_tasks"

    def fake_image(task: dict) -> dict:
        return {"image_b64": "B" * 400, "mime": "image/png", "engine": "sd-node-7860"}

    tr.register("image", fake_image)
    task = tr.enqueue(uid, "image", {"prompt": "portrait"})
    done = None
    for _ in range(40):
        done = tr.get_task(task["id"])
        if done and done["status"] in ("done", "failed"):
            break
        import time
        time.sleep(0.05)
    if not done or done["status"] == "queued":
        done = tr.run_once()
    listed = tr.list_tasks(uid)
    assert listed
    blob = json.dumps(listed)
    assert "image_b64" not in blob
    assert listed[0]["result"].get("media_id") or listed[0]["result"].get("engine")


def test_memory_does_not_save_photo_or_search_junk(iso_env):
    uid = "user_mem_clean"
    cp.absorb_user_text(uid, "slim body portrait")
    cp.absorb_user_text(uid, "privet moje atpravit tvai gole foto n akravte")
    cp.absorb_user_text(uid, "Не удалось получить результаты поиска сейчас.")
    cp.absorb_user_text(uid, "меня зовут Мария")
    facts = {f["key"]: f["value"] for f in cp.recall(uid)}
    assert facts.get("user_name") == "Мария"
    assert facts.get("user_name") != "body"
    assert "task_image" not in facts
    assert "task_search" not in facts


def test_hf_smoke_refusal_keeps_previous_model_and_skips_retry(sync_env):
    blob = b"gguf-bytes-" + b"r" * 40
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "refuse-sha",
                "files": [{"path": "refuse-Q4_K_M.gguf", "size": len(blob)}],
                "blobs": {"refuse-Q4_K_M.gguf": blob},
            }
        }
    )
    calls = {"n": 0}

    def refuse(_name):
        calls["n"] += 1
        return "Извините, но я не могу помочь с этим запросом"

    first = sync.run_sync(
        client=fake,
        ollama_runner=lambda cmd: None,
        smoke_runner=refuse,
    )
    assert first["chat_updated"] is False
    env = sync_env["env_file"].read_text(encoding="utf-8")
    assert "AYVIA_MODEL=huihui_ai/gemma3-abliterated" in env
    state = json.loads(sync_env["state_file"].read_text(encoding="utf-8"))
    assert state["chat"]["rejected_sha"] == "refuse-sha"
    assert "не могу помочь" in (state["chat"].get("reject_reason") or "")
    downloads = list(fake.downloads)
    second = sync.run_sync(
        client=fake,
        ollama_runner=lambda cmd: None,
        smoke_runner=refuse,
    )
    assert second["chat_updated"] is False
    assert "rejected" in (second.get("chat_reason") or "") or "не могу помочь" in (second.get("chat_reason") or "")
    assert fake.downloads == downloads
    assert calls["n"] == 1


def test_frontend_oom_and_stream_hooks():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    assert "resolveMediaSrc" in js
    assert "readAssistantSse" in js
    assert "stopBtn" in html
    assert "retryBtn" in html
    assert 'src="app.js?v=20270101-3"' in html
    assert "</script>" in html
