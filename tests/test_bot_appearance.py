from __future__ import annotations
import base64
import json
import sqlite3
from pathlib import Path

import bot_identity
import bots_manager as bm
import core_store as store
import media
import task_runner as tr
from tests.conftest import register
from tests.test_async_image_edit import _wait_task

ROOT = Path(__file__).resolve().parent.parent
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_PNG_B64 = base64.b64encode(_PNG).decode()


def test_old_bots_table_migrates_without_losing_meta(tmp_path, monkeypatch):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE bots ("
        "account_id TEXT NOT NULL, bot_id TEXT NOT NULL, meta_json TEXT NOT NULL, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "PRIMARY KEY (account_id, bot_id))"
    )
    conn.execute(
        "INSERT INTO bots (account_id, bot_id, meta_json, created_at, updated_at) VALUES (?,?,?,?,?)",
        (
            "user_legacy",
            "mira",
            json.dumps({"name": "Mira", "gender": "female", "system_prompt": "рыжие волосы"}, ensure_ascii=False),
            10.0,
            11.0,
        ),
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("AYVIA_CORE_DB", str(db))
    store.configure(db)
    cols = {r["name"] for r in store.query("PRAGMA table_info(bots)")}
    for needed in ("gender", "appearance_prompt", "photo_seed", "reference_image_url", "avatar_url"):
        assert needed in cols
    row = store.query_one("SELECT * FROM bots WHERE account_id=? AND bot_id=?", ("user_legacy", "mira"))
    assert row is not None
    meta = json.loads(row["meta_json"])
    assert meta["name"] == "Mira"
    assert meta["system_prompt"] == "рыжие волосы"
    assert row["gender"] == "female"
    assert int(row["photo_seed"]) > 0
    store.close()


def test_create_bot_persists_gender_appearance_and_seed(iso_env):
    meta = bm.create_bot(
        "user_a",
        "Lina",
        gender="female",
        appearance_prompt="стройная брюнетка с зелёными глазами",
        photo_seed=424242,
    )
    assert meta["gender"] == "female"
    assert meta["pronouns_ru"] == "она"
    assert meta["appearance_prompt"] == "стройная брюнетка с зелёными глазами"
    assert meta["photo_seed"] == 424242

    again = bm.get_bot("user_a", meta["bot_id"])
    assert again["appearance_prompt"] == "стройная брюнетка с зелёными глазами"
    assert again["photo_seed"] == 424242
    row = store.query_one(
        "SELECT gender, appearance_prompt, photo_seed FROM bots WHERE account_id=? AND bot_id=?",
        ("user_a", meta["bot_id"]),
    )
    assert row["gender"] == "female"
    assert row["appearance_prompt"] == "стройная брюнетка с зелёными глазами"
    assert int(row["photo_seed"]) == 424242

    auto = bm.create_bot("user_a", "Mark", gender="male")
    assert auto["gender"] == "male"
    assert auto["pronouns_ru"] == "он"
    assert int(auto["photo_seed"]) > 0

    sys_f = bm.system_for_bot("user_a", meta["bot_id"])
    assert "она" in sys_f
    assert "стройная брюнетка" in sys_f
    assert "женском роде" in sys_f
    sys_m = bm.system_for_bot("user_a", auto["bot_id"])
    assert "он" in sys_m
    assert "мужском роде" in sys_m


def test_chat_appearance_update_is_saved(iso_env):
    bot = bm.create_bot("user_a", "Nina", gender="female")
    updated = bm.maybe_absorb_appearance(
        "user_a", bot["bot_id"], "запомни свою внешность: стройная брюнетка с зелёными глазами"
    )
    assert updated is not None
    saved = bm.get_bot("user_a", bot["bot_id"])
    assert "брюнетка" in saved["appearance_prompt"]
    assert "зелён" in saved["appearance_prompt"] or "зелен" in saved["appearance_prompt"]

    bm.maybe_absorb_appearance("user_a", bot["bot_id"], "ты стройная блондинка с голубыми глазами")
    saved2 = bm.get_bot("user_a", bot["bot_id"])
    assert "блондинка" in saved2["appearance_prompt"]


def test_self_photo_detection_and_prompt_seed(iso_env):
    bot = bm.create_bot(
        "user_a",
        "Lina",
        gender="female",
        appearance_prompt="стройная брюнетка с зелёными глазами",
        photo_seed=777001,
    )
    meta = bm.get_bot("user_a", bot["bot_id"])
    assert bot_identity.classify_bot_photo_request("Est u tebya foto atpravlya") == "self"
    assert bot_identity.classify_bot_photo_request("скинь фото") == "self"
    assert bot_identity.classify_bot_photo_request("покажи себя") == "self"
    assert bot_identity.classify_bot_photo_request("отправь своё фото") == "self"
    assert bot_identity.classify_bot_photo_request("скинь фото на пляже") == "self"
    assert bot_identity.classify_bot_photo_request("фото в красном платье") == "self"
    assert bot_identity.classify_bot_photo_request("селфи") == "self"
    assert bot_identity.classify_bot_photo_request("нарисуй машину") == "object"
    assert bot_identity.classify_bot_photo_request("фото кота") == "object"
    assert bot_identity.classify_bot_photo_request("скинь фото", photo_model_id="model-1") == "named"
    assert bot_identity.classify_bot_photo_request("покажи себя", photo_model_id="model-1") == "self"

    prompt = bot_identity.build_self_photo_prompt(meta, "скинь фото на пляже")
    low = prompt.lower()
    assert "lina" in low
    assert "брюнетка" in prompt or "brunette" in low
    assert "beach" in low or "пляж" in prompt
    assert "raw dslr" in low
    assert "8k" not in low
    assert "masterpiece" not in low
    dress = bot_identity.build_self_photo_prompt(meta, "фото в красном платье")
    assert "dress" in dress.lower() or "платье" in dress
    avatar_prompt = bot_identity.build_avatar_prompt(meta)
    assert "portrait" in avatar_prompt.lower()
    assert "raw dslr" in avatar_prompt.lower()


def test_manual_avatar_sets_reference_url(api_client):
    user = register(api_client, "ref-owner@example.com", name="Owner")
    headers = user["headers"]
    uid = user["user_id"]
    bot = api_client.post(
        "/bots",
        headers=headers,
        json={"name": "RefBot", "gender": "female", "appearance_prompt": "карие глаза"},
    ).json()["bot"]
    up = api_client.post(
        f"/bots/{uid}/{bot['bot_id']}/avatar",
        headers=headers,
        json={"image_b64": "data:image/png;base64," + _PNG_B64},
    )
    assert up.status_code == 200, up.text
    body = up.json()
    assert body["has_avatar"] is True
    assert body["avatar_url"]
    assert body["reference_image_url"] == body["avatar_url"]
    meta = api_client.get(f"/bots/{uid}/{bot['bot_id']}", headers=headers).json()
    assert meta["reference_image_url"]
    assert meta["avatar_url"]
    row = store.query_one(
        "SELECT reference_image_url, avatar_url FROM bots WHERE account_id=? AND bot_id=?",
        (uid, bot["bot_id"]),
    )
    assert row["reference_image_url"]
    assert row["avatar_url"]


def _fake_generate(calls):
    def fake_gen(prompt, enhance=True, seed=None, account_id=None, photo_model_id=None):
        calls.append({
            "prompt": prompt,
            "seed": seed,
            "account_id": account_id,
            "photo_model_id": photo_model_id,
        })
        return {
            "image_b64": _PNG_B64,
            "mime": "image/png",
            "engine": "sd-node-7860",
            "prompt": prompt,
            "seed": seed,
        }
    return fake_gen


def test_generate_avatar_assigns_photo_and_isolates_users(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    monkeypatch.setattr(server, "generate_image", _fake_generate(calls))

    with TestClient(server.app) as client:
        alice = register(client, "alice-ava@example.com", name="Alice")
        bob = register(client, "bob-ava@example.com", name="Bob")
        ha, hb = alice["headers"], bob["headers"]
        created = client.post(
            "/bots",
            headers=ha,
            json={
                "name": "AliceFace",
                "gender": "female",
                "appearance_prompt": "рыжие волосы, зелёные глаза",
                "photo_seed": 13579,
            },
        )
        assert created.status_code == 200, created.text
        bot_id = created.json()["bot"]["bot_id"]
        assert created.json()["bot"]["photo_seed"] == 13579

        queued = client.post(f"/api/bots/{bot_id}/generate-avatar", headers=ha, json={})
        assert queued.status_code == 200, queued.text
        task_id = queued.json()["task_id"]
        done = _wait_task(task_id, timeout=4.0)
        if done.get("status") == "queued":
            done = tr.run_once() or done
        assert done["status"] == "done", done
        assert done["result"]["avatar_assigned"] is True
        assert calls and calls[-1]["seed"] == 13579
        assert calls[-1]["account_id"] == alice["user_id"]
        assert "AliceFace" in (calls[-1]["prompt"] or "") or "рыжие" in (calls[-1]["prompt"] or "")

        meta = client.get(f"/bots/{alice['user_id']}/{bot_id}", headers=ha).json()
        assert meta["has_avatar"] is True
        assert meta["avatar_url"]
        assert meta["reference_image_url"] == meta["avatar_url"]
        got = client.get(f"/bots/{alice['user_id']}/{bot_id}/avatar", headers=ha)
        assert got.status_code == 200
        assert got.content == _PNG

        assert client.post(f"/api/bots/{bot_id}/generate-avatar", headers=hb, json={}).status_code == 404
        assert client.post(
            f"/bots/{alice['user_id']}/{bot_id}/generate-avatar",
            headers=hb,
            json={},
        ).status_code == 403
        still = client.get(f"/bots/{alice['user_id']}/{bot_id}/avatar", headers=ha)
        assert still.status_code == 200
        assert still.content == _PNG


def test_bot_chat_self_photo_uses_seed_and_assigns_first_avatar(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))

    def fake_edit(image, instruction, seed=None, account_id=None, photo_model_id=None):
        calls.append({
            "prompt": instruction,
            "seed": seed,
            "account_id": account_id,
            "photo_model_id": photo_model_id,
            "edit": True,
        })
        return {
            "image_b64": _PNG_B64,
            "mime": "image/png",
            "engine": "sd-node-7860-edit",
            "prompt": instruction,
            "seed": seed,
        }

    monkeypatch.setattr(media, "edit_image", fake_edit)
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("chat must not run")))

    with TestClient(server.app) as client:
        user = register(client, "self-photo@example.com", name="Self")
        headers = user["headers"]
        uid = user["user_id"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={
                "name": "Mira",
                "gender": "female",
                "appearance_prompt": "стройная брюнетка с зелёными глазами",
                "photo_seed": 24680,
            },
        ).json()["bot"]
        sid = client.post("/chats", headers=headers, json={"title": "Mira", "bot_id": bot["bot_id"]}).json()["session"]["id"]

        queued = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "скинь фото на пляже"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued.status_code == 200, queued.text
        assert queued.json()["type"] == "task"
        payload = queued.json()["task"]["payload"]
        assert payload.get("self_photo") is True
        assert payload.get("seed") == 24680
        prompt = payload.get("prompt") or ""
        assert "Mira" in prompt
        assert "брюнетка" in prompt or "brunette" in prompt.lower()
        done = _wait_task(queued.json()["task_id"], timeout=4.0)
        if done.get("status") == "queued":
            done = tr.run_once() or done
        assert done["status"] == "done", done
        assert done["result"].get("avatar_assigned") is True
        assert calls[-1]["seed"] == 24680
        meta = client.get(f"/bots/{uid}/{bot['bot_id']}", headers=headers).json()
        assert meta["has_avatar"] is True
        assert meta["reference_image_url"]

        queued2 = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "фото в красном платье"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert queued2.status_code == 200, queued2.text
        payload2 = queued2.json()["task"]["payload"]
        assert payload2.get("seed") == 24680
        raw2 = store.query_one("SELECT payload_json FROM tasks WHERE id=?", (queued2.json()["task_id"],))
        stored2 = json.loads(raw2["payload_json"])
        assert stored2.get("scene_change") is True
        assert not stored2.get("reference_b64")
        assert "платье" in (payload2.get("prompt") or "") or "dress" in (payload2.get("prompt") or "").lower()
        done2 = _wait_task(queued2.json()["task_id"], timeout=4.0)
        if done2.get("status") == "queued":
            done2 = tr.run_once() or done2
        assert done2["status"] == "done", done2


def test_object_and_named_model_requests_are_not_forced_to_bot_face(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import named_photo_models as npm
    import server

    calls = []
    monkeypatch.setattr(media, "generate_image", _fake_generate(calls))
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "ok")

    with TestClient(server.app) as client:
        user = register(client, "object-photo@example.com", name="Obj")
        headers = user["headers"]
        bot = client.post(
            "/bots",
            headers=headers,
            json={"name": "Mira", "appearance_prompt": "рыжие волосы", "photo_seed": 111},
        ).json()["bot"]
        model = npm.create_model(user["user_id"], "Anna", appearance="blonde portrait", seed=999)
        sid = client.post("/chats", headers=headers, json={"title": "Mira", "bot_id": bot["bot_id"]}).json()["session"]["id"]

        car = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "нарисуй машину"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert car.status_code == 200, car.text
        car_payload = car.json()["task"]["payload"]
        assert car_payload.get("self_photo") is False
        assert "машину" in (car_payload.get("prompt") or "")
        assert "рыжие волосы" not in (car_payload.get("prompt") or "")

        named = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "скинь фото"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "photo_model_id": model["id"],
                "background": True,
            },
        )
        assert named.status_code == 200, named.text
        named_payload = named.json()["task"]["payload"]
        assert named_payload.get("photo_model_id") == model["id"]
        assert named_payload.get("self_photo") is False


def test_appearance_chat_via_assistant_persists(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "Запомнила, как я выгляжу.")
    monkeypatch.setattr("ai_backend.chat", lambda *_a, **_k: "Запомнила, как я выгляжу.")

    with TestClient(server.app) as client:
        user = register(client, "looks@example.com", name="Looks")
        headers = user["headers"]
        bot = client.post("/bots", headers=headers, json={"name": "Lina", "gender": "female"}).json()["bot"]
        sid = client.post("/chats", headers=headers, json={"title": "Lina", "bot_id": bot["bot_id"]}).json()["session"]["id"]
        r = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "ты стройная брюнетка с зелёными глазами"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
            },
        )
        assert r.status_code == 200, r.text
        meta = client.get(f"/bots/{user['user_id']}/{bot['bot_id']}", headers=headers).json()
        assert "брюнетка" in (meta.get("appearance_prompt") or "")


def test_frontend_has_real_bot_appearance_controls():
    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "Сгенерировать фото бота" in html
    assert "Внешность и фигура" in html
    assert "botGenderFemale" in html
    assert "botAutoAvatar" in html
    assert "/api/bots/" in js
    assert "generate-avatar" in js
    assert "avatar_assigned" in js
    assert "app.js?v=20270101-2" in html
