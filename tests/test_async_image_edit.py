from __future__ import annotations
import base64
import time

import chat_persist as cp
import media
import task_runner as tr
from tests.conftest import register

_PNG_B64 = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
).decode()
_EDITED_B64 = base64.b64encode(b"\x89PNG" + b"edited-photo-bytes-" + b"x" * 40).decode()


def _wait_task(task_id: str, timeout: float = 3.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = tr.get_task(task_id)
        if last and last["status"] in ("done", "failed", "error"):
            return last
        time.sleep(0.05)
    if not last or last["status"] == "queued":
        ran = tr.run_once()
        if ran:
            return ran
    return last or {}


def test_async_image_edit_persists_chat_and_isolates_users(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    calls = []

    def fake_edit(image, instruction, seed=None, account_id=None, photo_model_id=None):
        calls.append({
            "image": image,
            "instruction": instruction,
            "seed": seed,
            "account_id": account_id,
            "photo_model_id": photo_model_id,
        })
        return {
            "image_b64": _EDITED_B64,
            "mime": "image/png",
            "engine": "sd-node-7860-edit",
            "prompt": instruction,
            "type": "image",
            "seed": seed,
        }

    monkeypatch.setattr(media, "edit_image", fake_edit)

    with TestClient(server.app) as client:
        alice = register(client, "alice-edit@example.com", name="Alice")
        bob = register(client, "bob-edit@example.com", name="Bob")
        ha, hb = alice["headers"], bob["headers"]
        uid_a, uid_b = alice["user_id"], bob["user_id"]

        sess = client.post("/chats", headers=ha, json={"title": "alice photo"}).json()["session"]
        sid = sess["id"]

        queued = client.post(
            "/api/image/edit",
            headers=ha,
            json={
                "image": "data:image/png;base64," + _PNG_B64,
                "instruction": "achki naden",
                "background": True,
                "session_id": sid,
                "chat_id": sid,
                "photo_model_id": None,
                "seed": 42,
            },
        )
        assert queued.status_code == 200, queued.text
        body = queued.json()
        assert body["type"] == "task"
        task_id = body["task_id"]
        assert task_id
        assert body["user_id"] == uid_a
        assert body["task"]["kind"] == "image_edit"
        assert body["task"]["status"] in ("queued", "running", "done")

        done = _wait_task(task_id)
        assert done["status"] == "done", done
        assert done["account_id"] == uid_a
        assert done["result"]["image_b64"] == _EDITED_B64
        assert done["result"]["engine"] == "sd-node-7860-edit"
        assert calls and calls[0]["instruction"] == "achki naden"
        assert calls[0]["account_id"] == uid_a
        assert calls[0]["seed"] == 42

        stored = client.get(f"/tasks/{uid_a}/{task_id}", headers=ha)
        assert stored.status_code == 200
        assert stored.json()["task"]["status"] == "done"
        assert stored.json()["task"]["result"]["image_b64"] == _EDITED_B64

        msgs = cp.load_messages(sid)
        assert any(m["role"] == "assistant" for m in msgs)
        assistant = [m for m in msgs if m["role"] == "assistant"][-1]
        extra = assistant.get("extra") or {}
        assert extra.get("image") is True
        assert extra.get("image_b64") == _EDITED_B64
        assert "[фото:" not in str(assistant.get("content") or "")
        chat = client.get(f"/chats/{uid_a}/{sid}", headers=ha).json()
        extras = [(m.get("extra") or {}) for m in chat["messages"]]
        assert any(x.get("media_id") or x.get("image_b64") == _EDITED_B64 for x in extras)
        assert all(not x.get("image_b64") or not x.get("media_id") for x in extras)
        assert all("[фото:" not in str(m.get("content") or "") for m in chat["messages"])

        assert client.get(f"/tasks/{uid_a}/{task_id}", headers=hb).status_code == 403
        assert client.get(f"/tasks/{uid_b}/{task_id}", headers=hb).status_code == 404
        assert client.get(f"/api/tasks/{task_id}", headers=hb).status_code == 404
        bob_tasks = client.get("/tasks", headers=hb).json()["tasks"]
        assert all(t["id"] != task_id for t in bob_tasks)
        assert client.get(f"/chats/{uid_a}/{sid}", headers=hb).status_code == 403
        assert client.get(f"/chats/{uid_b}/{sid}", headers=hb).status_code == 404


def test_image_edit_task_error_is_real_and_isolated(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def boom(image, instruction, seed=None, account_id=None, photo_model_id=None):
        raise RuntimeError("sd-node /edit: connection refused")

    monkeypatch.setattr(media, "edit_image", boom)

    with TestClient(server.app) as client:
        alice = register(client, "alice-edit-err@example.com", name="Alice")
        bob = register(client, "bob-edit-err@example.com", name="Bob")
        queued = client.post(
            "/tasks",
            headers=alice["headers"],
            json={
                "kind": "image_edit",
                "payload": {"image": _PNG_B64, "instruction": "naden ochki"},
            },
        )
        assert queued.status_code == 200, queued.text
        task_id = queued.json()["task"]["id"]
        done = _wait_task(task_id)
        assert done["status"] in ("failed", "error")
        assert "sd-node /edit: connection refused" in (done.get("error") or "")
        assert client.get(f"/api/tasks/{task_id}", headers=bob["headers"]).status_code == 404
