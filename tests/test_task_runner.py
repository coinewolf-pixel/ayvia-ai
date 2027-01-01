from __future__ import annotations
import time

import chat_persist as cp
import task_runner as tr


def test_background_task_lifecycle(iso_env):
    uid = "user_tasks"
    sid = cp.ensure_session(uid, title="tasks")["id"]

    def fake_image(task: dict) -> dict:
        return {
            "image_b64": "A" * 80,
            "mime": "image/png",
            "engine": "sd-node-7860",
            "prompt": "cat",
        }

    tr.register("image", fake_image)
    task = tr.enqueue(uid, "image", {"prompt": "нарисуй кота"}, session_id=sid)
    assert task["status"] in ("queued", "running", "done")
    done = None
    for _ in range(40):
        done = tr.get_task(task["id"])
        if done and done["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    if not done or done["status"] == "queued":
        done = tr.run_once()
    assert done is not None
    assert done["status"] == "done"
    assert done["result"]["engine"] == "sd-node-7860"
    stored = tr.get_task(task["id"])
    assert stored["status"] == "done"
    msgs = cp.load_messages(sid)
    assert any(m["role"] == "assistant" for m in msgs)
    facts = cp.recall(uid)
    assert not any(str(f["key"]).startswith("task_") for f in facts)


def test_failed_task_persists_error(iso_env):
    uid = "user_tasks2"

    def boom(task: dict) -> dict:
        raise RuntimeError("sd-node down")

    tr.register("image", boom)
    task = tr.enqueue(uid, "image", {"prompt": "x"})
    done = None
    for _ in range(40):
        done = tr.get_task(task["id"])
        if done and done["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    if not done or done["status"] == "queued":
        done = tr.run_once()
    assert done["status"] == "failed"
    assert "sd-node down" in (done.get("error") or "")
