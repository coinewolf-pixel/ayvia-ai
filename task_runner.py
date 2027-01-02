from __future__ import annotations
"""
Персистентная очередь фоновых задач (SQLite).
Статусы: queued → running → done | failed.
После рестарта незавершённые running возвращаются в queued.
"""
import json
import threading
import time
import traceback
from typing import Any, Callable

import core_store as store

_worker_started = False
_stop = threading.Event()
_wake = threading.Event()
_thread: threading.Thread | None = None
_executors: dict[str, Callable[[dict], dict]] = {}

VALID_KINDS = ("image", "edit", "image_edit", "search", "slides", "research", "chat", "learn", "code")
IMAGE_KINDS = ("image", "edit", "image_edit")


def register(kind: str, fn: Callable[[dict], dict]) -> None:
    _executors[kind] = fn


def _default_executors() -> None:
    if _executors:
        return

    def run_image(task: dict) -> dict:
        from media import generate_image
        p = store.loads(task["payload_json"], {}) or {}
        prompt = p.get("prompt") or ""
        if not str(prompt).strip():
            raise RuntimeError("нет prompt для генерации фото")
        ref = p.get("reference_b64") or ""
        if ref:
            from photo_ops import apply_photo_op
            return apply_photo_op(
                ref,
                prompt,
                seed=p.get("seed"),
                account_id=task.get("account_id"),
                photo_model_id=p.get("photo_model_id"),
            )
        return generate_image(
            prompt,
            enhance=p.get("enhance", True),
            seed=p.get("seed"),
            account_id=task.get("account_id"),
            photo_model_id=p.get("photo_model_id"),
        )

    def run_edit(task: dict) -> dict:
        from photo_ops import apply_photo_op
        p = store.loads(task["payload_json"], {}) or {}
        image = p.get("image") or ""
        instruction = p.get("instruction") or p.get("prompt") or ""
        if not str(image).strip():
            raise RuntimeError("нет исходного изображения для редактирования")
        if not str(instruction).strip():
            raise RuntimeError("нет инструкции для редактирования фото")
        return apply_photo_op(
            image,
            instruction,
            seed=p.get("seed"),
            account_id=task.get("account_id"),
            photo_model_id=p.get("photo_model_id"),
        )

    def run_slides(task: dict) -> dict:
        from media import make_slides
        p = store.loads(task["payload_json"], {}) or {}
        return make_slides(p.get("topic") or p.get("prompt") or "")

    def run_research(task: dict) -> dict:
        from websearch import answer_web
        p = store.loads(task["payload_json"], {}) or {}
        q = p.get("query") or p.get("prompt") or ""
        return answer_web(q, user_id=task.get("account_id"))

    def run_learn(task: dict) -> dict:
        from web_learner import learn_topic
        p = store.loads(task["payload_json"], {}) or {}
        return learn_topic(p.get("topic") or p.get("prompt") or "")

    def run_chat(task: dict) -> dict:
        from ai_backend import chat
        import chat_persist as cp
        p = store.loads(task["payload_json"], {}) or {}
        messages = p.get("messages") or []
        packed = cp.packed_for_llm(
            messages,
            account_id=task.get("account_id") or "default",
            bot_id=task.get("bot_id") or None,
        )
        answer = chat(packed)
        return {"type": "chat", "answer": answer}

    def run_code(task: dict) -> dict:
        from coder import build_zip
        import chat_persist as cp
        p = store.loads(task["payload_json"], {}) or {}
        prompt = p.get("prompt") or p.get("task") or ""
        context = p.get("context") or []
        sid = (task.get("session_id") or "").strip()
        if sid:
            stored = cp.as_llm_messages(sid, limit=0)
            if stored:
                context = stored
        out = build_zip(prompt, context=context)
        out["type"] = "code"
        return out

    def run_search(task: dict) -> dict:
        from websearch import answer_web
        p = store.loads(task["payload_json"], {}) or {}
        q = p.get("query") or p.get("prompt") or ""
        out = answer_web(q, user_id=task.get("account_id"))
        if not (out.get("sources") or []):
            raise RuntimeError(out.get("answer") or "поиск не вернул источники")
        return out

    register("image", run_image)
    register("edit", run_edit)
    register("image_edit", run_edit)
    register("search", run_search)
    register("slides", run_slides)
    register("research", run_research)
    register("learn", run_learn)
    register("chat", run_chat)
    register("code", run_code)


def enqueue(
    account_id: str,
    kind: str,
    payload: dict,
    bot_id: str | None = None,
    session_id: str | None = None,
) -> dict:
    store.init()
    k = (kind or "").strip().lower()
    if k not in VALID_KINDS:
        raise ValueError(f"неизвестный тип задачи: {kind}")
    acc = (account_id or "").strip()
    if not acc:
        raise ValueError("нужен user_id")
    sid = (session_id or "").strip()
    if sid:
        import chat_persist as cp
        sess = cp.get_session(sid)
        if not sess or sess.get("account_id") != acc:
            raise ValueError("чат не найден")
    if bot_id:
        import bots_manager as bm
        try:
            bm.get_bot(acc, bot_id)
        except KeyError:
            raise ValueError("бот не найден")
    tid = store.new_id(16)
    ts = store.now()
    store.execute(
        "INSERT INTO tasks (id, account_id, bot_id, session_id, kind, payload_json, "
        "status, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (
            tid,
            acc,
            (bot_id or "").strip(),
            (session_id or "").strip(),
            k,
            store.dumps(payload or {}),
            "queued",
            ts,
        ),
    )
    _wake.set()
    if not _worker_started:
        start_worker()
    return get_task(tid) or {"id": tid, "status": "queued", "kind": k}


def get_task(task_id: str) -> dict | None:
    store.init()
    row = store.query_one("SELECT * FROM tasks WHERE id=?", (task_id,))
    return _public(row) if row else None


def list_tasks(account_id: str, limit: int = 40, bot_id: str | None = None) -> list[dict]:
    store.init()
    acc = (account_id or "default").strip() or "default"
    if bot_id:
        rows = store.query(
            "SELECT * FROM tasks WHERE account_id=? AND bot_id=? "
            "ORDER BY created_at DESC LIMIT ?",
            (acc, bot_id, limit),
        )
    else:
        rows = store.query(
            "SELECT * FROM tasks WHERE account_id=? ORDER BY created_at DESC LIMIT ?",
            (acc, limit),
        )
    return [_public(r, compact=True) for r in rows]


_HEAVY_RESULT_KEYS = ("image_b64", "html_b64", "zip_b64", "reference_b64")


def _compact_result(result: dict | None) -> dict | None:
    if not isinstance(result, dict):
        return result
    out = {k: v for k, v in result.items() if k not in _HEAVY_RESULT_KEYS}
    media_id = str(out.get("media_id") or "").strip()
    if media_id:
        out["media_url"] = f"/media/{media_id}"
        out["image"] = True
    return out


def _public(row: dict, compact: bool = False) -> dict:
    result = store.loads(row.get("result_json"), None)
    payload = store.loads(row.get("payload_json"), {}) or {}
    if compact:
        result = _compact_result(result if isinstance(result, dict) else None)
    elif isinstance(result, dict) and result.get("media_id"):
        result = dict(result)
        result["media_url"] = f"/media/{result['media_id']}"
    return {
        "id": row["id"],
        "account_id": row["account_id"],
        "bot_id": row.get("bot_id") or "",
        "session_id": row.get("session_id") or "",
        "kind": row["kind"],
        "status": row["status"],
        "payload": {k: v for k, v in payload.items() if k not in ("image", "reference_b64")},
        "result": result,
        "error": row.get("error"),
        "created_at": row.get("created_at"),
        "started_at": row.get("started_at"),
        "finished_at": row.get("finished_at"),
    }


def recover_interrupted() -> int:
    store.init()
    cur = store.execute(
        "UPDATE tasks SET status='queued', started_at=NULL WHERE status='running'"
    )
    return int(cur.rowcount or 0)


def _claim_next() -> dict | None:
    with store._lock:
        conn = store.get_conn()
        row = conn.execute(
            "SELECT * FROM tasks WHERE status='queued' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        ts = store.now()
        cur = conn.execute(
            "UPDATE tasks SET status='running', started_at=? WHERE id=? AND status='queued'",
            (ts, row["id"]),
        )
        conn.commit()
        if cur.rowcount != 1:
            return None
        fresh = conn.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()
        return dict(fresh) if fresh else None


def _finish(task_id: str, status: str, result: dict | None = None, error: str | None = None) -> None:
    store.execute(
        "UPDATE tasks SET status=?, result_json=?, error=?, finished_at=? WHERE id=?",
        (status, store.dumps(result) if result is not None else None, error, store.now(), task_id),
    )


def _land_result(task: dict, result: dict) -> None:
    """Результат задачи кладём в историю чата и короткую память."""
    import chat_persist as cp
    from context_pack import clip

    acc = task.get("account_id") or "default"
    bot_id = task.get("bot_id") or None
    sid = (task.get("session_id") or "").strip() or None
    kind = task.get("kind") or "chat"
    payload = store.loads(task.get("payload_json"), {}) or {}
    prompt = payload.get("prompt") or payload.get("query") or payload.get("topic") or payload.get("instruction") or ""

    summary = ""
    extra: dict[str, Any] = {"task_id": task["id"], "kind": kind}
    skip_chat = bool(payload.get("skip_chat"))
    if kind in IMAGE_KINDS and result.get("image_b64") and bot_id:
        try:
            import bots_manager as bm
            assign = bool(payload.get("assign_avatar"))
            first_self = bool(payload.get("self_photo")) and not bm.has_avatar(acc, bot_id)
            if assign or first_self:
                saved_av = bm.assign_generated_avatar(acc, bot_id, result.get("image_b64"))
                result["avatar_assigned"] = True
                result["avatar_url"] = saved_av.get("avatar_url")
                result["reference_image_url"] = saved_av.get("reference_image_url")
                result["bot_id"] = bot_id
                extra["avatar_assigned"] = True
        except Exception as ae:
            print(f"[tasks] avatar assign: {ae}")
    if skip_chat:
        return
    if kind in IMAGE_KINDS:
        caption = clip(str(prompt), 180).strip()
        if kind in ("edit", "image_edit"):
            summary = caption or "Правка фото"
        else:
            summary = caption or "Фото"
        extra["image"] = True
        extra["mime"] = result.get("mime")
        extra["engine"] = result.get("engine")
        # картинку храним в extra, текст — краткий
        extra["image_b64"] = result.get("image_b64")
        extra["url"] = result.get("url")
        if result.get("image_b64"):
            try:
                import media_store
                saved = media_store.save_b64(
                    acc, result.get("image_b64"),
                    mime=result.get("mime") or "image/png",
                    session_id=sid, bot_id=bot_id, kind=kind,
                )
                extra["media_id"] = saved["id"]
                result["media_id"] = saved["id"]
            except Exception as me:
                print(f"[tasks] media save: {me}")
    elif kind in ("search", "research"):
        summary = str(result.get("answer") or "")[:4000]
        extra["sources"] = result.get("sources") or []
    elif kind == "slides":
        summary = f"Презентация: {result.get('title') or prompt} ({result.get('count') or 0} слайдов)"
        extra["html_b64"] = result.get("html_b64")
        extra["file_name"] = result.get("file_name")
    elif kind == "learn":
        summary = str(result.get("report") or result.get("answer") or "Тема изучена.")[:4000]
    elif kind == "code":
        files = result.get("files") or []
        note = str(result.get("note") or "Готовый проект.")
        listing = "\n".join(f"- {name}" for name in files[:20])
        summary = (note + ("\n\nФайлы:\n" + listing if listing else "")).strip()[:8000]
        extra["code"] = True
        extra["files"] = files
        extra["zip_name"] = result.get("zip_name")
        extra["preview_url"] = result.get("preview_url")
        extra["project"] = result.get("project")
        if result.get("text"):
            summary = str(result.get("text"))[:8000]
    else:
        summary = str(result.get("answer") or result)[:4000]

    try:
        sess = cp.ensure_session(acc, session_id=sid, bot_id=bot_id, title=clip(str(prompt), 42) or "Задача")
        sid = sess["id"]
        if prompt:
            # не дублируем user, если UI уже записал
            last = cp.load_messages(sid, limit=1)
            already = bool(last and last[-1].get("role") == "user")
            if not already:
                cp.append_message(sid, "user", prompt)
        cp.append_message(sid, "assistant", summary, extra=extra)
        store.execute("UPDATE tasks SET session_id=? WHERE id=?", (sid, task["id"]))
    except Exception as e:
        print(f"[tasks] land result failed: {e}")


def run_once() -> dict | None:
    """Выполнить одну queued-задачу (для тестов и воркера)."""
    _default_executors()
    task = _claim_next()
    if not task:
        return None
    kind = task.get("kind") or ""
    fn = _executors.get(kind)
    try:
        if not fn:
            raise RuntimeError(f"нет исполнителя для {kind}")
        result = fn(task) or {}
        if not isinstance(result, dict):
            result = {"answer": str(result)}
        # Сначала кладём результат в чат, потом status=done — UI после poll сразу видит историю.
        _land_result(task, result)
        _finish(task["id"], "done", result=result)
        return get_task(task["id"])
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"[tasks] {task['id']} failed: {err}\n{traceback.format_exc()}")
        _finish(task["id"], "failed", error=err)
        return get_task(task["id"])


def _loop() -> None:
    recover_interrupted()
    while not _stop.is_set():
        try:
            done = run_once()
            if done is None:
                _wake.wait(timeout=1.0)
                _wake.clear()
        except Exception as e:
            print(f"[tasks] worker loop: {e}")
            time.sleep(1.0)


def start_worker() -> None:
    global _worker_started, _thread
    if _worker_started and _thread is not None and _thread.is_alive():
        return
    if _thread is not None and _thread.is_alive():
        stop_worker()
    _default_executors()
    try:
        store.init()
        recover_interrupted()
    except Exception as e:
        print(f"[tasks] store init failed: {e}")
        return
    _stop.clear()
    _thread = threading.Thread(target=_loop, name="ayvia-task-worker", daemon=True)
    _thread.start()
    _worker_started = True


def stop_worker() -> None:
    global _worker_started, _thread
    _stop.set()
    _wake.set()
    th = _thread
    if th is not None and th.is_alive() and threading.current_thread() is not th:
        th.join(timeout=2.0)
    _worker_started = False
    if th is None or not th.is_alive():
        _thread = None


def reset_for_tests() -> None:
    """Остановить воркер и очистить реестр исполнителей (тесты)."""
    stop_worker()
    _executors.clear()
