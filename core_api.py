from __future__ import annotations
"""HTTP API: чаты, память, фоновые задачи, именованные фото-модели. Всё по user_id токена."""
import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import chat_persist as cp
import media_store
import named_photo_models as npm
import task_runner as tr
from auth_api import current_user, scoped_user_id

router = APIRouter(tags=["core"])


class SessionIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    bot_id: str | None = None
    title: str | None = None
    session_id: str | None = None


class MessageIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    role: str
    content: str | list | dict
    extra: dict | None = None


class MemoryFactIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    bot_id: str | None = None
    key: str = Field(..., min_length=1, max_length=120)
    value: str = Field(..., max_length=4000)


class TaskIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    bot_id: str | None = None
    session_id: str | None = None
    chat_id: str | None = None
    kind: str
    payload: dict = Field(default_factory=dict)


class PhotoModelIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    name: str = Field(..., min_length=1, max_length=80)
    description: str = ""
    appearance: str = ""
    seed: int | None = None


class PhotoModelPatch(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    name: str | None = None
    description: str | None = None
    appearance: str | None = None
    seed: int | None = None


class PhotoRefIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    image_b64: str


class ResolveIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    prompt: str
    photo_model_id: str | None = None


class VoicePrefIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    bot_id: str | None = None
    voice: str


def mount_core(app) -> None:
    from auth_api import router as auth_router
    app.include_router(auth_router)
    app.include_router(router)

    @app.on_event("startup")
    def _start_task_worker() -> None:
        tr.start_worker()

    @app.on_event("shutdown")
    def _stop_task_worker() -> None:
        tr.stop_worker()


def _uid(user: dict, *claimed: str | None) -> str:
    uid = user["id"]
    for c in claimed:
        scoped_user_id(user, c)
    return uid


@router.get("/voice")
@router.get("/api/voice")
def get_voice_state(bot_id: str | None = None, user: dict = Depends(current_user)):
    from voice_prefs import state_for
    if bot_id:
        import bots_manager as bm
        try:
            bm.get_bot(user["id"], bot_id)
        except KeyError:
            raise HTTPException(404, "бот не найден")
    return state_for(user["id"], bot_id)


@router.post("/voice")
@router.post("/api/voice")
def set_voice_state(body: VoicePrefIn, user: dict = Depends(current_user)):
    uid = _uid(user, body.account_id, body.user_id)
    from voice_prefs import set_voice, state_for
    if body.bot_id:
        import bots_manager as bm
        try:
            bm.get_bot(uid, body.bot_id)
        except KeyError:
            raise HTTPException(404, "бот не найден")
    try:
        set_voice(uid, body.voice, bot_id=body.bot_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return state_for(uid, body.bot_id)


@router.get("/health")
def health():
    sd = {"ok": False}
    ollama = {"ok": False}
    try:
        import os
        import httpx
        url = (os.getenv("SD_NODE_URL") or "http://127.0.0.1:7860").rstrip("/")
        r = httpx.get(f"{url}/health", timeout=3)
        sd = {"ok": r.status_code < 400, "body": (r.text or "")[:80]}
    except Exception as e:
        sd = {"ok": False, "error": str(e)[:120]}
    models: list[str] = []
    try:
        import os
        import httpx
        ollama_url = (os.getenv("OLLAMA_URL") or os.getenv("AYVIA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        if ollama_url.endswith("/v1"):
            ollama_url = ollama_url[: -len("/v1")]
        r = httpx.get(f"{ollama_url}/api/tags", timeout=2)
        ollama = {"ok": r.status_code < 400}
        if r.status_code < 400:
            payload = {}
            try:
                payload = r.json() if getattr(r, "content", True) else {}
            except Exception:
                try:
                    payload = json.loads(getattr(r, "text", "") or "{}")
                except Exception:
                    payload = {}
            for item in (payload or {}).get("models") or []:
                name = str((item or {}).get("name") or "").strip()
                if name:
                    models.append(name)
            ollama["models"] = models
            ollama["model"] = (os.getenv("OLLAMA_MODEL") or os.getenv("AYVIA_MODEL") or "").strip()
    except Exception as e:
        ollama = {"ok": False, "error": str(e)[:120]}
    search = {"ok": False}
    try:
        from websearch import search_available
        search = search_available()
    except Exception as e:
        search = {"ok": False, "error": str(e)[:120]}
    return {
        "ok": True,
        "service": "ayvia-ai",
        "chat_ok": bool(ollama.get("ok")),
        "ollama": ollama,
        "sd_node": sd,
        "search": search,
        "models": models,
    }


@router.get("/ollama/models")
def list_ollama_models(user: dict = Depends(current_user)):
    import os
    import httpx

    ollama_url = (os.getenv("OLLAMA_URL") or os.getenv("AYVIA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
    if ollama_url.endswith("/v1"):
        ollama_url = ollama_url[: -len("/v1")]
    try:
        r = httpx.get(f"{ollama_url}/api/tags", timeout=4)
        r.raise_for_status()
        payload = r.json() if r.content else {}
    except Exception as e:
        raise HTTPException(502, f"не удалось получить список моделей Ollama: {e}")
    names = []
    for item in payload.get("models") or []:
        name = str((item or {}).get("name") or "").strip()
        if name:
            names.append(name)
    active = (os.getenv("OLLAMA_MODEL") or os.getenv("AYVIA_MODEL") or "").strip()
    return {"models": names, "active": active}


@router.post("/chats")
def create_chat(body: SessionIn, user: dict = Depends(current_user)):
    uid = _uid(user, body.account_id, body.user_id)
    try:
        sess = cp.ensure_session(uid, session_id=body.session_id, bot_id=body.bot_id, title=body.title)
    except PermissionError:
        raise HTTPException(404, "чат не найден")
    return {"ok": True, "session": sess}


@router.get("/chats")
def list_my_chats(bot_id: str | None = None, limit: int = 40, user: dict = Depends(current_user)):
    return {"sessions": cp.list_sessions(user["id"], bot_id=bot_id, limit=limit)}


@router.get("/chats/{account_id}")
def list_chats(account_id: str, bot_id: str | None = None, limit: int = 40, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    return {"sessions": cp.list_sessions(uid, bot_id=bot_id, limit=limit)}


@router.get("/chats/{account_id}/{session_id}")
def get_chat(account_id: str, session_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    sess = cp.get_session(session_id)
    if not sess or sess["account_id"] != uid:
        raise HTTPException(404, "чат не найден")
    return {"session": sess, "messages": cp.public_messages(cp.load_messages(session_id, limit=0))}


@router.post("/chats/{account_id}/{session_id}/messages")
def add_chat_message(account_id: str, session_id: str, body: MessageIn, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    sess = cp.get_session(session_id)
    if not sess or sess["account_id"] != uid:
        raise HTTPException(404, "чат не найден")
    if body.role not in ("user", "assistant", "system"):
        raise HTTPException(400, "неверная роль")
    msg = cp.append_message(session_id, body.role, body.content, extra=body.extra)
    if body.role == "user":
        from context_pack import content_to_text
        cp.absorb_user_text(uid, content_to_text(body.content), bot_id=sess.get("bot_id") or None)
    return {"ok": True, "message": msg}


@router.delete("/chats/{account_id}/{session_id}")
def delete_chat(account_id: str, session_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    if not cp.delete_session(uid, session_id):
        raise HTTPException(404, "чат не найден")
    return {"ok": True}


@router.get("/memory")
def get_my_memory(bot_id: str | None = None, limit: int = 50, user: dict = Depends(current_user)):
    return {"facts": cp.recall(user["id"], bot_id=bot_id, limit=limit)}


@router.get("/memory/{account_id}")
def get_account_memory(account_id: str, bot_id: str | None = None, limit: int = 50, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    return {"facts": cp.recall(uid, bot_id=bot_id, limit=limit)}


@router.post("/memory/{account_id}")
def set_account_memory(account_id: str, body: MemoryFactIn, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    if body.bot_id:
        import bots_manager as bm
        try:
            bm.get_bot(uid, body.bot_id)
        except KeyError:
            raise HTTPException(404, "бот не найден")
    cp.remember(uid, body.key, body.value, bot_id=body.bot_id)
    return {"ok": True}


@router.delete("/memory/{account_id}/{key}")
def delete_account_memory(account_id: str, key: str, bot_id: str | None = None, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    ok = cp.forget(uid, key, bot_id=bot_id)
    if not ok:
        raise HTTPException(404, "факт не найден")
    return {"ok": True}


def _create_task(body: TaskIn, user: dict) -> dict:
    uid = _uid(user, body.account_id, body.user_id)
    sid = (body.session_id or body.chat_id or "").strip() or None
    if sid:
        sess = cp.get_session(sid)
        if not sess or sess["account_id"] != uid:
            raise HTTPException(404, "чат не найден")
    if body.bot_id:
        import bots_manager as bm
        try:
            bm.get_bot(uid, body.bot_id)
        except KeyError:
            raise HTTPException(404, "бот не найден")
    try:
        kind = (body.kind or "").strip().lower()
        if kind in ("image", "edit", "image_edit"):
            import bg_tasks
            task = bg_tasks.enqueue_photo(
                uid, kind, body.payload, bot_id=body.bot_id, session_id=sid, chat_id=body.chat_id,
            )
        else:
            task = tr.enqueue(uid, body.kind, body.payload, bot_id=body.bot_id, session_id=sid)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "task": task, "task_id": task.get("id"), "user_id": uid}


@router.post("/tasks")
@router.post("/api/tasks")
def create_task(body: TaskIn, user: dict = Depends(current_user)):
    return _create_task(body, user)


@router.get("/tasks")
@router.get("/api/tasks")
def list_my_tasks(bot_id: str | None = None, limit: int = 40, user: dict = Depends(current_user)):
    return {"tasks": tr.list_tasks(user["id"], limit=limit, bot_id=bot_id)}


@router.get("/tasks/{account_id}")
def list_account_tasks(account_id: str, bot_id: str | None = None, limit: int = 40, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    return {"tasks": tr.list_tasks(uid, limit=limit, bot_id=bot_id)}


@router.get("/tasks/{account_id}/{task_id}")
def get_account_task(account_id: str, task_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    task = tr.get_task(task_id)
    if not task or task["account_id"] != uid:
        raise HTTPException(404, "задача не найдена")
    return {"task": task}


@router.get("/api/tasks/{task_id}")
def get_my_task(task_id: str, user: dict = Depends(current_user)):
    task = tr.get_task(task_id)
    if not task or task["account_id"] != user["id"]:
        raise HTTPException(404, "задача не найдена")
    return {"task": task}


@router.get("/photo-models")
def list_my_photo_models(user: dict = Depends(current_user)):
    return {"models": npm.list_models(user["id"])}


@router.get("/photo-models/{account_id}")
def list_photo_models(account_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    return {"models": npm.list_models(uid)}


@router.post("/photo-models")
def create_photo_model(body: PhotoModelIn, user: dict = Depends(current_user)):
    uid = _uid(user, body.account_id, body.user_id)
    try:
        model = npm.create_model(uid, body.name, body.description, body.appearance, body.seed)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "model": model}


@router.get("/photo-models/{account_id}/{model_id}")
def get_photo_model(account_id: str, model_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        return npm.get_model(uid, model_id)
    except KeyError:
        raise HTTPException(404, "модель не найдена")


@router.patch("/photo-models/{account_id}/{model_id}")
def patch_photo_model(account_id: str, model_id: str, body: PhotoModelPatch, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    try:
        model = npm.update_model(
            uid, model_id,
            name=body.name, description=body.description,
            appearance=body.appearance, seed=body.seed,
        )
    except KeyError:
        raise HTTPException(404, "модель не найдена")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "model": model}


@router.delete("/photo-models/{account_id}/{model_id}")
def delete_photo_model(account_id: str, model_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    if not npm.delete_model(uid, model_id):
        raise HTTPException(404, "модель не найдена")
    return {"ok": True}


@router.post("/photo-models/{account_id}/{model_id}/refs")
def add_photo_ref(account_id: str, model_id: str, body: PhotoRefIn, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    try:
        ref = npm.add_ref(uid, model_id, body.image_b64)
    except KeyError:
        raise HTTPException(404, "модель не найдена")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "ref": ref}


@router.get("/photo-models/{account_id}/{model_id}/refs/{ref_id}")
def get_photo_ref(account_id: str, model_id: str, ref_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        ref = npm.get_ref(uid, model_id, ref_id)
    except KeyError:
        raise HTTPException(404, "референс не найден")
    if not ref.get("exists"):
        raise HTTPException(404, "референс не найден")
    return FileResponse(ref["path"], media_type=ref.get("mime") or "image/png")


@router.delete("/photo-models/{account_id}/{model_id}/refs/{ref_id}")
def delete_photo_ref(account_id: str, model_id: str, ref_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        ok = npm.delete_ref(uid, model_id, ref_id)
    except KeyError:
        raise HTTPException(404, "модель не найдена")
    if not ok:
        raise HTTPException(404, "референс не найден")
    return {"ok": True}


@router.post("/photo-models/resolve")
def resolve_photo_model(body: ResolveIn, user: dict = Depends(current_user)):
    uid = _uid(user, body.account_id, body.user_id)
    hit = npm.resolve_for_prompt(uid, body.prompt, body.photo_model_id)
    if not hit:
        return {"matched": False}
    return {
        "matched": True,
        "name": hit["name"],
        "seed": hit["seed"],
        "use_edit": hit["use_edit"],
        "prompt": hit["prompt"],
        "model_id": hit["model"]["id"],
        "has_reference": bool(hit.get("reference_b64")),
    }


@router.get("/media")
def list_media(user: dict = Depends(current_user)):
    return {"media": media_store.list_owned(user["id"])}


@router.get("/media/{media_id}")
def get_media(media_id: str, user: dict = Depends(current_user)):
    row = media_store.get_owned(user["id"], media_id)
    if not row:
        raise HTTPException(404, "файл не найден")
    return FileResponse(row["path"], media_type=row.get("mime") or "image/png")
