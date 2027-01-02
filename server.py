"""
Ayvia AI — обновлённый сервер-координатор (FastAPI).
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
import re
import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, FileResponse, JSONResponse, StreamingResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from pathlib import Path as _Path
from pydantic import BaseModel

from ai_backend import (
    chat, get_config, set_config, status as providers_status,
    set_provider, set_primary, VisionUnavailable,
    get_voice, set_voice, set_local_vision, set_image_engine,
)
from laws import ask_constitution
from reader import answer_from_url
from browser import fetch_page_sync
from coder import build_zip, propose
from media import generate_image, make_slides, DisallowedContent
from websearch import answer_web
from router import classify, is_big_project, is_build_cmd, extract_url, is_mobile, is_learn
from intent import wants_screen_agent, wants_web_search
from mobile_builder import build_mobile_zip
from web_learner import learn_topic
from github_publisher import list_repos, read_repo_file, publish_files
from google_tools import get_auth_url, exchange_code, google_status, list_drive_files

CHAIN_URL = os.getenv("AYVIA_CHAIN_URL", "http://localhost:8167")
ADMIN_KEY = os.getenv("AYVIA_ADMIN_KEY", "")

app = FastAPI(title="Ayvia AI Coordinator Pro")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"]
)


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(request, exc: StarletteHTTPException):
    detail = exc.detail
    if not isinstance(detail, str):
        detail = str(detail)
    return JSONResponse({"detail": detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request, exc: RequestValidationError):
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        msg = err.get("msg") or "неверное поле"
        parts.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(
        {"detail": "неверные данные запроса: " + "; ".join(parts) if parts else "неверные данные запроса"},
        status_code=422,
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request, exc: Exception):
    return JSONResponse(
        {"detail": f"ошибка сервера: {type(exc).__name__}: {exc}"},
        status_code=500,
    )

from gpu_pool import router as gpu_router  # noqa: E402
app.include_router(gpu_router)
from live_browser import router as live_browser_router  # noqa: E402
app.include_router(live_browser_router)
from autonomous_agent import router as auto_agent_router  # noqa: E402
app.include_router(auto_agent_router)
from manual_browser import router as manual_router  # noqa: E402
app.include_router(manual_router)
from memory_api import router as memory_router  # noqa: E402
app.include_router(memory_router)
from dataset_trainer import router as train_router  # noqa: E402
app.include_router(train_router)
from server_train_hooks import router as vision_router  # noqa: E402
app.include_router(vision_router)
from bots_api import router as bots_router, api_router as bots_api_router  # noqa: E402
app.include_router(bots_router)
app.include_router(bots_api_router)
from hf_sync_api import router as hf_sync_router  # noqa: E402
app.include_router(hf_sync_router)
from core_api import mount_core  # noqa: E402
mount_core(app)
from auth_api import current_user, scoped_user_id  # noqa: E402

def _admin(key: str):
    if not ADMIN_KEY or key != ADMIN_KEY:
        raise HTTPException(401, "неверный или не заданный админ-ключ")

@app.get("/")
def root():
    return {
        "service": "Ayvia AI Pro",
        "status": "ok",
        "local_only": True,
        "note": "Без обязательного LiveKit/облаков. Мультиботы: /bots",
        "endpoints": [
            "/chat", "/assistant", "/code_task", "/image", "/search",
            "/slides", "/tts", "/ask_law", "/read", "/browse",
            "/bots", "/bots/{account}/{id}/chat",
            "/chats", "/tasks", "/photo-models", "/health",
            "/github/repos", "/github/file", "/github/publish",
            "/auth/google/login", "/auth/google/callback", "/google/status", "/google/drive",
            "/balance/{id}", "/ledger", "/stats", "/admin/providers", "/docs",
            "/agent/browse", "/agent/auto-run", "/agent/auto-status", "/agent/screen",
            "/train/status", "/train/start", "/train/collect/text", "/train/collect/image",
            "/train/collect/video", "/train/collect/voice", "/vision/describe", "/vision/video",
            "/api/hf-sync/status", "/api/hf-sync/run",
        ],
    }

class ChatIn(BaseModel):
    messages: list[dict]
    served_by: str | None = None
    account_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    bot_id: str | None = None

class CodeIn(BaseModel):
    task: str
    served_by: str | None = None

class AssistIn(BaseModel):
    messages: list[dict]
    served_by: str | None = None
    account_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    chat_id: str | None = None
    bot_id: str | None = None
    background: bool = False
    photo_model_id: str | None = None
    stream: bool = False
    model: str | None = None

class TtsIn(BaseModel):
    text: str
    lang: str | None = None
    voice: str | None = None
    bot_id: str | None = None
    account_id: str | None = None
    user_id: str | None = None

class ImageIn(BaseModel):
    prompt: str
    served_by: str | None = None
    account_id: str | None = None
    user_id: str | None = None
    photo_model_id: str | None = None
    seed: int | None = None
    background: bool = False
    session_id: str | None = None
    chat_id: str | None = None
    bot_id: str | None = None

class EditIn(BaseModel):
    image: str
    instruction: str
    served_by: str | None = None
    account_id: str | None = None
    user_id: str | None = None
    photo_model_id: str | None = None
    seed: int | None = None
    background: bool = False
    session_id: str | None = None
    chat_id: str | None = None
    bot_id: str | None = None

class SearchIn(BaseModel):
    query: str
    served_by: str | None = None

class SlidesIn(BaseModel):
    topic: str
    served_by: str | None = None

class LawIn(BaseModel):
    question: str

class ReadIn(BaseModel):
    url: str
    question: str = "Кратко перескажи, о чём эта страница."
    wait_js: bool = True

class GitHubFileIn(BaseModel):
    key: str
    repo: str
    path: str
    branch: str | None = None
    token: str | None = None

class GitHubPublishIn(BaseModel):
    key: str
    repo: str | None = None
    files: dict[str, str]
    commit_message: str = "Update via Ayvia AI"
    branch: str | None = None
    token: str | None = None

class ModelIn(BaseModel):
    key: str
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None

def _last_user_message(messages: list[dict]) -> dict | None:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            return m
    return None


def _content_has_image(content) -> bool:
    if isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
        return True
    return isinstance(content, str) and content.startswith("data:image")


def _has_image(messages: list[dict]) -> bool:
    last = _last_user_message(messages)
    return bool(last) and _content_has_image(last.get("content"))

def _strip_images(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            txt = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            out.append({"role": m.get("role"), "content": txt or "(изображение)"})
        else:
            out.append(m)
    return out

def _credit(worker: str | None, wtype: str, units: float, detail: str):
    if not worker:
        return

    def _send():
        try:
            httpx.post(f"{CHAIN_URL}/work", timeout=10, json={
                "worker_id": worker, "work_type": wtype, "units": units, "detail": detail
            })
        except Exception:
            pass

    try:
        import threading
        threading.Thread(target=_send, daemon=True).start()
    except Exception:
        _send()


def _account(body, user: dict) -> str:
    scoped_user_id(user, getattr(body, "account_id", None))
    scoped_user_id(user, getattr(body, "user_id", None))
    return user["id"]


def _session_id(body) -> str | None:
    sid = getattr(body, "session_id", None) or getattr(body, "chat_id", None)
    sid = (sid or "").strip()
    return sid or None


_DESCRIBE_PHOTO_RE = re.compile(
    r"(опиши|что\s+(на|изображ)|describe|what('s| is)\s+(on|in)|анализ\s+фото|"
    r"who is|кто\s+(на|это)|где\s+на\s+фото)",
    re.I,
)
_EDIT_PHOTO_RE = re.compile(
    r"(измен|помен|замен|добав|убер|перекрас|сделай|фон|edit|удали|надень|надет|"
    r"очки|шапк|achki|ochki|naden|nadet|shapku|glasses|wear|put on|remove|\badd\b)",
    re.I,
)


def _resolve_photo_edit(uid: str, body, text: str) -> tuple[bool, str | None, dict | None]:
    """Return (should_edit, image, local_intent). Local ops may reuse the latest chat photo."""
    import photo_ops

    has_img = _has_image(getattr(body, "messages", None) or [])
    intent = photo_ops.detect_edit_intent(text, has_image=has_img)
    attached = _last_user_image(body.messages) if has_img else None
    if intent and not attached:
        attached = photo_ops.latest_chat_image(
            body.messages, session_id=_session_id(body), user_id=uid,
        )
    wants = bool(attached) and (bool(intent) or (has_img and _wants_photo_edit(text)))
    if intent and not attached and not _photo_op_needs_upload(text, intent):
        intent = None
    return wants, attached, intent


def _photo_op_needs_upload(text: str, intent: dict | None) -> bool:
    """Coloring always needs a photo. Write/add only intercept chat when the text is about an image."""
    if not intent:
        return False
    if intent.get("op") == "photo_to_coloring":
        return True
    return bool(re.search(
        r"(фото|картин|photo|image|снимк|նկար|на\s+н[её]м|on\s+(it|this|the\s+photo))",
        text or "",
        re.I,
    ))


def _queue_photo_edit(uid: str, body, text: str, image: str):
    return _enqueue_bg(uid, body, "image_edit", {
        "image": image,
        "instruction": text,
        "prompt": text,
        "photo_model_id": getattr(body, "photo_model_id", None),
    })


def _wants_photo_edit(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _DESCRIBE_PHOTO_RE.search(t):
        return False
    if _EDIT_PHOTO_RE.search(t):
        return True
    if t.endswith(("?", "？")):
        return False
    if re.match(r"^(что|как|кто|где|зачем|почему|why|what|how|who)\b", t, re.I):
        return False
    return True


def _last_user_image(messages: list[dict]) -> str | None:
    last = _last_user_message(messages)
    if not last:
        return None
    c = last.get("content")
    if isinstance(c, list):
        for p in c:
            if isinstance(p, dict) and p.get("type") == "image_url":
                url = ((p.get("image_url") or {}) if isinstance(p.get("image_url"), dict) else {}).get("url")
                if url:
                    return url
    elif isinstance(c, str) and c.startswith("data:image"):
        return c
    return None


def _task_response(uid: str, task: dict, session_id: str | None) -> dict:
    return {
        "ok": True,
        "type": "task",
        "task": task,
        "task_id": task.get("id"),
        "session_id": session_id or task.get("session_id"),
        "user_id": uid,
    }


def _persist_assistant(uid: str, body, user_text: str, answer_obj) -> str | None:
    try:
        import chat_persist as cp
        extra = None
        if isinstance(answer_obj, dict):
            text = answer_obj.get("answer") or answer_obj.get("note") or answer_obj.get("title") or ""
            if answer_obj.get("image_b64"):
                extra = {
                    "image": True,
                    "mime": answer_obj.get("mime"),
                    "image_b64": answer_obj.get("image_b64"),
                    "engine": answer_obj.get("engine"),
                }
                try:
                    import media_store
                    saved = media_store.save_b64(
                        uid,
                        answer_obj.get("image_b64"),
                        mime=answer_obj.get("mime") or "image/png",
                        session_id=_session_id(body),
                        bot_id=getattr(body, "bot_id", None),
                        kind="image",
                    )
                    extra["media_id"] = saved["id"]
                    answer_obj["media_id"] = saved["id"]
                except Exception as me:
                    print(f"[media] {me}")
                text = text or "[изображение]"
            assistant_content = text or str(answer_obj.get("type") or "готово")
        else:
            assistant_content = str(answer_obj)
        sid = cp.record_turn(
            uid,
            _session_id(body),
            user_text,
            assistant_content,
            bot_id=getattr(body, "bot_id", None),
            extra=extra,
        )
        return sid
    except PermissionError:
        raise HTTPException(404, "чат не найден")
    except Exception as e:
        print(f"[persist] {e}")
        return _session_id(body)

@app.post("/chat")
def chat_endpoint(body: ChatIn, user: dict = Depends(current_user)):
    uid = _account(body, user)
    from reply_guard import prepare_image_messages

    has_img = _has_image(body.messages)
    caption = _image_caption(body.messages)
    text = _last_user_text(body.messages)
    wants_edit, edit_image_src, local_intent = _resolve_photo_edit(uid, body, text)
    if local_intent and wants_edit and edit_image_src:
        try:
            import photo_ops
            out = photo_ops.apply_photo_op(
                edit_image_src, local_intent,
                account_id=uid, photo_model_id=getattr(body, "photo_model_id", None),
            )
            out["type"] = "image"
            out["ok"] = True
            out["user_id"] = uid
            sid = _persist_assistant(uid, body, text or caption, out)
            out["session_id"] = sid
            out["answer"] = out.get("answer") or "Готово."
            out.pop("bytes", None)
            return out
        except Exception as e:
            raise HTTPException(502, f"не удалось изменить картинку: {e}")
    try:
        msgs = prepare_image_messages(body.messages)
        try:
            import chat_persist as cp
            msgs = cp.packed_for_llm(
                msgs, uid, bot_id=body.bot_id, session_id=_session_id(body),
            )
            msgs = prepare_image_messages(msgs)
        except Exception:
            msgs = prepare_image_messages(body.messages)
        if has_img:
            if body.bot_id:
                try:
                    import bots_manager as bm
                    bm.get_bot(uid, body.bot_id)
                except KeyError:
                    raise HTTPException(404, "бот не найден")
            answer = _safe_image_answer(uid, body, msgs)
        else:
            if body.bot_id and _bot_wants_photo(uid, body.bot_id, text, body.messages, _session_id(body)):
                payload = _bot_photo_payload(uid, body.bot_id, text, getattr(body, "photo_model_id", None))
                return _enqueue_bg(uid, body, "image", payload)
            answer = chat(msgs, vision=False)
            if body.bot_id and _bot_fake_plan_needs_photo(uid, body.bot_id, text, answer, body.messages, _session_id(body)):
                payload = _bot_photo_payload(uid, body.bot_id, text, getattr(body, "photo_model_id", None))
                return _enqueue_bg(uid, body, "image", payload)
            if body.bot_id:
                answer = _scrub_fake_media_plan(answer)
            if not answer or not str(answer).strip():
                answer = "(модель вернула пустой ответ)"
    except VisionUnavailable as e:
        if has_img:
            from reply_guard import VISION_FAIL_RU
            answer = VISION_FAIL_RU
        else:
            raise HTTPException(400, f"Нет модели со зрением: {e}")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[/chat] ERROR: {type(e).__name__}: {e}")
        if has_img:
            from reply_guard import VISION_FAIL_RU
            answer = VISION_FAIL_RU
        else:
            raise HTTPException(502, f"ошибка модели: {type(e).__name__}: {e}")
    _credit(body.served_by, "inference", 1.0, "обслужил /chat")
    sid = _persist_assistant(uid, body, caption, answer)
    return {"answer": answer, "ok": True, "session_id": sid, "user_id": uid}

@app.post("/code_task")
def code_task_endpoint(body: CodeIn):
    try:
        out = build_zip(body.task)
    except Exception as e:
        raise HTTPException(502, f"не удалось собрать код: {e}")
    _credit(body.served_by, "code", 2.0, "собрал проект (zip)")
    return out

@app.get("/preview/{project_id}/{file_path:path}")
def preview_endpoint(project_id: str, file_path: str = "index.html"):
    base = _Path("data/last_preview").resolve()
    target = (base / project_id / (file_path or "index.html")).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise HTTPException(403, "запрещённый путь")
    if not target.is_file():
        raise HTTPException(404, "предпросмотр не найден")
    return FileResponse(str(target))

class LearnIn(BaseModel):
    topic: str
    served_by: str | None = None

@app.post("/learn/topic")
def learn_endpoint(body: LearnIn):
    try:
        rep = learn_topic(body.topic)
    except Exception as e:
        raise HTTPException(502, f"не удалось изучить тему: {e}")
    _credit(body.served_by, "learn", 2.0, "самообучение из интернета")
    return rep

@app.post("/tts")
def tts_endpoint(body: TtsIn, user: dict = Depends(current_user)):
    uid = _account(body, user)
    try:
        from voice import tts
        from voice_prefs import get_voice as user_voice
        chosen = (body.voice or "").strip() or user_voice(uid, body.bot_id)
        out = tts(body.text, body.lang, chosen)
        out["voice"] = out.get("voice") or chosen
        out["user_id"] = uid
        out["bot_id"] = body.bot_id or ""
        return out
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"озвучка недоступна: {e}")

@app.post("/image")
@app.post("/api/image/generate")
def image_endpoint(body: ImageIn, user: dict = Depends(current_user)):
    uid = _account(body, user)
    sid = _session_id(body)
    if body.background:
        try:
            import bg_tasks
            task = bg_tasks.enqueue_image(
                uid, body.prompt,
                photo_model_id=body.photo_model_id, seed=body.seed,
                bot_id=body.bot_id, session_id=sid, chat_id=body.chat_id,
            )
            return _task_response(uid, task, sid)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"не удалось поставить задачу: {e}")
    try:
        out = generate_image(
            body.prompt,
            seed=body.seed,
            account_id=uid,
            photo_model_id=body.photo_model_id,
        )
    except DisallowedContent as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"не удалось сгенерировать картинку: {e}")
    _credit(body.served_by, "image", 1.0, "нарисовал картинку")
    _persist_assistant(uid, body, body.prompt, out)
    return out

@app.post("/edit")
@app.post("/api/image/edit")
def edit_endpoint(body: EditIn, user: dict = Depends(current_user)):
    uid = _account(body, user)
    sid = _session_id(body)
    if body.background:
        try:
            import bg_tasks
            task = bg_tasks.enqueue_image_edit(
                uid, body.image, body.instruction,
                photo_model_id=body.photo_model_id, seed=body.seed,
                bot_id=body.bot_id, session_id=sid, chat_id=body.chat_id,
            )
            return _task_response(uid, task, sid)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"не удалось поставить задачу: {e}")
    try:
        import photo_ops
        out = photo_ops.apply_photo_op(
            body.image, body.instruction,
            seed=body.seed, account_id=uid, photo_model_id=body.photo_model_id,
        )
    except DisallowedContent as e:
        raise HTTPException(400, str(e))
    except VisionUnavailable:
        raise HTTPException(400, "Нужна модель со зрением.")
    except Exception as e:
        raise HTTPException(502, f"не удалось изменить картинку: {e}")
    out["type"] = "image"
    _credit(body.served_by, "edit", 2.0, "изменил картинку")
    _persist_assistant(uid, body, body.instruction, out)
    return out

@app.post("/search")
def search_endpoint(body: SearchIn, user: dict = Depends(current_user)):
    try:
        out = answer_web(body.query, user_id=user["id"])
    except Exception as e:
        raise HTTPException(502, f"поиск не удался: {e}")
    _credit(body.served_by, "search", 1.0, "поиск в интернете")
    return out

@app.post("/slides")
def slides_endpoint(body: SlidesIn):
    try:
        out = make_slides(body.topic)
    except Exception as e:
        raise HTTPException(502, f"не удалось собрать презентацию: {e}")
    _credit(body.served_by, "slides", 2.0, "сделал презентацию")
    return out

@app.post("/read")
def read_endpoint(body: ReadIn):
    try:
        return {"answer": answer_from_url(body.url, body.question)}
    except Exception as e:
        raise HTTPException(502, f"не удалось открыть страницу: {e}")

@app.post("/browse")
def browse_endpoint(body: ReadIn):
    try:
        data = fetch_page_sync(body.url, wait_js=body.wait_js)
    except Exception as e:
        raise HTTPException(502, f"ошибка браузера: {e}")
    if data.get("blocked"):
        raise HTTPException(502, "страница закрыта защитой от ботов")
    return data

@app.get("/github/repos")
def github_repos_endpoint(key: str = "", token: str | None = None):
    _admin(key)
    try:
        return {"repos": list_repos(token=token)}
    except Exception as e:
        raise HTTPException(502, f"ошибка GitHub: {e}")

@app.post("/github/file")
def github_read_file_endpoint(body: GitHubFileIn):
    _admin(body.key)
    try:
        return read_repo_file(body.repo, body.path, branch=body.branch, token=body.token)
    except Exception as e:
        raise HTTPException(502, f"не удалось прочитать файл из GitHub: {e}")

@app.post("/github/publish")
def github_publish_endpoint(body: GitHubPublishIn):
    _admin(body.key)
    repo = body.repo or os.getenv("GITHUB_DEFAULT_REPO", "").strip()
    if not repo:
        raise HTTPException(400, "Укажи repo")
    try:
        return publish_files(
            repo_name=repo,
            files=body.files,
            commit_message=body.commit_message,
            branch=body.branch,
            token=body.token,
        )
    except Exception as e:
        raise HTTPException(502, f"ошибка публикации в GitHub: {e}")

@app.get("/auth/google/login")
def google_login_endpoint():
    try:
        return RedirectResponse(get_auth_url())
    except Exception as e:
        raise HTTPException(400, str(e))

@app.get("/auth/google/callback")
def google_callback_endpoint(code: str):
    try:
        return exchange_code(code)
    except Exception as e:
        raise HTTPException(400, f"ошибка авторизации Google: {e}")

@app.get("/google/status")
def google_status_endpoint():
    return google_status()

@app.get("/google/drive")
def google_drive_endpoint(key: str = "", limit: int = 15):
    _admin(key)
    try:
        return {"files": list_drive_files(limit=limit)}
    except Exception as e:
        raise HTTPException(502, f"ошибка Google Drive: {e}")

def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and p.get("type") == "text":
                        return p.get("text", "")
    return ""


def _image_caption(messages: list[dict], text: str | None = None) -> str:
    from reply_guard import persist_user_caption
    return persist_user_caption(messages, text if text is not None else _last_user_text(messages))


def _safe_image_answer(uid: str, body, messages: list[dict]) -> str:
    """Ответ по фото без 502: таймаут/ошибка зрения → понятный русский текст."""
    from reply_guard import (
        VISION_FAIL_RU,
        VISION_TOO_LARGE_RU,
        image_too_large,
        prepare_image_messages,
    )

    prepared = prepare_image_messages(messages)
    if image_too_large(prepared) or image_too_large(messages):
        return VISION_TOO_LARGE_RU
    try:
        bot_id = getattr(body, "bot_id", None)
        if bot_id:
            import bots_manager as bm
            answer = bm.chat_as_bot(
                uid, bot_id, prepared,
                session_id=_session_id(body), persist=False,
            )
        else:
            answer = chat(prepared, vision=True)
        if not answer or not str(answer).strip():
            return VISION_FAIL_RU
        return str(answer).strip()
    except Exception as e:
        print(f"[vision] {type(e).__name__}: {e}")
        return VISION_FAIL_RU

def _persist_user_prompt(uid: str, body, user_text: str) -> str | None:
    sid = _session_id(body)
    if not user_text:
        return sid
    try:
        import chat_persist as cp
        sess = cp.ensure_session(uid, session_id=sid, bot_id=getattr(body, "bot_id", None))
        sid = sess["id"]
        last = cp.load_messages(sid, limit=1)
        already = last and last[-1].get("role") == "user" and user_text[:40] in str(last[-1].get("content") or "")
        if not already:
            cp.append_message(sid, "user", user_text)
            cp.absorb_user_text(uid, user_text, bot_id=getattr(body, "bot_id", None))
        return sid
    except PermissionError:
        raise HTTPException(404, "чат не найден")
    except Exception as e:
        print(f"[persist-user] {e}")
        return sid


def _bot_wants_screen_agent(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return bool(wants_screen_agent(t) or wants_web_search(t) or extract_url(t))


def _maybe_start_bot_screen_agent(uid: str, body: AssistIn, text: str) -> dict | None:
    if not body.bot_id or not _bot_wants_screen_agent(text):
        return None
    from autonomous_agent import start_for_user
    from voice_prefs import get_voice as user_voice

    started = start_for_user(uid, text)
    if started.get("ok"):
        answer = (
            "Запускаю Экран ИИ и выполняю задачу в браузере: "
            + text
        )
    else:
        answer = started.get("error") or "Не удалось запустить Экран ИИ."
    sid = _persist_assistant(uid, body, text, answer)
    return {
        "type": "chat",
        "answer": answer,
        "bot_id": body.bot_id,
        "session_id": sid,
        "user_id": uid,
        "voice": user_voice(uid, body.bot_id),
        "screen_agent": bool(started.get("ok")),
        "screen_goal": text,
        "screen_started": started,
    }


def _bot_history_user_texts(uid: str, bot_id: str, session_id: str | None = None) -> list[str]:
    texts: list[str] = []
    try:
        import bots_manager as bm
        for row in bm.recent_history(uid, bot_id, limit=16):
            if row.get("role") == "user" and row.get("content"):
                texts.append(str(row.get("content")))
    except Exception:
        pass
    if session_id:
        try:
            import chat_persist as cp
            for row in cp.load_messages(session_id, limit=16):
                if row.get("role") == "user" and row.get("content"):
                    texts.append(str(row.get("content")))
        except Exception:
            pass
    return texts


def _bot_wants_photo(
    uid: str,
    bot_id: str,
    text: str,
    messages: list | None = None,
    session_id: str | None = None,
) -> bool:
    from intent import wants_photo_request
    from bot_identity import is_photo_followup, previous_was_self_photo
    from router import looks_like_image_prompt

    if text and (
        wants_photo_request(text)
        or classify(text) == "image"
        or looks_like_image_prompt(text)
    ):
        return True
    if not text or not is_photo_followup(text):
        return False
    history = _bot_history_user_texts(uid, bot_id, session_id)
    return previous_was_self_photo(messages, extra_user_texts=history, current_text=text)


def _bot_fake_plan_needs_photo(
    uid: str,
    bot_id: str,
    text: str,
    answer: str,
    messages: list | None = None,
    session_id: str | None = None,
) -> bool:
    from reply_guard import looks_like_fake_media_plan
    from bot_identity import is_photo_followup, previous_was_self_photo
    from intent import wants_photo_request

    if not looks_like_fake_media_plan(answer):
        return False
    if _bot_wants_photo(uid, bot_id, text, messages, session_id):
        return True
    from bot_identity import wants_scene_change
    from router import looks_like_image_prompt
    history = _bot_history_user_texts(uid, bot_id, session_id)
    return bool(
        wants_photo_request(text)
        or looks_like_image_prompt(text)
        or is_photo_followup(text)
        or wants_scene_change(text)
        or previous_was_self_photo(messages, extra_user_texts=history, current_text=text)
    )


_FAKE_PLAN_FALLBACK = (
    "Не получилось выполнить этот план. Опиши фото ещё раз, и я его нарисую."
)


def _scrub_fake_media_plan(answer: str) -> str:
    from reply_guard import looks_like_fake_media_plan
    if looks_like_fake_media_plan(answer):
        return _FAKE_PLAN_FALLBACK
    return answer


def _bot_photo_payload(uid: str, bot_id: str, text: str, photo_model_id: str | None) -> dict:
    import bots_manager as bm
    import named_photo_models as npm
    from bot_identity import build_self_photo_prompt, classify_bot_photo_request

    meta = bm.get_bot(uid, bot_id)
    kind = classify_bot_photo_request(text, photo_model_id)
    if kind == "named":
        return {"prompt": text, "photo_model_id": photo_model_id, "self_photo": False}
    if kind == "object":
        return {"prompt": text, "photo_model_id": None, "self_photo": False}
    prompt = build_self_photo_prompt(meta, text)
    pmid = None
    named = npm.find_by_name(uid, meta.get("name") or bot_id)
    if named:
        pmid = named["id"]
        if named.get("appearance"):
            prompt = prompt + ". " + str(named["appearance"])[:400]
    from bot_identity import wants_scene_change
    payload = {
        "prompt": prompt,
        "photo_model_id": pmid,
        "seed": meta.get("photo_seed"),
        "self_photo": True,
        "assign_avatar": not bm.has_avatar(uid, bot_id),
        "scene_change": wants_scene_change(text),
    }
    # Face-crop avatar + low-denoise img2img keeps the portrait and drops nude/bed/full-body.
    # Scene changes go txt2img with the bot seed so pose and setting can actually change.
    if not payload["scene_change"]:
        try:
            av = bm.get_avatar(uid, bot_id)
            import base64
            from pathlib import Path
            raw = Path(av["path"]).read_bytes()
            payload["reference_b64"] = base64.b64encode(raw).decode()
        except Exception:
            ref_url = (meta.get("reference_image_url") or "").strip()
            if ref_url:
                try:
                    av = bm.get_avatar(uid, bot_id)
                    import base64
                    from pathlib import Path
                    raw = Path(av["path"]).read_bytes()
                    payload["reference_b64"] = base64.b64encode(raw).decode()
                except Exception:
                    pass
    return payload


def _enqueue_bg(uid: str, body: AssistIn, kind: str, payload: dict) -> dict:
    sid = _persist_user_prompt(uid, body, _last_user_text(body.messages)) or _session_id(body)
    body.session_id = sid
    body.chat_id = sid
    if kind in ("image", "edit", "image_edit"):
        import bg_tasks
        task = bg_tasks.enqueue_photo(
            uid, kind, payload,
            bot_id=body.bot_id, session_id=sid, chat_id=body.chat_id,
        )
    else:
        from task_runner import enqueue
        task = enqueue(
            uid, kind, payload,
            bot_id=body.bot_id, session_id=sid,
        )
    return _task_response(uid, task, sid)


@app.post("/assistant")
def assistant_endpoint(body: AssistIn, user: dict = Depends(current_user)):
    uid = _account(body, user)
    text = _last_user_text(body.messages)

    try:
        from voice_prefs import apply_voice_command, get_voice as user_voice
        switched = apply_voice_command(uid, text, bot_id=body.bot_id)
        if switched:
            sid = _persist_assistant(uid, body, text, switched["answer"])
            switched["session_id"] = sid
            switched["user_id"] = uid
            switched["bot_id"] = body.bot_id
            return switched
    except Exception as e:
        print(f"[voice] {e}")

    from intent import wants_photo_request
    photo_ask = bool(text) and (wants_photo_request(text) or classify(text) == "image")

    if body.bot_id:
        photo_ask = _bot_wants_photo(uid, body.bot_id, text, body.messages, _session_id(body))
        try:
            import bots_manager as bm
            bm.get_bot(uid, body.bot_id)
        except KeyError:
            raise HTTPException(404, "бот не найден")
        try:
            import bots_manager as bm
            bm.maybe_absorb_appearance(uid, body.bot_id, text)
        except Exception as e:
            print(f"[bot-appearance] {e}")
        if photo_ask:
            try:
                payload = _bot_photo_payload(uid, body.bot_id, text, body.photo_model_id)
                return _enqueue_bg(uid, body, "image", payload)
            except ValueError as e:
                raise HTTPException(400, str(e))
            except Exception as e:
                raise HTTPException(502, f"не удалось поставить задачу: {e}")
        screen_reply = _maybe_start_bot_screen_agent(uid, body, text)
        if screen_reply is not None:
            return screen_reply
        wants_edit, attached, local_intent = _resolve_photo_edit(uid, body, text)
        if wants_edit and attached:
            try:
                return _queue_photo_edit(uid, body, text, attached)
            except ValueError as e:
                raise HTTPException(400, str(e))
            except Exception as e:
                raise HTTPException(502, f"не удалось поставить задачу: {e}")
        if local_intent and not attached and _photo_op_needs_upload(text, local_intent):
            ans = "Пришли фото, и я сделаю это."
            sid = _persist_assistant(uid, body, text, ans)
            from voice_prefs import get_voice as user_voice
            return {
                "type": "chat", "answer": ans, "bot_id": body.bot_id,
                "session_id": sid, "user_id": uid, "voice": user_voice(uid, body.bot_id),
            }
        if _has_image(body.messages):
            answer = _safe_image_answer(uid, body, body.messages)
            sid = _persist_assistant(uid, body, _image_caption(body.messages, text), answer)
            from voice_prefs import get_voice as user_voice
            return {
                "type": "chat", "answer": answer, "bot_id": body.bot_id,
                "session_id": sid, "user_id": uid, "voice": user_voice(uid, body.bot_id),
            }
        _persist_user_prompt(uid, body, text)
        if body.stream:
            return _stream_bot_chat(uid, body, text)
        try:
            import bots_manager as bm
            answer = bm.chat_as_bot(
                uid, body.bot_id, body.messages,
                session_id=_session_id(body), persist=False,
            )
            if _bot_fake_plan_needs_photo(uid, body.bot_id, text, answer, body.messages, _session_id(body)):
                payload = _bot_photo_payload(uid, body.bot_id, text, body.photo_model_id)
                return _enqueue_bg(uid, body, "image", payload)
            answer = _scrub_fake_media_plan(answer)
            sid = _persist_assistant(uid, body, text, answer)
            from voice_prefs import get_voice as user_voice
            return {
                "type": "chat", "answer": answer, "bot_id": body.bot_id,
                "session_id": sid, "user_id": uid, "voice": user_voice(uid, body.bot_id),
            }
        except KeyError:
            raise HTTPException(404, "бот не найден")
        except Exception as e:
            raise HTTPException(502, f"ошибка модели: {e}")

    wants_edit, attached, local_intent = _resolve_photo_edit(uid, body, text)
    if wants_edit and attached:
        try:
            return _queue_photo_edit(uid, body, text, attached)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"не удалось поставить задачу: {e}")
    if local_intent and not attached and _photo_op_needs_upload(text, local_intent):
        ans = "Пришли фото, и я сделаю это."
        sid = _persist_assistant(uid, body, text, ans)
        return {"type": "chat", "answer": ans, "session_id": sid, "user_id": uid}
    if _has_image(body.messages):
        ans = _safe_image_answer(uid, body, body.messages)
        sid = _persist_assistant(uid, body, _image_caption(body.messages, text), ans)
        return {"type": "chat", "answer": ans, "session_id": sid, "user_id": uid}

    if is_learn(text):
        if body.background:
            return _enqueue_bg(uid, body, "learn", {"topic": text, "prompt": text})
        try:
            rep = learn_topic(text)
        except Exception as e:
            raise HTTPException(502, f"не удалось изучить тему: {e}")
        _credit(body.served_by, "learn", 2.0, "самообучение из интернета")
        ans = rep.get("report") or "Готово."
        sid = _persist_assistant(uid, body, text, ans)
        return {"type": "chat", "answer": ans, "session_id": sid, "user_id": uid}
    if is_mobile(text):
        try:
            out = build_mobile_zip(text, context=body.messages[:-1])
        except Exception as e:
            raise HTTPException(502, f"не удалось собрать приложение: {e}")
        if out.get("fallback"):
            ans = out.get("text") or "Готово."
            sid = _persist_assistant(uid, body, text, ans)
            return {"type": "chat", "answer": ans, "session_id": sid, "user_id": uid}
        out["type"] = "code"
        _credit(body.served_by, "mobile", 3.0, "мобильное приложение")
        return out

    intent = classify(text) if text else "chat"
    try:
        if intent == "browse":
            url = extract_url(text)
            if url:
                ans = answer_from_url(url, text)
                _credit(body.served_by, "browse", 1.0, "анализ сайта")
                sid = _persist_assistant(uid, body, text, ans)
                return {"type": "chat", "answer": ans, "session_id": sid, "user_id": uid}
        if intent == "code":
            if is_big_project(text) and not is_build_cmd(text):
                _credit(body.served_by, "plan", 1.0, "план проекта")
                ans = propose(text)
                sid = _persist_assistant(uid, body, text, ans)
                return {"type": "chat", "answer": ans, "session_id": sid, "user_id": uid}
            if body.background or _session_id(body) or body.stream:
                return _enqueue_bg(uid, body, "code", {
                    "prompt": text,
                    "task": text,
                    "context": body.messages[:-1],
                })
            import chat_persist as cp
            context = body.messages[:-1]
            sid = _session_id(body)
            if sid:
                stored = cp.as_llm_messages(sid, limit=0)
                if stored:
                    context = stored
            out = build_zip(text, context=context)
            if out.get("fallback"):
                ans = out.get("text") or "Готово."
                sid = _persist_assistant(uid, body, text, ans)
                return {"type": "chat", "answer": ans, "session_id": sid, "user_id": uid}
            out["type"] = "code"
            _credit(body.served_by, "code", 2.0, "код/zip")
            sid = _persist_assistant(uid, body, text, out.get("note") or "Готовый проект.")
            out["session_id"] = sid
            return out
        if intent == "image":
            # Чат всегда в фоне: CPU SDXL занимает 90–240с, Cloudflare рвёт запрос на 100с.
            if body.background or _session_id(body):
                return _enqueue_bg(uid, body, "image", {
                    "prompt": text, "photo_model_id": body.photo_model_id,
                })
            out = generate_image(
                text, account_id=uid, photo_model_id=body.photo_model_id,
            )
            out["type"] = "image"
            _credit(body.served_by, "image", 1.0, "картинка")
            sid = _persist_assistant(uid, body, text, out)
            out["session_id"] = sid
            out["user_id"] = uid
            return out
        if intent == "search":
            if body.background or _session_id(body) or body.stream:
                return _enqueue_bg(uid, body, "search", {"query": text, "prompt": text})
            out = answer_web(text, user_id=uid)
            out["type"] = "search"
            _credit(body.served_by, "search", 1.0, "поиск")
            sid = _persist_assistant(uid, body, text, out)
            out["session_id"] = sid
            return out
        if intent == "slides":
            if body.background:
                return _enqueue_bg(uid, body, "slides", {"topic": text, "prompt": text})
            out = make_slides(text)
            out["type"] = "slides"
            _credit(body.served_by, "slides", 2.0, "презентация")
            return out
    except DisallowedContent as e:
        raise HTTPException(400, str(e))
    except Exception:
        pass

    _persist_user_prompt(uid, body, text)
    if body.stream:
        return _stream_main_chat(uid, body, text)
    try:
        msgs = body.messages
        try:
            import chat_persist as cp
            msgs = cp.packed_for_llm(
                body.messages, uid, bot_id=body.bot_id, session_id=_session_id(body),
            )
        except Exception:
            msgs = body.messages
        answer = chat(msgs, model=body.model)
    except Exception as e:
        raise HTTPException(502, f"ошибка модели: {e}")
    _credit(body.served_by, "inference", 1.0, "чат")
    sid = _persist_assistant(uid, body, text, answer)
    from voice_prefs import get_voice as user_voice
    return {
        "type": "chat", "answer": answer, "session_id": sid, "user_id": uid,
        "voice": user_voice(uid, body.bot_id),
    }


def _sse(event: str, payload: dict) -> str:
    import json
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _keepalive_iter(items, interval: float = 12.0):
    import queue
    import threading

    q: queue.Queue = queue.Queue()

    def _worker() -> None:
        try:
            for item in items:
                q.put(("item", item))
        except Exception as e:
            q.put(("err", e))
        q.put(("end", None))

    threading.Thread(target=_worker, daemon=True).start()
    while True:
        try:
            kind, val = q.get(timeout=interval)
        except queue.Empty:
            yield ": keepalive\n\n"
            continue
        if kind == "end":
            break
        if kind == "err":
            raise val
        yield val


def _packed_main_messages(uid: str, body: AssistIn) -> list[dict]:
    msgs = body.messages
    try:
        import chat_persist as cp
        msgs = cp.packed_for_llm(
            body.messages, uid, bot_id=body.bot_id, session_id=_session_id(body),
        )
    except Exception:
        msgs = body.messages
    return msgs


def _stream_main_chat(uid: str, body: AssistIn, text: str):
    from ai_backend import chat_stream
    from voice_prefs import get_voice as user_voice

    def gen():
        yield _sse("start", {"ok": True, "type": "chat"})
        final = ""
        try:
            for event in _keepalive_iter(chat_stream(_packed_main_messages(uid, body), model=body.model)):
                if isinstance(event, str):
                    yield event
                    continue
                if event.get("type") == "token":
                    yield _sse("token", {"text": event.get("text") or ""})
                elif event.get("type") == "done":
                    final = str(event.get("text") or "")
        except Exception as e:
            yield _sse("error", {"detail": f"ошибка модели: {e}"})
            return
        _credit(body.served_by, "inference", 1.0, "чат")
        sid = _persist_assistant(uid, body, text, final)
        yield _sse("done", {
            "type": "chat",
            "answer": final,
            "session_id": sid,
            "user_id": uid,
            "voice": user_voice(uid, body.bot_id),
        })

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


def _stream_bot_chat(uid: str, body: AssistIn, text: str):
    from voice_prefs import get_voice as user_voice

    def gen():
        yield _sse("start", {"ok": True, "type": "chat", "bot_id": body.bot_id})
        final = ""
        sid = _session_id(body)
        try:
            import bots_manager as bm
            for event in _keepalive_iter(
                bm.iter_chat_as_bot(
                    uid, body.bot_id, body.messages,
                    session_id=_session_id(body), persist=False,
                )
            ):
                if isinstance(event, str):
                    yield event
                    continue
                if event.get("type") == "token":
                    yield _sse("token", {"text": event.get("text") or ""})
                elif event.get("type") == "done":
                    final = str(event.get("text") or "")
                    sid = event.get("session_id") or sid
        except Exception as e:
            yield _sse("error", {"detail": f"ошибка модели: {e}"})
            return
        if body.bot_id and _bot_fake_plan_needs_photo(uid, body.bot_id, text, final, body.messages, sid):
            try:
                payload = _bot_photo_payload(uid, body.bot_id, text, body.photo_model_id)
                queued = _enqueue_bg(uid, body, "image", payload)
                yield _sse("done", queued)
                return
            except Exception as e:
                final = "Не получилось нарисовать фото. Напиши ещё раз, пожалуйста."
                print(f"[bot-photo-guard] {e}")
        final = _scrub_fake_media_plan(final)
        sid = _persist_assistant(uid, body, text, final)
        yield _sse("done", {
            "type": "chat",
            "answer": final,
            "bot_id": body.bot_id,
            "session_id": sid,
            "user_id": uid,
            "voice": user_voice(uid, body.bot_id),
        })

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )

@app.post("/ask_law")
def ask_law_endpoint(body: LawIn):
    try:
        return {"answer": ask_constitution(body.question)}
    except Exception as e:
        raise HTTPException(502, f"не удалось прочитать источник конституции: {e}")

@app.get("/balance/{worker_id}")
def balance_endpoint(worker_id: str):
    try:
        data = httpx.get(f"{CHAIN_URL}/balance/{worker_id}", timeout=10).json()
    except Exception:
        return {
            "chain_available": False,
            "worker_id": worker_id,
            "credits": None,
            "detail": "блокчейн недоступен",
        }
    if isinstance(data, dict):
        data = dict(data)
        data.setdefault("chain_available", True)
        return data
    return {
        "chain_available": False,
        "worker_id": worker_id,
        "credits": None,
        "detail": "блокчейн недоступен",
    }

def _chain_down_ledger() -> dict:
    return {
        "chain_available": False,
        "blocks": [],
        "length": None,
        "valid": None,
        "balances": {},
        "detail": "блокчейн недоступен",
    }


def _chain_down_stats() -> dict:
    return {
        "chain_available": False,
        "blocks": None,
        "valid": None,
        "participants": None,
        "total_credits": None,
        "leaderboard": [],
        "detail": "блокчейн недоступен",
    }


@app.get("/ledger")
def ledger_endpoint():
    try:
        data = httpx.get(f"{CHAIN_URL}/chain", timeout=10).json()
    except Exception:
        return _chain_down_ledger()
    if isinstance(data, dict):
        data = dict(data)
        data.setdefault("chain_available", True)
        return data
    return _chain_down_ledger()

@app.get("/stats")
def stats_endpoint():
    try:
        data = httpx.get(f"{CHAIN_URL}/chain", timeout=10).json()
    except Exception:
        return _chain_down_stats()
    if not isinstance(data, dict):
        return _chain_down_stats()
    bal = {k: v for k, v in (data.get("balances") or {}).items() if k and k != "GENESIS"}
    leaders = sorted(bal.items(), key=lambda x: x[1], reverse=True)[:20]
    return {
        "chain_available": True,
        "blocks": data.get("length", 0),
        "valid": data.get("valid"),
        "participants": len(bal),
        "total_credits": round(sum(bal.values()), 4),
        "leaderboard": [{"worker": w, "credits": round(c, 4)} for w, c in leaders],
    }

@app.get("/admin/model")
def admin_get_model(key: str = ""):
    _admin(key)
    return get_config()

@app.post("/admin/model")
def admin_set_model(body: ModelIn):
    _admin(body.key)
    set_config(body.base_url or None, body.api_key or None, body.model or None)
    return {"ok": True, "config": get_config()}

class ProviderIn(BaseModel):
    key: str
    provider: str
    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None
    make_primary: bool = False

class VoiceIn(BaseModel):
    key: str
    voice: str

class LocalVisionIn(BaseModel):
    key: str
    model: str

@app.post("/admin/vision_local")
def admin_set_local_vision(body: LocalVisionIn):
    _admin(body.key)
    set_local_vision(body.model)
    return {"ok": True, "status": providers_status()}

@app.post("/admin/voice")
def admin_set_voice(body: VoiceIn):
    _admin(body.key)
    set_voice(body.voice)
    return {"ok": True, "status": providers_status()}

class ImageEngineIn(BaseModel):
    key: str
    engine: str

@app.post("/admin/image_engine")
def admin_set_image_engine(body: ImageEngineIn):
    _admin(body.key)
    set_image_engine(body.engine)
    return {"ok": True, "status": providers_status()}

@app.get("/admin/providers")
def admin_get_providers(key: str = ""):
    _admin(key)
    return providers_status()

@app.post("/admin/providers")
def admin_set_providers(body: ProviderIn):
    _admin(body.key)
    try:
        set_provider(body.provider, api_key=body.api_key, model=body.model, base_url=body.base_url)
        if body.make_primary:
            set_primary(body.provider)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "status": providers_status()}


_WEB_DIR = _Path(__file__).resolve().parent / "web"
_STATIC_CACHE = {
    "app.html": ("text/html; charset=utf-8", "no-store"),
    "app.css": ("text/css; charset=utf-8", "no-cache, must-revalidate"),
    "mobile.css": ("text/css; charset=utf-8", "no-cache, must-revalidate"),
    "app.js": ("application/javascript; charset=utf-8", "no-cache, must-revalidate"),
    "agent_widget.js": ("application/javascript; charset=utf-8", "no-cache, must-revalidate"),
}


def _studio_static(name: str) -> FileResponse:
    meta = _STATIC_CACHE.get(name)
    path = (_WEB_DIR / name).resolve()
    if not meta or not path.is_file() or path.parent != _WEB_DIR.resolve():
        raise HTTPException(404, "файл не найден")
    media, cache = meta
    return FileResponse(
        str(path),
        media_type=media,
        headers={
            "Cache-Control": cache,
            "Pragma": "no-cache",
        },
    )


@app.get("/app.html")
def studio_app_html():
    return _studio_static("app.html")


@app.get("/app.css")
def studio_app_css():
    return _studio_static("app.css")


@app.get("/mobile.css")
def studio_mobile_css():
    return _studio_static("mobile.css")


@app.get("/app.js")
def studio_app_js():
    return _studio_static("app.js")


@app.get("/agent_widget.js")
def studio_agent_widget_js():
    return _studio_static("agent_widget.js")
