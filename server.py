"""
Ayvia AI — обновлённый сервер-координатор (FastAPI).
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, FileResponse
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
from bots_api import router as bots_router  # noqa: E402
app.include_router(bots_router)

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
            "/github/repos", "/github/file", "/github/publish",
            "/auth/google/login", "/auth/google/callback", "/google/status", "/google/drive",
            "/balance/{id}", "/ledger", "/stats", "/admin/providers", "/docs",
            "/agent/browse", "/agent/auto-run", "/agent/auto-status", "/agent/screen",
            "/train/status", "/train/start", "/train/collect/text", "/train/collect/image",
            "/train/collect/video", "/train/collect/voice", "/vision/describe", "/vision/video",
        ],
    }

class ChatIn(BaseModel):
    messages: list[dict]
    served_by: str | None = None

class CodeIn(BaseModel):
    task: str
    served_by: str | None = None

class AssistIn(BaseModel):
    messages: list[dict]
    served_by: str | None = None

class TtsIn(BaseModel):
    text: str
    lang: str | None = None
    voice: str | None = None

class ImageIn(BaseModel):
    prompt: str
    served_by: str | None = None

class EditIn(BaseModel):
    image: str
    instruction: str
    served_by: str | None = None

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

def _has_image(messages: list[dict]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
            return True
    return False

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
    try:
        httpx.post(f"{CHAIN_URL}/work", timeout=10, json={
            "worker_id": worker, "work_type": wtype, "units": units, "detail": detail
        })
    except Exception:
        pass

@app.post("/chat")
def chat_endpoint(body: ChatIn):
    try:
        has_img = _has_image(body.messages)
        answer = chat(body.messages, vision=has_img)
        if not answer or not str(answer).strip():
            answer = "(модель вернула пустой ответ)"
    except VisionUnavailable as e:
        raise HTTPException(400, f"Нет модели со зрением: {e}")
    except Exception as e:
        print(f"[/chat] ERROR: {type(e).__name__}: {e}")
        raise HTTPException(502, f"ошибка модели: {type(e).__name__}: {e}")
    _credit(body.served_by, "inference", 1.0, "обслужил /chat")
    return {"answer": answer, "ok": True}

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
def tts_endpoint(body: TtsIn):
    try:
        from voice import tts
        return tts(body.text, body.lang, body.voice or get_voice())
    except Exception as e:
        raise HTTPException(502, f"озвучка недоступна: {e}")

@app.post("/image")
def image_endpoint(body: ImageIn):
    try:
        out = generate_image(body.prompt)
    except DisallowedContent as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"не удалось сгенерировать картинку: {e}")
    _credit(body.served_by, "image", 1.0, "нарисовал картинку")
    return out

@app.post("/edit")
def edit_endpoint(body: EditIn):
    try:
        from media import edit_image
        out = edit_image(body.image, body.instruction)
    except DisallowedContent as e:
        raise HTTPException(400, str(e))
    except VisionUnavailable:
        raise HTTPException(400, "Нужна модель со зрением.")
    except Exception as e:
        raise HTTPException(502, f"не удалось изменить картинку: {e}")
    out["type"] = "image"
    _credit(body.served_by, "edit", 2.0, "изменил картинку")
    return out

@app.post("/search")
def search_endpoint(body: SearchIn):
    try:
        out = answer_web(body.query)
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
        return fetch_page_sync(body.url, wait_js=body.wait_js)
    except Exception as e:
        raise HTTPException(502, f"ошибка браузера: {e}")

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

@app.post("/assistant")
def assistant_endpoint(body: AssistIn):
    text = _last_user_text(body.messages)
    if _has_image(body.messages):
        try:
            return {"type": "chat", "answer": chat(body.messages, vision=True)}
        except VisionUnavailable:
            return {"type": "chat", "answer": chat(_strip_images(body.messages))}
        except Exception as e:
            raise HTTPException(502, f"ошибка модели: {e}")

    if is_learn(text):
        try:
            rep = learn_topic(text)
        except Exception as e:
            raise HTTPException(502, f"не удалось изучить тему: {e}")
        _credit(body.served_by, "learn", 2.0, "самообучение из интернета")
        return {"type": "chat", "answer": rep.get("report") or "Готово."}
    if is_mobile(text):
        try:
            out = build_mobile_zip(text, context=body.messages[:-1])
        except Exception as e:
            raise HTTPException(502, f"не удалось собрать приложение: {e}")
        if out.get("fallback"):
            return {"type": "chat", "answer": out.get("text") or "Готово."}
        out["type"] = "code"
        _credit(body.served_by, "mobile", 3.0, "мобильное приложение")
        return out

    intent = classify(text)
    try:
        if intent == "browse":
            url = extract_url(text)
            if url:
                ans = answer_from_url(url, text)
                _credit(body.served_by, "browse", 1.0, "анализ сайта")
                return {"type": "chat", "answer": ans}
        if intent == "code":
            if is_big_project(text) and not is_build_cmd(text):
                _credit(body.served_by, "plan", 1.0, "план проекта")
                return {"type": "chat", "answer": propose(text)}
            out = build_zip(text, context=body.messages[:-1])
            if out.get("fallback"):
                return {"type": "chat", "answer": out.get("text") or "Готово."}
            out["type"] = "code"
            _credit(body.served_by, "code", 2.0, "код/zip")
            return out
        if intent == "image":
            out = generate_image(text)
            out["type"] = "image"
            _credit(body.served_by, "image", 1.0, "картинка")
            return out
        if intent == "search":
            out = answer_web(text)
            out["type"] = "search"
            _credit(body.served_by, "search", 1.0, "поиск")
            return out
        if intent == "slides":
            out = make_slides(text)
            out["type"] = "slides"
            _credit(body.served_by, "slides", 2.0, "презентация")
            return out
    except Exception:
        pass

    try:
        answer = chat(body.messages)
    except Exception as e:
        raise HTTPException(502, f"ошибка модели: {e}")
    _credit(body.served_by, "inference", 1.0, "чат")
    return {"type": "chat", "answer": answer}

@app.post("/ask_law")
def ask_law_endpoint(body: LawIn):
    try:
        return {"answer": ask_constitution(body.question)}
    except Exception as e:
        raise HTTPException(502, f"не удалось прочитать источник конституции: {e}")

@app.get("/balance/{worker_id}")
def balance_endpoint(worker_id: str):
    try:
        return httpx.get(f"{CHAIN_URL}/balance/{worker_id}", timeout=10).json()
    except Exception as e:
        raise HTTPException(502, f"блокчейн недоступен: {e}")

@app.get("/ledger")
def ledger_endpoint():
    try:
        return httpx.get(f"{CHAIN_URL}/chain", timeout=10).json()
    except Exception as e:
        raise HTTPException(502, f"блокчейн недоступен: {e}")

@app.get("/stats")
def stats_endpoint():
    try:
        data = httpx.get(f"{CHAIN_URL}/chain", timeout=10).json()
    except Exception as e:
        raise HTTPException(502, f"блокчейн недоступен: {e}")
    bal = {k: v for k, v in (data.get("balances") or {}).items() if k and k != "GENESIS"}
    leaders = sorted(bal.items(), key=lambda x: x[1], reverse=True)[:20]
    return {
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
