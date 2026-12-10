"""
Ayvia AI — сервер-координатор (FastAPI).

  POST /chat            — общение с Ayvia AI (услуга/подписка).
  POST /ask_law         — вопрос по Конституции РА (ответ по факту из текста).
  POST /read            — Ayvia AI открывает веб-страницу и отвечает по её содержимому.
  GET  /balance/{id}    — баланс кредитов участника (из ayvia-chain).
  GET  /ledger          — весь журнал блокчейна (блоки + балансы).
  GET  /stats           — сводка сети (блоки, участники, кредиты, лидеры).
  GET/POST /admin/model — админ: посмотреть/сменить мозг (API/модель). Нужен ключ.

Запуск:  uvicorn server:app --host 0.0.0.0 --port 8187
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ai_backend import (chat, get_config, set_config, status as providers_status,
                        set_provider, set_primary, VisionUnavailable,
                        get_voice, set_voice, set_local_vision)
from laws import ask_constitution
from reader import answer_from_url
from coder import build_zip
from media import generate_image, make_slides
from websearch import answer_web
from router import classify, is_big_project, is_build_cmd
from coder import propose

CHAIN_URL = os.getenv("AYVIA_CHAIN_URL", "http://localhost:8167")
ADMIN_KEY = os.getenv("AYVIA_ADMIN_KEY", "")

app = FastAPI(title="Ayvia AI Coordinator")
# Разрешаем запросы с публичного сайта (workers.dev и др.) к серверу
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])


def _admin(key: str):
    if not ADMIN_KEY or key != ADMIN_KEY:
        raise HTTPException(401, "неверный или не заданный админ-ключ")


@app.get("/")
def root():
    return {"service": "Ayvia AI", "status": "ok",
            "endpoints": ["/chat", "/assistant", "/code_task", "/image",
                          "/search", "/slides", "/tts", "/ask_law", "/read",
                          "/balance/{id}", "/ledger", "/stats",
                          "/admin/providers", "/docs"]}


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


@app.post("/chat")
def chat_endpoint(body: ChatIn):
    try:
        answer = chat(body.messages, vision=_has_image(body.messages))
    except VisionUnavailable:
        raise HTTPException(400, "Нет модели со зрением. Бесплатно и без ключа: на сервере "
                                 "выполни «ollama pull moondream» и выбери её в админке. "
                                 "Или добавь ключ Gemini/Claude/OpenAI.")
    except Exception as e:
        raise HTTPException(502, f"ошибка модели: {e}")
    if body.served_by:
        try:
            httpx.post(f"{CHAIN_URL}/work", timeout=10, json={
                "worker_id": body.served_by, "work_type": "inference",
                "units": 1.0, "detail": "обслужил /chat"})
        except Exception:
            pass
    return {"answer": answer}


@app.post("/code_task")
def code_task_endpoint(body: CodeIn):
    """Ayvia AI выполняет задачу на код и собирает готовый проект в zip."""
    try:
        out = build_zip(body.task)
    except Exception as e:
        raise HTTPException(502, f"не удалось собрать код: {e}")
    if body.served_by:
        try:
            httpx.post(f"{CHAIN_URL}/work", timeout=10, json={
                "worker_id": body.served_by, "work_type": "code",
                "units": 2.0, "detail": "собрал проект (zip)"})
        except Exception:
            pass
    return out


def _credit(worker: str | None, wtype: str, units: float, detail: str):
    if not worker:
        return
    try:
        httpx.post(f"{CHAIN_URL}/work", timeout=10, json={
            "worker_id": worker, "work_type": wtype, "units": units, "detail": detail})
    except Exception:
        pass


@app.post("/tts")
def tts_endpoint(body: TtsIn):
    """Бесплатная озвучка ответа (mp3 в base64)."""
    try:
        from voice import tts
        return tts(body.text, body.lang, body.voice or get_voice())
    except Exception as e:
        raise HTTPException(502, f"озвучка недоступна: {e}")


@app.post("/image")
def image_endpoint(body: ImageIn):
    """Ayvia AI рисует картинку по описанию (бесплатно, без ключей)."""
    try:
        out = generate_image(body.prompt)
    except Exception as e:
        raise HTTPException(502, f"не удалось сгенерировать картинку: {e}")
    _credit(body.served_by, "image", 1.0, "нарисовал картинку")
    return out


@app.post("/edit")
def edit_endpoint(body: EditIn):
    """Понять фото и выдать изменённый вариант по инструкции (нужна модель со зрением)."""
    try:
        from media import edit_image
        out = edit_image(body.image, body.instruction)
    except VisionUnavailable:
        raise HTTPException(400, "Чтобы менять фото, нужна модель со зрением. Бесплатно: "
                                 "«ollama pull moondream» и выбери её в админке. "
                                 "Или ключ Gemini/Claude/OpenAI.")
    except Exception as e:
        raise HTTPException(502, f"не удалось изменить картинку: {e}")
    out["type"] = "image"
    _credit(body.served_by, "edit", 2.0, "изменил картинку")
    return out


@app.post("/search")
def search_endpoint(body: SearchIn):
    """Ayvia AI ищет в интернете и отвечает со списком источников."""
    try:
        out = answer_web(body.query)
    except Exception as e:
        raise HTTPException(502, f"поиск не удался: {e}")
    _credit(body.served_by, "search", 1.0, "поиск в интернете")
    return out


@app.post("/slides")
def slides_endpoint(body: SlidesIn):
    """Ayvia AI собирает презентацию (reveal.js HTML)."""
    try:
        out = make_slides(body.topic)
    except Exception as e:
        raise HTTPException(502, f"не удалось собрать презентацию: {e}")
    _credit(body.served_by, "slides", 2.0, "сделал презентацию")
    return out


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
    """Умный вход: сам понимает намерение и делает нужное (чат/код/картинка/поиск/слайды)."""
    text = _last_user_text(body.messages)
    # в истории есть фото → продолжаем разговор о нём моделью со зрением
    if _has_image(body.messages):
        try:
            return {"type": "chat", "answer": chat(body.messages, vision=True)}
        except VisionUnavailable:
            return {"type": "chat", "answer": chat(_strip_images(body.messages))}
        except Exception as e:
            raise HTTPException(502, f"ошибка модели: {e}")
    intent = classify(text)
    try:
        if intent == "code":
            # крупный проект (CRM/бот/система) без явной команды «собери» → сначала варианты
            if is_big_project(text) and not is_build_cmd(text):
                _credit(body.served_by, "plan", 1.0, "план проекта")
                return {"type": "chat", "answer": propose(text)}
            out = build_zip(text, context=body.messages[:-1])
            if out.get("fallback"):
                return {"type": "chat", "answer": out.get("text") or "Готово."}
            out["type"] = "code"
            _credit(body.served_by, "code", 2.0, "код/zip"); return out
        if intent == "image":
            out = generate_image(text); out["type"] = "image"
            _credit(body.served_by, "image", 1.0, "картинка"); return out
        if intent == "search":
            out = answer_web(text); out["type"] = "search"
            _credit(body.served_by, "search", 1.0, "поиск"); return out
        if intent == "slides":
            out = make_slides(text); out["type"] = "slides"
            _credit(body.served_by, "slides", 2.0, "презентация"); return out
    except Exception:
        pass  # действие не удалось — отвечаем обычным чатом ниже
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


@app.post("/read")
def read_endpoint(body: ReadIn):
    """Ayvia AI открывает веб-страницу и отвечает по её содержимому (RAG)."""
    try:
        return {"answer": answer_from_url(body.url, body.question)}
    except Exception as e:
        raise HTTPException(502, f"не удалось открыть страницу: {e}")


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
    return {"blocks": data.get("length", 0), "valid": data.get("valid"),
            "participants": len(bal), "total_credits": round(sum(bal.values()), 4),
            "leaderboard": [{"worker": w, "credits": round(c, 4)} for w, c in leaders]}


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
    key: str                      # админ-ключ
    provider: str                 # local/openai/xai/gemini/anthropic/deepseek/openrouter/custom/elevenlabs/heygen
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
