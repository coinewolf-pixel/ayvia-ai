"""
Ayvia AI — сервер-координатор (FastAPI).

  POST /chat          — пользователь общается с Ayvia AI (услуга/подписка).
  POST /ask_law       — вопрос по Конституции РА (ответ по факту из текста).
  GET  /balance/{id}  — баланс кредитов участника (проксируется в ayvia-chain).

Учёт работы ведёт отдельный сервис ayvia-chain по адресу AYVIA_CHAIN_URL.
Запуск:  uvicorn server:app --host 0.0.0.0 --port 8187
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ai_backend import chat
from laws import ask_constitution

CHAIN_URL = os.getenv("AYVIA_CHAIN_URL", "http://localhost:8167")

app = FastAPI(title="Ayvia AI Coordinator")


@app.get("/")
def root():
    """Проверка, что сервер жив. Открой этот адрес в браузере."""
    return {"service": "Ayvia AI", "status": "ok",
            "endpoints": ["/chat", "/ask_law", "/balance/{id}", "/docs"]}


class ChatIn(BaseModel):
    messages: list[dict]
    served_by: str | None = None  # id участника, чья видеокарта обслужила запрос


class LawIn(BaseModel):
    question: str


@app.post("/chat")
def chat_endpoint(body: ChatIn):
    try:
        answer = chat(body.messages)
    except Exception as e:
        raise HTTPException(502, f"ошибка модели: {e}")
    # Если запрос обслужила видеокарта участника — честно начисляем ему за труд.
    if body.served_by:
        try:
            httpx.post(f"{CHAIN_URL}/work", timeout=10, json={
                "worker_id": body.served_by, "work_type": "inference",
                "units": 1.0, "detail": "обслужил /chat"})
        except Exception:
            pass  # сбой учёта не должен ломать ответ пользователю
    return {"answer": answer}


@app.post("/ask_law")
def ask_law_endpoint(body: LawIn):
    """Ответ на вопрос по конституции/законам — по факту из текста источника."""
    try:
        return {"answer": ask_constitution(body.question)}
    except Exception as e:
        raise HTTPException(502, f"не удалось прочитать источник конституции: {e}")


@app.get("/balance/{worker_id}")
def balance_endpoint(worker_id: str):
    try:
        r = httpx.get(f"{CHAIN_URL}/balance/{worker_id}", timeout=10)
        return r.json()
    except Exception as e:
        raise HTTPException(502, f"блокчейн недоступен: {e}")
