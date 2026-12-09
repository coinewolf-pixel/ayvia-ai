"""
Ayvia AI backend — обёртка над ОТКРЫТОЙ моделью.

Модель НЕ обучается с нуля (это нереально силами домашних видеокарт — см.
README). Берётся сильная открытая модель, которую уже обучили большие
компании, и обслуживается через OpenAI-совместимый эндпоинт. Работает
одинаково с:
  • локальным сервером (Ollama / vLLM) — бесплатно на своём железе;
  • дешёвым хостингом открытых моделей (OpenRouter, Together и т.п.).
Меняешь две переменные окружения — и всё.
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
from openai import OpenAI

AYVIA_BASE_URL = os.getenv("AYVIA_BASE_URL", "http://localhost:11434/v1")  # Ollama по умолчанию
AYVIA_API_KEY = os.getenv("AYVIA_API_KEY", "ollama")  # для локального Ollama ключ не важен
AYVIA_MODEL = os.getenv("AYVIA_MODEL", "qwen2.5:7b")   # подставь лучшую открытую модель

SYSTEM_PROMPT = (
    "Ты — Ayvia AI, дружелюбный и честный помощник. Отвечай понятно. "
    "Если чего-то не знаешь — так и скажи, не выдумывай."
)

_client = OpenAI(base_url=AYVIA_BASE_URL, api_key=AYVIA_API_KEY)


def chat(messages: list[dict], model: str | None = None) -> str:
    full = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    resp = _client.chat.completions.create(
        model=model or AYVIA_MODEL,
        messages=full,
        temperature=0.7,
    )
    return resp.choices[0].message.content or ""
