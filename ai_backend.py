"""
Ayvia AI backend — обёртка над ОТКРЫТОЙ моделью (любой OpenAI-совместимый API).

Модель НЕ обучается с нуля. Берётся сильная открытая модель (у тебя — Qwen)
и обслуживается через OpenAI-совместимый эндпоинт: локально (Ollama / vLLM)
или через хостинг (OpenRouter, DeepSeek, OpenAI). Через админ-панель мозг
можно переключать на другой API/модель на лету (set_config).
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
from openai import OpenAI

CONFIG = {
    "base_url": os.getenv("AYVIA_BASE_URL", "http://localhost:11434/v1"),
    "api_key": os.getenv("AYVIA_API_KEY", "ollama"),
    "model": os.getenv("AYVIA_MODEL", "qwen2.5:7b"),
}

SYSTEM_PROMPT = (
    "Ты — Ayvia AI, дружелюбный и честный помощник. Отвечай понятно. "
    "Если чего-то не знаешь — так и скажи, не выдумывай."
)


def chat(messages: list[dict], model: str | None = None,
         max_tokens: int = 2000, temperature: float = 0.7) -> str:
    client = OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"])
    full = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    resp = client.chat.completions.create(
        model=model or CONFIG["model"], messages=full,
        temperature=temperature, max_tokens=max_tokens)
    return resp.choices[0].message.content or ""


def set_config(base_url: str | None = None, api_key: str | None = None, model: str | None = None):
    if base_url:
        CONFIG["base_url"] = base_url
    if api_key:
        CONFIG["api_key"] = api_key
    if model:
        CONFIG["model"] = model


def get_config() -> dict:
    return {"base_url": CONFIG["base_url"], "model": CONFIG["model"],
            "api_key_set": bool(CONFIG["api_key"])}
