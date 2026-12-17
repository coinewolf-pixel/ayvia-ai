from __future__ import annotations
"""
Ayvia quant runtime — единые имена квантованных моделей (быстро, без заглушек).

Ollama уже хранит веса в Q4/Q5/Q8. Этот модуль только выбирает правильное имя
и проверяет, что модель реально есть.
"""
import os
from typing import Iterable

import httpx

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")

# Предпочитаемый порядок: быстрее / легче выше
PREFERRED = [
    os.getenv("OLLAMA_MODEL", "").strip(),
    os.getenv("AYVIA_MODEL", "").strip(),
    "qwen2.5:7b-instruct-q4_K_M",
    "qwen2.5:7b-instruct-q4_0",
    "qwen2.5:7b",
    "qwen2.5:3b",
    "llama3.2:3b",
]

VISION_PREFERRED = [
    os.getenv("OLLAMA_VISION_MODEL", "").strip(),
    os.getenv("VISION_MODEL", "").strip(),
    "qwen2.5vl:7b",
    "llava",
    "moondream",
]


def _tags() -> list[str]:
    try:
        data = httpx.get(f"{OLLAMA}/api/tags", timeout=5).json()
        return [m.get("name", "") for m in data.get("models") or [] if m.get("name")]
    except Exception:
        return []


def _match(available: Iterable[str], candidates: list[str]) -> str | None:
    avail = list(available)
    for c in candidates:
        if not c:
            continue
        for a in avail:
            if a == c or a.startswith(c) or c in a:
                return a
    # любая q4
    for a in avail:
        if "q4" in a.lower():
            return a
    return avail[0] if avail else None


def resolve_chat_model() -> str:
    name = _match(_tags(), PREFERRED)
    return name or (PREFERRED[2] or "qwen2.5:7b")


def resolve_vision_model() -> str:
    name = _match(_tags(), VISION_PREFERRED)
    return name or "qwen2.5vl:7b"


def status() -> dict:
    tags = _tags()
    return {
        "ollama": bool(tags),
        "models": tags,
        "chat": resolve_chat_model() if tags else None,
        "vision": resolve_vision_model() if tags else None,
        "quantized_hint": [t for t in tags if any(q in t.lower() for q in ("q3", "q4", "q5", "q8"))],
    }
