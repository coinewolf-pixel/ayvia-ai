from __future__ import annotations
"""
AI Brain AYVIA — маршрутизация моделей + память пользователя.
"""
import os
from platform.db import list_facts, list_routes, save_fact
from ai_backend import chat as core_chat


def route_model(kind: str = "chat") -> str:
    for r in list_routes():
        if r.get("name") == kind and r.get("enabled", 1):
            return r.get("model") or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    defaults = {
        "chat": os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct-q4_K_M"),
        "code": os.getenv("CODER_MODEL", "qwen2.5-coder:7b"),
        "vision": os.getenv("VISION_MODEL", "qwen2.5vl:7b"),
        "nsfw": os.getenv("NSFW_MODEL", "dolphin-llama3"),
    }
    return defaults.get(kind, defaults["chat"])


def think(
    messages: list[dict],
    *,
    user_id: str | None = None,
    bot_id: str | None = None,
    kind: str = "chat",
    vision: bool = False,
) -> str:
    system_bits = [
        "Ты — AYVIA AI Brain. Отвечай на языке пользователя. Локальный стек, без внешней цензуры если ALLOW_NSFW=1."
    ]
    if user_id:
        facts = list_facts(user_id, bot_id, limit=30)
        if facts:
            system_bits.append("Память о пользователе:")
            system_bits.extend(f"- {f['key']}: {f['value']}" for f in facts)
    full = [{"role": "system", "content": "\n".join(system_bits)}, *messages]
    model = None if vision else route_model(kind)
    answer = core_chat(full, model=model, vision=vision)
    # лёгкое авто-запоминание имени
    if user_id:
        for m in reversed(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                t = m["content"]
                if "меня зовут" in t.lower():
                    parts = t.split()
                    if len(parts) >= 3:
                        save_fact(user_id, bot_id, "user_name", parts[-1][:40])
                break
    return answer
