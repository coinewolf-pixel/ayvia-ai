from __future__ import annotations
"""Упаковка контекста LLM: память + последние реплики без раздувания токенов."""
import json
from typing import Any

# Грубая оценка: ~4 символа на токен. Для qwen 7b на CPU держим запас.
DEFAULT_MAX_CHARS = 12_000
DEFAULT_MAX_MESSAGES = 16
DEFAULT_MEMORY_CHARS = 1_800
DEFAULT_MSG_CHARS = 2_400


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
            elif isinstance(p, dict) and p.get("type") == "image_url":
                parts.append("[изображение]")
        return " ".join(x for x in parts if x)
    try:
        return json.dumps(content, ensure_ascii=False)
    except Exception:
        return str(content)


def clip(text: str, n: int) -> str:
    t = text or ""
    if len(t) <= n:
        return t
    return t[: max(0, n - 1)] + "…"


def format_memory(facts: list[dict], max_chars: int = DEFAULT_MEMORY_CHARS) -> str:
    lines: list[str] = []
    used = 0
    for f in facts:
        key = str(f.get("key") or "").strip()
        val = str(f.get("value") or "").strip()
        if not key and not val:
            continue
        line = f"- {key}: {val}" if key else f"- {val}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def pack_messages(
    messages: list[dict],
    *,
    memory_block: str = "",
    extra_system: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    max_messages: int = DEFAULT_MAX_MESSAGES,
    max_msg_chars: int = DEFAULT_MSG_CHARS,
) -> list[dict]:
    """Вернуть укороченный список сообщений для модели.

    Сохраняет входящий system (если есть), добавляет extra_system и память,
    берёт хвост диалога, обрезает слишком длинные реплики.
    """
    incoming = list(messages or [])
    systems: list[str] = []
    rest: list[dict] = []
    for m in incoming:
        role = m.get("role")
        if role == "system" and not rest:
            systems.append(content_to_text(m.get("content")))
        else:
            rest.append(m)

    sys_parts = [s.strip() for s in systems if s and s.strip()]
    if extra_system and extra_system.strip():
        sys_parts.append(extra_system.strip())
    mem = (memory_block or "").strip()
    if mem:
        sys_parts.append("Память (только релевантные факты, не выдумывай сверх этого):\n" + mem)

    packed: list[dict] = []
    if sys_parts:
        packed.append({"role": "system", "content": clip("\n\n".join(sys_parts), max_chars // 3)})

    tail = rest[-max_messages:] if max_messages > 0 else rest
    budget = max_chars - sum(len(content_to_text(m.get("content"))) for m in packed)
    kept: list[dict] = []
    for m in reversed(tail):
        role = m.get("role") or "user"
        content = m.get("content")
        if isinstance(content, list):
            # мультимодальные части не режем картинки, только текст
            new_parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    new_parts.append({**p, "text": clip(str(p.get("text") or ""), max_msg_chars)})
                else:
                    new_parts.append(p)
            item = {"role": role, "content": new_parts}
            cost = len(content_to_text(new_parts))
        else:
            text = clip(content_to_text(content), max_msg_chars)
            item = {"role": role, "content": text}
            cost = len(text)
        if kept and budget - cost < 200:
            break
        kept.append(item)
        budget -= cost
    packed.extend(reversed(kept))
    return packed
