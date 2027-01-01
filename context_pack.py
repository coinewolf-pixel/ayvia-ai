from __future__ import annotations
"""Упаковка контекста LLM: память + последние реплики без раздувания токенов."""
import json
from typing import Any

# Грубая оценка: ~4 символа на токен. Для qwen 7b / num_ctx 8192 на CPU держим запас.
DEFAULT_MAX_CHARS = 28_000
DEFAULT_MAX_MESSAGES = 160
DEFAULT_MEMORY_CHARS = 2_400
DEFAULT_MSG_CHARS = 2_400
DEFAULT_SUMMARY_CHARS = 2_200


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


def overflow_summary(turns: list[dict], max_chars: int = DEFAULT_SUMMARY_CHARS) -> str:
    """Сжать ранние реплики в выдержку из реального текста чата."""
    lines: list[str] = []
    for m in turns or []:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        who = "Пользователь" if role == "user" else "Ассистент"
        text = clip(content_to_text(m.get("content")).replace("\n", " ").strip(), 220)
        if not text:
            continue
        lines.append(f"{who}: {text}")
    if not lines:
        return ""
    blob = "\n".join(lines)
    if len(blob) <= max_chars:
        return blob
    # Держим начало и конец ранней истории — имена и последние договорённости.
    head_budget = max_chars // 2
    tail_budget = max_chars - head_budget - 5
    head: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > head_budget:
            break
        head.append(line)
        used += len(line) + 1
    tail: list[str] = []
    used = 0
    for line in reversed(lines[len(head):]):
        if used + len(line) + 1 > tail_budget:
            break
        tail.append(line)
        used += len(line) + 1
    tail.reverse()
    if not tail:
        return clip(blob, max_chars)
    return "\n".join([*head, "…", *tail])


def _clip_turn(m: dict, max_msg_chars: int) -> tuple[dict, int]:
    role = m.get("role") or "user"
    content = m.get("content")
    if isinstance(content, list):
        new_parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                new_parts.append({**p, "text": clip(str(p.get("text") or ""), max_msg_chars)})
            else:
                new_parts.append(p)
        item = {"role": role, "content": new_parts}
        return item, len(content_to_text(new_parts))
    text = clip(content_to_text(content), max_msg_chars)
    return {"role": role, "content": text}, len(text)


def pack_with_overflow(
    messages: list[dict],
    *,
    memory_block: str = "",
    extra_system: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    max_messages: int = DEFAULT_MAX_MESSAGES,
    max_msg_chars: int = DEFAULT_MSG_CHARS,
) -> tuple[list[dict], list[dict]]:
    """Упаковать хвост диалога и вернуть реплики, которые не влезли в контекст."""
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
    sys_msg = None
    if sys_parts:
        sys_msg = {"role": "system", "content": clip("\n\n".join(sys_parts), max_chars // 3)}
        packed.append(sys_msg)

    window = rest[-max_messages:] if max_messages > 0 else rest
    dropped_prefix = rest[: max(0, len(rest) - len(window))]
    budget = max_chars - sum(len(content_to_text(m.get("content"))) for m in packed)
    kept: list[dict] = []
    kept_src = 0
    for m in reversed(window):
        item, cost = _clip_turn(m, max_msg_chars)
        if kept and budget - cost < 200:
            break
        kept.append(item)
        kept_src += 1
        budget -= cost
    kept.reverse()
    dropped = dropped_prefix + window[: max(0, len(window) - kept_src)]
    packed.extend(kept)
    return packed, dropped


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
    Ранние реплики, которые не влезли, попадают в system как выдержка из чата.
    """
    packed, dropped = pack_with_overflow(
        messages,
        memory_block=memory_block,
        extra_system=extra_system,
        max_chars=max_chars,
        max_messages=max_messages,
        max_msg_chars=max_msg_chars,
    )
    summary = overflow_summary(dropped)
    if not summary:
        return packed
    note = "Ранее в этом чате (реальные реплики, не выдумывай сверх этого):\n" + summary
    if packed and packed[0].get("role") == "system":
        packed[0] = {
            "role": "system",
            "content": clip(str(packed[0].get("content") or "") + "\n\n" + note, max_chars // 2),
        }
        return packed
    return [{"role": "system", "content": clip(note, max_chars // 3)}, *packed]
