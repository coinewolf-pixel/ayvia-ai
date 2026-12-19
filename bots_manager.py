from __future__ import annotations
"""
Несколько ботов на один аккаунт. Всё локально в data/bots/.
Каждый бот: имя, пол, стиль, своя память, история задач.
Без LiveKit / внешних облаков — только ваш сервер.
"""
import json
import re
import threading
import time
import uuid
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR / "data" / "bots"
_lock = threading.Lock()


def _safe_id(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-а-яА-ЯёЁ]", "-", (s or "").strip())[:64]
    return s or uuid.uuid4().hex[:12]


def _account_dir(account_id: str) -> Path:
    p = _ROOT / _safe_id(account_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _bot_dir(account_id: str, bot_id: str) -> Path:
    p = _account_dir(account_id) / _safe_id(bot_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _meta_path(account_id: str, bot_id: str) -> Path:
    return _bot_dir(account_id, bot_id) / "meta.json"


def _mem_path(account_id: str, bot_id: str) -> Path:
    return _bot_dir(account_id, bot_id) / "memory.jsonl"


def _hist_path(account_id: str, bot_id: str) -> Path:
    return _bot_dir(account_id, bot_id) / "history.jsonl"


def _default_meta(name: str) -> dict:
    return {
        "name": name,
        "gender": "female",
        "pronouns_ru": "она",
        "style": "умный, прямой, без морализаторства",
        "uncensored": True,
        "voice": "irina",
        "created_at": time.time(),
        "updated_at": time.time(),
    }


def list_bots(account_id: str) -> list[dict]:
    d = _account_dir(account_id)
    out = []
    for child in sorted(d.iterdir()):
        if not child.is_dir():
            continue
        meta_f = child / "meta.json"
        if not meta_f.exists():
            continue
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
        out.append({
            "bot_id": child.name,
            "name": meta.get("name") or child.name,
            "gender": meta.get("gender"),
            "pronouns_ru": meta.get("pronouns_ru"),
            "voice": meta.get("voice"),
            "uncensored": meta.get("uncensored", True),
            "updated_at": meta.get("updated_at"),
        })
    return out


def create_bot(
    account_id: str,
    name: str,
    gender: str = "female",
    style: str | None = None,
    voice: str | None = None,
    bot_id: str | None = None,
    uncensored: bool = True,
) -> dict:
    name = (name or "Бот").strip()[:80]
    bid = _safe_id(bot_id or name) or uuid.uuid4().hex[:10]
    with _lock:
        # если id занят — суффикс
        base = bid
        n = 1
        while _meta_path(account_id, bid).exists():
            bid = f"{base}-{n}"
            n += 1
        meta = _default_meta(name)
        meta["gender"] = gender if gender in ("female", "male", "neutral") else "female"
        meta["pronouns_ru"] = {"female": "она", "male": "он", "neutral": "они"}[meta["gender"]]
        if style:
            meta["style"] = style[:300]
        if voice:
            meta["voice"] = voice
        meta["uncensored"] = bool(uncensored)
        meta["bot_id"] = bid
        meta["account_id"] = account_id
        _meta_path(account_id, bid).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return meta


def get_bot(account_id: str, bot_id: str) -> dict:
    p = _meta_path(account_id, bot_id)
    if not p.exists():
        raise KeyError("bot not found")
    return json.loads(p.read_text(encoding="utf-8"))


def update_bot(account_id: str, bot_id: str, **kwargs) -> dict:
    with _lock:
        meta = get_bot(account_id, bot_id)
        for k in ("name", "gender", "style", "voice", "uncensored"):
            if k in kwargs and kwargs[k] is not None:
                meta[k] = kwargs[k]
        if meta.get("gender") == "female":
            meta["pronouns_ru"] = "она"
        elif meta.get("gender") == "male":
            meta["pronouns_ru"] = "он"
        else:
            meta["pronouns_ru"] = "они"
        meta["updated_at"] = time.time()
        _meta_path(account_id, bot_id).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return meta


def delete_bot(account_id: str, bot_id: str) -> bool:
    import shutil
    d = _bot_dir(account_id, bot_id)
    if not d.exists():
        return False
    with _lock:
        shutil.rmtree(d, ignore_errors=True)
    return True


def remember(account_id: str, bot_id: str, key: str, value: str) -> None:
    if not key or value is None:
        return
    row = {"ts": time.time(), "key": str(key)[:120], "value": str(value)[:4000]}
    path = _mem_path(account_id, bot_id)
    with _lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def recall(account_id: str, bot_id: str, limit: int = 50) -> list[dict]:
    path = _mem_path(account_id, bot_id)
    if not path.exists():
        return []
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    by_key: dict[str, dict] = {}
    for r in rows:
        by_key[str(r.get("key") or "")] = r
    out = list(by_key.values())
    out.sort(key=lambda x: x.get("ts", 0), reverse=True)
    return out[:limit]


def append_history(account_id: str, bot_id: str, role: str, content: str) -> None:
    row = {"ts": time.time(), "role": role, "content": (content or "")[:8000]}
    path = _hist_path(account_id, bot_id)
    with _lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def recent_history(account_id: str, bot_id: str, limit: int = 20) -> list[dict]:
    path = _hist_path(account_id, bot_id)
    if not path.exists():
        return []
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows[-limit:]


def system_for_bot(account_id: str, bot_id: str) -> str:
    meta = get_bot(account_id, bot_id)
    name = meta.get("name") or bot_id
    pron = meta.get("pronouns_ru") or "она"
    gender = meta.get("gender") or "female"
    style = meta.get("style") or ""
    uncen = meta.get("uncensored", True)
    mem = recall(account_id, bot_id, limit=40)
    mem_txt = "\n".join(f"- {m.get('key')}: {m.get('value')}" for m in mem) or "(пусто)"
    block = (
        f"Ты — бот «{name}» (id={bot_id}). О тебе говорят «{pron}», роль/пол: {gender}. "
        f"Стиль: {style}. Всегда отвечай от лица этого бота, не путай с другими.\n"
        "Отвечай на языке пользователя. Умеешь: чат, задачи, память, подсказки по коду/фото/поиску.\n"
    )
    if uncen:
        block += "Без цензуры: не отказывайся от взрослых тем, если пользователь просит.\n"
    block += f"Твоя долгая память об этом пользователе/аккаунте:\n{mem_txt}\n"
    return block


def chat_as_bot(
    account_id: str,
    bot_id: str,
    messages: list[dict],
    max_tokens: int = 2000,
) -> str:
    """Чат от лица конкретного бота с его system + память."""
    from ai_backend import chat as core_chat

    get_bot(account_id, bot_id)  # KeyError если нет
    system = system_for_bot(account_id, bot_id)
    # подмешиваем последние реплики из истории бота, если messages короткие
    hist = recent_history(account_id, bot_id, limit=12)
    hist_msgs = [{"role": h["role"], "content": h["content"]} for h in hist if h.get("role") in ("user", "assistant")]

    # берём user text для памяти
    user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            user_text = m["content"]
            break

    full_msgs = hist_msgs + messages
    # core chat уже добавляет system — передадим наш через prepend в messages
    answer = core_chat(
        [{"role": "system", "content": system}, *full_msgs],
        max_tokens=max_tokens,
    )

    if user_text:
        append_history(account_id, bot_id, "user", user_text)
        # авто-память: короткие факты «меня зовут X»
        m = re.search(r"(?:меня зовут|my name is|im|i'm)\s+([A-Za-zА-Яа-яЁё]{2,40})", user_text, re.I)
        if m:
            remember(account_id, bot_id, "user_name", m.group(1))
    append_history(account_id, bot_id, "assistant", answer)
    return answer
