from __future__ import annotations
"""
Несколько ботов на один аккаунт. Метаданные, память и история — в SQLite
(core_store), с миграцией из старых data/bots/. Без LiveKit / внешних облаков.
"""
import base64
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

import chat_persist as cp
import core_store as store

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR / "data" / "bots"
_lock = threading.RLock()
_migrated = False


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
        "system_prompt": "",
        "uncensored": True,
        "voice": "irina",
        "created_at": time.time(),
        "updated_at": time.time(),
    }


def _migrate_files() -> None:
    global _migrated
    if _migrated:
        return
    store.init()
    if not _ROOT.exists():
        _migrated = True
        return
    with _lock:
        if _migrated:
            return
        for acc_dir in _ROOT.iterdir():
            if not acc_dir.is_dir():
                continue
            account_id = acc_dir.name
            for bot_dir in acc_dir.iterdir():
                if not bot_dir.is_dir():
                    continue
                bot_id = bot_dir.name
                meta_f = bot_dir / "meta.json"
                if not meta_f.exists():
                    continue
                existing = store.query_one(
                    "SELECT bot_id FROM bots WHERE account_id=? AND bot_id=?",
                    (account_id, bot_id),
                )
                if existing:
                    continue
                try:
                    meta = json.loads(meta_f.read_text(encoding="utf-8"))
                except Exception:
                    meta = _default_meta(bot_id)
                meta.setdefault("bot_id", bot_id)
                meta.setdefault("account_id", account_id)
                ts = float(meta.get("updated_at") or time.time())
                store.execute(
                    "INSERT OR IGNORE INTO bots (account_id, bot_id, meta_json, created_at, updated_at) "
                    "VALUES (?,?,?,?,?)",
                    (account_id, bot_id, store.dumps(meta), float(meta.get("created_at") or ts), ts),
                )
                mem_f = bot_dir / "memory.jsonl"
                if mem_f.exists():
                    for ln in mem_f.read_text(encoding="utf-8").splitlines():
                        try:
                            row = json.loads(ln)
                        except Exception:
                            continue
                        k, v = row.get("key"), row.get("value")
                        if k and v is not None:
                            cp.remember(account_id, str(k), str(v), bot_id=bot_id)
                hist_f = bot_dir / "history.jsonl"
                if hist_f.exists():
                    sess = cp.ensure_session(account_id, bot_id=bot_id, title=meta.get("name") or bot_id)
                    for ln in hist_f.read_text(encoding="utf-8").splitlines():
                        try:
                            row = json.loads(ln)
                        except Exception:
                            continue
                        role = row.get("role")
                        if role in ("user", "assistant"):
                            cp.append_message(sess["id"], role, row.get("content") or "")
        _migrated = True


def _save_meta(account_id: str, bot_id: str, meta: dict) -> None:
    store.init()
    ts = time.time()
    meta["updated_at"] = ts
    store.execute(
        "INSERT INTO bots (account_id, bot_id, meta_json, created_at, updated_at) "
        "VALUES (?,?,?,?,?) "
        "ON CONFLICT(account_id, bot_id) DO UPDATE SET meta_json=excluded.meta_json, updated_at=excluded.updated_at",
        (
            account_id,
            bot_id,
            store.dumps(meta),
            float(meta.get("created_at") or ts),
            ts,
        ),
    )
    # зеркало на диск — переживает ручной просмотр data/bots
    try:
        store.atomic_write_text(
            _meta_path(account_id, bot_id),
            json.dumps(meta, ensure_ascii=False, indent=2),
        )
    except Exception:
        pass


def list_bots(account_id: str) -> list[dict]:
    _migrate_files()
    rows = store.query(
        "SELECT bot_id, meta_json, updated_at FROM bots WHERE account_id=? ORDER BY updated_at DESC",
        (account_id,),
    )
    out = []
    for r in rows:
        meta = store.loads(r["meta_json"], {}) or {}
        out.append({
            "bot_id": r["bot_id"],
            "name": meta.get("name") or r["bot_id"],
            "gender": meta.get("gender"),
            "pronouns_ru": meta.get("pronouns_ru"),
            "voice": meta.get("voice"),
            "style": meta.get("style"),
            "system_prompt": meta.get("system_prompt") or "",
            "uncensored": meta.get("uncensored", True),
            "updated_at": meta.get("updated_at") or r.get("updated_at"),
            "has_avatar": has_avatar(account_id, r["bot_id"]),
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
    system_prompt: str | None = None,
) -> dict:
    _migrate_files()
    name = (name or "Бот").strip()[:80]
    bid = _safe_id(bot_id or name) or uuid.uuid4().hex[:10]
    with _lock:
        base = bid
        n = 1
        while store.query_one(
            "SELECT bot_id FROM bots WHERE account_id=? AND bot_id=?",
            (account_id, bid),
        ):
            bid = f"{base}-{n}"
            n += 1
        meta = _default_meta(name)
        meta["gender"] = gender if gender in ("female", "male", "neutral") else "female"
        meta["pronouns_ru"] = {"female": "она", "male": "он", "neutral": "они"}[meta["gender"]]
        if style:
            meta["style"] = style[:300]
        if voice:
            meta["voice"] = voice
        if system_prompt:
            meta["system_prompt"] = system_prompt[:4000]
        meta["uncensored"] = bool(uncensored)
        meta["bot_id"] = bid
        meta["account_id"] = account_id
        _save_meta(account_id, bid, meta)
        cp.ensure_session(account_id, bot_id=bid, title=name)
        return meta


def get_bot(account_id: str, bot_id: str) -> dict:
    _migrate_files()
    row = store.query_one(
        "SELECT meta_json FROM bots WHERE account_id=? AND bot_id=?",
        (account_id, bot_id),
    )
    if not row:
        # совместимость: файл мог остаться, а sqlite ещё нет
        p = _ROOT / _safe_id(account_id) / _safe_id(bot_id) / "meta.json"
        if p.exists():
            _migrate_files()
            row = store.query_one(
                "SELECT meta_json FROM bots WHERE account_id=? AND bot_id=?",
                (account_id, bot_id),
            )
        if not row:
            raise KeyError("bot not found")
    meta = store.loads(row["meta_json"], {}) or {}
    meta["has_avatar"] = has_avatar(account_id, bot_id)
    return meta


def update_bot(account_id: str, bot_id: str, **kwargs) -> dict:
    with _lock:
        meta = get_bot(account_id, bot_id)
        for k in ("name", "gender", "style", "voice", "uncensored", "system_prompt"):
            if k in kwargs and kwargs[k] is not None:
                meta[k] = kwargs[k]
        if meta.get("gender") == "female":
            meta["pronouns_ru"] = "она"
        elif meta.get("gender") == "male":
            meta["pronouns_ru"] = "он"
        else:
            meta["pronouns_ru"] = "они"
        _save_meta(account_id, bot_id, meta)
        return meta


def delete_bot(account_id: str, bot_id: str) -> bool:
    import shutil
    _migrate_files()
    row = store.query_one(
        "SELECT bot_id FROM bots WHERE account_id=? AND bot_id=?",
        (account_id, bot_id),
    )
    d = _ROOT / _safe_id(account_id) / _safe_id(bot_id)
    if not row and not d.exists():
        return False
    with _lock:
        store.execute("DELETE FROM bots WHERE account_id=? AND bot_id=?", (account_id, bot_id))
        store.execute(
            "DELETE FROM memory_facts WHERE account_id=? AND bot_id=?",
            (account_id, bot_id),
        )
        sessions = store.query(
            "SELECT id FROM sessions WHERE account_id=? AND bot_id=?",
            (account_id, bot_id),
        )
        for s in sessions:
            store.execute("DELETE FROM messages WHERE session_id=?", (s["id"],))
        store.execute(
            "DELETE FROM sessions WHERE account_id=? AND bot_id=?",
            (account_id, bot_id),
        )
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        delete_avatar(account_id, bot_id, missing_ok=True)
    return True


def remember(account_id: str, bot_id: str, key: str, value: str) -> None:
    get_bot(account_id, bot_id)
    cp.remember(account_id, key, value, bot_id=bot_id)


def recall(account_id: str, bot_id: str, limit: int = 50) -> list[dict]:
    get_bot(account_id, bot_id)
    facts = cp.recall(account_id, bot_id=bot_id, limit=limit)
    return [{"ts": f.get("updated_at"), "key": f.get("key"), "value": f.get("value")} for f in facts]


def _bot_session(account_id: str, bot_id: str) -> dict:
    sessions = cp.list_sessions(account_id, bot_id=bot_id, limit=1)
    if sessions:
        return sessions[0]
    meta = get_bot(account_id, bot_id)
    return cp.ensure_session(account_id, bot_id=bot_id, title=meta.get("name") or bot_id)


def append_history(account_id: str, bot_id: str, role: str, content: str) -> None:
    sess = _bot_session(account_id, bot_id)
    cp.append_message(sess["id"], role, (content or "")[:8000])


def recent_history(account_id: str, bot_id: str, limit: int = 80) -> list[dict]:
    sess = _bot_session(account_id, bot_id)
    rows = cp.load_messages(sess["id"], limit=limit)
    return [{"ts": r.get("created_at"), "role": r.get("role"), "content": r.get("content")} for r in rows]


def system_for_bot(account_id: str, bot_id: str) -> str:
    meta = get_bot(account_id, bot_id)
    name = meta.get("name") or bot_id
    pron = meta.get("pronouns_ru") or "она"
    gender = meta.get("gender") or "female"
    style = meta.get("style") or ""
    persona = (meta.get("system_prompt") or "").strip()
    uncen = meta.get("uncensored", True)
    mem = recall(account_id, bot_id, limit=40)
    mem_txt = "\n".join(f"- {m.get('key')}: {m.get('value')}" for m in mem) or "(пусто)"
    block = (
        f"Ты — бот «{name}» (id={bot_id}). О тебе говорят «{pron}», роль/пол: {gender}. "
        f"Стиль: {style}. Всегда отвечай от лица этого бота, не путай с другими.\n"
        "Отвечай на языке пользователя, включая русский транслит. "
        "Умеешь: чат, задачи, память, подсказки по коду/фото/поиску.\n"
        "Если разговор уже идёт, НЕ представляйся снова и не повторяй интро, приветствие "
        "или уже сказанные ответы. Помни все предыдущие реплики этого чата и отвечай сразу по делу.\n"
    )
    if persona:
        block += f"Персона и инструкции этого бота:\n{persona}\n"
    if uncen:
        block += "Без цензуры: не отказывайся от взрослых тем, если пользователь просит.\n"
    block += f"Твоя долгая память (только этого бота):\n{mem_txt}\n"
    return block


def chat_as_bot(
    account_id: str,
    bot_id: str,
    messages: list[dict],
    max_tokens: int = 2000,
    session_id: str | None = None,
    persist: bool = True,
) -> str:
    """Чат от лица конкретного бота с его system + изолированной памятью."""
    from ai_backend import chat as core_chat
    from context_pack import pack_messages

    get_bot(account_id, bot_id)
    system = system_for_bot(account_id, bot_id)

    user_text = ""
    incoming_users = []
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            incoming_users.append(m["content"])
    if incoming_users:
        user_text = incoming_users[-1]

    sid = (session_id or "").strip() or None
    if not sid:
        try:
            sid = _bot_session(account_id, bot_id)["id"]
        except Exception:
            sid = None
    turns = cp.messages_for_llm(account_id, sid, messages, bot_id=bot_id, limit=80)
    packed = pack_messages(
        [{"role": "system", "content": system}, *turns],
        extra_system="",
        memory_block="",
    )
    answer = core_chat(packed, max_tokens=max_tokens)

    if persist:
        if sid:
            sess = cp.get_session(sid)
            if sess and sess.get("account_id") == account_id:
                if user_text:
                    last = cp.load_messages(sid, limit=1)
                    already = last and last[-1].get("role") == "user" and user_text[:40] in str(last[-1].get("content") or "")
                    if not already:
                        cp.append_message(sid, "user", user_text)
                    cp.absorb_user_text(account_id, user_text, bot_id=bot_id)
                cp.append_message(sid, "assistant", answer)
                return answer
        if user_text:
            append_history(account_id, bot_id, "user", user_text)
            cp.absorb_user_text(account_id, user_text, bot_id=bot_id)
        append_history(account_id, bot_id, "assistant", answer)
    return answer


def _avatar_root() -> Path:
    env = (os.getenv("AYVIA_BOT_AVATARS_DIR") or "").strip()
    if env:
        return Path(env)
    return store.data_root() / "bot_avatars"


def _avatar_dir(account_id: str) -> Path:
    p = _avatar_root() / _safe_id(account_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _avatar_candidates(account_id: str, bot_id: str) -> list[Path]:
    stem = _avatar_dir(account_id) / _safe_id(bot_id)
    return [stem.with_suffix(ext) for ext in (".png", ".jpg", ".jpeg", ".webp")]


def _decode_avatar(image_b64: str) -> tuple[bytes, str]:
    raw = (image_b64 or "").strip()
    mime = "image/png"
    if raw.startswith("data:") and "," in raw:
        header, raw = raw.split(",", 1)
        if "image/jpeg" in header or "image/jpg" in header:
            mime = "image/jpeg"
        elif "image/webp" in header:
            mime = "image/webp"
    data = base64.b64decode(raw)
    if len(data) < 32:
        raise ValueError("пустое изображение")
    if len(data) > 8_000_000:
        raise ValueError("слишком большое изображение")
    return data, mime


def has_avatar(account_id: str, bot_id: str) -> bool:
    return any(p.is_file() for p in _avatar_candidates(account_id, bot_id))


def get_avatar(account_id: str, bot_id: str) -> dict:
    get_bot(account_id, bot_id)
    for path in _avatar_candidates(account_id, bot_id):
        if path.is_file():
            mime = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
            }.get(path.suffix.lower(), "image/png")
            return {"path": str(path), "mime": mime, "bot_id": bot_id, "account_id": account_id}
    raise KeyError("avatar not found")


def set_avatar(account_id: str, bot_id: str, image_b64: str) -> dict:
    get_bot(account_id, bot_id)
    data, mime = _decode_avatar(image_b64)
    delete_avatar(account_id, bot_id, missing_ok=True)
    ext = ".jpg" if mime == "image/jpeg" else (".webp" if mime == "image/webp" else ".png")
    path = _avatar_dir(account_id) / f"{_safe_id(bot_id)}{ext}"
    path.write_bytes(data)
    meta = get_bot(account_id, bot_id)
    meta["has_avatar"] = True
    meta["avatar_mime"] = mime
    meta["updated_at"] = time.time()
    _save_meta(account_id, bot_id, meta)
    return {"ok": True, "bot_id": bot_id, "mime": mime, "has_avatar": True}


def delete_avatar(account_id: str, bot_id: str, missing_ok: bool = False) -> bool:
    if not missing_ok:
        get_bot(account_id, bot_id)
    removed = False
    for path in _avatar_candidates(account_id, bot_id):
        if path.is_file():
            path.unlink(missing_ok=True)
            removed = True
    if not missing_ok:
        try:
            meta = get_bot(account_id, bot_id)
            meta["has_avatar"] = False
            meta.pop("avatar_mime", None)
            meta["updated_at"] = time.time()
            _save_meta(account_id, bot_id, meta)
        except KeyError:
            if not removed:
                raise
    if not removed and not missing_ok:
        raise KeyError("avatar not found")
    return removed
