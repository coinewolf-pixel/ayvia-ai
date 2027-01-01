from __future__ import annotations
"""
Персистентные чаты и долгая память (основной ассистент и боты).
Изоляция: account_id + bot_id (пустой bot_id = главный чат Ayvia).
"""
import json
import re
from typing import Any

import core_store as store
from context_pack import content_to_text, format_memory, overflow_summary, pack_messages, pack_with_overflow

_NAME_RE = re.compile(
    r"(?:меня зовут|my name is|\bi am\b|\bi'm\b)\s+([A-Za-zА-Яа-яЁё]{2,40})",
    re.I,
)
_NAME_STOP = {
    "body", "photo", "image", "here", "ready", "fine", "good", "ok", "okay",
    "a", "the", "not", "just", "still", "from", "with",
}
_REMEMBER_RE = re.compile(
    r"(?:запомни|remember(?:\s+that)?|запиши)\s*[:\-]?\s*(.+)$",
    re.I | re.S,
)
_LIKE_RE = re.compile(
    r"(?:я люблю|мне нравится|i like|i love)\s+(.{2,80})$",
    re.I,
)


def _bot_key(bot_id: str | None) -> str:
    return (bot_id or "").strip()


def ensure_session(
    account_id: str,
    session_id: str | None = None,
    bot_id: str | None = None,
    title: str | None = None,
) -> dict:
    store.init()
    acc = (account_id or "default").strip() or "default"
    bid = _bot_key(bot_id)
    sid = (session_id or "").strip()
    if sid:
        row = store.query_one("SELECT * FROM sessions WHERE id=?", (sid,))
        if row:
            if row["account_id"] != acc:
                raise PermissionError("session belongs to another account")
            return row
    sid = sid or store.new_id(18)
    ts = store.now()
    store.execute(
        "INSERT INTO sessions (id, account_id, bot_id, title, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?)",
        (sid, acc, bid, (title or "Чат")[:120], ts, ts),
    )
    return store.query_one("SELECT * FROM sessions WHERE id=?", (sid,)) or {
        "id": sid, "account_id": acc, "bot_id": bid, "title": title or "Чат",
        "created_at": ts, "updated_at": ts,
    }


def list_sessions(account_id: str, bot_id: str | None = None, limit: int = 40) -> list[dict]:
    store.init()
    acc = (account_id or "default").strip() or "default"
    if bot_id is None:
        rows = store.query(
            "SELECT * FROM sessions WHERE account_id=? ORDER BY updated_at DESC LIMIT ?",
            (acc, limit),
        )
    else:
        rows = store.query(
            "SELECT * FROM sessions WHERE account_id=? AND bot_id=? "
            "ORDER BY updated_at DESC LIMIT ?",
            (acc, _bot_key(bot_id), limit),
        )
    return rows


def get_session(session_id: str) -> dict | None:
    store.init()
    return store.query_one("SELECT * FROM sessions WHERE id=?", (session_id,))


def _encode_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def decode_content(raw: str) -> Any:
    if raw is None:
        return ""
    s = str(raw)
    if s[:1] in ("{", "["):
        try:
            return json.loads(s)
        except Exception:
            return s
    return s


def append_message(
    session_id: str,
    role: str,
    content: Any,
    extra: dict | None = None,
) -> dict:
    store.init()
    sess = get_session(session_id)
    if not sess:
        raise KeyError("session not found")
    mid = store.new_id(18)
    ts = store.now()
    store.execute(
        "INSERT INTO messages (id, session_id, role, content, extra_json, created_at) "
        "VALUES (?,?,?,?,?,?)",
        (mid, session_id, role, _encode_content(content)[:200_000], store.dumps(extra) if extra else None, ts),
    )
    title = sess.get("title") or "Чат"
    if role == "user" and (not title or title == "Чат"):
        title = content_to_text(content).strip().replace("\n", " ")[:42] or "Чат"
    store.execute(
        "UPDATE sessions SET updated_at=?, title=? WHERE id=?",
        (ts, title, session_id),
    )
    return {"id": mid, "session_id": session_id, "role": role, "content": content, "created_at": ts}


def load_messages(session_id: str, limit: int = 0) -> list[dict]:
    store.init()
    rows = store.query(
        "SELECT id, role, content, extra_json, created_at FROM messages "
        "WHERE session_id=? ORDER BY created_at ASC, id ASC",
        (session_id,),
    )
    if limit and len(rows) > limit:
        rows = rows[-limit:]
    out = []
    for r in rows:
        item = {
            "id": r["id"],
            "role": r["role"],
            "content": decode_content(r["content"]),
            "created_at": r["created_at"],
        }
        extra = store.loads(r.get("extra_json"), None)
        if extra:
            item["extra"] = extra
        out.append(item)
    return out


def as_llm_messages(session_id: str, limit: int = 0) -> list[dict]:
    msgs = load_messages(session_id, limit=limit)
    return [{"role": m["role"], "content": m["content"]} for m in msgs if m.get("role") in ("user", "assistant", "system")]


def public_messages(messages: list[dict]) -> list[dict]:
    """Для UI: не тащим гигантский base64, если файл уже лежит в /media."""
    out = []
    for m in messages or []:
        item = dict(m)
        extra = dict(item.get("extra") or {})
        media_id = str(extra.get("media_id") or "").strip()
        if media_id:
            extra.pop("image_b64", None)
            extra["image"] = True
            extra["media_url"] = f"/media/{media_id}"
            item["extra"] = extra
        elif extra:
            item["extra"] = extra
        out.append(item)
    return out


def save_session_summary(session_id: str, summary: str) -> None:
    sid = (session_id or "").strip()
    if not sid:
        return
    store.init()
    store.execute(
        "UPDATE sessions SET summary_text=? WHERE id=?",
        ((summary or "")[:8000], sid),
    )


def session_summary(session_id: str | None) -> str:
    sid = (session_id or "").strip()
    if not sid:
        return ""
    sess = get_session(sid)
    return str((sess or {}).get("summary_text") or "").strip()


def remember(
    account_id: str,
    key: str,
    value: str,
    bot_id: str | None = None,
) -> None:
    if not key or value is None:
        return
    store.init()
    acc = (account_id or "default").strip() or "default"
    store.execute(
        "INSERT INTO memory_facts (account_id, bot_id, key, value, updated_at) "
        "VALUES (?,?,?,?,?) "
        "ON CONFLICT(account_id, bot_id, key) DO UPDATE SET "
        "value=excluded.value, updated_at=excluded.updated_at",
        (acc, _bot_key(bot_id), str(key)[:120], str(value)[:4000], store.now()),
    )


def recall(account_id: str, bot_id: str | None = None, limit: int = 40) -> list[dict]:
    store.init()
    acc = (account_id or "default").strip() or "default"
    return store.query(
        "SELECT key, value, updated_at FROM memory_facts "
        "WHERE account_id=? AND bot_id=? ORDER BY updated_at DESC LIMIT ?",
        (acc, _bot_key(bot_id), limit),
    )


def forget(account_id: str, key: str, bot_id: str | None = None) -> bool:
    store.init()
    acc = (account_id or "default").strip() or "default"
    cur = store.execute(
        "DELETE FROM memory_facts WHERE account_id=? AND bot_id=? AND key=?",
        (acc, _bot_key(bot_id), key),
    )
    return cur.rowcount > 0


def extract_facts(text: str) -> list[tuple[str, str]]:
    t = (text or "").strip()
    if not t:
        return []
    found: list[tuple[str, str]] = []
    m = _NAME_RE.search(t)
    if m:
        name = m.group(1).strip()
        if name.lower() not in _NAME_STOP and not name.isdigit():
            found.append(("user_name", name))
    m = _REMEMBER_RE.search(t)
    if m:
        note = m.group(1).strip()[:500]
        if note and "не удалось" not in note.lower():
            found.append(("note", note))
    m = _LIKE_RE.search(t)
    if m:
        found.append(("likes", m.group(1).strip()[:200]))
    return found


def absorb_user_text(account_id: str, text: str, bot_id: str | None = None) -> None:
    raw = (text or "").strip()
    if not raw:
        return
    low = raw.lower()
    if low.startswith("[фото") or low.startswith("[изображен"):
        return
    if "не удалось получить результаты поиска" in low:
        return
    try:
        from intent import wants_photo_request, wants_web_search
        photo_or_search = wants_photo_request(raw) or wants_web_search(raw)
    except Exception:
        photo_or_search = False
    facts = extract_facts(raw)
    if photo_or_search:
        facts = [(k, v) for k, v in facts if k == "note" and _REMEMBER_RE.search(raw)]
    for k, v in facts:
        remember(account_id, k, v, bot_id=bot_id)


def memory_block(account_id: str, bot_id: str | None = None, limit: int = 30) -> str:
    return format_memory(recall(account_id, bot_id=bot_id, limit=limit))


def _turn_text(content: Any) -> str:
    return content_to_text(content).strip()


def _dedupe_consecutive(turns: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in turns:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        item = {"role": role, "content": m.get("content")}
        if out and out[-1]["role"] == role and _turn_text(out[-1].get("content")) == _turn_text(item.get("content")):
            continue
        out.append(item)
    return out


def merge_llm_turns(stored: list[dict], incoming: list[dict] | None) -> list[dict]:
    """SQLite — источник правды; текущая реплика клиента дописывается без дублей."""
    stored_turns = _dedupe_consecutive(stored or [])
    incoming_turns = _dedupe_consecutive(
        [m for m in (incoming or []) if m.get("role") in ("user", "assistant")]
    )
    if not stored_turns:
        return incoming_turns
    if not incoming_turns:
        return stored_turns
    last_in = incoming_turns[-1]
    last_st = stored_turns[-1]
    if last_in.get("role") == "user" and not (
        last_st.get("role") == "user" and _turn_text(last_st.get("content")) == _turn_text(last_in.get("content"))
    ):
        stored_turns.append({"role": "user", "content": last_in.get("content")})
        return stored_turns
    # если клиент прислал более полную историю (сервер ещё не успел записать) — берём её
    if len(incoming_turns) > len(stored_turns):
        return incoming_turns
    return stored_turns


def messages_for_llm(
    account_id: str,
    session_id: str | None,
    incoming: list[dict] | None,
    bot_id: str | None = None,
    limit: int = 0,
) -> list[dict]:
    stored: list[dict] = []
    sid = (session_id or "").strip()
    acc = (account_id or "").strip()
    if sid and acc:
        sess = get_session(sid)
        if sess and sess.get("account_id") == acc:
            stored = as_llm_messages(sid, limit=limit)
    if not stored and bot_id:
        try:
            import bots_manager as bm
            hist = bm.recent_history(acc, bot_id, limit=limit)
            stored = [
                {"role": h["role"], "content": h["content"]}
                for h in hist
                if h.get("role") in ("user", "assistant")
            ]
        except Exception:
            stored = []
    return merge_llm_turns(stored, incoming)


def packed_for_llm(
    messages: list[dict],
    account_id: str,
    bot_id: str | None = None,
    extra_system: str = "",
    session_id: str | None = None,
) -> list[dict]:
    turns = messages_for_llm(account_id, session_id, messages, bot_id=bot_id) if session_id or bot_id else messages
    packed, dropped = pack_with_overflow(
        turns,
        memory_block=memory_block(account_id, bot_id=bot_id),
        extra_system=extra_system,
    )
    summary = overflow_summary(dropped)
    sid = (session_id or "").strip()
    if sid:
        save_session_summary(sid, summary)
    if summary:
        note = "Ранее в этом чате (реальные реплики, не выдумывай сверх этого):\n" + summary
        if packed and packed[0].get("role") == "system":
            packed[0] = {
                "role": "system",
                "content": (str(packed[0].get("content") or "") + "\n\n" + note).strip(),
            }
        else:
            packed = [{"role": "system", "content": note}, *packed]
    return packed


def record_turn(
    account_id: str,
    session_id: str | None,
    user_content: Any,
    assistant_content: Any,
    bot_id: str | None = None,
    extra: dict | None = None,
) -> str:
    sess = ensure_session(account_id, session_id=session_id, bot_id=bot_id)
    sid = sess["id"]
    if user_content is not None:
        append_message(sid, "user", user_content)
        absorb_user_text(account_id, content_to_text(user_content), bot_id=bot_id)
    if assistant_content is not None:
        append_message(sid, "assistant", assistant_content, extra=extra)
    return sid


def delete_session(account_id: str, session_id: str) -> bool:
    store.init()
    sess = get_session(session_id)
    if not sess or sess["account_id"] != account_id:
        return False
    store.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
    store.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    return True
