from __future__ import annotations
"""Сгенерированные медиа на диске, строго в каталоге владельца user_id."""
import base64
import os
import re
from pathlib import Path

import core_store as store

_DIR = Path(__file__).resolve().parent


def _media_root() -> Path:
    env = (os.getenv("AYVIA_MEDIA_DIR") or "").strip()
    if env:
        return Path(env)
    import core_store as store
    return store.data_root() / "media"


def _safe_uid(user_id: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-]", "-", (user_id or "").strip())[:80]
    if not s:
        raise ValueError("пустой user_id")
    return s


def save_b64(
    user_id: str,
    image_b64: str,
    mime: str = "image/png",
    session_id: str | None = None,
    bot_id: str | None = None,
    kind: str = "image",
) -> dict:
    store.init()
    raw = (image_b64 or "").strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    data = base64.b64decode(raw)
    if len(data) < 32:
        raise ValueError("пустое медиа")
    mid = store.new_id(16)
    ext = ".jpg" if "jpeg" in (mime or "") else ".png"
    folder = _media_root() / _safe_uid(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{mid}{ext}"
    path.write_bytes(data)
    store.execute(
        "INSERT INTO media_files (id, user_id, session_id, bot_id, path, mime, kind, created_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (mid, user_id, session_id or "", bot_id or "", str(path), mime or "image/png", kind, store.now()),
    )
    return {"id": mid, "user_id": user_id, "mime": mime, "path": str(path), "kind": kind}


def get_owned(user_id: str, media_id: str) -> dict | None:
    store.init()
    row = store.query_one(
        "SELECT * FROM media_files WHERE id=? AND user_id=?",
        (media_id, user_id),
    )
    return row


def list_owned(user_id: str, limit: int = 40) -> list[dict]:
    store.init()
    return store.query(
        "SELECT id, user_id, session_id, bot_id, mime, kind, created_at FROM media_files "
        "WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
        (user_id, limit),
    )
