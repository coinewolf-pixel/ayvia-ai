from __future__ import annotations
"""Лёгкая SQLite БД платформы AYVIA (пользователи, сессии, память)."""
import hashlib
import os
import sqlite3
import time
import uuid
from pathlib import Path

_DIR = Path(__file__).resolve().parent.parent
_DB = Path(os.getenv("AYVIA_DB", str(_DIR / "data" / "ayvia.db")))
_SCHEMA = _DIR / "database" / "schema.sql"


def connect() -> sqlite3.Connection:
    _DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = connect()
    if _SCHEMA.exists():
        conn.executescript(_SCHEMA.read_text(encoding="utf-8"))
    else:
        conn.execute("CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()


def _hash(pw: str) -> str:
    salt = os.getenv("AYVIA_PW_SALT", "ayvia-local-salt")
    return hashlib.sha256((salt + pw).encode()).hexdigest()


def create_user(email: str, password: str, display_name: str = "") -> dict:
    init_db()
    uid = uuid.uuid4().hex
    conn = connect()
    try:
        conn.execute(
            "INSERT INTO users (id, email, password_hash, display_name, created_at, is_admin) VALUES (?,?,?,?,?,0)",
            (uid, email.strip().lower(), _hash(password), display_name or email.split("@")[0], time.time()),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise ValueError("email already registered")
    conn.close()
    return {"id": uid, "email": email.strip().lower(), "display_name": display_name}


def auth_user(email: str, password: str) -> dict | None:
    init_db()
    conn = connect()
    row = conn.execute(
        "SELECT * FROM users WHERE email=?", (email.strip().lower(),)
    ).fetchone()
    conn.close()
    if not row or row["password_hash"] != _hash(password):
        return None
    return {"id": row["id"], "email": row["email"], "display_name": row["display_name"], "is_admin": row["is_admin"]}


def create_api_key(user_id: str, name: str = "default") -> str:
    init_db()
    raw = "ayv_" + uuid.uuid4().hex + uuid.uuid4().hex[:8]
    kid = uuid.uuid4().hex
    conn = connect()
    conn.execute(
        "INSERT INTO api_keys (id, user_id, key_hash, name, created_at) VALUES (?,?,?,?,?)",
        (kid, user_id, _hash(raw), name, time.time()),
    )
    conn.commit()
    conn.close()
    return raw


def user_by_api_key(raw_key: str) -> dict | None:
    init_db()
    conn = connect()
    rows = conn.execute("SELECT k.user_id, u.email, u.display_name, u.is_admin FROM api_keys k JOIN users u ON u.id=k.user_id").fetchall()
    h = _hash(raw_key)
    # compare hashed
    row = conn.execute(
        "SELECT k.user_id, u.email, u.display_name, u.is_admin FROM api_keys k JOIN users u ON u.id=k.user_id WHERE k.key_hash=?",
        (h,),
    ).fetchone()
    if row:
        conn.execute("UPDATE api_keys SET last_used=? WHERE key_hash=?", (time.time(), h))
        conn.commit()
    conn.close()
    if not row:
        return None
    return {"id": row["user_id"], "email": row["email"], "display_name": row["display_name"], "is_admin": row["is_admin"]}


def save_fact(user_id: str, bot_id: str | None, key: str, value: str) -> None:
    init_db()
    conn = connect()
    fid = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO memory_facts (id, user_id, bot_id, key, value, created_at) VALUES (?,?,?,?,?,?) "
        "ON CONFLICT(user_id, bot_id, key) DO UPDATE SET value=excluded.value, created_at=excluded.created_at",
        (fid, user_id, bot_id or "", key[:120], value[:4000], time.time()),
    )
    conn.commit()
    conn.close()


def list_facts(user_id: str, bot_id: str | None = None, limit: int = 50) -> list[dict]:
    init_db()
    conn = connect()
    if bot_id:
        rows = conn.execute(
            "SELECT key, value, created_at FROM memory_facts WHERE user_id=? AND bot_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, bot_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT key, value, created_at FROM memory_facts WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_routes() -> list[dict]:
    init_db()
    conn = connect()
    rows = conn.execute("SELECT * FROM model_routes WHERE enabled=1 ORDER BY priority").fetchall()
    conn.close()
    return [dict(r) for r in rows]
