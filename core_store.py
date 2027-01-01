from __future__ import annotations
"""
SQLite-хранилище ядра Ayvia: сессии чата, факты памяти, боты, фоновые задачи,
именованные фото-модели. WAL + busy_timeout — устойчиво к конкурентным запросам
и рестартам. Путь: AYVIA_CORE_DB или data/ayvia_core.db.
"""
import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_DIR = Path(__file__).resolve().parent
_DEFAULT_DB = _DIR / "data" / "ayvia_core.db"

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None
_db_path: Path | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bots (
  account_id TEXT NOT NULL,
  bot_id     TEXT NOT NULL,
  meta_json  TEXT NOT NULL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  gender TEXT DEFAULT 'female',
  appearance_prompt TEXT DEFAULT '',
  photo_seed INTEGER,
  reference_image_url TEXT DEFAULT '',
  avatar_url TEXT DEFAULT '',
  PRIMARY KEY (account_id, bot_id)
);

CREATE TABLE IF NOT EXISTS sessions (
  id         TEXT PRIMARY KEY,
  account_id TEXT NOT NULL,
  bot_id     TEXT NOT NULL DEFAULT '',
  title      TEXT,
  summary_text TEXT DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_acc
  ON sessions(account_id, bot_id, updated_at);

CREATE TABLE IF NOT EXISTS messages (
  id         TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  role       TEXT NOT NULL,
  content    TEXT NOT NULL,
  extra_json TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_sess
  ON messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS memory_facts (
  account_id TEXT NOT NULL,
  bot_id     TEXT NOT NULL DEFAULT '',
  key        TEXT NOT NULL,
  value      TEXT NOT NULL,
  updated_at REAL NOT NULL,
  PRIMARY KEY (account_id, bot_id, key)
);

CREATE TABLE IF NOT EXISTS tasks (
  id           TEXT PRIMARY KEY,
  account_id   TEXT NOT NULL,
  bot_id       TEXT NOT NULL DEFAULT '',
  session_id   TEXT NOT NULL DEFAULT '',
  kind         TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  status       TEXT NOT NULL,
  result_json  TEXT,
  error        TEXT,
  created_at   REAL NOT NULL,
  started_at   REAL,
  finished_at  REAL
);
CREATE INDEX IF NOT EXISTS idx_tasks_acc ON tasks(account_id, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, created_at);

CREATE TABLE IF NOT EXISTS photo_models (
  id          TEXT PRIMARY KEY,
  account_id  TEXT NOT NULL,
  name        TEXT NOT NULL,
  description TEXT,
  appearance  TEXT,
  seed        INTEGER NOT NULL,
  created_at  REAL NOT NULL,
  updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_photo_models_acc
  ON photo_models(account_id, name);

CREATE TABLE IF NOT EXISTS photo_model_refs (
  id         TEXT PRIMARY KEY,
  model_id   TEXT NOT NULL,
  path       TEXT NOT NULL,
  mime       TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_photo_refs_model ON photo_model_refs(model_id);

CREATE TABLE IF NOT EXISTS users (
  id            TEXT PRIMARY KEY,
  email         TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  display_name  TEXT,
  created_at    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_tokens (
  token_hash TEXT PRIMARY KEY,
  user_id    TEXT NOT NULL,
  created_at REAL NOT NULL,
  last_used  REAL
);
CREATE INDEX IF NOT EXISTS idx_auth_tokens_user ON auth_tokens(user_id);

CREATE TABLE IF NOT EXISTS media_files (
  id         TEXT PRIMARY KEY,
  user_id    TEXT NOT NULL,
  session_id TEXT,
  bot_id     TEXT NOT NULL DEFAULT '',
  path       TEXT NOT NULL,
  mime       TEXT,
  kind       TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_user ON media_files(user_id, created_at);

CREATE TABLE IF NOT EXISTS voice_settings (
  account_id TEXT NOT NULL,
  bot_id     TEXT NOT NULL DEFAULT '',
  voice      TEXT NOT NULL,
  updated_at REAL NOT NULL,
  PRIMARY KEY (account_id, bot_id)
);
"""


def _writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".ayvia_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def data_root() -> Path:
    """Каталог data/ или /tmp, если checkout только для чтения (CI)."""
    preferred = _DIR / "data"
    if _writable_dir(preferred):
        return preferred
    fallback = Path(os.getenv("TMPDIR") or "/tmp") / "ayvia-data"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def db_path() -> Path:
    env = (os.getenv("AYVIA_CORE_DB") or "").strip()
    if env:
        return Path(env)
    if _writable_dir(_DEFAULT_DB.parent):
        return _DEFAULT_DB
    # CI/read-only checkouts: keep the process importable, persist under /tmp
    fallback = Path(os.getenv("TMPDIR") or "/tmp") / "ayvia_core.db"
    fallback.parent.mkdir(parents=True, exist_ok=True)
    return fallback


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=8000")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(r[1]) for r in rows}


def _migrate_bots_identity(conn: sqlite3.Connection) -> None:
    """Добавить колонки внешности бота и заполнить их из meta_json без потери данных."""
    import random

    cols = _table_columns(conn, "bots")
    wanted = {
        "gender": "TEXT DEFAULT 'female'",
        "appearance_prompt": "TEXT DEFAULT ''",
        "photo_seed": "INTEGER",
        "reference_image_url": "TEXT DEFAULT ''",
        "avatar_url": "TEXT DEFAULT ''",
    }
    for name, decl in wanted.items():
        if name not in cols:
            conn.execute(f"ALTER TABLE bots ADD COLUMN {name} {decl}")
    rows = conn.execute(
        "SELECT account_id, bot_id, meta_json, gender, appearance_prompt, "
        "photo_seed, reference_image_url, avatar_url FROM bots"
    ).fetchall()
    for row in rows:
        meta = loads(row["meta_json"], {}) or {}
        gender = (row["gender"] or meta.get("gender") or "female").strip() or "female"
        appearance = row["appearance_prompt"]
        if appearance is None or str(appearance).strip() == "":
            appearance = str(meta.get("appearance_prompt") or "")
        seed = row["photo_seed"] if row["photo_seed"] not in (None, 0, "") else meta.get("photo_seed")
        try:
            seed_i = int(seed) if seed not in (None, "", 0) else 0
        except Exception:
            seed_i = 0
        if seed_i <= 0:
            seed_i = random.randint(1, 2_147_483_646)
        ref = (row["reference_image_url"] or meta.get("reference_image_url") or "").strip()
        avatar = (row["avatar_url"] or meta.get("avatar_url") or "").strip()
        conn.execute(
            "UPDATE bots SET gender=?, appearance_prompt=?, photo_seed=?, "
            "reference_image_url=?, avatar_url=? WHERE account_id=? AND bot_id=?",
            (gender, appearance, seed_i, ref, avatar, row["account_id"], row["bot_id"]),
        )
        changed = False
        if meta.get("gender") != gender:
            meta["gender"] = gender
            changed = True
        if (meta.get("appearance_prompt") or "") != appearance:
            meta["appearance_prompt"] = appearance
            changed = True
        if int(meta.get("photo_seed") or 0) != seed_i:
            meta["photo_seed"] = seed_i
            changed = True
        if (meta.get("reference_image_url") or "") != ref:
            meta["reference_image_url"] = ref
            changed = True
        if (meta.get("avatar_url") or "") != avatar:
            meta["avatar_url"] = avatar
            changed = True
        if changed:
            conn.execute(
                "UPDATE bots SET meta_json=? WHERE account_id=? AND bot_id=?",
                (dumps(meta), row["account_id"], row["bot_id"]),
            )


def _migrate_session_summary(conn: sqlite3.Connection) -> None:
    cols = _table_columns(conn, "sessions")
    if "summary_text" not in cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN summary_text TEXT DEFAULT ''")


def _apply_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    _migrate_bots_identity(conn)
    _migrate_session_summary(conn)
    conn.commit()


def configure(path: str | Path | None = None) -> None:
    """Переоткрыть БД (тесты / смена пути)."""
    global _conn, _db_path
    with _lock:
        if _conn is not None:
            try:
                _conn.close()
            except Exception:
                pass
            _conn = None
        _db_path = Path(path) if path else db_path()
        _conn = _connect(_db_path)
        _apply_schema(_conn)


def get_conn() -> sqlite3.Connection:
    global _conn, _db_path
    with _lock:
        wanted = db_path()
        if _conn is None or _db_path != wanted:
            configure(wanted)
        assert _conn is not None
        return _conn


def init() -> None:
    conn = get_conn()
    with _lock:
        _apply_schema(conn)


def execute(sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
    with _lock:
        conn = get_conn()
        cur = conn.execute(sql, params)
        conn.commit()
        return cur


def executemany(sql: str, seq: list) -> None:
    with _lock:
        conn = get_conn()
        conn.executemany(sql, seq)
        conn.commit()


def query(sql: str, params: tuple | list = ()) -> list[dict]:
    with _lock:
        conn = get_conn()
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def query_one(sql: str, params: tuple | list = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def new_id(n: int = 16) -> str:
    return uuid.uuid4().hex[:n]


def now() -> float:
    return time.time()


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def loads(raw: str | None, default: Any = None) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def atomic_write_text(path: Path, text: str) -> None:
    """Атомарная запись файла: tmp + replace, чтобы рестарт не оставил обрезок."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def close() -> None:
    global _conn
    with _lock:
        if _conn is not None:
            try:
                _conn.close()
            except Exception:
                pass
            _conn = None
