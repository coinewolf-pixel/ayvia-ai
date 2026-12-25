from __future__ import annotations
"""Per-user paths and limits for the «Экран ИИ» browser."""
import os
import re
from pathlib import Path

_SAFE = re.compile(r"[^a-zA-Z0-9_-]+")


def screen_dir() -> Path:
    raw = (os.getenv("AYVIA_AGENT_SCREEN_DIR") or "data/agent_screens").strip()
    path = Path(raw)
    path.mkdir(parents=True, exist_ok=True)
    return path


def activity_dir() -> Path:
    raw = (os.getenv("AYVIA_AGENT_ACTIVITY_DIR") or "data/agent_activity").strip()
    path = Path(raw)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_user_id(user_id: str) -> str:
    uid = _SAFE.sub("_", (user_id or "").strip())[:80]
    if not uid:
        raise ValueError("нужен user_id для сессии Экрана ИИ")
    return uid


def screen_path(user_id: str) -> Path:
    return screen_dir() / f"{safe_user_id(user_id)}.jpg"


def activity_path(user_id: str) -> Path:
    return activity_dir() / f"{safe_user_id(user_id)}.jsonl"


def idle_seconds() -> float:
    try:
        return max(30.0, float(os.getenv("AYVIA_BROWSER_IDLE_SEC", "600")))
    except Exception:
        return 600.0


def max_sessions() -> int:
    try:
        return max(1, int(os.getenv("AYVIA_BROWSER_MAX_SESSIONS", "4")))
    except Exception:
        return 4


def stub_enabled() -> bool:
    return (os.getenv("AYVIA_BROWSER_STUB") or "").strip().lower() in ("1", "true", "yes", "on")
