from __future__ import annotations
"""Регистрация, вход и проверка токена. Все пользовательские данные скоупятся по user_id."""
import hashlib
import hmac
import os
import re
import secrets
from typing import Any

import core_store as store

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PBKDF2_ROUNDS = 120_000


def _pepper() -> bytes:
    return (os.getenv("AYVIA_PW_SALT") or "ayvia-local-salt").encode()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode() + _pepper(), _PBKDF2_ROUNDS)
    return f"pbkdf2${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        kind, salt, hexdk = (stored or "").split("$", 2)
    except ValueError:
        return False
    if kind != "pbkdf2":
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode() + _pepper(), _PBKDF2_ROUNDS)
    return hmac.compare_digest(dk.hex(), hexdk)


def _hash_token(raw: str) -> str:
    return hashlib.sha256((_pepper() + raw.encode())).hexdigest()


def _public_user(row: dict) -> dict:
    return {
        "id": row["id"],
        "user_id": row["id"],
        "email": row["email"],
        "display_name": row.get("display_name") or "",
    }


def register(email: str, password: str, display_name: str = "") -> dict:
    store.init()
    em = (email or "").strip().lower()
    if not _EMAIL_RE.match(em):
        raise ValueError("некорректный email")
    if len(password or "") < 6:
        raise ValueError("пароль минимум 6 символов")
    uid = store.new_id(20)
    try:
        store.execute(
            "INSERT INTO users (id, email, password_hash, display_name, created_at) VALUES (?,?,?,?,?)",
            (uid, em, hash_password(password), (display_name or em.split("@")[0])[:80], store.now()),
        )
    except Exception as e:
        if "UNIQUE" in str(e).upper() or "unique" in str(e).lower():
            raise ValueError("email уже зарегистрирован")
        raise
    token = issue_token(uid)
    user = get_user(uid)
    return {"user": user, "token": token, "user_id": uid}


def login(email: str, password: str) -> dict:
    store.init()
    em = (email or "").strip().lower()
    row = store.query_one("SELECT * FROM users WHERE email=?", (em,))
    if not row or not verify_password(password or "", row["password_hash"]):
        raise ValueError("неверный логин или пароль")
    token = issue_token(row["id"])
    return {"user": _public_user(row), "token": token, "user_id": row["id"]}


def issue_token(user_id: str) -> str:
    store.init()
    raw = "ayv_" + secrets.token_urlsafe(32)
    store.execute(
        "INSERT INTO auth_tokens (token_hash, user_id, created_at, last_used) VALUES (?,?,?,?)",
        (_hash_token(raw), user_id, store.now(), store.now()),
    )
    return raw


def user_from_token(raw: str | None) -> dict | None:
    if not raw:
        return None
    store.init()
    row = store.query_one(
        "SELECT u.* FROM auth_tokens t JOIN users u ON u.id=t.user_id WHERE t.token_hash=?",
        (_hash_token(raw.strip()),),
    )
    if not row:
        return None
    store.execute(
        "UPDATE auth_tokens SET last_used=? WHERE token_hash=?",
        (store.now(), _hash_token(raw.strip())),
    )
    return _public_user(row)


def logout(raw: str | None) -> None:
    if not raw:
        return
    store.init()
    store.execute("DELETE FROM auth_tokens WHERE token_hash=?", (_hash_token(raw.strip()),))


def get_user(user_id: str) -> dict | None:
    store.init()
    row = store.query_one("SELECT * FROM users WHERE id=?", (user_id,))
    return _public_user(row) if row else None


def ensure_external_user(external_id: str, display_name: str = "") -> dict:
    """Служебные аккаунты (Telegram): стабильный user_id без общего 'default'."""
    store.init()
    ext = re.sub(r"[^a-zA-Z0-9_\-:.]", "-", (external_id or "").strip())[:80]
    if not ext:
        raise ValueError("пустой external_id")
    email = f"{ext}@external.ayvia.local"
    row = store.query_one("SELECT * FROM users WHERE email=?", (email,))
    if row:
        token = issue_token(row["id"])
        return {"user": _public_user(row), "token": token, "user_id": row["id"]}
    uid = "ext_" + hashlib.sha256(ext.encode()).hexdigest()[:16]
    # если id занят — новый
    if store.query_one("SELECT id FROM users WHERE id=?", (uid,)):
        uid = store.new_id(20)
    store.execute(
        "INSERT INTO users (id, email, password_hash, display_name, created_at) VALUES (?,?,?,?,?)",
        (uid, email, hash_password(secrets.token_urlsafe(18)), (display_name or ext)[:80], store.now()),
    )
    token = issue_token(uid)
    user = get_user(uid)
    return {"user": user, "token": token, "user_id": uid}


def extract_bearer(authorization: str | None, header_token: str | None = None) -> str | None:
    if header_token and header_token.strip():
        return header_token.strip()
    if not authorization:
        return None
    a = authorization.strip()
    if a.lower().startswith("bearer "):
        return a[7:].strip()
    return a or None


def require_user_from_headers(authorization: str | None, header_token: str | None = None) -> dict:
    token = extract_bearer(authorization, header_token)
    user = user_from_token(token)
    if not user:
        raise PermissionError("нужна авторизация")
    return user


def assert_owner(user_id: str, claimed: str | None) -> str:
    """Клиентский account_id/user_id допускается только если совпадает с токеном."""
    uid = (user_id or "").strip()
    if not uid:
        raise PermissionError("нужна авторизация")
    c = (claimed or "").strip()
    if c and c not in (uid, "default"):
        raise PermissionError("чужой user_id")
    return uid
