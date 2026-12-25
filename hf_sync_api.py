from __future__ import annotations
"""Authenticated/admin HTTP API for Hugging Face model auto-sync."""
import os

from fastapi import APIRouter, Header, HTTPException

import auth
import hf_model_sync as sync

router = APIRouter(tags=["hf-sync"])


def _admin_key() -> str:
    return (os.getenv("AYVIA_ADMIN_KEY") or "").strip()


def require_hf_sync_auth(
    key: str | None = None,
    authorization: str | None = None,
    x_ayvia_token: str | None = None,
    x_ayvia_admin_key: str | None = None,
) -> dict:
    expected = _admin_key()
    provided = (key or x_ayvia_admin_key or "").strip()
    if expected and provided and provided == expected:
        return {"role": "admin", "id": "admin"}
    try:
        user = auth.require_user_from_headers(authorization, x_ayvia_token)
        return {"role": "user", "id": user["id"], "user": user}
    except PermissionError:
        raise HTTPException(401, "нужна авторизация или админ-ключ")


@router.get("/api/hf-sync/status")
def hf_sync_status(
    key: str = "",
    authorization: str | None = Header(default=None),
    x_ayvia_token: str | None = Header(default=None),
    x_ayvia_admin_key: str | None = Header(default=None),
):
    auth_info = require_hf_sync_auth(key, authorization, x_ayvia_token, x_ayvia_admin_key)
    return sync.public_status(include_paths=auth_info.get("role") == "admin")


@router.post("/api/hf-sync/run")
def hf_sync_run(
    key: str = "",
    authorization: str | None = Header(default=None),
    x_ayvia_token: str | None = Header(default=None),
    x_ayvia_admin_key: str | None = Header(default=None),
):
    auth_info = require_hf_sync_auth(key, authorization, x_ayvia_token, x_ayvia_admin_key)
    started = sync.start_background_sync()
    status = sync.public_status(include_paths=auth_info.get("role") == "admin")
    status.update(started)
    return status
