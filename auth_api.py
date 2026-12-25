from __future__ import annotations
"""HTTP: регистрация, вход, текущий пользователь. Плюс FastAPI Depends."""
import os

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

import auth

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterIn(BaseModel):
    email: str
    password: str = Field(min_length=6)
    display_name: str = ""


class LoginIn(BaseModel):
    email: str
    password: str


class ServiceIn(BaseModel):
    external_id: str
    display_name: str = ""


def current_user(
    authorization: str | None = Header(default=None),
    x_ayvia_token: str | None = Header(default=None),
) -> dict:
    try:
        return auth.require_user_from_headers(authorization, x_ayvia_token)
    except PermissionError:
        raise HTTPException(401, "нужна авторизация")


def scoped_user_id(user: dict, claimed: str | None = None) -> str:
    try:
        return auth.assert_owner(user["id"], claimed)
    except PermissionError as e:
        raise HTTPException(403, str(e))


@router.post("/register")
def register(body: RegisterIn):
    try:
        return auth.register(body.email, body.password, body.display_name)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/login")
def login(body: LoginIn):
    try:
        return auth.login(body.email, body.password)
    except ValueError as e:
        raise HTTPException(401, str(e))


@router.get("/me")
def me(
    authorization: str | None = Header(default=None),
    x_ayvia_token: str | None = Header(default=None),
):
    user = current_user(authorization, x_ayvia_token)
    return {"user": user, "user_id": user["id"]}


@router.post("/logout")
def logout(
    authorization: str | None = Header(default=None),
    x_ayvia_token: str | None = Header(default=None),
):
    auth.logout(auth.extract_bearer(authorization, x_ayvia_token))
    return {"ok": True}


@router.post("/service")
def service_login(
    body: ServiceIn,
    x_ayvia_service: str | None = Header(default=None),
):
    expected = (os.getenv("AYVIA_BOT_TOKEN") or os.getenv("AYVIA_ADMIN_KEY") or "").strip()
    if not expected or (x_ayvia_service or "").strip() != expected:
        raise HTTPException(401, "неверный сервисный ключ")
    try:
        return auth.ensure_external_user(body.external_id, body.display_name)
    except ValueError as e:
        raise HTTPException(400, str(e))
