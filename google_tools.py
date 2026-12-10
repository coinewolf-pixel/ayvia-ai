"""
Ayvia Google Tools — авторизация Google OAuth 2.0, Google Custom Search и Google Drive.
"""
from __future__ import annotations
import _env  # noqa
import json
import os
import httpx
from google_auth_oauthlib.flow import Flow
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

_DIR = os.path.dirname(os.path.abspath(__file__))
_TOKEN_PATH = os.path.join(_DIR, "data", "google_token.json")

SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/drive.readonly",
]


def _client_config() -> dict:
    cid = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    sec = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    redir = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8187/auth/google/callback").strip()
    if not cid or not sec:
        raise ValueError("Не заданы GOOGLE_CLIENT_ID и GOOGLE_CLIENT_SECRET в .env")
    return {
        "web": {
            "client_id": cid,
            "client_secret": sec,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redir],
        }
    }


def get_auth_url() -> str:
    redir = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8187/auth/google/callback").strip()
    flow = Flow.from_client_config(_client_config(), scopes=SCOPES, redirect_uri=redir)
    auth_url, _ = flow.authorization_url(access_type="offline", include_granted_scopes="true", prompt="consent")
    return auth_url


def exchange_code(code: str) -> dict:
    redir = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8187/auth/google/callback").strip()
    flow = Flow.from_client_config(_client_config(), scopes=SCOPES, redirect_uri=redir)
    flow.fetch_token(code=code)
    creds = flow.credentials
    os.makedirs(os.path.dirname(_TOKEN_PATH), exist_ok=True)
    with open(_TOKEN_PATH, "w", encoding="utf-8") as f:
        f.write(creds.to_json())
    return {"ok": True, "message": "Google аккаунт успешно подключён!"}


def get_credentials() -> Credentials | None:
    if not os.path.exists(_TOKEN_PATH):
        return None
    try:
        return Credentials.from_authorized_user_file(_TOKEN_PATH, SCOPES)
    except Exception:
        return None


def google_status() -> dict:
    creds = get_credentials()
    return {
        "oauth_configured": bool(os.getenv("GOOGLE_CLIENT_ID") and os.getenv("GOOGLE_CLIENT_SECRET")),
        "connected": bool(creds and creds.valid),
        "search_api_configured": bool(os.getenv("GOOGLE_API_KEY") and os.getenv("GOOGLE_CSE_ID")),
    }


def list_drive_files(limit: int = 15) -> list[dict]:
    creds = get_credentials()
    if not creds:
        raise ValueError("Google аккаунт не подключён. Перейдите на /auth/google/login")
    service = build("drive", "v3", credentials=creds)
    res = service.files().list(pageSize=limit, fields="files(id, name, mimeType, webViewLink)").execute()
    return res.get("files", [])


def google_custom_search(query: str, num: int = 6) -> list[dict]:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    cse_id = os.getenv("GOOGLE_CSE_ID", "").strip()
    if not api_key or not cse_id:
        return []
    r = httpx.get(
        "https://www.googleapis.com/customsearch/v1",
        params={"key": api_key, "cx": cse_id, "q": query, "num": min(num, 10)},
        timeout=15,
    )
    r.raise_for_status()
    items = r.json().get("items") or []
    return [
        {
            "title": it.get("title", ""),
            "url": it.get("link", ""),
            "snippet": it.get("snippet", ""),
        }
        for it in items
    ]
