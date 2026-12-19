from __future__ import annotations
"""
Public / Platform API AYVIA — пользователи, STT, TTS, brain, голоса.
Префикс: /v1
"""
import base64
from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from platform import db as pdb
from platform.brain import think
from platform.stt_engine import available as stt_ok, transcribe_bytes
from platform.tts_engine import list_local_voices, synthesize

router = APIRouter(prefix="/v1", tags=["platform"])


class RegisterIn(BaseModel):
    email: str
    password: str = Field(min_length=6)
    display_name: str = ""


class LoginIn(BaseModel):
    email: str
    password: str


class ChatIn(BaseModel):
    messages: list[dict]
    bot_id: str | None = None
    kind: str = "chat"


class TtsIn(BaseModel):
    text: str
    voice: str | None = None
    style: str | None = None


class MemoryIn(BaseModel):
    key: str
    value: str
    bot_id: str | None = None


def _user(authorization: str | None):
    if not authorization:
        raise HTTPException(401, "Нужен Authorization: Bearer ayv_...")
    token = authorization.replace("Bearer", "").strip()
    u = pdb.user_by_api_key(token)
    if not u:
        raise HTTPException(401, "неверный API key")
    return u


@router.post("/auth/register")
def register(body: RegisterIn):
    try:
        u = pdb.create_user(body.email, body.password, body.display_name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    key = pdb.create_api_key(u["id"], "default")
    return {"user": u, "api_key": key}


@router.post("/auth/login")
def login(body: LoginIn):
    u = pdb.auth_user(body.email, body.password)
    if not u:
        raise HTTPException(401, "неверный логин или пароль")
    key = pdb.create_api_key(u["id"], "login")
    return {"user": u, "api_key": key}


@router.get("/voices")
def voices():
    return {"voices": list_local_voices(), "stt": stt_ok()}


@router.post("/tts")
def tts(body: TtsIn, authorization: str | None = Header(default=None)):
    _user(authorization)
    try:
        return synthesize(body.text, voice=body.voice, style=body.style)
    except Exception as e:
        raise HTTPException(502, f"TTS: {e}")


@router.post("/stt")
async def stt(file: UploadFile = File(...), authorization: str | None = Header(default=None)):
    _user(authorization)
    if not stt_ok():
        raise HTTPException(503, "faster-whisper не установлен: pip install faster-whisper")
    data = await file.read()
    suffix = ".webm" if (file.filename or "").endswith(".webm") else ".wav"
    try:
        return transcribe_bytes(data, suffix=suffix)
    except Exception as e:
        raise HTTPException(502, f"STT: {e}")


@router.post("/chat")
def chat(body: ChatIn, authorization: str | None = Header(default=None)):
    u = _user(authorization)
    try:
        answer = think(body.messages, user_id=u["id"], bot_id=body.bot_id, kind=body.kind)
    except Exception as e:
        raise HTTPException(502, f"brain: {e}")
    return {"answer": answer, "user_id": u["id"]}


@router.post("/memory")
def memory_set(body: MemoryIn, authorization: str | None = Header(default=None)):
    u = _user(authorization)
    pdb.save_fact(u["id"], body.bot_id, body.key, body.value)
    return {"ok": True}


@router.get("/memory")
def memory_get(bot_id: str | None = None, authorization: str | None = Header(default=None)):
    u = _user(authorization)
    return {"facts": pdb.list_facts(u["id"], bot_id)}


@router.get("/health")
def health():
    return {
        "service": "AYVIA Platform API",
        "stt": stt_ok(),
        "tts_voices": list_local_voices(),
        "db": str(pdb._DB),
    }
