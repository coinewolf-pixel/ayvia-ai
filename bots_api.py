from __future__ import annotations
"""API мультиботов. Локально, без LiveKit."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import bots_manager as bm

router = APIRouter(prefix="/bots", tags=["bots"])


class CreateBotIn(BaseModel):
    account_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=80)
    gender: str = "female"
    style: str | None = None
    voice: str | None = None
    bot_id: str | None = None
    uncensored: bool = True


class UpdateBotIn(BaseModel):
    account_id: str
    name: str | None = None
    gender: str | None = None
    style: str | None = None
    voice: str | None = None
    uncensored: bool | None = None


class MemoryIn(BaseModel):
    account_id: str
    key: str
    value: str


class BotChatIn(BaseModel):
    account_id: str
    messages: list[dict]


@router.get("/{account_id}")
def list_bots(account_id: str):
    return {"account_id": account_id, "bots": bm.list_bots(account_id)}


@router.post("")
def create_bot(body: CreateBotIn):
    meta = bm.create_bot(
        account_id=body.account_id,
        name=body.name,
        gender=body.gender,
        style=body.style,
        voice=body.voice,
        bot_id=body.bot_id,
        uncensored=body.uncensored,
    )
    return {"ok": True, "bot": meta}


@router.get("/{account_id}/{bot_id}")
def get_bot(account_id: str, bot_id: str):
    try:
        return bm.get_bot(account_id, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")


@router.patch("/{account_id}/{bot_id}")
def update_bot(account_id: str, bot_id: str, body: UpdateBotIn):
    try:
        return {
            "ok": True,
            "bot": bm.update_bot(
                account_id,
                bot_id,
                name=body.name,
                gender=body.gender,
                style=body.style,
                voice=body.voice,
                uncensored=body.uncensored,
            ),
        }
    except KeyError:
        raise HTTPException(404, "бот не найден")


@router.delete("/{account_id}/{bot_id}")
def delete_bot(account_id: str, bot_id: str):
    ok = bm.delete_bot(account_id, bot_id)
    if not ok:
        raise HTTPException(404, "бот не найден")
    return {"ok": True}


@router.post("/{account_id}/{bot_id}/memory")
def add_memory(account_id: str, bot_id: str, body: MemoryIn):
    try:
        bm.get_bot(account_id, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    bm.remember(account_id, bot_id, body.key, body.value)
    return {"ok": True}


@router.get("/{account_id}/{bot_id}/memory")
def get_memory(account_id: str, bot_id: str):
    try:
        bm.get_bot(account_id, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    return {"memory": bm.recall(account_id, bot_id)}


@router.post("/{account_id}/{bot_id}/chat")
def bot_chat(account_id: str, bot_id: str, body: BotChatIn):
    try:
        answer = bm.chat_as_bot(account_id, bot_id, body.messages)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    except Exception as e:
        raise HTTPException(502, f"ошибка модели: {e}")
    # локальный TTS опционально не вызываем здесь — клиент бьёт /tts
    try:
        meta = bm.get_bot(account_id, bot_id)
        voice = meta.get("voice") or "irina"
    except Exception:
        voice = "irina"
    return {"type": "chat", "answer": answer, "bot_id": bot_id, "voice": voice}
