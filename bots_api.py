from __future__ import annotations
"""API мультиботов. Каждый запрос скоупится authenticated user_id."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import bots_manager as bm
from auth_api import current_user, scoped_user_id

router = APIRouter(prefix="/bots", tags=["bots"])
api_router = APIRouter(tags=["bots"])


class CreateBotIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    name: str = Field(..., min_length=1, max_length=80)
    gender: str = "female"
    style: str | None = None
    voice: str | None = None
    bot_id: str | None = None
    uncensored: bool = True
    system_prompt: str | None = None
    appearance_prompt: str | None = None
    photo_seed: int | None = None
    auto_generate_avatar: bool = False


class UpdateBotIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    name: str | None = None
    gender: str | None = None
    style: str | None = None
    voice: str | None = None
    uncensored: bool | None = None
    system_prompt: str | None = None
    appearance_prompt: str | None = None
    photo_seed: int | None = None


class GenerateAvatarIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None


class MemoryIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    key: str
    value: str


class BotChatIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    messages: list[dict]


class AvatarIn(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    image_b64: str


def _uid(user: dict, *claimed: str | None) -> str:
    for c in claimed:
        scoped_user_id(user, c)
    return user["id"]


@router.get("")
def list_my_bots(user: dict = Depends(current_user)):
    return {"user_id": user["id"], "account_id": user["id"], "bots": bm.list_bots(user["id"])}


@router.get("/{account_id}")
def list_bots(account_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    return {"user_id": uid, "account_id": uid, "bots": bm.list_bots(uid)}


@router.post("")
def create_bot(body: CreateBotIn, user: dict = Depends(current_user)):
    uid = _uid(user, body.account_id, body.user_id)
    meta = bm.create_bot(
        account_id=uid,
        name=body.name,
        gender=body.gender,
        style=body.style,
        voice=body.voice,
        bot_id=body.bot_id,
        uncensored=body.uncensored,
        system_prompt=body.system_prompt,
        appearance_prompt=body.appearance_prompt,
        photo_seed=body.photo_seed,
    )
    out = {"ok": True, "bot": meta}
    if body.auto_generate_avatar:
        try:
            task = bm.enqueue_avatar_generation(uid, meta["bot_id"])
            out["avatar_task"] = task
            out["task_id"] = task.get("id")
        except Exception as e:
            out["avatar_error"] = str(e)
    return out


@router.get("/{account_id}/{bot_id}")
def get_bot(account_id: str, bot_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        return bm.get_bot(uid, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")


@router.patch("/{account_id}/{bot_id}")
def update_bot(account_id: str, bot_id: str, body: UpdateBotIn, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    try:
        return {
            "ok": True,
            "bot": bm.update_bot(
                uid,
                bot_id,
                name=body.name,
                gender=body.gender,
                style=body.style,
                voice=body.voice,
                uncensored=body.uncensored,
                system_prompt=body.system_prompt,
                appearance_prompt=body.appearance_prompt,
                photo_seed=body.photo_seed,
            ),
        }
    except KeyError:
        raise HTTPException(404, "бот не найден")


def _generate_avatar(uid: str, bot_id: str, session_id: str | None = None) -> dict:
    try:
        bm.get_bot(uid, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    try:
        task = bm.enqueue_avatar_generation(uid, bot_id, session_id=session_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"не удалось поставить генерацию фото бота: {e}")
    return {
        "ok": True,
        "task": task,
        "task_id": task.get("id"),
        "bot_id": bot_id,
        "user_id": uid,
        "type": "task",
    }


@router.post("/{account_id}/{bot_id}/generate-avatar")
def generate_avatar(account_id: str, bot_id: str, body: GenerateAvatarIn | None = None, user: dict = Depends(current_user)):
    body = body or GenerateAvatarIn()
    uid = _uid(user, account_id, body.account_id, body.user_id)
    return _generate_avatar(uid, bot_id, session_id=body.session_id)


@api_router.post("/api/bots/{bot_id}/generate-avatar")
def generate_avatar_api(bot_id: str, body: GenerateAvatarIn | None = None, user: dict = Depends(current_user)):
    body = body or GenerateAvatarIn()
    uid = _uid(user, body.account_id, body.user_id)
    return _generate_avatar(uid, bot_id, session_id=body.session_id)


@router.post("/{account_id}/{bot_id}/avatar")
def upload_avatar(account_id: str, bot_id: str, body: AvatarIn, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    try:
        return bm.set_avatar(uid, bot_id, body.image_b64)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/{account_id}/{bot_id}/avatar")
def get_avatar(account_id: str, bot_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        av = bm.get_avatar(uid, bot_id)
    except KeyError:
        raise HTTPException(404, "фото бота не найдено")
    return FileResponse(av["path"], media_type=av.get("mime") or "image/png")


@router.delete("/{account_id}/{bot_id}/avatar")
def delete_avatar(account_id: str, bot_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        bm.delete_avatar(uid, bot_id)
    except KeyError as e:
        msg = str(e)
        if "avatar" in msg:
            raise HTTPException(404, "фото бота не найдено")
        raise HTTPException(404, "бот не найден")
    return {"ok": True}


@router.delete("/{account_id}/{bot_id}")
def delete_bot(account_id: str, bot_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    ok = bm.delete_bot(uid, bot_id)
    if not ok:
        raise HTTPException(404, "бот не найден")
    return {"ok": True}


@router.post("/{account_id}/{bot_id}/memory")
def add_memory(account_id: str, bot_id: str, body: MemoryIn, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    try:
        bm.get_bot(uid, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    bm.remember(uid, bot_id, body.key, body.value)
    return {"ok": True}


@router.get("/{account_id}/{bot_id}/memory")
def get_memory(account_id: str, bot_id: str, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        bm.get_bot(uid, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    return {"memory": bm.recall(uid, bot_id)}


@router.get("/{account_id}/{bot_id}/history")
def get_history(account_id: str, bot_id: str, limit: int = 0, user: dict = Depends(current_user)):
    uid = _uid(user, account_id)
    try:
        bm.get_bot(uid, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    return {"history": bm.recent_history(uid, bot_id, limit=limit)}


def _last_bot_user_text(messages: list[dict]) -> str:
    from reply_guard import last_user_text
    return last_user_text(messages)


@router.post("/{account_id}/{bot_id}/chat")
def bot_chat(account_id: str, bot_id: str, body: BotChatIn, user: dict = Depends(current_user)):
    uid = _uid(user, account_id, body.account_id, body.user_id)
    text = _last_bot_user_text(body.messages)
    try:
        bm.get_bot(uid, bot_id)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    from intent import wants_photo_request, wants_screen_agent, wants_web_search
    from router import classify, extract_url

    from server import _bot_wants_photo, _bot_fake_plan_needs_photo, _bot_photo_payload
    photo_ask = _bot_wants_photo(uid, bot_id, text, body.messages, None)
    if photo_ask:
        import bg_tasks

        try:
            bm.maybe_absorb_appearance(uid, bot_id, text)
        except Exception:
            pass
        try:
            payload = _bot_photo_payload(uid, bot_id, text, None)
            task = bg_tasks.enqueue_photo(uid, "image", payload, bot_id=bot_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"не удалось поставить задачу: {e}")
        try:
            bm.append_history(uid, bot_id, "user", text)
        except Exception:
            pass
        try:
            meta = bm.get_bot(uid, bot_id)
            voice = meta.get("voice") or "irina"
        except Exception:
            voice = "irina"
        return {
            "ok": True,
            "type": "task",
            "task": task,
            "task_id": task.get("id"),
            "bot_id": bot_id,
            "voice": voice,
            "user_id": uid,
        }

    if text and (wants_screen_agent(text) or wants_web_search(text) or extract_url(text)):
        from autonomous_agent import start_for_user

        started = start_for_user(uid, text)
        if started.get("ok"):
            answer = "Запускаю Экран ИИ и выполняю задачу в браузере: " + text
        else:
            answer = started.get("error") or "Не удалось запустить Экран ИИ."
        try:
            bm.append_history(uid, bot_id, "user", text)
            bm.append_history(uid, bot_id, "assistant", answer)
        except Exception:
            pass
        try:
            meta = bm.get_bot(uid, bot_id)
            voice = meta.get("voice") or "irina"
        except Exception:
            voice = "irina"
        return {
            "type": "chat",
            "answer": answer,
            "bot_id": bot_id,
            "voice": voice,
            "user_id": uid,
            "screen_agent": bool(started.get("ok")),
            "screen_goal": text,
            "screen_started": started,
        }
    from reply_guard import VISION_FAIL_RU, messages_have_image, prepare_image_messages

    chat_messages = prepare_image_messages(body.messages)
    has_img = messages_have_image(chat_messages)
    try:
        answer = bm.chat_as_bot(uid, bot_id, chat_messages)
    except KeyError:
        raise HTTPException(404, "бот не найден")
    except Exception as e:
        if has_img:
            answer = VISION_FAIL_RU
        else:
            raise HTTPException(502, f"ошибка модели: {e}")
    if _bot_fake_plan_needs_photo(uid, bot_id, text, answer, body.messages, None):
        import bg_tasks
        try:
            payload = _bot_photo_payload(uid, bot_id, text, None)
            task = bg_tasks.enqueue_photo(uid, "image", payload, bot_id=bot_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"не удалось поставить задачу: {e}")
        try:
            bm.append_history(uid, bot_id, "user", text)
        except Exception:
            pass
        try:
            meta = bm.get_bot(uid, bot_id)
            voice = meta.get("voice") or "irina"
        except Exception:
            voice = "irina"
        return {
            "ok": True,
            "type": "task",
            "task": task,
            "task_id": task.get("id"),
            "bot_id": bot_id,
            "voice": voice,
            "user_id": uid,
        }
    from server import _scrub_fake_media_plan
    answer = _scrub_fake_media_plan(answer)
    try:
        meta = bm.get_bot(uid, bot_id)
        voice = meta.get("voice") or "irina"
    except Exception:
        voice = "irina"
    return {"type": "chat", "answer": answer, "bot_id": bot_id, "voice": voice, "user_id": uid}
