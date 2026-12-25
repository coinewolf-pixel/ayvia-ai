from __future__ import annotations
"""Фоновая очередь генерации и редактирования фото.

Тонкий слой над SQLite-очередью task_runner: чат ставит задачу и сразу
получает task_id, воркер вызывает generate_image / edit_image.
"""
from typing import Any

import task_runner as tr

PHOTO_KINDS = ("image", "edit", "image_edit")


def normalize_kind(kind: str) -> str:
    k = (kind or "").strip().lower()
    if k == "edit":
        return "image_edit"
    return k


def enqueue_photo(
    account_id: str,
    kind: str,
    payload: dict[str, Any],
    bot_id: str | None = None,
    session_id: str | None = None,
    chat_id: str | None = None,
) -> dict:
    k = normalize_kind(kind)
    if k not in ("image", "image_edit"):
        raise ValueError(f"неизвестный тип фото-задачи: {kind}")
    body = dict(payload or {})
    if k == "image":
        if not str(body.get("prompt") or "").strip():
            raise ValueError("нужен prompt для генерации фото")
    else:
        if not str(body.get("image") or "").strip():
            raise ValueError("нужно исходное изображение")
        instruction = body.get("instruction") or body.get("prompt") or ""
        if not str(instruction).strip():
            raise ValueError("нужна инструкция для редактирования фото")
        body["instruction"] = instruction
        body.setdefault("prompt", instruction)
        from image_prep import maybe_normalize_payload_image
        body = maybe_normalize_payload_image(body)
    sid = (session_id or chat_id or "").strip() or None
    return tr.enqueue(account_id, k, body, bot_id=bot_id, session_id=sid)


def enqueue_image(
    account_id: str,
    prompt: str,
    *,
    photo_model_id: str | None = None,
    seed: int | None = None,
    bot_id: str | None = None,
    session_id: str | None = None,
    chat_id: str | None = None,
    enhance: bool = True,
) -> dict:
    return enqueue_photo(
        account_id,
        "image",
        {
            "prompt": prompt,
            "photo_model_id": photo_model_id,
            "seed": seed,
            "enhance": enhance,
        },
        bot_id=bot_id,
        session_id=session_id,
        chat_id=chat_id,
    )


def enqueue_image_edit(
    account_id: str,
    image: str,
    instruction: str,
    *,
    photo_model_id: str | None = None,
    seed: int | None = None,
    bot_id: str | None = None,
    session_id: str | None = None,
    chat_id: str | None = None,
) -> dict:
    return enqueue_photo(
        account_id,
        "image_edit",
        {
            "image": image,
            "instruction": instruction,
            "prompt": instruction,
            "photo_model_id": photo_model_id,
            "seed": seed,
        },
        bot_id=bot_id,
        session_id=session_id,
        chat_id=chat_id,
    )


def get_task(task_id: str) -> dict | None:
    return tr.get_task(task_id)


def list_tasks(account_id: str, limit: int = 40, bot_id: str | None = None) -> list[dict]:
    return tr.list_tasks(account_id, limit=limit, bot_id=bot_id)
