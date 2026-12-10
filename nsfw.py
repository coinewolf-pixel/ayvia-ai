from __future__ import annotations
"""
Ayvia NSFW module — отдельный модуль для редактирования и генерации.
Подключается опционально. Не влияет на основной чат, если не вызывается.
"""
import base64
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/nsfw", tags=["nsfw"])

class NsfwEditIn(BaseModel):
    image: str
    instruction: str

class NsfwGenIn(BaseModel):
    prompt: str

@router.post("/edit")
def nsfw_edit(body: NsfwEditIn):
    try:
        from comfy import edit
        b64 = body.image.split(",")[-1] if "," in body.image else body.image
        result = edit(b64, body.instruction, denoise=0.55)
        if not result or not result.get("image_b64"):
            raise HTTPException(502, "не удалось отредактировать")
        return {"type": "image", **result}
    except Exception as e:
        raise HTTPException(502, f"ошибка редактирования: {e}")

@router.post("/generate")
def nsfw_generate(body: NsfwGenIn):
    try:
        from media import generate_image
        out = generate_image(body.prompt)
        out["type"] = "image"
        return out
    except Exception as e:
        raise HTTPException(502, f"ошибка генерации: {e}")
