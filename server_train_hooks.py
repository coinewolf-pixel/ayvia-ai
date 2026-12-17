from __future__ import annotations
"""
Тонкие хуки обучения/vision-media для server.py (2–3 строки подключения).

В server.py добавьте:
  from dataset_trainer import router as train_router
  app.include_router(train_router)
  from server_train_hooks import router as vision_router
  app.include_router(vision_router)
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(tags=["vision-media"])


class DescribeIn(BaseModel):
    image: str  # data-url или pure base64
    question: str | None = None


class VideoIn(BaseModel):
    video: str  # base64
    question: str | None = None
    extract_audio: bool = False


@router.post("/vision/describe")
def vision_describe(body: DescribeIn):
    try:
        from vision_media import describe_image_detailed
        answer = describe_image_detailed(body.image, body.question)
        return {"ok": True, "answer": answer}
    except Exception as e:
        raise HTTPException(502, f"зрение недоступно: {e}")


@router.post("/vision/video")
def vision_video(body: VideoIn):
    try:
        from vision_media import analyze_video, extract_audio_from_video
        out = analyze_video(body.video, body.question)
        if body.extract_audio:
            try:
                out["audio"] = extract_audio_from_video(body.video)
            except Exception as ae:
                out["audio_error"] = str(ae)
        return {"ok": True, **out}
    except Exception as e:
        raise HTTPException(502, f"разбор видео: {e}")
