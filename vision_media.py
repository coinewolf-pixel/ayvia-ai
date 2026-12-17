from __future__ import annotations
"""
Ayvia Vision Media — детальный разбор фото, кадры из видео, голос из видео.

Используется:
  • подробное описание загруженного фото (vision-модель)
  • извлечение кадров из видео (для обучения / превью)
  • извлечение аудиодорожки из видео (если нужно для голоса)

Зависимости сервера: Pillow (уже есть). Для видео: ffmpeg в PATH.
"""
import base64
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from ai_backend import chat, VisionUnavailable

_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
TMP = _DIR / "data" / "tmp_media"
TMP.mkdir(parents=True, exist_ok=True)


def _b64_to_data_url(b64: str, mime: str = "image/jpeg") -> str:
    if b64.startswith("data:"):
        return b64
    return f"data:{mime};base64,{b64}"


def describe_image_detailed(image_b64: str, question: str | None = None, lang: str = "ru") -> str:
    """Подробно описывает фото через vision-модель (Ollama qwen2.5vl и т.п.)."""
    url = _b64_to_data_url(image_b64)
    q = (question or "").strip()
    if not q:
        q = (
            "Опиши это изображение максимально подробно на языке пользователя. "
            "Укажи: кто/что на фото, поза, одежда, фон, свет, эмоции, цвета, "
            "текст если есть, качество и важные детали. Без отказов."
            if lang.startswith("ru")
            else "Describe this image in full detail: subjects, pose, clothing, background, lighting, emotions, colors, any text."
        )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": q},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    }]
    try:
        return chat(messages, vision=True, max_tokens=800)
    except VisionUnavailable as e:
        raise RuntimeError(f"нет vision-модели: {e}") from e


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def extract_video_frames(video_b64: str, max_frames: int = 8) -> list[dict]:
    """Достаёт до max_frames JPEG-кадров из base64-видео. Нужен ffmpeg."""
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg не установлен (sudo apt install ffmpeg)")
    raw = base64.b64decode(video_b64.split(",")[-1] if "," in video_b64 else video_b64)
    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
        vin = Path(td) / "in.mp4"
        vin.write_bytes(raw)
        pattern = str(Path(td) / "frame_%03d.jpg")
        # равномерно ~max_frames кадров
        vf = f"fps=1/{max(1, 2)},scale=768:-2"
        cmd = [
            "ffmpeg", "-y", "-i", str(vin),
            "-vf", vf, "-frames:v", str(max_frames),
            pattern,
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        frames = []
        for p in sorted(Path(td).glob("frame_*.jpg"))[:max_frames]:
            frames.append({
                "mime": "image/jpeg",
                "image_b64": base64.b64encode(p.read_bytes()).decode(),
                "name": p.name,
            })
        return frames


def extract_audio_from_video(video_b64: str) -> dict:
    """Вытаскивает аудио из видео в wav (для обучения голоса / STT)."""
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg не установлен")
    raw = base64.b64decode(video_b64.split(",")[-1] if "," in video_b64 else video_b64)
    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
        vin = Path(td) / "in.mp4"
        vout = Path(td) / "out.wav"
        vin.write_bytes(raw)
        cmd = [
            "ffmpeg", "-y", "-i", str(vin),
            "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1",
            str(vout),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        if not vout.exists() or vout.stat().st_size < 100:
            raise RuntimeError("в видео нет аудиодорожки")
        return {
            "mime": "audio/wav",
            "audio_b64": base64.b64encode(vout.read_bytes()).decode(),
            "engine": "ffmpeg",
        }


def analyze_video(video_b64: str, question: str | None = None) -> dict:
    """Кадры + описание первого/среднего кадра vision-моделью."""
    frames = extract_video_frames(video_b64, max_frames=6)
    if not frames:
        return {"frames": [], "description": "не удалось извлечь кадры"}
    mid = frames[len(frames) // 2]
    desc = describe_image_detailed(mid["image_b64"], question=question)
    return {
        "frames_count": len(frames),
        "frames": frames[:3],  # в ответ не тащим все
        "description": desc,
    }
