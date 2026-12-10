"""
Ayvia Voice — бесплатная озвучка ответов (TTS).

Основной движок — Piper: офлайн, быстрый даже без видеокарты, естественные
русские голоса. Модели лежат в data/voices/ (ставятся скриптом setup_voice.sh).
Если Piper не установлен или не сработал — откат на gTTS (Google, без ключа),
чтобы голос работал всегда.
"""
from __future__ import annotations
import base64
import io
import os
import re
import subprocess
import tempfile
from shutil import which

_DIR = os.path.dirname(os.path.abspath(__file__))
VOICES_DIR = os.path.join(_DIR, "data", "voices")

# доступные голоса Piper: ключ -> имя файла модели (.onnx) в data/voices/
PIPER_VOICES = {
    "irina":  "ru_RU-irina-medium.onnx",    # женский
    "denis":  "ru_RU-denis-medium.onnx",    # мужской
    "dmitri": "ru_RU-dmitri-medium.onnx",   # мужской
    "ruslan": "ru_RU-ruslan-medium.onnx",   # мужской
}


def _lang_of(text: str) -> str:
    cyr = len(re.findall(r"[а-яёА-ЯЁ]", text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    return "en" if lat > cyr else "ru"


def available_voices() -> list[str]:
    return [v for v, f in PIPER_VOICES.items() if os.path.exists(os.path.join(VOICES_DIR, f))]


def piper_ready(voice: str) -> bool:
    f = PIPER_VOICES.get(voice)
    if not f or not os.path.exists(os.path.join(VOICES_DIR, f)):
        return False
    return which("piper") is not None


def _tts_piper(text: str, voice: str) -> dict:
    model = os.path.join(VOICES_DIR, PIPER_VOICES[voice])
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run(["piper", "-m", model, "-f", out], input=text.encode("utf-8"),
                       check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(out, "rb") as f:
            data = f.read()
        return {"audio_b64": base64.b64encode(data).decode(), "mime": "audio/wav", "engine": "piper"}
    finally:
        try:
            os.remove(out)
        except Exception:
            pass


def _tts_gtts(text: str, lang: str | None) -> dict:
    from gtts import gTTS
    buf = io.BytesIO()
    gTTS(text=text, lang=lang or _lang_of(text)).write_to_fp(buf)
    return {"audio_b64": base64.b64encode(buf.getvalue()).decode(), "mime": "audio/mpeg", "engine": "gtts"}


def tts(text: str, lang: str | None = None, voice: str | None = None) -> dict:
    t = (text or "").strip()
    if not t:
        raise ValueError("пустой текст")
    t = t[:1200]
    v = voice or "irina"
    if piper_ready(v):
        try:
            return _tts_piper(t, v)
        except Exception:
            pass  # откат на gTTS
    return _tts_gtts(t, lang)
