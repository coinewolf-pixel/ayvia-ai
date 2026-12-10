"""
Ayvia Voice — бесплатная озвучка ответов (TTS) с автоопределением языка (ARM / RUS / ENG).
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

PIPER_VOICES = {
    "gor":    "hy_AM-gor-medium.onnx",    # армянский (мужской)
    "irina":  "ru_RU-irina-medium.onnx",    # русский (женский)
    "denis":  "ru_RU-denis-medium.onnx",    # русский (мужской)
    "dmitri": "ru_RU-dmitri-medium.onnx",   # русский (мужской)
    "ruslan": "ru_RU-ruslan-medium.onnx",   # русский (мужской)
    "amy":    "en_US-amy-medium.onnx",      # английский (женский)
}


def _lang_of(text: str) -> str:
    arm = len(re.findall(r"[\u0531-\u058F]", text))
    cyr = len(re.findall(r"[а-яёА-ЯЁ]", text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    if arm > 0 and arm >= max(cyr, lat) * 0.25:
        return "hy"
    if cyr >= lat:
        return "ru"
    return "en"


def _prep_armenian(text: str) -> str:
    # Заменяем латинскую точку в конце предложений на армянский верцакет (։) для живой интонации
    return re.sub(r"\.(?=\s|$)", "։", text)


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
        return {"audio_b64": base64.b64encode(data).decode(), "mime": "audio/wav", "engine": "piper", "voice": voice}
    finally:
        try:
            os.remove(out)
        except Exception:
            pass


def _tts_gtts(text: str, lang: str) -> dict:
    from gtts import gTTS
    buf = io.BytesIO()
    detected = "ru" if lang == "hy" else lang
    gTTS(text=text, lang=detected).write_to_fp(buf)
    return {"audio_b64": base64.b64encode(buf.getvalue()).decode(), "mime": "audio/mpeg", "engine": "gtts"}


def tts(text: str, lang: str | None = None, voice: str | None = None) -> dict:
    t = (text or "").strip()
    if not t:
        raise ValueError("пустой текст")
    t = t[:1200]
    detected = _lang_of(t)

    # Автоматический выбор голоса под язык текста (ARM / RUS / ENG)
    if detected == "hy":
        v = "gor"
        t = _prep_armenian(t)
    elif detected == "en":
        v = "amy"
    else:
        v = voice if (voice and voice not in ("gor", "amy")) else "irina"

    if piper_ready(v):
        try:
            return _tts_piper(t, v)
        except Exception:
            pass
    return _tts_gtts(t, detected)
