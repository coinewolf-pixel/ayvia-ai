"""
Ayvia Voice — озвучка ответов (TTS):
  1) OhanTTS (Metric-AI/OhanTTS-v0.1) — живая армянская/мультиязычная речь + клонирование голоса (если запущен SGLang-Omni);
  2) Piper TTS (офлайн на CPU) — автопереключение ARM (gor) / RUS (irina) / ENG (amy);
  3) gTTS — облачный резерв.
"""
from __future__ import annotations
import base64
import io
import os
import re
import subprocess
import tempfile
from shutil import which
import httpx

_DIR = os.path.dirname(os.path.abspath(__file__))
VOICES_DIR = os.path.join(_DIR, "data", "voices")

OHANTTS_URL = os.getenv("OHANTTS_URL", "http://127.0.0.1:8000").rstrip("/")
OHANTTS_REF_WAV = os.getenv("OHANTTS_REF_WAV", os.path.join(VOICES_DIR, "reference.wav"))
OHANTTS_REF_TEXT = os.getenv("OHANTTS_REF_TEXT", "")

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
    return re.sub(r"\.(?=\s|$)", "։", text)


def _split_chunks(text: str, max_len: int = 280) -> list[str]:
    """OhanTTS генерирует до ~20 сек за запрос, поэтому длинный текст режем по предложениям."""
    parts = re.split(r"(?<=[.!?։])\s+", text)
    chunks, cur = [], ""
    for p in parts:
        if len(cur) + len(p) + 1 <= max_len:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p[:max_len]
    if cur:
        chunks.append(cur)
    return chunks or [text[:max_len]]


def _tts_ohantts(text: str) -> dict:
    payload: dict = {"input": text, "response_format": "wav"}
    if os.path.exists(OHANTTS_REF_WAV) and OHANTTS_REF_TEXT.strip():
        with open(OHANTTS_REF_WAV, "rb") as f:
            ref_b64 = base64.b64encode(f.read()).decode("ascii")
        payload["references"] = [{
            "data": ref_b64,
            "media_type": "audio/wav",
            "text": OHANTTS_REF_TEXT.strip(),
        }]
    r = httpx.post(f"{OHANTTS_URL}/v1/audio/speech", json=payload, timeout=45)
    r.raise_for_status()
    return {
        "audio_b64": base64.b64encode(r.content).decode(),
        "mime": "audio/wav",
        "engine": "ohantts",
        "voice": "ohan-v0.1",
    }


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

    # 1. Пробуем OhanTTS (если запущен на порту 8000 или указан OHANTTS_URL)
    if OHANTTS_URL:
        try:
            short_t = _split_chunks(t, 280)[0]
            return _tts_ohantts(short_t)
        except Exception:
            pass  # если OhanTTS не запущен — тихо переходим на Piper

    # 2. Автоматический выбор голоса Piper под язык (ARM / RUS / ENG)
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
