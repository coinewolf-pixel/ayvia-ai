"""
Ayvia Voice — озвучка (TTS), приоритет ЛОКАЛЬНО:
  1) OhanTTS (если свой сервер на OHANTTS_URL)
  2) Piper offline (человеческий голос на CPU)
  3) gTTS — только запас, если Piper не установлен
"""
from __future__ import annotations
import base64
import io
import os
import re
import subprocess
import tempfile
from pathlib import Path
from shutil import which
import httpx

_DIR = Path(__file__).resolve().parent
VOICES_DIR = _DIR / "data" / "voices"
BIN_DIR = _DIR / "data" / "bin"

OHANTTS_URL = os.getenv("OHANTTS_URL", "").rstrip("/")  # пусто = не трогаем внешнее
OHANTTS_REF_WAV = os.getenv("OHANTTS_REF_WAV", str(VOICES_DIR / "reference.wav"))
OHANTTS_REF_TEXT = os.getenv("OHANTTS_REF_TEXT", "")

PIPER_VOICES = {
    "gor": "hy_AM-gor-medium.onnx",
    "irina": "ru_RU-irina-medium.onnx",
    "denis": "ru_RU-denis-medium.onnx",
    "dmitri": "ru_RU-dmitri-medium.onnx",
    "ruslan": "ru_RU-ruslan-medium.onnx",
    "amy": "en_US-amy-medium.onnx",
    "lessac": "en_US-lessac-medium.onnx",
}

# стиль → голос по умолчанию
STYLE_VOICES = {
    "normal": "irina",
    "soft": "irina",
    "warm": "irina",
    "sexy": "irina",  # ближайший женский; rate на клиенте
    "serious": "denis",
    "cynical": "ruslan",
    "deep": "ruslan",
    "male": "denis",
    "female": "irina",
}


def _piper_bin() -> str | None:
    env = (os.getenv("AYVIA_PIPER_BIN") or "").strip()
    candidates = [
        env,
        str(BIN_DIR / "piper" / "piper"),
        str(BIN_DIR / "piper_cmd"),
        str(BIN_DIR / "piper_bin"),
        which("piper") or "",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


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


def available_voices() -> list[str]:
    ready = []
    for v, f in PIPER_VOICES.items():
        if (VOICES_DIR / f).is_file():
            ready.append(v)
    return ready


def piper_ready(voice: str) -> bool:
    f = PIPER_VOICES.get(voice)
    if not f or not (VOICES_DIR / f).is_file():
        return False
    return _piper_bin() is not None


def resolve_voice(voice: str | None, text: str) -> str:
    """voice может быть id (irina) или style (serious/sexy/cynical)."""
    v = (voice or "").strip().lower()
    if v in STYLE_VOICES:
        v = STYLE_VOICES[v]
    if v in PIPER_VOICES and piper_ready(v):
        return v
    detected = _lang_of(text)
    if detected == "hy" and piper_ready("gor"):
        return "gor"
    if detected == "en" and piper_ready("amy"):
        return "amy"
    for cand in ("irina", "denis", "ruslan", "amy", "gor"):
        if piper_ready(cand):
            return cand
    return v or "irina"


def _tts_piper(text: str, voice: str) -> dict:
    model = str(VOICES_DIR / PIPER_VOICES[voice])
    bin_path = _piper_bin()
    if not bin_path:
        raise RuntimeError("piper binary not found")
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        # LD_LIBRARY_PATH для bundled libs рядом с piper
        env = os.environ.copy()
        libdir = str(Path(bin_path).resolve().parent)
        env["LD_LIBRARY_PATH"] = libdir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        subprocess.run(
            [bin_path, "-m", model, "-f", out],
            input=text.encode("utf-8"),
            check=True,
            timeout=120,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        with open(out, "rb") as f:
            data = f.read()
        return {
            "audio_b64": base64.b64encode(data).decode(),
            "mime": "audio/wav",
            "engine": "piper",
            "voice": voice,
            "local": True,
        }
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
    return {
        "audio_b64": base64.b64encode(buf.getvalue()).decode(),
        "mime": "audio/mpeg",
        "engine": "gtts",
        "local": False,
    }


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
        "local": True,
    }


def tts(text: str, lang: str | None = None, voice: str | None = None) -> dict:
    t = (text or "").strip()
    if not t:
        raise ValueError("пустой текст")
    t = t[:1200]
    detected = _lang_of(t)

    if OHANTTS_URL:
        try:
            return _tts_ohantts(t[:280])
        except Exception:
            pass

    v = resolve_voice(voice, t)
    if detected == "hy":
        t = _prep_armenian(t)
        if piper_ready("gor"):
            v = "gor"

    if piper_ready(v):
        try:
            return _tts_piper(t, v)
        except Exception:
            pass

    # запас — только если нет piper
    return _tts_gtts(t, detected)
