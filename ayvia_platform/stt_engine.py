from __future__ import annotations
import os
import tempfile
from pathlib import Path

_model = None
_model_name = os.getenv("AYVIA_WHISPER_MODEL", "base")


def _get_model():
    global _model
    if _model is not None:
        return _model
    from faster_whisper import WhisperModel
    device = "cuda" if os.getenv("AYVIA_STT_DEVICE", "cpu") == "cuda" else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    _model = WhisperModel(_model_name, device=device, compute_type=compute)
    return _model


def transcribe_file(path: str, language: str | None = None) -> dict:
    model = _get_model()
    segments, info = model.transcribe(path, language=language, beam_size=1)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    return {
        "text": text,
        "language": getattr(info, "language", language),
        "engine": "faster-whisper",
        "model": _model_name,
        "local": True,
    }


def transcribe_bytes(data: bytes, suffix: str = ".wav", language: str | None = None) -> dict:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        Path(path).write_bytes(data)
        return transcribe_file(path, language=language)
    finally:
        try:
            os.remove(path)
        except Exception:
            pass


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False
