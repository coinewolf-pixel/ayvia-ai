from __future__ import annotations
from voice import tts as piper_tts, available_voices, resolve_voice


def synthesize(text: str, voice: str | None = None, style: str | None = None) -> dict:
    return piper_tts(text, voice=style or voice)


def list_local_voices() -> list[str]:
    return available_voices()


def pick_voice(style: str, text: str = "") -> str:
    return resolve_voice(style, text)
