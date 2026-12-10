"""
Ayvia Voice — бесплатная озвучка ответов (TTS) без ключей.

Используем gTTS (голос Google Translate) — бесплатно, без API-ключа,
хорошо звучит по-русски. Возвращаем mp3 в base64, браузер проигрывает.
Если потом захотим полностью офлайн — заменим на Piper.
"""
from __future__ import annotations
import base64
import io
import re


def _lang_of(text: str) -> str:
    # если кириллицы почти нет — считаем английским
    cyr = len(re.findall(r"[а-яёА-ЯЁ]", text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    return "en" if lat > cyr else "ru"


def tts(text: str, lang: str | None = None) -> dict:
    from gtts import gTTS  # ленивый импорт, чтобы сервер стартовал даже без пакета
    t = (text or "").strip()
    if not t:
        raise ValueError("пустой текст")
    t = t[:1200]  # ограничиваем длину — иначе синтез долгий
    buf = io.BytesIO()
    gTTS(text=t, lang=lang or _lang_of(t)).write_to_fp(buf)
    return {"audio_b64": base64.b64encode(buf.getvalue()).decode(), "mime": "audio/mpeg"}
