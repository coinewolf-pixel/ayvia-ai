from __future__ import annotations
"""Каталог голосов Piper + стили."""
import json
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_CATALOG = _DIR / "data" / "voices" / "catalog.json"

# fallback если install_piper ещё не гоняли
_FALLBACK = [
    {"id": "irina", "lang": "ru", "gender": "female", "style": "normal", "label": "Ирина — тёплый женский", "installed": False},
    {"id": "denis", "lang": "ru", "gender": "male", "style": "serious", "label": "Денис — серьёзный", "installed": False},
    {"id": "dmitri", "lang": "ru", "gender": "male", "style": "serious", "label": "Дмитрий — серьёзный", "installed": False},
    {"id": "ruslan", "lang": "ru", "gender": "male", "style": "cynical", "label": "Руслан — низкий/жёстче", "installed": False},
    {"id": "amy", "lang": "en", "gender": "female", "style": "normal", "label": "Amy EN", "installed": False},
    {"id": "gor", "lang": "hy", "gender": "male", "style": "normal", "label": "Gor HY", "installed": False},
]


def list_voices() -> list[dict]:
    if _CATALOG.exists():
        try:
            data = json.loads(_CATALOG.read_text(encoding="utf-8"))
            return list(data.get("voices") or _FALLBACK)
        except Exception:
            pass
    return list(_FALLBACK)


def pick_by_style(style: str, lang: str = "ru") -> str:
    style = (style or "normal").lower()
    lang = (lang or "ru").lower()
    voices = list_voices()
    # сначала style+lang+installed
    for v in voices:
        if v.get("style") == style and v.get("lang") == lang and v.get("installed"):
            return v["id"]
    for v in voices:
        if v.get("style") == style and v.get("installed"):
            return v["id"]
    for v in voices:
        if v.get("lang") == lang and v.get("installed"):
            return v["id"]
    return "irina"
