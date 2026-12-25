from __future__ import annotations
"""Персистентный выбор TTS-голоса: user_id + optional bot_id."""
import re

import core_store as store
from voice import PIPER_VOICES, available_voices
from voice_catalog import list_voices

VOICE_META = {
    "irina": {"label": "Ирина", "gender": "female", "lang": "ru"},
    "denis": {"label": "Денис", "gender": "male", "lang": "ru"},
    "dmitri": {"label": "Дмитрий", "gender": "male", "lang": "ru"},
    "ruslan": {"label": "Руслан", "gender": "male", "lang": "ru"},
    "amy": {"label": "Amy", "gender": "female", "lang": "en"},
    "lessac": {"label": "Lessac", "gender": "male", "lang": "en"},
    "gor": {"label": "Gor", "gender": "male", "lang": "hy"},
}

_NAME_ALIASES = {
    "irina": "irina", "ирина": "irina", "ирину": "irina", "ирины": "irina",
    "denis": "denis", "денис": "denis", "дениса": "denis",
    "dmitri": "dmitri", "дмитрий": "dmitri", "дмитрия": "dmitri", "dmitry": "dmitri",
    "ruslan": "ruslan", "руслан": "ruslan", "руслана": "ruslan",
    "amy": "amy", "эми": "amy",
    "lessac": "lessac",
    "gor": "gor", "гор": "gor",
}

_CHANGE_RE = re.compile(
    r"("
    r"измен\w*\s+голос|смен\w*\s+голос|поменя\w*\s+голос|друг(ой|им)\s+голос|"
    r"голос\s+(друг|смен|измен|поменя)|"
    r"izmen\w*\s+golos|izmin\w*\s+gols|izmini\s+golos|smeni\s+golos|"
    r"drugoy\s+golos|drugoi\s+golos|pomenyay\s+golos|pomenyai\s+golos|"
    r"change\s+(the\s+)?voice|switch\s+(the\s+)?voice|another\s+voice"
    r")",
    re.I,
)
_MALE_RE = re.compile(
    r"(мужск\w*\s+голос|голос\s+мужск|muzhsk\w*\s+golos|mujskoy\s+golos|"
    r"muzhskoy\s+golos|male\s+voice|golos\s+muzh)",
    re.I,
)
_FEMALE_RE = re.compile(
    r"(женск\w*\s+голос|голос\s+женск|zhensk\w*\s+golos|jenskiy\s+golos|"
    r"jensk\w*\s+golos|female\s+voice|golos\s+zhensk)",
    re.I,
)


def _bot_key(bot_id: str | None) -> str:
    return (bot_id or "").strip()


def voice_label(voice_id: str) -> str:
    meta = VOICE_META.get((voice_id or "").strip().lower()) or {}
    label = meta.get("label") or voice_id
    return f"{label} ({voice_id})"


def selectable_voices() -> list[str]:
    ready = [v for v in available_voices() if v in PIPER_VOICES]
    if ready:
        return ready
    catalog_ids = [str(v.get("id")) for v in list_voices() if v.get("id") in PIPER_VOICES]
    if catalog_ids:
        return catalog_ids
    return list(PIPER_VOICES.keys())


def catalog_public() -> list[dict]:
    ready = set(available_voices())
    selectable = set(selectable_voices())
    out = []
    seen = set()
    for row in list_voices():
        vid = str(row.get("id") or "")
        if not vid or vid in seen:
            continue
        seen.add(vid)
        meta = VOICE_META.get(vid) or {}
        out.append({
            "id": vid,
            "label": row.get("label") or voice_label(vid),
            "gender": row.get("gender") or meta.get("gender"),
            "lang": row.get("lang") or meta.get("lang"),
            "installed": vid in ready,
            "selectable": vid in selectable,
        })
    for vid in PIPER_VOICES:
        if vid in seen:
            continue
        meta = VOICE_META.get(vid) or {}
        out.append({
            "id": vid,
            "label": voice_label(vid),
            "gender": meta.get("gender"),
            "lang": meta.get("lang"),
            "installed": vid in ready,
            "selectable": vid in selectable,
        })
    return out


def default_voice(account_id: str, bot_id: str | None = None) -> str:
    if bot_id:
        try:
            import bots_manager as bm
            meta = bm.get_bot(account_id, bot_id)
            v = (meta.get("voice") or "").strip().lower()
            if v in PIPER_VOICES:
                return v
            gender = (meta.get("gender") or "").strip().lower()
            if gender == "male":
                return _first_gender("male") or "denis"
        except Exception:
            pass
    return "irina"


def get_voice(account_id: str, bot_id: str | None = None) -> str:
    store.init()
    acc = (account_id or "").strip()
    if not acc:
        return "irina"
    row = store.query_one(
        "SELECT voice FROM voice_settings WHERE account_id=? AND bot_id=?",
        (acc, _bot_key(bot_id)),
    )
    if row and (row.get("voice") or "").strip():
        return str(row["voice"]).strip().lower()
    return default_voice(acc, bot_id)


def set_voice(account_id: str, voice: str, bot_id: str | None = None) -> str:
    store.init()
    acc = (account_id or "").strip()
    if not acc:
        raise ValueError("нужен user_id")
    vid = (voice or "").strip().lower()
    if vid not in PIPER_VOICES:
        raise ValueError("неизвестный голос")
    store.execute(
        "INSERT INTO voice_settings (account_id, bot_id, voice, updated_at) "
        "VALUES (?,?,?,?) "
        "ON CONFLICT(account_id, bot_id) DO UPDATE SET voice=excluded.voice, updated_at=excluded.updated_at",
        (acc, _bot_key(bot_id), vid, store.now()),
    )
    if bot_id:
        try:
            import bots_manager as bm
            bm.update_bot(acc, bot_id, voice=vid)
        except Exception:
            pass
    return vid


def _first_gender(gender: str) -> str | None:
    for vid in selectable_voices():
        meta = VOICE_META.get(vid) or {}
        if meta.get("gender") == gender:
            return vid
    for vid, meta in VOICE_META.items():
        if meta.get("gender") == gender:
            return vid
    return None


def _named_voice(text: str) -> str | None:
    low = (text or "").lower()
    for alias, vid in sorted(_NAME_ALIASES.items(), key=lambda x: -len(x[0])):
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", low):
            return vid
    return None


def parse_voice_command(text: str) -> dict | None:
    t = (text or "").strip()
    if not t:
        return None
    named = _named_voice(t)
    male = bool(_MALE_RE.search(t))
    female = bool(_FEMALE_RE.search(t))
    change = bool(_CHANGE_RE.search(t))
    if not (change or male or female or (named and re.search(r"голос|golos|gols|voice", t, re.I))):
        return None
    if named:
        return {"action": "set", "voice": named}
    if male and not female:
        return {"action": "gender", "gender": "male"}
    if female and not male:
        return {"action": "gender", "gender": "female"}
    if change:
        return {"action": "cycle"}
    return None


def apply_voice_command(account_id: str, text: str, bot_id: str | None = None) -> dict | None:
    parsed = parse_voice_command(text)
    if not parsed:
        return None
    current = get_voice(account_id, bot_id)
    voices = selectable_voices()
    if not voices:
        voices = list(PIPER_VOICES.keys())
    target = current
    if parsed["action"] == "set":
        target = parsed["voice"]
    elif parsed["action"] == "gender":
        picked = _first_gender(parsed["gender"])
        if picked:
            target = picked
    else:
        if current in voices:
            idx = voices.index(current)
            target = voices[(idx + 1) % len(voices)]
        else:
            target = voices[0]
    saved = set_voice(account_id, target, bot_id=bot_id)
    label = voice_label(saved)
    answer = f"Голос изменён: {label}. Дальше «Озвучить» будет использовать этот голос."
    return {
        "type": "chat",
        "answer": answer,
        "voice": saved,
        "voice_label": label,
        "voice_changed": True,
        "voices": catalog_public(),
    }


def state_for(account_id: str, bot_id: str | None = None) -> dict:
    vid = get_voice(account_id, bot_id)
    return {
        "ok": True,
        "user_id": account_id,
        "bot_id": bot_id or "",
        "voice": vid,
        "voice_label": voice_label(vid),
        "voices": catalog_public(),
        "selectable": selectable_voices(),
    }
