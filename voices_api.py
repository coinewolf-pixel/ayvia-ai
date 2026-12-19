from __future__ import annotations
from fastapi import APIRouter

router = APIRouter(tags=["voices"])


@router.get("/voices")
def voices_list():
    try:
        from voice_catalog import list_voices
        from voice import available_voices, _piper_bin
        cat = list_voices()
        ready = set(available_voices())
        for v in cat:
            v["installed"] = v.get("id") in ready or bool(v.get("installed"))
        return {
            "piper_binary": bool(_piper_bin()),
            "voices": cat,
            "styles": {
                "normal": "irina",
                "serious": "denis",
                "cynical": "ruslan",
                "sexy": "irina",
                "female": "irina",
                "male": "denis",
            },
            "hint": "bash scripts/install_piper.sh",
        }
    except Exception as e:
        return {"voices": [], "error": str(e)}
