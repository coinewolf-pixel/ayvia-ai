from __future__ import annotations
"""
Ayvia Memory API + каталог голосов Piper.
"""
import json
from pathlib import Path

from fastapi import APIRouter, Depends

from auth_api import current_user
from browser_sessions import activity_path

router = APIRouter()

_D = Path("data")
KN = _D / "learned_knowledge.jsonl"
TRAIN = _D / "training_dataset.jsonl"


def _read_jsonl(p: Path) -> list[dict]:
    out: list[dict] = []
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
    return out


@router.get("/memory/list")
def memory_list(user: dict = Depends(current_user)):
    kn = _read_jsonl(KN)
    train = _read_jsonl(TRAIN)
    act = _read_jsonl(activity_path(user["id"]))

    topics = [{
        "topic": str(r.get("topic", "")),
        "summary": str(r.get("summary", ""))[:400],
        "sources": r.get("sources", []) or [],
        "ts": r.get("ts", 0),
    } for r in kn][-80:][::-1]

    activity = [{
        "goal": str(r.get("goal", "")),
        "urls": r.get("urls", []) or [],
        "steps": r.get("steps", 0),
        "final_answer": str(r.get("final_answer", ""))[:300],
        "ts": r.get("ts", 0),
    } for r in act][-80:][::-1]

    return {
        "learned_count": len(kn),
        "train_count": len(train),
        "activity_count": len(act),
        "topics": topics,
        "activity": activity,
    }


@router.get("/voices")
def voices_list():
    """Каталог Piper: normal / serious / cynical / sexy → конкретный голос."""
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
        return {"voices": [], "piper_binary": False, "error": str(e)}
