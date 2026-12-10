from __future__ import annotations
"""
Ayvia Memory API — что ИИ выучил и что делал.

Отдаёт для страницы «Память ИИ»: сколько тем изучено, сколько примеров в
обучающем датасете, список выученных тем с сайтами-источниками и активность
агента (какие сайты открывал, что делал).
"""
import json
from pathlib import Path

from fastapi import APIRouter

router = APIRouter()

_D = Path("data")
KN = _D / "learned_knowledge.jsonl"
TRAIN = _D / "training_dataset.jsonl"
ACT = _D / "agent_activity.jsonl"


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
def memory_list():
    kn = _read_jsonl(KN)
    train = _read_jsonl(TRAIN)
    act = _read_jsonl(ACT)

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
