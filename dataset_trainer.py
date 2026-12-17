from __future__ import annotations
"""
Ayvia Dataset Trainer — мультимодальный датасет + автоматическое дообучение.

Типы примеров:
  text   — вопрос/ответ (из 👍 в чате)
  image  — фото + описание / инструкция редактирования + результат
  video  — видео/кадры + описание
  voice  — аудио (из видео или отдельный файл) + текст

Обучение:
  • локальные GPU-воркеры (mode=training / lora_text / face_lora)
  • Hugging Face (HF_TOKEN) — выгрузка датасета и опциональный job

Подключается в server.py:
  from dataset_trainer import router as train_router
  app.include_router(train_router)
"""
import base64
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["training"])

_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA = _DIR / "data"
DATASET = DATA / "training_dataset.jsonl"
MEDIA_DIR = DATA / "train_media"
JOBS_PATH = DATA / "train_jobs.json"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

_LOCK = threading.Lock()

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "").strip()  # user/ayvia-train
HF_MODEL_OUT = os.getenv("HF_MODEL_OUT", "").strip()        # user/ayvia-lora


def _read_jobs() -> list[dict]:
    if not JOBS_PATH.exists():
        return []
    try:
        return json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_jobs(jobs: list[dict]) -> None:
    JOBS_PATH.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_sample(row: dict) -> None:
    with _LOCK, DATASET.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _count_samples() -> dict[str, int]:
    counts: dict[str, int] = {"text": 0, "image": 0, "video": 0, "voice": 0, "total": 0}
    if not DATASET.exists():
        return counts
    for ln in DATASET.read_text(encoding="utf-8").splitlines():
        try:
            t = json.loads(ln).get("type", "text")
            counts[t] = counts.get(t, 0) + 1
            counts["total"] += 1
        except Exception:
            continue
    return counts


def _save_b64(prefix: str, b64: str, ext: str) -> str:
    raw = b64.split(",")[-1] if "," in b64 else b64
    data = base64.b64decode(raw)
    name = f"{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.{ext}"
    path = MEDIA_DIR / name
    path.write_bytes(data)
    return str(path.relative_to(_DIR))


class TextSampleIn(BaseModel):
    prompt: str
    answer: str
    correction: str | None = None
    source: str = "chat"


class ImageSampleIn(BaseModel):
    prompt: str = ""
    instruction: str = ""
    image_b64: str | None = None
    result_b64: str | None = None
    description: str = ""
    rating: int = Field(default=1, ge=-1, le=1)


class VideoSampleIn(BaseModel):
    prompt: str = ""
    description: str = ""
    video_b64: str | None = None
    frame_b64: str | None = None
    rating: int = Field(default=1, ge=-1, le=1)


class VoiceSampleIn(BaseModel):
    text: str
    audio_b64: str | None = None
    lang: str = "ru"
    source: str = "tts"


class TrainStartIn(BaseModel):
    mode: str = "lora_text"  # lora_text | face_lora | export_hf
    base_model: str = "qwen2.5:7b"
    notes: str = ""


@router.get("/train/status")
def train_status():
    jobs = _read_jobs()
    latest = jobs[-5:] if jobs else []
    return {
        "samples": _count_samples(),
        "dataset": str(DATASET),
        "hf_token_set": bool(HF_TOKEN),
        "hf_dataset_repo": HF_DATASET_REPO or None,
        "jobs_recent": latest,
    }


@router.post("/train/collect/text")
def collect_text(body: TextSampleIn):
    p, a = body.prompt.strip(), body.answer.strip()
    if not p or not a:
        raise HTTPException(400, "нужны prompt и answer")
    row = {
        "type": "text",
        "prompt": p,
        "answer": a,
        "correction": body.correction,
        "source": body.source,
        "ts": time.time(),
    }
    _append_sample(row)
    return {"ok": True, "type": "text"}


@router.post("/train/collect/image")
def collect_image(body: ImageSampleIn):
    if not (body.image_b64 or body.description or body.instruction):
        raise HTTPException(400, "нужны image_b64 или description/instruction")
    paths: dict[str, str] = {}
    if body.image_b64:
        paths["image"] = _save_b64("img", body.image_b64, "jpg")
    if body.result_b64:
        paths["result"] = _save_b64("res", body.result_b64, "jpg")
    row = {
        "type": "image",
        "prompt": body.prompt,
        "instruction": body.instruction,
        "description": body.description,
        "paths": paths,
        "rating": body.rating,
        "ts": time.time(),
    }
    _append_sample(row)
    return {"ok": True, "type": "image", "paths": paths}


@router.post("/train/collect/video")
def collect_video(body: VideoSampleIn):
    paths: dict[str, str] = {}
    if body.video_b64:
        paths["video"] = _save_b64("vid", body.video_b64, "mp4")
    if body.frame_b64:
        paths["frame"] = _save_b64("frame", body.frame_b64, "jpg")
    row = {
        "type": "video",
        "prompt": body.prompt,
        "description": body.description,
        "paths": paths,
        "rating": body.rating,
        "ts": time.time(),
    }
    _append_sample(row)
    return {"ok": True, "type": "video", "paths": paths}


@router.post("/train/collect/voice")
def collect_voice(body: VoiceSampleIn):
    if not body.text.strip():
        raise HTTPException(400, "нужен text")
    paths: dict[str, str] = {}
    if body.audio_b64:
        paths["audio"] = _save_b64("aud", body.audio_b64, "wav")
    row = {
        "type": "voice",
        "text": body.text.strip(),
        "lang": body.lang,
        "source": body.source,
        "paths": paths,
        "ts": time.time(),
    }
    _append_sample(row)
    return {"ok": True, "type": "voice", "paths": paths}


def _export_hf_dataset() -> dict[str, Any]:
    """Выгрузка jsonl на Hugging Face Hub (если задан HF_TOKEN)."""
    if not HF_TOKEN:
        return {"ok": False, "reason": "HF_TOKEN не задан"}
    if not HF_DATASET_REPO:
        return {"ok": False, "reason": "HF_DATASET_REPO не задан (user/name)"}
    if not DATASET.exists():
        return {"ok": False, "reason": "датасет пуст"}
    try:
        from huggingface_hub import HfApi, create_repo
        api = HfApi(token=HF_TOKEN)
        create_repo(HF_DATASET_REPO, repo_type="dataset", exist_ok=True, token=HF_TOKEN)
        api.upload_file(
            path_or_fileobj=str(DATASET),
            path_in_repo="training_dataset.jsonl",
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            token=HF_TOKEN,
        )
        return {"ok": True, "repo": HF_DATASET_REPO, "url": f"https://huggingface.co/datasets/{HF_DATASET_REPO}"}
    except Exception as e:
        return {"ok": False, "reason": str(e)}


@router.post("/train/start")
def train_start(body: TrainStartIn):
    counts = _count_samples()
    if counts["total"] < 1 and body.mode != "export_hf":
        raise HTTPException(400, "датасет пуст — сначала соберите примеры (👍 /collect)")

    job_id = "job-" + uuid.uuid4().hex[:10]
    job = {
        "job_id": job_id,
        "mode": body.mode,
        "base_model": body.base_model,
        "notes": body.notes,
        "status": "queued",
        "created_at": time.time(),
        "samples": counts,
        "result": None,
    }

    if body.mode == "export_hf":
        job["status"] = "running"
        res = _export_hf_dataset()
        job["status"] = "done" if res.get("ok") else "failed"
        job["result"] = res
        with _LOCK:
            jobs = _read_jobs()
            jobs.append(job)
            _write_jobs(jobs[-50:])
        return job

    # Ставим задачу в GPU-пул, если доступен
    try:
        from gpu_pool import enqueue_task
        tid = enqueue_task(
            body.mode if body.mode in ("training", "lora_text", "face_lora") else "training",
            {
                "job_id": job_id,
                "mode": body.mode,
                "base_model": body.base_model,
                "dataset": str(DATASET),
                "media_dir": str(MEDIA_DIR),
            },
        )
        job["gpu_task_id"] = tid
        job["status"] = "queued_gpu"
    except Exception as e:
        job["status"] = "queued_local"
        job["note"] = f"gpu_pool недоступен: {e}"

    with _LOCK:
        jobs = _read_jobs()
        jobs.append(job)
        _write_jobs(jobs[-50:])
    return job


@router.get("/train/jobs")
def train_jobs():
    return {"jobs": _read_jobs()[-20:]}
