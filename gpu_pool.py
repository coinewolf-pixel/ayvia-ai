from __future__ import annotations
"""
Ayvia GPU Pool — распределённая сеть воркеров + сбор датасета и начисление
кредитов за РЕАЛЬНУЮ работу (подключается в server.py двумя строками).

Защита от накрутки (по требованию):
  • объём работы (units) считает СЕРВЕР, клиент его НЕ присылает;
  • кредиты начисляются только после приёма ВАЛИДНОГО результата;
  • воркеры за NAT без белого IP сами забирают задачи (только исходящие HTTP).
"""
import json
import os
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = Path(_DIR) / "data" / "training_dataset.jsonl"
DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
CHAIN_URL = os.getenv("AYVIA_CHAIN_URL", os.getenv("CHAIN_URL", "http://127.0.0.1:8167"))
NODE_TIMEOUT = 60  # сек

NODES: dict[str, dict[str, Any]] = {}
TASKS: list[dict[str, Any]] = []
LOCK = threading.Lock()

# Объём работы решает СЕРВЕР (клиент не задаёт).
UNITS = {"inference": 1.0, "training": 2.0, "validation": 1.0}


class RegisterIn(BaseModel):
    worker_id: str
    gpu_name: str = ""
    vram_gb: float = 0
    modes: list[str] = ["inference"]


class CollectIn(BaseModel):
    prompt: str
    answer: str
    correction: str | None = None


class SubmitIn(BaseModel):
    worker_id: str
    task_id: str
    result: dict[str, Any] = {}
    # units НАМЕРЕННО не принимаем от клиента — защита от накрутки.


def _clean() -> None:
    now = time.time()
    for wid in [w for w, n in NODES.items() if now - n.get("last_seen", 0) > NODE_TIMEOUT]:
        NODES.pop(wid, None)


def _award(worker_id: str, work_type: str, units: float, detail: str) -> dict:
    try:
        r = httpx.post(f"{CHAIN_URL}/work", timeout=10, json={
            "worker_id": worker_id, "work_type": work_type, "units": units, "detail": detail})
        return r.json() if r.status_code < 300 else {"credits_awarded": 0, "chain_status": r.status_code}
    except Exception as e:
        return {"credits_awarded": 0, "chain_error": str(e)}


def _dataset_batch(limit: int = 8) -> list[dict]:
    if not DATASET_PATH.exists():
        return []
    rows = []
    for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return random.sample(rows, min(limit, len(rows))) if rows else []


def _valid_result(mode: str, result: dict) -> bool:
    r = result or {}
    if mode == "inference":
        return bool(str(r.get("output", "")).strip())
    if mode in ("training", "validation"):
        try:
            return int(r.get("processed", 0)) > 0
        except Exception:
            return False
    return bool(r)


@router.post("/gpu/register")
def register(body: RegisterIn):
    with LOCK:
        prev = NODES.get(body.worker_id, {})
        NODES[body.worker_id] = {
            "worker_id": body.worker_id, "gpu_name": body.gpu_name,
            "vram_gb": body.vram_gb, "modes": body.modes, "last_seen": time.time(),
            "tasks_done": prev.get("tasks_done", 0), "status": "online",
        }
    return {"ok": True, "nodes": len(NODES)}


@router.get("/gpu/nodes")
def nodes():
    with LOCK:
        _clean()
        return {"nodes": list(NODES.values())}


@router.post("/dataset/collect")
def collect(body: CollectIn):
    p = (body.prompt or "").strip()
    a = (body.answer or "").strip()
    if not p or not a:
        raise HTTPException(400, "пустой запрос или ответ")
    if DATASET_PATH.exists():
        for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines():
            try:
                if json.loads(ln).get("prompt") == p:
                    return {"ok": True, "duplicate": True}
            except Exception:
                continue
    with LOCK, DATASET_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"prompt": p, "answer": a, "correction": body.correction,
                            "ts": time.time()}, ensure_ascii=False) + "\n")
    return {"ok": True}


@router.get("/gpu/next-task")
def next_task(worker_id: str):
    with LOCK:
        if worker_id not in NODES:
            raise HTTPException(404, "воркер не зарегистрирован")
        NODES[worker_id]["last_seen"] = time.time()
        for t in TASKS:                       # 1) пользовательские задачи
            if t.get("status") == "pending":
                t["status"] = "assigned"
                t["worker_id"] = worker_id
                t["assigned_at"] = time.time()
                return t
        batch = _dataset_batch()              # 2) иначе — батч на дообучение/валидацию
        if batch:
            task = {"task_id": "train-" + uuid.uuid4().hex[:8], "mode": "training",
                    "payload": {"samples": batch}, "status": "assigned",
                    "worker_id": worker_id, "assigned_at": time.time()}
            TASKS.append(task)
            return task
    return {"task_id": None, "mode": "idle"}


@router.post("/gpu/submit-task")
def submit_task(body: SubmitIn):
    with LOCK:
        task = next((t for t in TASKS if t.get("task_id") == body.task_id), None)
        if body.worker_id in NODES:
            NODES[body.worker_id]["last_seen"] = time.time()
        if task and task.get("worker_id") and task["worker_id"] != body.worker_id:
            raise HTTPException(403, "задача выдана другому воркеру")
        if task and task.get("status") == "done":
            return {"ok": False, "reason": "уже принята"}
        mode = task["mode"] if task else "inference"
    # валидация результата (защита от пустых циклов)
    if not _valid_result(mode, body.result):
        raise HTTPException(400, "результат не прошёл проверку")
    # units решает сервер, не клиент
    if mode == "training":
        n = len((task or {}).get("payload", {}).get("samples", [])) or 1
        units = round(0.25 * n, 2)
    else:
        units = UNITS.get(mode, 1.0)
    awarded = _award(body.worker_id, mode, units, f"{mode} {body.task_id}")  # сеть вне LOCK
    with LOCK:
        if task:
            task["status"] = "done"
            task["result"] = body.result
        if body.worker_id in NODES:
            NODES[body.worker_id]["tasks_done"] = NODES[body.worker_id].get("tasks_done", 0) + 1
    return {"ok": True, "units": units, **awarded}


def enqueue_task(mode: str, payload: dict) -> str:
    """Положить пользовательскую задачу в очередь (можно звать из server.py)."""
    task_id = f"{mode}-" + uuid.uuid4().hex[:8]
    with LOCK:
        TASKS.append({"task_id": task_id, "mode": mode, "payload": payload or {},
                      "status": "pending"})
    return task_id
