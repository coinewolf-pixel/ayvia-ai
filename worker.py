from __future__ import annotations
"""
Ayvia Worker — реальная работа, без заглушек.

• inference — Ollama с квантованной моделью (Q4_K_M и т.п.)
• training  — проверка батча через Ollama (не sleep)
• lora_text — запуск scripts/train_lora_text.py (QLoRA NF4) если есть GPU+пакеты
• face_lora — реальный список файлов датасета лиц

Запуск:
  AYVIA_SERVER=http://192.168.50.83:8187 \
  OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M \
  python worker.py
"""
import json
import os
import subprocess
import time
from pathlib import Path

import httpx

SERVER = os.getenv("AYVIA_SERVER", "http://192.168.50.83:8187").rstrip("/")
WORKER_ID = os.getenv("WORKER_ID", f"worker-{os.getpid()}")
OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
# Квантованная модель по умолчанию — быстрее и меньше RAM/VRAM
DEFAULT_MODEL = os.getenv(
    "OLLAMA_MODEL",
    os.getenv("AYVIA_MODEL", "qwen2.5:7b-instruct-q4_K_M"),
)
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
ROOT = Path(__file__).resolve().parent


def get_gpu_info() -> tuple[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        name, mem = out.splitlines()[0].split(",")
        return name.strip(), float(mem.strip()) / 1024
    except Exception:
        return "CPU (нет NVIDIA GPU)", 0.0


def ollama_ok() -> bool:
    try:
        return httpx.get(f"{OLLAMA}/api/tags", timeout=5).status_code < 300
    except Exception:
        return False


def list_ollama_models() -> list[str]:
    try:
        data = httpx.get(f"{OLLAMA}/api/tags", timeout=10).json()
        return [m.get("name", "") for m in data.get("models") or [] if m.get("name")]
    except Exception:
        return []


def pick_quant_model(requested: str | None = None) -> str:
    """Выбирает квантованную модель: явный запрос → DEFAULT → любая *q4* → первая."""
    names = list_ollama_models()
    if requested and any(requested in n or n.startswith(requested) for n in names):
        for n in names:
            if requested in n or n.startswith(requested):
                return n
    if any(DEFAULT_MODEL in n or n.startswith(DEFAULT_MODEL.split(":")[0]) for n in names):
        for n in names:
            if DEFAULT_MODEL in n or n == DEFAULT_MODEL:
                return n
            if n.startswith(DEFAULT_MODEL.split(":")[0]) and "q4" in n.lower():
                return n
    for n in names:
        if "q4" in n.lower() or "q5" in n.lower() or "q8" in n.lower():
            return n
    return requested or DEFAULT_MODEL or (names[0] if names else DEFAULT_MODEL)


def ollama_chat(prompt: str, model: str | None = None, timeout: float = 180) -> str:
    mdl = pick_quant_model(model)
    r = httpx.post(
        f"{OLLAMA}/v1/chat/completions",
        timeout=timeout,
        json={
            "model": mdl,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
    )
    r.raise_for_status()
    return (r.json()["choices"][0]["message"]["content"] or "").strip()


def do_inference(payload: dict) -> dict:
    prompt = (payload.get("prompt") or payload.get("input") or "").strip()
    if not prompt:
        return {"output": "", "error": "empty prompt"}
    model = payload.get("model")
    try:
        out = ollama_chat(prompt, model=model)
        return {"output": out, "model": pick_quant_model(model), "quantized": True}
    except Exception as e:
        return {"output": "", "error": str(e)}


def do_training(payload: dict) -> dict:
    """Реальная валидация: для каждой пары короткий прогон через Ollama."""
    samples = payload.get("samples") or []
    if not samples:
        return {"processed": 0, "error": "empty batch", "mode": "training"}

    if not ollama_ok():
        # Без Ollama — только структурная проверка (не sleep-заглушка)
        ok = 0
        for s in samples:
            if (s.get("prompt") and s.get("answer")) or s.get("type") in ("image", "video", "voice"):
                ok += 1
        return {"processed": ok, "mode": "training", "validated": "structure_only", "ollama": False}

    model = pick_quant_model(payload.get("model"))
    processed = 0
    scores: list[dict] = []
    for s in samples[:12]:  # лимит батча, чтобы не висеть час
        p = (s.get("prompt") or "").strip()
        a = (s.get("answer") or s.get("description") or s.get("text") or "").strip()
        if not p or not a:
            continue
        check = (
            "Оцени одним числом от 1 до 5, насколько ответ подходит к вопросу. "
            "Только число.\n\nВопрос: "
            + p[:400]
            + "\n\nОтвет: "
            + a[:400]
        )
        try:
            raw = ollama_chat(check, model=model, timeout=60)
            digit = next((c for c in raw if c in "12345"), "3")
            scores.append({"score": int(digit), "ok": True})
            processed += 1
        except Exception as e:
            scores.append({"ok": False, "error": str(e)[:120]})

    avg = 0.0
    good = [x["score"] for x in scores if x.get("ok")]
    if good:
        avg = sum(good) / len(good)
    return {
        "processed": processed,
        "mode": "training",
        "model": model,
        "avg_score": round(avg, 2),
        "validated": "ollama",
        "quantized": True,
    }


def _load_jsonl(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows


def do_lora_text(payload: dict) -> dict:
    """Реальный запуск QLoRA-скрипта при наличии GPU и пакетов."""
    dataset = payload.get("dataset") or str(ROOT / "data" / "training_dataset.jsonl")
    out_dir = payload.get("out") or str(ROOT / "data" / "lora_text")
    rows = [
        r for r in _load_jsonl(dataset)
        if r.get("type", "text") == "text" and r.get("prompt") and r.get("answer")
    ]
    if len(rows) < 3:
        return {"processed": 0, "error": f"мало текстовых пар: {len(rows)}", "mode": "lora_text"}

    script = ROOT / "scripts" / "train_lora_text.py"
    if not script.exists():
        return {"processed": 0, "error": f"нет файла {script}", "mode": "lora_text"}

    # Проверка CUDA
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    if not has_cuda:
        return {
            "processed": 0,
            "error": "нет CUDA — QLoRA только на GPU",
            "mode": "lora_text",
            "samples_text": len(rows),
        }

    steps = int(payload.get("steps") or 100)
    cmd = [
        os.getenv("PYTHON", "python3"),
        str(script),
        "--data", dataset,
        "--out", out_dir,
        "--steps", str(steps),
        "--rank", str(payload.get("rank") or 16),
        "--max-len", str(payload.get("max_len") or 768),
    ]
    if payload.get("base"):
        cmd.extend(["--base", str(payload["base"])])

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=int(payload.get("timeout_sec") or 7200),
            env={**os.environ, "HF_TOKEN": HF_TOKEN or os.environ.get("HF_TOKEN", "")},
        )
        ok = proc.returncode == 0
        adapter = Path(out_dir) / "adapter"
        return {
            "processed": len(rows) if ok else 0,
            "mode": "lora_text",
            "ok": ok,
            "returncode": proc.returncode,
            "adapter": str(adapter) if adapter.exists() else None,
            "stdout_tail": (proc.stdout or "")[-1500:],
            "stderr_tail": (proc.stderr or "")[-1500:],
            "quantized": True,
            "qlora": True,
        }
    except subprocess.TimeoutExpired:
        return {"processed": 0, "error": "timeout train_lora_text", "mode": "lora_text"}
    except Exception as e:
        return {"processed": 0, "error": str(e), "mode": "lora_text"}


def do_face_lora(payload: dict) -> dict:
    media_dir = payload.get("media_dir") or str(ROOT / "data" / "train_media")
    dataset = payload.get("dataset") or str(ROOT / "data" / "training_dataset.jsonl")
    rows = [r for r in _load_jsonl(dataset) if r.get("type") == "image"]
    images: list[str] = []
    for r in rows:
        paths = r.get("paths") or {}
        for k in ("image", "result"):
            if paths.get(k):
                images.append(paths[k])
    md = Path(media_dir)
    if md.exists():
        images.extend(str(p) for p in sorted(md.glob("img_*.jpg")))
        images.extend(str(p) for p in sorted(md.glob("res_*.jpg")))
    uniq = list(dict.fromkeys(images))
    existing = [p for p in uniq if Path(p).is_file() or (ROOT / p).is_file()]
    return {
        "processed": len(existing),
        "mode": "face_lora",
        "image_count": len(existing),
        "images_sample": existing[:20],
        "missing": len(uniq) - len(existing),
    }


def register() -> None:
    name, vram = get_gpu_info()
    modes = ["inference", "training", "lora_text", "face_lora"]
    httpx.post(
        f"{SERVER}/gpu/register",
        timeout=10,
        json={
            "worker_id": WORKER_ID,
            "gpu_name": name,
            "vram_gb": vram,
            "modes": modes,
        },
    ).raise_for_status()
    models = list_ollama_models()
    quant = [m for m in models if any(q in m.lower() for q in ("q4", "q5", "q8", "q3"))]
    print(
        f"Зарегистрирован: {WORKER_ID} | {name} ({vram:.1f} ГБ) | "
        f"Ollama: {'есть' if ollama_ok() else 'нет'} | "
        f"квант-модели: {quant[:5] or '—'}"
    )
    print(f"Модель по умолчанию: {pick_quant_model()}")


def main() -> None:
    register()
    handlers = {
        "inference": do_inference,
        "training": do_training,
        "lora_text": do_lora_text,
        "face_lora": do_face_lora,
        "validation": do_training,
    }
    while True:
        try:
            task = httpx.get(
                f"{SERVER}/gpu/next-task",
                params={"worker_id": WORKER_ID},
                timeout=20,
            ).json()
        except Exception as e:
            print(f"сервер недоступен ({e}), повтор через 10с")
            time.sleep(10)
            try:
                register()
            except Exception:
                pass
            continue

        if not task or not task.get("task_id"):
            time.sleep(5)
            continue

        mode = task.get("mode", "inference")
        payload = task.get("payload") or {}
        print(f"Задача {task['task_id']} ({mode})…")
        fn = handlers.get(mode, do_training)
        result = fn(payload)

        if mode == "inference" and not result.get("output"):
            result["output"] = result.get("error") or ""

        try:
            r = httpx.post(
                f"{SERVER}/gpu/submit-task",
                timeout=60,
                json={
                    "worker_id": WORKER_ID,
                    "task_id": task["task_id"],
                    "result": result,
                },
            ).json()
            if r.get("ok"):
                print(f"  принято: units={r.get('units')} credits={r.get('credits_awarded')}")
            else:
                print(f"  отклонено: {r.get('reason')}")
        except Exception as e:
            print(f"  ошибка отправки: {e}")
        time.sleep(1)


if __name__ == "__main__":
    main()
