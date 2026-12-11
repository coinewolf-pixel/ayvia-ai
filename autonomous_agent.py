from __future__ import annotations
"""
Ayvia Autonomous Agent — цикл Reason -> Act -> Observe в Playwright.
"""
import base64
import json
import os
import re
import threading
import time
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()
SCREEN_PATH = Path("data/agent_screen.jpg")
SCREEN_PATH.parent.mkdir(parents=True, exist_ok=True)
ACTIVITY_PATH = Path("data/agent_activity.jsonl")

AGENT_STATE: dict = {
    "running": False,
    "goal": "",
    "step": 0,
    "max_steps": 15,
    "logs": [],
    "final_answer": "",
    "stop_requested": False,
    "updated": 0.0,
    "needs_more": False,
}
_lock = threading.Lock()


class AutoRunIn(BaseModel):
    goal: str
    max_steps: int = 15
    continue_run: bool = False


def _run_loop(goal: str, max_steps: int, continue_run: bool = False):
    """Агент работает на ОБЩЕМ браузере (manual_browser): тот же экран, что видит
    пользователь, поэтому он может вмешаться руками (клик по экрану) в любой момент."""
    global AGENT_STATE
    try:
        from ai_backend import chat
        import manual_browser as mb
    except Exception as e:
        with _lock:
            AGENT_STATE["running"] = False
            AGENT_STATE["final_answer"] = f"Ошибка инициализации: {e}"
        return

    with _lock:
        AGENT_STATE.update({
            "running": True, "goal": goal, "step": 0, "max_steps": max_steps,
            "logs": AGENT_STATE["logs"] if continue_run else [],
            "final_answer": "", "stop_requested": False,
            "updated": time.time(), "needs_more": False,
        })

    visited: list[str] = []
    started = time.time()
    try:
        if not continue_run:
            try:  # стартуем сразу с нужного сайта из задачи (list.am, youtube и т.п.)
                from live_browser import _resolve_target
                start_url = _resolve_target(goal)[0]
            except Exception:
                start_url = "https://www.google.com"
            r = mb._do("open", url=start_url)
            if not r.get("ok"):
                with _lock:
                    AGENT_STATE["final_answer"] = "Не удалось открыть браузер: " + str(r.get("error", ""))
                raise RuntimeError("browser open failed")

        for step in range(1, max_steps + 1):
            with _lock:
                if AGENT_STATE["stop_requested"]:
                    break
                AGENT_STATE["step"] = step
                AGENT_STATE["updated"] = time.time()

            scan = mb._do("scan")
            page_text = scan.get("text", "") or ""
            els = scan.get("elements", []) or []
            url_now = scan.get("url", "") or ""
            el_text = "\n".join(f"[{e['id']}] {e.get('tag','')}: {e.get('text','')}" for e in els) or "(нет элементов)"
            if url_now and (not visited or visited[-1] != url_now):
                visited.append(url_now)

            prompt = (
                f"ЦЕЛЬ: {goal}\n"
                f"Текущий URL: {url_now}\n"
                f"Текст страницы (фрагмент):\n{page_text}\n\n"
                f"Интерактивные элементы:\n{el_text}\n\n"
                "Выбери ОДНО следующее действие. Поля thought и answer пиши ПО-РУССКИ.\n"
                "Правила действий: type — ТОЛЬКО в текстовые поля (input/textarea), не в кнопки. "
                "Чтобы искать — напечатай запрос в поле поиска и поставь enter=true. "
                "Если ты ещё не на нужном сайте из цели — сначала сделай goto на его адрес.\n"
                "Если для цели нужен вход, регистрация, оплата, капча или другое действие человека — "
                "НЕ пытайся это сделать сам: верни action=done и в answer объясни пользователю по-русски, "
                "что именно нужно сделать (пользователь может сам кликнуть прямо по экрану).\n"
                "Ответь СТРОГО JSON:\n"
                '{"thought":"зачем","action":"goto|click|type|scroll|done",'
                '"url":"если goto","id":номер,"text":"для type","enter":true,"answer":"если done"}'
            )
            try:
                raw = chat([{"role": "user", "content": prompt}],
                           model=os.getenv("AGENT_MODEL", "qwen2.5:7b"),
                           max_tokens=250, temperature=0.2)
            except Exception as e:
                raw = '{"action":"done","thought":"ошибка модели","answer":"' + str(e) + '"}'

            m = re.search(r"\{.*\}", raw, re.S)
            try:
                act = json.loads(m.group(0)) if m else {"action": "done", "thought": "не JSON"}
            except Exception:
                act = {"action": "done", "thought": "parse error"}

            with _lock:
                AGENT_STATE["logs"].append(f"Шаг {step}: {act.get('thought', '')}")

            action = act.get("action", "done")
            if action == "done":
                with _lock:
                    AGENT_STATE["final_answer"] = act.get("answer") or "Задача выполнена."
                break

            try:
                if action == "goto" and act.get("url"):
                    mb._do("open", url=act["url"])
                elif action == "click" and act.get("id") is not None:
                    mb._do("click_id", id=act["id"])
                elif action == "type" and act.get("id") is not None:
                    mb._do("type_id", id=act["id"], text=act.get("text", ""), enter=bool(act.get("enter")))
                elif action == "scroll":
                    mb._do("scroll", dy=700)
            except Exception as e:
                with _lock:
                    AGENT_STATE["logs"].append(f"Ошибка действия: {e}")
        else:
            with _lock:
                if not AGENT_STATE["final_answer"]:
                    AGENT_STATE["final_answer"] = ("Достигнут лимит шагов — задача ещё не закончена. "
                                                   "Нажми «Продолжить», чтобы агент шёл дальше.")
                    AGENT_STATE["needs_more"] = True
    except Exception as e:
        with _lock:
            if not AGENT_STATE["final_answer"]:
                AGENT_STATE["final_answer"] = f"Ошибка агента: {e}"
    finally:
        with _lock:
            AGENT_STATE["running"] = False
            final = AGENT_STATE.get("final_answer", "")
            steps_done = AGENT_STATE.get("step", 0)
        try:  # сохраняем активность: что делал агент и какие сайты открывал
            with ACTIVITY_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"goal": goal, "steps": steps_done,
                                    "urls": visited[-20:], "final_answer": final,
                                    "ts": started}, ensure_ascii=False) + "\n")
        except Exception:
            pass


@router.post("/agent/auto-run")
def auto_run(body: AutoRunIn):
    with _lock:
        stale = AGENT_STATE["running"] and (time.time() - AGENT_STATE.get("updated", 0)) > 120
        if AGENT_STATE["running"] and not stale:
            return {"ok": False, "error": "Агент уже работает"}
        if stale:
            # прошлый запуск завис (нет прогресса > 2 мин) — просим старый поток завершиться
            AGENT_STATE["stop_requested"] = True
            AGENT_STATE["running"] = False
    t = threading.Thread(target=_run_loop, args=(body.goal, body.max_steps, body.continue_run), daemon=True)
    t.start()
    return {"ok": True, "message": "Агент запущен"}


@router.post("/agent/auto-stop")
def auto_stop():
    with _lock:
        AGENT_STATE["stop_requested"] = True
    return {"ok": True}


@router.get("/agent/auto-status")
def auto_status():
    with _lock:
        return {
            "running": AGENT_STATE["running"],
            "step": AGENT_STATE["step"],
            "max_steps": AGENT_STATE["max_steps"],
            "goal": AGENT_STATE["goal"],
            "logs": AGENT_STATE["logs"][-20:],
            "final_answer": AGENT_STATE["final_answer"],
            "needs_more": AGENT_STATE.get("needs_more", False),
        }
