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
    "max_steps": 10,
    "logs": [],
    "final_answer": "",
    "stop_requested": False,
    "updated": 0.0,
}
_lock = threading.Lock()


class AutoRunIn(BaseModel):
    goal: str
    max_steps: int = 10


def _update_screen(page):
    try:
        img = page.screenshot(type="jpeg", quality=70)
        SCREEN_PATH.write_bytes(img)
    except Exception:
        pass


def _collect_elements(page) -> list[dict]:
    try:
        return page.evaluate("""() => {
            const out = []; let i = 0;
            document.querySelectorAll('a,button,input,textarea,[role=button]').forEach(e => {
                const r = e.getBoundingClientRect();
                if (r.width < 4 || r.height < 4 || r.top < -20 || i >= 35) return;
                out.push({
                    id: i,
                    tag: e.tagName.toLowerCase(),
                    text: (e.innerText || e.value || e.placeholder || e.getAttribute('aria-label') || '').trim().slice(0, 80)
                });
                e.setAttribute('data-ayvia-id', i);
                i++;
            });
            return out;
        }""") or []
    except Exception:
        return []


def _run_loop(goal: str, max_steps: int):
    global AGENT_STATE
    try:
        from playwright.sync_api import sync_playwright
        from ai_backend import chat
    except Exception as e:
        with _lock:
            AGENT_STATE["running"] = False
            AGENT_STATE["final_answer"] = f"Ошибка инициализации: {e}"
        return

    with _lock:
        AGENT_STATE.update({
            "running": True, "goal": goal, "step": 0,
            "max_steps": max_steps, "logs": [], "final_answer": "",
            "stop_requested": False, "updated": time.time(),
        })

    visited: list[str] = []
    started = time.time()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = browser.new_context(viewport={"width": 1366, "height": 820}, locale="ru-RU").new_page()
            try:  # стартуем сразу с нужного сайта из задачи (list.am, youtube и т.п.)
                from live_browser import _resolve_target
                start_url = _resolve_target(goal)[0]
            except Exception:
                start_url = "https://www.google.com"
            page.goto(start_url, wait_until="domcontentloaded", timeout=25000)
            page.wait_for_timeout(2500)  # дать странице (и JS-проверкам) прогрузиться

            for step in range(1, max_steps + 1):
                with _lock:
                    if AGENT_STATE["stop_requested"]:
                        break
                    AGENT_STATE["step"] = step
                    AGENT_STATE["updated"] = time.time()

                _update_screen(page)
                els = _collect_elements(page)
                el_text = "\n".join(f"[{e['id']}] {e['tag']}: {e['text']}" for e in els) or "(нет элементов)"
                page_text = ""
                try:
                    page_text = (page.evaluate("document.body ? document.body.innerText : ''") or "")[:2500]
                except Exception:
                    pass
                url_now = page.url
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
                    "что именно нужно сделать (например: зарегистрироваться на сайте, войти в аккаунт).\n"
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

                thought = act.get("thought", "")
                with _lock:
                    AGENT_STATE["logs"].append(f"Шаг {step}: {thought}")

                action = act.get("action", "done")
                if action == "done":
                    with _lock:
                        AGENT_STATE["final_answer"] = act.get("answer") or "Задача выполнена."
                    break

                try:
                    if action == "goto" and act.get("url"):
                        page.goto(act["url"], wait_until="domcontentloaded", timeout=25000)
                    elif action == "click" and act.get("id") is not None:
                        page.locator(f'[data-ayvia-id="{act["id"]}"]').click(timeout=6000)
                    elif action == "type" and act.get("id") is not None:
                        loc = page.locator(f'[data-ayvia-id="{act["id"]}"]')
                        try:
                            loc.fill(str(act.get("text", "")), timeout=6000)
                            if act.get("enter"):
                                loc.press("Enter")
                        except Exception:
                            # элемент не для ввода (кнопка submit и т.п.) — просто кликаем по нему
                            loc.click(timeout=5000)
                    elif action == "scroll":
                        page.mouse.wheel(0, 700)
                    page.wait_for_timeout(1200)
                except Exception as e:
                    with _lock:
                        AGENT_STATE["logs"].append(f"Ошибка действия: {e}")

                _update_screen(page)

            else:
                with _lock:
                    if not AGENT_STATE["final_answer"]:
                        AGENT_STATE["final_answer"] = "Достигнут лимит шагов."

            browser.close()
    except Exception as e:
        with _lock:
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
    t = threading.Thread(target=_run_loop, args=(body.goal, body.max_steps), daemon=True)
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
        }
