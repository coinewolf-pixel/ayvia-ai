from __future__ import annotations
"""
Ayvia Autonomous Agent — цикл Reason -> Act -> Observe в Playwright.
Состояние, логи и браузер строго per authenticated user_id.
"""
import json
import os
import re
import threading
import time

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from auth_api import current_user
from browser_sessions import activity_path

router = APIRouter()

_states: dict[str, dict] = {}
_lock = threading.Lock()


def _blank_state() -> dict:
    return {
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


def _state(user_id: str) -> dict:
    st = _states.get(user_id)
    if st is None:
        st = _blank_state()
        _states[user_id] = st
    return st


class AutoRunIn(BaseModel):
    goal: str
    max_steps: int = 15
    continue_run: bool = False


def _run_loop(user_id: str, goal: str, max_steps: int, continue_run: bool = False):
    """Агент работает в браузере этого пользователя: тот же экран, что видит он сам."""
    try:
        from ai_backend import chat
        import manual_browser as mb
    except Exception as e:
        with _lock:
            st = _state(user_id)
            st["running"] = False
            st["final_answer"] = f"Ошибка инициализации: {e}"
        return

    with _lock:
        st = _state(user_id)
        st.update({
            "running": True, "goal": goal, "step": 0, "max_steps": max_steps,
            "logs": st["logs"] if continue_run else [],
            "final_answer": "", "stop_requested": False,
            "updated": time.time(), "needs_more": False,
        })

    visited: list[str] = []
    started = time.time()
    try:
        if not continue_run:
            try:
                from live_browser import resolve_browse_urls
                start_urls, _extra = resolve_browse_urls(goal)
            except Exception:
                start_urls = []
            start_url = start_urls[0] if start_urls else ""
            if not start_url:
                with _lock:
                    _state(user_id)["final_answer"] = "Не удалось найти страницу для открытия"
                raise RuntimeError("browser open failed")
            r = mb.do_for_user(user_id, "open", url=start_url)
            if not r.get("ok"):
                opened = False
                for alt in start_urls[1:]:
                    r = mb.do_for_user(user_id, "open", url=alt)
                    if r.get("ok"):
                        opened = True
                        start_url = alt
                        break
                if not opened:
                    with _lock:
                        _state(user_id)["final_answer"] = "Не удалось открыть браузер: " + str(r.get("error", ""))
                    raise RuntimeError("browser open failed")

        for step in range(1, max_steps + 1):
            with _lock:
                st = _state(user_id)
                if st["stop_requested"]:
                    break
                st["step"] = step
                st["updated"] = time.time()

            scan = mb.do_for_user(user_id, "scan")
            page_text = scan.get("text", "") or ""
            els = scan.get("elements", []) or []
            url_now = scan.get("url", "") or ""
            try:
                from page_guard import is_challenge_page
                if is_challenge_page(page_text, url=url_now, title=""):
                    nxt = ""
                    try:
                        from live_browser import resolve_browse_urls
                        alts, _ = resolve_browse_urls(goal)
                        for cand in alts:
                            if cand and cand != url_now:
                                nxt = cand
                                break
                    except Exception:
                        nxt = ""
                    if nxt:
                        mb.do_for_user(user_id, "open", url=nxt)
                        with _lock:
                            _state(user_id)["logs"].append("Источник закрыт защитой, открываю следующий результат")
                        continue
                    with _lock:
                        _state(user_id)["final_answer"] = "Страница закрыта защитой от ботов, другой источник не найден."
                    break
            except Exception:
                pass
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
                "Не открывай google.com/search и другие страницы поисковиков. "
                "Если страница — капча или проверка браузера, не решай её: сделай goto на следующий найденный сайт.\n"
                "Если для цели нужен вход, регистрация, оплата или другое действие человека — "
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
                _state(user_id)["logs"].append(f"Шаг {step}: {act.get('thought', '')}")

            action = act.get("action", "done")
            if action == "done":
                with _lock:
                    _state(user_id)["final_answer"] = act.get("answer") or "Задача выполнена."
                break

            try:
                if action == "goto" and act.get("url"):
                    mb.do_for_user(user_id, "open", url=act["url"])
                elif action == "click" and act.get("id") is not None:
                    mb.do_for_user(user_id, "click_id", id=act["id"])
                elif action == "type" and act.get("id") is not None:
                    mb.do_for_user(user_id, "type_id", id=act["id"], text=act.get("text", ""), enter=bool(act.get("enter")))
                elif action == "scroll":
                    mb.do_for_user(user_id, "scroll", dy=700)
            except Exception as e:
                with _lock:
                    _state(user_id)["logs"].append(f"Ошибка действия: {e}")
        else:
            with _lock:
                st = _state(user_id)
                if not st["final_answer"]:
                    st["final_answer"] = ("Достигнут лимит шагов — задача ещё не закончена. "
                                          "Нажми «Продолжить», чтобы агент шёл дальше.")
                    st["needs_more"] = True
    except Exception as e:
        with _lock:
            st = _state(user_id)
            if not st["final_answer"]:
                st["final_answer"] = f"Ошибка агента: {e}"
    finally:
        with _lock:
            st = _state(user_id)
            st["running"] = False
            final = st.get("final_answer", "")
            steps_done = st.get("step", 0)
        try:
            path = activity_path(user_id)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"goal": goal, "steps": steps_done,
                                    "urls": visited[-20:], "final_answer": final,
                                    "ts": started, "user_id": user_id}, ensure_ascii=False) + "\n")
        except Exception:
            pass


def start_for_user(
    user_id: str,
    goal: str,
    max_steps: int = 15,
    continue_run: bool = False,
) -> dict:
    uid = user_id
    with _lock:
        st = _state(uid)
        stale = st["running"] and (time.time() - st.get("updated", 0)) > 120
        if st["running"] and not stale:
            return {"ok": False, "error": "Агент уже работает"}
        if stale:
            st["stop_requested"] = True
            st["running"] = False
    t = threading.Thread(
        target=_run_loop,
        args=(uid, goal, max_steps, continue_run),
        daemon=True,
    )
    t.start()
    return {"ok": True, "message": "Агент запущен", "user_id": uid}


@router.post("/agent/auto-run")
def auto_run(body: AutoRunIn, user: dict = Depends(current_user)):
    return start_for_user(user["id"], body.goal, body.max_steps, body.continue_run)


@router.post("/agent/auto-stop")
def auto_stop(user: dict = Depends(current_user)):
    with _lock:
        _state(user["id"])["stop_requested"] = True
    return {"ok": True}


@router.get("/agent/auto-status")
def auto_status(user: dict = Depends(current_user)):
    with _lock:
        st = _state(user["id"])
        return {
            "running": st["running"],
            "step": st["step"],
            "max_steps": st["max_steps"],
            "goal": st["goal"],
            "logs": st["logs"][-20:],
            "final_answer": st["final_answer"],
            "needs_more": st.get("needs_more", False),
            "user_id": user["id"],
        }


def reset_for_tests() -> None:
    with _lock:
        _states.clear()
