from __future__ import annotations
"""
Ayvia Manual Browser — ручное управление живым браузером с «Экрана ИИ».

Пользователь сам открывает сайт, кликает прямо по картинке экрана и печатает —
удобно там, где автономный агент не может (проверка Cloudflare, регистрация,
вход, капча). Браузер держится постоянно в отдельном потоке (Playwright sync),
команды идут через очередь. Скриншот пишется в тот же data/agent_screen.jpg,
что показывает виджет.
"""
import queue
import threading
import time
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()
SCREEN_PATH = Path("data/agent_screen.jpg")
SCREEN_PATH.parent.mkdir(parents=True, exist_ok=True)
VIEW_W, VIEW_H = 1366, 820

# JS: собрать до 35 видимых интерактивных элементов и пометить их data-ayvia-id
_SCAN_JS = """() => {
    const out = []; let i = 0;
    document.querySelectorAll('a,button,input,textarea,[role=button]').forEach(e => {
        const r = e.getBoundingClientRect();
        if (r.width < 4 || r.height < 4 || r.top < -20 || i >= 35) return;
        out.push({ id: i, tag: e.tagName.toLowerCase(),
            text: (e.innerText || e.value || e.placeholder || e.getAttribute('aria-label') || '').trim().slice(0, 80) });
        e.setAttribute('data-ayvia-id', i);
        i++;
    });
    return out;
}"""

_cmd_q: "queue.Queue" = queue.Queue()
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()
_alive = False


def _snap(page) -> None:
    try:
        SCREEN_PATH.write_bytes(page.screenshot(type="jpeg", quality=70))
    except Exception:
        pass


def _worker_loop() -> None:
    global _alive
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        _alive = False
        return
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True,
                                        args=["--no-sandbox", "--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"])
            page = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H},
                                       locale="ru-RU").new_page()
            page.goto("https://www.google.com", wait_until="domcontentloaded", timeout=25000)
            _snap(page)
            while True:
                cmd = _cmd_q.get()
                op = cmd.get("op")
                if op == "close":
                    cmd["done"].set()
                    break
                try:
                    if op == "open":
                        page.goto(cmd["url"], wait_until="domcontentloaded", timeout=25000)
                    elif op == "click":
                        page.mouse.click(cmd["x"], cmd["y"])
                    elif op == "click_id":
                        page.locator(f'[data-ayvia-id="{cmd["id"]}"]').click(timeout=6000)
                    elif op == "type":
                        if cmd.get("text"):
                            page.keyboard.type(str(cmd["text"]))
                        if cmd.get("enter"):
                            page.keyboard.press("Enter")
                    elif op == "type_id":
                        loc = page.locator(f'[data-ayvia-id="{cmd["id"]}"]')
                        try:
                            loc.fill(str(cmd.get("text", "")), timeout=6000)
                            if cmd.get("enter"):
                                loc.press("Enter")
                        except Exception:
                            loc.click(timeout=5000)
                    elif op == "scroll":
                        page.mouse.wheel(0, int(cmd.get("dy", 600)))
                    elif op == "back":
                        page.go_back(timeout=15000)
                    elif op == "scan":
                        try:
                            cmd["result"]["text"] = (page.evaluate(
                                "document.body ? document.body.innerText : ''") or "")[:2500]
                        except Exception:
                            cmd["result"]["text"] = ""
                        try:
                            cmd["result"]["elements"] = page.evaluate(_SCAN_JS) or []
                        except Exception:
                            cmd["result"]["elements"] = []
                        cmd["result"]["url"] = page.url
                    _wait = 2500 if op == "open" else (1500 if op in ("click", "click_id", "type", "type_id") else 800)
                    page.wait_for_timeout(_wait)
                    _snap(page)
                    cmd["result"]["ok"] = True
                except Exception as e:
                    cmd["result"]["ok"] = False
                    cmd["result"]["error"] = str(e)
                finally:
                    cmd["done"].set()
            browser.close()
    except Exception:
        pass
    finally:
        _alive = False


def _ensure() -> bool:
    global _worker, _alive
    with _worker_lock:
        if _alive and _worker and _worker.is_alive():
            return True
        try:
            import playwright  # noqa: F401
        except Exception:
            return False
        _alive = True
        _worker = threading.Thread(target=_worker_loop, daemon=True)
        _worker.start()
        time.sleep(1.5)  # дать браузеру подняться
        return True


def _do(op: str, **kw) -> dict:
    if not _ensure():
        return {"ok": False, "error": "Playwright не установлен (playwright install chromium)"}
    ev = threading.Event()
    res: dict = {}
    _cmd_q.put({"op": op, "done": ev, "result": res, **kw})
    if not ev.wait(timeout=45):
        return {"ok": False, "error": "таймаут действия"}
    return res or {"ok": True}


class OpenIn(BaseModel):
    url: str


class ClickIn(BaseModel):
    x: float
    y: float


class TypeIn(BaseModel):
    text: str = ""
    enter: bool = False


class ScrollIn(BaseModel):
    dy: int = 600


@router.post("/manual/open")
def manual_open(body: OpenIn):
    try:
        from live_browser import _resolve_target
        url = _resolve_target(body.url)[0]
    except Exception:
        url = body.url if body.url.startswith("http") else "https://" + body.url
    return _do("open", url=url)


@router.post("/manual/click")
def manual_click(body: ClickIn):
    return _do("click", x=max(0.0, min(float(VIEW_W), body.x)),
               y=max(0.0, min(float(VIEW_H), body.y)))


@router.post("/manual/type")
def manual_type(body: TypeIn):
    return _do("type", text=body.text, enter=body.enter)


@router.post("/manual/scroll")
def manual_scroll(body: ScrollIn):
    return _do("scroll", dy=body.dy)


@router.post("/manual/back")
def manual_back():
    return _do("back")


@router.post("/manual/close")
def manual_close():
    return _do("close")
