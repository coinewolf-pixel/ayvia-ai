from __future__ import annotations
"""
Ayvia Manual Browser — ручное управление живым браузером с «Экрана ИИ».

Каждый авторизованный user_id получает свой Playwright BrowserContext
(свои cookies, страница, скриншот). Общей глобальной страницы нет.
Простаивающие контексты закрываются, чтобы 32 GB RAM не раздувались.
"""
import io
import queue
import threading
import time

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from auth_api import current_user
from browser_sessions import idle_seconds, max_sessions, screen_path, stub_enabled

router = APIRouter()
VIEW_W, VIEW_H = 1366, 820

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
_ready = threading.Event()
_start_error = ""

# Test/stub sessions: user_id -> {url, typed, clicks, last_used}
_stub_sessions: dict[str, dict] = {}
_stub_lock = threading.Lock()


def _uid(user: dict | str) -> str:
    if isinstance(user, dict):
        return str(user.get("id") or "")
    return str(user or "")


def _stub_jpeg(user_id: str, url: str, extra: str = "") -> bytes:
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (VIEW_W, VIEW_H), (18, 20, 28))
    draw = ImageDraw.Draw(im)
    draw.text((24, 24), f"user={user_id}", fill=(245, 200, 75))
    draw.text((24, 48), f"url={url}", fill=(220, 220, 230))
    if extra:
        draw.text((24, 72), extra[:80], fill=(180, 190, 210))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def _write_screen(user_id: str, data: bytes) -> None:
    path = screen_path(user_id)
    path.write_bytes(data)


def _snap(user_id: str, page) -> None:
    try:
        _write_screen(user_id, page.screenshot(type="jpeg", quality=70))
    except Exception:
        pass


def _stub_session(user_id: str) -> dict:
    with _stub_lock:
        sess = _stub_sessions.get(user_id)
        if sess is None:
            sess = {
                "url": "about:blank",
                "typed": "",
                "clicks": [],
                "last_used": time.time(),
            }
            _stub_sessions[user_id] = sess
        sess["last_used"] = time.time()
        return sess


def _stub_reap() -> None:
    now = time.time()
    idle = idle_seconds()
    with _stub_lock:
        dead = [uid for uid, s in _stub_sessions.items() if now - float(s.get("last_used") or 0) > idle]
        for uid in dead:
            _stub_sessions.pop(uid, None)
            try:
                screen_path(uid).unlink(missing_ok=True)
            except Exception:
                pass
        if len(_stub_sessions) > max_sessions():
            oldest = sorted(_stub_sessions.items(), key=lambda kv: float(kv[1].get("last_used") or 0))
            for uid, _ in oldest[: max(0, len(_stub_sessions) - max_sessions())]:
                _stub_sessions.pop(uid, None)


def _stub_do(user_id: str, op: str, **kw) -> dict:
    _stub_reap()
    if op == "close":
        with _stub_lock:
            _stub_sessions.pop(user_id, None)
        try:
            screen_path(user_id).unlink(missing_ok=True)
        except Exception:
            pass
        return {"ok": True}
    sess = _stub_session(user_id)
    if op == "open":
        sess["url"] = str(kw.get("url") or sess["url"])
    elif op == "click":
        sess["clicks"].append((kw.get("x"), kw.get("y")))
    elif op == "click_id":
        sess["clicks"].append(("id", kw.get("id")))
    elif op in ("type", "type_id"):
        sess["typed"] = str(kw.get("text") or "")
    elif op == "scroll":
        sess["scroll"] = int(kw.get("dy") or 0)
    elif op == "back":
        sess["url"] = sess.get("prev_url") or sess["url"]
    extra = f"typed={sess.get('typed') or ''}"
    _write_screen(user_id, _stub_jpeg(user_id, sess["url"], extra))
    if op == "scan":
        return {
            "ok": True,
            "text": f"{sess['url']} {sess.get('typed') or ''}".strip(),
            "elements": [],
            "url": sess["url"],
        }
    return {"ok": True, "url": sess["url"]}


def _ensure_page(browser, pages: dict, user_id: str):
    slot = pages.get(user_id)
    if slot and slot.get("page"):
        slot["last_used"] = time.time()
        return slot["page"]
    context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H}, locale="ru-RU")
    page = context.new_page()
    try:
        page.goto("about:blank", wait_until="domcontentloaded", timeout=10000)
    except Exception:
        pass
    pages[user_id] = {"context": context, "page": page, "last_used": time.time()}
    _snap(user_id, page)
    return page


def _close_slot(pages: dict, user_id: str) -> None:
    slot = pages.pop(user_id, None)
    if not slot:
        return
    try:
        slot["context"].close()
    except Exception:
        pass


def _reap_pages(pages: dict) -> None:
    now = time.time()
    idle = idle_seconds()
    for uid, slot in list(pages.items()):
        if now - float(slot.get("last_used") or 0) > idle:
            _close_slot(pages, uid)
    if len(pages) > max_sessions():
        oldest = sorted(pages.items(), key=lambda kv: float(kv[1].get("last_used") or 0))
        for uid, _ in oldest[: max(0, len(pages) - max_sessions())]:
            _close_slot(pages, uid)


def _page_blocked(page) -> bool:
    try:
        from page_guard import is_challenge_page
        title = ""
        html = ""
        text = ""
        try:
            title = page.title() or ""
        except Exception:
            title = ""
        try:
            html = page.content() or ""
        except Exception:
            html = ""
        try:
            text = page.evaluate("document.body ? document.body.innerText : ''") or ""
        except Exception:
            text = ""
        return is_challenge_page(html or text, url=page.url or "", title=title)
    except Exception:
        return False


def _apply(page, cmd: dict) -> None:
    op = cmd.get("op")
    if op == "open":
        page.goto(cmd["url"], wait_until="domcontentloaded", timeout=25000)
        if _page_blocked(page):
            try:
                from websearch import mark_source_blocked
                import urllib.parse
                host = urllib.parse.urlparse(page.url or cmd["url"]).hostname or "page"
                mark_source_blocked(host)
            except Exception:
                pass
            try:
                page.goto("about:blank", wait_until="domcontentloaded", timeout=8000)
            except Exception:
                pass
            raise RuntimeError("страница закрыта защитой от ботов")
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


def _worker_loop() -> None:
    global _alive, _start_error
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        _start_error = f"Playwright не установлен: {e}"
        _alive = False
        _ready.set()
        return
    pages: dict = {}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"],
            )
            _ready.set()
            while True:
                try:
                    cmd = _cmd_q.get(timeout=15)
                except queue.Empty:
                    _reap_pages(pages)
                    continue
                op = cmd.get("op")
                if op == "shutdown":
                    cmd["done"].set()
                    break
                user_id = str(cmd.get("user_id") or "")
                try:
                    if not user_id:
                        raise RuntimeError("нет user_id")
                    if op == "close":
                        _close_slot(pages, user_id)
                        try:
                            screen_path(user_id).unlink(missing_ok=True)
                        except Exception:
                            pass
                        cmd["result"]["ok"] = True
                    else:
                        page = _ensure_page(browser, pages, user_id)
                        _apply(page, cmd)
                        wait = 2500 if op == "open" else (1500 if op in ("click", "click_id", "type", "type_id") else 800)
                        page.wait_for_timeout(wait)
                        pages[user_id]["last_used"] = time.time()
                        if _page_blocked(page):
                            try:
                                page.goto("about:blank", wait_until="domcontentloaded", timeout=8000)
                            except Exception:
                                pass
                            _snap(user_id, page)
                            cmd["result"]["ok"] = False
                            cmd["result"]["error"] = "страница закрыта защитой от ботов"
                            cmd["result"]["blocked"] = True
                        else:
                            _snap(user_id, page)
                            cmd["result"]["ok"] = True
                    _reap_pages(pages)
                except Exception as e:
                    cmd["result"]["ok"] = False
                    cmd["result"]["error"] = str(e)
                finally:
                    cmd["done"].set()
            for uid in list(pages):
                _close_slot(pages, uid)
            browser.close()
    except Exception as e:
        _start_error = f"не удалось запустить браузер: {e}"
    finally:
        _alive = False
        _ready.set()


def _ensure() -> bool:
    global _worker, _alive, _start_error
    with _worker_lock:
        if _alive and _worker and _worker.is_alive():
            return True
        try:
            import playwright  # noqa: F401
        except Exception:
            return False
        _alive = True
        _ready.clear()
        _start_error = ""
        _worker = threading.Thread(target=_worker_loop, daemon=True, name="ayvia-manual-browser")
        _worker.start()
        _ready.wait(timeout=25)
        if not _alive or _start_error:
            return False
        return True


def do_for_user(user_id: str, op: str, **kw) -> dict:
    uid = (user_id or "").strip()
    if not uid:
        return {"ok": False, "error": "нужна авторизация"}
    if stub_enabled():
        return _stub_do(uid, op, **kw)
    if not _ensure():
        return {"ok": False, "error": _start_error or "Playwright не установлен (playwright install chromium)"}
    ev = threading.Event()
    res: dict = {}
    _cmd_q.put({"op": op, "user_id": uid, "done": ev, "result": res, **kw})
    if not ev.wait(timeout=45):
        return {"ok": False, "error": "таймаут действия"}
    return res or {"ok": True}


def _do(op: str, **kw) -> dict:
    """Совместимость: без user_id действие запрещено, общей сессии больше нет."""
    user_id = str(kw.pop("user_id", "") or "")
    return do_for_user(user_id, op, **kw)


def reset_for_tests() -> None:
    with _stub_lock:
        _stub_sessions.clear()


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
def manual_open(body: OpenIn, user: dict = Depends(current_user)):
    urls: list[str] = []
    try:
        from live_browser import resolve_browse_urls
        urls, _extra = resolve_browse_urls(body.url)
        url = urls[0] if urls else ""
    except Exception:
        url = body.url if body.url.startswith("http") else "https://" + body.url
        urls = [url] if url else []
    if not url:
        return {"ok": False, "error": "не удалось найти страницу для открытия"}
    last = {"ok": False, "error": "не удалось открыть страницу"}
    candidates = urls if urls else [url]
    for cand in candidates:
        last = do_for_user(_uid(user), "open", url=cand)
        if last.get("ok") and not last.get("blocked"):
            return last
    return last


@router.post("/manual/click")
def manual_click(body: ClickIn, user: dict = Depends(current_user)):
    return do_for_user(
        _uid(user),
        "click",
        x=max(0.0, min(float(VIEW_W), body.x)),
        y=max(0.0, min(float(VIEW_H), body.y)),
    )


@router.post("/manual/type")
def manual_type(body: TypeIn, user: dict = Depends(current_user)):
    return do_for_user(_uid(user), "type", text=body.text, enter=body.enter)


@router.post("/manual/scroll")
def manual_scroll(body: ScrollIn, user: dict = Depends(current_user)):
    return do_for_user(_uid(user), "scroll", dy=body.dy)


@router.post("/manual/back")
def manual_back(user: dict = Depends(current_user)):
    return do_for_user(_uid(user), "back")


@router.post("/manual/close")
def manual_close(user: dict = Depends(current_user)):
    return do_for_user(_uid(user), "close")


def current_url(user_id: str) -> str:
    if stub_enabled():
        sess = _stub_sessions.get(user_id) or {}
        return str(sess.get("url") or "")
    return ""
