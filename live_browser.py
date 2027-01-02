from __future__ import annotations
"""
Ayvia Live Browser — визуальный браузер-агент (Playwright).
Поиск идёт через локальный search backend, без открытия Google /search.
"""
import base64
import re
import urllib.parse

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from auth_api import current_user
from browser_sessions import screen_path
from page_guard import is_challenge_page

router = APIRouter()

DEFAULT_GOAL = "Изучи сайт, его структуру, дизайн и основные функции"

class BrowseActionIn(BaseModel):
    url: str
    goal: str = DEFAULT_GOAL

_SERVICE_MAP = {
    "youtube": "https://www.youtube.com",
    "yutub": "https://www.youtube.com",
    "ютуб": "https://www.youtube.com",
    "github": "https://github.com",
    "гитхаб": "https://github.com",
    "wikipedia": "https://ru.wikipedia.org",
    "википед": "https://ru.wikipedia.org",
    "wiki": "https://ru.wikipedia.org",
}
_DOMAIN_RE = re.compile(r"((?:[a-z0-9-]+\.)+[a-z]{2,})(/[^\s]*)?", re.I)
_SEARCH_ENGINE_HOSTS = (
    "google.com", "google.", "bing.com", "duckduckgo.com",
    "search.brave.com", "search.yahoo.com", "yandex.ru", "yandex.com",
)


def _is_search_engine_url(url: str) -> bool:
    low = (url or "").lower()
    if "google.com/search" in low or "google.com/sorry" in low:
        return True
    try:
        host = urllib.parse.urlparse(low).hostname or ""
    except Exception:
        host = ""
    if not host:
        return False
    if any(host == h or host.endswith("." + h) or h in host for h in ("google.com",)):
        if "/search" in low or "/sorry" in low:
            return True
    return False


def search_result_urls(query: str, k: int = 6) -> list[str]:
    from websearch import search
    rows = search(query, k=k) or []
    out: list[str] = []
    for row in rows:
        url = str(row.get("url") or "").strip()
        if url.startswith("http") and not _is_search_engine_url(url):
            out.append(url)
    return out


def resolve_browse_urls(raw: str) -> tuple[list[str], str]:
    """Return candidate page URLs and leftover goal text. Never returns a Google SERP."""
    u = (raw or "").strip()
    if not u:
        return [], ""
    if u.startswith(("http://", "https://")):
        if _is_search_engine_url(u):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(u).query).get("q", [""])[0]
            return search_result_urls(q or u), q
        return [u], ""
    low = u.lower()
    m = _DOMAIN_RE.search(low)
    if m:
        return ["https://" + m.group(1) + (m.group(2) or "")], ""
    for key, site in _SERVICE_MAP.items():
        if key in low:
            rest = re.sub(r"\s+", " ", low.replace(key, " ")).strip()
            return [site], rest
    return search_result_urls(u), u


def _resolve_target(raw: str) -> tuple[str, str]:
    urls, extra = resolve_browse_urls(raw)
    if urls:
        return urls[0], extra
    return "", extra


def _blocked_placeholder(user_id: str | None, message: str) -> None:
    if not user_id:
        return
    try:
        from PIL import Image, ImageDraw
        import io
        im = Image.new("RGB", (1366, 820), (18, 20, 28))
        draw = ImageDraw.Draw(im)
        draw.text((24, 24), message[:120], fill=(245, 200, 75))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        screen_path(user_id).write_bytes(buf.getvalue())
    except Exception:
        pass


def run_visual_agent(url: str, goal: str, user_id: str | None = None) -> dict:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return {"ok": False, "error": "Playwright не установлен"}
    candidates, extra = resolve_browse_urls(url)
    if extra and (not goal or goal == DEFAULT_GOAL):
        goal = extra
    if not candidates:
        return {"ok": False, "error": "не удалось найти страницу для открытия"}
    from browser_sessions import stub_enabled
    if stub_enabled():
        target = candidates[0]
        if user_id:
            import manual_browser as mb
            mb.do_for_user(user_id, "open", url=target)
        return {"ok": True, "url": target, "title": target, "goal": goal,
                "steps": [{"step": 1, "action": f"Открыл: {target}"}], "links": [],
                "text": target, "summary": target}
    steps: list[dict] = []
    full_text = ""
    title = ""
    links = []
    target = candidates[0]
    last_error = ""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"])
            context = browser.new_context(viewport={"width": 1366, "height": 820}, locale="ru-RU")
            page = context.new_page()
            opened = False
            for cand in candidates:
                target = cand
                try:
                    page.goto(target, wait_until="domcontentloaded", timeout=30000)
                    page.wait_for_timeout(800)
                except Exception as e:
                    last_error = str(e)
                    continue
                title = page.title() or target
                html = ""
                try:
                    html = page.content() or ""
                except Exception:
                    html = ""
                body_text = ""
                try:
                    body_text = page.evaluate("document.body ? document.body.innerText : ''") or ""
                except Exception:
                    body_text = ""
                if is_challenge_page(html or body_text, url=page.url or target, title=title):
                    try:
                        from websearch import mark_source_blocked
                        host = urllib.parse.urlparse(page.url or target).hostname or "page"
                        mark_source_blocked(host)
                    except Exception:
                        pass
                    last_error = "источник закрыт защитой от ботов"
                    continue
                img1 = page.screenshot(type="jpeg", quality=75)
                if user_id:
                    screen_path(user_id).write_bytes(img1)
                steps.append({"step": 1, "action": f"Открыл: {target}", "title": title})
                page.evaluate("window.scrollBy(0, 750)")
                page.wait_for_timeout(800)
                img2 = page.screenshot(type="jpeg", quality=75)
                if user_id:
                    screen_path(user_id).write_bytes(img2)
                steps.append({"step": 2, "action": "Прокрутил страницу"})
                full_text = body_text
                links = page.evaluate(
                    "Array.from(document.querySelectorAll('a[href]')).slice(0,12)."
                    "map(a => ({text: a.innerText.trim(), href: a.href}))") or []
                opened = True
                break
            browser.close()
            if not opened:
                _blocked_placeholder(user_id, "Страница недоступна: защита от ботов. Открываю другой источник.")
                return {"ok": False, "error": last_error or "все найденные страницы закрыты защитой от ботов"}
    except Exception as e:
        return {"ok": False, "error": f"не удалось открыть сайт: {e}"}
    clean_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()[:6000]
    summary = ""
    try:
        from ai_backend import chat
        summary = chat([
            {"role": "user", "content": f"Задача пользователя: {goal}\n\nСтраница: {title}\nURL: {target}\n\nТекст страницы:\n{clean_text[:3000]}\n\nДай краткий экспертный вывод по задаче."}
        ], max_tokens=400)
    except Exception:
        summary = clean_text[:400]
    return {"ok": True, "url": target, "title": title, "goal": goal,
            "steps": steps, "links": links, "text": clean_text, "summary": summary}

class AgentTaskIn(BaseModel):
    url: str
    goal: str
    max_steps: int = 4

def run_agent_task(url: str, goal: str, max_steps: int = 4, user_id: str | None = None) -> dict:
    # сохраняем старую логику для совместимости
    return run_visual_agent(url, goal, user_id=user_id)

@router.post("/agent/browse")
def api_agent_browse(body: BrowseActionIn, user: dict = Depends(current_user)):
    return run_visual_agent(body.url, body.goal, user_id=user["id"])

@router.post("/agent/task")
def api_agent_task(body: AgentTaskIn, user: dict = Depends(current_user)):
    return run_agent_task(body.url, body.goal, body.max_steps, user_id=user["id"])

@router.get("/agent/screen")
def api_agent_screen(user: dict = Depends(current_user)):
    path = screen_path(user["id"])
    if not path.exists():
        return {"ok": False}
    return {"ok": True, "mime": "image/jpeg",
            "image_b64": base64.b64encode(path.read_bytes()).decode(),
            "ts": path.stat().st_mtime,
            "user_id": user["id"]}
