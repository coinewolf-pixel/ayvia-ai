from __future__ import annotations
"""
Ayvia Live Browser — визуальный браузер-агент (Playwright).
"""
import base64
import re
import urllib.parse

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from auth_api import current_user
from browser_sessions import screen_path

router = APIRouter()

DEFAULT_GOAL = "Изучи сайт, его структуру, дизайн и основные функции"

class BrowseActionIn(BaseModel):
    url: str
    goal: str = DEFAULT_GOAL

_SERVICE_MAP = {
    "youtube": "https://www.youtube.com",
    "yutub": "https://www.youtube.com",
    "ютуб": "https://www.youtube.com",
    "google": "https://www.google.com",
    "гугл": "https://www.google.com",
    "github": "https://github.com",
    "гитхаб": "https://github.com",
    "wikipedia": "https://ru.wikipedia.org",
    "википед": "https://ru.wikipedia.org",
    "wiki": "https://ru.wikipedia.org",
}
_DOMAIN_RE = re.compile(r"((?:[a-z0-9-]+\.)+[a-z]{2,})(/[^\s]*)?", re.I)

def _resolve_target(raw: str) -> tuple[str, str]:
    u = (raw or "").strip()
    if not u:
        return "https://www.google.com", ""
    if u.startswith(("http://", "https://")):
        return u, ""
    low = u.lower()
    m = _DOMAIN_RE.search(low)
    if m:
        return "https://" + m.group(1) + (m.group(2) or ""), ""
    for key, site in _SERVICE_MAP.items():
        if key in low:
            rest = re.sub(r"\s+", " ", low.replace(key, " ")).strip()
            return site, rest
    # нет домена и известного сайта — ищем в Google (с сервера он работает, в отличие от DuckDuckGo)
    return "https://www.google.com/search?hl=ru&q=" + urllib.parse.quote_plus(u), ""

def run_visual_agent(url: str, goal: str, user_id: str | None = None) -> dict:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return {"ok": False, "error": "Playwright не установлен"}
    target, extra = _resolve_target(url)
    if extra and (not goal or goal == DEFAULT_GOAL):
        goal = extra
    from browser_sessions import stub_enabled
    if stub_enabled():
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
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"])
            context = browser.new_context(viewport={"width": 1366, "height": 820}, locale="ru-RU")
            page = context.new_page()
            page.goto(target, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(1500)
            title = page.title() or target
            img1 = page.screenshot(type="jpeg", quality=75)
            if user_id:
                screen_path(user_id).write_bytes(img1)
            steps.append({"step": 1, "action": f"Открыл: {target}", "title": title})
            page.evaluate("window.scrollBy(0, 750)")
            page.wait_for_timeout(1200)
            img2 = page.screenshot(type="jpeg", quality=75)
            if user_id:
                screen_path(user_id).write_bytes(img2)
            steps.append({"step": 2, "action": "Прокрутил страницу"})
            full_text = page.evaluate("document.body ? document.body.innerText : ''") or ""
            links = page.evaluate(
                "Array.from(document.querySelectorAll('a[href]')).slice(0,12)."
                "map(a => ({text: a.innerText.trim(), href: a.href}))") or []
            browser.close()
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
