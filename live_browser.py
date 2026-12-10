from __future__ import annotations
"""
Ayvia Live Browser — визуальный браузер-агент (Playwright): открывает сайт,
делает пошаговые скриншоты, собирает текст и ссылки. Предложено 2-м ИИ,
интегрировано в ayvia-ai. Требует установленного chromium:
    playwright install chromium
Если браузер не установлен — эндпоинт вернёт {"ok": false, "error": ...},
сервер при этом не падает (импорт playwright ленивый).
"""
import base64
import re
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()
SCREEN_PATH = Path("data/agent_screen.jpg")
SCREEN_PATH.parent.mkdir(parents=True, exist_ok=True)


class BrowseActionIn(BaseModel):
    url: str
    goal: str = "Изучи сайт, его структуру, дизайн и основные функции"


def _normalize_url(raw: str) -> str:
    u = (raw or "").strip()
    if not u.startswith(("http://", "https://")):
        u = "https://" + u
    return u


def run_visual_agent(url: str, goal: str) -> dict:
    """Открывает сайт в Playwright, делает скриншоты и собирает текст."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return {"ok": False, "error": "Playwright не установлен. На сервере: "
                                      "pip install playwright && playwright install chromium"}
    target = _normalize_url(url)
    steps: list[dict] = []
    full_text = ""
    title = ""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            context = browser.new_context(viewport={"width": 1366, "height": 820}, locale="ru-RU")
            page = context.new_page()
            page.goto(target, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(1500)
            title = page.title() or target
            img1 = page.screenshot(type="jpeg", quality=75)
            SCREEN_PATH.write_bytes(img1)
            steps.append({"step": 1, "action": f"Открыл страницу: {target}",
                          "title": title, "screenshot_b64": base64.b64encode(img1).decode()})
            page.evaluate("window.scrollBy(0, 750)")
            page.wait_for_timeout(1200)
            img2 = page.screenshot(type="jpeg", quality=75)
            SCREEN_PATH.write_bytes(img2)
            steps.append({"step": 2, "action": "Прокрутил страницу и дождался JS-элементов",
                          "screenshot_b64": base64.b64encode(img2).decode()})
            full_text = page.evaluate("document.body ? document.body.innerText : ''") or ""
            links = page.evaluate(
                "Array.from(document.querySelectorAll('a[href]')).slice(0,15)."
                "map(a => ({text: a.innerText.trim(), href: a.href}))") or []
            browser.close()
    except Exception as e:
        return {"ok": False, "error": f"не удалось открыть сайт: {e}"}
    clean_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()[:8000]
    return {"ok": True, "url": target, "title": title,
            "steps": steps, "links": links, "text": clean_text}


@router.post("/agent/browse")
def api_agent_browse(body: BrowseActionIn):
    return run_visual_agent(body.url, body.goal)


@router.get("/agent/screen")
def api_agent_screen():
    if not SCREEN_PATH.exists():
        return {"ok": False}
    return {"ok": True, "mime": "image/jpeg",
            "image_b64": base64.b64encode(SCREEN_PATH.read_bytes()).decode(),
            "ts": SCREEN_PATH.stat().st_mtime}
