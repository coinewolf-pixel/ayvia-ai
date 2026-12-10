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
import urllib.parse
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()
SCREEN_PATH = Path("data/agent_screen.jpg")
SCREEN_PATH.parent.mkdir(parents=True, exist_ok=True)


DEFAULT_GOAL = "Изучи сайт, его структуру, дизайн и основные функции"


class BrowseActionIn(BaseModel):
    url: str
    goal: str = DEFAULT_GOAL


# известные сервисы: слово (транслит / рус / англ) -> URL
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
# явный домен вида example.com или youtube.com/watch?v=...
_DOMAIN_RE = re.compile(r"((?:[a-z0-9-]+\.)+[a-z]{2,})(/[^\s]*)?", re.I)


def _resolve_target(raw: str) -> tuple[str, str]:
    """Превращает ввод (готовый URL или живую команду) в (url, доп.цель).
    Никогда не падает на фразе: если ни домена, ни известного сайта нет —
    открывает поиск DuckDuckGo по запросу, а не ERR_INVALID_URL."""
    u = (raw or "").strip()
    if not u:
        return "https://www.google.com", ""
    # 1. уже готовый URL — отдаём как есть
    if u.startswith(("http://", "https://")):
        return u, ""
    low = u.lower()
    # 2. явный домен прямо в строке (example.com, youtube.com/watch...)
    m = _DOMAIN_RE.search(low)
    if m:
        return "https://" + m.group(1) + (m.group(2) or ""), ""
    # 3. известный сервис по слову (ютуб/yutub/youtube, гугл/google, github...)
    for key, site in _SERVICE_MAP.items():
        if key in low:
            rest = re.sub(r"\s+", " ", low.replace(key, " ")).strip()
            return site, rest
    # 4. ни домена, ни известного сайта — ищем запрос в поиске
    return "https://duckduckgo.com/?q=" + urllib.parse.quote_plus(u), ""


def _normalize_url(raw: str) -> str:
    """Совместимость: вернуть только URL без доп.цели."""
    return _resolve_target(raw)[0]


def run_visual_agent(url: str, goal: str) -> dict:
    """Открывает сайт в Playwright, делает скриншоты и собирает текст."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return {"ok": False, "error": "Playwright не установлен. На сервере: "
                                      "pip install playwright && playwright install chromium"}
    target, extra = _resolve_target(url)
    if extra and (not goal or goal == DEFAULT_GOAL):
        goal = extra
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
    return {"ok": True, "url": target, "title": title, "goal": goal,
            "steps": steps, "links": links, "text": clean_text}


class AgentTaskIn(BaseModel):
    url: str
    goal: str
    max_steps: int = 4


def run_agent_task(url: str, goal: str, max_steps: int = 4) -> dict:
    """Агент ДЕЙСТВУЕТ на странице: модель со зрением смотрит на экран + элементы
    и сама выбирает действие (клик/ввод/скролл) шаг за шагом к цели."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return {"ok": False, "error": "Playwright не установлен (playwright install chromium)"}
    import json
    from ai_backend import chat
    max_steps = max(1, min(int(max_steps or 4), 8))
    steps: list[dict] = []
    final_text = ""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = browser.new_context(viewport={"width": 1366, "height": 820}, locale="ru-RU").new_page()
            target, extra = _resolve_target(url)
            if extra and not (goal or "").strip():
                goal = extra
            page.goto(target, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(1200)
            for step in range(1, max_steps + 1):
                els = page.evaluate("""() => {
                    const out=[]; let i=0;
                    document.querySelectorAll('a,button,input,textarea,[role=button]').forEach(e=>{
                        const r=e.getBoundingClientRect();
                        if(r.width<3||r.height<3||r.top<0||i>=25) return;
                        out.push({i:i, tag:e.tagName.toLowerCase(),
                                  text:(e.innerText||e.value||e.placeholder||'').trim().slice(0,60)});
                        e.setAttribute('data-ai-idx', i); i++;
                    });
                    return out;
                }""") or []
                shot = page.screenshot(type="jpeg", quality=70)
                SCREEN_PATH.write_bytes(shot)
                el_list = "\n".join(f"[{e['i']}] {e['tag']}: {e['text']}" for e in els) or "(нет элементов)"
                try:
                    decision = chat([{"role": "user", "content": [
                        {"type": "text", "text":
                            f"ЦЕЛЬ: {goal}\n\nЭлементы на странице:\n{el_list}\n\n"
                            "Посмотри на скриншот и выбери ОДНО следующее действие. "
                            'Ответь ТОЛЬКО JSON: {"action":"click|type|scroll|done","index":номер,"text":"для type"}. '
                            "Если цель достигнута — action=done."},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                                            base64.b64encode(shot).decode()}}]}],
                        vision=True, max_tokens=120)
                except Exception as e:
                    decision = '{"action":"done"}'
                    steps.append({"step": step, "note": f"модель зрения недоступна: {e}"})
                m = re.search(r"\{.*\}", decision, re.S)
                try:
                    act = json.loads(m.group(0)) if m else {"action": "done"}
                except Exception:
                    act = {"action": "done"}
                steps.append({"step": step, "action": act,
                              "screenshot_b64": base64.b64encode(shot).decode()})
                a = act.get("action")
                if a == "done":
                    break
                try:
                    sel = f"[data-ai-idx='{act.get('index')}']"
                    if a == "click":
                        page.click(sel, timeout=5000)
                    elif a == "type":
                        page.fill(sel, str(act.get("text", "")), timeout=5000)
                    elif a == "scroll":
                        page.evaluate("window.scrollBy(0, 700)")
                    page.wait_for_timeout(1500)
                except Exception:
                    pass
            final_text = page.evaluate("document.body ? document.body.innerText : ''") or ""
            browser.close()
    except Exception as e:
        return {"ok": False, "error": f"агент не смог выполнить задачу: {e}", "steps": steps}
    return {"ok": True, "goal": goal, "steps": steps,
            "text": re.sub(r"\n{3,}", "\n\n", final_text).strip()[:5000]}


@router.post("/agent/browse")
def api_agent_browse(body: BrowseActionIn):
    return run_visual_agent(body.url, body.goal)


@router.post("/agent/task")
def api_agent_task(body: AgentTaskIn):
    return run_agent_task(body.url, body.goal, body.max_steps)


@router.get("/agent/screen")
def api_agent_screen():
    if not SCREEN_PATH.exists():
        return {"ok": False}
    return {"ok": True, "mime": "image/jpeg",
            "image_b64": base64.b64encode(SCREEN_PATH.read_bytes()).decode(),
            "ts": SCREEN_PATH.stat().st_mtime}
