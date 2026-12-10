"""
Ayvia WebSearch — умный поиск в интернете (Google Custom Search -> DuckDuckGo -> Wikipedia)
и глубокое чтение найденных сайтов через Playwright.
"""
from __future__ import annotations
import html as _html
import re
import urllib.parse

import httpx

from ai_backend import chat
from reader import clean_html, fetch_text
from google_tools import google_custom_search

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def _unwrap(url: str) -> str:
    m = re.search(r"[?&]uddg=([^&]+)", url)
    if m:
        return urllib.parse.unquote(m.group(1))
    if url.startswith("//"):
        return "https:" + url
    return url


def _ddg_html(q: str) -> list[dict]:
    r = httpx.post("https://html.duckduckgo.com/html/", data={"q": q},
                   headers=UA, timeout=25, follow_redirects=True)
    out = []
    for m in re.finditer(
            r'result__a[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
            r'(?:result__snippet[^>]*>(.*?)</a>)?', r.text, re.S):
        url = _unwrap(_html.unescape(m.group(1)))
        title = clean_html(m.group(2) or "")
        snip = clean_html(m.group(3) or "")
        if title and url.startswith("http"):
            out.append({"title": title, "url": url, "snippet": snip})
    return out


def _wikipedia(q: str) -> list[dict]:
    r = httpx.get("https://ru.wikipedia.org/w/api.php", headers=UA, timeout=20,
                  params={"action": "opensearch", "search": q, "limit": 5, "format": "json"})
    data = r.json()
    return [{"title": t, "url": u, "snippet": d} for t, d, u in zip(data[1], data[2], data[3])]


def search(query: str, k: int = 6) -> list[dict]:
    # 1. Приоритет — официальный Google Search API (если настроен)
    try:
        g_res = google_custom_search(query, num=k)
        if g_res:
            return g_res[:k]
    except Exception:
        pass
    # 2. Запасные варианты без ключей
    for fn in (_ddg_html, _wikipedia):
        try:
            res = fn(query)
            if res:
                return res[:k]
        except Exception:
            continue
    return []


def answer_web(query: str) -> dict:
    res = search(query)
    if not res:
        return {
            "answer": "Не удалось получить результаты поиска сейчас. Попробуй переформулировать запрос.",
            "sources": [],
        }
    lines = [
        f"{i+1}. {r['title']} — {r['url']}" + (f"\n   {r['snippet']}" if r.get("snippet") else "")
        for i, r in enumerate(res)
    ]
    # топ-результат параллельно открываем в живом браузере — скриншот появится
    # в «Экране ИИ» (в фоне, ответ не тормозит; тихо пропускаем, если нет chromium)
    try:
        import threading
        from live_browser import run_visual_agent
        if res and str(res[0].get("url", "")).startswith("http"):
            threading.Thread(target=run_visual_agent,
                             args=(res[0]["url"], query), daemon=True).start()
    except Exception:
        pass
    pages_context = []
    for item in res[:2]:
        try:
            txt = fetch_text(item["url"], wait_js=True)[:3500]
            if txt:
                pages_context.append(f"--- ИСТОЧНИК: {item['url']} ---\n{txt}")
        except Exception:
            continue

    prompt = (
        "Ответь на вопрос пользователя точно и по делу, опираясь на свежие результаты поиска "
        "и содержимое открытых веб-страниц ниже. Не выдумывай факты.\n\n"
        f"ВОПРОС: {query}\n\nРЕЗУЛЬТАТЫ ПОИСКА:\n" + "\n".join(lines)
        + ("\n\nСОДЕРЖИМОЕ САЙТОВ:\n" + "\n\n".join(pages_context) if pages_context else "")
    )
    try:
        ans = chat([{"role": "user", "content": prompt}], max_tokens=1500)
    except Exception as e:
        ans = f"Нашёл источники, но не смог сформулировать ответ: {e}"
    return {"answer": ans, "sources": res}
