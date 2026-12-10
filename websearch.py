"""
Ayvia WebSearch — поиск в интернете без платных ключей.

Берём результаты из DuckDuckGo (два эндпоинта как запас), при неудаче —
Википедия. Затем передаём заголовки/ссылки и текст первого результата
модели, чтобы она дала ответ ПО ФАКТУ и со списком источников.
"""
from __future__ import annotations
import html as _html
import re
import urllib.parse

import httpx

from ai_backend import chat
from reader import clean_html, fetch_text

UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                     "AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/120.0 Safari/537.36")}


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


def _ddg_lite(q: str) -> list[dict]:
    r = httpx.post("https://lite.duckduckgo.com/lite/", data={"q": q},
                   headers=UA, timeout=25, follow_redirects=True)
    out = []
    for m in re.finditer(r'<a[^>]*class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                         r.text, re.S):
        url = _unwrap(_html.unescape(m.group(1)))
        title = clean_html(m.group(2))
        if title and url.startswith("http"):
            out.append({"title": title, "url": url, "snippet": ""})
    return out


def _wikipedia(q: str) -> list[dict]:
    r = httpx.get("https://ru.wikipedia.org/w/api.php", headers=UA, timeout=20,
                  params={"action": "opensearch", "search": q, "limit": 5, "format": "json"})
    data = r.json()
    titles, _desc, urls = data[1], data[2], data[3]
    return [{"title": t, "url": u, "snippet": d}
            for t, d, u in zip(titles, _desc, urls)]


def search(query: str, k: int = 6) -> list[dict]:
    for fn in (_ddg_html, _ddg_lite, _wikipedia):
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
        return {"answer": "Не удалось получить результаты поиска сейчас. "
                          "Попробуй переформулировать запрос.", "sources": []}
    lines = [f"{i+1}. {r['title']} — {r['url']}"
             + (f"\n   {r['snippet']}" if r.get("snippet") else "")
             for i, r in enumerate(res)]
    page = ""
    try:
        page = fetch_text(res[0]["url"])[:4000]
    except Exception:
        pass
    prompt = (
        "Ответь на вопрос пользователя кратко и точно, опираясь на свежие "
        "результаты поиска ниже. Не выдумывай; если данных мало — так и скажи. "
        "В конце не перечисляй ссылки — их покажут отдельно.\n\n"
        f"ВОПРОС: {query}\n\nРЕЗУЛЬТАТЫ ПОИСКА:\n" + "\n".join(lines)
        + (f"\n\nТЕКСТ ПЕРВОГО ИСТОЧНИКА:\n{page}" if page else ""))
    try:
        ans = chat([{"role": "user", "content": prompt}], max_tokens=1200)
    except Exception as e:
        ans = f"Нашёл источники, но не смог сформулировать ответ: {e}"
    return {"answer": ans, "sources": res}
