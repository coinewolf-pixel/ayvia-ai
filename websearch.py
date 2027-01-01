from __future__ import annotations
"""
Ayvia WebSearch — поиск в интернете без платных ключей.

ВАЖНО: answer_web возвращает СЛОВАРЬ {"answer": str, "sources": list} — этого ждут
server.py (/search, /assistant) и виджет. НЕ менять контракт на строку!

Источники: DuckDuckGo (html + lite) с запасом на Википедию. Топ-результат
параллельно открывается в живом браузере (скриншот в «Экране ИИ»).
"""
import html as _html
import os
import re
import urllib.parse

import httpx

from ai_backend import chat
from reader import clean_html

UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}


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
    for m in re.finditer(r'result__a[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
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
    for m in re.finditer(r'<a[^>]*class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', r.text, re.S):
        url = _unwrap(_html.unescape(m.group(1)))
        title = clean_html(m.group(2))
        if title and url.startswith("http"):
            out.append({"title": title, "url": url, "snippet": ""})
    return out


def _wikipedia(q: str) -> list[dict]:
    r = httpx.get("https://ru.wikipedia.org/w/api.php", headers=UA, timeout=20,
                  params={"action": "opensearch", "search": q, "limit": 5, "format": "json"})
    d = r.json()
    return [{"title": t, "url": u, "snippet": de} for t, de, u in zip(d[1], d[2], d[3])]


def _brave(q: str) -> list[dict]:
    """Brave Search API — надёжный поиск с сервера (нужен бесплатный ключ в BRAVE_KEY)."""
    key = os.getenv("BRAVE_KEY", "").strip()
    if not key:
        return []
    r = httpx.get("https://api.search.brave.com/res/v1/web/search",
                  params={"q": q, "count": 6},
                  headers={"X-Subscription-Token": key, "Accept": "application/json"},
                  timeout=20)
    r.raise_for_status()
    out = []
    for item in (r.json().get("web", {}) or {}).get("results", [])[:6]:
        url = item.get("url", "")
        title = item.get("title", "")
        if url.startswith("http") and title:
            out.append({"title": title, "url": url, "snippet": item.get("description", "")})
    return out


def _bing_httpx(q: str) -> list[dict]:
    r = httpx.get("https://www.bing.com/search", params={"q": q, "setlang": "ru"},
                  headers=UA, timeout=20, follow_redirects=True)
    out = []
    for m in re.finditer(r'<li class="b_algo".*?<h2>\s*<a [^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                         r.text, re.S):
        url = m.group(1)
        title = _html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
        if url.startswith("http") and title:
            out.append({"title": title, "url": url, "snippet": ""})
    return out


def _bing_browser(q: str) -> list[dict]:
    from browser import fetch_page_sync
    data = fetch_page_sync("https://www.bing.com/search?q=" + urllib.parse.quote(q), wait_js=True)
    out: list[dict] = []
    seen = set()
    for link in data.get("links", []):
        href = link.get("href", "")
        text = (link.get("text") or "").strip()
        if not href.startswith("http"):
            continue
        if any(b in href for b in ("bing.com", "microsoft.com", "msn.com", "go.microsoft")):
            continue
        if href in seen or len(text) < 5:
            continue
        seen.add(href)
        out.append({"title": text, "url": href, "snippet": ""})
        if len(out) >= 6:
            break
    return out


def _google_browser(q: str) -> list[dict]:
    from browser import fetch_page_sync
    data = fetch_page_sync("https://www.google.com/search?hl=ru&q=" + urllib.parse.quote(q), wait_js=True)
    out: list[dict] = []
    seen = set()
    skip = ("google.com", "google.", "gstatic.", "accounts.google", "policies.google",
            "support.google", "/search?", "youtube.com/redirect")
    for link in data.get("links", []):
        href = link.get("href", "")
        text = (link.get("text") or "").strip()
        if not href.startswith("http") or any(s in href for s in skip):
            continue
        if href in seen or len(text) < 5:
            continue
        seen.add(href)
        out.append({"title": text, "url": href, "snippet": ""})
        if len(out) >= 6:
            break
    return out


def _browser_search(q: str) -> list[dict]:
    """Запасной поиск через настоящий браузер (Playwright): DuckDuckGo часто
    не отдаёт результаты на простой HTTP-запрос, а страницу выдачи браузер
    открывает нормально. Это обычный просмотр выдачи, без обхода защиты."""
    try:
        from browser import fetch_page_sync
        u = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(q)
        data = fetch_page_sync(u, wait_js=True)
        out: list[dict] = []
        seen = set()
        for link in data.get("links", []):
            href = _unwrap(link.get("href", ""))
            text = (link.get("text") or "").strip()
            if not href.startswith("http") or "duckduckgo.com" in href:
                continue
            if href in seen or len(text) < 3:
                continue
            seen.add(href)
            out.append({"title": text, "url": href, "snippet": ""})
            if len(out) >= 6:
                break
        return out
    except Exception:
        return []


def _ddg_api(q: str) -> list[dict]:
    r = httpx.get(
        "https://api.duckduckgo.com/",
        params={"q": q, "format": "json", "no_html": 1, "skip_disambig": 1},
        headers=UA,
        timeout=8,
        follow_redirects=True,
    )
    r.raise_for_status()
    data = r.json() if r.content else {}
    out: list[dict] = []
    abstract = (data.get("AbstractText") or "").strip()
    abs_url = (data.get("AbstractURL") or "").strip()
    heading = (data.get("Heading") or q).strip()
    if abstract and abs_url.startswith("http"):
        out.append({"title": heading or q, "url": abs_url, "snippet": abstract})
    for item in data.get("RelatedTopics") or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("FirstURL") or "")
        text = str(item.get("Text") or "").strip()
        if url.startswith("http") and text:
            out.append({"title": text[:90], "url": url, "snippet": text})
        if len(out) >= 6:
            break
    return out


def _call_with_timeout(fn, query: str, timeout: float) -> list[dict]:
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(fn, query)
        try:
            return fut.result(timeout=timeout) or []
        except Exception:
            return []


def search(query: str, k: int = 6) -> list[dict]:
    q = (query or "").strip()
    if not q:
        return []
    # Сначала быстрые HTTP-источники с жёстким бюджетом, без зависания Playwright.
    for fn, budget in (
        (_brave, 8.0),
        (_ddg_api, 8.0),
        (_wikipedia, 8.0),
        (_ddg_lite, 10.0),
        (_ddg_html, 10.0),
        (_bing_httpx, 10.0),
    ):
        res = _call_with_timeout(fn, q, budget)
        if res:
            return res[:k]
    if (os.getenv("AYVIA_BROWSER_STUB") or "").strip() in {"1", "true", "yes"}:
        return []
    if (os.getenv("AYVIA_SEARCH_BROWSER") or "0").strip() not in {"1", "true", "yes"}:
        return []
    for fn in (_google_browser, _bing_browser, _browser_search):
        res = _call_with_timeout(fn, q, 12.0)
        if res:
            return res[:k]
    return []


def search_available() -> dict:
    try:
        res = _call_with_timeout(_wikipedia, "Ayvia", 3.0)
        if res:
            return {"ok": True, "engine": "wikipedia"}
    except Exception as e:
        return {"ok": False, "error": str(e)[:120]}
    try:
        res = _call_with_timeout(_ddg_api, "news", 3.0)
        if res:
            return {"ok": True, "engine": "duckduckgo"}
    except Exception as e:
        return {"ok": False, "error": str(e)[:120]}
    return {"ok": False, "error": "поисковые источники не ответили"}


def answer_web(query: str, user_id: str | None = None) -> dict:
    res = search(query)
    if not res:
        return {"answer": "Не удалось получить результаты поиска сейчас. "
                          "Попробуй переформулировать запрос.", "sources": []}
    lines = [f"{i+1}. {r['title']} — {r['url']}" + (f"\n   {r['snippet']}" if r.get("snippet") else "")
             for i, r in enumerate(res)]
    pages = []
    for item in res[:2]:
        try:
            page = httpx.get(item["url"], headers=UA, timeout=8, follow_redirects=True)
            txt = clean_html(page.text or "")[:3500]
            if txt:
                pages.append(f"--- ИСТОЧНИК: {item['url']} ---\n{txt}")
        except Exception:
            continue
    prompt = (
        "Ответь на вопрос пользователя точно и по делу, опираясь на свежие результаты поиска "
        "и содержимое страниц ниже. Не выдумывай факты. Ссылки в конце не перечисляй — их покажут отдельно.\n\n"
        f"ВОПРОС: {query}\n\nРЕЗУЛЬТАТЫ ПОИСКА:\n" + "\n".join(lines)
        + ("\n\nСОДЕРЖИМОЕ САЙТОВ:\n" + "\n\n".join(pages) if pages else ""))
    try:
        ans = chat([{"role": "user", "content": prompt}], max_tokens=1500)
    except Exception as e:
        ans = f"Нашёл источники, но не смог сформулировать ответ: {e}"
    return {"answer": ans, "sources": res}
