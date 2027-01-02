from __future__ import annotations
"""
Ayvia WebSearch — поиск в интернете без платных ключей.

ВАЖНО: answer_web возвращает СЛОВАРЬ {"answer": str, "sources": list} — этого ждут
server.py (/search, /assistant) и виджет. НЕ менять контракт на строку!

Основной источник: локальный SearXNG (SEARXNG_URL, по умолчанию http://127.0.0.1:8888).
Если SearXNG недоступен — параллельный запас: DuckDuckGo HTML, Bing HTML, Brave HTML.
Страницы Google /search не открываются.
"""
import html as _html
import os
import re
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from ai_backend import chat
from page_guard import is_challenge_page
from reader import clean_html

UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}

_CACHE_TTL = 50.0
_COOLDOWN_SEC = 180.0
_SOURCE_TIMEOUT = 5.0
_SEARX_TIMEOUT = 5.0

_cache: dict[tuple[str, int], tuple[float, list[dict]]] = {}
_blocked_until: dict[str, float] = {}
_lock = threading.Lock()


def searxng_url() -> str:
    return (os.getenv("SEARXNG_URL") or "http://127.0.0.1:8888").rstrip("/")


def reset_for_tests() -> None:
    with _lock:
        _cache.clear()
        _blocked_until.clear()


def _unwrap(url: str) -> str:
    m = re.search(r"[?&]uddg=([^&]+)", url)
    if m:
        return urllib.parse.unquote(m.group(1))
    if url.startswith("//"):
        return "https:" + url
    return url


def _source_blocked(name: str) -> bool:
    with _lock:
        until = float(_blocked_until.get(name) or 0)
    return until > time.time()


def mark_source_blocked(name: str, seconds: float | None = None) -> None:
    with _lock:
        _blocked_until[name] = time.time() + float(seconds if seconds is not None else _COOLDOWN_SEC)


def _cache_get(query: str, k: int) -> list[dict] | None:
    key = (query, k)
    with _lock:
        hit = _cache.get(key)
        if not hit:
            return None
        ts, rows = hit
        if time.time() - ts > _CACHE_TTL:
            _cache.pop(key, None)
            return None
        return [dict(r) for r in rows]


def _cache_put(query: str, k: int, rows: list[dict]) -> None:
    with _lock:
        _cache[(query, k)] = (time.time(), [dict(r) for r in rows])


def _clean_hit(title: str, url: str, snippet: str = "") -> dict | None:
    title = clean_html(title or "")
    url = (url or "").strip()
    snippet = clean_html(snippet or "")
    if not title or not url.startswith("http"):
        return None
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    low = url.lower()
    if any(b in low for b in ("google.com/search", "google.com/sorry", "webcache.googleusercontent")):
        return None
    return {"title": title, "url": url, "snippet": snippet}


def _dedupe(rows: list[dict], k: int) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        url = str(row.get("url") or "")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append(row)
        if len(out) >= k:
            break
    return out


def _parse_searxng(payload: dict, k: int) -> list[dict]:
    out: list[dict] = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        hit = _clean_hit(item.get("title") or "", item.get("url") or "", item.get("content") or item.get("snippet") or "")
        if hit:
            out.append(hit)
        if len(out) >= k:
            break
    return out


def _searxng(q: str, k: int = 6) -> list[dict]:
    if _source_blocked("searxng"):
        return []
    url = searxng_url() + "/search"
    try:
        r = httpx.get(
            url,
            params={"q": q, "format": "json", "language": "ru-RU"},
            headers={**UA, "Accept": "application/json"},
            timeout=_SEARX_TIMEOUT,
            follow_redirects=True,
        )
        if r.status_code >= 400:
            return []
        if is_challenge_page(r.text or "", url=str(r.url), title=""):
            mark_source_blocked("searxng")
            return []
        data = r.json() if r.content else {}
        if not isinstance(data, dict):
            return []
        return _parse_searxng(data, k)
    except Exception:
        return []


def _ddg_html(q: str) -> list[dict]:
    if _source_blocked("duckduckgo"):
        return []
    r = httpx.post(
        "https://html.duckduckgo.com/html/",
        data={"q": q},
        headers=UA,
        timeout=_SOURCE_TIMEOUT,
        follow_redirects=True,
    )
    html = r.text or ""
    if is_challenge_page(html, url=str(r.url), title=""):
        mark_source_blocked("duckduckgo")
        return []
    out = []
    for m in re.finditer(r'result__a[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
                         r'(?:result__snippet[^>]*>(.*?)</a>)?', html, re.S):
        hit = _clean_hit(_html.unescape(m.group(2) or ""), _unwrap(_html.unescape(m.group(1))), m.group(3) or "")
        if hit:
            out.append(hit)
    return out


def _ddg_lite(q: str) -> list[dict]:
    if _source_blocked("duckduckgo-lite"):
        return []
    r = httpx.post(
        "https://lite.duckduckgo.com/lite/",
        data={"q": q},
        headers=UA,
        timeout=_SOURCE_TIMEOUT,
        follow_redirects=True,
    )
    html = r.text or ""
    if is_challenge_page(html, url=str(r.url), title=""):
        mark_source_blocked("duckduckgo-lite")
        return []
    out = []
    for m in re.finditer(r'<a[^>]*class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.S):
        hit = _clean_hit(m.group(2) or "", _unwrap(_html.unescape(m.group(1))))
        if hit:
            out.append(hit)
    return out


def _bing_httpx(q: str) -> list[dict]:
    if _source_blocked("bing"):
        return []
    r = httpx.get(
        "https://www.bing.com/search",
        params={"q": q, "setlang": "ru"},
        headers=UA,
        timeout=_SOURCE_TIMEOUT,
        follow_redirects=True,
    )
    html = r.text or ""
    if is_challenge_page(html, url=str(r.url), title=""):
        mark_source_blocked("bing")
        return []
    out = []
    for m in re.finditer(r'<li class="b_algo".*?<h2>\s*<a [^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.S):
        hit = _clean_hit(m.group(2) or "", m.group(1) or "")
        if hit:
            out.append(hit)
    return out


def _brave_html(q: str) -> list[dict]:
    if _source_blocked("brave"):
        return []
    r = httpx.get(
        "https://search.brave.com/search",
        params={"q": q, "source": "web"},
        headers=UA,
        timeout=_SOURCE_TIMEOUT,
        follow_redirects=True,
    )
    html = r.text or ""
    if is_challenge_page(html, url=str(r.url), title=""):
        mark_source_blocked("brave")
        return []
    out = []
    for m in re.finditer(
        r'<a[^>]+href="(https?://[^"]+)"[^>]*>\s*(?:<[^>]+>)*\s*([^<]{4,180})',
        html,
        re.I,
    ):
        url = m.group(1)
        if any(b in url for b in ("brave.com", "search.brave", "cdn.search.brave")):
            continue
        hit = _clean_hit(m.group(2) or "", url)
        if hit:
            out.append(hit)
        if len(out) >= 8:
            break
    return out


def _brave_api(q: str) -> list[dict]:
    """Brave Search API — used only when BRAVE_KEY is set."""
    key = os.getenv("BRAVE_KEY", "").strip()
    if not key or _source_blocked("brave-api"):
        return []
    r = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": q, "count": 6},
        headers={"X-Subscription-Token": key, "Accept": "application/json"},
        timeout=_SOURCE_TIMEOUT,
    )
    r.raise_for_status()
    out = []
    for item in (r.json().get("web", {}) or {}).get("results", [])[:6]:
        hit = _clean_hit(item.get("title") or "", item.get("url") or "", item.get("description") or "")
        if hit:
            out.append(hit)
    return out


def _run_source(name: str, fn, query: str) -> tuple[str, list[dict]]:
    try:
        rows = fn(query) or []
        return name, rows
    except Exception:
        return name, []


def _fallback_parallel(q: str, k: int, timeout: float = 5.5) -> list[dict]:
    sources = (
        ("duckduckgo", _ddg_html),
        ("duckduckgo-lite", _ddg_lite),
        ("bing", _bing_httpx),
        ("brave", _brave_html),
        ("brave-api", _brave_api),
    )
    active = [(name, fn) for name, fn in sources if not _source_blocked(name)]
    if not active:
        return []
    merged: list[dict] = []
    deadline = time.time() + timeout
    pool = ThreadPoolExecutor(max_workers=len(active))
    try:
        futs = {pool.submit(_run_source, name, fn, q): name for name, fn in active}
        try:
            for fut in as_completed(futs, timeout=timeout):
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                try:
                    _name, rows = fut.result(timeout=max(0.05, remaining))
                except Exception:
                    continue
                if rows:
                    merged.extend(rows)
                    good = _dedupe(merged, k)
                    if good:
                        return good
        except TimeoutError:
            pass
        return _dedupe(merged, k)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def search(query: str, k: int = 6) -> list[dict]:
    q = (query or "").strip()
    if not q:
        return []
    cached = _cache_get(q, k)
    if cached is not None:
        return cached
    res = _searxng(q, k)
    if res:
        out = res[:k]
        _cache_put(q, k, out)
        return out
    res = _fallback_parallel(q, k)
    if res:
        _cache_put(q, k, res)
        return res[:k]
    return []


def _probe_searxng() -> bool:
    try:
        r = httpx.get(
            searxng_url() + "/search",
            params={"q": "ayvia", "format": "json"},
            headers={**UA, "Accept": "application/json"},
            timeout=2.5,
            follow_redirects=True,
        )
        if r.status_code >= 400:
            return False
        data = r.json() if r.content else {}
        return isinstance(data, dict) and "results" in data
    except Exception:
        return False


def _probe_fallback() -> str:
    probes = (
        ("duckduckgo", _ddg_html),
        ("bing", _bing_httpx),
        ("brave", _brave_html),
    )
    pool = ThreadPoolExecutor(max_workers=len(probes))
    try:
        futs = {pool.submit(_run_source, name, fn, "news"): name for name, fn in probes}
        try:
            for fut in as_completed(futs, timeout=4.0):
                try:
                    name, rows = fut.result(timeout=0.2)
                except Exception:
                    continue
                if rows:
                    return name
        except TimeoutError:
            pass
        return ""
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def search_available() -> dict:
    searx_ok = False
    try:
        searx_ok = _probe_searxng()
    except Exception as e:
        searx_ok = False
        searx_err = str(e)[:120]
    else:
        searx_err = ""
    if searx_ok:
        return {"ok": True, "engine": "searxng", "searxng": True, "url": searxng_url()}
    fallback = ""
    try:
        fallback = _probe_fallback()
    except Exception as e:
        return {
            "ok": False,
            "error": str(e)[:120] or "поисковые источники не ответили",
            "searxng": False,
        }
    if fallback:
        return {
            "ok": True,
            "engine": "fallback",
            "fallback": fallback,
            "searxng": False,
            "url": searxng_url(),
        }
    err = "поисковые источники не ответили"
    if searx_err:
        err = searx_err
    return {"ok": False, "error": err, "searxng": False, "url": searxng_url()}


def _page_text(url: str) -> str:
    page = httpx.get(url, headers=UA, timeout=6, follow_redirects=True)
    html = page.text or ""
    title = ""
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    if m:
        title = clean_html(m.group(1))
    if is_challenge_page(html, url=str(page.url), title=title):
        mark_source_blocked(urllib.parse.urlparse(str(page.url)).hostname or "page")
        return ""
    return clean_html(html)[:3500]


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
            txt = _page_text(item["url"])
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
