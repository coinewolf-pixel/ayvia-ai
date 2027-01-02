"""
Ayvia Browser — полноценное открытие и парсинг любых сайтов (включая динамические JS/SPA).
Использует Playwright (headless Chromium) с откатом на httpx + trafilatura.
"""
from __future__ import annotations
import re
import httpx
from bs4 import BeautifulSoup

from page_guard import challenge_reason, is_challenge_page

try:
    import trafilatura
except ImportError:
    trafilatura = None

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _clean_html_bs4(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _extract_main_text(html: str, url: str = "") -> str:
    if trafilatura is not None:
        extracted = trafilatura.extract(html, url=url, include_links=True, include_tables=True)
        if extracted and len(extracted.strip()) > 100:
            return extracted.strip()
    return _clean_html_bs4(html)


def fetch_page_sync(url: str, wait_js: bool = True, timeout_ms: int = 25000) -> dict:
    """
    Открывает сайт (включая React/Vue/Next.js через Playwright) и возвращает:
    {"url": str, "title": str, "text": str, "links": list[dict], "engine": str}
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    if wait_js:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"])
                context = browser.new_context(user_agent=UA, viewport={"width": 1280, "height": 800})
                page = context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                try:
                    page.wait_for_load_state("networkidle", timeout=8000)
                except Exception:
                    pass
                title = page.title() or url
                html = page.content()
                final_url = page.url or url
                links = page.eval_on_selector_all(
                    "a[href]",
                    "els => els.slice(0, 30).map(e => ({text: (e.innerText || '').trim(), href: e.href}))"
                )
                browser.close()
                if is_challenge_page(html, url=final_url, title=title):
                    return {
                        "url": final_url,
                        "title": "",
                        "text": "",
                        "links": [],
                        "engine": "playwright",
                        "blocked": True,
                        "block_reason": challenge_reason(html, url=final_url, title=title),
                    }
                text = _extract_main_text(html, url)
                return {
                    "url": final_url,
                    "title": title.strip(),
                    "text": text[:20000],
                    "links": [l for l in links if l.get("href", "").startswith("http")],
                    "engine": "playwright",
                    "blocked": False,
                }
        except Exception:
            pass

    # Fallback: быстрый HTTP-запрос
    r = httpx.get(url, headers={"User-Agent": UA}, timeout=20, follow_redirects=True)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    final_url = str(r.url) if getattr(r, "url", None) else url
    if is_challenge_page(r.text or "", url=final_url, title=title):
        return {
            "url": final_url,
            "title": "",
            "text": "",
            "links": [],
            "engine": "httpx",
            "blocked": True,
            "block_reason": challenge_reason(r.text or "", url=final_url, title=title),
        }
    text = _extract_main_text(r.text, url)
    links = []
    for a in soup.find_all("a", href=True)[:30]:
        href = a["href"]
        if href.startswith("http"):
            links.append({"text": a.get_text(strip=True), "href": href})
    return {
        "url": final_url,
        "title": title,
        "text": text[:20000],
        "links": links,
        "engine": "httpx",
        "blocked": False,
    }
