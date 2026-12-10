from __future__ import annotations

import re
import urllib.parse
import httpx
from bs4 import BeautifulSoup
from ai_backend import chat

def search_web_free(query: str, max_results: int = 5) -> list[dict]:
    """Бесплатный поиск по интернету без API-ключей."""
    results = []
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0.0.0 Safari/537.36"
        }
        ddg_url = "https://html.duckduckgo" + ".com/html/"
        r = httpx.post(
            ddg_url,
            data={"q": query},
            headers=headers,
            timeout=15,
            follow_redirects=True,
        )
        soup = BeautifulSoup(r.text, "html.parser")
        for res in soup.select(".result")[:max_results]:
            a = res.select_one(".result__a")
            snip = res.select_one(".result__snippet")
            if not a:
                continue
            href = a.get("href", "")
            if "uddg=" in href:
                m = re.search(r"uddg=([^&]+)", href)
                if m:
                    href = urllib.parse.unquote(m.group(1))
            results.append({
                "title": a.get_text(" ", strip=True),
                "url": href,
                "snippet": snip.get_text(" ", strip=True) if snip else "",
            })
    except Exception:
        pass
    return results

def answer_web(query: str) -> str:
    items = search_web_free(query, max_results=5)
    if not items:
        return chat([{"role": "user", "content": query}])

    # Открываем первый сайт из поиска в живом браузере (видно в окне «Экран ИИ»)
    page_excerpt = ""
    top_url = items[0].get("url", "")
    if top_url.startswith("http"):
        try:
            from live_browser import run_visual_agent
            vis = run_visual_agent(top_url, query)
            page_excerpt = (vis.get("text") or "")[:2500]
        except Exception:
            pass

    lines = [f"{i}. {it['title']} ({it['url']})\n   {it['snippet']}" for i, it in enumerate(items, 1)]
    context = "\n".join(lines)
    if page_excerpt:
        context += f"\n\nСОДЕРЖИМОЕ ПЕРВОЙ СТРАНИЦЫ ({top_url}):\n{page_excerpt}"

    prompt = (
        f"ВОПРОС ПОЛЬЗОВАТЕЛЯ: {query}\n\n"
        f"НАЙДЕНО В ИНТЕРНЕТЕ:\n{context}\n\n"
        "Дай точный, полезный и структурированный ответ на языке пользователя. "
        "В конце укажи 2–3 ссылки на источники."
    )
    return chat([{"role": "user", "content": prompt}], max_tokens=1500, temperature=0.4)
