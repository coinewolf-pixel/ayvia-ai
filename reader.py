"""
Ayvia Reader — извлечение текста с веб-страниц (включая JS) и ответы по содержимому (RAG).
"""
from __future__ import annotations
import html as _html
import re

from ai_backend import chat
from browser import fetch_page_sync


def clean_html(raw_html: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw_html or "")
    txt = _html.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def fetch_text(url: str, wait_js: bool = True) -> str:
    data = fetch_page_sync(url, wait_js=wait_js)
    if data.get("blocked"):
        return ""
    return f"Заголовок: {data['title']}\nURL: {data['url']}\n\n{data['text']}"


def answer_from_text(text: str, question: str) -> str:
    snippet = (text or "")[:16000]
    prompt = (
        "Ответь на вопрос пользователя, опираясь ИСКЛЮЧИТЕЛЬНО на приведённый ниже текст. "
        "Если ответа в тексте нет — честно скажи об этом.\n\n"
        f"ВОПРОС: {question}\n\nТЕКСТ ДОКУМЕНТА:\n{snippet}"
    )
    return chat([{"role": "user", "content": prompt}], max_tokens=1500, temperature=0.3)


def answer_from_url(url: str, question: str = "Кратко перескажи, о чём эта страница.") -> str:
    text = fetch_text(url, wait_js=True)
    return answer_from_text(text, question)
