"""
Ayvia Reader — чтение сайтов и документов для ИИ.

Позволяет Ayvia AI "прочитать" страницу (конституцию, закон, статью
Википедии, любой сайт) или локальный .txt и ответить на вопрос по ней.
Это называется RAG: находим нужные куски текста и передаём их модели как
контекст — тогда она отвечает ПО ФАКТУ из источника, а не выдумывает.

Пример:
    from reader import answer_from_url
    print(answer_from_url("https://ru.wikipedia.org/wiki/...", "Что это?"))
Или из терминала:
    python reader.py https://example.com "мой вопрос"
"""
from __future__ import annotations
import re
import sys
import html as _html
import httpx

from ai_backend import chat


def fetch_text(url: str) -> str:
    r = httpx.get(url, timeout=30, follow_redirects=True,
                  headers={"User-Agent": "AyviaReader/1.0"})
    r.raise_for_status()
    return clean_html(r.text)


def clean_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = _html.unescape(raw)
    return re.sub(r"\s+", " ", raw).strip()


def chunk(text: str, size: int = 1200) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]


def top_chunks(chunks: list[str], question: str, k: int = 3) -> list[str]:
    qwords = set(re.findall(r"\w+", question.lower()))
    def score(c: str) -> int:
        return sum(1 for w in re.findall(r"\w+", c.lower()) if w in qwords)
    return sorted(chunks, key=score, reverse=True)[:k]


def answer_from_text(text: str, question: str) -> str:
    ctx = "\n\n".join(top_chunks(chunk(text), question))
    prompt = (
        "Ответь на вопрос, опираясь ТОЛЬКО на текст ниже. "
        "Если ответа в тексте нет — честно скажи, что его нет.\n\n"
        f"ТЕКСТ:\n{ctx}\n\nВОПРОС: {question}"
    )
    return chat([{"role": "user", "content": prompt}])


def answer_from_url(url: str, question: str) -> str:
    return answer_from_text(fetch_text(url), question)


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        print(answer_from_url(sys.argv[1], " ".join(sys.argv[2:])))
    else:
        print("Использование: python reader.py <url> <вопрос>")
