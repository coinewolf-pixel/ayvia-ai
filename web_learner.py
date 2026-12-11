from __future__ import annotations
"""
Ayvia Web Learner — самообучение из интернета.

По команде «изучи в интернете…» / «обучись по теме…» / «learn topic…»:
разбивает тему на запросы, ищет через websearch.py, читает страницы через
reader.fetch_text, делает структурированную выжимку через ai_backend.chat и
сохраняет её в:
  * data/learned_knowledge.jsonl — контекст для будущих чатов (relevant_context);
  * data/training_dataset.jsonl (формат gpu_pool) — для дообучения GPU-воркерами.
"""
import json
import re
import time
from pathlib import Path

from ai_backend import chat

KNOWLEDGE_PATH = Path("data/learned_knowledge.jsonl")
KNOWLEDGE_PATH.parent.mkdir(parents=True, exist_ok=True)

_RE_LEARN = re.compile(
    r"(изучи\s+в\s+интернете|обучись\s+по\s+теме|изучи\s+тему|обучись|"
    r"learn\s+topic|izuchi|obuchis)", re.I)


def is_learn_request(text: str) -> bool:
    return bool(_RE_LEARN.search(text or ""))


def _topic_from(text: str) -> str:
    t = _RE_LEARN.sub("", text or "", count=1).strip(" :—-\t")
    return t or (text or "").strip()


def _make_queries(topic: str) -> list[str]:
    try:
        raw = chat([{"role": "user", "content":
            "Разбей тему на 3-4 точных поисковых запроса для глубокого изучения. "
            "Верни ТОЛЬКО запросы, каждый с новой строки, без нумерации и пояснений.\n\n"
            f"Тема: {topic}"}], max_tokens=160, temperature=0.3)
        qs = [ln.strip(" -•\t").strip() for ln in (raw or "").splitlines() if ln.strip()]
        qs = [q for q in qs if len(q) > 2][:4]
        if qs:
            return qs
    except Exception:
        pass
    return [topic]


def learn_topic(topic_text: str) -> dict:
    topic = _topic_from(topic_text)
    queries = _make_queries(topic)
    from websearch import search
    from reader import fetch_text

    seen: set[str] = set()
    pages: list[dict] = []
    for q in queries:
        try:
            for item in search(q, k=4):
                url = str(item.get("url", ""))
                if not url.startswith("http") or url in seen:
                    continue
                seen.add(url)
                try:
                    txt = (fetch_text(url, wait_js=True) or "")[:3500]
                except Exception:
                    txt = ""
                if txt and len(txt) > 200:
                    pages.append({"url": url, "title": item.get("title", ""), "text": txt})
                if len(pages) >= 6:
                    break
        except Exception:
            continue
        if len(pages) >= 6:
            break

    if not pages:
        return {"ok": False, "topic": topic, "pages": 0,
                "report": "Не удалось собрать материалы по теме. Уточни запрос."}

    corpus = "\n\n".join(f"Справочный блок:\n{p['text']}" for p in pages)[:12000]
    try:
        summary = chat([{"role": "user", "content":
            "Из материалов ниже сделай структурированную выжимку по теме для базы знаний ИИ: "
            "ключевые факты, правила и, если есть, примеры кода. Кратко и по делу, на языке темы. "
            "Без воды и без перечисления ссылок.\n\nТЕМА: " + topic + "\n\nМАТЕРИАЛЫ:\n" + corpus}],
            max_tokens=1200, temperature=0.3).strip()
    except Exception:
        summary = ""

    bad_phrases = ("не могу предоставить", "авторским правом", "как языковая модель", "извините, но я не могу", "sorry, i cannot")
    if not summary or len(summary) < 80 or any(b in summary.lower() for b in bad_phrases):
        return {"ok": False, "topic": topic, "pages": len(pages),
                "report": "Модель вернула отказ или слишком короткий ответ — в память не сохранено."}

    # 1) база знаний (контекст будущих чатов)
    try:
        with KNOWLEDGE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"topic": topic, "summary": summary,
                                "sources": [p["url"] for p in pages],
                                "ts": time.time()}, ensure_ascii=False) + "\n")
    except Exception:
        pass

    # 2) обучающий датасет (формат gpu_pool, для GPU-воркеров)
    try:
        from gpu_pool import DATASET_PATH
        with DATASET_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": f"Расскажи подробно по теме: {topic}",
                                "answer": summary, "correction": None,
                                "ts": time.time()}, ensure_ascii=False) + "\n")
    except Exception:
        pass

    head = summary[:400] + ("…" if len(summary) > 400 else "")
    report = (f"Изучил тему «{topic}»: просмотрено страниц — {len(pages)} "
              f"(из {len(queries)} поисковых запросов). Выжимка сохранена в память ИИ "
              f"и в обучающий датасет.\n\nКлючевое:\n{head}")
    return {"ok": True, "topic": topic, "pages": len(pages), "queries": queries,
            "summary": summary, "report": report, "sources": [p["url"] for p in pages]}


def relevant_context(query: str, max_items: int = 2) -> str:
    """Подтягивает сохранённые выжимки по ключевым словам запроса — для ai_backend."""
    try:
        if not KNOWLEDGE_PATH.exists():
            return ""
        words = {w for w in re.findall(r"\w{4,}", (query or "").lower())}
        if not words:
            return ""
        scored: list[tuple[int, dict]] = []
        for ln in KNOWLEDGE_PATH.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except Exception:
                continue
            hay = (str(r.get("topic", "")) + " " + str(r.get("summary", ""))).lower()
            score = sum(1 for w in words if w in hay)
            if score:
                scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        picks = [r for _, r in scored[:max_items]]
        if not picks:
            return ""
        return "\n\n".join(
            f"[Из памяти по теме «{r.get('topic','')}»]\n{str(r.get('summary',''))[:1200]}"
            for r in picks)
    except Exception:
        return ""
