"""
Ayvia Media — генерация картинок и презентаций.

Картинки: бесплатно через Pollinations (без ключа, без своей видеокарты) —
модель улучшает промпт, браузер сам тянет готовое изображение по ссылке.

Презентации: текстовая модель собирает слайды (JSON), мы рендерим
самодостаточный HTML на reveal.js — его можно открыть и скачать.
"""
from __future__ import annotations
import base64
import html
import json
import random
import re
import urllib.parse

from ai_backend import chat


# ---------- КАРТИНКИ ----------
def _enhance_prompt(prompt: str) -> str:
    """Переводим/улучшаем промпт на английский — так генератор рисует точнее."""
    try:
        p = chat([{"role": "user", "content": (
            "Преврати это описание в короткий детальный промпт для генератора "
            "изображений НА АНГЛИЙСКОМ. Верни ТОЛЬКО промпт, без кавычек и пояснений:\n"
            + prompt)}], max_tokens=200, temperature=0.4).strip().strip('"').strip()
        if p and len(p) <= 500:
            return p
    except Exception:
        pass
    return prompt


def generate_image(prompt: str, enhance: bool = True) -> dict:
    eng = _enhance_prompt(prompt) if enhance else prompt
    seed = random.randint(1, 1_000_000)
    q = urllib.parse.quote(eng)
    url = (f"https://image.pollinations.ai/prompt/{q}"
           f"?width=1024&height=1024&nologo=true&seed={seed}&model=flux")
    return {"prompt": prompt, "enhanced": eng, "url": url}


# ---------- ПРЕЗЕНТАЦИИ ----------
SLIDES_SYSTEM = (
    "Ты делаешь презентации. По теме пользователя верни СТРОГО один JSON-объект "
    "без markdown и текста вокруг:\n"
    '{"title":"Заголовок","subtitle":"подзаголовок",'
    '"slides":[{"title":"Заголовок слайда","bullets":["пункт","пункт"]}]}\n'
    "Сделай 6-10 содержательных слайдов, по 3-5 коротких пунктов. Язык — как у пользователя."
)


def _extract_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.sub(r"\n?```$", "", t.strip())
    try:
        return json.loads(t)
    except Exception:
        pass
    s = t.find("{")
    if s >= 0:
        depth = 0
        for i in range(s, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[s:i + 1])
                    except Exception:
                        break
    raise ValueError("не JSON")


def _render_reveal(data: dict) -> str:
    e = html.escape
    title = e(str(data.get("title") or "Презентация"))
    subtitle = e(str(data.get("subtitle") or ""))
    secs = [f"<section><h1>{title}</h1><h3>{subtitle}</h3></section>"]
    for sl in (data.get("slides") or []):
        st = e(str(sl.get("title") or ""))
        bullets = "".join(f"<li>{e(str(b))}</li>" for b in (sl.get("bullets") or []))
        secs.append(f"<section><h2>{st}</h2><ul>{bullets}</ul></section>")
    body = "\n".join(secs)
    return f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/reveal.js@4.6.1/dist/reveal.css">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/reveal.js@4.6.1/dist/theme/black.css">
<style>.reveal h1,.reveal h2,.reveal h3{{color:#f5c84b}}.reveal{{font-size:30px}}</style>
</head><body>
<div class="reveal"><div class="slides">
{body}
</div></div>
<script src="https://cdn.jsdelivr.net/npm/reveal.js@4.6.1/dist/reveal.js"></script>
<script>Reveal.initialize({{hash:true,slideNumber:true}});</script>
</body></html>"""


def make_slides(topic: str) -> dict:
    raw = chat([{"role": "system", "content": SLIDES_SYSTEM},
                {"role": "user", "content": topic}], max_tokens=2500, temperature=0.5)
    try:
        data = _extract_json(raw)
        if not data.get("slides"):
            raise ValueError("нет слайдов")
    except Exception:
        # запасной путь: один слайд с текстом
        data = {"title": topic[:60], "subtitle": "", "slides": [
            {"title": "Содержание", "bullets": [raw[:400]]}]}
    htm = _render_reveal(data)
    name = re.sub(r"[^a-zA-Z0-9._-]", "-", (data.get("title") or "slides"))[:40] or "slides"
    return {"title": data.get("title") or topic,
            "count": len(data.get("slides") or []),
            "file_name": f"{name}.html",
            "html_b64": base64.b64encode(htm.encode()).decode()}
