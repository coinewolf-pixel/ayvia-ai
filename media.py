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
    """Переводим запрос в английский промпт, строго сохраняя сам объект (важно для транслита)."""
    try:
        p = chat([{"role": "user", "content": (
            "Ниже запрос пользователя на картинку — возможно транслитом (русский латиницей). "
            "Пойми ТОЧНО, что он просит, и НЕ придумывай других объектов. "
            "Верни ТОЛЬКО короткий детальный промпт для генератора изображений НА АНГЛИЙСКОМ, "
            "сохранив ровно тот объект или сцену, что просил пользователь. Без кавычек и пояснений.\n\n"
            "Запрос: " + prompt)}], max_tokens=200, temperature=0.3).strip().strip('"').strip()
        if p and len(p) <= 500:
            return p
    except Exception:
        pass
    return prompt


def edit_image(image_url: str, instruction: str) -> dict:
    """Понимаем фото (модель со зрением) и генерируем изменённый вариант по инструкции."""
    prompt = chat([{"role": "user", "content": [
        {"type": "text", "text": (
            "Посмотри на изображение и составь ОДИН подробный промпт НА АНГЛИЙСКОМ для "
            "генератора картинок, который воссоздаёт это изображение, НО с изменением: "
            + instruction + ". Остальное сохрани похожим. Верни ТОЛЬКО промпт, без пояснений.")},
        {"type": "image_url", "image_url": {"url": image_url}}]}],
        vision=True, max_tokens=250, temperature=0.4).strip().strip('"').strip()
    out = generate_image(prompt, enhance=False)
    out["instruction"] = instruction
    return out


def generate_image(prompt: str, enhance: bool = True) -> dict:
    eng = _enhance_prompt(prompt) if enhance else prompt
    seed = random.randint(1, 1_000_000)
    q = urllib.parse.quote(eng)
    # берём с запасом по высоте, чтобы срезать нижнюю полоску с вотермаркой
    url = (f"https://image.pollinations.ai/prompt/{q}"
           f"?width=1024&height=1120&nologo=true&seed={seed}&model=flux")
    out = {"prompt": prompt, "enhanced": eng, "url": url}
    # скачиваем и обрезаем вотермарку → отдаём чистую картинку (base64)
    try:
        import io as _io
        import httpx
        from PIL import Image
        r = httpx.get(url, timeout=120, follow_redirects=True)
        r.raise_for_status()
        im = Image.open(_io.BytesIO(r.content)).convert("RGB")
        w, h = im.size
        im = im.crop((0, 0, w, min(w, h)))  # квадрат сверху — нижняя полоса с лого отрезана
        b = _io.BytesIO()
        im.save(b, "JPEG", quality=90)
        out["image_b64"] = base64.b64encode(b.getvalue()).decode()
        out["mime"] = "image/jpeg"
    except Exception:
        pass  # не вышло обрезать — браузер покажет по url (с лого)
    return out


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
