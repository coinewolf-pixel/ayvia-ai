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
import os
import random
import re
import urllib.parse

import httpx
from ai_backend import chat


# ---------- КАРТИНКИ ----------

def _clean_prompt_flags(p: str) -> str:
    p = re.sub(r"--\w+\s+[\w.:-]+", "", p)
    p = re.sub(r"\s+", " ", p).strip()
    return p[:420]

def _enhance_prompt(prompt: str) -> str:
    """Переводим запрос в английский промпт, строго сохраняя сам объект (важно для транслита)."""
    try:
        p = chat([{"role": "user", "content": (
            "Ниже запрос пользователя на картинку — возможно транслитом (русский латиницей). "
            "Пойми ТОЧНО, что он просит, и НЕ придумывай других объектов. "
            "Добавь в промпт высокое качество: photorealistic, highly detailed, sharp focus, natural skin, correct anatomy, beautiful face. "
            "Верни ТОЛЬКО короткий детальный промпт для генератора изображений НА АНГЛИЙСКОМ, "
            "сохранив ровно тот объект или сцену, что просил пользователь. Без кавычек и пояснений.\n\n"
            "Запрос: " + prompt)}], max_tokens=250, temperature=0.3).strip().strip('"').strip()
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
            "генератора картинок. Сохрани лицо, фигуру, возраст и общий вид человека максимально похожими. "
            "Измени только то, что просит пользователь: " + instruction + ". "
            "Добавь: photorealistic, highly detailed, sharp focus, natural skin, correct anatomy. "
            "Верни ТОЛЬКО промпт, без пояснений.")},
        {"type": "image_url", "image_url": {"url": image_url}}]}],
        vision=True, max_tokens=300, temperature=0.3).strip().strip('"').strip()
    out = generate_image(prompt, enhance=False)
    out["instruction"] = instruction
    return out


def _try_comfy(eng: str) -> dict | None:
    """Попытка сгенерировать через локальный ComfyUI."""
    try:
        import comfy
        if comfy.available():
            result = comfy.generate(eng)
            if result and result.get("image_b64"):
                return result
    except Exception:
        pass
    return None


def generate_image(prompt: str, enhance: bool = True) -> dict:
    clean_p = _clean_prompt_flags(prompt)
    eng = _clean_prompt_flags(_enhance_prompt(clean_p)) if enhance else clean_p

    # 1. Если в админке выбран ComfyUI — пробуем сразу
    try:
        from ai_backend import get_image_engine
        if get_image_engine() == "comfyui":
            c = _try_comfy(eng)
            if c:
                return {"prompt": prompt, "enhanced": eng, **c}
    except Exception:
        pass

    # 2. Fal.ai если есть ключ
    fal_key = os.getenv("FAL_KEY", "").strip()
    if fal_key:
        try:
            fal_gen_url = "https://fal" + ".run/fal-ai/flux-pro/v1.1"
            r = httpx.post(
                fal_gen_url,
                headers={"Authorization": f"Key {fal_key}", "Content-Type": "application/json"},
                json={"prompt": eng, "image_size": "portrait_4_3", "safety_tolerance": "5", "output_format": "jpeg"},
                timeout=90,
            )
            r.raise_for_status()
            out_url = r.json()["images"][0]["url"]
            img_resp = httpx.get(out_url, timeout=60)
            img_resp.raise_for_status()
            return {
                "prompt": prompt,
                "enhanced": eng,
                "url": out_url,
                "image_b64": base64.b64encode(img_resp.content).decode(),
                "mime": "image/jpeg",
                "engine": "flux-pro-1.1",
            }
        except Exception:
            pass

    # 3. Pollinations
    seed = random.randint(1, 1_000_000)
    q = urllib.parse.quote(eng)
    url = (f"https://image.pollinations.ai/prompt/{q}"
           f"?width=1024&height=1120&nologo=true&seed={seed}&model=flux")
    out = {"prompt": prompt, "enhanced": eng, "url": url}
    pollinations_ok = False
    try:
        import io as _io
        from PIL import Image
        r = httpx.get(url, timeout=120, follow_redirects=True)
        r.raise_for_status()
        content = r.content
        # Простая проверка на лимит (если вернулся маленький файл или содержит "limit")
        if len(content) > 50_000 and b"Free limit" not in content and b"pollinations" not in content.lower():
            im = Image.open(_io.BytesIO(content)).convert("RGB")
            w, h = im.size
            im = im.crop((0, 0, w, min(w, h)))
            b = _io.BytesIO()
            im.save(b, "JPEG", quality=90)
            out["image_b64"] = base64.b64encode(b.getvalue()).decode()
            out["mime"] = "image/jpeg"
            out["engine"] = "pollinations"
            pollinations_ok = True
    except Exception:
        pass

    # 4. Если Pollinations не сработал (лимит/ошибка) — фолбэк на ComfyUI
    if not pollinations_ok:
        c = _try_comfy(eng)
        if c:
            return {"prompt": prompt, "enhanced": eng, **c, "engine": "comfyui-fallback"}

    return out


# ---------- ПРЕЗЕНТАЦИИ ----------
SLIDES_SYSTEM = (
    "Ты делаешь презентации. Формат ответа СТРОГО такой, без markdown и без лишнего текста:\n"
    "TITLE: заголовок презентации\n"
    "SUBTITLE: короткий подзаголовок\n"
    "---SLIDE: Заголовок слайда 1---\n"
    "- короткий пункт\n"
    "- короткий пункт\n"
    "---SLIDE: Заголовок слайда 2---\n"
    "- короткий пункт\n"
    "Сделай 6-10 слайдов, по 3-5 пунктов. Язык — как у пользователя."
)


def _parse_slides(raw: str) -> dict:
    title, subtitle = "Презентация", ""
    m = re.search(r"(?mi)^\s*TITLE:\s*(.+?)\s*$", raw)
    if m:
        title = m.group(1).strip()
    m = re.search(r"(?mi)^\s*SUBTITLE:\s*(.+?)\s*$", raw)
    if m:
        subtitle = m.group(1).strip()
    parts = re.split(r"(?m)^\s*-{2,}\s*SLIDE:\s*(.+?)\s*-{2,}\s*$", raw)
    slides = []
    for i in range(1, len(parts) - 1, 2):
        st = parts[i].strip()
        bullets = []
        for ln in parts[i + 1].splitlines():
            ln = ln.strip()
            if not ln or re.match(r"(?i)^(title|subtitle):", ln):
                continue
            bullets.append(re.sub(r"^[-*•]\s*", "", ln).strip())
        bullets = [b for b in bullets if b][:6]
        if st:
            slides.append({"title": st, "bullets": bullets})
    return {"title": title, "subtitle": subtitle, "slides": slides}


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
    data = _parse_slides(raw)
    if not data.get("slides"):
        try:
            d = _extract_json(raw)
            if d.get("slides"):
                data = d
        except Exception:
            pass
    if not data.get("slides"):
        clean = re.sub(r"[{}\[\]\"]", " ", raw)
        chunks = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+", clean) if len(c.strip()) > 3][:12]
        data = {"title": topic[:60], "subtitle": "",
                "slides": [{"title": f"Пункт {i+1}", "bullets": [c]} for i, c in enumerate(chunks)] or
                          [{"title": "Содержание", "bullets": [clean[:300]]}]}
    htm = _render_reveal(data)
    name = re.sub(r"[^a-zA-Z0-9._-]", "-", (data.get("title") or "slides"))[:40] or "slides"
    return {"title": data.get("title") or topic,
            "count": len(data.get("slides") or []),
            "file_name": f"{name}.html",
            "html_b64": base64.b64encode(htm.encode()).decode()}
