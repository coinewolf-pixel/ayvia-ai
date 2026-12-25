"""
Ayvia Media — генерация картинок и презентаций.
ALLOW_NSFW=1 — без цензуры. Режиссёр: лицо/фигура не мутировать без запроса.
"""
from __future__ import annotations
import base64
import html
import os
import random
import re
import urllib.parse

import httpx
from ai_backend import chat


class DisallowedContent(Exception):
    """Только если ALLOW_NSFW=0."""


_DISALLOWED_RE = re.compile(
    r"(nud(e|es|ity)|naked|nsfw|\bporn|xxx|hentai|erotic|\bsex\b|"
    r"голая|голый|голые|голу[юий]|обнаж|разден|раздет|эротик|порно|интим)",
    re.I,
)


def _allow_nsfw() -> bool:
    v = (os.getenv("ALLOW_NSFW") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _guard(text: str) -> None:
    if _allow_nsfw():
        return
    if _DISALLOWED_RE.search(text or ""):
        raise DisallowedContent(
            "ALLOW_NSFW=0: генерация такого контента отключена в .env"
        )


def _clean_prompt_flags(p: str) -> str:
    p = re.sub(r"--\w+\s+[\w.:-]+", "", p)
    p = re.sub(r"\s+", " ", p).strip()
    return p[:480]


def _enhance_prompt(prompt: str) -> str:
    try:
        p = chat([{"role": "user", "content": (
            "Запрос на картинку (возможен транслит). Передай смысл ТОЧНО, не смягчай NSFW. "
            "Добавь качество: photorealistic, highly detailed, natural skin texture, "
            "correct anatomy, sharp focus, 8k. НЕ добавляй чужое лицо/другого человека. "
            "Верни ТОЛЬКО английский промпт, без кавычек.\n\nЗапрос: " + prompt
        )}], max_tokens=280, temperature=0.25).strip().strip('"').strip()
        if p and len(p) <= 550:
            return p
    except Exception:
        pass
    return prompt


def _enhance_edit_prompt(instruction: str) -> str:
    """Промпт для img2img: жёсткий identity lock."""
    base = (
        f"{instruction}. same person, same face, same identity, preserve facial features, "
        "preserve body proportions, natural skin, no face morph, no different person, "
        "photorealistic, highly detailed"
    )
    try:
        p = chat([{"role": "user", "content": (
            "Составь ENGLISH img2img prompt. MUST keep the same face and person. "
            "Change ONLY what is asked. Add: same face, identity lock, natural skin. "
            "Return ONLY the prompt.\n\nEdit request: " + instruction
        )}], max_tokens=200, temperature=0.2).strip().strip('"').strip()
        if p and "face" in p.lower():
            return p[:500]
    except Exception:
        pass
    return base[:500]


def _try_sd_node_edit(b64: str, eng: str, denoise: float = 0.45) -> dict | None:
    url = (os.getenv("SD_NODE_URL") or "http://127.0.0.1:7860").rstrip("/")
    try:
        r = httpx.post(
            f"{url}/edit",
            json={"image_b64": b64, "prompt": eng, "denoise": denoise},
            timeout=300,
        )
        r.raise_for_status()
        if r.headers.get("content-type", "").startswith("image/"):
            return {
                "image_b64": base64.b64encode(r.content).decode(),
                "mime": "image/png",
                "engine": "sd-node-7860-edit",
            }
    except Exception:
        pass
    return None


def edit_image(image_url: str, instruction: str) -> dict:
    """Редактирование: ComfyUI img2img, низкий denoise, сохранение лица."""
    _guard(instruction)
    eng = _enhance_edit_prompt(instruction)
    b64 = image_url.split(",")[-1] if "," in image_url else image_url
    denoise = float(os.getenv("SD_EDIT_DENOISE", "0.45"))
    sd_res = _try_sd_node_edit(b64, eng, denoise=denoise)
    if sd_res:
        return {"prompt": instruction, "enhanced": eng, **sd_res, "type": "image"}
    try:
        import comfy
        if comfy.available():
            b64 = image_url.split(",")[-1] if "," in image_url else image_url
            # denoise 0.45–0.55 — меньше «мутации» лица
            denoise = float(os.getenv("COMFY_EDIT_DENOISE", "0.48"))
            result = comfy.edit(b64, eng, denoise=denoise)
            if result and result.get("image_b64"):
                return {"prompt": instruction, "enhanced": eng, **result, "type": "image"}
    except Exception:
        pass
    try:
        prompt = chat([{"role": "user", "content": [
            {"type": "text", "text": (
                "English edit prompt only. Keep SAME face and person. Change: " + instruction
            )},
            {"type": "image_url", "image_url": {"url": image_url}}]}],
            vision=True, max_tokens=200).strip()
        if prompt:
            eng = prompt
    except Exception:
        pass
    out = generate_image(eng, enhance=False)
    out["instruction"] = instruction
    out["enhanced"] = eng
    return out


def _try_comfy(eng: str) -> dict | None:
    try:
        import comfy
        if comfy.available():
            result = comfy.generate(eng)
            if result and result.get("image_b64"):
                return result
    except Exception:
        pass
    return None


def _try_sd_node(eng: str) -> dict | None:
    url = (os.getenv("SD_NODE_URL") or "http://127.0.0.1:7860").rstrip("/")
    try:
        r = httpx.post(f"{url}/generate", json={"prompt": eng}, timeout=300)
        r.raise_for_status()
        if r.headers.get("content-type", "").startswith("image/"):
            return {
                "image_b64": base64.b64encode(r.content).decode(),
                "mime": "image/png",
                "engine": "sd-node-7860",
            }
    except Exception:
        pass
    return None


def generate_image(prompt: str, enhance: bool = True) -> dict:
    _guard(prompt)
    clean_p = _clean_prompt_flags(prompt)
    eng = _clean_prompt_flags(_enhance_prompt(clean_p)) if enhance else clean_p

    engine = "pollinations"
    try:
        from ai_backend import get_image_engine
        engine = "sd-node"
    except Exception:
        engine = (os.getenv("IMAGE_ENGINE") or "comfyui").strip().lower()

    if engine in ("sdwebui", "sd-node", "sdnode"):
        c = _try_sd_node(eng)
        if c:
            return {"prompt": prompt, "enhanced": eng, **c}

    if engine == "comfyui":
        c = _try_comfy(eng)
        if c:
            return {"prompt": prompt, "enhanced": eng, **c}

    c = _try_sd_node(eng)
    if c:
        return {"prompt": prompt, "enhanced": eng, **c}

    fal_key = os.getenv("FAL_KEY", "").strip()
    if fal_key:
        try:
            fal_gen_url = "https://fal" + ".run/fal-ai/flux-pro/v1.1"
            r = httpx.post(
                fal_gen_url,
                headers={"Authorization": f"Key {fal_key}", "Content-Type": "application/json"},
                json={"prompt": eng, "image_size": "portrait_4_3",
                      "safety_tolerance": "6" if _allow_nsfw() else "2",
                      "output_format": "jpeg"},
                timeout=90,
            )
            r.raise_for_status()
            out_url = r.json()["images"][0]["url"]
            img_resp = httpx.get(out_url, timeout=60)
            img_resp.raise_for_status()
            return {
                "prompt": prompt, "enhanced": eng, "url": out_url,
                "image_b64": base64.b64encode(img_resp.content).decode(),
                "mime": "image/jpeg", "engine": "flux-pro-1.1",
            }
        except Exception:
            pass

    seed = random.randint(1, 1_000_000)
    q = urllib.parse.quote(eng)
    url = (f"https://image.pollinations.ai/prompt/{q}"
           f"?width=1024&height=1120&nologo=true&nofeed=true&enhance=true&seed={seed}&model=flux")
    out = {"prompt": prompt, "enhanced": eng, "url": url}
    try:
        import io as _io
        from PIL import Image
        r = httpx.get(url, timeout=120, follow_redirects=True)
        r.raise_for_status()
        content = r.content
        if len(content) > 50_000 and b"Free limit" not in content:
            im = Image.open(_io.BytesIO(content)).convert("RGB")
            w, h = im.size
            im = im.crop((0, 0, w, min(w, h)))
            b = _io.BytesIO()
            im.save(b, "JPEG", quality=92)
            out["image_b64"] = base64.b64encode(b.getvalue()).decode()
            out["mime"] = "image/jpeg"
            out["engine"] = "pollinations"
            return out
    except Exception:
        pass

    c = _try_comfy(eng)
    if c:
        return {"prompt": prompt, "enhanced": eng, **c, "engine": "comfyui-fallback"}
    return out


SLIDES_SYSTEM = (
    "Ты делаешь презентации. Формат ответа СТРОГО такой, без markdown:\n"
    "TITLE: заголовок презентации\n"
    "SUBTITLE: короткий подзаголовок\n"
    "---SLIDE: Заголовок слайда 1---\n"
    "- короткий пункт\n"
    "Сделай 6-10 слайдов. Язык — как у пользователя. Не выдумывай факты."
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
                {"role": "user", "content": topic}], max_tokens=2500, temperature=0.4)
    data = _parse_slides(raw)
    if not data.get("slides"):
        data = {"title": topic[:60], "subtitle": "",
                "slides": [{"title": "Содержание", "bullets": [raw[:300]]}]}
    htm = _render_reveal(data)
    name = re.sub(r"[^a-zA-Z0-9._-]", "-", (data.get("title") or "slides"))[:40] or "slides"
    return {"title": data.get("title") or topic,
            "count": len(data.get("slides") or []),
            "file_name": f"{name}.html",
            "html_b64": base64.b64encode(htm.encode()).decode()}
