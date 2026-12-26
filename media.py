"""
Ayvia Media — генерация картинок и презентаций.
ALLOW_NSFW=1 — без цензуры. Режиссёр: лицо/фигура не мутировать без запроса.
"""
from __future__ import annotations
import base64
import html
import os
import re

import httpx
from ai_backend import chat
from prompt_lang import (
    build_edit_prompt,
    build_generate_prompt,
    edit_strength,
    translation_keeps_request,
)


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


_ART_TRIGGER_RE = re.compile(
    r"\b(8k|4k|uhd|hdr|hyper[- ]?realistic|masterpiece|best quality|"
    r"ultra[- ]detailed|highly detailed|sharp focus|artstation|"
    r"trending on artstation|unreal engine|octane(?: render)?|digital art)\b",
    re.I,
)


def _neutralize_photo_prompt(p: str) -> str:
    t = _ART_TRIGGER_RE.sub(" ", p or "")
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,+", ", ", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t


def _clean_prompt_flags(p: str) -> str:
    p = re.sub(r"--\w+\s+[\w.:-]+", "", p)
    p = _neutralize_photo_prompt(p)
    p = re.sub(r"\s+", " ", p).strip()
    return p[:480]


def _mostly_english(text: str) -> bool:
    letters = [c for c in (text or "") if c.isalpha()]
    if len(letters) < 8:
        return False
    latin = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return (latin / len(letters)) >= 0.85


def _enhance_prompt(prompt: str) -> str:
    translated = build_generate_prompt(prompt)
    # English visual prompts already carry the scene. Skip the LLM rewrite so
    # Ollama stays free for chat while sd-node is busy, and so "8k/sharp focus"
    # tags do not push the photo toward a harsh over-sharpened look.
    if _mostly_english(translated):
        return _neutralize_photo_prompt(translated)
    try:
        p = chat([{"role": "user", "content": (
            "Запрос на картинку (возможен транслит). Передай смысл ТОЧНО, не смягчай NSFW. "
            "Добавь качество: raw DSLR photograph, natural skin pores, sharp individual hair strands, "
            "natural soft studio lighting. НЕ добавляй 8k, 4k, masterpiece, hyperrealistic, CGI. "
            "НЕ добавляй чужое лицо/другого человека. "
            "Верни ТОЛЬКО английский промпт, без кавычек.\n\nЗапрос: " + translated
        )}], max_tokens=280, temperature=0.25).strip().strip('"').strip()
        if p and len(p) <= 550 and translation_keeps_request(prompt, p):
            return _neutralize_photo_prompt(p)
    except Exception:
        pass
    return _neutralize_photo_prompt(translated)


def _enhance_edit_prompt(instruction: str) -> str:
    """Промпт для img2img: жёсткий identity lock и явное требуемое изменение."""
    base = build_edit_prompt(instruction)
    try:
        p = chat([{"role": "user", "content": (
            "Составь ENGLISH img2img prompt. MUST keep the same face and person. "
            "Change ONLY what is asked, and keep the requested object/clothes/background "
            "explicitly visible in the prompt. Add: same face, identity lock, natural skin. "
            "Return ONLY the prompt.\n\nEdit request: " + build_generate_prompt(instruction)
        )}], max_tokens=200, temperature=0.2).strip().strip('"').strip()
        if p and "face" in p.lower() and translation_keeps_request(instruction, p):
            return p[:500]
    except Exception:
        pass
    return base[:500]


_HTTP: httpx.Client | None = None
_HTTP_LOCK = __import__("threading").Lock()


def _sd_timeout() -> float:
    try:
        return float(os.getenv("SD_NODE_TIMEOUT", "600"))
    except Exception:
        return 600.0


def _sd_url() -> str:
    return (os.getenv("SD_NODE_URL") or "http://127.0.0.1:7860").rstrip("/")


def _http() -> httpx.Client:
    global _HTTP
    with _HTTP_LOCK:
        if _HTTP is None:
            _HTTP = httpx.Client(timeout=_sd_timeout())
        return _HTTP


def _resolve_named(
    prompt: str,
    account_id: str | None,
    photo_model_id: str | None,
) -> dict | None:
    try:
        from named_photo_models import resolve_for_prompt
        return resolve_for_prompt(account_id or "default", prompt, photo_model_id)
    except Exception:
        return None


def _try_sd_node_edit(
    b64: str,
    eng: str,
    denoise: float = 0.55,
    seed: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
) -> dict | None:
    payload: dict = {"image_b64": b64, "prompt": eng, "denoise": denoise}
    if seed is not None:
        payload["seed"] = int(seed)
    if steps is not None:
        payload["steps"] = int(steps)
    if cfg is not None:
        payload["cfg"] = float(cfg)
    try:
        r = _http().post(f"{_sd_url()}/edit", json=payload, timeout=_sd_timeout())
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if ctype.startswith("image/"):
            return {
                "image_b64": base64.b64encode(r.content).decode(),
                "mime": "image/png",
                "engine": "sd-node-7860-edit",
            }
        # некоторые сборки ноды отвечают JSON
        if "json" in ctype:
            data = r.json()
            img = data.get("image_b64") or data.get("image")
            if img:
                if isinstance(img, str) and "," in img:
                    img = img.split(",", 1)[1]
                return {
                    "image_b64": img,
                    "mime": data.get("mime") or "image/png",
                    "engine": "sd-node-7860-edit",
                }
    except Exception as e:
        raise RuntimeError(f"sd-node /edit: {type(e).__name__}: {e}") from e
    raise RuntimeError("sd-node /edit вернул ответ без изображения")


def edit_image(
    image_url: str,
    instruction: str,
    seed: int | None = None,
    account_id: str | None = None,
    photo_model_id: str | None = None,
) -> dict:
    """Редактирование только через локальный sd-node /edit (identity lock)."""
    _guard(instruction)
    named = _resolve_named(instruction, account_id, photo_model_id)
    work = named["prompt"] if named else instruction
    if named and named.get("seed") is not None and seed is None:
        seed = int(named["seed"])
    eng = _enhance_edit_prompt(work)
    b64 = image_url.split(",")[-1] if "," in image_url else image_url
    if named and named.get("reference_b64") and not b64:
        b64 = named["reference_b64"]
    default_denoise = edit_strength(work, named=bool(named))
    denoise = float(os.getenv("SD_EDIT_DENOISE", str(default_denoise)))
    sd_res = _try_sd_node_edit(
        b64, eng, denoise=denoise, seed=seed,
        steps=_lightning_steps(), cfg=_lightning_cfg(),
    )
    out = {"prompt": instruction, "enhanced": eng, **sd_res, "type": "image"}
    if named:
        out["photo_model"] = named.get("name")
        out["seed"] = seed
    return out


def _lightning_steps() -> int:
    try:
        return max(4, min(8, int(os.getenv("SD_STEPS", "6"))))
    except Exception:
        return 6


def _lightning_cfg() -> float:
    try:
        return max(1.0, min(2.5, float(os.getenv("SD_CFG", "2.1"))))
    except Exception:
        return 2.1


def _try_sd_node(eng: str, seed: int | None = None) -> dict | None:
    payload: dict = {
        "prompt": eng,
        "steps": _lightning_steps(),
        "cfg": _lightning_cfg(),
    }
    if seed is not None:
        payload["seed"] = int(seed)
    try:
        r = _http().post(f"{_sd_url()}/generate", json=payload, timeout=_sd_timeout())
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if ctype.startswith("image/"):
            return {
                "image_b64": base64.b64encode(r.content).decode(),
                "mime": "image/png",
                "engine": "sd-node-7860",
            }
        if "json" in ctype:
            data = r.json()
            img = data.get("image_b64") or data.get("image")
            if img:
                if isinstance(img, str) and "," in img:
                    img = img.split(",", 1)[1]
                return {
                    "image_b64": img,
                    "mime": data.get("mime") or "image/png",
                    "engine": "sd-node-7860",
                }
    except Exception as e:
        raise RuntimeError(f"sd-node /generate: {type(e).__name__}: {e}") from e
    raise RuntimeError("sd-node /generate вернул ответ без изображения")


def generate_image(
    prompt: str,
    enhance: bool = True,
    seed: int | None = None,
    account_id: str | None = None,
    photo_model_id: str | None = None,
) -> dict:
    _guard(prompt)
    named = _resolve_named(prompt, account_id, photo_model_id)
    work = named["prompt"] if named else prompt
    if named and named.get("seed") is not None and seed is None:
        seed = int(named["seed"])
    clean_p = _clean_prompt_flags(work)
    translated = build_generate_prompt(clean_p)
    eng = _clean_prompt_flags(_enhance_prompt(translated) if enhance else translated)

    # Именованная модель с референсом → img2img /edit, иначе txt2img с фикс. seed
    if named and named.get("use_edit") and named.get("reference_b64"):
        denoise = float(os.getenv("SD_IDENTITY_DENOISE", "0.38"))
        sd_res = _try_sd_node_edit(
            named["reference_b64"], eng, denoise=denoise, seed=seed,
            steps=_lightning_steps(), cfg=_lightning_cfg(),
        )
        return {
            "prompt": prompt, "enhanced": eng, **sd_res,
            "photo_model": named.get("name"), "seed": seed, "type": "image",
        }

    c = _try_sd_node(eng, seed=seed)
    out = {"prompt": prompt, "enhanced": eng, **c}
    if named:
        out["photo_model"] = named.get("name")
        out["seed"] = seed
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
