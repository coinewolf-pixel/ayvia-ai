from __future__ import annotations
"""Правила языка ответа и защита от утечки CJK в чат."""
import re
from typing import Any

# Иероглифы CJK, расширение A и японская кана.
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff]")
# Пунктуация, которая обычно идёт вместе с китайским хвостом.
_CJK_TAIL_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\u3000-\u303f\uff00-\uffef]+"
)

LANGUAGE_RULE = (
    "Отвечай естественным русским языком. Понимай разговорный русский и "
    "армянский латинский транслит (inch ka, barev, vonc es, privet и похожие фразы) "
    "и отвечай по-русски. Никогда не выводи китайские, японские или другие "
    "CJK-символы, если пользователь сам не писал по-китайски."
)

RU_RETRY_INSTRUCTION = (
    "Ответь только на естественном русском языке, коротко и по делу. "
    "Не используй китайские, японские или другие CJK-символы."
)

RU_FALLBACK = (
    "Извини, не получилось нормально ответить. Напиши ещё раз по-русски, пожалуйста."
)

VISION_FAIL_RU = (
    "Не получилось разобрать фото: модель зрения сейчас недоступна или отвечает слишком долго. "
    "Пришли фото ещё раз или опиши вопрос текстом."
)

VISION_TOO_LARGE_RU = (
    "Фото слишком большое для чата. Пришли JPEG или PNG поменьше."
)

_IMAGE_PLACEHOLDER = "[фото]"
_MAX_IMAGE_CHARS = 2_500_000


def contains_cjk(text: str | None) -> bool:
    return bool(CJK_RE.search(text or ""))


def content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
        return " ".join(x for x in parts if x).strip()
    return str(content)


def last_user_text(messages: list[dict] | None) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            return content_text(m.get("content"))
    return ""


def _tidy(text: str) -> str:
    t = _CJK_TAIL_RE.sub(" ", text or "")
    t = CJK_RE.sub(" ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return t.strip(" \t\r\n-–—,;:")


def _usable(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 2:
        return False
    letters = [c for c in t if c.isalpha()]
    return len(letters) >= 2


def strip_cjk_leak(text: str | None) -> str:
    """Убрать утёкшие CJK-фрагменты, сохранив нормальный текст до них."""
    raw = (text or "").strip()
    if not raw or not contains_cjk(raw):
        return raw
    first = CJK_RE.search(raw)
    prefix = _tidy(raw[: first.start()] if first else raw)
    if _usable(prefix):
        return prefix
    stripped = _tidy(raw)
    if _usable(stripped):
        return stripped
    return ""


_FAKE_MEDIA_PLAN = re.compile(
    r"("
    r"generate_photo\.py|generate_video\.py|generate_image\.py|"
    r"python3?\s+\S*generate[\w./-]*\.py|"
    r"ffmpeg\s+(-y\s+)?-i\b|"
    r"ffmpeg\s+-i\b|"
    r"\bffmpeg\b|"
    r"новый план задачи|"
    r"сценарий видеоролика"
    r")",
    re.I,
)


def looks_like_fake_media_plan(text: str | None) -> bool:
    """True when the model invents a local photo/video generation command."""
    return bool(_FAKE_MEDIA_PLAN.search(text or ""))


def guard_reply(user_text: str | None, model_output: str | None) -> tuple[str, bool]:
    """Вернуть (очищенный ответ, нужен_ли_повтор).

    Если пользователь писал по-китайски, CJK в ответе оставляем.
    """
    out = (model_output or "").strip()
    if contains_cjk(user_text):
        return out, False
    if not contains_cjk(out):
        return out, False
    cleaned = strip_cjk_leak(out)
    if cleaned:
        return cleaned, False
    return "", True


def finalize_guarded_reply(user_text: str | None, model_output: str | None) -> str:
    cleaned, needs_retry = guard_reply(user_text, model_output)
    if cleaned:
        return cleaned
    if needs_retry:
        return RU_FALLBACK
    return (model_output or "").strip()


def messages_have_image(messages: list[dict] | None) -> bool:
    """Картинка учитывается только в последней реплике пользователя."""
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list) and any(
            isinstance(p, dict) and p.get("type") == "image_url" for p in c
        ):
            return True
        return isinstance(c, str) and c.startswith("data:image")
    return False


def last_user_image(messages: list[dict] | None) -> str | None:
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    url = (
                        (p.get("image_url") or {})
                        if isinstance(p.get("image_url"), dict)
                        else {}
                    ).get("url")
                    if url:
                        return str(url)
        elif isinstance(c, str) and c.startswith("data:image"):
            return c
    return None


def image_too_large(messages: list[dict] | None) -> bool:
    url = last_user_image(messages) or ""
    return len(url) > _MAX_IMAGE_CHARS


def persist_user_caption(messages: list[dict] | None, text: str | None = None) -> str:
    caption = (text if text is not None else last_user_text(messages) or "").strip()
    if caption:
        return caption
    if messages_have_image(messages):
        return _IMAGE_PLACEHOLDER
    return ""


def prepare_image_messages(messages: list[dict] | None) -> list[dict]:
    """Пустой текст у фото → просьба описать; старые картинки не тащим в следующий ход."""
    src = list(messages or [])
    last_user = -1
    for i in range(len(src) - 1, -1, -1):
        if src[i].get("role") == "user":
            last_user = i
            break
    out: list[dict] = []
    for i, m in enumerate(src):
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            has_image = False
            texts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    has_image = True
                    if i == last_user:
                        parts.append(p)
                    else:
                        parts.append({"type": "text", "text": _IMAGE_PLACEHOLDER})
                elif isinstance(p, dict) and p.get("type") == "text":
                    texts.append(str(p.get("text") or "").strip())
                    parts.append(p)
                else:
                    parts.append(p)
            if i == last_user and has_image and not any(texts):
                parts = [{"type": "text", "text": "Опиши это фото"}, *[
                    p for p in parts if not (isinstance(p, dict) and p.get("type") == "text")
                ]]
            if i != last_user and has_image:
                flat = " ".join(
                    (p.get("text") or "").strip()
                    for p in parts
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip() or _IMAGE_PLACEHOLDER
                out.append({"role": role, "content": flat})
            else:
                out.append({**m, "content": parts})
        elif isinstance(content, str) and content.startswith("data:image") and i != last_user:
            out.append({"role": role, "content": _IMAGE_PLACEHOLDER})
        else:
            out.append(m)
    return out
