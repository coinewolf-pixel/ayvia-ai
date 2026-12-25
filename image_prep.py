from __future__ import annotations
"""Нормализация пользовательских фото перед очередью: JPEG, разумный размер."""
import base64
import io
from typing import Any

from PIL import Image, UnidentifiedImageError

# Живой nginx на проде режет тело около 1 МБ. Держим запас под JSON-обёртку.
MAX_SIDE = 1280
JPEG_QUALITY = 85
MAX_DATA_URL_CHARS = 700_000


def _strip_data_url(raw: str) -> tuple[str, str]:
    s = (raw or "").strip()
    mime = "image/jpeg"
    if s.startswith("data:") and "," in s:
        header, s = s.split(",", 1)
        if ";" in header:
            mime = header[5:].split(";", 1)[0] or mime
    return s, mime


def decode_image_bytes(image: str) -> bytes:
    b64, _mime = _strip_data_url(image)
    if not b64:
        raise ValueError("нужно исходное изображение")
    try:
        data = base64.b64decode(b64, validate=False)
    except Exception as e:
        raise ValueError(f"не удалось прочитать фото: {e}") from e
    if len(data) < 24:
        raise ValueError("фото пустое или повреждено")
    return data


def normalize_image_data_url(image: str, max_side: int = MAX_SIDE) -> str:
    """Проверить, что это картинка, и сжать до JPEG, пригодного для очереди."""
    data = decode_image_bytes(image)
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except UnidentifiedImageError as e:
        raise ValueError("формат фото не поддерживается, сохраните как JPEG или PNG") from e
    except Exception as e:
        raise ValueError(f"не удалось открыть фото: {e}") from e
    im = im.convert("RGB")
    w, h = im.size
    scale = min(1.0, float(max_side) / float(max(w, h) or 1))
    if scale < 1.0:
        nw = max(8, int(w * scale) // 8 * 8)
        nh = max(8, int(h * scale) // 8 * 8)
        im = im.resize((nw, nh), Image.LANCZOS)
    quality = JPEG_QUALITY
    side = max(im.size)
    out = _jpeg_data_url(im, quality)
    while len(out) > MAX_DATA_URL_CHARS and (quality > 55 or side > 640):
        if quality > 55:
            quality -= 8
        else:
            side = max(640, int(side * 0.85))
            scale = side / float(max(im.size) or 1)
            nw = max(8, int(im.size[0] * scale) // 8 * 8)
            nh = max(8, int(im.size[1] * scale) // 8 * 8)
            im = im.resize((nw, nh), Image.LANCZOS)
        out = _jpeg_data_url(im, quality)
    return out


def _jpeg_data_url(im: Image.Image, quality: int) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality), optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + b64


def maybe_normalize_payload_image(payload: dict[str, Any]) -> dict[str, Any]:
    body = dict(payload or {})
    image = str(body.get("image") or "").strip()
    if image:
        body["image"] = normalize_image_data_url(image)
    return body
