from __future__ import annotations
"""
Ayvia SD WebUI — генерация через Automatic1111 API (:7860).
"""
import base64
import httpx

SD_URL = "http://127.0.0.1:7860"


def available() -> bool:
    try:
        return httpx.get(f"{SD_URL}/sdapi/v1/sd-models", timeout=5).status_code < 400
    except Exception:
        return False


def generate(prompt: str, width: int = 768, height: int = 768, steps: int = 20) -> dict | None:
    try:
        payload = {
            "prompt": prompt,
            "negative_prompt": "nsfw, nude, naked, nudity, sexual, lowres, blurry, bad anatomy, bad hands, extra fingers, watermark, text",
            "steps": steps,
            "width": width,
            "height": height,
            "cfg_scale": 7.0,
            "sampler_name": "Euler a",
            "seed": -1,
        }
        r = httpx.post(f"{SD_URL}/sdapi/v1/txt2img", json=payload, timeout=600)
        r.raise_for_status()
        data = r.json()
        images = data.get("images") or []
        if not images:
            return None
        return {
            "image_b64": images[0],
            "mime": "image/png",
            "engine": "sdwebui",
        }
    except Exception:
        return None
