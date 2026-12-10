from __future__ import annotations
"""
Ayvia ComfyUI — локальная генерация картинок через ComfyUI API (:8188).

Сам находит установленную модель (checkpoint), собирает стандартный txt2img
воркфлоу и возвращает готовую картинку (base64, без вотермарки). Если ComfyUI
недоступен или долго не отвечает — вернёт None, и вызывающий откатится на Pollinations.
"""
import base64
import io
import random
import time

import httpx
from PIL import Image

COMFY_URL = "http://127.0.0.1:8188"


def available() -> bool:
    try:
        return httpx.get(f"{COMFY_URL}/system_stats", timeout=5).status_code < 400
    except Exception:
        return False


def _checkpoint(client: httpx.Client) -> str | None:
    try:
        data = client.get(f"{COMFY_URL}/object_info/CheckpointLoaderSimple", timeout=10).json()
        names = data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        return names[0] if names else None
    except Exception:
        return None


def _workflow(ckpt: str, prompt: str, seed: int, w: int, h: int, steps: int) -> dict:
    return {
        "3": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": steps, "cfg": 7.0, "sampler_name": "euler",
            "scheduler": "normal", "denoise": 1.0,
            "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "nsfw, nude, naked, nudity, sexual, lowres, blurry, bad quality, watermark, text, signature", "clip": ["4", 1]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ayvia", "images": ["8", 0]}},
    }


def _img2img_workflow(ckpt: str, prompt: str, image_name: str, seed: int, steps: int, denoise: float = 0.65) -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["1", 2]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "nsfw, nude, naked, nudity, sexual, lowres, blurry, bad quality, watermark, text", "clip": ["1", 1]}},
        "6": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": steps, "cfg": 7.0, "sampler_name": "euler",
            "scheduler": "normal", "denoise": denoise,
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["3", 0]}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ayvia_edit", "images": ["7", 0]}},
    }


def generate(prompt: str, width: int = 768, height: int = 768, steps: int = 20,
             timeout_s: int = 600) -> dict | None:
    try:
        with httpx.Client(timeout=30) as client:
            ckpt = _checkpoint(client)
            if not ckpt:
                return None
            wf = _workflow(ckpt, prompt, random.randint(1, 2_000_000_000), width, height, steps)
            pid = client.post(f"{COMFY_URL}/prompt", json={"prompt": wf}, timeout=30).json().get("prompt_id")
            if not pid:
                return None
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                h = client.get(f"{COMFY_URL}/history/{pid}", timeout=15).json()
                entry = h.get(pid)
                if entry and entry.get("outputs"):
                    for node in entry["outputs"].values():
                        if node.get("images"):
                            im = node["images"][0]
                            iv = client.get(f"{COMFY_URL}/view", timeout=30, params={
                                "filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                "type": im.get("type", "output")})
                            if iv.status_code < 400 and iv.content:
                                return {"image_b64": base64.b64encode(iv.content).decode(),
                                        "mime": "image/png", "engine": "comfyui"}
                    return None
                time.sleep(2.5)
    except Exception:
        return None
    return None


def edit(image_b64: str, instruction: str, denoise: float = 0.6, steps: int = 20, timeout_s: int = 600) -> dict | None:
    """Img2img редактирование: берёт исходное фото и меняет по инструкции."""
    try:
        raw = base64.b64decode(image_b64.split(",")[-1])
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, "PNG")
        buf.seek(0)

        with httpx.Client(timeout=30) as client:
            ckpt = _checkpoint(client)
            if not ckpt:
                return None
            # Загружаем изображение в ComfyUI
            files = {"image": ("edit_input.png", buf, "image/png")}
            up = client.post(f"{COMFY_URL}/upload/image", files=files, timeout=30)
            if up.status_code >= 400:
                return None
            name = up.json().get("name")
            if not name:
                return None

            wf = _img2img_workflow(ckpt, instruction, name, random.randint(1, 2_000_000_000), steps, denoise)
            pid = client.post(f"{COMFY_URL}/prompt", json={"prompt": wf}, timeout=30).json().get("prompt_id")
            if not pid:
                return None

            deadline = time.time() + timeout_s
            while time.time() < deadline:
                h = client.get(f"{COMFY_URL}/history/{pid}", timeout=15).json()
                entry = h.get(pid)
                if entry and entry.get("outputs"):
                    for node in entry["outputs"].values():
                        if node.get("images"):
                            iminfo = node["images"][0]
                            iv = client.get(f"{COMFY_URL}/view", timeout=30, params={
                                "filename": iminfo["filename"], "subfolder": iminfo.get("subfolder", ""),
                                "type": iminfo.get("type", "output")})
                            if iv.status_code < 400 and iv.content:
                                return {"image_b64": base64.b64encode(iv.content).decode(),
                                        "mime": "image/png", "engine": "comfyui-edit"}
                    return None
                time.sleep(2.5)
    except Exception:
        return None
    return None
