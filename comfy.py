from __future__ import annotations
"""
Ayvia ComfyUI — локальная генерация (:8188).
Качество: выше steps/CFG, 768, negative без NSFW-бана если ALLOW_NSFW=1.
"""
import base64
import io
import os
import random
import time

import httpx
from PIL import Image

COMFY_URL = (os.getenv("COMFY_URL") or "http://127.0.0.1:8188").rstrip("/")

# качество по умолчанию (CPU — можно снизить через env)
COMFY_WIDTH = int(os.getenv("COMFY_WIDTH", "768"))
COMFY_HEIGHT = int(os.getenv("COMFY_HEIGHT", "768"))
COMFY_STEPS = int(os.getenv("COMFY_STEPS", "28"))
COMFY_CFG = float(os.getenv("COMFY_CFG", "7.0"))
COMFY_TIMEOUT = int(os.getenv("COMFY_TIMEOUT", "300"))


def _allow_nsfw() -> bool:
    v = (os.getenv("ALLOW_NSFW") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _negative() -> str:
    quality = (
        "lowres, blurry, bad anatomy, bad hands, extra fingers, missing fingers, "
        "deformed, disfigured, watermark, text, signature, jpeg artifacts, "
        "worst quality, low quality, amateur"
    )
    if _allow_nsfw():
        return quality
    return "nsfw, nude, naked, nudity, sexual, " + quality


def available() -> bool:
    try:
        return httpx.get(f"{COMFY_URL}/system_stats", timeout=5).status_code < 400
    except Exception:
        return False


def _checkpoint(client: httpx.Client) -> str | None:
    try:
        data = client.get(f"{COMFY_URL}/object_info/CheckpointLoaderSimple", timeout=10).json()
        names = data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        if not names:
            return None
        # предпочитаем realist / epic / dream если есть
        for prefer in ("realistic", "Realistic", "epicrealism", "dreamshaper", "juggernaut"):
            for n in names:
                if prefer.lower() in n.lower():
                    return n
        return names[0]
    except Exception:
        return None


def _workflow(ckpt: str, prompt: str, seed: int, w: int, h: int, steps: int) -> dict:
    return {
        "3": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": steps, "cfg": COMFY_CFG,
            "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": 1.0,
            "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": _negative(), "clip": ["4", 1]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ayvia", "images": ["8", 0]}},
    }


def _img2img_workflow(ckpt: str, prompt: str, image_name: str, seed: int, steps: int, denoise: float) -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["1", 2]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": _negative(), "clip": ["1", 1]}},
        "6": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": steps, "cfg": COMFY_CFG,
            "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": denoise,
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["3", 0]}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ayvia_edit", "images": ["7", 0]}},
    }


def generate(prompt: str, width: int | None = None, height: int | None = None,
             steps: int | None = None, timeout_s: int | None = None) -> dict | None:
    w = width or COMFY_WIDTH
    h = height or COMFY_HEIGHT
    st = steps or COMFY_STEPS
    timeout_s = timeout_s or COMFY_TIMEOUT
    try:
        with httpx.Client(timeout=30) as client:
            ckpt = _checkpoint(client)
            if not ckpt:
                return None
            wf = _workflow(ckpt, prompt, random.randint(1, 2_000_000_000), w, h, st)
            pid = client.post(f"{COMFY_URL}/prompt", json={"prompt": wf}, timeout=30).json().get("prompt_id")
            if not pid:
                return None
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                hist = client.get(f"{COMFY_URL}/history/{pid}", timeout=15).json()
                entry = hist.get(pid)
                if entry and entry.get("outputs"):
                    for node in entry["outputs"].values():
                        if node.get("images"):
                            im = node["images"][0]
                            iv = client.get(f"{COMFY_URL}/view", timeout=30, params={
                                "filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                "type": im.get("type", "output")})
                            if iv.status_code < 400 and iv.content:
                                return {
                                    "image_b64": base64.b64encode(iv.content).decode(),
                                    "mime": "image/png",
                                    "engine": "comfyui",
                                    "ckpt": ckpt,
                                    "steps": st,
                                    "size": f"{w}x{h}",
                                }
                    return None
                time.sleep(2.0)
    except Exception:
        return None
    return None


def edit(image_b64: str, instruction: str, denoise: float = 0.55,
         steps: int | None = None, timeout_s: int | None = None) -> dict | None:
    st = steps or max(20, COMFY_STEPS - 4)
    timeout_s = timeout_s or COMFY_TIMEOUT
    try:
        raw = base64.b64decode(image_b64.split(",")[-1])
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        # ограничим сторону для CPU
        max_side = int(os.getenv("COMFY_EDIT_MAX", "768"))
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        buf.seek(0)

        with httpx.Client(timeout=30) as client:
            ckpt = _checkpoint(client)
            if not ckpt:
                return None
            files = {"image": ("edit_input.png", buf, "image/png")}
            up = client.post(f"{COMFY_URL}/upload/image", files=files, timeout=30)
            if up.status_code >= 400:
                return None
            name = up.json().get("name")
            if not name:
                return None
            wf = _img2img_workflow(ckpt, instruction, name, random.randint(1, 2_000_000_000), st, denoise)
            pid = client.post(f"{COMFY_URL}/prompt", json={"prompt": wf}, timeout=30).json().get("prompt_id")
            if not pid:
                return None
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                hist = client.get(f"{COMFY_URL}/history/{pid}", timeout=15).json()
                entry = hist.get(pid)
                if entry and entry.get("outputs"):
                    for node in entry["outputs"].values():
                        if node.get("images"):
                            iminfo = node["images"][0]
                            iv = client.get(f"{COMFY_URL}/view", timeout=30, params={
                                "filename": iminfo["filename"],
                                "subfolder": iminfo.get("subfolder", ""),
                                "type": iminfo.get("type", "output")})
                            if iv.status_code < 400 and iv.content:
                                return {
                                    "image_b64": base64.b64encode(iv.content).decode(),
                                    "mime": "image/png",
                                    "engine": "comfyui-edit",
                                    "denoise": denoise,
                                }
                    return None
                time.sleep(2.0)
    except Exception:
        return None
    return None
