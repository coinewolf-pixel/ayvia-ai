from __future__ import annotations
"""
AYVIA SD Image Node (:7860).
Автоматически использует CUDA (float16) при наличии GPU, иначе CPU (float32).
Модель: Realistic Vision V5.1 + VAE sd-vae-ft-mse + DPM++ 2M Karras + AYVIA LoRA.
Эндпоинты: GET /health, GET /status, POST /generate, POST /edit (img2img).
"""
import base64
import io
import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionPipeline,
)

BASE_DIR = Path("/home/n-ayvia/ayvia_image_node")
CACHE_DIR = BASE_DIR / "models_sd15"
LORA_DIR = CACHE_DIR / "ayvia_sd15_lora"
HF_REPO = os.getenv("HF_MODELS_REPO", "wolf77771/ayvia-models").strip()
HF_TOKEN = (os.getenv("HF_TOKEN") or "").strip() or None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
DEFAULT_STEPS = int(os.getenv("SD_STEPS", "24" if DEVICE == "cuda" else "20"))
DEFAULT_CFG = float(os.getenv("SD_CFG", "6.2"))
LORA_WEIGHT = float(os.getenv("SD_LORA_WEIGHT", "0.75"))
_lock = threading.Lock()


def sync_ayvia_lora() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[sd_node] HF sync LoRA: {HF_REPO} -> {LORA_DIR}", flush=True)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=HF_REPO,
            allow_patterns=["ayvia_sd15_lora/*", "ayvia_sd15_lora/**"],
            local_dir=str(CACHE_DIR),
            token=HF_TOKEN,
            force_download=False,
        )
    except Exception as e:
        print(f"[sd_node] HF sync warning: {e}", flush=True)

    candidates = [
        LORA_DIR / "adapter_model.safetensors",
        CACHE_DIR / "adapter_model.safetensors",
        *CACHE_DIR.rglob("adapter_model.safetensors"),
    ]
    for p in candidates:
        if p.is_file():
            if p.parent != LORA_DIR:
                LORA_DIR.mkdir(parents=True, exist_ok=True)
                for f in p.parent.iterdir():
                    dest = LORA_DIR / f.name
                    if not dest.exists():
                        try:
                            dest.write_bytes(f.read_bytes())
                        except Exception:
                            pass
            print(f"[sd_node] LoRA OK: {p}", flush=True)
            return True
    print("[sd_node] LoRA not found — base Realistic Vision only", flush=True)
    return False


has_ayvia = sync_ayvia_lora()

print(f"[sd_node] loading Realistic Vision V5.1 on {DEVICE} ({DTYPE})...", flush=True)
vae = AutoencoderKL.from_pretrained(
    "stabilityai/sd-vae-ft-mse",
    torch_dtype=DTYPE,
    cache_dir=str(CACHE_DIR),
)
pipe = StableDiffusionPipeline.from_pretrained(
    "SG161222/Realistic_Vision_V5.1_noVAE",
    vae=vae,
    torch_dtype=DTYPE,
    safety_checker=None,
    requires_safety_checker=False,
    cache_dir=str(CACHE_DIR),
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    use_karras_sigmas=True,
    algorithm_type="dpmsolver++",
)

if has_ayvia and (LORA_DIR / "adapter_model.safetensors").exists():
    try:
        from safetensors.torch import load_file

        sd = load_file(str(LORA_DIR / "adapter_model.safetensors"))
        clean_sd = {k.replace("base_model.model.", ""): v for k, v in sd.items()}
        pipe.load_lora_weights(clean_sd, adapter_name="ayvia", prefix=None)
        pipe.set_adapters(["ayvia"], adapter_weights=[LORA_WEIGHT])
        print(f"[sd_node] AYVIA LoRA ON (weight={LORA_WEIGHT})", flush=True)
    except Exception as e:
        print(f"[sd_node] AYVIA LoRA skip ({e})", flush=True)
        has_ayvia = False
else:
    has_ayvia = False

pipe.enable_attention_slicing()
pipe.to(DEVICE)
img2img_pipe = StableDiffusionImg2ImgPipeline.from_pipe(pipe)

print(
    f"[sd_node] ready on :7860 | device={DEVICE} | scheduler=DPM++2M-Karras | steps={DEFAULT_STEPS} | cfg={DEFAULT_CFG}",
    flush=True,
)

NEG = (
    "deformed iris, deformed pupils, semi-realistic, cgi, 3d, render, sketch, "
    "cartoon, drawing, anime, worst quality, low quality, jpeg artifacts, "
    "ugly, extra fingers, mutated hands, poorly drawn face, deformed, blurry, "
    "bad anatomy, doll, plastic skin, airbrushed, waxy, watermark, text"
)


def _build_prompt(p: str) -> tuple[str, str, bool]:
    low = p.lower()
    is_col = any(w in low for w in ("ներկիր", "nerkir", "раскраск", "coloring", "line art"))
    short_p = " ".join(p.split()[:42])
    if is_col:
        return (
            f"coloring book page, clean black ink outlines, white background, {short_p}",
            "color, colorful, gray, shading, gradient, 3d, photo, shadows, blurry",
            True,
        )
    return (
        f"RAW photo, 85mm f/1.8, realistic lighting, natural skin, detailed eyes, {short_p}",
        NEG,
        False,
    )


def _parse_seed(raw) -> int:
    try:
        if raw is None or str(raw).strip() == "":
            return random.randint(1, 2147483647)
        v = int(raw)
        if v < 0:
            return random.randint(1, 2147483647)
        return v % 2147483647 or 1
    except Exception:
        return random.randint(1, 2147483647)


def _fit_size(im: Image.Image, max_side: int = 768) -> Image.Image:
    w, h = im.size
    scale = min(max_side / max(w, h), 1.0)
    nw = max(256, int(w * scale) // 8 * 8)
    nh = max(256, int(h * scale) // 8 * 8)
    return im.resize((nw, nh), Image.LANCZOS)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            body = b"OK ayvia-lora" if has_ayvia else b"OK base"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            data = json.dumps(
                {
                    "ok": True,
                    "device": DEVICE,
                    "scheduler": "dpm++_2m_karras",
                    "steps": DEFAULT_STEPS,
                    "cfg": DEFAULT_CFG,
                    "ayvia_lora": has_ayvia,
                    "hf_repo": HF_REPO,
                    "port": 7860,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        ln = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(ln) or b"{}")

        if self.path == "/generate":
            p = str(body.get("prompt", "portrait of a woman")).strip()
            low = p.lower()
            if any(k in low for k in ("vertical", "portrait", "портрет")):
                w, h = 512, 768
            elif any(k in low for k in ("wide", "cinematic", "landscape", "пейзаж")):
                w, h = 768, 512
            else:
                w, h = 576, 576
            w = int(body.get("width", w)) // 8 * 8
            h = int(body.get("height", h)) // 8 * 8
            steps = int(body.get("steps", DEFAULT_STEPS))
            cfg = float(body.get("cfg", DEFAULT_CFG))
            full_p, use_neg, is_col = _build_prompt(p)
            seed = _parse_seed(body.get("seed"))
            g = torch.Generator(DEVICE).manual_seed(seed)
            with _lock:
                if has_ayvia:
                    pipe.set_adapters(["ayvia"], adapter_weights=[0.0 if is_col else LORA_WEIGHT])
                img = pipe(
                    prompt=full_p,
                    negative_prompt=use_neg,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    width=w,
                    height=h,
                    generator=g,
                ).images[0]
            self._send_png(img)
            return

        if self.path == "/edit":
            img_b64 = str(body.get("image_b64", "")).strip()
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            if not img_b64:
                self.send_response(400)
                self.end_headers()
                return
            p = str(body.get("prompt", "")).strip()
            denoise = float(body.get("denoise", 0.45))
            steps = int(body.get("steps", DEFAULT_STEPS))
            cfg = float(body.get("cfg", DEFAULT_CFG))
            full_p, use_neg, is_col = _build_prompt(p)
            src = _fit_size(Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB"))
            seed = _parse_seed(body.get("seed"))
            g = torch.Generator(DEVICE).manual_seed(seed)
            with _lock:
                if has_ayvia:
                    pipe.set_adapters(["ayvia"], adapter_weights=[0.0 if is_col else LORA_WEIGHT])
                img = img2img_pipe(
                    prompt=full_p,
                    negative_prompt=use_neg,
                    image=src,
                    strength=max(0.15, min(0.85, denoise)),
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    generator=g,
                ).images[0]
            self._send_png(img)
            return

        self.send_response(404)
        self.end_headers()

    def _send_png(self, img: Image.Image) -> None:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:  # noqa: ANN002
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 7860), Handler).serve_forever()
