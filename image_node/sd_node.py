from __future__ import annotations
"""
AYVIA SDXL Image Node (:7860).
CUDA (float16) when a GPU is present, otherwise CPU (bfloat16).
Model: SG161222/RealVisXL_V4.0_Lightning.
Endpoints: GET /health, GET /status, POST /generate, POST /edit (img2img).
"""
import base64
import gc
import inspect
import io
import json
import os
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image
from diffusers import (
    DPMSolverMultistepScheduler,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
)

BASE_DIR = Path("/home/n-ayvia/ayvia_image_node")
CACHE_DIR = BASE_DIR / "models_sdxl"
MODEL_ID = "SG161222/RealVisXL_V4.0_Lightning"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16
# RealVisXL Lightning: CFG 1.0–2.0, 4–6 steps. Higher values deep-fry the image.
DEFAULT_STEPS = int(os.getenv("SD_STEPS", "6"))
DEFAULT_CFG = float(os.getenv("SD_CFG", "1.5"))
LIGHTNING_MIN_CFG = 1.0
LIGHTNING_MAX_CFG = 2.0
LIGHTNING_MIN_STEPS = 4
LIGHTNING_MAX_STEPS = 6
_lock = threading.Lock()

def _cpu_infer_threads() -> int:
    """Leave cores free for uvicorn + Ollama while SDXL runs on CPU."""
    n = os.cpu_count() or 4
    if n >= 8:
        reserved = 4
    elif n >= 4:
        reserved = 2
    else:
        reserved = 1
    return max(1, n - reserved)


if DEVICE == "cpu":
    _THREADS = _cpu_infer_threads()
    os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))
    torch.set_num_threads(_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _dtype_kwargs() -> dict:
    """Pass dtype in a way that works on older and newer diffusers."""
    try:
        params = inspect.signature(StableDiffusionXLPipeline.from_pretrained).parameters
    except (TypeError, ValueError):
        params = {}
    if "dtype" in params and "torch_dtype" not in params:
        return {"dtype": DTYPE}
    return {"torch_dtype": DTYPE}


def _load_sdxl_pipe():
    kwargs = {
        "variant": "fp16",
        "use_safetensors": True,
        "cache_dir": str(CACHE_DIR),
        "low_cpu_mem_usage": True,
        **_dtype_kwargs(),
    }
    try:
        return StableDiffusionXLPipeline.from_pretrained(MODEL_ID, **kwargs)
    except TypeError:
        alt = dict(kwargs)
        if "torch_dtype" in alt:
            alt["dtype"] = alt.pop("torch_dtype")
        else:
            alt["torch_dtype"] = alt.pop("dtype", DTYPE)
        return StableDiffusionXLPipeline.from_pretrained(MODEL_ID, **alt)


print(f"[sd_node] loading {MODEL_ID} on {DEVICE} ({DTYPE})...", flush=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
pipe = _load_sdxl_pipe()
# DPM++ 2M (non-SDE) + trailing Karras stays crisp on Lightning.
# SDE injects extra noise that turns dark walls and skin into painterly smears.
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    use_karras_sigmas=True,
    algorithm_type="dpmsolver++",
    timestep_spacing="trailing",
)
pipe.to(DEVICE)
# SDXL VAE in fp16/bf16 burns highlights and blotches color. Keep decode in float32
# on both CUDA and CPU; tiling/slicing below keep the extra VAE memory bounded.
if hasattr(pipe, "upcast_vae"):
    pipe.upcast_vae()
elif hasattr(pipe, "vae"):
    pipe.vae.to(dtype=torch.float32)
if hasattr(pipe, "vae") and hasattr(pipe.vae, "config"):
    try:
        pipe.vae.config.force_upcast = True
    except Exception:
        pass
try:
    pipe.enable_attention_slicing(1)
except Exception:
    pipe.enable_attention_slicing()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
    pipe.vae.enable_slicing()
img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)

print(
    f"[sd_node] ready on :7860 | model={MODEL_ID} | device={DEVICE} | "
    f"scheduler=dpmsolver++-karras-trailing | steps={DEFAULT_STEPS} | cfg={DEFAULT_CFG} | vae=fp32",
    flush=True,
)

NEG = (
    "oil painting, painting, painterly, brush strokes, brushstrokes, illustration, "
    "digital art, cgi, 3d render, airbrushed, smudged, plastic skin, oversaturated, "
    "deep fried, deformed face, deformed iris, deformed pupils, semi-realistic, "
    "3d, render, sketch, cartoon, drawing, anime, worst quality, low quality, "
    "jpeg artifacts, ugly, extra fingers, mutated hands, poorly drawn face, "
    "deformed, blurry, bad anatomy, extra limbs, doll, waxy, watermark, text"
)

_ART_TRIGGER_RE = re.compile(
    r"\b(8k|4k|uhd|hdr|hyper[- ]?realistic|masterpiece|best quality|"
    r"ultra[- ]detailed|highly detailed|sharp focus|artstation|"
    r"trending on artstation|unreal engine|octane(?: render)?|digital art)\b",
    re.I,
)


def _neutralize_photo_prompt(p: str) -> str:
    """Drop CGI/digital-art buzzwords that push RealVisXL Lightning into painting."""
    t = _ART_TRIGGER_RE.sub(" ", p or "")
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,+", ", ", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t


def _build_prompt(p: str) -> tuple[str, str, bool]:
    cleaned = _neutralize_photo_prompt(p)
    low = cleaned.lower()
    is_col = any(w in low for w in ("ներկիր", "nerkir", "раскраск", "coloring", "line art"))
    short_p = " ".join(cleaned.split()[:64])
    if is_col:
        return (
            f"coloring book page, clean black ink outlines, white background, {short_p}",
            "color, colorful, gray, shading, gradient, 3d, photo, shadows, blurry",
            True,
        )
    return (
        "raw DSLR photograph, natural skin pores, subtle natural freckles, "
        f"sharp individual hair strands, natural soft studio lighting, {short_p}",
        NEG,
        False,
    )


def _build_edit_prompt(p: str) -> tuple[str, str]:
    """Правка: сначала само изменение, потом identity/качество. CLIP режет хвост."""
    short_p = " ".join(_neutralize_photo_prompt(p).split()[:72])
    return (
        f"{short_p}, clearly visible requested change, same person, same face, "
        "raw DSLR photograph, natural skin pores, sharp individual hair strands",
        NEG,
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


def _round8(value, default: int) -> int:
    try:
        v = int(value)
    except Exception:
        v = default
    return max(8, v) // 8 * 8


def _clamp_cfg(raw) -> float:
    try:
        v = float(raw)
    except Exception:
        v = DEFAULT_CFG
    return max(LIGHTNING_MIN_CFG, min(LIGHTNING_MAX_CFG, v))


def _clamp_steps(raw) -> int:
    try:
        v = int(raw)
    except Exception:
        v = DEFAULT_STEPS
    return max(LIGHTNING_MIN_STEPS, min(LIGHTNING_MAX_STEPS, v))


def _default_max_side() -> int:
    # Native SDXL long side. 32 GB RAM + VAE tiling keep this safe on CPU.
    return 1216


def _pick_size(prompt: str, body: dict) -> tuple[int, int]:
    low = prompt.lower()
    # Native SDXL buckets. 768px CPU sizes were starving full-body anatomy.
    portrait, landscape, square = (832, 1216), (1216, 832), (1024, 1024)
    full_body = any(
        k in low
        for k in (
            "full body", "full-body", "fullbody", "full length", "standing",
            "в полный рост", "полный рост", "во весь рост",
        )
    )
    person = bool(
        re.search(
            r"\b(woman|man|girl|person|portrait|poses?|девушка|женщина|мужчина|портрет)\b"
            r"|looking at the camera",
            low,
        )
    )
    if full_body or person or any(k in low for k in ("vertical", "portrait", "портрет")):
        w, h = portrait
    elif any(k in low for k in ("wide", "cinematic", "landscape", "пейзаж")):
        w, h = landscape
    else:
        w, h = square
    if "width" in body:
        w = _round8(body.get("width"), w)
    if "height" in body:
        h = _round8(body.get("height"), h)
    return w, h


def _fit_size(im: Image.Image, max_side: int | None = None) -> Image.Image:
    if max_side is None:
        max_side = _default_max_side()
    w, h = im.size
    scale = min(max_side / max(w, h), 1.0)
    nw = max(256, int(w * scale) // 8 * 8)
    nh = max(256, int(h * scale) // 8 * 8)
    return im.resize((nw, nh), Image.LANCZOS)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            body = b"OK sdxl"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            data = json.dumps(
                {
                    "ok": True,
                    "device": DEVICE,
                    "dtype": str(DTYPE).replace("torch.", ""),
                    "model": MODEL_ID,
                    "scheduler": "dpmsolver++_karras_trailing",
                    "steps": DEFAULT_STEPS,
                    "cfg": DEFAULT_CFG,
                    "vae": "float32",
                    "cache_dir": str(CACHE_DIR),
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
            w, h = _pick_size(p, body)
            steps = _clamp_steps(body.get("steps", DEFAULT_STEPS))
            cfg = _clamp_cfg(body.get("cfg", DEFAULT_CFG))
            full_p, use_neg, _is_col = _build_prompt(p)
            seed = _parse_seed(body.get("seed"))
            g = torch.Generator(DEVICE).manual_seed(seed)
            with _lock:
                with torch.inference_mode():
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
            try:
                img_b64 = str(body.get("image_b64", "")).strip()
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                if not img_b64:
                    self._send_json(400, {"error": "нужно исходное изображение"})
                    return
                p = str(body.get("prompt", "")).strip()
                denoise = float(body.get("denoise", 0.58))
                steps = _clamp_steps(body.get("steps", DEFAULT_STEPS))
                cfg = _clamp_cfg(body.get("cfg", DEFAULT_CFG))
                full_p, use_neg = _build_edit_prompt(p)
                src = _fit_size(
                    Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB"),
                    max_side=_default_max_side(),
                )
                seed = _parse_seed(body.get("seed"))
                g = torch.Generator(DEVICE).manual_seed(seed)
                with _lock:
                    with torch.inference_mode():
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
            except Exception as e:
                self._send_json(500, {"error": f"sd-node /edit: {type(e).__name__}: {e}"})
            return

        self.send_response(404)
        self.end_headers()

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_png(self, img: Image.Image) -> None:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = buf.getvalue()
        buf.close()
        gc.collect()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:  # noqa: ANN002
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 7860), Handler).serve_forever()
