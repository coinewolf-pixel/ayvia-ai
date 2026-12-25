from __future__ import annotations
"""
AYVIA SDXL Image Node (:7860).
CUDA (float16) when a GPU is present, otherwise CPU (bfloat16).
Default model: SG161222/RealVisXL_V4.0_Lightning.
Optional trained HF checkpoint / LoRA via env or active_image_model.json.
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

try:
    import torch
    from PIL import Image
    from diffusers import (
        EulerDiscreteScheduler,
        StableDiffusionXLImg2ImgPipeline,
        StableDiffusionXLPipeline,
    )
    _RUNTIME_OK = True
except Exception:  # tests import helpers without the SDXL runtime
    torch = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    EulerDiscreteScheduler = None  # type: ignore[assignment]
    StableDiffusionXLImg2ImgPipeline = None  # type: ignore[assignment]
    StableDiffusionXLPipeline = None  # type: ignore[assignment]
    _RUNTIME_OK = False

BASE_DIR = Path(os.getenv("SD_NODE_BASE_DIR") or "/home/n-ayvia/ayvia_image_node")
CACHE_DIR = BASE_DIR / "models_sdxl"
MODEL_ID = "SG161222/RealVisXL_V4.0_Lightning"
DEFAULT_LORA_SCALE = 0.8

if _RUNTIME_OK:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16
else:
    DEVICE = "cpu"
    DTYPE = "bfloat16"

# RealVisXL Lightning + Euler trailing: CFG 1.0–2.5, 4–8 steps.
DEFAULT_STEPS = int(os.getenv("SD_STEPS", "8"))
DEFAULT_CFG = float(os.getenv("SD_CFG", "1.8"))
LIGHTNING_MIN_CFG = 1.0
LIGHTNING_MAX_CFG = 2.5
LIGHTNING_MIN_STEPS = 4
LIGHTNING_MAX_STEPS = 8
_lock = threading.Lock()

pipe = None
img2img_pipe = None
_ACTIVE = {
    "custom_model": None,
    "active_lora": None,
    "lora_scale": DEFAULT_LORA_SCALE,
    "lora_trigger": "",
    "hf_manifest": None,
    "load_error": None,
    "model": MODEL_ID,
}


def _env_thread_count(name: str) -> int | None:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except Exception:
        return None
    if value < 1:
        return None
    return value


def _cpu_infer_threads() -> int:
    """Leave cores free for uvicorn + Ollama while SDXL runs on CPU.

    Explicit SD_NUM_THREADS wins, then OMP_NUM_THREADS (systemd drop-in),
    otherwise reserve cores from the machine CPU count.
    """
    n = os.cpu_count() or 4
    explicit = _env_thread_count("SD_NUM_THREADS")
    if explicit is None:
        explicit = _env_thread_count("OMP_NUM_THREADS")
    if explicit is not None:
        return max(1, min(explicit, n))
    if n >= 8:
        reserved = 4
    elif n >= 4:
        reserved = 2
    else:
        reserved = 1
    return max(1, n - reserved)


if _RUNTIME_OK and DEVICE == "cpu":
    _THREADS = _cpu_infer_threads()
    os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))
    torch.set_num_threads(_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def hf_models_dir() -> Path:
    raw = (os.getenv("SD_HF_MODELS_DIR") or "").strip()
    if raw:
        return Path(raw)
    return BASE_DIR / "hf_models"


def read_active_image_manifest(directory: Path | None = None) -> dict:
    """Load active_image_model.json written by hf_model_sync.py."""
    root = directory or hf_models_dir()
    path = root / "active_image_model.json"
    if not path.is_file():
        alt = BASE_DIR / "active_image_model.json"
        path = alt if alt.is_file() else path
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"[sd_node] manifest read error: {type(e).__name__}: {e}", flush=True)
        return {}


def resolve_image_selection(manifest: dict | None = None) -> dict:
    man = dict(manifest if manifest is not None else read_active_image_manifest())
    custom = (os.getenv("SD_CUSTOM_MODEL_PATH") or man.get("custom_model_path") or "").strip() or None
    lora = (os.getenv("SD_LORA_PATH") or man.get("lora_path") or "").strip() or None
    trigger = (os.getenv("SD_LORA_TRIGGER") or man.get("lora_trigger") or "").strip()
    raw_scale = os.getenv("SD_LORA_SCALE")
    if raw_scale is None or str(raw_scale).strip() == "":
        raw_scale = man.get("lora_scale", DEFAULT_LORA_SCALE)
    try:
        scale = float(raw_scale)
    except Exception:
        scale = DEFAULT_LORA_SCALE
    scale = max(0.0, min(1.5, scale))
    if custom and not Path(custom).exists():
        print(f"[sd_node] custom model path missing: {custom}", flush=True)
        custom = None
    if lora and not Path(lora).exists():
        print(f"[sd_node] LoRA path missing: {lora}", flush=True)
        lora = None
    return {
        "custom_model": custom,
        "active_lora": lora,
        "lora_scale": scale,
        "lora_trigger": trigger,
        "hf_manifest": man or None,
    }


def apply_lora_trigger(prompt: str, trigger: str | None = None) -> str:
    trig = (trigger if trigger is not None else _ACTIVE.get("lora_trigger") or "").strip()
    text = (prompt or "").strip()
    if not trig:
        return text
    if trig.lower() in text.lower():
        return text
    return f"{trig}, {text}" if text else trig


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


def _load_custom_checkpoint(path: str):
    p = Path(path)
    kwargs = {
        "low_cpu_mem_usage": True,
        **_dtype_kwargs(),
    }
    if p.is_dir() or (p / "model_index.json").is_file():
        folder = str(p if p.is_dir() else p.parent)
        try:
            return StableDiffusionXLPipeline.from_pretrained(folder, local_files_only=True, **kwargs)
        except TypeError:
            alt = dict(kwargs)
            if "torch_dtype" in alt:
                alt["dtype"] = alt.pop("torch_dtype")
            else:
                alt["torch_dtype"] = alt.pop("dtype", DTYPE)
            return StableDiffusionXLPipeline.from_pretrained(folder, local_files_only=True, **alt)
    if not hasattr(StableDiffusionXLPipeline, "from_single_file"):
        raise RuntimeError("diffusers has no StableDiffusionXLPipeline.from_single_file")
    try:
        return StableDiffusionXLPipeline.from_single_file(str(p), **kwargs)
    except TypeError:
        alt = dict(kwargs)
        if "torch_dtype" in alt:
            alt["dtype"] = alt.pop("torch_dtype")
        else:
            alt["torch_dtype"] = alt.pop("dtype", DTYPE)
        return StableDiffusionXLPipeline.from_single_file(str(p), **alt)


def _apply_lora(target_pipe, lora_path: str, scale: float):
    path = Path(lora_path)
    weight = path.name if path.is_file() else None
    folder = str(path.parent if path.is_file() else path)
    try:
        if weight:
            target_pipe.load_lora_weights(folder, weight_name=weight)
        else:
            target_pipe.load_lora_weights(folder)
    except TypeError:
        target_pipe.load_lora_weights(str(path))
    if hasattr(target_pipe, "fuse_lora"):
        try:
            target_pipe.fuse_lora(lora_scale=scale)
            return target_pipe
        except Exception:
            pass
    if hasattr(target_pipe, "set_adapters"):
        try:
            target_pipe.set_adapters(["default"], adapter_weights=[scale])
        except Exception:
            pass
    return target_pipe


def _prepare_pipe(pipe):
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config,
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
    return pipe


def load_runtime(selection: dict | None = None) -> dict:
    """Load default RealVisXL, optionally swapping in a trained HF checkpoint/LoRA."""
    global pipe, img2img_pipe, _ACTIVE
    if not _RUNTIME_OK:
        raise RuntimeError("SDXL runtime (torch/diffusers) is not available")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sel = selection or resolve_image_selection()
    _ACTIVE.update(sel)
    _ACTIVE["load_error"] = None
    _ACTIVE["model"] = MODEL_ID
    custom = sel.get("custom_model")
    lora = sel.get("active_lora")
    scale = float(sel.get("lora_scale") or DEFAULT_LORA_SCALE)
    loaded = None
    used_custom = False
    used_lora = False
    try:
        if custom:
            print(f"[sd_node] loading custom HF checkpoint {custom} on {DEVICE} ({DTYPE})...", flush=True)
            loaded = _load_custom_checkpoint(custom)
            used_custom = True
            _ACTIVE["model"] = custom
        else:
            print(f"[sd_node] loading {MODEL_ID} on {DEVICE} ({DTYPE})...", flush=True)
            loaded = _load_sdxl_pipe()
        if lora:
            print(f"[sd_node] loading LoRA {lora} scale={scale}...", flush=True)
            loaded = _apply_lora(loaded, lora, scale)
            used_lora = True
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(
            f"[sd_node] custom HF checkpoint/LoRA failed ({err}); "
            f"falling back to {MODEL_ID}",
            flush=True,
        )
        _ACTIVE["load_error"] = err
        _ACTIVE["custom_model"] = None
        _ACTIVE["active_lora"] = None
        _ACTIVE["model"] = MODEL_ID
        used_custom = False
        used_lora = False
        loaded = _load_sdxl_pipe()
    loaded = _prepare_pipe(loaded)
    pipe = loaded
    img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
    if not used_lora:
        _ACTIVE["active_lora"] = None if _ACTIVE.get("load_error") else _ACTIVE.get("active_lora")
    print(
        f"[sd_node] ready on :7860 | model={_ACTIVE['model']} | device={DEVICE} | "
        f"scheduler=euler_trailing | steps={DEFAULT_STEPS} | cfg={DEFAULT_CFG} | vae=fp32 | "
        f"lora={_ACTIVE.get('active_lora')} | custom={_ACTIVE.get('custom_model')}",
        flush=True,
    )
    return dict(_ACTIVE)


NEG = (
    "extra limbs, extra legs, extra arms, detached limb, fused limbs, bad anatomy, "
    "deformed body, mutated hands, extra fingers, deformed face, deformed mouth, "
    "bad teeth, cross-eyed, pixelated, artifacts, "
    "oil painting, painterly, illustration, cgi, 3d render, plastic skin, "
    "airbrushed, blurry, low quality, jpeg artifacts, watermark, text"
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
    quality = (
        "candid raw DSLR photograph, clean natural skin, sharp focus, "
        "soft natural daylight"
    )
    photo = f"{short_p}, {quality}" if short_p else quality
    photo = apply_lora_trigger(photo)
    return (photo, NEG, False)


def _build_edit_prompt(p: str) -> tuple[str, str]:
    """Правка: сначала само изменение, потом identity/качество. CLIP режет хвост."""
    short_p = " ".join(_neutralize_photo_prompt(p).split()[:72])
    body = (
        f"{short_p}, clearly visible requested change, same person, same face, "
        "raw DSLR photograph, natural skin pores, sharp individual hair strands"
    )
    return (apply_lora_trigger(body), NEG)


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


def status_payload() -> dict:
    dtype = str(DTYPE).replace("torch.", "")
    return {
        "ok": True,
        "device": DEVICE,
        "dtype": dtype,
        "model": _ACTIVE.get("model") or MODEL_ID,
        "scheduler": "euler_trailing",
        "steps": DEFAULT_STEPS,
        "cfg": DEFAULT_CFG,
        "vae": "float32",
        "cache_dir": str(CACHE_DIR),
        "port": 7860,
        "active_lora": _ACTIVE.get("active_lora"),
        "custom_model": _ACTIVE.get("custom_model"),
        "lora_scale": _ACTIVE.get("lora_scale"),
        "lora_trigger": _ACTIVE.get("lora_trigger") or "",
        "hf_manifest": _ACTIVE.get("hf_manifest"),
        "load_error": _ACTIVE.get("load_error"),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            body = b"OK sdxl"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            data = json.dumps(status_payload()).encode()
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
    load_runtime()
    ThreadingHTTPServer(("0.0.0.0", 7860), Handler).serve_forever()
