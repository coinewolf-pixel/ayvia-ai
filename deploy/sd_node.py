from __future__ import annotations
"""
AYVIA SD CPU node (:7860).
При КАЖДОМ старте тянет обученную LoRA с Hugging Face (wolf77771/ayvia-models),
затем грузит Realistic Vision + LCM + AYVIA LoRA.
"""
import io
import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from diffusers import LCMScheduler, StableDiffusionPipeline

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "models_sd15"
LORA_DIR = CACHE_DIR / "ayvia_sd15_lora"
HF_REPO = os.getenv("HF_MODELS_REPO", "wolf77771/ayvia-models").strip()
HF_TOKEN = (os.getenv("HF_TOKEN") or "").strip() or None
_lock = threading.Lock()


def sync_ayvia_lora() -> bool:
    """Всегда скачать/обновить обученную LoRA с HF. Возвращает True если файлы на месте."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[sd_node] HF sync LoRA: {HF_REPO} -> {LORA_DIR}", flush=True)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=HF_REPO,
            allow_patterns=[
                "ayvia_sd15_lora/*",
                "ayvia_sd15_lora/**",
            ],
            local_dir=str(CACHE_DIR),
            token=HF_TOKEN,
            force_download=False,  # обновит, если на HF новее
        )
    except Exception as e:
        print(f"[sd_node] HF sync warning: {e}", flush=True)

    # возможные пути после snapshot
    candidates = [
        LORA_DIR / "adapter_model.safetensors",
        CACHE_DIR / "adapter_model.safetensors",
    ]
    for p in CACHE_DIR.rglob("adapter_model.safetensors"):
        candidates.append(p)

    for p in candidates:
        if p.is_file():
            # нормализуем в LORA_DIR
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
    print("[sd_node] LoRA файлов нет после sync — будет только LCM", flush=True)
    return False


has_ayvia = sync_ayvia_lora()

print("[sd_node] loading Realistic Vision (first run downloads base weights)...", flush=True)
pipe = StableDiffusionPipeline.from_pretrained(
    "SG161222/Realistic_Vision_V5.1_noVAE",
    torch_dtype=torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
    cache_dir=str(CACHE_DIR),
)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_lora_weights(
    "latent-consistency/lcm-lora-sdv1-5",
    adapter_name="lcm",
    cache_dir=str(CACHE_DIR),
)

if has_ayvia and (LORA_DIR / "adapter_model.safetensors").exists():
    pipe.load_lora_weights(str(LORA_DIR), adapter_name="ayvia")
    pipe.set_adapters(["lcm", "ayvia"], adapter_weights=[1.0, 0.75])
    print("[sd_node] AYVIA trained LoRA ON (from Hugging Face)", flush=True)
else:
    has_ayvia = False
    pipe.set_adapters(["lcm"], adapter_weights=[1.0])
    print("[sd_node] AYVIA LoRA missing — LCM only", flush=True)

pipe.to("cpu")
print("[sd_node] ready on :7860", flush=True)

NEG = (
    "(deformed iris, deformed pupils, semi-realistic, cgi, 3d, render, sketch, "
    "cartoon, drawing, anime:1.4), worst quality, low quality, jpeg artifacts, "
    "ugly, extra fingers, mutated hands, poorly drawn face, deformed, blurry, "
    "bad anatomy, doll, plastic skin, airbrushed, waxy"
)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            body = b"OK ayvia-lora" if has_ayvia else b"OK lcm-only"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            data = json.dumps(
                {"ok": True, "ayvia_lora": has_ayvia, "hf_repo": HF_REPO, "port": 7860}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/generate":
            self.send_response(404)
            self.end_headers()
            return
        ln = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(ln) or b"{}")
        p = str(body.get("prompt", "portrait of a woman")).strip()
        low = p.lower()
        is_col = any(w in low for w in ("ներկիր", "nerkir", "раскраск", "coloring", "line art"))
        if any(k in low for k in ("vertical", "portrait", "портрет")):
            w, h = 512, 768
        elif any(k in low for k in ("wide", "cinematic", "landscape", "пейзаж")):
            w, h = 768, 512
        else:
            w, h = 576, 576
        if is_col:
            full_p = (
                f"coloring book page, clean bold black ink outlines of {p}, "
                "pure white background, no shading, no color"
            )
            use_neg = "color, colorful, gray, shading, gradient, 3d, photo, shadows"
            cfg = 2.0
        else:
            full_p = (
                f"RAW photo, {p}, natural skin texture with pores, realistic lighting, "
                "85mm f1.8 lens, dslr, 8k uhd, unedited candid photography"
            )
            use_neg = NEG
            cfg = 1.6
        g = torch.Generator("cpu").manual_seed(random.randint(1, 2147483647))
        with _lock:
            if has_ayvia:
                pipe.set_adapters(
                    ["lcm", "ayvia"],
                    adapter_weights=[1.0, 0.0 if is_col else 0.75],
                )
            img = pipe(
                prompt=full_p,
                negative_prompt=use_neg,
                num_inference_steps=8,
                guidance_scale=cfg,
                width=w,
                height=h,
                generator=g,
            ).images[0]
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
