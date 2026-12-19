#!/usr/bin/env bash
# Второй CPU-узел фотореализма (Realistic Vision + LCM + AYVIA LoRA) на :7860
# + systemd автозапуск.
#
# Запуск от пользователя ayvia (не обязательно root для venv):
#   export HF_TOKEN=hf_...
#   bash deploy/install-sd-node.sh
# systemd:
#   sudo bash deploy/install-sd-node.sh --enable-systemd
set -euo pipefail

ENABLE_SYSTEMD=0
for a in "$@"; do
  [ "$a" = "--enable-systemd" ] && ENABLE_SYSTEMD=1
done

USER_NAME="${SUDO_USER:-${USER:-ayvia}}"
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6 || echo "$HOME")"
SD_DIR="${HOME_DIR}/ayvia_image_node"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== AYVIA SD CPU node -> $SD_DIR (user=$USER_NAME) ==="

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN не задан. Private LoRA wolf77771/ayvia-models может не скачаться."
  echo "  export HF_TOKEN=hf_xxx"
fi

mkdir -p "$SD_DIR/models_sd15"
cd "$SD_DIR"

if [ ! -d .venv_sd ]; then
  python3 -m venv .venv_sd
fi
.venv_sd/bin/pip install -q --upgrade pip
.venv_sd/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu 2>/dev/null \
  || .venv_sd/bin/pip install -q torch
.venv_sd/bin/pip install -q "diffusers>=0.30" transformers accelerate peft huggingface-hub pillow safetensors

# LoRA AYVIA (если есть токен / публичный доступ)
if [ -n "${HF_TOKEN:-}" ]; then
  echo "[download] AYVIA LoRA from HF..."
  HF_TOKEN="$HF_TOKEN" .venv_sd/bin/python - <<'PY'
import os
from huggingface_hub import snapshot_download
token = os.environ.get("HF_TOKEN") or None
try:
    snapshot_download(
        repo_id="wolf77771/ayvia-models",
        allow_patterns="ayvia_sd15_lora/*",
        local_dir="models_sd15",
        token=token,
    )
    print("OK: ayvia_sd15_lora")
except Exception as e:
    print("SKIP LoRA:", e)
PY
fi

# .env для systemd EnvironmentFile
if [ -n "${HF_TOKEN:-}" ]; then
  printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$SD_DIR/.env"
  chmod 600 "$SD_DIR/.env"
fi

# Код ноды
cat > "$SD_DIR/sd_node.py" << 'PY'
from __future__ import annotations

import io
import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from diffusers import LCMScheduler, StableDiffusionPipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "models_sd15")
LORA_DIR = os.path.join(CACHE_DIR, "ayvia_sd15_lora")
_lock = threading.Lock()

print("[sd_node] loading Realistic Vision (first run downloads weights)...", flush=True)
pipe = StableDiffusionPipeline.from_pretrained(
    "SG161222/Realistic_Vision_V5.1_noVAE",
    torch_dtype=torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
    cache_dir=CACHE_DIR,
)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_lora_weights(
    "latent-consistency/lcm-lora-sdv1-5",
    adapter_name="lcm",
    cache_dir=CACHE_DIR,
)

has_ayvia = False
if os.path.exists(os.path.join(LORA_DIR, "adapter_model.safetensors")):
    pipe.load_lora_weights(LORA_DIR, adapter_name="ayvia")
    pipe.set_adapters(["lcm", "ayvia"], adapter_weights=[1.0, 0.75])
    has_ayvia = True
    print("[sd_node] AYVIA LoRA ON", flush=True)
else:
    pipe.set_adapters(["lcm"], adapter_weights=[1.0])
    print("[sd_node] AYVIA LoRA not found — LCM only", flush=True)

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
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK")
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
PY

echo "[ok] sd_node.py written"

if [ "$ENABLE_SYSTEMD" = "1" ]; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "Нужен sudo для systemd: sudo HF_TOKEN=... bash deploy/install-sd-node.sh --enable-systemd"
    exit 1
  fi
  # убить ручной процесс на 7860 если есть
  fuser -k 7860/tcp 2>/dev/null || true
  sed -e "s|/home/ayvia/ayvia_image_node|$SD_DIR|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      -e "s|Group=ayvia|Group=$USER_NAME|g" \
      "$REPO_DIR/deploy/ayvia-sd-node.service" > /etc/systemd/system/ayvia-sd-node.service
  systemctl daemon-reload
  systemctl enable --now ayvia-sd-node.service
  sleep 2
  systemctl --no-pager --full status ayvia-sd-node.service | head -n 20 || true
  echo "SD node: systemctl status ayvia-sd-node"
  echo "Health:  curl -s http://127.0.0.1:7860/health"
else
  echo "Файлы готовы. Запуск вручную:"
  echo "  $SD_DIR/.venv_sd/bin/python $SD_DIR/sd_node.py"
  echo "Автозапуск:"
  echo "  sudo bash $REPO_DIR/deploy/install-sd-node.sh --enable-systemd"
fi
