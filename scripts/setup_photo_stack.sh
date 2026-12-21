#!/usr/bin/env bash
# ============================================================
#  AYVIA Photo Stack на НОВОМ сервере
#  ComfyUI (:8188) + опционально SD-node (:7860)
#  Модели НЕ в git — качаем сюда.
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
COMFY_DIR="${COMFY_DIR:-$ROOT/ComfyUI}"

echo "========== Photo stack setup =========="
echo "root=$ROOT"

# 1) ComfyUI clone
if [ ! -d "$COMFY_DIR" ]; then
  echo "[1] clone ComfyUI..."
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
else
  echo "[1] ComfyUI уже есть: $COMFY_DIR"
fi

mkdir -p "$COMFY_DIR/models/checkpoints" "$COMFY_DIR/models/loras" "$COMFY_DIR/models/vae"

# 2) venv + deps (CPU-friendly torch если нет GPU)
echo "[2] ComfyUI venv..."
if [ ! -d "$COMFY_DIR/venv" ]; then
  python3 -m venv "$COMFY_DIR/venv"
fi
# shellcheck disable=SC1091
source "$COMFY_DIR/venv/bin/activate"
pip install -q --upgrade pip
# CPU torch (новый сервер без NVIDIA — безопасно)
if ! python -c "import torch" 2>/dev/null; then
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
pip install -q -r "$COMFY_DIR/requirements.txt" || true
deactivate || true

# 3) Базовая SD 1.5 модель (если пусто)
CKPT_DIR="$COMFY_DIR/models/checkpoints"
count=$(find "$CKPT_DIR" -name '*.safetensors' -o -name '*.ckpt' 2>/dev/null | wc -l)
echo "[3] checkpoints: $count"
if [ "$count" -eq 0 ]; then
  echo "  качаю v1-5-pruned-emaonly-fp16.safetensors (~2GB)..."
  wget -c -O "$CKPT_DIR/v1-5-pruned-emaonly-fp16.safetensors" \
    "https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/resolve/main/v1-5-pruned-emaonly-fp16.safetensors" \
    || wget -c -O "$CKPT_DIR/v1-5-pruned-emaonly-fp16.safetensors" \
    "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors" \
    || echo "  WARN: скачай checkpoint вручную в $CKPT_DIR"
fi

# 4) .env ayvia
echo "[4] .env IMAGE_ENGINE=comfyui"
if [ -f .env ]; then
  grep -q '^IMAGE_ENGINE=' .env && sed -i 's/^IMAGE_ENGINE=.*/IMAGE_ENGINE=comfyui/' .env || echo 'IMAGE_ENGINE=comfyui' >> .env
  grep -q '^COMFY_STEPS=' .env || echo 'COMFY_STEPS=28' >> .env
  grep -q '^COMFY_WIDTH=' .env || echo 'COMFY_WIDTH=768' >> .env
  grep -q '^COMFY_HEIGHT=' .env || echo 'COMFY_HEIGHT=768' >> .env
  grep -q '^ALLOW_NSFW=' .env || echo 'ALLOW_NSFW=1' >> .env
fi

# 5) systemd unit (опционально)
if [ "${INSTALL_SYSTEMD:-0}" = "1" ]; then
  echo "[5] systemd comfyui..."
  sudo tee /etc/systemd/system/ayvia-comfyui.service >/dev/null <<EOF
[Unit]
Description=AYVIA ComfyUI
After=network.target

[Service]
Type=simple
User=$(whoami)
WorkingDirectory=$COMFY_DIR
ExecStart=$COMFY_DIR/venv/bin/python main.py --listen 0.0.0.0 --port 8188 --cpu
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --now ayvia-comfyui
fi

echo ""
echo "========== Готово =========="
echo "Запуск ComfyUI вручную:"
echo "  cd $COMFY_DIR && source venv/bin/activate"
echo "  python main.py --listen 0.0.0.0 --port 8188 --cpu"
echo ""
echo "Проверка:"
echo "  curl -s http://127.0.0.1:8188/system_stats | head"
echo "  bash scripts/diagnose.sh"
echo "Автозапуск: INSTALL_SYSTEMD=1 bash scripts/setup_photo_stack.sh"
