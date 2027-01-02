#!/usr/bin/env bash
# SD CPU-нода :7860 — при каждом старте тянет обученную LoRA с Hugging Face.
#
#   export HF_TOKEN=hf_...
#   bash deploy/install-sd-node.sh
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
HF_REPO="${HF_MODELS_REPO:-wolf77771/ayvia-models}"

echo "=== AYVIA SD node -> $SD_DIR (HF LoRA always on start) ==="

mkdir -p "$SD_DIR/models_sd15"
cd "$SD_DIR"

if [ ! -d .venv_sd ]; then
  python3 -m venv .venv_sd
fi
.venv_sd/bin/pip install -q --upgrade pip
.venv_sd/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu 2>/dev/null \
  || .venv_sd/bin/pip install -q torch
.venv_sd/bin/pip install -q "diffusers>=0.30" transformers accelerate peft huggingface-hub pillow safetensors

# актуальный sd_node.py из репозитория (SDXL + optional HF LoRA/checkpoint)
if [ -f "$REPO_DIR/image_node/sd_node.py" ]; then
  cp -f "$REPO_DIR/image_node/sd_node.py" "$SD_DIR/sd_node.py"
  echo "[ok] sd_node.py from image_node (RealVisXL SDXL, optional HF LoRA)"
  if [ -f "$REPO_DIR/image_node/lineart.py" ]; then
    cp -f "$REPO_DIR/image_node/lineart.py" "$SD_DIR/lineart.py"
    echo "[ok] lineart.py from image_node"
  fi
elif [ -f "$REPO_DIR/deploy/sd_node.py" ]; then
  cp -f "$REPO_DIR/deploy/sd_node.py" "$SD_DIR/sd_node.py"
  echo "[ok] sd_node.py from deploy/"
else
  echo "ERROR: нет $REPO_DIR/image_node/sd_node.py"
  exit 1
fi
mkdir -p "$SD_DIR/hf_models" "$SD_DIR/lineart_models"
if [ -f "$REPO_DIR/deploy/fetch-lineart-models.sh" ]; then
  LINEART_MODEL_DIR="$SD_DIR/lineart_models" SD_NODE_PYTHON="$SD_DIR/.venv_sd/bin/python" \
    bash "$REPO_DIR/deploy/fetch-lineart-models.sh" || echo "WARNING: lineart weights will be fetched later"
fi

# .env
{
  echo "HF_MODELS_REPO=$HF_REPO"
  if [ -n "${HF_TOKEN:-}" ]; then
    echo "HF_TOKEN=$HF_TOKEN"
  fi
} > "$SD_DIR/.env"
chmod 600 "$SD_DIR/.env"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: без HF_TOKEN private LoRA может не скачаться. export HF_TOKEN=hf_xxx"
fi

# первая синхронизация сейчас
echo "[download] trained LoRA from $HF_REPO ..."
set +e
HF_TOKEN="${HF_TOKEN:-}" HF_MODELS_REPO="$HF_REPO" \
  .venv_sd/bin/python -c "
from pathlib import Path
import os
from huggingface_hub import snapshot_download
sd = Path('models_sd15'); sd.mkdir(exist_ok=True)
try:
    snapshot_download(repo_id=os.environ.get('HF_MODELS_REPO','wolf77771/ayvia-models'),
                      allow_patterns=['ayvia_sd15_lora/*','ayvia_sd15_lora/**'],
                      local_dir=str(sd), token=os.environ.get('HF_TOKEN') or None)
    print('OK first sync')
except Exception as e:
    print('sync later on service start:', e)
"
set -e

if [ "$ENABLE_SYSTEMD" = "1" ]; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "Нужен sudo: sudo HF_TOKEN=... bash deploy/install-sd-node.sh --enable-systemd"
    exit 1
  fi
  fuser -k 7860/tcp 2>/dev/null || true
  sed -e "s|/home/ayvia/ayvia_image_node|$SD_DIR|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      -e "s|Group=ayvia|Group=$USER_NAME|g" \
      -e "s|HF_MODELS_REPO=wolf77771/ayvia-models|HF_MODELS_REPO=$HF_REPO|g" \
      "$REPO_DIR/deploy/ayvia-sd-node.service" > /etc/systemd/system/ayvia-sd-node.service
  systemctl daemon-reload
  systemctl enable --now ayvia-sd-node.service
  sleep 2
  systemctl --no-pager --full status ayvia-sd-node.service | head -n 25 || true
  echo "Health: curl -s http://127.0.0.1:7860/health"
  echo "Status: curl -s http://127.0.0.1:7860/status"
else
  echo "Готово. Ручной старт:"
  echo "  cd $SD_DIR && .venv_sd/bin/python sd_node.py"
  echo "Автозапуск:"
  echo "  sudo bash $REPO_DIR/deploy/install-sd-node.sh --enable-systemd"
fi
