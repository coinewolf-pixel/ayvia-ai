#!/usr/bin/env bash
# Полная установка Ayvia «с нуля» + зависимости + синхронизация.
#   bash install-all.sh
set -euo pipefail
cd "$(dirname "$0")"
DIR="$(pwd)"

echo "========== AYVIA install-all =========="

if command -v apt-get >/dev/null 2>&1; then
  echo "[1] system packages..."
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3 python3-venv python3-pip git curl ffmpeg \
    build-essential libnss3 libatk1.0-0 libatk-bridge2.0-0 \
    libcups2 libdrm2 libxkbcommon0 libxcomposite1 libxdamage1 \
    libxfixes3 libxrandr2 libgbm1 libasound2t64 2>/dev/null \
    || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3 python3-venv python3-pip git curl ffmpeg build-essential || true
fi

echo "[2] .env..."
if [ ! -f .env ]; then
  cp .env.example .env
fi
grep -q '^ALLOW_NSFW=' .env || echo 'ALLOW_NSFW=1' >> .env
grep -q '^NSFW_MODEL=' .env || echo 'NSFW_MODEL=dolphin-llama3' >> .env
grep -q '^OLLAMA_MODEL=' .env || echo 'OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M' >> .env
grep -q '^IMAGE_ENGINE=' .env || echo 'IMAGE_ENGINE=sd-node' >> .env
grep -q '^SD_NODE_URL=' .env || echo 'SD_NODE_URL=http://127.0.0.1:7860' >> .env
grep -q '^AYVIA_NAME=' .env || echo 'AYVIA_NAME=Ayvia' >> .env

echo "[3] venv + pip..."
python3 -m venv venv 2>/dev/null || true
# shellcheck disable=SC1091
source venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -m playwright install chromium 2>/dev/null || true

echo "[4] data dirs + identity..."
mkdir -p data/train_media data/voices data/tmp_media data/hf_models
python - <<'PY'
from identity import set_identity, get_identity
import os
set_identity(
    name=os.getenv("AYVIA_NAME", "Ayvia"),
    gender=os.getenv("AYVIA_GENDER", "female"),
    uncensored=True,
    network_name=os.getenv("AYVIA_NETWORK_NAME", "Ayvia AI"),
)
print("identity:", get_identity())
PY

echo "[5] Ollama quant models (if installed)..."
if command -v ollama >/dev/null 2>&1; then
  ollama pull qwen2.5:7b-instruct-q4_K_M 2>/dev/null || ollama pull qwen2.5:7b 2>/dev/null || true
  ollama pull qwen2.5vl:7b 2>/dev/null || true
  ollama pull dolphin-llama3 2>/dev/null || true
else
  echo "  Ollama не найдена — поставь с https://ollama.com"
fi

echo "[6] HF LoRA (optional)..."
if [ -n "${HF_TOKEN:-}" ]; then
  bash scripts/download_hf_models.sh 2>/dev/null || true
else
  echo "  HF_TOKEN не задан — LoRA скачается при старте SD-ноды, если токен в .env"
fi

echo "[7] py_compile..."
python -m py_compile server.py ai_backend.py media.py identity.py worker.py 2>/dev/null && echo "  OK" || true

echo ""
echo "Дальше:"
echo "  bash start.sh"
echo "  sudo bash deploy/install-services.sh"
echo "  export HF_TOKEN=... && bash deploy/install-sd-node.sh --enable-systemd"
echo "  bash scripts/healthcheck.sh"
echo "========== done =========="
