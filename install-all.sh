#!/usr/bin/env bash
# Полная установка Ayvia «с нуля» + Piper + зависимости.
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
    build-essential 2>/dev/null || true
fi

echo "[2] .env..."
if [ ! -f .env ]; then
  cp .env.example .env
fi
grep -q '^ALLOW_NSFW=' .env || echo 'ALLOW_NSFW=1' >> .env
grep -q '^NSFW_MODEL=' .env || echo 'NSFW_MODEL=dolphin-llama3' >> .env
grep -q '^OLLAMA_MODEL=' .env || echo 'OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M' >> .env
grep -q '^IMAGE_ENGINE=' .env || echo 'IMAGE_ENGINE=sd-node' >> .env

echo "[3] venv + pip..."
python3 -m venv venv 2>/dev/null || true
# shellcheck disable=SC1091
source venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -m playwright install chromium 2>/dev/null || true

echo "[4] data + identity..."
mkdir -p data/train_media data/voices data/tmp_media data/hf_models data/bin data/bots
python - <<'PY' 2>/dev/null || true
from identity import set_identity, get_identity
import os
set_identity(name=os.getenv("AYVIA_NAME", "Ayvia"), gender="female", uncensored=True)
print("identity:", get_identity().get("name"))
PY

echo "[5] Piper human voices (offline)..."
bash scripts/install_piper.sh || echo "  piper install partial — можно повторить позже"

echo "[6] Ollama models..."
if command -v ollama >/dev/null 2>&1; then
  ollama pull qwen2.5:7b-instruct-q4_K_M 2>/dev/null || ollama pull qwen2.5:7b 2>/dev/null || true
  ollama pull qwen2.5vl:7b 2>/dev/null || true
else
  echo "  Ollama не найдена"
fi

echo "[7] HF LoRA optional..."
if [ -n "${HF_TOKEN:-}" ]; then
  bash scripts/download_hf_models.sh 2>/dev/null || true
fi

echo "[8] compile check..."
python -m py_compile server.py ai_backend.py media.py identity.py bots_manager.py voice.py 2>/dev/null && echo "  OK" || true

echo ""
echo "Дальше:"
echo "  bash start.sh"
echo "  sudo bash deploy/install-services.sh"
echo "  curl -s http://127.0.0.1:8187/voices"
echo "========== done =========="
