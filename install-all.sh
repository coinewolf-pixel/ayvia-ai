#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "========== AYVIA install-all =========="

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3 python3-venv python3-pip git curl ffmpeg build-essential 2>/dev/null || true
fi

if [ ! -f .env ]; then cp .env.example .env; fi
grep -q '^ALLOW_NSFW=' .env || echo 'ALLOW_NSFW=1' >> .env
grep -q '^OLLAMA_MODEL=' .env || echo 'OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M' >> .env

python3 -m venv venv 2>/dev/null || true
# shellcheck disable=SC1091
source venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
pip install -q -r requirements-platform.txt 2>/dev/null || pip install -q faster-whisper 2>/dev/null || true
python -m playwright install chromium 2>/dev/null || true

mkdir -p data/voices data/bin data/bots data/hf_models
bash scripts/install_piper.sh || true
python3 scripts/ensure_platform_mount.py || true

if command -v ollama >/dev/null 2>&1; then
  ollama pull qwen2.5:7b-instruct-q4_K_M 2>/dev/null || ollama pull qwen2.5:7b 2>/dev/null || true
fi

python -m py_compile server.py ayvia_platform/api.py platform_hooks.py 2>/dev/null && echo compile OK || true
echo "UI: /voice-ui/  API: /v1/health  Signal: /ws/signal/room1"
echo "========== done =========="
