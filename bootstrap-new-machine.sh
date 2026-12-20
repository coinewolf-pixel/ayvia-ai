#!/usr/bin/env bash
# ============================================================
#  AYVIA — полная установка на НОВОЙ машине
#  Код из git НЕ содержит веса моделей (они большие).
#  Этот скрипт ставит зависимости и СКАЧИВАЕТ модели.
#
#    cd ~/ayvia-ai && git pull && bash bootstrap-new-machine.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

echo "========== AYVIA bootstrap (новая машина) =========="
echo "host: $(hostname)  user: $(whoami)  dir: $ROOT"

# ----- 1. Система -----
echo ""
echo "[1/7] apt packages..."
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    python3 python3-venv python3-pip git curl wget ffmpeg \
    build-essential ca-certificates
fi

# ----- 2. Ollama -----
echo ""
echo "[2/7] Ollama..."
if ! command -v ollama >/dev/null 2>&1; then
  echo "  ставим Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
else
  echo "  Ollama уже есть: $(command -v ollama)"
fi

# сервис ollama
if systemctl list-unit-files 2>/dev/null | grep -q ollama; then
  sudo systemctl enable --now ollama 2>/dev/null || true
fi
# на всякий случай поднять вручную
if ! curl -sf --max-time 2 http://127.0.0.1:11434/ >/dev/null 2>&1; then
  echo "  запускаю ollama serve..."
  nohup ollama serve > /tmp/ollama-serve.log 2>&1 &
  sleep 3
fi

echo "[3/7] Скачивание LLM (это долго, 4–10 ГБ)..."
pull() {
  local m="$1"
  echo "  >>> ollama pull $m"
  ollama pull "$m" || echo "  WARN: не скачалось $m"
}
# основные
pull "qwen2.5:7b-instruct-q4_K_M" || pull "qwen2.5:7b"
pull "qwen2.5vl:7b" || true
pull "qwen2.5-coder:7b" || true
# опционально NSFW (если есть место)
if [ "${PULL_NSFW:-1}" = "1" ]; then
  pull "dolphin-llama3" || true
fi
echo "  установленные модели:"
ollama list || true

# ----- 4. Python venv -----
echo ""
echo "[4/7] Python venv + pip..."
if [ ! -f .env ]; then
  cp .env.example .env
  echo "  создан .env из .env.example — при необходимости отредактируй"
fi
grep -q '^ALLOW_NSFW=' .env 2>/dev/null || echo 'ALLOW_NSFW=1' >> .env
grep -q '^OLLAMA_MODEL=' .env 2>/dev/null || echo 'OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M' >> .env
grep -q '^VISION_MODEL=' .env 2>/dev/null || echo 'VISION_MODEL=qwen2.5vl:7b' >> .env
grep -q '^OLLAMA_VISION_MODEL=' .env 2>/dev/null || echo 'OLLAMA_VISION_MODEL=qwen2.5vl:7b' >> .env
grep -q '^NSFW_MODEL=' .env 2>/dev/null || echo 'NSFW_MODEL=dolphin-llama3' >> .env
grep -q '^IMAGE_ENGINE=' .env 2>/dev/null || echo 'IMAGE_ENGINE=pollinations' >> .env

python3 -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip wheel
pip install -r requirements.txt
if [ -f requirements-platform.txt ]; then
  pip install -r requirements-platform.txt || pip install faster-whisper || true
fi
python -m playwright install chromium || true
python -m playwright install-deps chromium 2>/dev/null || true

mkdir -p data/voices data/bin data/bots data/hf_models data/tmp_media

# ----- 5. Piper TTS -----
echo ""
echo "[5/7] Piper (человеческие голоса, offline)..."
bash scripts/install_piper.sh || echo "  WARN: Piper частично — повтори позже: bash scripts/install_piper.sh"

# ----- 6. Platform mount + compile -----
echo ""
echo "[6/7] platform + compile..."
python3 scripts/ensure_platform_mount.py || true
python -m py_compile server.py 2>/dev/null && echo "  server.py OK" || echo "  WARN compile server"

# ----- 7. Запуск -----
echo ""
echo "[7/7] старт API..."
bash start.sh || true

echo ""
echo "========== ГОТОВО =========="
echo "  API:    http://127.0.0.1:8187/docs"
echo "  health: curl -s http://127.0.0.1:8187/"
echo "  models: ollama list"
echo "  голоса: curl -s http://127.0.0.1:8187/voices"
echo ""
echo "ComfyUI / SD — отдельно (большие веса, не в git):"
echo "  # по желанию позже"
echo "Туннель newai.ayvia.am:"
echo "  export AYVIA_LOCAL_URL=http://127.0.0.1:8187"
echo "  bash deploy/install-cloudflared.sh"
echo "=============================================="
