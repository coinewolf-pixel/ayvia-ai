#!/usr/bin/env bash
# ============================================================
#  Ayvia AI — быстрая установка на НОВЫЙ сервер (Ubuntu)
#  Запуск:  bash install.sh
#  После:   bash start.sh   или   sudo bash deploy/setup-all.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")"
DIR="$(pwd)"

echo "========== Ayvia AI: установка =========="

# --- 1. Система ---
if command -v apt-get >/dev/null 2>&1; then
  echo "[1/6] пакеты системы..."
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3 python3-venv python3-pip git curl ffmpeg \
    build-essential 2>/dev/null || true
fi

# --- 2. .env ---
if [ ! -f .env ]; then
  echo "[2/6] создаю .env из шаблона..."
  cp .env.example .env
  # разумные дефолты под квант Ollama
  grep -q '^AYVIA_BASE_URL=' .env || echo 'AYVIA_BASE_URL=http://localhost:11434/v1' >> .env
  grep -q '^AYVIA_API_KEY=' .env || echo 'AYVIA_API_KEY=ollama' >> .env
  if ! grep -q 'q4_K_M\|OLLAMA_MODEL' .env 2>/dev/null; then
    {
      echo ''
      echo 'OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M'
      echo 'AYVIA_MODEL=qwen2.5:7b-instruct-q4_K_M'
      echo 'VISION_MODEL=qwen2.5vl:7b'
      echo 'OLLAMA_VISION_MODEL=qwen2.5vl:7b'
      echo 'IMAGE_ENGINE=comfyui'
    } >> .env
  fi
  echo "  -> отредактируй .env при необходимости: nano .env"
else
  echo "[2/6] .env уже есть"
fi

# --- 3. venv + pip ---
echo "[3/6] Python venv + зависимости..."
python3 -m venv venv 2>/dev/null || true
# shellcheck disable=SC1091
source venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Playwright браузер (агент) — не падаем, если нет сети
echo "[3b] playwright chromium (если нужно)..."
python -m playwright install --with-deps chromium 2>/dev/null || \
  python -m playwright install chromium 2>/dev/null || \
  echo "  (playwright пропущен — агент браузера может не работать)"

# --- 4. Каталоги данных ---
echo "[4/6] data/..."
mkdir -p data/train_media data/voices data/tmp_media data/last_preview

# --- 5. Ollama (если есть) — квант-модели ---
echo "[5/6] Ollama..."
if command -v ollama >/dev/null 2>&1; then
  echo "  тяну квантованные модели (может занять время)..."
  ollama pull qwen2.5:7b-instruct-q4_K_M 2>/dev/null || ollama pull qwen2.5:7b 2>/dev/null || true
  ollama pull qwen2.5vl:7b 2>/dev/null || true
else
  echo "  Ollama не найдена. Установи: https://ollama.com/download"
  echo "  потом: ollama pull qwen2.5:7b-instruct-q4_K_M && ollama pull qwen2.5vl:7b"
fi

# --- 6. Синтаксис Python ---
echo "[6/6] проверка синтаксиса..."
python -m py_compile server.py ai_backend.py media.py worker.py dataset_trainer.py quant_runtime.py 2>/dev/null \
  && echo "  OK: основные модули компилируются" \
  || echo "  WARNING: py_compile нашёл проблемы — смотри вывод выше"

echo ""
echo "========== Готово =========="
echo "Запуск:     bash start.sh"
echo "Проверка:   bash scripts/healthcheck.sh"
echo "Systemd:    sudo bash deploy/setup-all.sh"
echo "API docs:   http://<IP>:8187/docs"
echo ""
