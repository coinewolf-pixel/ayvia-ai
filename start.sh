#!/usr/bin/env bash
# Запуск Ayvia AI: сервер (порт 8187) + Telegram-бот.
# Использование:  bash start.sh
set -e
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "=============================================================="
  echo " Создан файл .env из шаблона."
  echo " ОТКРОЙ его:   nano .env"
  echo " Впиши:"
  echo "   AYVIA_BOT_TOKEN  — токен от @BotFather"
  echo "   AYVIA_BASE_URL / AYVIA_MODEL — адрес и имя твоего Qwen"
  echo " Сохрани (Ctrl+O, Enter, Ctrl+X) и запусти снова: bash start.sh"
  echo "=============================================================="
  exit 1
fi

echo "[ayvia-ai] создаю окружение и ставлю библиотеки..."
python3 -m venv venv 2>/dev/null || true
source venv/bin/activate
pip install -q -r requirements.txt

echo "[ayvia-ai] запускаю сервер ИИ на порту 8187..."
nohup python -m uvicorn server:app --host 0.0.0.0 --port 8187 > server.log 2>&1 &
echo "[ayvia-ai] сервер запущен, PID $!"
sleep 2

echo "[ayvia-ai] запускаю Telegram-бота..."
nohup python bot.py > bot.log 2>&1 &
echo "[ayvia-ai] бот запущен, PID $!"

echo "[ayvia-ai] готово. Логи: server.log, bot.log"
echo "[ayvia-ai] проверь: http://<IP-сервера>:8187/docs  и напиши боту /start"
