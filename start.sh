#!/usr/bin/env bash
# Запуск Ayvia AI: сервер (8187) + Telegram-бот.
# Не стартует второй раз, если порт уже занят рабочим процессом.
set -e
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "Нет .env — сначала: bash install.sh"
  exit 1
fi

echo "[ayvia-ai] окружение..."
python3 -m venv venv 2>/dev/null || true
# shellcheck disable=SC1091
source venv/bin/activate
pip install -q -r requirements.txt

# Порт 8187: если уже слушает — не дублируем
if ss -tuln 2>/dev/null | grep -q ':8187 '; then
  if curl -sf -o /dev/null --max-time 3 http://127.0.0.1:8187/ 2>/dev/null; then
    echo "[ayvia-ai] сервер уже работает на :8187 — не перезапускаю"
  else
    echo "[ayvia-ai] порт 8187 занят, но / не отвечает — освобождаю..."
    pkill -f "uvicorn server:app" 2>/dev/null || true
    fuser -k 8187/tcp 2>/dev/null || true
    sleep 2
  fi
fi

if ! ss -tuln 2>/dev/null | grep -q ':8187 '; then
  echo "[ayvia-ai] запускаю сервер на :8187..."
  nohup python -m uvicorn server:app --host 0.0.0.0 --port 8187 --timeout-keep-alive 120 > server.log 2>&1 &
  echo "[ayvia-ai] сервер PID $!"
  # ждём готовности
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if curl -sf -o /dev/null --max-time 2 http://127.0.0.1:8187/ 2>/dev/null; then
      echo "[ayvia-ai] сервер отвечает OK"
      break
    fi
    sleep 1
  done
  if ! curl -sf -o /dev/null --max-time 2 http://127.0.0.1:8187/ 2>/dev/null; then
    echo "[ayvia-ai] ERROR: сервер не поднялся. Смотри: tail -n 40 server.log"
    tail -n 20 server.log 2>/dev/null || true
    exit 1
  fi
fi

# Бот: не дублируем
if pgrep -f "python.*bot.py" >/dev/null 2>&1; then
  echo "[ayvia-ai] бот уже запущен"
else
  echo "[ayvia-ai] запускаю Telegram-бота..."
  nohup python bot.py > bot.log 2>&1 &
  echo "[ayvia-ai] бот PID $!"
fi

echo "[ayvia-ai] готово."
echo "  docs:  http://127.0.0.1:8187/docs"
echo "  health: bash scripts/healthcheck.sh"
echo "  log:   tail -f server.log"
