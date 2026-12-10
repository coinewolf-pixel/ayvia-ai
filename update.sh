#!/usr/bin/env bash
# Проверяет GitHub и, если есть новая версия, обновляет и перезапускает ИИ + бота.
# Запускается вручную (bash update.sh) или по расписанию (cron) — см. README.
set -e
cd "$(dirname "$0")"

BEFORE=$(git rev-parse HEAD 2>/dev/null || echo none)
git pull --quiet
AFTER=$(git rev-parse HEAD)

if [ "$BEFORE" != "$AFTER" ]; then
  echo "[ayvia-ai] найдено обновление ($AFTER) — перезапускаю..."
  if systemctl is-active --quiet ayvia-ai 2>/dev/null; then
    # сервер под управлением systemd — перезапускаем через него (без двойного запуска)
    sudo -n systemctl restart ayvia-chain ayvia-ai 2>/dev/null \
      || echo "[ayvia-ai] нужен sudo для перезапуска: sudo systemctl restart ayvia-ai ayvia-chain"
  else
    pkill -f "uvicorn server:app" 2>/dev/null || true
    pkill -f "bot.py" 2>/dev/null || true
    sleep 1
    bash start.sh
  fi
else
  echo "[ayvia-ai] обновлений нет."
fi
