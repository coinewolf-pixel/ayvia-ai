#!/usr/bin/env bash
# Разворачивает на сервере ТОЧНУЮ копию GitHub (ветка main) и перезапускает ИИ.
# ВАЖНО: сервер — только зеркало репозитория. Правки делаются через git и
# пушатся в main; НЕ редактируй файлы прямо на сервере — они будут отброшены.
# Данные (data/, venv/, ComfyUI/ — в .gitignore) не трогаются.
set -e
cd "$(dirname "$0")"

git fetch --quiet origin main
BEFORE=$(git rev-parse HEAD 2>/dev/null || echo none)
AFTER=$(git rev-parse origin/main)

if [ "$BEFORE" != "$AFTER" ]; then
  echo "[ayvia-ai] обновление $AFTER — разворачиваю (reset --hard origin/main)…"
  git reset --hard -q origin/main
  if systemctl is-active --quiet ayvia-ai 2>/dev/null; then
    # сервер под systemd — перезапуск без двойного старта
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
