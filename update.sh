#!/usr/bin/env bash
# Разворачивает на сервере ТОЧНУЮ копию GitHub (ветка main) и перезапускает ИИ.
set -e
cd "$(dirname "$0")"

git fetch --quiet origin main
BEFORE=$(git rev-parse HEAD 2>/dev/null || echo none)
AFTER=$(git rev-parse origin/main)

if [ "$BEFORE" != "$AFTER" ]; then
  echo "[ayvia-ai] обновление $AFTER — разворачиваю (reset --hard origin/main)…"
  git reset --hard -q origin/main
  python3 scripts/ensure_platform_mount.py 2>/dev/null || true
  if systemctl is-active --quiet ayvia-ai 2>/dev/null; then
    sudo -n systemctl restart ayvia-chain ayvia-ai 2>/dev/null \
      || echo "[ayvia-ai] нужен sudo: sudo systemctl restart ayvia-ai ayvia-chain"
  else
    pkill -f "uvicorn server:app" 2>/dev/null || true
    pkill -f "bot.py" 2>/dev/null || true
    sleep 1
    bash start.sh
  fi
else
  echo "[ayvia-ai] обновлений нет."
fi
