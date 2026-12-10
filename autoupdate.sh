#!/usr/bin/env bash
# Авто-обновление: каждые 2 минуты проверяет GitHub и, если есть изменения,
# сам обновляет код и перезапускает сервер. Запускать один раз:
#   nohup bash autoupdate.sh > ~/autoupdate.log 2>&1 &
# Остановить:  pkill -f autoupdate.sh
cd "$(dirname "$0")"
echo "[autoupdate] включено. Проверяю GitHub каждые 2 минуты и обновляюсь сам."
while true; do
  bash update.sh
  sleep 120
done
