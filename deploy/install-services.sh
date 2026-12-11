#!/usr/bin/env bash
# Делает так, чтобы Ayvia сам поднимался после перезагрузки и перезапускался при сбое.
# Запуск:  sudo bash deploy/install-services.sh
set -e
DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "[1/4] проверяю окружение (venv + зависимости)…"
if [ ! -d "$DIR/venv" ]; then
  sudo -u ayvia python3 -m venv "$DIR/venv"
fi
sudo -u ayvia "$DIR/venv/bin/pip" install -q -r "$DIR/requirements.txt" || true

echo "[2/4] останавливаю старые ручные процессы (освобождаю порты)…"
pkill -f "uvicorn server:app" 2>/dev/null || true
pkill -f "uvicorn chain:app" 2>/dev/null || true
sleep 2

echo "[3/5] ставлю sudoers (перезапуск без пароля для авто-апдейта)…"
install -m 0440 "$DIR/deploy/ayvia-sudoers" /etc/sudoers.d/ayvia
visudo -cf /etc/sudoers.d/ayvia >/dev/null && echo "  sudoers OK" || { echo "  ОШИБКА sudoers — удаляю"; rm -f /etc/sudoers.d/ayvia; }

echo "[4/5] ставлю и включаю сервисы (ИИ, чейн, авто-апдейт)…"
cp "$DIR/deploy/ayvia-ai.service" "$DIR/deploy/ayvia-chain.service" \
   "$DIR/deploy/ayvia-autoupdate.service" /etc/systemd/system/
# ComfyUI — только если установлен (его venv на месте)
if [ -x "/home/ayvia/ayvia-ai/ComfyUI/venv/bin/python" ]; then
  cp "$DIR/deploy/ayvia-comfy.service" /etc/systemd/system/
  COMFY="ayvia-comfy"
  echo "  ComfyUI найден — добавляю ayvia-comfy в автозапуск"
else
  COMFY=""
  echo "  ComfyUI не найден — пропускаю (картинки идут через Pollinations)"
fi
systemctl daemon-reload
systemctl enable --now ayvia-chain ayvia-ai ayvia-autoupdate $COMFY

echo "[5/5] проверка…"
sleep 4
curl -s -o /dev/null -w "ayvia-chain :8167 -> HTTP %{http_code}\n" localhost:8167/ || true
curl -s -o /dev/null -w "ayvia-ai   :8187 -> HTTP %{http_code}\n" localhost:8187/ || true
systemctl is-active ayvia-autoupdate | sed 's/^/autoupdate -> /'
echo "Готово. Ayvia стартует при загрузке, сам перезапускается при сбое и сам подтягивает обновления из GitHub."
echo "Управление:  sudo systemctl restart ayvia-ai   |   sudo systemctl status ayvia-ai   |   journalctl -u ayvia-ai -n 50"
