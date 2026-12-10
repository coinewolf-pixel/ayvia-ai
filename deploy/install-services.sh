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

echo "[3/4] ставлю и включаю сервисы…"
cp "$DIR/deploy/ayvia-ai.service" "$DIR/deploy/ayvia-chain.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now ayvia-chain ayvia-ai

echo "[4/4] проверка…"
sleep 4
curl -s -o /dev/null -w "ayvia-chain :8167 -> HTTP %{http_code}\n" localhost:8167/ || true
curl -s -o /dev/null -w "ayvia-ai   :8187 -> HTTP %{http_code}\n" localhost:8187/ || true
echo "Готово. Теперь Ayvia стартует при загрузке сервера и сам перезапускается при сбое."
echo "Управление:  sudo systemctl restart ayvia-ai   |   sudo systemctl status ayvia-ai   |   journalctl -u ayvia-ai -n 50"
