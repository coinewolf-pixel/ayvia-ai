#!/usr/bin/env bash
# Включает таймер авто-синка обученных моделей с Hugging Face.
# Не качает базовые публичные модели и не трогает текущий чат, пока в HF_MODELS_REPO нет нового .gguf.
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="${SUDO_USER:-${USER:-ayvia}}"
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6)"
AYVIA_DIR="${HOME_DIR}/ayvia-ai"
if [ ! -d "$AYVIA_DIR" ]; then
  AYVIA_DIR="$DIR"
fi

sed -e "s|/home/ayvia/ayvia-ai|$AYVIA_DIR|g" \
    -e "s|User=ayvia|User=$USER_NAME|g" \
    -e "s|Group=ayvia|Group=$USER_NAME|g" \
    "$DIR/deploy/ayvia-hf-sync.service" > /etc/systemd/system/ayvia-hf-sync.service
cp -f "$DIR/deploy/ayvia-hf-sync.timer" /etc/systemd/system/ayvia-hf-sync.timer
systemctl daemon-reload
systemctl enable --now ayvia-hf-sync.timer
systemctl start ayvia-hf-sync.service || true

echo "timer: $(systemctl is-enabled ayvia-hf-sync.timer) / $(systemctl is-active ayvia-hf-sync.timer)"
echo "status:"
curl -sS --max-time 8 "http://127.0.0.1:8187/api/hf-sync/status?key=${AYVIA_ADMIN_KEY:-}" || true
echo
echo "Проверка:"
echo "  systemctl list-timers ayvia-hf-sync.timer"
echo "  journalctl -u ayvia-hf-sync.service -n 40 --no-pager"
