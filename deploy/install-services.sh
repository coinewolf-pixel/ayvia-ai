#!/usr/bin/env bash
# Автозапуск Ayvia после reboot + рестарт при сбое.
# Запуск:  sudo bash deploy/install-services.sh
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="${SUDO_USER:-ayvia}"
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6)"
AYVIA_DIR="${HOME_DIR}/ayvia-ai"

if [ ! -d "$AYVIA_DIR" ]; then
  AYVIA_DIR="$DIR"
fi

echo "=== Ayvia systemd install (user=$USER_NAME dir=$AYVIA_DIR) ==="

echo "[1/5] venv + зависимости..."
if [ ! -d "$AYVIA_DIR/venv" ]; then
  sudo -u "$USER_NAME" python3 -m venv "$AYVIA_DIR/venv"
fi
sudo -u "$USER_NAME" "$AYVIA_DIR/venv/bin/pip" install -q -r "$AYVIA_DIR/requirements.txt" || true

echo "[2/5] останавливаю ручные процессы (порты)..."
pkill -f "uvicorn server:app" 2>/dev/null || true
pkill -f "python.*bot.py" 2>/dev/null || true
fuser -k 8187/tcp 2>/dev/null || true
sleep 2

echo "[3/5] sudoers для auto-update..."
if [ -f "$DIR/deploy/ayvia-sudoers" ]; then
  install -m 0440 "$DIR/deploy/ayvia-sudoers" /etc/sudoers.d/ayvia
  visudo -cf /etc/sudoers.d/ayvia >/dev/null && echo "  sudoers OK" || {
    echo "  sudoers BAD — удаляю"; rm -f /etc/sudoers.d/ayvia
  }
fi

echo "[4/5] unit-файлы..."
# Подставляем реального пользователя/пути, если не ayvia
sed -e "s|/home/ayvia/ayvia-ai|$AYVIA_DIR|g" \
    -e "s|User=ayvia|User=$USER_NAME|g" \
    -e "s|Group=ayvia|Group=$USER_NAME|g" \
    "$DIR/deploy/ayvia-ai.service" > /etc/systemd/system/ayvia-ai.service

if [ -f "$DIR/deploy/ayvia-chain.service" ]; then
  sed -e "s|/home/ayvia/ayvia-ai|$AYVIA_DIR|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      "$DIR/deploy/ayvia-chain.service" > /etc/systemd/system/ayvia-chain.service
fi

if [ -f "$DIR/deploy/ayvia-autoupdate.service" ]; then
  sed -e "s|/home/ayvia/ayvia-ai|$AYVIA_DIR|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      "$DIR/deploy/ayvia-autoupdate.service" > /etc/systemd/system/ayvia-autoupdate.service
fi

if [ -f "$DIR/deploy/ayvia-hf-sync.service" ]; then
  sed -e "s|/home/ayvia/ayvia-ai|$AYVIA_DIR|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      -e "s|Group=ayvia|Group=$USER_NAME|g" \
      "$DIR/deploy/ayvia-hf-sync.service" > /etc/systemd/system/ayvia-hf-sync.service
fi
if [ -f "$DIR/deploy/ayvia-hf-sync.timer" ]; then
  cp -f "$DIR/deploy/ayvia-hf-sync.timer" /etc/systemd/system/ayvia-hf-sync.timer
fi

UNITS="ayvia-ai"
[ -f /etc/systemd/system/ayvia-chain.service ] && UNITS="$UNITS ayvia-chain"
[ -f /etc/systemd/system/ayvia-autoupdate.service ] && UNITS="$UNITS ayvia-autoupdate"
[ -f /etc/systemd/system/ayvia-hf-sync.timer ] && UNITS="$UNITS ayvia-hf-sync.timer"

if [ -x "$AYVIA_DIR/ComfyUI/venv/bin/python" ]; then
  sed -e "s|/home/ayvia/ayvia-ai|$AYVIA_DIR|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      -e "s|Group=ayvia|Group=$USER_NAME|g" \
      "$DIR/deploy/ayvia-comfy.service" > /etc/systemd/system/ayvia-comfy.service
  UNITS="$UNITS ayvia-comfy"
  echo "  + ayvia-comfy"
fi

# SD CPU node (:7860), если уже установлен
SD_DIR="${HOME_DIR}/ayvia_image_node"
if [ -x "$SD_DIR/.venv_sd/bin/python" ] && [ -f "$SD_DIR/sd_node.py" ]; then
  sed -e "s|/home/ayvia/ayvia_image_node|$SD_DIR|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      -e "s|Group=ayvia|Group=$USER_NAME|g" \
      "$DIR/deploy/ayvia-sd-node.service" > /etc/systemd/system/ayvia-sd-node.service
  UNITS="$UNITS ayvia-sd-node"
  echo "  + ayvia-sd-node (:7860)"
fi

systemctl daemon-reload
# shellcheck disable=SC2086
systemctl enable --now $UNITS

echo "[5/5] проверка..."
sleep 3
for u in $UNITS; do
  printf "  %-20s %s\n" "$u" "$(systemctl is-active "$u" 2>/dev/null || echo unknown)"
done
curl -s -o /dev/null -w "  HTTP :8187 -> %{http_code}\n" --max-time 5 http://127.0.0.1:8187/ || true
[ -f /etc/systemd/system/ayvia-sd-node.service ] && \
  curl -s -o /dev/null -w "  HTTP :7860/health -> %{http_code}\n" --max-time 5 http://127.0.0.1:7860/health || true

echo ""
echo "Готово. Управление:"
echo "  sudo systemctl status ayvia-ai"
echo "  sudo systemctl restart ayvia-ai"
echo "  journalctl -u ayvia-ai -n 50 -f"
echo "  sudo systemctl status ayvia-sd-node   # если SD-нода установлена"
echo "  sudo systemctl status ayvia-hf-sync.timer"
echo "  sudo bash deploy/enable-hf-sync.sh     # авто-синк новых моделей с Hugging Face"
