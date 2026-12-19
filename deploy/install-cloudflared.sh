#!/usr/bin/env bash
# Cloudflare Tunnel для newai.ayvia.am → localhost:8187
#
# Нужно один раз:
#   1) домен ayvia.am в Cloudflare (DNS)
#   2) аккаунт Cloudflare
#
# Запуск:
#   bash deploy/install-cloudflared.sh
#   bash deploy/install-cloudflared.sh --enable-systemd
set -euo pipefail

HOSTNAME="${AYVIA_PUBLIC_HOST:-newai.ayvia.am}"
LOCAL="${AYVIA_LOCAL_URL:-http://127.0.0.1:8187}"
TUNNEL_NAME="${AYVIA_TUNNEL_NAME:-ayvia-newai}"
ENABLE_SYSTEMD=0
for a in "$@"; do [ "$a" = "--enable-systemd" ] && ENABLE_SYSTEMD=1; done

USER_NAME="${SUDO_USER:-${USER:-ayvia}}"
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6 || echo "$HOME")"
CF_DIR="$HOME_DIR/.cloudflared"
mkdir -p "$CF_DIR"

echo "=== cloudflared → $HOSTNAME → $LOCAL ==="

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "[1] install cloudflared..."
  ARCH="$(uname -m)"
  case "$ARCH" in
    x86_64|amd64) DEB_ARCH=amd64 ;;
    aarch64|arm64) DEB_ARCH=arm64 ;;
    *) echo "unsupported arch $ARCH"; exit 1 ;;
  esac
  tmp="$(mktemp)"
  curl -fsSL -o "$tmp" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${DEB_ARCH}.deb"
  sudo dpkg -i "$tmp" || sudo apt-get install -f -y
  rm -f "$tmp"
fi

echo "[2] login (открой URL в браузере, если спросит)..."
if [ ! -f "$CF_DIR/cert.pem" ]; then
  sudo -u "$USER_NAME" cloudflared tunnel login || cloudflared tunnel login
fi

echo "[3] tunnel $TUNNEL_NAME..."
if ! sudo -u "$USER_NAME" cloudflared tunnel list 2>/dev/null | grep -q "$TUNNEL_NAME"; then
  sudo -u "$USER_NAME" cloudflared tunnel create "$TUNNEL_NAME"
fi

TUNNEL_ID="$(sudo -u "$USER_NAME" cloudflared tunnel list | awk -v n="$TUNNEL_NAME" '$2==n{print $1; exit}')"
if [ -z "$TUNNEL_ID" ]; then
  echo "Не удалось получить tunnel id. Создай вручную: cloudflared tunnel create $TUNNEL_NAME"
  exit 1
fi
echo "  tunnel id: $TUNNEL_ID"

CRED="$CF_DIR/${TUNNEL_ID}.json"
CONFIG="$CF_DIR/config.yml"

cat > "$CONFIG" <<EOF
tunnel: $TUNNEL_ID
credentials-file: $CRED

ingress:
  - hostname: $HOSTNAME
    service: $LOCAL
    originRequest:
      connectTimeout: 30s
      httpHostHeader: $HOSTNAME
  - service: http_status:404
EOF
chown "$USER_NAME:$USER_NAME" "$CONFIG" 2>/dev/null || true

echo "[4] DNS route $HOSTNAME..."
sudo -u "$USER_NAME" cloudflared tunnel route dns "$TUNNEL_NAME" "$HOSTNAME" || \
  echo "  DNS уже есть или настрой CNAME вручную: $HOSTNAME → ${TUNNEL_ID}.cfargotunnel.com"

echo "[5] test run (Ctrl+C чтобы остановить)..."
echo "  cloudflared tunnel --config $CONFIG run $TUNNEL_NAME"
echo "  https://$HOSTNAME"

if [ "$ENABLE_SYSTEMD" = "1" ]; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "Нужен sudo: sudo bash deploy/install-cloudflared.sh --enable-systemd"
    exit 1
  fi
  cat > /etc/systemd/system/ayvia-cloudflared.service <<EOF
[Unit]
Description=AYVIA Cloudflare Tunnel ($HOSTNAME)
After=network-online.target ayvia-ai.service
Wants=network-online.target

[Service]
Type=simple
User=$USER_NAME
ExecStart=/usr/bin/cloudflared tunnel --config $CONFIG run $TUNNEL_NAME
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now ayvia-cloudflared.service
  systemctl --no-pager --full status ayvia-cloudflared.service | head -n 20 || true
  echo "OK: systemctl status ayvia-cloudflared"
fi
