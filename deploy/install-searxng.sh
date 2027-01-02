#!/usr/bin/env bash
# Local SearXNG for AYVIA search. No Docker.
# Bind: 127.0.0.1:8888  JSON on  limiter off
#
#   bash deploy/install-searxng.sh
#   sudo bash deploy/install-searxng.sh --enable-systemd
#
# Then in ~/ayvia-ai/.env:
#   SEARXNG_URL=http://127.0.0.1:8888
#   sudo systemctl restart ayvia-ai
set -euo pipefail

ENABLE_SYSTEMD=0
for a in "$@"; do
  [ "$a" = "--enable-systemd" ] && ENABLE_SYSTEMD=1
done

USER_NAME="${SUDO_USER:-${USER:-ayvia}}"
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6 || echo "$HOME")"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SEARX_HOME="${SEARXNG_HOME:-$HOME_DIR/searxng}"
SRC_DIR="$SEARX_HOME/searxng-src"
VENV_DIR="$SEARX_HOME/searx-pyenv"
SETTINGS="$SEARX_HOME/settings.yml"
PORT="${SEARXNG_PORT:-8888}"
BIND="127.0.0.1"

echo "=== AYVIA SearXNG -> $SEARX_HOME ($BIND:$PORT, no docker) ==="

need_apt=0
for pkg in python3-venv python3-dev git build-essential libxslt1-dev zlib1g-dev libffi-dev libssl-dev; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then
    need_apt=1
    break
  fi
done
if [ "$need_apt" = "1" ]; then
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      python3-dev python3-venv python3-pip git build-essential \
      libxslt1-dev zlib1g-dev libffi-dev libssl-dev
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      python3-dev python3-venv python3-pip git build-essential \
      libxslt1-dev zlib1g-dev libffi-dev libssl-dev
  else
    echo "WARNING: missing build packages and no sudo. Continuing with existing python3."
  fi
fi

mkdir -p "$SEARX_HOME"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone --depth 1 https://github.com/searxng/searxng.git "$SRC_DIR"
else
  git -C "$SRC_DIR" fetch --depth 1 origin master || git -C "$SRC_DIR" fetch --depth 1 origin main || true
  git -C "$SRC_DIR" pull --ff-only || true
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install -q -U pip setuptools wheel
"$VENV_DIR/bin/pip" install -q -U pyyaml msgspec typing-extensions pybind11
(
  cd "$SRC_DIR"
  "$VENV_DIR/bin/pip" install -q --use-pep517 --no-build-isolation -e .
)

SECRET="$("$VENV_DIR/bin/python" -c 'import secrets; print(secrets.token_hex(16))')"
if [ -f "$SETTINGS" ] && grep -q 'secret_key:' "$SETTINGS"; then
  OLD_SECRET="$(awk -F'"' '/secret_key:/{print $2; exit}' "$SETTINGS" || true)"
  if [ -n "${OLD_SECRET:-}" ] && [ "$OLD_SECRET" != "ayvia-searxng-change-me" ]; then
    SECRET="$OLD_SECRET"
  fi
fi

sed -e "s|secret_key: \".*\"|secret_key: \"$SECRET\"|" \
    -e "s|port: 8888|port: $PORT|" \
    -e "s|bind_address: \"127.0.0.1\"|bind_address: \"$BIND\"|" \
    "$REPO_DIR/deploy/searxng-settings.yml" > "$SETTINGS"
chmod 600 "$SETTINGS"

# Keep ayvia-ai .env pointed at this instance when the file exists.
ENV_FILE="$REPO_DIR/.env"
if [ -f "$ENV_FILE" ]; then
  if grep -q '^SEARXNG_URL=' "$ENV_FILE"; then
    sed -i "s|^SEARXNG_URL=.*|SEARXNG_URL=http://$BIND:$PORT|" "$ENV_FILE"
  else
    printf '\nSEARXNG_URL=http://%s:%s\n' "$BIND" "$PORT" >> "$ENV_FILE"
  fi
fi

if [ "$ENABLE_SYSTEMD" = "1" ]; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "Нужен sudo: sudo bash deploy/install-searxng.sh --enable-systemd"
    exit 1
  fi
  sed -e "s|/home/ayvia/searxng|$SEARX_HOME|g" \
      -e "s|User=ayvia|User=$USER_NAME|g" \
      -e "s|Group=ayvia|Group=$USER_NAME|g" \
      "$REPO_DIR/deploy/ayvia-searxng.service" > /etc/systemd/system/ayvia-searxng.service
  systemctl daemon-reload
  systemctl enable --now ayvia-searxng.service
  sleep 2
  systemctl --no-pager --full status ayvia-searxng.service | head -n 20 || true
else
  echo "Готово. Ручной старт:"
  echo "  SEARXNG_SETTINGS_PATH=$SETTINGS $VENV_DIR/bin/python -m searx.webapp"
  echo "Автозапуск:"
  echo "  sudo bash $REPO_DIR/deploy/install-searxng.sh --enable-systemd"
fi

echo "Проверка JSON:"
echo "  curl -s 'http://$BIND:$PORT/search?q=ayvia&format=json' | head"
echo "В .env должно быть: SEARXNG_URL=http://$BIND:$PORT"
echo "После этого: sudo systemctl restart ayvia-ai"
