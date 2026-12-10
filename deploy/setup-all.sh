#!/usr/bin/env bash
# Поднимает ВСЕ сервисы как systemd (старт при загрузке + авто-рестарт при сбое)
# и настраивает единый вход через nginx. Чужие сервисы определяются сами по портам.
# Запуск:  sudo bash deploy/setup-all.sh
set -e
DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Ayvia (моя зона): сервисы ayvia-ai + ayvia-chain ==="
pkill -f "uvicorn server:app" 2>/dev/null || true
pkill -f "uvicorn chain:app" 2>/dev/null || true
sleep 2
cp "$DIR/deploy/ayvia-ai.service" "$DIR/deploy/ayvia-chain.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now ayvia-chain ayvia-ai

# --- авто-создание юнита для уже запущенного сервиса по его порту ---
gen_unit() {  # имя  порт  описание
  local name="$1" port="$2" desc="$3"
  local pid exe args cwd user
  pid=$(ss -tlnp 2>/dev/null | grep ":$port " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
  if [ -z "$pid" ]; then echo "  $name: не найден на :$port — пропускаю"; return; fi
  exe=$(readlink -f "/proc/$pid/exe" 2>/dev/null)
  cwd=$(readlink -f "/proc/$pid/cwd" 2>/dev/null)
  args=$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | tail -n +2 | tr '\n' ' ' | sed 's/ *$//')
  user=$(stat -c '%U' "/proc/$pid" 2>/dev/null)
  if [ -z "$exe" ] || [ -z "$cwd" ]; then echo "  $name: не смог прочитать процесс — пропускаю"; return; fi
  cat > "/etc/systemd/system/$name.service" <<EOF
[Unit]
Description=$desc
After=network-online.target ollama.service
Wants=network-online.target
[Service]
Type=simple
User=$user
WorkingDirectory=$cwd
Environment=PATH=$(dirname "$exe"):/usr/local/bin:/usr/bin:/bin
ExecStart=$exe $args
Restart=always
RestartSec=5
[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable "$name" >/dev/null 2>&1 || true
  echo "  $name: создан и включён (user=$user, cwd=$cwd)"
}

echo "=== Чужие сервисы (авто-определение по портам, включаю авто-старт) ==="
gen_unit comfyui     8188 "ComfyUI (картинки)"
gen_unit photo-art   8467 "photo-art (фото-студия)"
gen_unit universal-ai 8000 "universal-ai (знания/агент)"
echo "  (уже запущенные копии продолжат работать; systemd подхватит их после перезагрузки)"

echo "=== Единый вход: nginx ==="
cp "$DIR/deploy/nginx-ayvia.conf" /etc/nginx/sites-available/ayvia
ln -sf /etc/nginx/sites-available/ayvia /etc/nginx/sites-enabled/ayvia
nginx -t && systemctl reload nginx && systemctl enable nginx >/dev/null 2>&1 || true

echo "=== Проверка ==="
sleep 4
for p in 8187 8167 8188 8467 8000 80 11434; do
  code=$(curl -s -k -o /dev/null -w "%{http_code}" "http://localhost:$p/" 2>/dev/null || echo "---")
  printf "  порт %-5s -> %s\n" "$p" "$code"
done
echo "Готово. Все найденные сервисы будут стартовать при загрузке и перезапускаться при сбое."
echo "Управление: sudo systemctl status ayvia-ai | journalctl -u ayvia-ai -n 50"
