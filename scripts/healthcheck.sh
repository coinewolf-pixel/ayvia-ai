#!/usr/bin/env bash
# Быстрая проверка, что Ayvia жива и основные эндпоинты отвечают.
set -e
HOST="${1:-http://127.0.0.1:8187}"
HOST="${HOST%/}"

echo "=== Ayvia health: $HOST ==="
ok=0
fail=0

check() {
  local path="$1" name="$2"
  code=$(curl -s -o /tmp/ayvia_hc.json -w "%{http_code}" --max-time 8 "$HOST$path" || echo "000")
  if [ "$code" = "200" ] || [ "$code" = "307" ] || [ "$code" = "302" ]; then
    echo "  OK  $code  $name"
    ok=$((ok+1))
  else
    echo "  FAIL $code  $name"
    fail=$((fail+1))
  fi
}

check "/" "root"
check "/docs" "openapi docs"
check "/train/status" "train status"

# лёгкий chat (может быть долго на CPU — таймаут 60)
echo "  ... POST /chat (до 60с)"
code=$(curl -s -o /tmp/ayvia_chat.json -w "%{http_code}" --max-time 60 \
  -X POST "$HOST/chat" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"скажи только: ok"}]}' || echo "000")
if [ "$code" = "200" ]; then
  echo "  OK  $code  /chat"
  head -c 200 /tmp/ayvia_chat.json 2>/dev/null; echo
  ok=$((ok+1))
else
  echo "  FAIL $code  /chat (Ollama/модель?)"
  fail=$((fail+1))
fi

# Ollama
if curl -sf --max-time 3 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "  OK  Ollama :11434"
  ok=$((ok+1))
else
  echo "  FAIL Ollama не отвечает на :11434"
  fail=$((fail+1))
fi

echo "=== итог: ok=$ok fail=$fail ==="
[ "$fail" -eq 0 ]
