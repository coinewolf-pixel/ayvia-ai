#!/usr/bin/env bash
# Полная диагностика AYVIA на сервере — что установлено и что работает.
set -uo pipefail
cd "$(dirname "$0")/.."
HOST="${1:-http://127.0.0.1:8187}"
HOST="${HOST%/}"

echo "════════════════════════════════════════"
echo " AYVIA DIAGNOSE  $(hostname)  $(date -Iseconds)"
echo "════════════════════════════════════════"

echo ""
echo "── Система ──"
echo "  user: $(whoami)  pwd: $(pwd)"
free -h 2>/dev/null | head -2 || true
df -h . 2>/dev/null | tail -1 || true

echo ""
echo "── Git ──"
git remote -v 2>/dev/null | head -2
git log -1 --oneline 2>/dev/null || true

echo ""
echo "── Порты ──"
ss -tuln 2>/dev/null | grep -E ':80 |:443 |:8187|:8188|:7860|:11434|:8167' || echo "  (ss пуст)"

echo ""
echo "── Ollama ──"
if command -v ollama >/dev/null 2>&1; then
  echo "  binary: $(command -v ollama)"
  if curl -sf --max-time 3 http://127.0.0.1:11434/api/tags >/dev/null; then
    echo "  API: OK :11434"
    ollama list 2>/dev/null || true
  else
    echo "  API: НЕ отвечает :11434"
  fi
else
  echo "  Ollama НЕ установлена"
fi

echo ""
echo "── .env (без секретов) ──"
if [ -f .env ]; then
  grep -E '^(OLLAMA_|VISION_|NSFW_|IMAGE_|ALLOW_|AYVIA_)' .env 2>/dev/null | sed 's/=.*KEY.*/=***/' || true
else
  echo "  НЕТ .env"
fi

echo ""
echo "── Piper / голоса ──"
ls data/voices/*.onnx 2>/dev/null | wc -l | xargs -I{} echo "  onnx files: {}"
ls data/bin/piper* 2>/dev/null || ls data/bin/piper/piper 2>/dev/null || echo "  piper binary: нет"

echo ""
echo "── ComfyUI :8188 ──"
if curl -sf --max-time 3 http://127.0.0.1:8188/system_stats >/dev/null; then
  echo "  OK"
else
  echo "  не запущен / нет ответа"
fi

echo ""
echo "── SD-node :7860 ──"
if curl -sf --max-time 3 http://127.0.0.1:7860/ >/dev/null; then
  echo "  OK"
else
  echo "  не запущен"
fi

echo ""
echo "── API $HOST ──"
for p in / /docs /voices /v1/health /memory/list /train/status; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "$HOST$p" 2>/dev/null || echo 000)
  echo "  $code  $p"
done

echo ""
echo "── Быстрый chat ──"
code=$(curl -s -o /tmp/ayvia_diag_chat.json -w "%{http_code}" --max-time 90 \
  -X POST "$HOST/chat" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"ответь одним словом: ok"}]}' 2>/dev/null || echo 000)
echo "  HTTP $code"
head -c 180 /tmp/ayvia_diag_chat.json 2>/dev/null; echo

echo ""
echo "── systemd ──"
for u in ayvia-ai ayvia-chain ollama ayvia-cloudflared; do
  if systemctl list-unit-files 2>/dev/null | grep -q "^$u"; then
    st=$(systemctl is-active "$u" 2>/dev/null || echo n/a)
    echo "  $u: $st"
  fi
done

echo ""
echo "════════════════════════════════════════"
echo " Дальше: bash start.sh   |  tail -f server.log"
echo "════════════════════════════════════════"
