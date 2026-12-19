#!/usr/bin/env bash
# ============================================================
#  Piper TTS — человеческие голоса ОФЛАЙН (без облаков)
#  Одна кнопка на сервере:
#    bash scripts/install_piper.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VOICES_DIR="$ROOT/data/voices"
BIN_DIR="$ROOT/data/bin"
mkdir -p "$VOICES_DIR" "$BIN_DIR"

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) PIPER_ARCH="amd64" ;;
  aarch64|arm64) PIPER_ARCH="arm64" ;;
  *) echo "Неизвестная архитектура: $ARCH"; exit 1 ;;
esac

echo "=== [1/4] Piper binary ($PIPER_ARCH) ==="
# Официальные релизы rhasspy/piper
PIPER_VER="2023.11.14-2"
PIPER_URL="https://github.com/rhasspy/piper/releases/download/${PIPER_VER}/piper_${PIPER_ARCH}.tar.gz"
if [ ! -x "$BIN_DIR/piper/piper" ] && [ ! -x "$BIN_DIR/piper" ]; then
  tmp="$(mktemp -d)"
  echo "  download $PIPER_URL"
  if curl -fsSL -o "$tmp/piper.tar.gz" "$PIPER_URL"; then
    tar -xzf "$tmp/piper.tar.gz" -C "$tmp"
    # архив обычно содержит папку piper/
    if [ -d "$tmp/piper" ]; then
      rm -rf "$BIN_DIR/piper"
      mv "$tmp/piper" "$BIN_DIR/"
    else
      find "$tmp" -type f -name piper -exec cp {} "$BIN_DIR/piper_bin" \;
    fi
  else
    echo "  WARNING: не скачался piper binary (сеть?). Проверь позже."
  fi
  rm -rf "$tmp"
else
  echo "  piper уже есть"
fi

# PATH-friendly symlink в data/bin
if [ -x "$BIN_DIR/piper/piper" ]; then
  ln -sfn "$BIN_DIR/piper/piper" "$BIN_DIR/piper_cmd"
elif [ -x "$BIN_DIR/piper_bin" ]; then
  ln -sfn "$BIN_DIR/piper_bin" "$BIN_DIR/piper_cmd"
fi

# Системный piper, если есть
if command -v piper >/dev/null 2>&1; then
  echo "  system piper: $(command -v piper)"
fi

echo "=== [2/4] Голоса (onnx + json) ==="
# Источник: Hugging Face rhasspy/piper-voices (публичные)
# style: normal / serious / warm / male / female / cynical-ish via male low
declare -a VOICES=(
  "ru_RU-irina-medium|ru/ru_RU/irina/medium|irina|female|normal|тёплый женский RU"
  "ru_RU-denis-medium|ru/ru_RU/denis/medium|denis|male|serious|серьёзный мужской RU"
  "ru_RU-dmitri-medium|ru/ru_RU/dmitri/medium|dmitri|male|serious|серьёзный мужской RU"
  "ru_RU-ruslan-medium|ru/ru_RU/ruslan/medium|ruslan|male|cynical|низкий мужской RU"
  "en_US-amy-medium|en/en_US/amy/medium|amy|female|normal|спокойный женский EN"
  "en_US-lessac-medium|en/en_US/lessac/medium|lessac|male|serious|серьёзный мужской EN"
  "hy_AM-gor-medium|hy/hy_AM/gor/medium|gor|male|normal|армянский мужской"
)

HF_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main"

for entry in "${VOICES[@]}"; do
  IFS='|' read -r file_base hf_path short gender style label <<< "$entry"
  onnx="$VOICES_DIR/${file_base}.onnx"
  cfg="$VOICES_DIR/${file_base}.onnx.json"
  if [ -f "$onnx" ] && [ -f "$cfg" ]; then
    echo "  OK $short ($label)"
    continue
  fi
  echo "  download $short ..."
  curl -fsSL -o "$onnx" "$HF_BASE/$hf_path/${file_base}.onnx" || {
    echo "    FAIL onnx $short"; rm -f "$onnx"; continue
  }
  curl -fsSL -o "$cfg" "$HF_BASE/$hf_path/${file_base}.onnx.json" || {
    # иногда json без двойного .onnx
    curl -fsSL -o "$cfg" "$HF_BASE/$hf_path/${file_base}.json" || true
  }
  # piper ищет model.onnx.json рядом
  if [ -f "$onnx" ] && [ ! -f "$cfg" ]; then
    echo "    WARN: нет json для $short"
  fi
  ls -lh "$onnx" 2>/dev/null || true
done

echo "=== [3/4] Каталог стилей data/voices/catalog.json ==="
python3 - <<'PY'
import json, os
from pathlib import Path
root = Path(".")
vd = root / "data" / "voices"
catalog = [
  {"id": "irina",  "file": "ru_RU-irina-medium.onnx",  "lang": "ru", "gender": "female", "style": "normal",   "label": "Ирина — тёплый женский"},
  {"id": "denis",  "file": "ru_RU-denis-medium.onnx",  "lang": "ru", "gender": "male",   "style": "serious",  "label": "Денис — серьёзный мужской"},
  {"id": "dmitri", "file": "ru_RU-dmitri-medium.onnx", "lang": "ru", "gender": "male",   "style": "serious",  "label": "Дмитрий — серьёзный"},
  {"id": "ruslan", "file": "ru_RU-ruslan-medium.onnx", "lang": "ru", "gender": "male",   "style": "cynical",  "label": "Руслан — низкий / жёстче"},
  {"id": "amy",    "file": "en_US-amy-medium.onnx",    "lang": "en", "gender": "female", "style": "normal",   "label": "Amy — спокойный EN"},
  {"id": "lessac", "file": "en_US-lessac-medium.onnx", "lang": "en", "gender": "male",   "style": "serious",  "label": "Lessac — серьёзный EN"},
  {"id": "gor",    "file": "hy_AM-gor-medium.onnx",    "lang": "hy", "gender": "male",   "style": "normal",   "label": "Gor — армянский"},
]
ready = []
for v in catalog:
    p = vd / v["file"]
    v["installed"] = p.is_file() and p.stat().st_size > 1000
    ready.append(v)
(vd / "catalog.json").write_text(json.dumps({"voices": ready}, ensure_ascii=False, indent=2), encoding="utf-8")
print("  installed:", sum(1 for v in ready if v["installed"]), "/", len(ready))
PY

echo "=== [4/4] Проверка ==="
export PATH="$BIN_DIR:$BIN_DIR/piper:$PATH"
PIPER_BIN="$(command -v piper || true)"
[ -x "$BIN_DIR/piper_cmd" ] && PIPER_BIN="$BIN_DIR/piper_cmd"
[ -x "$BIN_DIR/piper/piper" ] && PIPER_BIN="$BIN_DIR/piper/piper"

if [ -n "${PIPER_BIN:-}" ] && [ -f "$VOICES_DIR/ru_RU-irina-medium.onnx" ]; then
  echo "test" | "$PIPER_BIN" -m "$VOICES_DIR/ru_RU-irina-medium.onnx" -f /tmp/ayvia_piper_test.wav 2>/dev/null \
    && echo "  WAV OK: /tmp/ayvia_piper_test.wav" \
    || echo "  (тест генерации не прошёл — проверь зависимости piper)"
else
  echo "  piper или irina ещё не готовы"
fi

echo ""
echo "Готово. Голоса: $VOICES_DIR"
echo "В .env можно:  AYVIA_PIPER_BIN=$BIN_DIR/piper/piper"
echo "Перезапуск API: sudo systemctl restart ayvia-ai"
