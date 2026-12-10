#!/usr/bin/env bash
# Ставит Piper (офлайн-озвучка) и русские голоса. Запускается один раз.
# Использование:  bash setup_voice.sh
# Если что-то не получится — ничего не ломается: озвучка останется на gTTS.
cd "$(dirname "$0")"
source venv/bin/activate 2>/dev/null || true

echo "[voice] ставлю piper-tts..."
pip install -q piper-tts || { echo "[voice] piper-tts не поставился — остаёмся на gTTS, это ок."; exit 0; }

mkdir -p data/voices && cd data/voices
BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU"

dl(){ # файл  url
  if [ -f "$1" ]; then echo "[voice] уже есть: $1"; else
    echo "[voice] качаю $1..."; curl -fsSL "$2" -o "$1" || echo "[voice] не удалось: $1";
  fi
}

# женский
dl ru_RU-irina-medium.onnx       "$BASE/irina/medium/ru_RU-irina-medium.onnx"
dl ru_RU-irina-medium.onnx.json  "$BASE/irina/medium/ru_RU-irina-medium.onnx.json"
# мужские
dl ru_RU-denis-medium.onnx       "$BASE/denis/medium/ru_RU-denis-medium.onnx"
dl ru_RU-denis-medium.onnx.json  "$BASE/denis/medium/ru_RU-denis-medium.onnx.json"
dl ru_RU-dmitri-medium.onnx      "$BASE/dmitri/medium/ru_RU-dmitri-medium.onnx"
dl ru_RU-dmitri-medium.onnx.json "$BASE/dmitri/medium/ru_RU-dmitri-medium.onnx.json"
dl ru_RU-ruslan-medium.onnx      "$BASE/ruslan/medium/ru_RU-ruslan-medium.onnx"
dl ru_RU-ruslan-medium.onnx.json "$BASE/ruslan/medium/ru_RU-ruslan-medium.onnx.json"

echo "[voice] готово. Теперь перезапусти сервер:  bash start.sh"
echo "[voice] голос выбирается в админке (по умолчанию — Irina, женский)."
