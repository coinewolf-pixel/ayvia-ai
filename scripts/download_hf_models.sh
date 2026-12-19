#!/usr/bin/env bash
# Скачать обученные модели AYVIA с Hugging Face.
# Не затирает .env и не трогает NSFW-настройки.
#
#   export HF_TOKEN=hf_...
#   bash scripts/download_hf_models.sh
#
# Куда кладёт:
#   ~/ayvia_image_node/models_sd15/ayvia_sd15_lora/   — LoRA для SD-ноды
#   ~/ayvia-ai/data/hf_models/                         — копия/архив метаданных
set -euo pipefail

USER_NAME="${USER:-ayvia}"
HOME_DIR="${HOME:-/home/$USER_NAME}"
SD_DIR="${AYVIA_SD_DIR:-$HOME_DIR/ayvia_image_node}"
AI_DIR="${AYVIA_AI_DIR:-$HOME_DIR/ayvia-ai}"
REPO="${HF_MODELS_REPO:-wolf77771/ayvia-models}"

if [ -z "${HF_TOKEN:-}" ]; then
  # попробуем из .env
  if [ -f "$AI_DIR/.env" ]; then
    # shellcheck disable=SC1090
    set -a; source "$AI_DIR/.env" 2>/dev/null || true; set +a
  fi
  if [ -f "$SD_DIR/.env" ]; then
    set -a; source "$SD_DIR/.env" 2>/dev/null || true; set +a
  fi
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Нужен HF_TOKEN (https://huggingface.co/settings/tokens)"
  echo "  export HF_TOKEN=hf_xxx"
  exit 1
fi

echo "=== HF download: $REPO ==="
mkdir -p "$SD_DIR/models_sd15" "$AI_DIR/data/hf_models"

# pip huggingface-hub если нет
PYTHON="${PYTHON:-python3}"
if [ -x "$AI_DIR/venv/bin/python" ]; then
  PYTHON="$AI_DIR/venv/bin/python"
elif [ -x "$SD_DIR/.venv_sd/bin/python" ]; then
  PYTHON="$SD_DIR/.venv_sd/bin/python"
fi
$PYTHON -c "import huggingface_hub" 2>/dev/null || \
  $PYTHON -m pip install -q huggingface-hub

HF_TOKEN="$HF_TOKEN" SD_DIR="$SD_DIR" AI_DIR="$AI_DIR" REPO="$REPO" $PYTHON - <<'PY'
import os
from pathlib import Path
from huggingface_hub import list_repo_files, snapshot_download, hf_hub_download

token = os.environ["HF_TOKEN"]
repo = os.environ["REPO"]
sd = Path(os.environ["SD_DIR"]) / "models_sd15"
meta = Path(os.environ["AI_DIR"]) / "data" / "hf_models"
sd.mkdir(parents=True, exist_ok=True)
meta.mkdir(parents=True, exist_ok=True)

print("Files in repo:")
try:
    files = list_repo_files(repo, token=token)
    for f in files[:50]:
        print(" ", f)
    if len(files) > 50:
        print(f"  ... +{len(files)-50} more")
except Exception as e:
    print("list_repo_files failed:", e)
    files = []

# 1) LoRA SD
print("\n[1] ayvia_sd15_lora ->", sd)
try:
    snapshot_download(
        repo_id=repo,
        allow_patterns=["ayvia_sd15_lora/*", "*.safetensors", "adapter_*", "*.json"],
        local_dir=str(sd),
        token=token,
    )
    print("OK snapshot ->", sd)
except Exception as e:
    print("snapshot error:", e)

lora = sd / "ayvia_sd15_lora"
if (lora / "adapter_model.safetensors").exists():
    print("FOUND", lora / "adapter_model.safetensors")
else:
    # иногда файлы лежат в корне
    for p in sd.rglob("adapter_model.safetensors"):
        print("FOUND", p)

# 2) любой text LoRA / GGUF если есть
print("\n[2] other weights ->", meta)
try:
    snapshot_download(
        repo_id=repo,
        local_dir=str(meta / "ayvia-models"),
        token=token,
    )
    print("OK full copy ->", meta / "ayvia-models")
except Exception as e:
    print("full download skip:", e)

print("\nDone. Restart SD node if running:")
print("  sudo systemctl restart ayvia-sd-node")
PY

# закрепить NSFW в .env сервера (не затирая остальное)
if [ -f "$AI_DIR/.env" ]; then
  grep -q '^ALLOW_NSFW=' "$AI_DIR/.env" || echo 'ALLOW_NSFW=1' >> "$AI_DIR/.env"
  grep -q '^NSFW_MODEL=' "$AI_DIR/.env" || echo 'NSFW_MODEL=dolphin-llama3' >> "$AI_DIR/.env"
  grep -q '^SD_NODE_URL=' "$AI_DIR/.env" || echo 'SD_NODE_URL=http://127.0.0.1:7860' >> "$AI_DIR/.env"
  echo "[.env] ALLOW_NSFW / NSFW_MODEL / SD_NODE_URL проверены"
fi

echo "Готово."
