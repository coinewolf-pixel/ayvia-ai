#!/usr/bin/env bash
# Download Informative Drawings line-art weights (HF_TOKEN optional).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${LINEART_MODEL_DIR:-}"
if [ -z "$DEST" ]; then
  if [ -d /home/n-ayvia/ayvia_image_node ]; then
    DEST="/home/n-ayvia/ayvia_image_node/lineart_models"
  elif [ -d "${HOME}/ayvia_image_node" ]; then
    DEST="${HOME}/ayvia_image_node/lineart_models"
  else
    DEST="$ROOT/assets/models/lineart"
  fi
fi
PY="${SD_NODE_PYTHON:-}"
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  if [ -x "$ROOT/venv/bin/python" ]; then PY="$ROOT/venv/bin/python"; else PY="$(command -v python3)"; fi
fi
mkdir -p "$DEST" "$ROOT/assets/models/lineart"
LINEART_MODEL_DIR="$DEST" HF_TOKEN="${HF_TOKEN:-}" "$PY" -c '
import os
from pathlib import Path
from huggingface_hub import hf_hub_download
dest = Path(os.environ["LINEART_MODEL_DIR"])
token = os.environ.get("HF_TOKEN") or None
for name in ("sk_model.pth", "sk_model2.pth"):
    path = hf_hub_download(repo_id="lllyasviel/Annotators", filename=name, local_dir=str(dest), token=token)
    print(path)
'
if [ "$DEST" != "$ROOT/assets/models/lineart" ]; then
  cp -f "$DEST/sk_model.pth" "$DEST/sk_model2.pth" "$ROOT/assets/models/lineart/"
fi
echo "[ok] lineart models in $DEST"
