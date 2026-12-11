#!/bin/bash
set -e
echo "[1/3] Ollama Q4..."
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull qwen2.5vl:7b-instruct-q4_K_M

echo "[2/3] ComfyUI GGUF..."
cd ~/ayvia-ai/ComfyUI/custom_nodes
[ -d ComfyUI-GGUF ] || git clone https://github.com/city96/ComfyUI-GGUF
cd ComfyUI-GGUF && ../../venv/bin/pip install gguf

cd ~/ayvia-ai/ComfyUI/models/unet
[ -f sd15-q4.gguf ] || wget -O sd15-q4.gguf \
  "https://huggingface.co/city96/stable-diffusion-v1-5-gguf/resolve/main/v1-5-pruned-emaonly-Q4_0.gguf"

echo "[3/3] Обнови .env"
grep -q "q4_K_M" ~/ayvia-ai/.env || cat >> ~/ayvia-ai/.env << 'ENV'
OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M
VISION_MODEL=qwen2.5vl:7b-instruct-q4_K_M
ENV

echo "Готово."
