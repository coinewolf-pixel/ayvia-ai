# Новый сервер: фото (ComfyUI + SD)

Git = только код. Веса Stable Diffusion качаются отдельно.

```bash
cd ~/ayvia-ai && git pull

# 1) ядро AI
bash bootstrap-new-machine.sh

# 2) ComfyUI + checkpoint SD1.5
bash scripts/setup_photo_stack.sh

# 3) запуск Comfy (CPU)
cd ~/ayvia-ai/ComfyUI && source venv/bin/activate
python main.py --listen 0.0.0.0 --port 8188 --cpu
# в другом терминале или screen/tmux

# 4) ayvia на comfy
cd ~/ayvia-ai
grep IMAGE_ENGINE .env || echo IMAGE_ENGINE=comfyui >> .env
bash start.sh

bash scripts/diagnose.sh
```

Лучшее качество на CPU медленное (1–3 мин на картинку).
С GPU убери `--cpu` и поставь CUDA torch.

Автозапуск Comfy:
```bash
INSTALL_SYSTEMD=1 bash scripts/setup_photo_stack.sh
```
