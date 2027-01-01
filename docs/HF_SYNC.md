# Авто-синк обученных моделей с Hugging Face

Источник только `HF_MODELS_REPO` (по умолчанию `wolf77771/ayvia-models`).
Публичные базовые модели сами не качаются. Если в репозитории нет нового `.gguf`,
текущая чат-модель Ollama не меняется. Фото без нового LoRA/чекпоинта остаётся на
RealVisXL Lightning.

Приватный репозиторий требует `HF_TOKEN` в `.env`.

## Включить таймер

```bash
cd ~/ayvia-ai
# если репозиторий лежит у другого пользователя — из его домашней папки
sudo bash deploy/enable-hf-sync.sh
```

Либо вручную:

```bash
sudo cp deploy/ayvia-hf-sync.service deploy/ayvia-hf-sync.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ayvia-hf-sync.timer
```

Таймер проверяет репозиторий через 2 минуты после загрузки и далее каждые 15 минут.
Неизменный SHA — no-op: без повторной закачки, без проверки Ollama и без рестарта.

Фото-LoRA активируется только если заголовок `.safetensors` совместим с SDXL
(ключи `text_encoder_2` / cross-attn 2048). SD1.5 LoRA (`ayvia_sd15_lora`, dim 768)
пропускается: `.env` и `active_image_model.json` не получают этот путь, а ранее
включённый несовместимый LoRA снимается, чтобы sd-node вернулся на OpenVINO.

## Ручной запуск и статус

```bash
# статус (пути файлов видны только с админ-ключом)
curl -s "http://127.0.0.1:8187/api/hf-sync/status?key=$AYVIA_ADMIN_KEY"

# ручной синк
curl -s -X POST "http://127.0.0.1:8187/api/hf-sync/run?key=$AYVIA_ADMIN_KEY"

# либо oneshot systemd
sudo systemctl start ayvia-hf-sync.service
journalctl -u ayvia-hf-sync.service -n 50 --no-pager
```

Новая чат-модель становится активной только после `ollama create`, проверки загрузки
и короткого smoke-запроса. Если модель отвечает отказом, `.env` не меняется, причина
пишется в `hf_sync_state.json`, и тот же SHA больше не проверяется каждые 15 минут.
