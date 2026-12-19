# Ayvia → Jarvis: что уже есть и что дальше

## Уже работает
- Чат, зрение, код, поиск, слайды, TTS
- Браузер-агент + экран «🖥️ Экран ИИ»
- Картинки: ComfyUI / SD-node / Pollinations, без цензуры (`ALLOW_NSFW=1`)
- SD-нода всегда тянет обученную LoRA с Hugging Face
- QLoRA/Q4 для лёгкой памяти, systemd автозапуск
- `identity.py` — имя, пол (она/он), стиль, долгая память
- `install-all.sh` — зависимости сразу

## Сейчас в коде (память + личность)
- `data/identity.json` — имя сети, пол, без цензуры
- `data/memory.jsonl` — факты о пользователе
- System prompt подтягивает личность и память

## Лёгкая генерация (не тормозить)
- Ollama: только Q4 модели, `OLLAMA_MAX_LOADED_MODELS=1`
- SD-node: 8 steps LCM, ~576px, CPU float32
- Не грузить 14B на CPU без нужды

## Следующие этапы (по приоритету)
1. **Голос live** — стрим TTS + STT в чат/бот (микрофон уже частично в web)
2. **Live-чат / видео** — WebRTC комната (отдельный модуль), бот видит кадр через vision
3. **Видеозвонки** — Janus/LiveKit + аватар (HeyGen опционально)
4. **Единый экран бота** — расширить agent widget (уже есть polling экрана)
5. **Telegram/Discord боты** — одно ядро `identity` + те же API

## Синхронизация
- Код: GitHub `main` → `update.sh` / autoupdate
- Модели: HF `wolf77771/ayvia-models` при старте SD-node
- Память и `.env`: только на сервере, не в git

## Команды «всё поставить»
```bash
cd ~/ayvia-ai && git pull
bash install-all.sh
bash start.sh
sudo bash deploy/install-services.sh
export HF_TOKEN=hf_xxx
bash deploy/install-sd-node.sh
sudo bash deploy/install-sd-node.sh --enable-systemd
```
