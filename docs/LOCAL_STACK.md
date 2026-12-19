# Локальный стек Ayvia (без внешних LiveKit / облаков)

## Принцип
Всё крутится **на вашем сервере**:
- **Чат / задачи** — Ollama (Q4)
- **Голос TTS** — Piper (offline) → запас gTTS только если Piper нет
- **Картинки** — ComfyUI / SD-node (локально)
- **Браузер** — Playwright на сервере
- **Мультиботы** — `data/bots/<account>/<bot>/` (память и история на диске)

**LiveKit / WebRTC облако не нужны** для базового Jarvis.
Видеозвонки «как Zoom» — отдельный тяжёлый этап (можно потом self-hosted LiveKit у себя, не в облаке).

## Мультиботы API
```
POST /bots                    — создать бота (любое имя)
GET  /bots/{account_id}       — список ботов аккаунта
GET  /bots/{account_id}/{id}  — карточка бота
PATCH /bots/{account_id}/{id} — имя, пол, голос
DELETE /bots/{account_id}/{id}
POST /bots/{account_id}/{id}/chat     — чат (помнит)
POST /bots/{account_id}/{id}/memory   — записать факт
GET  /bots/{account_id}/{id}/memory   — память
POST /tts                     — локальная озвучка
```

Пример:
```bash
curl -s -X POST http://127.0.0.1:8187/bots -H 'Content-Type: application/json' \
  -d '{"account_id":"user1","name":"София","gender":"female","voice":"irina"}'

curl -s -X POST http://127.0.0.1:8187/bots/user1/София/chat -H 'Content-Type: application/json' \
  -d '{"account_id":"user1","messages":[{"role":"user","content":"привет, запомни: я Артём"}]}'
```

## Piper (полностью офлайн голос)
```bash
# пример установки piper binary + голос irina в data/voices/
mkdir -p ~/ayvia-ai/data/voices
# скачать onnx с https://github.com/rhasspy/piper/releases и rhasspy piper voices
```
