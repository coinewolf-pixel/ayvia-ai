# Локальный стек Ayvia (без внешних LiveKit / облаков)

## Принцип
Всё крутится **на вашем сервере**:
- **Чат / задачи** — Ollama (Q4)
- **Голос TTS** — Piper (offline) → запас gTTS только если Piper нет
- **Картинки** — только локальный `ayvia-sd-node` на `:7860` (`POST /generate`, `POST /edit`, `POST /lineart`). Память CPU-ноды: [SD_NODE_MEMORY.md](SD_NODE_MEMORY.md)
- **Раскраски** — learned line-art (`sk_model.pth`) через sd-node `/lineart`, старый контурный пайплайн только если весов нет. Веса: `bash deploy/fetch-lineart-models.sh`
- **Браузер** — Playwright на сервере
- **Поиск** — локальный SearXNG на `:8888` (`SEARXNG_URL`). Установка: [SEARXNG.md](SEARXNG.md). Google `/search` не используется.
- **Аккаунты** — регистрация `/auth/register`, вход `/auth/login`, дальше `Authorization: Bearer <token>`
- **Мультиботы, чаты, задачи, именные фото-модели** — SQLite `data/ayvia_core.db`, всё скоупится по `user_id`

**LiveKit / WebRTC облако не нужны** для базового Jarvis.
Видеозвонки «как Zoom» — отдельный тяжёлый этап (можно потом self-hosted LiveKit у себя, не в облаке).

## Авторизация и изоляция
Все пользовательские данные (боты, память, чаты, задачи, фото-модели, медиа) доступны только владельцу токена.

```bash
curl -s -X POST http://127.0.0.1:8187/auth/register -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"secret1","display_name":"You"}'
# в ответе token → дальше:
# Authorization: Bearer ayv_...
```

## Мультиботы API
```
POST /bots                    — создать бота
GET  /bots                    — список ботов текущего пользователя
GET  /bots/{user_id}/{id}     — карточка бота (user_id должен совпасть с токеном)
PATCH /bots/{user_id}/{id}    — имя, пол, голос, system_prompt
DELETE /bots/{user_id}/{id}
POST /bots/{user_id}/{id}/chat
POST /bots/{user_id}/{id}/memory
GET  /bots/{user_id}/{id}/memory
GET  /bots/{user_id}/{id}/history
POST /tasks                   — фоновая задача (queued/running/done/failed)
GET  /tasks/{user_id}
POST /photo-models            — именная модель/персонаж
GET  /chats                   — сессии текущего пользователя
POST /tts
```

Пример:
```bash
TOKEN=ayv_...
curl -s -X POST http://127.0.0.1:8187/bots -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"name":"София","gender":"female","voice":"irina","system_prompt":"коротко и по делу"}'
```

## Piper (полностью офлайн голос)
```bash
# пример установки piper binary + голос irina в data/voices/
mkdir -p ~/ayvia-ai/data/voices
# скачать onnx с https://github.com/rhasspy/piper/releases и rhasspy piper voices
```
