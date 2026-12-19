# AYVIA Voice Platform — собственный стек

Без обязательного LiveKit Cloud. Всё на вашем сервере.

## Слои

| # | Слой | Статус в репо |
|---|------|----------------|
| 1 | Backend + AI Brain | `platform/brain.py`, Ollama |
| 2 | STT + TTS | `platform/stt_engine.py` (faster-whisper), `platform/tts_engine.py` (Piper) |
| 3 | Собственный WebRTC | `realtime/signaling.py` + `peer.py` (aiortc) |
| 4 | Realtime Voice | каркас audio_receiver/sender |
| 5 | Memory + Database | `database/schema.sql`, `platform/db.py` |
| 6 | Web Interface | `frontend/voice.html` |
| 7 | Admin | `/admin/*` уже в server + API keys |
| 8 | Public API | `/v1/*` |
| 9–10 | Security / scale | API keys, далее rate-limit |

## Установка

```bash
cd ~/ayvia-ai && git pull
bash install-all.sh
bash scripts/install_piper.sh
pip install faster-whisper aiortc av   # STT + WebRTC

# инициализация БД при первом /v1/auth/register
sudo systemctl restart ayvia-ai
```

## API

```bash
# регистрация
curl -s -X POST http://127.0.0.1:8187/v1/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"a@test.local","password":"secret12","display_name":"Art"}'

# чат
curl -s -X POST http://127.0.0.1:8187/v1/chat \
  -H "Authorization: Bearer ayv_..." -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"привет"}]}'

# TTS
curl -s -X POST http://127.0.0.1:8187/v1/tts \
  -H "Authorization: Bearer ayv_..." -H 'Content-Type: application/json' \
  -d '{"text":"Привет","voice":"irina"}'
```

UI: `http://SERVER/voice.html` (после раздачи static) или открыть `frontend/voice.html`.

WebSocket signaling: `ws://SERVER/ws/signal/room1`

## Зависимости

- [Ollama](https://ollama.com) — мозг
- [Piper](https://github.com/rhasspy/piper) — TTS
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — STT
- [aiortc](https://aiortc.readthedocs.io) — WebRTC
- [FastAPI](https://fastapi.tiangolo.com) — API
