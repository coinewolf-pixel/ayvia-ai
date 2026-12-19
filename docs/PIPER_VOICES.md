# Piper — зачем и какие голоса

## Зачем Piper
Piper — **офлайн TTS** на CPU. Голос звучит как речь человека, **без** ElevenLabs / Google (если голоса скачаны).

Ayvia вызывает Piper из `voice.py` → `/tts`.

## Стили (как выбирать)

| id | Стиль | Описание |
|----|--------|----------|
| `irina` | normal / soft | тёплый женский RU |
| `denis` | serious | серьёзный мужской |
| `dmitri` | serious | серьёзный мужской |
| `ruslan` | cynical / deep | ниже, жёстче |
| `amy` | normal | английский женский |
| `lessac` | serious | английский мужской |
| `gor` | normal | армянский |

«Сексуальный» голос в open-source Piper — это обычно **женский medium + чуть ниже скорость** на клиенте; отдельных NSFW-voice моделей в Piper нет. Ближе всего: `irina` + rate в плеере.

## Установка одной командой
```bash
cd ~/ayvia-ai && git pull
bash scripts/install_piper.sh
sudo systemctl restart ayvia-ai   # или bash start.sh
```

## API
```bash
# список
curl -s http://127.0.0.1:8187/voices

# озвучка
curl -s -X POST http://127.0.0.1:8187/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Привет, я Ayvia","voice":"irina"}' | head -c 100
```

Бот: при создании укажи `"voice":"denis"` — будет серьёзный тон.
