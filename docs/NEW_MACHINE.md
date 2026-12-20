# Новая отдельная машина

**Git не качает модели.** В репозитории только код.
Веса LLM / голоса / SD нужно скачать скриптом.

```bash
# если репо ещё нет:
# git clone https://github.com/coinewolf-pixel/ayvia-ai.git ~/ayvia-ai

cd ~/ayvia-ai
git pull
bash bootstrap-new-machine.sh
```

Скрипт:
1. apt-пакеты
2. ставит **Ollama** (если нет)
3. **ollama pull** qwen2.5 / vision / coder / dolphin
4. venv + pip + playwright
5. **Piper** голоса
6. `start.sh` → порт **8187**

Проверка:
```bash
ollama list
curl -s http://127.0.0.1:8187/
tail -n 30 ~/ayvia-ai/server.log
```

Место на диске: ~15–25 ГБ под модели 7B + голоса.
