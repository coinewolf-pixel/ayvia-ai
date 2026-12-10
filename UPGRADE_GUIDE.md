# Обновление Ayvia AI Pro

## Что добавлено в этот пакет:
1. **browser.py и обновлённый reader.py** — открытие любых сайтов (включая SPA на React/Vue/Next.js) через headless-браузер **Playwright** + очистка контента через **Trafilatura / BeautifulSoup**.
2. **github_publisher.py** — чтение файлов, создание веток и прямая публикация/обновление кода в приватных и публичных репозиториях GitHub (`/github/repos`, `/github/file`, `/github/publish`).
3. **google_tools.py** — авторизация через **Google OAuth 2.0** (`/auth/google/login`), официальный **Google Custom Search API** (интегрирован в `websearch.py`) и чтение файлов **Google Drive** (`/google/drive`).
4. **Обновлённые `server.py`, `router.py`, `websearch.py`, `requirements.txt`, `Dockerfile` и `.env.example`** — полная совместимость со всеми существующими модулями (`ai_backend.py`, `bot.py`, `coder.py`, `media.py`, `laws.py`, `voice.py`, `worker.py`).

## Как установить:
1. Скопируй все файлы из этого архива в корень папки `ayvia-ai-main` с заменой.
2. Обнови `.env` по образцу `.env.example` (впиши `GITHUB_TOKEN`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_API_KEY`, `GOOGLE_CSE_ID`).
3. Установи зависимости и браузер:
   ```bash
   pip install -r requirements.txt
   playwright install chromium
   ```
   *(Или перезапусти через Docker: `docker compose up -d --build`)*
