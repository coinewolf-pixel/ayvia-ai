# Локальный поиск SearXNG

Ayvia больше не открывает `google.com/search`. Основной поиск — локальный SearXNG на `127.0.0.1:8888`.

## Установка на сервере (без Docker)

```bash
cd ~/ayvia-ai
git pull --ff-only
bash deploy/install-searxng.sh
sudo bash deploy/install-searxng.sh --enable-systemd
```

Скрипт идемпотентный: повторный запуск обновляет исходники, venv и `settings.yml`.

В `~/ayvia-ai/.env`:

```bash
SEARXNG_URL=http://127.0.0.1:8888
```

Перезапуск приложения:

```bash
sudo systemctl restart ayvia-ai
curl -s http://127.0.0.1:8187/health
```

`/health` → `search.engine` будет `searxng`, `fallback` или `ok: false`.

## Если SearXNG лежит

Поиск сам переключается на DuckDuckGo HTML, затем Bing/Brave HTML. Капча Google пользователю не показывается: browse-агент берёт ссылки из нашего поиска и пропускает interstitial-страницы.
