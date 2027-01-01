# newai.ayvia.am через Cloudflare Tunnel

Туннель **не открывает порты роутера**. Cloudflare → ваш `127.0.0.1:8187`.

## Требования
1. Домен `ayvia.am` добавлен в Cloudflare (DNS).
2. На сервере работает Ayvia: `curl -s http://127.0.0.1:8187/` → ok.
3. Аккаунт Cloudflare (бесплатного плана достаточно).

## Установка одной командой

```bash
cd ~/ayvia-ai && git pull
bash deploy/install-cloudflared.sh
# автозапуск:
sudo bash deploy/install-cloudflared.sh --enable-systemd
```

При `tunnel login` откроется ссылка — войди в Cloudflare и выбери зону **ayvia.am**.

## Проверка

```bash
systemctl status ayvia-cloudflared
curl -sI https://newai.ayvia.am/
curl -s https://newai.ayvia.am/v1/health
```

В браузере: **https://newai.ayvia.am** (и `/docs`, `/voice-ui/`).

## Nginx
Если снаружи уже есть nginx только в LAN — туннель **обходит** его и бьёт прямо в uvicorn `:8187`.
Можно наоборот: `service: http://127.0.0.1:80` если хочешь тот же nginx, что на 192.168.50.83.

## WebSocket (агент / signaling)
Cloudflare Tunnel поддерживает WebSocket. Пути:
- `/ws/signal/{room}`
- длинные `/assistant` идут SSE-потоком с keepalive, чтобы туннель не рвал ответ.
- origin должен смотреть на `http://127.0.0.1:8187`, не на ComfyUI `:8188`.

## Смена имени
```bash
export AYVIA_PUBLIC_HOST=newai.ayvia.am
export AYVIA_LOCAL_URL=http://127.0.0.1:8187
```

## Безопасность
- Не свети `AYVIA_ADMIN_KEY` в публичном JS.
- `/v1` уже за API key (`ayv_...`).
- При желании в Cloudflare: Access (email OTP) на весь hostname.
