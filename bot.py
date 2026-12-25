"""
Ayvia AI — Telegram-бот (aiogram 3).

Честный вариант: НЕТ взноса под обещание дохода, НЕТ множителей за деньги,
НЕТ торгуемой монеты. Есть: общение с ИИ, и для участников — просмотр
кредитов, заработанных за труд. Платная подписка (когда подключишь) — это
плата за УСЛУГУ (доступ к ИИ), а не вклад под проценты.

Запуск:  AYVIA_BOT_TOKEN=<токен от @BotFather> python bot.py
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
import httpx
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command

BOT_TOKEN = os.getenv("AYVIA_BOT_TOKEN", "")
SERVER = os.getenv("AYVIA_SERVER", "http://localhost:8187")

if not BOT_TOKEN or BOT_TOKEN == "токен_от_BotFather":
    print("AYVIA_BOT_TOKEN не задан в .env — бот не запускается.")
    print("Это не ошибка: сервер ИИ работает и без бота (проверь http://<IP>:8187/docs).")
    print("Когда получишь токен у @BotFather — впиши его в .env и запусти снова.")
    raise SystemExit(0)

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(Command("start"))
async def start(message: types.Message):
    await message.answer(
        "👋 Привет! Это Ayvia AI.\n\n"
        "• Просто напиши сообщение — и пообщайся с ИИ.\n"
        "• /zakon <вопрос> — спросить по Конституции РА.\n"
        "• /balance — сколько кредитов ты заработал за свою работу в сети.\n\n"
        "Хочешь подключить свой ПК и зарабатывать за труд — без всякого "
        "взноса — смотри инструкцию на ayvia.am."
    )


@dp.message(Command("balance"))
async def balance(message: types.Message):
    wid = str(message.from_user.id)
    try:
        async with httpx.AsyncClient(base_url=SERVER, timeout=15) as c:
            r = await c.get(f"/balance/{wid}")
        await message.answer(
            f"Твой баланс за выполненную работу: {r.json().get('credits', 0)} кредитов."
        )
    except Exception:
        await message.answer("Сервис учёта сейчас недоступен, попробуй позже.")


@dp.message(Command("zakon"))
async def zakon(message: types.Message):
    q = (message.text or "").partition(" ")[2].strip()
    if not q:
        await message.answer("Напиши вопрос после команды, например:\n"
                             "/zakon что гарантирует свобода слова?")
        return
    await message.answer("⏳ Читаю Конституцию...")
    try:
        async with httpx.AsyncClient(base_url=SERVER, timeout=120) as c:
            r = await c.post("/ask_law", json={"question": q})
        await message.answer(r.json().get("answer", "…"))
    except Exception:
        await message.answer("Не получилось прочитать источник, попробуй позже.")


async def _user_token(tg_id: str, name: str) -> str:
    async with httpx.AsyncClient(base_url=SERVER, timeout=20) as c:
        r = await c.post(
            "/auth/service",
            headers={"X-Ayvia-Service": BOT_TOKEN},
            json={"external_id": f"tg:{tg_id}", "display_name": name or tg_id},
        )
        r.raise_for_status()
        return r.json()["token"]


@dp.message()
async def talk(message: types.Message):
    try:
        uid = str(message.from_user.id) if message.from_user else "unknown"
        name = (message.from_user.full_name if message.from_user else "") or uid
        token = await _user_token(uid, name)
        async with httpx.AsyncClient(base_url=SERVER, timeout=60) as c:
            r = await c.post(
                "/chat",
                headers={"Authorization": f"Bearer {token}"},
                json={"messages": [{"role": "user", "content": message.text or ""}]},
            )
        await message.answer(r.json().get("answer", "…"))
    except Exception:
        await message.answer("ИИ сейчас недоступен, попробуй чуть позже.")


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
