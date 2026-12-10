"""
Ayvia AI — режим «Задача → код → zip».

Модель получает задачу и возвращает НАБОР файлов (строгий JSON).
Мы упаковываем их в zip прямо в памяти и возвращаем base64 —
браузер сам сохраняет архив, серверу не нужно хранить файлы.
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import base64
import io
import json
import re
import zipfile

from openai import OpenAI

from ai_backend import CONFIG, chat

CODER_SYSTEM = (
    "Ты — Ayvia Coder, старший инженер и дизайнер. Тебе дают задачу — ты СРАЗУ "
    "отдаёшь готовый проект целиком, без вопросов и без пошаговых объяснений.\n"
    "Правила:\n"
    "- Если это сайт, лендинг или веб-страница — делай ОДИН самодостаточный index.html "
    "(HTML, CSS и JS внутри одного файла), который работает сразу при открытии в браузере, "
    "БЕЗ сервера и без npm — если бэкенд не требуется явно.\n"
    "- Дизайн современный и аккуратный: хорошая типографика, отступы, адаптив под телефон, "
    "приятные цвета, плавные hover-эффекты. Без тяжёлых зависимостей (максимум CDN).\n"
    "- Код полный и рабочий, без заглушек и без «...».\n"
    "- Если это приложение, CRM, бот или система — делай НЕСКОЛЬКО файлов с нормальной "
    "структурой и рабочим бэкендом (Python/FastAPI или Node), а не один файл-заглушку.\n"
    "Отвечай СТРОГО одним JSON-объектом, без markdown и без текста вокруг, в формате:\n"
    '{"project":"короткое-имя-латиницей",'
    '"note":"что это и как открыть/запустить, 2-4 строки по-русски",'
    '"files":[{"path":"index.html","content":"полный код файла"}]}\n'
    "Обязательно добавь README.md с краткой инструкцией."
)

# Для крупных проектов — сначала предложить варианты (качество важнее скорости).
PLAN_SYSTEM = (
    "Ты — ИИ-архитектор. Пользователь хочет большой проект (CRM, бот, систему, приложение). "
    "Не пиши код сейчас. Коротко предложи 2-3 ВАРИАНТА реализации — от простого к продвинутому — "
    "и для каждого перечисли ключевые функции (3-5 пунктов). "
    "В конце попроси выбрать: «Напиши: собери вариант 1 (или 2, 3) — и я соберу готовый проект в zip». "
    "Отвечай по-русски, кратко и по делу, без воды."
)


def propose(task: str) -> str:
    """Предложить варианты реализации для крупного проекта (без кода)."""
    return chat([{"role": "system", "content": PLAN_SYSTEM},
                 {"role": "user", "content": task}], max_tokens=900, temperature=0.5)


def _extract_json(text: str) -> dict:
    """Достаём JSON даже если модель обернула его в ```-блок или добавила текст."""
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.sub(r"\n?```$", "", t.strip())
    try:
        return json.loads(t)
    except Exception:
        pass
    s = t.find("{")
    if s >= 0:
        depth = 0
        for i in range(s, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[s:i + 1])
                    except Exception:
                        break
    raise ValueError("модель не вернула корректный JSON")


def build_zip(task: str, context: list[dict] | None = None) -> dict:
    client = OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"])
    msgs = [{"role": "system", "content": CODER_SYSTEM}]
    # недавний диалог как контекст — чтобы понимать «собери вариант 2» и т.п.
    for m in (context or [])[-6:]:
        role = m.get("role")
        c = m.get("content")
        if role in ("user", "assistant") and isinstance(c, str) and c.strip():
            msgs.append({"role": role, "content": c[:2000]})
    msgs.append({"role": "user", "content": task})
    resp = client.chat.completions.create(
        model=CONFIG["model"], messages=msgs, temperature=0.3)
    raw = resp.choices[0].message.content or ""

    try:
        data = _extract_json(raw)
        files = data.get("files") or []
        if not files:
            raise ValueError("пустой список файлов")
    except Exception:
        # запасной путь: модель ответила обычным текстом — отдаём как один файл
        data = {"project": "ayvia-code", "note": "Сгенерированный ответ модели."}
        files = [{"path": "ОТВЕТ.md", "content": raw}]

    project = re.sub(r"[^a-zA-Z0-9._-]", "-", str(data.get("project") or "ayvia-code"))[:40] or "ayvia-code"
    note = str(data.get("note") or "Готовый проект.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            path = str(f.get("path") or "file.txt").lstrip("/").replace("..", "_")
            z.writestr(f"{project}/{path}", str(f.get("content") or ""))

    return {
        "project": project,
        "note": note,
        "files": [str(f.get("path") or "file.txt") for f in files],
        "zip_name": f"{project}.zip",
        "zip_b64": base64.b64encode(buf.getvalue()).decode(),
    }
