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

from ai_backend import CONFIG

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
    "Отвечай СТРОГО одним JSON-объектом, без markdown и без текста вокруг, в формате:\n"
    '{"project":"короткое-имя-латиницей",'
    '"note":"что это и как открыть/запустить, 2-4 строки по-русски",'
    '"files":[{"path":"index.html","content":"полный код файла"}]}\n'
    "Обязательно добавь README.md с краткой инструкцией."
)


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


def build_zip(task: str) -> dict:
    client = OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"])
    resp = client.chat.completions.create(
        model=CONFIG["model"],
        messages=[{"role": "system", "content": CODER_SYSTEM},
                  {"role": "user", "content": task}],
        temperature=0.3,
    )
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
