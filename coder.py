"""
Ayvia AI — режим «Задача → код → zip».

Модель получает задачу и возвращает НАБОР файлов (строгий JSON).
Мы упаковываем их в zip прямо в памяти и возвращаем base64 —
браузер сам сохраняет архив, серверу не нужно хранить файлы.
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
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
    "Формат ответа — СТРОГО такой, без markdown-ограждений и без лишнего текста.\n"
    "Сначала две строки:\n"
    "PROJECT: короткое-имя-латиницей\n"
    "NOTE: что это и как открыть/запустить (1-2 строки по-русски)\n"
    "Затем каждый файл отдельным блоком:\n"
    "---FILE: index.html---\n"
    "<полный код файла>\n"
    "---FILE: README.md---\n"
    "<краткая инструкция>\n"
    "Код пиши прямо, без ``` и без экранирования. Обязательно добавь README.md."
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


def _parse_marker(raw: str):
    """Разбираем формат с маркерами ---FILE: path--- (надёжнее JSON)."""
    project, note = "ayvia-code", "Готовый проект."
    m = re.search(r"(?mi)^\s*PROJECT:\s*(.+?)\s*$", raw)
    if m:
        project = m.group(1).strip()
    m = re.search(r"(?mi)^\s*NOTE:\s*(.+?)\s*$", raw)
    if m:
        note = m.group(1).strip()
    parts = re.split(r"(?m)^\s*-{2,}\s*FILE:\s*(.+?)\s*-{2,}\s*$", raw)
    files = []
    for i in range(1, len(parts) - 1, 2):
        name = parts[i].strip().strip("`\"' ")
        content = parts[i + 1]
        content = re.sub(r"^\n", "", content)
        content = re.sub(r"^```[\w-]*\n", "", content)      # на случай ``` вокруг
        content = re.sub(r"\n```\s*$", "", content)
        if name:
            files.append((name, content.rstrip("\n") + "\n"))
    return project, note, files


def _repair(t: str) -> str:
    """Чиним частую ошибку модели: «...},"file.ext":"...» (пара ключ-значение внутри
    массива files) превращаем в нормальный объект {"path":...,"content":...}."""
    return re.sub(r'\},\s*"([^"\\]+\.[A-Za-z0-9]{1,8})"\s*:\s*"',
                  r'},{"path":"\1","content":"', t)


def _extract_json(text: str) -> dict:
    """Достаём JSON даже если модель обернула его в ```-блок, добавила текст или слегка ошиблась."""
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.sub(r"\n?```$", "", t.strip())
    for cand in (t, _repair(t)):
        try:
            return json.loads(cand)
        except Exception:
            pass
    rt = _repair(t)
    s = rt.find("{")
    if s >= 0:
        depth = 0
        for i in range(s, len(rt)):
            if rt[i] == "{":
                depth += 1
            elif rt[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(rt[s:i + 1])
                    except Exception:
                        break
    raise ValueError("модель не вернула корректный JSON")


def _normalize_files(data: dict) -> list[tuple[str, str]]:
    """Принимаем files и как словарь {путь: код}, и как список [{path, content}]."""
    out: list[tuple[str, str]] = []
    files = data.get("files")
    if isinstance(files, dict):
        for p, c in files.items():
            out.append((str(p), c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)))
    elif isinstance(files, list):
        for f in files:
            if isinstance(f, dict) and "path" in f:
                out.append((str(f.get("path")), str(f.get("content", ""))))
            elif isinstance(f, dict):
                for k, v in f.items():
                    out.append((str(k), v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
    # файлы, случайно оказавшиеся на верхнем уровне (README.md и т.п.)
    seen = {p for p, _ in out}
    for k, v in data.items():
        if k not in ("project", "note", "files") and isinstance(v, str) \
                and re.search(r"\.[A-Za-z0-9]{1,8}$", k) and k not in seen:
            out.append((k, v))
    return out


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
        model=os.getenv("CODER_MODEL", CONFIG["model"]), messages=msgs, temperature=0.3)
    raw = resp.choices[0].message.content or ""

    fallback = False
    # 1) основной формат — маркеры ---FILE:---
    project, note, files = _parse_marker(raw)
    # 2) запас — вдруг модель всё же прислала JSON
    if not files:
        try:
            data = _extract_json(raw)
            files = _normalize_files(data)
            project = str(data.get("project") or project)
            note = str(data.get("note") or note)
        except Exception:
            files = []
    # 3) совсем не код — покажем текст в чате, а не бесполезный zip
    if not files:
        fallback = True
        files = [("ОТВЕТ.md", raw)]

    project = re.sub(r"[^a-zA-Z0-9._-]", "-", str(project or "ayvia-code"))[:40] or "ayvia-code"
    note = str(note or "Готовый проект.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, content in files:
            safe = str(path or "file.txt").lstrip("/").replace("..", "_")
            z.writestr(f"{project}/{safe}", str(content or ""))

    return {
        "project": project,
        "note": note,
        "files": [p for p, _ in files],
        "zip_name": f"{project}.zip",
        "zip_b64": base64.b64encode(buf.getvalue()).decode(),
        "fallback": fallback,
        "text": raw if fallback else None,
    }
