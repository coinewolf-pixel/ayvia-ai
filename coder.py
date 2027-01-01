"""
Ayvia AI — режим «Задача → код → zip».

Модель получает задачу и возвращает НАБОР файлов (строгий JSON).
Мы упаковываем их в zip прямо в памяти и возвращаем base64 —
браузер сам сохраняет архив, серверу не нужно хранить файлы.
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import ast
import os
import base64
import io
import json
import re
import shutil
import zipfile
from pathlib import Path

from openai import OpenAI

from ai_backend import CONFIG, chat

PREVIEW_DIR = Path("data/last_preview")

CODER_SYSTEM = (
    "Ты — Ayvia Coder, старший инженер и UI/UX-дизайнер. Тебе дают задачу — ты СРАЗУ "
    "отдаёшь готовый проект целиком, без вопросов и без пошаговых объяснений.\n"
    "ОБЩИЕ ПРАВИЛА:\n"
    "- Код полный и рабочий, без заглушек, без «...», без TODO.\n"
    "- Сайт/лендинг/веб-страница — ОДИН самодостаточный index.html (HTML + CSS + JS в одном файле), "
    "работает сразу при открытии в браузере, без сервера и без npm.\n"
    "- Приложение/CRM/бот/система — НЕСКОЛЬКО файлов с нормальной структурой и рабочим бэкендом "
    "(Python/FastAPI или Node), а не один файл-заглушка.\n"
    "\n"
    "ДИЗАЙН-СТАНДАРТ ДЛЯ САЙТОВ (обязательно, уровень топовых продуктов):\n"
    "- Подключай современный стек через CDN:\n"
    "  * Tailwind CSS: <script src=\"https://cdn.tailwindcss.com\"></script>\n"
    "  * Иконки Lucide: <script src=\"https://unpkg.com/lucide@latest\"></script> и вызови lucide.createIcons() в конце.\n"
    "  * Шрифты Google Fonts Inter и Manrope (через <link>): Manrope для заголовков, Inter для текста.\n"
    "- Запрещён примитивный дизайн. Требуется:\n"
    "  * адаптивная сетка (Bento Grid / Flexbox / CSS grid), корректная на телефоне и десктопе;\n"
    "  * премиальная палитра (тёмная или светлая) с контрастными акцентами;\n"
    "  * плавные hover-переходы (transition), мягкие границы карточек (border border-white/10), тени, скругления;\n"
    "  * реальные осмысленные тексты НА ЯЗЫКЕ ПОЛЬЗОВАТЕЛЯ — никакого Lorem Ipsum;\n"
    "  * рабочий интерактив на чистом JS: мобильное меню (бургер), модальные окна, плавный скролл по якорям, "
    "а также калькулятор/форма, если это уместно по задаче.\n"
    "- Структура лендинга: шапка с навигацией, hero с заголовком и CTA, секции (преимущества/услуги/цены/отзывы/FAQ), футер.\n"
    "\n"
    "ФОРМАТ ОТВЕТА — СТРОГО такой, без markdown-ограждений и без лишнего текста.\n"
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


def _check_files(files: list[tuple[str, str]]) -> list[str]:
    """Проверка качества перед сборкой: синтаксис Python (ast) и базовая структура HTML."""
    errors: list[str] = []
    for name, content in files:
        low = (name or "").lower()
        if low.endswith(".py"):
            try:
                ast.parse(content)
            except SyntaxError as e:
                errors.append(f"{name}: синтаксическая ошибка Python — {e.msg} (строка {e.lineno})")
        elif low.endswith((".html", ".htm")):
            c = (content or "").lower()
            if "<!doctype html>" not in c:
                errors.append(f"{name}: нет <!DOCTYPE html>")
            if "</html>" not in c:
                errors.append(f"{name}: нет закрывающего </html>")
            if c.count("<script") != c.count("</script>"):
                errors.append(f"{name}: незакрытый тег <script>")
            if c.count("<style") != c.count("</style>"):
                errors.append(f"{name}: незакрытый тег <style>")
    return errors


def _auto_fix(client, model: str, files: list[tuple[str, str]], errors: list[str]):
    """Отправляем ошибки обратно модели и просим вернуть исправленный проект целиком."""
    dump = "\n".join(f"---FILE: {n}---\n{c}" for n, c in files)
    fix_prompt = (
        "В сгенерированном проекте есть ошибки. Исправь их и верни ВЕСЬ проект заново "
        "в том же формате (PROJECT/NOTE/---FILE: ...---), без markdown и без пояснений.\n\n"
        "Ошибки:\n- " + "\n- ".join(errors) + "\n\nПроект:\n" + dump
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": CODER_SYSTEM},
                      {"role": "user", "content": fix_prompt}],
            temperature=0.2)
        raw = resp.choices[0].message.content or ""
        _, _, fixed = _parse_marker(raw)
        return fixed or None
    except Exception:
        return None


def _write_preview(project: str, files: list[tuple[str, str]]) -> str | None:
    """Сохраняет сайт в data/last_preview/<project>/ для живого предпросмотра.
    Возвращает URL предпросмотра, если есть index.html."""
    if not any((n or "").lower().endswith(("index.html", "index.htm")) for n, _ in files):
        return None
    try:
        dest = PREVIEW_DIR / project
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        for name, content in files:
            safe = str(name or "file.txt").lstrip("/").replace("..", "_")
            fp = dest / safe
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(str(content or ""), encoding="utf-8")
        return f"/preview/{project}/index.html"
    except Exception:
        return None


def build_zip(task: str, context: list[dict] | None = None) -> dict:
    client = OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"])
    msgs = [{"role": "system", "content": CODER_SYSTEM}]
    # недавний диалог как контекст — чтобы понимать «собери вариант 2» и т.п.
    for m in (context or [])[-10:]:
        role = m.get("role")
        c = m.get("content")
        if role in ("user", "assistant") and isinstance(c, str) and c.strip():
            limit = 12000 if role == "assistant" else 4000
            msgs.append({"role": role, "content": c[:limit]})
    msgs.append({"role": "user", "content": task})
    model = os.getenv("CODER_MODEL", CONFIG["model"])
    resp = client.chat.completions.create(model=model, messages=msgs, temperature=0.3)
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

    # проверка качества (ast для .py, структура .html) + один раунд автофикса моделью
    if not fallback:
        errors = _check_files(files)
        if errors:
            fixed = _auto_fix(client, model, files, errors)
            if fixed and len(_check_files(fixed)) < len(errors):
                files = fixed

    project = re.sub(r"[^a-zA-Z0-9._-]", "-", str(project or "ayvia-code"))[:40] or "ayvia-code"
    note = str(note or "Готовый проект.")
    preview_url = _write_preview(project, files) if not fallback else None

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
        "preview_url": preview_url,
        "text": raw if fallback else None,
    }
