from __future__ import annotations
"""
Ayvia Mobile Builder — генерация мобильных приложений.

Если пользователь просит мобильное приложение (android/ios/apk/flutter/
react native/pwa), собираем .zip сразу с двумя слоями:
  1) PWA (index.html + manifest.json + sw.js) — живой предпросмотр /preview/{id}/index.html,
     открывается на телефоне и добавляется на главный экран;
  2) Исходник на Flutter (lib/main.dart + pubspec.yaml) или React Native (Expo) + инструкция по сборке APK.

Переиспользует разбор/проверку/предпросмотр из coder.py — ядро не трогаем.
"""
import base64
import io
import os
import re
import zipfile

from openai import OpenAI

from ai_backend import CONFIG
from coder import _parse_marker, _check_files, _auto_fix, _write_preview

_RE_MOBILE = re.compile(
    r"(мобильн\w*\s+приложени|mobiln\w*\s+prilojeni|мобильное приложение|"
    r"\bandroid\b|андроид|\bios\b|айос|\bapk\b|flutter|флаттер|"
    r"react\s*native|реакт\s*нейтив|\bpwa\b|пва|\bexpo\b)", re.I)


def is_mobile_request(text: str) -> bool:
    return bool(_RE_MOBILE.search(text or ""))


MOBILE_SYSTEM = (
    "Ты — Ayvia Mobile, старший мобильный инженер и UI/UX-дизайнер. Тебе дают задачу — "
    "ты СРАЗУ отдаёшь готовое мобильное приложение целиком, без вопросов и без «...».\n"
    "Нужно собрать ДВА слоя в одном проекте:\n"
    "\n"
    "1) PWA (работает сразу в браузере телефона, ставится на главный экран):\n"
    "   - index.html: мобильный интерфейс под экран 390x844, "
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">; "
    "Tailwind CSS через CDN (https://cdn.tailwindcss.com); нижняя навигационная панель TabBar "
    "(3-4 вкладки с иконками, переключение экранов на чистом JS); карточки в стиле iOS / Material 3 "
    "(скругления, мягкие тени, border border-white/10), плавные переходы (transition); "
    "реальные осмысленные тексты НА ЯЗЫКЕ ПОЛЬЗОВАТЕЛЯ (без Lorem Ipsum); "
    "в конце регистрируется service worker (navigator.serviceWorker.register('sw.js')) и подключён manifest.json.\n"
    "   - manifest.json: name, short_name, start_url \"./index.html\", display \"standalone\", "
    "theme_color, background_color и icons (ссылка на icon.svg, размеры 192 и 512).\n"
    "   - sw.js: простой service worker, кэширует index.html и manifest.json для офлайна.\n"
    "   - icon.svg: простая векторная иконка приложения.\n"
    "\n"
    "2) Нативный исходник (по умолчанию Flutter; React Native/Expo — только если пользователь прямо попросил):\n"
    "   - Flutter: lib/main.dart (MaterialApp, useMaterial3: true, BottomNavigationBar, несколько экранов) "
    "и pubspec.yaml.\n"
    "   - ЛИБО React Native (Expo): App.js и package.json.\n"
    "\n"
    "3) README.md: как открыть PWA (открыть ссылку на телефоне → «Добавить на главный экран») и как собрать APK "
    "(для Flutter: flutter pub get && flutter build apk --release; для Expo: npx expo prebuild && eas build -p android).\n"
    "\n"
    "ФОРМАТ ОТВЕТА — СТРОГО такой, без markdown-ограждений и без лишнего текста.\n"
    "Сначала две строки:\n"
    "PROJECT: короткое-имя-латиницей\n"
    "NOTE: что это и как открыть/собрать (1-2 строки по-русски)\n"
    "Затем каждый файл отдельным блоком:\n"
    "---FILE: index.html---\n"
    "<полный код>\n"
    "---FILE: manifest.json---\n"
    "<...>\n"
    "и так далее для sw.js, icon.svg, lib/main.dart, pubspec.yaml (или App.js, package.json), README.md.\n"
    "Код пиши прямо, без ``` и без экранирования."
)


def build_mobile_zip(task: str, context: list[dict] | None = None) -> dict:
    client = OpenAI(base_url=CONFIG["base_url"], api_key=CONFIG["api_key"])
    model = os.getenv("CODER_MODEL", CONFIG["model"])
    msgs = [{"role": "system", "content": MOBILE_SYSTEM}]
    for m in (context or [])[-6:]:
        role = m.get("role")
        c = m.get("content")
        if role in ("user", "assistant") and isinstance(c, str) and c.strip():
            msgs.append({"role": role, "content": c[:2000]})
    msgs.append({"role": "user", "content": task})
    resp = client.chat.completions.create(model=model, messages=msgs, temperature=0.3)
    raw = resp.choices[0].message.content or ""

    project, note, files = _parse_marker(raw)
    if not files:
        return {"fallback": True, "text": raw, "note": "Не удалось собрать приложение.",
                "files": [], "project": "ayvia-mobile", "preview_url": None,
                "zip_name": "ayvia-mobile.zip", "zip_b64": "", "mobile": True}

    # проверка качества + один раунд автофикса
    errors = _check_files(files)
    if errors:
        fixed = _auto_fix(client, model, files, errors)
        if fixed and len(_check_files(fixed)) < len(errors):
            files = fixed

    project = re.sub(r"[^a-zA-Z0-9._-]", "-", str(project or "ayvia-mobile"))[:40] or "ayvia-mobile"
    note = str(note or "Мобильное приложение (PWA + нативный исходник).")
    preview_url = _write_preview(project, files)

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
        "preview_url": preview_url,
        "mobile": True,
        "fallback": False,
        "text": None,
    }
