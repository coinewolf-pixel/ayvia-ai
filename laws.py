"""
Ayvia Laws — вопросы по конституции и законам.

Источник (в порядке приоритета):
  1) локальный файл CONSTITUTION_FILE (data/constitution.txt), если он заполнен;
  2) страница по адресу CONSTITUTION_URL — по умолчанию официальный текст
     Конституции РА на русском (сайт Национального Собрания parliament.am).

ИИ отвечает ПО ФАКТУ из текста конституции (через reader.py / RAG), а не по памяти.
"""
from __future__ import annotations
import _env  # noqa: загружает .env
import os
from pathlib import Path
from functools import lru_cache

from reader import answer_from_text, fetch_text

CONSTITUTION_FILE = Path(os.getenv("CONSTITUTION_FILE", "data/constitution.txt"))
CONSTITUTION_URL = os.getenv(
    "CONSTITUTION_URL",
    "http://www.parliament.am/legislation.php?sel=show&ID=1&lang=rus",
)


@lru_cache(maxsize=1)
def _load_text() -> str:
    if CONSTITUTION_FILE.exists():
        t = CONSTITUTION_FILE.read_text(encoding="utf-8").strip()
        if len(t) > 500 and not t.startswith("Сюда положи"):  # не файл-заглушка
            return t
    return fetch_text(CONSTITUTION_URL)


def ask_constitution(question: str) -> str:
    return answer_from_text(_load_text(), question)
