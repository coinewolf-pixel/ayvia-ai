from __future__ import annotations
"""
Подготовка текстового датасета Ayvia для дообучения Gemma 3.

Скрипт работает на CPU и не требует GPU-пакетов (torch / unsloth / CUDA).
Читает data/training_dataset.jsonl (его пишет dataset_trainer.py) и/или
скачивает training_dataset.jsonl с Hugging Face (HF_DATASET_REPO + HF_TOKEN).

Пример:
  python training/prepare_gemma3_dataset.py \\
    --input data/training_dataset.jsonl \\
    --output data/gemma3_train_ready.jsonl
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

DEFAULT_INPUT = "data/training_dataset.jsonl"
DEFAULT_OUTPUT = "data/gemma3_train_ready.jsonl"
DEFAULT_HF_FILENAME = "training_dataset.jsonl"
DEFAULT_SYSTEM = (
    "Ты Ayvia — полезный ассистент. Отвечай точно, по делу и на языке пользователя."
)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def select_target(row: dict[str, Any]) -> str:
    """Берём correction, если он непустой, иначе answer."""
    correction = _as_text(row.get("correction"))
    if correction:
        return correction
    return _as_text(row.get("answer"))


def is_text_row(row: dict[str, Any]) -> bool:
    row_type = row.get("type", "text")
    if row_type is None or row_type == "":
        return True
    return str(row_type).strip().lower() == "text"


def format_conversation(
    prompt: str,
    target: str,
    system: str | None = None,
) -> list[dict[str, str]]:
    """Gemma 3 chat: user/assistant, опционально system в начале."""
    messages: list[dict[str, str]] = []
    system_text = _as_text(system)
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": target})
    return messages


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Читает JSONL. Возвращает (валидные объекты, число битых/пустых строк)."""
    rows: list[dict[str, Any]] = []
    broken = 0
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return [], 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            broken += 1
            continue
        if not isinstance(obj, dict):
            broken += 1
            continue
        rows.append(obj)
    return rows, broken


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def download_hf_dataset(
    repo_id: str,
    dest: Path,
    token: str | None = None,
    filename: str = DEFAULT_HF_FILENAME,
) -> Path:
    """Скачивает training_dataset.jsonl из датасет-репозитория Hugging Face."""
    repo_id = (repo_id or "").strip()
    if not repo_id:
        raise ValueError("HF_DATASET_REPO пуст — нечего скачивать")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Для скачивания с Hugging Face нужен пакет huggingface_hub:\n"
            "  pip install huggingface_hub"
        ) from exc

    dest.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        token=token or None,
    )
    data = Path(cached).read_bytes()
    dest.write_bytes(data)
    return dest


def resolve_input_path(
    input_path: Path,
    hf_dataset_repo: str = "",
    hf_token: str = "",
    download_to: Path | None = None,
) -> Path:
    """Локальный файл, иначе скачивание с HF_DATASET_REPO."""
    if input_path.exists() and input_path.is_file():
        return input_path
    repo = (hf_dataset_repo or os.getenv("HF_DATASET_REPO", "")).strip()
    token = (hf_token or os.getenv("HF_TOKEN", "")).strip()
    if not repo:
        raise FileNotFoundError(
            f"Нет файла {input_path} и не задан HF_DATASET_REPO. "
            "Положите training_dataset.jsonl локально или укажите репозиторий датасета."
        )
    target = download_to or input_path
    print(f"Локального файла нет — скачиваю {DEFAULT_HF_FILENAME} из {repo} ...")
    return download_hf_dataset(repo, target, token=token or None)


def prepare_rows(
    rows: list[dict[str, Any]],
    system: str | None = None,
    broken: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Фильтр type==text, выбор target, дедуп (prompt, target), формат Gemma 3.

    skipped считает: не-text, пустые prompt/target и битые строки.
    """
    stats = {
        "total": len(rows) + broken,
        "valid": 0,
        "skipped": broken,
        "duplicates": 0,
        "non_text": 0,
        "empty": 0,
        "broken": broken,
    }
    seen: set[tuple[str, str]] = set()
    prepared: list[dict[str, Any]] = []

    for row in rows:
        if not is_text_row(row):
            stats["skipped"] += 1
            stats["non_text"] += 1
            continue
        prompt = _as_text(row.get("prompt"))
        target = select_target(row)
        if not prompt or not target:
            stats["skipped"] += 1
            stats["empty"] += 1
            continue
        key = (prompt, target)
        if key in seen:
            stats["duplicates"] += 1
            continue
        seen.add(key)
        prepared.append(
            {
                "conversations": format_conversation(prompt, target, system=system),
                "prompt": prompt,
                "target": target,
            }
        )

    stats["valid"] = len(prepared)
    return prepared, stats


def print_stats(stats: dict[str, int], output: Path | None = None) -> None:
    print("=== Статистика подготовки датасета Gemma 3 ===")
    print(f"Всего строк:              {stats.get('total', 0)}")
    print(f"Валидных текстовых пар:   {stats.get('valid', 0)}")
    print(f"Пропущено:                {stats.get('skipped', 0)}")
    print(f"  из них не text:         {stats.get('non_text', 0)}")
    print(f"  из них пустые:          {stats.get('empty', 0)}")
    print(f"  из них битые JSON:      {stats.get('broken', 0)}")
    print(f"Дубликатов отброшено:     {stats.get('duplicates', 0)}")
    if output is not None:
        print(f"Записано в:               {output}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Подготовка training_dataset.jsonl к дообучению Gemma 3 (CPU)."
    )
    ap.add_argument(
        "--input",
        default=os.getenv("GEMMA3_INPUT", DEFAULT_INPUT),
        help="Локальный JSONL от dataset_trainer.py",
    )
    ap.add_argument(
        "--output",
        default=os.getenv("GEMMA3_OUTPUT", DEFAULT_OUTPUT),
        help="Куда писать готовый JSONL с conversations",
    )
    ap.add_argument(
        "--hf-dataset-repo",
        default=os.getenv("HF_DATASET_REPO", ""),
        help="Репозиторий датасета HF, если локального файла нет",
    )
    ap.add_argument(
        "--hf-token",
        default=os.getenv("HF_TOKEN", ""),
        help="Токен Hugging Face (или переменная HF_TOKEN)",
    )
    ap.add_argument(
        "--system",
        default=os.getenv("GEMMA3_SYSTEM", DEFAULT_SYSTEM),
        help="Системная инструкция (пустая строка — без system)",
    )
    ap.add_argument(
        "--no-system",
        action="store_true",
        help="Не добавлять system-сообщение",
    )
    ap.add_argument(
        "--download-to",
        default="",
        help="Куда сохранить скачанный с HF JSONL (по умолчанию --input)",
    )
    return ap.parse_args(argv)


def prepare_dataset(
    input_path: Path,
    output_path: Path,
    system: str | None = DEFAULT_SYSTEM,
    hf_dataset_repo: str = "",
    hf_token: str = "",
    download_to: Path | None = None,
) -> dict[str, int]:
    source = resolve_input_path(
        input_path,
        hf_dataset_repo=hf_dataset_repo,
        hf_token=hf_token,
        download_to=download_to,
    )
    rows, broken = read_jsonl(source)
    prepared, stats = prepare_rows(rows, system=system, broken=broken)
    write_jsonl(output_path, prepared)
    print_stats(stats, output=output_path)
    return stats


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    system = None if args.no_system else args.system
    download_to = Path(args.download_to) if args.download_to else None
    try:
        stats = prepare_dataset(
            input_path=Path(args.input),
            output_path=Path(args.output),
            system=system,
            hf_dataset_repo=args.hf_dataset_repo,
            hf_token=args.hf_token,
            download_to=download_to,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    if stats["valid"] == 0:
        print("Предупреждение: валидных текстовых примеров нет.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
