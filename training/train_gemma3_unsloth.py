from __future__ import annotations
"""
QLoRA-дообучение Gemma 3 через Unsloth и экспорт в GGUF.

Запускается на любой CUDA-видеокарте: Google Colab T4/L4/A100, RunPod, Vast.ai
или локальный GPU. На сервере Ayvia без GPU этот файл не импортирует CUDA —
тяжёлые пакеты подгружаются только внутри train().

Примеры:
  python training/train_gemma3_unsloth.py --dataset data/gemma3_train_ready.jsonl
  python training/train_gemma3_unsloth.py \\
    --base-model unsloth/gemma-3-4b-it-unsloth-bnb-4bit \\
    --dataset data/training_dataset.jsonl \\
    --quant q4_k_m --push-to-hf
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TRAINING_DIR = Path(__file__).resolve().parent
_ROOT = _TRAINING_DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from prepare_gemma3_dataset import (  # noqa: E402
    DEFAULT_SYSTEM,
    download_hf_dataset,
    prepare_rows,
    read_jsonl,
    write_jsonl,
)

DEFAULT_BASE_MODEL = "unsloth/gemma-3-12b-it-unsloth-bnb-4bit"
T4_BASE_MODEL = "unsloth/gemma-3-4b-it-unsloth-bnb-4bit"
DEFAULT_HF_MODELS_REPO = "wolf77771/ayvia-models"
DEFAULT_QUANT = "q4_k_m"
SUPPORTED_QUANTS = ("q4_k_m", "q8_0")
DEFAULT_DATASET = "data/gemma3_train_ready.jsonl"
RAW_DATASET = "data/training_dataset.jsonl"
DEFAULT_OUTPUT_DIR = "outputs/gemma3_qlora"
CHAT_TEMPLATE = "gemma-3"


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Unsloth QLoRA для Gemma 3 + экспорт GGUF (нужна CUDA)."
    )
    ap.add_argument(
        "--base-model",
        default=_env("GEMMA3_BASE_MODEL", DEFAULT_BASE_MODEL),
        help=(
            "Базовая модель Unsloth. По умолчанию 12B; для Colab T4 16GB: "
            f"{T4_BASE_MODEL}"
        ),
    )
    ap.add_argument(
        "--dataset",
        default=_env("GEMMA3_DATASET", DEFAULT_DATASET),
        help="Локальный .jsonl (готовый conversations или сырой training_dataset.jsonl)",
    )
    ap.add_argument(
        "--hf-dataset-repo",
        default=_env("HF_DATASET_REPO", ""),
        help="Если локального датасета нет — скачать training_dataset.jsonl отсюда",
    )
    ap.add_argument(
        "--hf-models-repo",
        default=_env("HF_MODELS_REPO", DEFAULT_HF_MODELS_REPO),
        help="Куда загружать готовый .gguf при --push-to-hf",
    )
    ap.add_argument(
        "--hf-token",
        default=_env("HF_TOKEN", ""),
        help="Токен Hugging Face (или переменная HF_TOKEN)",
    )
    ap.add_argument(
        "--quant",
        default=_env("GEMMA3_QUANT", DEFAULT_QUANT),
        choices=SUPPORTED_QUANTS,
        help="Квантизация GGUF: q4_k_m (меньше) или q8_0 (точнее)",
    )
    ap.add_argument("--epochs", type=float, default=float(_env("GEMMA3_EPOCHS", "1")))
    ap.add_argument("--lr", type=float, default=float(_env("GEMMA3_LR", "2e-4")))
    ap.add_argument(
        "--batch-size",
        type=int,
        default=int(_env("GEMMA3_BATCH_SIZE", "2")),
    )
    ap.add_argument(
        "--max-seq-length",
        type=int,
        default=int(_env("GEMMA3_MAX_SEQ_LENGTH", "2048")),
    )
    ap.add_argument("--lora-r", type=int, default=int(_env("GEMMA3_LORA_R", "8")))
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=int(_env("GEMMA3_GRAD_ACCUM", "4")),
    )
    ap.add_argument(
        "--output-dir",
        default=_env("GEMMA3_OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
    )
    ap.add_argument(
        "--system",
        default=_env("GEMMA3_SYSTEM", DEFAULT_SYSTEM),
        help="Системная инструкция при подготовке сырого датасета",
    )
    ap.add_argument(
        "--push-to-hf",
        action="store_true",
        help="После экспорта загрузить .gguf в HF_MODELS_REPO",
    )
    ap.add_argument(
        "--gguf-name",
        default=_env("GEMMA3_GGUF_NAME", ""),
        help="Имя файла на HF. Пусто — имя с меткой времени",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=int(_env("GEMMA3_SEED", "3407")),
    )
    return ap.parse_args(argv)


def conversations_from_record(obj: dict[str, Any], system: str | None) -> list[dict[str, str]] | None:
    """Достаёт Gemma 3 conversations из готовой или сырой строки JSONL."""
    conv = obj.get("conversations") or obj.get("messages")
    if isinstance(conv, list) and conv:
        cleaned: list[dict[str, str]] = []
        for msg in conv:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip()
            content = msg.get("content")
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text") or ""))
                    elif isinstance(item, str):
                        parts.append(item)
                content = "".join(parts)
            text = str(content or "").strip()
            if role and text:
                cleaned.append({"role": role, "content": text})
        roles = {m["role"] for m in cleaned}
        if "user" in roles and "assistant" in roles:
            return cleaned

    prepared, _stats = prepare_rows([obj], system=system)
    if not prepared:
        return None
    return prepared[0]["conversations"]


def load_conversations(path: Path, system: str | None = DEFAULT_SYSTEM) -> list[list[dict[str, str]]]:
    rows, _broken = read_jsonl(path)
    convos: list[list[dict[str, str]]] = []
    for row in rows:
        item = conversations_from_record(row, system=system)
        if item:
            convos.append(item)
    return convos


def resolve_dataset_path(args: argparse.Namespace) -> Path:
    dataset = Path(args.dataset)
    if dataset.exists() and dataset.is_file():
        return dataset
    raw = Path(RAW_DATASET)
    if raw.exists() and raw.is_file() and dataset == Path(DEFAULT_DATASET):
        print(f"Готового {dataset} нет — беру сырой {raw}")
        return raw
    repo = (args.hf_dataset_repo or "").strip()
    if not repo:
        raise FileNotFoundError(
            f"Датасет не найден: {dataset}. Укажите --dataset или --hf-dataset-repo / HF_DATASET_REPO."
        )
    dest = Path("data") / "training_dataset.jsonl"
    print(f"Скачиваю training_dataset.jsonl из {repo} ...")
    download_hf_dataset(repo, dest, token=args.hf_token or None)
    return dest


def ensure_prepared_dataset(path: Path, system: str | None, work_dir: Path) -> Path:
    """Если JSONL сырой — готовим conversations рядом с обучением."""
    rows, broken = read_jsonl(path)
    if rows and isinstance(rows[0].get("conversations"), list):
        return path
    prepared, stats = prepare_rows(rows, system=system, broken=broken)
    out = work_dir / "gemma3_train_ready.jsonl"
    write_jsonl(out, prepared)
    print(
        "Подготовлен датасет: "
        f"всего {stats['total']}, валидных {stats['valid']}, "
        f"пропущено {stats['skipped']}, дубликатов {stats['duplicates']}"
    )
    return out


def timestamped_gguf_name(base_model: str, quant: str, when: datetime | None = None) -> str:
    stamp = (when or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    slug = base_model.rstrip("/").split("/")[-1]
    slug = slug.replace("-unsloth-bnb-4bit", "").replace("_", "-")
    quant_tag = quant.upper()
    return f"ayvia-{slug}-{quant_tag}-{stamp}.gguf"


def find_exported_gguf(search_roots: list[Path], quant: str) -> Path:
    quant_key = quant.lower().replace("-", "_")
    found: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        found.extend(p for p in root.rglob("*.gguf") if p.is_file())
    if not found:
        raise FileNotFoundError(
            "Unsloth не записал .gguf. Проверьте логи save_pretrained_gguf и место на диске."
        )
    ranked = sorted(
        found,
        key=lambda p: (
            0 if quant_key.replace("_", "") in p.name.lower().replace("_", "").replace("-", "") else 1,
            -p.stat().st_mtime,
        ),
    )
    return ranked[0]


def push_gguf_to_hf(
    gguf_path: Path,
    repo_id: str,
    token: str,
    filename: str,
) -> str:
    if not token:
        raise RuntimeError("Для --push-to-hf нужен HF_TOKEN (запись в репозиторий моделей).")
    if not repo_id:
        raise RuntimeError("Не задан --hf-models-repo / HF_MODELS_REPO.")
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError as exc:
        raise RuntimeError("Нужен пакет huggingface_hub: pip install huggingface_hub") from exc

    api = HfApi(token=token)
    create_repo(repo_id, repo_type="model", exist_ok=True, token=token)
    api.upload_file(
        path_or_fileobj=str(gguf_path),
        path_in_repo=filename,
        repo_id=repo_id,
        repo_type="model",
        token=token,
    )
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    print(f"GGUF загружен: {url}")
    return url


def _require_cuda() -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Нужен PyTorch с CUDA. На сервере Ayvia без GPU обучение не запускают — "
            "используйте Colab / RunPod / Vast.ai."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA не найдена. Gemma 3 QLoRA рассчитан на GPU "
            "(Colab T4/L4/A100, RunPod, Vast.ai или локальная NVIDIA)."
        )
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / (1024 ** 3)
    print(f"GPU: {props.name} (~{vram:.1f} GB)")


def train(args: argparse.Namespace) -> Path:
    _require_cuda()

    try:
        from unsloth import FastModel
        from unsloth.chat_templates import get_chat_template, train_on_responses_only
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Не хватает GPU-пакетов Unsloth. Установите, например:\n"
            '  pip install unsloth\n'
            "или в Colab выполните ячейку установки из training/train_gemma3_colab.ipynb\n"
            f"Детали: {exc}"
        ) from exc

    work_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    source = resolve_dataset_path(args)
    prepared_path = ensure_prepared_dataset(source, system=args.system, work_dir=work_dir)
    convos = load_conversations(prepared_path, system=args.system)
    if len(convos) < 1:
        raise RuntimeError(
            "В датасете нет валидных текстовых пар. Сначала соберите 👍 в чате "
            "или запустите training/prepare_gemma3_dataset.py"
        )
    print(f"Примеров для обучения: {len(convos)}")
    print(f"Базовая модель: {args.base_model}")

    token = args.hf_token or None
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning=False,
        token=token,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    tokenizer = get_chat_template(tokenizer, chat_template=CHAT_TEMPLATE)

    def _to_text(convo: list[dict[str, str]]) -> str:
        text = tokenizer.apply_chat_template(
            convo,
            tokenize=False,
            add_generation_prompt=False,
        )
        if isinstance(text, str):
            return text.removeprefix("<bos>")
        return str(text)

    dataset = Dataset.from_list([{"text": _to_text(c), "conversations": c} for c in convos])

    sft_kwargs: dict[str, Any] = dict(
        dataset_text_field="text",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=5,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.001,
        lr_scheduler_type="linear",
        seed=args.seed,
        output_dir=str(work_dir / "hf_trainer"),
        report_to="none",
        dataset_num_proc=1,
        packing=False,
    )
    try:
        sft_args = SFTConfig(**sft_kwargs, max_seq_length=args.max_seq_length)
    except TypeError:
        try:
            sft_args = SFTConfig(**sft_kwargs, max_length=args.max_seq_length)
        except TypeError:
            sft_args = SFTConfig(**sft_kwargs)

    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        train_dataset=dataset,
        eval_dataset=None,
        args=sft_args,
    )
    try:
        trainer = SFTTrainer(tokenizer=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = SFTTrainer(processing_class=tokenizer, **trainer_kwargs)
    try:
        trainer = train_on_responses_only(trainer)
    except Exception as exc:
        print(f"train_on_responses_only пропущен: {exc}")

    trainer.train()

    lora_dir = work_dir / "lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"LoRA сохранён: {lora_dir}")

    gguf_dir = work_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    print(f"Экспорт GGUF ({args.quant}) ...")
    model.save_pretrained_gguf(
        str(gguf_dir),
        tokenizer,
        quantization_method=args.quant,
    )

    exported = find_exported_gguf(
        [gguf_dir, work_dir, Path(str(gguf_dir) + "_gguf"), Path.cwd()],
        quant=args.quant,
    )
    final_name = args.gguf_name.strip() or timestamped_gguf_name(args.base_model, args.quant)
    if not final_name.endswith(".gguf"):
        final_name += ".gguf"
    final_path = work_dir / final_name
    if exported.resolve() != final_path.resolve():
        shutil.copy2(exported, final_path)
    print(f"GGUF готов: {final_path}")

    meta = {
        "base_model": args.base_model,
        "quant": args.quant,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "lora_r": args.lora_r,
        "samples": len(convos),
        "gguf": str(final_path),
        "chat_template": CHAT_TEMPLATE,
    }
    (work_dir / "ayvia_gemma3_train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.push_to_hf:
        push_gguf_to_hf(
            final_path,
            repo_id=args.hf_models_repo,
            token=args.hf_token,
            filename=final_name,
        )
    return final_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        train(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
