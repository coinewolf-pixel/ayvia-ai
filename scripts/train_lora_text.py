#!/usr/bin/env python3
from __future__ import annotations
"""
Текстовый QLoRA (4-bit) — экономия VRAM.

QLoRA = базовая модель в 4-bit + обучаемые LoRA-адаптеры.
Ориентир VRAM для Qwen2.5-7B:
  • QLoRA 4-bit, seq 512–1024  → примерно 6–10 GB
  • обычный fp16 LoRA         → ~14–16 GB+

На машине с NVIDIA:
  pip install -r requirements-worker.txt
  export HF_TOKEN=hf_...   # если модель gated
  python scripts/train_lora_text.py --data data/training_dataset.jsonl --out data/lora_text

Отключить квантизацию (если много VRAM):
  python scripts/train_lora_text.py --no-qlora
"""
import argparse
import json
from pathlib import Path


def load_pairs(path: Path) -> list[dict]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            o = json.loads(ln)
        except Exception:
            continue
        if o.get("type", "text") != "text":
            continue
        p, a = (o.get("prompt") or "").strip(), (o.get("answer") or "").strip()
        if p and a:
            rows.append({"instruction": p, "output": a})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Ayvia text QLoRA trainer")
    ap.add_argument("--data", default="data/training_dataset.jsonl")
    ap.add_argument("--out", default="data/lora_text")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank (8–32)")
    ap.add_argument("--alpha", type=int, default=32, help="LoRA alpha")
    ap.add_argument("--max-len", type=int, default=768, help="max sequence length")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--no-qlora", action="store_true", help="fp16 LoRA без 4-bit")
    args = ap.parse_args()

    data_path = Path(args.data)
    pairs = load_pairs(data_path)
    if len(pairs) < 3:
        raise SystemExit(
            f"Мало текстовых пар: {len(pairs)}. Соберите через 👍 или POST /train/collect/text"
        )

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
            Trainer,
        )
    except ImportError as e:
        raise SystemExit(
            "Нужны пакеты GPU-воркера:\n"
            "  pip install -r requirements-worker.txt\n"
            + str(e)
        )

    use_cuda = torch.cuda.is_available()
    use_qlora = (not args.no_qlora) and use_cuda
    if not use_cuda:
        print("WARNING: CUDA нет — QLoRA недоступен, обучение на CPU почти нереально для 7B")

    print(
        f"Примеров: {len(pairs)} | QLoRA: {use_qlora} | "
        f"rank={args.rank} | max_len={args.max_len} | steps={args.steps}"
    )
    if use_cuda:
        free = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU: {torch.cuda.get_device_name(0)} (~{free:.1f} GB total)")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def fmt(ex: dict) -> dict:
        text = (
            f"### User:\n{ex['instruction']}\n\n"
            f"### Assistant:\n{ex['output']}"
        )
        return {"text": text}

    ds = Dataset.from_list(pairs).map(fmt)

    quant_cfg = None
    if use_qlora:
        # 4-bit NF4 — стандарт QLoRA (экономия VRAM)
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16,
        )

    model_kw: dict = {
        "trust_remote_code": True,
        "device_map": "auto" if use_cuda else None,
    }
    if quant_cfg is not None:
        model_kw["quantization_config"] = quant_cfg
    else:
        model_kw["torch_dtype"] = torch.float16 if use_cuda else torch.float32

    model = AutoModelForCausalLM.from_pretrained(args.base, **model_kw)

    if use_qlora:
        model = prepare_model_for_kbit_training(model)

    # Для Qwen/LLaMA-подобных — типичные projection-модули
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def tokenize(batch: dict) -> dict:
        return tok(
            batch["text"],
            truncation=True,
            max_length=args.max_len,
            padding="max_length",
        )

    ds_tok = ds.map(tokenize, batched=True, remove_columns=ds.column_names)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # bf16 предпочтительнее на новых картах; fp16 — запасной
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    targs = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.steps,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=max(50, args.steps // 4),
        save_total_limit=2,
        report_to=[],
        optim="paged_adamw_8bit" if use_qlora else "adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=use_cuda and not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        dataloader_pin_memory=use_cuda,
        remove_unused_columns=False,
    )

    def collate(features: list[dict]) -> dict:
        batch = {
            k: torch.tensor([f[k] for f in features])
            for k in features[0]
            if k in ("input_ids", "attention_mask")
        }
        batch["labels"] = batch["input_ids"].clone()
        return batch

    # gradient checkpointing + input requires_grad для kbit
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds_tok,
        data_collator=collate,
    )
    trainer.train()

    adapter_dir = out / "adapter"
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    meta = {
        "base": args.base,
        "qlora": use_qlora,
        "rank": args.rank,
        "alpha": args.alpha,
        "max_len": args.max_len,
        "steps": args.steps,
        "pairs": len(pairs),
    }
    (adapter_dir / "ayvia_train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"QLoRA-адаптер сохранён: {adapter_dir}")
    print("Подключение: загрузите base + PeftModel.from_pretrained(adapter)")


if __name__ == "__main__":
    main()
