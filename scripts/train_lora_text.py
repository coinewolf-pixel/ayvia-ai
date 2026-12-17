#!/usr/bin/env python3
from __future__ import annotations
"""
Текстовый LoRA на GPU (Hugging Face transformers + peft).

На машине с NVIDIA:
  pip install -r requirements-worker.txt
  export HF_TOKEN=hf_...
  python scripts/train_lora_text.py --data data/training_dataset.jsonl --out data/lora_text

База по умолчанию: Qwen/Qwen2.5-7B-Instruct (нужна ~16GB VRAM с QLoRA).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/training_dataset.jsonl")
    ap.add_argument("--out", default="data/lora_text")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    data_path = Path(args.data)
    pairs = load_pairs(data_path)
    if len(pairs) < 3:
        raise SystemExit(f"Мало текстовых пар: {len(pairs)}. Соберите через 👍 / /train/collect/text")

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    except ImportError as e:
        raise SystemExit(
            "Нужны пакеты: pip install -r requirements-worker.txt\n" + str(e)
        )

    if not torch.cuda.is_available():
        print("WARNING: CUDA нет — обучение будет очень медленным или не влезет в RAM")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def fmt(ex):
        text = f"### User:\n{ex['instruction']}\n\n### Assistant:\n{ex['output']}"
        return {"text": text}

    ds = Dataset.from_list(pairs).map(fmt)

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=1024, padding="max_length")

    ds_tok = ds.map(tokenize, batched=True, remove_columns=ds.column_names)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targs = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_steps=args.steps,
        learning_rate=args.lr,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_steps=100,
        report_to=[],
    )

    def collate(features):
        batch = {k: torch.tensor([f[k] for f in features]) for k in features[0] if k in ("input_ids", "attention_mask")}
        batch["labels"] = batch["input_ids"].clone()
        return batch

    trainer = Trainer(model=model, args=targs, train_dataset=ds_tok, data_collator=collate)
    trainer.train()
    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    print(f"LoRA сохранена в {out / 'adapter'}")


if __name__ == "__main__":
    main()
