# QLoRA для Ayvia (экономия VRAM)

## Зачем

**QLoRA** загружает базовую модель в **4-bit** и учит только маленькие LoRA-веса.
Для **Qwen2.5-7B** обычно хватает **~6–10 GB** VRAM вместо 14–16+ GB.

| Режим | VRAM (ориентир, 7B) |
|--------|---------------------|
| fp16 full / обычный LoRA | 14–24 GB |
| **QLoRA 4-bit** | **6–10 GB** |
| QLoRA + max_len 512, rank 8 | ближе к 6 GB |

## Установка на GPU-машине

```bash
pip install -r requirements-worker.txt
# CUDA-сборка torch — с сайта pytorch.org под вашу CUDA
```

## Запуск

```bash
# датасет с сервера Ayvia
scp user@server:~/ayvia-ai/data/training_dataset.jsonl ./

python scripts/train_lora_text.py \
  --data training_dataset.jsonl \
  --out ./lora_text \
  --base Qwen/Qwen2.5-7B-Instruct \
  --steps 200 \
  --rank 16 \
  --max-len 768
```

Если VRAM всё ещё мало:

```bash
python scripts/train_lora_text.py --rank 8 --max-len 512 --grad-accum 16 --batch 1
```

Если VRAM много и хотите без 4-bit:

```bash
python scripts/train_lora_text.py --no-qlora
```

## Результат

Папка `lora_text/adapter/` — веса LoRA + токенизатор + `ayvia_train_meta.json`.

Их можно:
- залить на Hugging Face;
- подключить через `peft` к той же base-модели;
- позже экспортировать в формат, удобный для Ollama (отдельный шаг merge).

## Связь с сервером Ayvia

1. На основном сервере копятся пары в `data/training_dataset.jsonl` (👍, `/train/collect/text`).
2. `POST /train/start` с `mode=lora_text` ставит задачу GPU-воркеру.
3. На воркере с видеокартой запускаете этот скрипт (или `worker.py` + ручной train).
