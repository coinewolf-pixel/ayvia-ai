# Дообучение Gemma 3 (Unsloth QLoRA)

Короткий путь: сырой датасет Ayvia → готовые диалоги Gemma 3 → QLoRA на GPU → файл `.gguf` в [`wolf77771/ayvia-models`](https://huggingface.co/wolf77771/ayvia-models).

Скрипты лежат только в `training/`. Подготовка датасета работает на CPU. Само обучение нужно запускать на видеокарте: Google Colab, RunPod, Vast.ai или локальный NVIDIA GPU.

## Что понадобится

- Файл `data/training_dataset.jsonl` с сервера Ayvia (его пишет `dataset_trainer.py` после 👍 в чате) **или** датасет на Hugging Face (`HF_DATASET_REPO`).
- Токен Hugging Face с правом записи: `HF_TOKEN`.
- GPU:
  - **T4 16 GB (бесплатный Colab)** — модель `unsloth/gemma-3-4b-it-unsloth-bnb-4bit`
  - **L4 / A100 / 24 GB+** — модель по умолчанию `unsloth/gemma-3-12b-it-unsloth-bnb-4bit`

Строка датасета выглядит так:

```json
{"type": "text", "prompt": "...", "answer": "...", "correction": "..."}
```

Если `correction` непустой, в обучение идёт он, иначе `answer`. Картинки, видео и голос (`type != "text"`) отбрасываются.

## 1. Подготовить датасет (CPU)

Из корня репозитория:

```bash
python training/prepare_gemma3_dataset.py \
  --input data/training_dataset.jsonl \
  --output data/gemma3_train_ready.jsonl
```

Если локального файла нет, скрипт скачает `training_dataset.jsonl` с Hugging Face:

```bash
export HF_TOKEN=hf_...
export HF_DATASET_REPO=ваш_логин/ayvia-train
python training/prepare_gemma3_dataset.py --output data/gemma3_train_ready.jsonl
```

Скрипт печатает статистику на русском: всего строк, валидных текстовых пар, сколько пропущено и сколько дубликатов отброшено.

## 2. Обучить в Google Colab

1. Откройте `training/train_gemma3_colab.ipynb` в [Google Colab](https://colab.research.google.com/).
2. Среда выполнения → T4 GPU (для 12B лучше L4 или A100).
3. В секретах Colab или в ячейке задайте `HF_TOKEN`. Репозиторий моделей по умолчанию: `wolf77771/ayvia-models`.
4. Загрузите `training_dataset.jsonl` или укажите `HF_DATASET_REPO`.
5. Выполните ячейки сверху вниз: установка Unsloth → подготовка датасета → обучение → экспорт GGUF → загрузка на Hugging Face.

На T4 в первой кодовой ячейке оставьте 4B-модель. Квантизация по умолчанию — `q4_k_m` (меньше файл, быстрее sync). Для более точного экспорта поставьте `q8_0`.

## 3. Обучить на GPU-сервере (RunPod / Vast.ai / свой ПК)

```bash
pip install unsloth
pip install huggingface_hub datasets trl

export HF_TOKEN=hf_...
export HF_MODELS_REPO=wolf77771/ayvia-models

python training/prepare_gemma3_dataset.py \
  --input data/training_dataset.jsonl \
  --output data/gemma3_train_ready.jsonl

python training/train_gemma3_unsloth.py \
  --base-model unsloth/gemma-3-12b-it-unsloth-bnb-4bit \
  --dataset data/gemma3_train_ready.jsonl \
  --quant q4_k_m \
  --epochs 1 \
  --lr 2e-4 \
  --batch-size 2 \
  --max-seq-length 2048 \
  --lora-r 8 \
  --push-to-hf
```

Для T4 16 GB замените базовую модель:

```bash
python training/train_gemma3_unsloth.py \
  --base-model unsloth/gemma-3-4b-it-unsloth-bnb-4bit \
  --dataset data/training_dataset.jsonl \
  --hf-dataset-repo "$HF_DATASET_REPO" \
  --quant q4_k_m \
  --push-to-hf
```

Полезные флаги: `--epochs`, `--lr`, `--batch-size`, `--max-seq-length`, `--lora-r`, `--quant q8_0`. Те же значения можно передать переменными окружения (`HF_TOKEN`, `HF_DATASET_REPO`, `HF_MODELS_REPO`, `GEMMA3_BASE_MODEL`, `GEMMA3_QUANT` и т.д.).

## 4. Куда попадает модель

После `--push-to-hf` скрипт кладёт в `wolf77771/ayvia-models` файл с меткой времени, например:

```text
ayvia-gemma-3-12b-it-Q4_K_M-20261225T163000Z.gguf
```

Новое имя нужно, чтобы автосинхронизация на сервере сразу увидела свежий файл. LoRA-адаптер остаётся локально в `outputs/gemma3_qlora/lora/`.

## Если мало видеопамяти

- Возьмите 4B вместо 12B.
- Уменьшите `--max-seq-length` до 1024 и `--batch-size` до 1.
- Оставьте `--lora-r 8`.
