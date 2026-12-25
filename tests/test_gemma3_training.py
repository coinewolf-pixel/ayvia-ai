from __future__ import annotations
import ast
import importlib.util
import json
import py_compile
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / "training"
PREPARE_PATH = TRAINING / "prepare_gemma3_dataset.py"
TRAIN_PATH = TRAINING / "train_gemma3_unsloth.py"
NOTEBOOK_PATH = TRAINING / "train_gemma3_colab.ipynb"
README_PATH = TRAINING / "README.md"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def prepare_mod():
    return _load_module("prepare_gemma3_dataset", PREPARE_PATH)


@pytest.fixture(scope="module")
def train_mod():
    return _load_module("train_gemma3_unsloth", TRAIN_PATH)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_training_files_exist():
    assert PREPARE_PATH.is_file()
    assert TRAIN_PATH.is_file()
    assert NOTEBOOK_PATH.is_file()
    assert README_PATH.is_file()


def test_prepare_prefers_correction_over_answer(prepare_mod, tmp_path):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    _write_jsonl(
        src,
        [
            {
                "type": "text",
                "prompt": "Как дела?",
                "answer": "Плохо",
                "correction": "Хорошо, спасибо",
            }
        ],
    )
    stats = prepare_mod.prepare_dataset(src, dst, system=None)
    assert stats["valid"] == 1
    rec = json.loads(dst.read_text(encoding="utf-8").splitlines()[0])
    assistant = [m for m in rec["conversations"] if m["role"] == "assistant"][0]
    assert assistant["content"] == "Хорошо, спасибо"
    assert rec["target"] == "Хорошо, спасибо"


def test_prepare_uses_answer_when_correction_empty(prepare_mod, tmp_path):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    _write_jsonl(
        src,
        [
            {"type": "text", "prompt": "Hi", "answer": "Hello", "correction": ""},
            {"type": "text", "prompt": "Ping", "answer": "Pong", "correction": None},
            {"type": "text", "prompt": "A", "answer": "B", "correction": "   "},
        ],
    )
    stats = prepare_mod.prepare_dataset(src, dst, system=None)
    assert stats["valid"] == 3
    targets = [
        json.loads(line)["target"]
        for line in dst.read_text(encoding="utf-8").splitlines()
    ]
    assert targets == ["Hello", "Pong", "B"]


def test_prepare_filters_non_text_types(prepare_mod, tmp_path):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    _write_jsonl(
        src,
        [
            {"type": "text", "prompt": "Q", "answer": "A"},
            {"type": "image", "prompt": "cat", "description": "фото"},
            {"type": "video", "prompt": "clip", "description": "видео"},
            {"type": "voice", "text": "привет"},
        ],
    )
    stats = prepare_mod.prepare_dataset(src, dst, system=None)
    assert stats["total"] == 4
    assert stats["valid"] == 1
    assert stats["non_text"] == 3
    assert stats["skipped"] == 3
    rec = json.loads(dst.read_text(encoding="utf-8").splitlines()[0])
    assert rec["prompt"] == "Q"


def test_prepare_deduplicates_prompt_target_pairs(prepare_mod, tmp_path):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    row = {"type": "text", "prompt": "один", "answer": "два"}
    _write_jsonl(
        src,
        [
            row,
            dict(row),
            {"type": "text", "prompt": "один", "answer": "три"},
            {"type": "text", "prompt": "один", "answer": "черновик", "correction": "два"},
        ],
    )
    stats = prepare_mod.prepare_dataset(src, dst, system=None)
    assert stats["valid"] == 2
    assert stats["duplicates"] == 2
    lines = dst.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_prepare_preserves_russian_and_armenian_utf8(prepare_mod, tmp_path):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    prompt = "Բարև, ինչպե՞ս ես։ Расскажи про Ереван"
    answer = "Լավ եմ։ Ереван — столица Армении."
    _write_jsonl(src, [{"type": "text", "prompt": prompt, "answer": answer}])
    prepare_mod.prepare_dataset(src, dst, system="Օգնական Ayvia")
    raw = dst.read_bytes()
    text = raw.decode("utf-8")
    assert "Բարև" in text
    assert "Ереван" in text
    assert "Օգնական" in text
    rec = json.loads(text.splitlines()[0])
    roles = [m["role"] for m in rec["conversations"]]
    assert roles == ["system", "user", "assistant"]
    assert rec["conversations"][1]["content"] == prompt
    assert rec["conversations"][2]["content"] == answer
    assert "\\u" not in text


def test_prepare_strips_empty_entries(prepare_mod, tmp_path):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    src.write_text(
        "\n"
        + json.dumps({"type": "text", "prompt": "  ", "answer": "есть"}, ensure_ascii=False)
        + "\n"
        + json.dumps({"type": "text", "prompt": "вопрос", "answer": ""}, ensure_ascii=False)
        + "\n"
        + json.dumps({"type": "text", "prompt": "ok", "answer": "да"}, ensure_ascii=False)
        + "\n"
        + "{битый json\n",
        encoding="utf-8",
    )
    stats = prepare_mod.prepare_dataset(src, dst, system=None)
    assert stats["valid"] == 1
    assert stats["empty"] == 2
    assert stats["broken"] == 1
    assert stats["skipped"] == 3


def test_prepare_empty_input(prepare_mod, tmp_path, capsys):
    src = tmp_path / "empty.jsonl"
    dst = tmp_path / "out.jsonl"
    src.write_text("", encoding="utf-8")
    stats = prepare_mod.prepare_dataset(src, dst, system=None)
    assert stats["total"] == 0
    assert stats["valid"] == 0
    assert dst.read_text(encoding="utf-8") == ""
    out = capsys.readouterr().out
    assert "Всего строк:" in out
    assert "Валидных текстовых пар:" in out
    assert "Пропущено:" in out
    assert "Дубликатов" in out


def test_prepare_cli_writes_output_and_russian_stats(tmp_path):
    src = tmp_path / "training_dataset.jsonl"
    dst = tmp_path / "gemma3_train_ready.jsonl"
    _write_jsonl(
        src,
        [
            {"type": "text", "prompt": "Привет", "answer": "Здравствуйте"},
            {"type": "image", "prompt": "x"},
        ],
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(PREPARE_PATH),
            "--input",
            str(src),
            "--output",
            str(dst),
            "--no-system",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    assert "Всего строк:" in proc.stdout
    assert "Валидных текстовых пар:" in proc.stdout
    assert "Пропущено:" in proc.stdout
    rec = json.loads(dst.read_text(encoding="utf-8").splitlines()[0])
    assert rec["conversations"][0]["role"] == "user"


def test_prepare_missing_file_without_hf_repo(prepare_mod, tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_mod.prepare_dataset(
            tmp_path / "missing.jsonl",
            tmp_path / "out.jsonl",
            hf_dataset_repo="",
        )


def test_notebook_is_valid_nbformat_with_runnable_cells():
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert isinstance(nb.get("nbformat_minor"), int)
    cells = nb["cells"]
    assert isinstance(cells, list) and len(cells) >= 8
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    assert code_cells, "в блокноте должны быть исполняемые ячейки"
    assert md_cells, "в блокноте должны быть markdown-ячейки"
    joined_md = "\n".join("".join(c.get("source") or []) for c in md_cells)
    joined_code = "\n".join("".join(c.get("source") or []) for c in code_cells)
    assert "Unsloth" in joined_md or "unsloth" in joined_code
    assert "training_dataset.jsonl" in joined_md + joined_code
    assert "train_gemma3_unsloth.py" in joined_code
    assert "q4_k_m" in joined_code
    assert "q8_0" in joined_md + joined_code
    assert "wolf77771/ayvia-models" in joined_md + joined_code
    assert "--push-to-hf" in joined_code
    for cell in cells:
        assert cell["cell_type"] in {"markdown", "code"}
        assert "source" in cell
        source = cell["source"]
        assert isinstance(source, (str, list))
        if cell["cell_type"] == "code":
            assert "outputs" in cell
            assert "execution_count" in cell
            src = source if isinstance(source, str) else "".join(source)
            # runnable: each code cell is non-empty Python/IPython
            assert src.strip()
            magic = any(line.lstrip().startswith(("!", "%")) for line in src.splitlines())
            if not magic:
                ast.parse(src)


def test_train_script_syntax_and_cli_without_gpu(train_mod):
    py_compile.compile(str(TRAIN_PATH), doraise=True)
    py_compile.compile(str(PREPARE_PATH), doraise=True)
    args = train_mod.parse_args([])
    assert args.base_model == "unsloth/gemma-3-12b-it-unsloth-bnb-4bit"
    assert args.hf_models_repo == "wolf77771/ayvia-models"
    assert args.quant == "q4_k_m"
    assert args.push_to_hf is False

    args = train_mod.parse_args(
        [
            "--base-model",
            "unsloth/gemma-3-4b-it-unsloth-bnb-4bit",
            "--dataset",
            "data/training_dataset.jsonl",
            "--hf-dataset-repo",
            "user/ayvia-train",
            "--hf-models-repo",
            "wolf77771/ayvia-models",
            "--quant",
            "q8_0",
            "--epochs",
            "2",
            "--lr",
            "1e-4",
            "--batch-size",
            "1",
            "--max-seq-length",
            "1024",
            "--lora-r",
            "16",
            "--push-to-hf",
        ]
    )
    assert args.base_model.endswith("gemma-3-4b-it-unsloth-bnb-4bit")
    assert args.quant == "q8_0"
    assert args.epochs == 2.0
    assert args.lr == 1e-4
    assert args.batch_size == 1
    assert args.max_seq_length == 1024
    assert args.lora_r == 16
    assert args.push_to_hf is True

    with pytest.raises(SystemExit):
        train_mod.parse_args(["--quant", "q2_k"])

    help_proc = subprocess.run(
        [sys.executable, str(TRAIN_PATH), "--help"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in (
        "--base-model",
        "--dataset",
        "--hf-dataset-repo",
        "--hf-models-repo",
        "--quant",
        "--epochs",
        "--lr",
        "--batch-size",
        "--max-seq-length",
        "--lora-r",
        "--push-to-hf",
    ):
        assert flag in help_proc.stdout


def test_train_cli_env_defaults(train_mod, monkeypatch):
    monkeypatch.setenv("HF_MODELS_REPO", "wolf77771/ayvia-models")
    monkeypatch.setenv("HF_DATASET_REPO", "demo/ayvia-train")
    monkeypatch.setenv("GEMMA3_QUANT", "q8_0")
    monkeypatch.setenv("GEMMA3_BASE_MODEL", "unsloth/gemma-3-4b-it-unsloth-bnb-4bit")
    args = train_mod.parse_args([])
    assert args.hf_dataset_repo == "demo/ayvia-train"
    assert args.quant == "q8_0"
    assert "4b" in args.base_model


def test_train_loads_prepared_and_raw_conversations(train_mod, tmp_path):
    raw = tmp_path / "raw.jsonl"
    _write_jsonl(
        raw,
        [
            {
                "type": "text",
                "prompt": "Ինչպե՞ս ես",
                "answer": "չէ",
                "correction": "Լավ եմ",
            }
        ],
    )
    convos = train_mod.load_conversations(raw, system=None)
    assert len(convos) == 1
    assert convos[0][-1]["content"] == "Լավ եմ"

    ready = tmp_path / "ready.jsonl"
    _write_jsonl(
        ready,
        [
            {
                "conversations": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                ]
            }
        ],
    )
    convos = train_mod.load_conversations(ready, system=None)
    assert convos[0][0]["content"] == "Hello"


def test_timestamped_gguf_name(train_mod):
    from datetime import datetime, timezone

    name = train_mod.timestamped_gguf_name(
        "unsloth/gemma-3-12b-it-unsloth-bnb-4bit",
        "q4_k_m",
        when=datetime(2026, 12, 25, 16, 30, 0, tzinfo=timezone.utc),
    )
    assert name.endswith(".gguf")
    assert "Q4_K_M" in name
    assert "20261225T163000Z" in name
    assert "gemma-3-12b-it" in name


def test_readme_is_russian_and_covers_steps():
    text = README_PATH.read_text(encoding="utf-8")
    assert "prepare_gemma3_dataset.py" in text
    assert "train_gemma3_colab.ipynb" in text
    assert "wolf77771/ayvia-models" in text
    assert "q4_k_m" in text
    assert "Colab" in text
