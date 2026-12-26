from __future__ import annotations
"""
Export SG161222/RealVisXL_V4.0_Lightning to OpenVINO IR and INT8-compress the UNet.

Reuses the local Hugging Face cache so a machine that already ran sd_node does not
re-download the checkpoint. Weight-only INT8 (`nncf.compress_weights`) needs no
calibration dataset and keeps photorealistic face quality while using AVX-512 VNNI.

  python3 image_node/export_openvino.py
  python3 image_node/export_openvino.py --force
"""
import argparse
import os
import sys
from pathlib import Path

MODEL_ID = "SG161222/RealVisXL_V4.0_Lightning"
DEFAULT_BASE = Path(os.getenv("SD_NODE_BASE_DIR") or "/home/n-ayvia/ayvia_image_node")
MARKER_NAME = ".ayvia_unet_int8"
INSTALL_HINT = (
    "Install the OpenVINO export stack into the SD node venv, then re-run:\n"
    "  /home/n-ayvia/ayvia_image_node/.venv_sd/bin/pip install "
    "'optimum-intel[openvino]' openvino nncf diffusers transformers accelerate\n"
    "  python3 image_node/export_openvino.py"
)


def _cache_dir() -> Path:
    raw = (os.getenv("SD_CACHE_DIR") or "").strip()
    if raw:
        return Path(raw)
    return DEFAULT_BASE / "models_sdxl"


def _ov_dir() -> Path:
    raw = (os.getenv("SD_OV_DIR") or "").strip()
    if raw:
        return Path(raw)
    return _cache_dir() / "openvino_realvisxl_int8"


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _fmt_size(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num} B"


def export_ready(ov_path: Path) -> bool:
    unet_xml = ov_path / "unet" / "openvino_model.xml"
    return (
        ov_path.is_dir()
        and (ov_path / "model_index.json").is_file()
        and unet_xml.is_file()
        and (ov_path / MARKER_NAME).is_file()
    )


def _require_export_stack() -> None:
    missing: list[str] = []
    for mod, pip_name in (
        ("optimum.intel.openvino", "optimum-intel[openvino]"),
        ("openvino", "openvino"),
        ("nncf", "nncf"),
        ("diffusers", "diffusers"),
    ):
        try:
            __import__(mod)
        except Exception:
            missing.append(pip_name)
    if missing:
        print(
            "[export_openvino] missing packages: " + ", ".join(missing),
            file=sys.stderr,
            flush=True,
        )
        print(INSTALL_HINT, file=sys.stderr, flush=True)
        raise SystemExit(2)


def _compress_unet_int8(ov_path: Path) -> None:
    import openvino as ov
    import nncf

    xml_path = ov_path / "unet" / "openvino_model.xml"
    bin_path = ov_path / "unet" / "openvino_model.bin"
    if not xml_path.is_file():
        raise FileNotFoundError(f"UNet IR missing: {xml_path}")
    print(f"[export_openvino] INT8 weight compression of UNet ({xml_path})...", flush=True)
    core = ov.Core()
    model = core.read_model(str(xml_path))
    compressed = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_ASYM)
    tmp_xml = ov_path / "unet" / "openvino_model.int8.xml"
    tmp_bin = ov_path / "unet" / "openvino_model.int8.bin"
    ov.save_model(compressed, str(tmp_xml), compress_to_fp16=False)
    if not tmp_xml.is_file() or not tmp_bin.is_file():
        raise RuntimeError("NNCF INT8 save did not produce unet XML/BIN")
    tmp_xml.replace(xml_path)
    tmp_bin.replace(bin_path)
    (ov_path / MARKER_NAME).write_text("INT8_ASYM unet\n", encoding="utf-8")
    print("[export_openvino] UNet INT8 weights saved", flush=True)


def _export_fp_ir(model_id: str, cache_dir: Path, ov_path: Path) -> None:
    from optimum.intel.openvino import OVStableDiffusionXLPipeline

    ov_path.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[export_openvino] exporting {model_id} -> {ov_path} (cache_dir={cache_dir})...",
        flush=True,
    )
    kwargs = {
        "export": True,
        "cache_dir": str(cache_dir),
        "compile": False,
    }
    pipe = None
    last_err: Exception | None = None
    for extra in (
        {"variant": "fp16", "use_safetensors": True, "local_files_only": True},
        {"use_safetensors": True, "local_files_only": True},
        {"variant": "fp16", "use_safetensors": True},
        {},
    ):
        try:
            pipe = OVStableDiffusionXLPipeline.from_pretrained(model_id, **kwargs, **extra)
            last_err = None
            break
        except Exception as e:
            last_err = e
            print(
                f"[export_openvino] export attempt failed ({type(e).__name__}: {e}); retrying...",
                flush=True,
            )
    if pipe is None:
        raise RuntimeError(f"OpenVINO export failed: {type(last_err).__name__}: {last_err}")
    pipe.save_pretrained(str(ov_path))
    del pipe
    print("[export_openvino] OpenVINO IR export complete", flush=True)


def _verify(ov_path: Path) -> None:
    index = ov_path / "model_index.json"
    unet_xml = ov_path / "unet" / "openvino_model.xml"
    if not index.is_file():
        raise FileNotFoundError(f"export missing {index}")
    if not unet_xml.is_file():
        raise FileNotFoundError(f"export missing {unet_xml}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export RealVisXL Lightning to OpenVINO IR with INT8 UNet weights.",
    )
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model id")
    parser.add_argument("--cache-dir", default="", help="HF cache dir (default SD_CACHE_DIR or models_sdxl)")
    parser.add_argument("--ov-dir", default="", help="OpenVINO output dir (default SD_OV_DIR)")
    parser.add_argument("--force", action="store_true", help="Re-export even if the INT8 dir already looks complete")
    args = parser.parse_args(argv)

    cache_dir = Path(args.cache_dir) if str(args.cache_dir).strip() else _cache_dir()
    ov_path = Path(args.ov_dir) if str(args.ov_dir).strip() else _ov_dir()

    print(f"[export_openvino] model={args.model}", flush=True)
    print(f"[export_openvino] cache_dir={cache_dir}", flush=True)
    print(f"[export_openvino] ov_dir={ov_path}", flush=True)

    if export_ready(ov_path) and not args.force:
        _verify(ov_path)
        print(
            f"[export_openvino] already exported ({_fmt_size(_dir_size(ov_path))}); skip. Use --force to rebuild.",
            flush=True,
        )
        return 0

    _require_export_stack()

    try:
        needs_export = args.force or not (
            (ov_path / "model_index.json").is_file()
            and (ov_path / "unet" / "openvino_model.xml").is_file()
        )
        if needs_export:
            _export_fp_ir(args.model, cache_dir, ov_path)
        else:
            print("[export_openvino] IR already present; applying INT8 UNet compression only", flush=True)
        _verify(ov_path)
        if args.force or not (ov_path / MARKER_NAME).is_file():
            _compress_unet_int8(ov_path)
        _verify(ov_path)
        if not (ov_path / MARKER_NAME).is_file():
            raise RuntimeError("INT8 marker missing after compression")
    except SystemExit:
        raise
    except Exception as e:
        print(f"[export_openvino] FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 1

    print(
        f"[export_openvino] done | {ov_path} | size={_fmt_size(_dir_size(ov_path))}",
        flush=True,
    )
    print(
        "[export_openvino] restart ayvia-sd-node, then check: curl -s http://127.0.0.1:7860/status",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
