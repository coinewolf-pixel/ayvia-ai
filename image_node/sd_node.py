from __future__ import annotations
"""
AYVIA SDXL Image Node (:7860).
CUDA (float16) when a GPU is present, otherwise CPU (bfloat16).
Optional Intel OpenVINO INT8 CPU backend with automatic PyTorch fallback.
Default model: SG161222/RealVisXL_V4.0_Lightning.
Optional trained HF checkpoint / LoRA via env or active_image_model.json.
Endpoints: GET /health, GET /status, POST /generate, POST /edit (img2img), POST /lineart.
"""
import base64
import gc
import inspect
import io
import json
import os
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import torch
    from PIL import Image
    from diffusers import (
        EulerDiscreteScheduler,
        StableDiffusionXLImg2ImgPipeline,
        StableDiffusionXLPipeline,
    )
    _RUNTIME_OK = True
except Exception:  # tests import helpers without the SDXL runtime
    torch = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    EulerDiscreteScheduler = None  # type: ignore[assignment]
    StableDiffusionXLImg2ImgPipeline = None  # type: ignore[assignment]
    StableDiffusionXLPipeline = None  # type: ignore[assignment]
    _RUNTIME_OK = False

BASE_DIR = Path(os.getenv("SD_NODE_BASE_DIR") or "/home/n-ayvia/ayvia_image_node")
_CACHE_ENV = (os.getenv("SD_CACHE_DIR") or "").strip()
CACHE_DIR = Path(_CACHE_ENV) if _CACHE_ENV else (BASE_DIR / "models_sdxl")
MODEL_ID = "SG161222/RealVisXL_V4.0_Lightning"
DEFAULT_LORA_SCALE = 0.8
OV_INT8_MARKER = ".ayvia_unet_int8"

if _RUNTIME_OK:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16
else:
    DEVICE = "cpu"
    DTYPE = "bfloat16"

# RealVisXL Lightning + Euler trailing: CFG 1.0–2.5, 4–8 steps. Default 6 / 2.1 for stabler anatomy.
DEFAULT_STEPS = int(os.getenv("SD_STEPS", "6"))
DEFAULT_CFG = float(os.getenv("SD_CFG", "2.1"))
LIGHTNING_MIN_CFG = 1.0
LIGHTNING_MAX_CFG = 2.5
LIGHTNING_MIN_STEPS = 4
LIGHTNING_MAX_STEPS = 8
_lock = threading.Lock()

pipe = None
img2img_pipe = None
_ACTIVE = {
    "custom_model": None,
    "active_lora": None,
    "lora_scale": DEFAULT_LORA_SCALE,
    "lora_trigger": "",
    "hf_manifest": None,
    "load_error": None,
    "model": MODEL_ID,
    "backend": "pytorch",
    "ov_dir": None,
    "ov_fallback_edit": False,
}
_MEM = {
    "rss_mb": 0,
    "hwm_mb": 0,
    "peak_generate_rss_mb": 0,
    "peak_edit_rss_mb": 0,
    "last_generate_rss_mb": 0,
    "last_edit_rss_mb": 0,
    "last_lineart_rss_mb": 0,
    "peak_lineart_rss_mb": 0,
}


def _env_thread_count(name: str) -> int | None:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except Exception:
        return None
    if value < 1:
        return None
    return value


def _cpu_infer_threads() -> int:
    """Leave cores free for uvicorn + Ollama while SDXL runs on CPU.

    Explicit SD_NUM_THREADS wins, then OMP_NUM_THREADS (systemd drop-in),
    otherwise reserve cores from the machine CPU count.
    """
    n = os.cpu_count() or 4
    explicit = _env_thread_count("SD_NUM_THREADS")
    if explicit is None:
        explicit = _env_thread_count("OMP_NUM_THREADS")
    if explicit is not None:
        return max(1, min(explicit, n))
    if n >= 8:
        reserved = 4
    elif n >= 4:
        reserved = 2
    else:
        reserved = 1
    return max(1, n - reserved)


_THREADS = _cpu_infer_threads()
if _RUNTIME_OK and DEVICE == "cpu":
    os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))
    torch.set_num_threads(_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def hf_models_dir() -> Path:
    raw = (os.getenv("SD_HF_MODELS_DIR") or "").strip()
    if raw:
        return Path(raw)
    return BASE_DIR / "hf_models"


def read_active_image_manifest(directory: Path | None = None) -> dict:
    """Load active_image_model.json written by hf_model_sync.py."""
    root = directory or hf_models_dir()
    path = root / "active_image_model.json"
    if not path.is_file():
        alt = BASE_DIR / "active_image_model.json"
        path = alt if alt.is_file() else path
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"[sd_node] manifest read error: {type(e).__name__}: {e}", flush=True)
        return {}


_SD15_PATH_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:sd[\-_]?1[\-_]?5|sd15|sdv1[\-_]?5|"
    r"stable[\-_]?diffusion[\-_]?v?1[\-_]?5)(?:[^a-z0-9]|$)",
    re.I,
)
_SDXL_PATH_RE = re.compile(r"(?:^|[^a-z0-9])sdxl(?:[^a-z0-9]|$)", re.I)
_SAFETENSORS_HEADER_MAX = 16 * 1024 * 1024


def _path_hints_sd15(path: str | None) -> bool:
    return bool(_SD15_PATH_RE.search((path or "").replace("\\", "/")))


def _path_hints_sdxl(path: str | None) -> bool:
    return bool(_SDXL_PATH_RE.search((path or "").replace("\\", "/")))


def read_safetensors_header(path: Path | str) -> dict:
    """Read only the safetensors JSON header. Tensor payloads stay on disk."""
    with Path(path).open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError("truncated safetensors header length")
        header_len = int.from_bytes(raw_len, "little")
        if header_len <= 1 or header_len > _SAFETENSORS_HEADER_MAX:
            raise ValueError(f"invalid safetensors header length {header_len}")
        raw = fh.read(header_len)
        if len(raw) != header_len:
            raise ValueError("truncated safetensors header")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("safetensors header is not an object")
    return data


def _lora_tensor_items(header: dict) -> list[tuple[str, list[int]]]:
    items: list[tuple[str, list[int]]] = []
    for key, info in header.items():
        if key == "__metadata__" or not isinstance(info, dict):
            continue
        shape = info.get("shape") or []
        dims: list[int] = []
        if isinstance(shape, list):
            for dim in shape:
                try:
                    dims.append(int(dim))
                except Exception:
                    continue
        items.append((str(key), dims))
    return items


def _is_cross_attn_kv(name: str) -> bool:
    low = name.lower().replace("-", "_")
    if "attn2" not in low and "cross_attn" not in low:
        return False
    return "to_k" in low or "to_v" in low


def _has_sdxl_text_encoder_keys(names: list[str]) -> bool:
    for name in names:
        low = name.lower()
        if (
            "text_encoder_2" in low
            or "lora_te2" in low
            or ".te2." in low
            or low.startswith("te2.")
            or "conditioner.embedders.1" in low
        ):
            return True
    return False


def _has_sd15_text_encoder_keys(names: list[str]) -> bool:
    has_te = False
    for name in names:
        low = name.lower()
        if "text_encoder_2" in low or "lora_te2" in low:
            return False
        if "text_encoder" in low or "lora_te_" in low or "lora_te." in low:
            has_te = True
    return has_te


def _cross_attn_dims(items: list[tuple[str, list[int]]]) -> set[int]:
    dims: set[int] = set()
    for name, shape in items:
        if not _is_cross_attn_kv(name):
            continue
        for dim in shape:
            if dim in {768, 1024, 1280, 2048}:
                dims.add(dim)
    return dims


def _adapter_config_hint(lora_path: Path) -> str | None:
    cfg_path = Path(lora_path).with_name("adapter_config.json")
    if not cfg_path.is_file():
        parent_cfg = Path(lora_path).parent / "adapter_config.json"
        cfg_path = parent_cfg if parent_cfg.is_file() else cfg_path
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    base = str(data.get("base_model_name_or_path") or "")
    low = base.lower()
    if _path_hints_sd15(base) or "stable-diffusion-v1-5" in low or "sd-v1-5" in low:
        return "sd15"
    if _path_hints_sdxl(base) or "sdxl" in low:
        return "sdxl"
    return None


def lora_sdxl_incompatibility(path: str | Path | None) -> str | None:
    """Return a reason if the LoRA is not SDXL-compatible, else None."""
    if not path:
        return None
    lora_path = Path(path)
    if not lora_path.is_file():
        return f"LoRA file missing: {lora_path}"
    try:
        header = read_safetensors_header(lora_path)
    except Exception as e:
        if _path_hints_sd15(str(lora_path)):
            return f"incompatible SD1.5 LoRA ({lora_path.name}): unreadable header ({e})"
        return f"could not confirm SDXL LoRA ({lora_path.name}): {e}"

    items = _lora_tensor_items(header)
    names = [name for name, _shape in items]
    cross_dims = _cross_attn_dims(items)
    sdxl = 2048 in cross_dims or _has_sdxl_text_encoder_keys(names)
    sd15 = (768 in cross_dims and 2048 not in cross_dims) or (
        _has_sd15_text_encoder_keys(names) and not sdxl
    )
    cfg_hint = _adapter_config_hint(lora_path)
    if sdxl:
        return None
    if sd15 or cfg_hint == "sd15" or _path_hints_sd15(str(lora_path)):
        detail = []
        if 768 in cross_dims:
            detail.append("cross-attn dim 768")
        if cfg_hint == "sd15":
            detail.append("adapter_config base is SD1.5")
        if _path_hints_sd15(str(lora_path)):
            detail.append("path hint sd15")
        why = ", ".join(detail) or "SD1.5 markers"
        return f"incompatible SD1.5 LoRA ({why})"
    if cfg_hint == "sdxl" or _path_hints_sdxl(str(lora_path)):
        return None
    return f"could not confirm SDXL-compatible LoRA ({lora_path.name})"


def resolve_image_selection(manifest: dict | None = None) -> dict:
    man = dict(manifest if manifest is not None else read_active_image_manifest())
    custom = (os.getenv("SD_CUSTOM_MODEL_PATH") or man.get("custom_model_path") or "").strip() or None
    lora = (os.getenv("SD_LORA_PATH") or man.get("lora_path") or "").strip() or None
    trigger = (os.getenv("SD_LORA_TRIGGER") or man.get("lora_trigger") or "").strip()
    raw_scale = os.getenv("SD_LORA_SCALE")
    if raw_scale is None or str(raw_scale).strip() == "":
        raw_scale = man.get("lora_scale", DEFAULT_LORA_SCALE)
    try:
        scale = float(raw_scale)
    except Exception:
        scale = DEFAULT_LORA_SCALE
    scale = max(0.0, min(1.5, scale))
    if custom and not Path(custom).exists():
        print(f"[sd_node] custom model path missing: {custom}", flush=True)
        custom = None
    if lora and not Path(lora).exists():
        print(f"[sd_node] LoRA path missing: {lora}", flush=True)
        lora = None
    return {
        "custom_model": custom,
        "active_lora": lora,
        "lora_scale": scale,
        "lora_trigger": trigger,
        "hf_manifest": man or None,
    }


def apply_lora_trigger(prompt: str, trigger: str | None = None) -> str:
    trig = (trigger if trigger is not None else _ACTIVE.get("lora_trigger") or "").strip()
    text = (prompt or "").strip()
    if not trig:
        return text
    if trig.lower() in text.lower():
        return text
    return f"{trig}, {text}" if text else trig


def cpu_backend_preference() -> str:
    raw = (os.getenv("SD_CPU_BACKEND") or "auto").strip().lower()
    if raw in ("auto", "openvino", "pytorch"):
        return raw
    return "auto"


def ov_dir() -> Path:
    raw = (os.getenv("SD_OV_DIR") or "").strip()
    if raw:
        return Path(raw)
    return CACHE_DIR / "openvino_realvisxl_int8"


def ov_model_ready(directory: Path | None = None) -> bool:
    root = Path(directory) if directory is not None else ov_dir()
    return root.is_dir() and (root / "model_index.json").is_file()


def optimum_ov_importable() -> bool:
    try:
        from optimum.intel.openvino import OVStableDiffusionXLPipeline  # noqa: F401

        return True
    except Exception:
        return False


def select_cpu_backend(
    *,
    device: str | None = None,
    backend_pref: str | None = None,
    custom_model: str | None = None,
    active_lora: str | None = None,
    ov_directory: Path | str | None = None,
    ov_available: bool | None = None,
) -> str:
    """Pick OpenVINO only on CPU when the exported INT8 model can actually load.

    CUDA always wins. Custom checkpoints and LoRA stay on the existing PyTorch path.
    Missing Optimum, a missing export dir, or SD_CPU_BACKEND=pytorch all select PyTorch.
    """
    dev = (device if device is not None else DEVICE) or "cpu"
    pref = (backend_pref if backend_pref is not None else cpu_backend_preference()).strip().lower()
    if pref not in ("auto", "openvino", "pytorch"):
        pref = "auto"
    if str(dev).lower() != "cpu":
        return "pytorch"
    if pref == "pytorch":
        return "pytorch"
    if custom_model or active_lora:
        return "pytorch"
    directory = Path(ov_directory) if ov_directory is not None else ov_dir()
    if not ov_model_ready(directory):
        return "pytorch"
    available = optimum_ov_importable() if ov_available is None else bool(ov_available)
    if not available:
        return "pytorch"
    return "openvino"


def _ov_config() -> dict:
    threads = int(globals().get("_THREADS") or _cpu_infer_threads())
    return {
        "INFERENCE_NUM_THREADS": str(max(1, threads)),
        "PERFORMANCE_HINT": "LATENCY",
    }


def _prepare_ov_pipe(target_pipe):
    target_pipe.scheduler = EulerDiscreteScheduler.from_config(
        target_pipe.scheduler.config,
        timestep_spacing="trailing",
    )
    return target_pipe


def _load_openvino_txt2img(ov_path: Path):
    from optimum.intel.openvino import OVStableDiffusionXLPipeline

    loaded = OVStableDiffusionXLPipeline.from_pretrained(
        str(ov_path),
        device="CPU",
        ov_config=_ov_config(),
    )
    return _prepare_ov_pipe(loaded)


def _rss_snapshot() -> dict:
    rss = hwm = 0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) // 1024
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) // 1024
    except Exception:
        pass
    _MEM["rss_mb"] = rss
    _MEM["hwm_mb"] = max(int(_MEM.get("hwm_mb") or 0), hwm)
    return {"rss_mb": rss, "hwm_mb": hwm}


def _malloc_trim() -> None:
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _release_request_memory() -> None:
    gc.collect()
    if torch is not None:
        try:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
    _malloc_trim()
    _rss_snapshot()


def _drop_pipes() -> None:
    """Release every resident SDXL pipeline before loading a different backend."""
    global pipe, img2img_pipe
    pipe = None
    img2img_pipe = None
    gc.collect()
    if torch is not None:
        try:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
    _malloc_trim()


def _load_openvino_img2img(ov_path: Path, txt2img_pipe):
    """Reuse the already compiled OpenVINO weights. Never load a second SDXL copy."""
    try:
        from optimum.intel.openvino import OVStableDiffusionXLImg2ImgPipeline
    except Exception as e:
        print(
            f"[sd_node] OpenVINO img2img class unavailable ({type(e).__name__}: {e}); "
            "photo editing will swap to a single PyTorch pipeline",
            flush=True,
        )
        return None
    try:
        if not hasattr(OVStableDiffusionXLImg2ImgPipeline, "from_pipe"):
            print(
                "[sd_node] OpenVINO img2img from_pipe unavailable; "
                "refusing to load a second OpenVINO SDXL copy",
                flush=True,
            )
            return None
        loaded = OVStableDiffusionXLImg2ImgPipeline.from_pipe(txt2img_pipe)
        return _prepare_ov_pipe(loaded)
    except Exception as e:
        print(
            f"[sd_node] OpenVINO img2img failed ({type(e).__name__}: {e}); "
            "photo editing will swap to a single PyTorch pipeline",
            flush=True,
        )
        return None


def _load_openvino_pipelines(ov_path: Path):
    txt2img = _load_openvino_txt2img(ov_path)
    img2img = _load_openvino_img2img(ov_path, txt2img)
    return txt2img, img2img


def _try_load_openvino(selection: dict) -> bool:
    """Load the optional OpenVINO backend. Any failure returns False for PyTorch fallback."""
    global pipe, img2img_pipe, _ACTIVE
    custom = selection.get("custom_model")
    lora = selection.get("active_lora")
    if select_cpu_backend(custom_model=custom, active_lora=lora) != "openvino":
        if cpu_backend_preference() in ("auto", "openvino") and DEVICE == "cpu" and not custom and not lora:
            reason = "model dir missing" if not ov_model_ready() else "optimum.intel is not importable"
            if cpu_backend_preference() == "openvino" or ov_model_ready():
                print(
                    f"[sd_node] OpenVINO requested but not used ({reason}); using PyTorch",
                    flush=True,
                )
        return False
    ov_path = ov_dir()
    try:
        print(f"[sd_node] loading OpenVINO INT8 SDXL from {ov_path} on CPU...", flush=True)
        txt2img, img2img = _load_openvino_pipelines(ov_path)
        if txt2img is None:
            raise RuntimeError("OpenVINO txt2img pipeline is empty")
        pipe = txt2img
        img2img_pipe = img2img
        _ACTIVE["backend"] = "openvino"
        _ACTIVE["ov_dir"] = str(ov_path)
        _ACTIVE["model"] = MODEL_ID
        print(
            f"[sd_node] OpenVINO ready | ov_dir={ov_path} | img2img="
            f"{'openvino' if img2img is not None else 'pytorch-fallback'}",
            flush=True,
        )
        return True
    except Exception as e:
        print(
            f"[sd_node] OpenVINO load/compile failed ({type(e).__name__}: {e}); "
            "falling back to PyTorch",
            flush=True,
        )
        _drop_pipes()
        _ACTIVE["backend"] = "pytorch"
        _ACTIVE["ov_dir"] = None
        return False


def _unload_openvino_load_pytorch() -> None:
    """Drop OpenVINO first, then load one PyTorch pipeline for /edit."""
    global pipe, img2img_pipe, _ACTIVE
    if not _RUNTIME_OK:
        raise RuntimeError("SDXL runtime (torch/diffusers) is not available")
    print("[sd_node] unloading OpenVINO before PyTorch /edit fallback...", flush=True)
    _drop_pipes()
    loaded = _prepare_pipe(_load_sdxl_pipe())
    pipe = loaded
    img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(loaded)
    _ACTIVE["backend"] = "pytorch"
    _ACTIVE["ov_fallback_edit"] = True
    _release_request_memory()


def _restore_openvino_after_edit() -> None:
    """After a temporary PyTorch /edit, free it and bring OpenVINO back."""
    global pipe, img2img_pipe, _ACTIVE
    if not _ACTIVE.get("ov_fallback_edit"):
        return
    print("[sd_node] unloading PyTorch fallback and restoring OpenVINO...", flush=True)
    _drop_pipes()
    _ACTIVE["ov_fallback_edit"] = False
    selection = {
        "custom_model": None,
        "active_lora": None,
        "lora_scale": DEFAULT_LORA_SCALE,
        "lora_trigger": "",
        "hf_manifest": _ACTIVE.get("hf_manifest"),
    }
    if _try_load_openvino(selection):
        _release_request_memory()
        return
    print("[sd_node] OpenVINO restore failed; keeping a single PyTorch pipeline", flush=True)
    loaded = _prepare_pipe(_load_sdxl_pipe())
    pipe = loaded
    img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(loaded)
    _ACTIVE["backend"] = "pytorch"
    _release_request_memory()


def _ensure_img2img_pipe():
    """Return img2img without ever keeping PyTorch and OpenVINO SDXL loaded together."""
    global pipe, img2img_pipe
    if img2img_pipe is not None:
        return img2img_pipe
    if _ACTIVE.get("backend") == "openvino" and pipe is not None:
        ov_img = _load_openvino_img2img(Path(_ACTIVE.get("ov_dir") or ov_dir()), pipe)
        if ov_img is not None:
            img2img_pipe = ov_img
            return img2img_pipe
        _unload_openvino_load_pytorch()
        return img2img_pipe
    if not _RUNTIME_OK:
        raise RuntimeError("SDXL runtime (torch/diffusers) is not available")
    print("[sd_node] loading PyTorch img2img...", flush=True)
    if pipe is None:
        pipe = _prepare_pipe(_load_sdxl_pipe())
    img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
    return img2img_pipe


def _make_generator(seed: int):
    if torch is None:
        return None
    device = "cpu" if _ACTIVE.get("backend") == "openvino" else DEVICE
    try:
        return torch.Generator(device).manual_seed(int(seed))
    except Exception:
        return torch.Generator("cpu").manual_seed(int(seed))


def _dtype_kwargs() -> dict:
    """Pass dtype in a way that works on older and newer diffusers."""
    try:
        params = inspect.signature(StableDiffusionXLPipeline.from_pretrained).parameters
    except (TypeError, ValueError):
        params = {}
    if "dtype" in params and "torch_dtype" not in params:
        return {"dtype": DTYPE}
    return {"torch_dtype": DTYPE}


def _load_sdxl_pipe():
    kwargs = {
        "variant": "fp16",
        "use_safetensors": True,
        "cache_dir": str(CACHE_DIR),
        "low_cpu_mem_usage": True,
        **_dtype_kwargs(),
    }
    try:
        return StableDiffusionXLPipeline.from_pretrained(MODEL_ID, **kwargs)
    except TypeError:
        alt = dict(kwargs)
        if "torch_dtype" in alt:
            alt["dtype"] = alt.pop("torch_dtype")
        else:
            alt["torch_dtype"] = alt.pop("dtype", DTYPE)
        return StableDiffusionXLPipeline.from_pretrained(MODEL_ID, **alt)


def _load_custom_checkpoint(path: str):
    p = Path(path)
    kwargs = {
        "low_cpu_mem_usage": True,
        **_dtype_kwargs(),
    }
    if p.is_dir() or (p / "model_index.json").is_file():
        folder = str(p if p.is_dir() else p.parent)
        try:
            return StableDiffusionXLPipeline.from_pretrained(folder, local_files_only=True, **kwargs)
        except TypeError:
            alt = dict(kwargs)
            if "torch_dtype" in alt:
                alt["dtype"] = alt.pop("torch_dtype")
            else:
                alt["torch_dtype"] = alt.pop("dtype", DTYPE)
            return StableDiffusionXLPipeline.from_pretrained(folder, local_files_only=True, **alt)
    if not hasattr(StableDiffusionXLPipeline, "from_single_file"):
        raise RuntimeError("diffusers has no StableDiffusionXLPipeline.from_single_file")
    try:
        return StableDiffusionXLPipeline.from_single_file(str(p), **kwargs)
    except TypeError:
        alt = dict(kwargs)
        if "torch_dtype" in alt:
            alt["dtype"] = alt.pop("torch_dtype")
        else:
            alt["torch_dtype"] = alt.pop("dtype", DTYPE)
        return StableDiffusionXLPipeline.from_single_file(str(p), **alt)


def _lora_apply_mismatch(target_pipe) -> str | None:
    """Detect a silent no-op LoRA load when the runtime exposes adapter state."""
    adapters = None
    if hasattr(target_pipe, "get_list_adapters"):
        try:
            adapters = target_pipe.get_list_adapters()
        except Exception:
            adapters = None
    if isinstance(adapters, dict):
        loaded = [name for names in adapters.values() for name in (names or [])]
        if not loaded:
            return "LoRA applied with no matching SDXL adapter keys"
    elif isinstance(adapters, (list, tuple)) and len(adapters) == 0:
        return "LoRA applied with no matching SDXL adapter keys"
    return None


def _apply_lora(target_pipe, lora_path: str, scale: float):
    reason = lora_sdxl_incompatibility(lora_path)
    if reason:
        raise RuntimeError(reason)
    path = Path(lora_path)
    weight = path.name if path.is_file() else None
    folder = str(path.parent if path.is_file() else path)
    try:
        if weight:
            target_pipe.load_lora_weights(folder, weight_name=weight)
        else:
            target_pipe.load_lora_weights(folder)
    except TypeError:
        target_pipe.load_lora_weights(str(path))
    mismatch = _lora_apply_mismatch(target_pipe)
    if mismatch:
        raise RuntimeError(mismatch)
    if hasattr(target_pipe, "fuse_lora"):
        try:
            target_pipe.fuse_lora(lora_scale=scale)
            return target_pipe
        except Exception:
            pass
    if hasattr(target_pipe, "set_adapters"):
        try:
            target_pipe.set_adapters(["default"], adapter_weights=[scale])
        except Exception:
            pass
    return target_pipe


def _prepare_pipe(pipe):
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="trailing",
    )
    pipe.to(DEVICE)
    # SDXL VAE in fp16/bf16 burns highlights and blotches color. Keep decode in float32
    # on both CUDA and CPU; tiling/slicing below keep the extra VAE memory bounded.
    if hasattr(pipe, "upcast_vae"):
        pipe.upcast_vae()
    elif hasattr(pipe, "vae"):
        pipe.vae.to(dtype=torch.float32)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "config"):
        try:
            pipe.vae.config.force_upcast = True
        except Exception:
            pass
    try:
        pipe.enable_attention_slicing(1)
    except Exception:
        pipe.enable_attention_slicing()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    return pipe


def load_runtime(selection: dict | None = None) -> dict:
    """Load default RealVisXL, optionally swapping in a trained HF checkpoint/LoRA."""
    global pipe, img2img_pipe, _ACTIVE
    if not _RUNTIME_OK:
        raise RuntimeError("SDXL runtime (torch/diffusers) is not available")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sel = dict(selection or resolve_image_selection())
    _ACTIVE.update(sel)
    _ACTIVE["load_error"] = None
    _ACTIVE["model"] = MODEL_ID
    _ACTIVE["backend"] = "pytorch"
    _ACTIVE["ov_dir"] = None
    custom = sel.get("custom_model")
    lora = sel.get("active_lora")
    scale = float(sel.get("lora_scale") or DEFAULT_LORA_SCALE)
    if lora:
        incompat = lora_sdxl_incompatibility(lora)
        if incompat:
            print(
                f"[sd_node] ignoring incompatible LoRA {lora}: {incompat}",
                flush=True,
            )
            _ACTIVE["load_error"] = incompat
            _ACTIVE["active_lora"] = None
            sel["active_lora"] = None
            lora = None
    loaded = None
    used_custom = False
    used_lora = False
    if not custom and not lora and _try_load_openvino(sel):
        print(
            f"[sd_node] ready on :7860 | model={_ACTIVE['model']} | device={DEVICE} | "
            f"backend=openvino | scheduler=euler_trailing | steps={DEFAULT_STEPS} | cfg={DEFAULT_CFG} | "
            f"lora={_ACTIVE.get('active_lora')} | custom={_ACTIVE.get('custom_model')}",
            flush=True,
        )
        return dict(_ACTIVE)
    try:
        if custom:
            print(f"[sd_node] loading custom HF checkpoint {custom} on {DEVICE} ({DTYPE})...", flush=True)
            loaded = _load_custom_checkpoint(custom)
            used_custom = True
            _ACTIVE["model"] = custom
        else:
            print(f"[sd_node] loading {MODEL_ID} on {DEVICE} ({DTYPE})...", flush=True)
            loaded = _load_sdxl_pipe()
        if lora:
            print(f"[sd_node] loading LoRA {lora} scale={scale}...", flush=True)
            loaded = _apply_lora(loaded, lora, scale)
            used_lora = True
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(
            f"[sd_node] custom HF checkpoint/LoRA failed ({err}); "
            f"falling back to {MODEL_ID}",
            flush=True,
        )
        _ACTIVE["load_error"] = err
        _ACTIVE["custom_model"] = None
        _ACTIVE["active_lora"] = None
        _ACTIVE["model"] = MODEL_ID
        used_custom = False
        used_lora = False
        loaded = None
        if _try_load_openvino(
            {
                "custom_model": None,
                "active_lora": None,
            }
        ):
            print(
                f"[sd_node] ready on :7860 | model={_ACTIVE['model']} | device={DEVICE} | "
                f"backend=openvino | scheduler=euler_trailing | steps={DEFAULT_STEPS} | cfg={DEFAULT_CFG} | "
                f"lora={_ACTIVE.get('active_lora')} | custom={_ACTIVE.get('custom_model')}",
                flush=True,
            )
            return dict(_ACTIVE)
        loaded = _load_sdxl_pipe()
    loaded = _prepare_pipe(loaded)
    pipe = loaded
    img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
    _ACTIVE["backend"] = "pytorch"
    _ACTIVE["ov_dir"] = None
    if not used_lora:
        _ACTIVE["active_lora"] = None if _ACTIVE.get("load_error") else _ACTIVE.get("active_lora")
    print(
        f"[sd_node] ready on :7860 | model={_ACTIVE['model']} | device={DEVICE} | "
        f"backend=pytorch | scheduler=euler_trailing | steps={DEFAULT_STEPS} | cfg={DEFAULT_CFG} | vae=fp32 | "
        f"lora={_ACTIVE.get('active_lora')} | custom={_ACTIVE.get('custom_model')}",
        flush=True,
    )
    return dict(_ACTIVE)


NEG = (
    "three legs, extra legs, extra feet, duplicate limbs, malformed legs, twisted legs, "
    "extra limbs, extra arms, detached limb, bad anatomy, "
    "deformed face, deformed mouth, bad teeth, cross-eyed, pixelated, artifacts, "
    "oil painting, painterly, illustration, cgi, 3d render, plastic skin, "
    "airbrushed, blurry, low quality, jpeg artifacts, watermark, text"
)

_ART_TRIGGER_RE = re.compile(
    r"\b(8k|4k|uhd|hdr|hyper[- ]?realistic|masterpiece|best quality|"
    r"ultra[- ]detailed|highly detailed|sharp focus|artstation|"
    r"trending on artstation|unreal engine|octane(?: render)?|digital art)\b",
    re.I,
)


def _neutralize_photo_prompt(p: str) -> str:
    """Drop CGI/digital-art buzzwords that push RealVisXL Lightning into painting."""
    t = _ART_TRIGGER_RE.sub(" ", p or "")
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,+", ", ", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t


def _build_prompt(p: str) -> tuple[str, str, bool]:
    cleaned = _neutralize_photo_prompt(p)
    low = cleaned.lower()
    is_col = any(w in low for w in ("ներկիր", "nerkir", "раскраск", "coloring", "line art"))
    short_p = " ".join(cleaned.split()[:64])
    if is_col:
        return (
            f"coloring book page, clean black ink outlines, white background, {short_p}",
            "color, colorful, gray, shading, gradient, 3d, photo, shadows, blurry",
            True,
        )
    quality = (
        "candid raw DSLR photograph, clean natural skin, sharp focus, "
        "soft natural daylight"
    )
    photo = f"{short_p}, {quality}" if short_p else quality
    photo = apply_lora_trigger(photo)
    return (photo, NEG, False)


def _build_edit_prompt(p: str) -> tuple[str, str]:
    """Правка: сначала само изменение, потом identity/качество. CLIP режет хвост."""
    short_p = " ".join(_neutralize_photo_prompt(p).split()[:72])
    body = (
        f"{short_p}, clearly visible requested change, same person, same face, "
        "raw DSLR photograph, natural skin pores, sharp individual hair strands"
    )
    return (apply_lora_trigger(body), NEG)


def _parse_seed(raw) -> int:
    try:
        if raw is None or str(raw).strip() == "":
            return random.randint(1, 2147483647)
        v = int(raw)
        if v < 0:
            return random.randint(1, 2147483647)
        return v % 2147483647 or 1
    except Exception:
        return random.randint(1, 2147483647)


def _round8(value, default: int) -> int:
    try:
        v = int(value)
    except Exception:
        v = default
    return max(8, v) // 8 * 8


def _clamp_cfg(raw) -> float:
    try:
        v = float(raw)
    except Exception:
        v = DEFAULT_CFG
    return max(LIGHTNING_MIN_CFG, min(LIGHTNING_MAX_CFG, v))


def _clamp_steps(raw) -> int:
    try:
        v = int(raw)
    except Exception:
        v = DEFAULT_STEPS
    return max(LIGHTNING_MIN_STEPS, min(LIGHTNING_MAX_STEPS, v))


def _default_max_side() -> int:
    # Native SDXL long side. 32 GB RAM + VAE tiling keep this safe on CPU.
    return 1216


def _edit_max_side() -> int:
    """Cap /edit working resolution so CPU img2img stays inside the cgroup."""
    raw = (os.getenv("SD_EDIT_MAX_SIDE") or "").strip()
    if raw:
        try:
            return max(512, min(_default_max_side(), int(raw)))
        except Exception:
            pass
    return 1024 if DEVICE == "cpu" else _default_max_side()


def _clamp_wh(w: int, h: int, max_side: int) -> tuple[int, int]:
    scale = min(max_side / max(w, h, 1), 1.0)
    nw = max(256, int(w * scale) // 8 * 8)
    nh = max(256, int(h * scale) // 8 * 8)
    return nw, nh


_BODY_POSE_RE = re.compile(
    r"\b("
    r"lying|reclining|sitting|seated|beds?|legs?|knees?|bikini|naked|nude|body|"
    r"лежит|лежа|лежать|лёжа|сидит|сидя|сидеть|"
    r"кровать|кровати|постель|постели|"
    r"ноги|нога|ногу|ногах|колени|колено|коленях|"
    r"бикини|голая|голый|голые|обнаж\w*|тело|телом|"
    r"lezhit|lejit|sidit|sidya|krovat\w*|postel\w*|nogi|noga|koleni|koleno|"
    r"golaya|goliy|telo"
    r")\b",
    re.I,
)


def _pick_size(prompt: str, body: dict) -> tuple[int, int]:
    low = prompt.lower()
    # Native SDXL buckets. 768px CPU sizes were starving full-body anatomy.
    portrait, landscape, square = (832, 1216), (1216, 832), (1024, 1024)
    full_body = any(
        k in low
        for k in (
            "full body", "full-body", "fullbody", "full length", "standing",
            "в полный рост", "полный рост", "во весь рост",
        )
    )
    person = bool(
        re.search(
            r"\b(woman|man|girl|person|portrait|poses?|девушка|женщина|мужчина|портрет)\b"
            r"|looking at the camera",
            low,
        )
    )
    body_pose = bool(_BODY_POSE_RE.search(low))
    if full_body or person or any(k in low for k in ("vertical", "portrait", "портрет")):
        w, h = portrait
    elif any(k in low for k in ("wide", "cinematic", "landscape", "пейзаж")):
        w, h = landscape
    elif body_pose:
        w, h = portrait
    else:
        w, h = square
    if "width" in body:
        w = _round8(body.get("width"), w)
    if "height" in body:
        h = _round8(body.get("height"), h)
    return _clamp_wh(w, h, _default_max_side())


def _fit_size(im: Image.Image, max_side: int | None = None) -> Image.Image:
    if max_side is None:
        max_side = _default_max_side()
    w, h = im.size
    scale = min(max_side / max(w, h), 1.0)
    nw = max(256, int(w * scale) // 8 * 8)
    nh = max(256, int(h * scale) // 8 * 8)
    return im.resize((nw, nh), Image.LANCZOS)


def _load_lineart_module():
    try:
        import lineart as lineart_mod
        return lineart_mod
    except ImportError:
        pass
    import importlib.util

    path = Path(__file__).resolve().parent / "lineart.py"
    spec = importlib.util.spec_from_file_location("ayvia_sd_lineart", path)
    if spec is None or spec.loader is None:
        raise ImportError("lineart.py missing")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lineart_status() -> dict:
    try:
        return _load_lineart_module().status()
    except Exception as e:
        return {"ok": False, "load_error": f"{type(e).__name__}: {e}"}


def _decode_lineart_bgr(image_b64: str):
    import numpy as np

    raw_b64 = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
    raw = base64.b64decode(raw_b64)
    if Image is None:
        from PIL import Image as PILImage
    else:
        PILImage = Image
    im = PILImage.open(io.BytesIO(raw)).convert("RGB")
    rgb = np.array(im)
    return rgb[:, :, ::-1].copy()


def status_payload() -> dict:
    dtype = str(DTYPE).replace("torch.", "")
    backend = _ACTIVE.get("backend") or "pytorch"
    payload = {
        "ok": True,
        "device": DEVICE,
        "dtype": dtype,
        "model": _ACTIVE.get("model") or MODEL_ID,
        "scheduler": "euler_trailing",
        "steps": DEFAULT_STEPS,
        "cfg": DEFAULT_CFG,
        "vae": "float32",
        "cache_dir": str(CACHE_DIR),
        "port": 7860,
        "backend": backend,
        "cpu_backend": cpu_backend_preference(),
        "rss_mb": _rss_snapshot()["rss_mb"],
        "hwm_mb": _MEM.get("hwm_mb") or 0,
        "peak_generate_rss_mb": _MEM.get("peak_generate_rss_mb") or 0,
        "peak_edit_rss_mb": _MEM.get("peak_edit_rss_mb") or 0,
        "last_generate_rss_mb": _MEM.get("last_generate_rss_mb") or 0,
        "last_edit_rss_mb": _MEM.get("last_edit_rss_mb") or 0,
        "last_lineart_rss_mb": _MEM.get("last_lineart_rss_mb") or 0,
        "peak_lineart_rss_mb": _MEM.get("peak_lineart_rss_mb") or 0,
        "lineart": _lineart_status(),
        "edit_max_side": _edit_max_side(),
        "active_lora": _ACTIVE.get("active_lora"),
        "custom_model": _ACTIVE.get("custom_model"),
        "lora_scale": _ACTIVE.get("lora_scale"),
        "lora_trigger": _ACTIVE.get("lora_trigger") or "",
        "hf_manifest": _ACTIVE.get("hf_manifest"),
        "load_error": _ACTIVE.get("load_error"),
    }
    if backend == "openvino" and _ACTIVE.get("ov_dir"):
        payload["ov_dir"] = _ACTIVE.get("ov_dir")
    return payload


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            body = b"OK sdxl"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            data = json.dumps(status_payload()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        ln = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(ln) or b"{}")

        if self.path == "/generate":
            p = str(body.get("prompt", "portrait of a woman")).strip()
            w, h = _pick_size(p, body)
            steps = _clamp_steps(body.get("steps", DEFAULT_STEPS))
            cfg = _clamp_cfg(body.get("cfg", DEFAULT_CFG))
            full_p, use_neg, _is_col = _build_prompt(p)
            seed = _parse_seed(body.get("seed"))
            g = _make_generator(seed)
            with _lock:
                with torch.inference_mode():
                    img = pipe(
                        prompt=full_p,
                        negative_prompt=use_neg,
                        num_inference_steps=steps,
                        guidance_scale=cfg,
                        width=w,
                        height=h,
                        generator=g,
                    ).images[0]
                snap = _rss_snapshot()
                _MEM["last_generate_rss_mb"] = snap["rss_mb"]
                _MEM["peak_generate_rss_mb"] = max(int(_MEM.get("peak_generate_rss_mb") or 0), snap["rss_mb"], snap["hwm_mb"])
                _release_request_memory()
            self._send_png(img)
            return

        if self.path == "/edit":
            try:
                img_b64 = str(body.get("image_b64", "")).strip()
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                if not img_b64:
                    self._send_json(400, {"error": "нужно исходное изображение"})
                    return
                p = str(body.get("prompt", "")).strip()
                denoise = float(body.get("denoise", 0.58))
                steps = _clamp_steps(body.get("steps", DEFAULT_STEPS))
                cfg = _clamp_cfg(body.get("cfg", DEFAULT_CFG))
                full_p, use_neg = _build_edit_prompt(p)
                raw = base64.b64decode(img_b64)
                seed = _parse_seed(body.get("seed"))
                g = _make_generator(seed)
                with _lock:
                    src = _fit_size(
                        Image.open(io.BytesIO(raw)).convert("RGB"),
                        max_side=_edit_max_side(),
                    )
                    try:
                        edit_pipe = _ensure_img2img_pipe()
                        with torch.inference_mode():
                            img = edit_pipe(
                                prompt=full_p,
                                negative_prompt=use_neg,
                                image=src,
                                strength=max(0.15, min(0.85, denoise)),
                                num_inference_steps=steps,
                                guidance_scale=cfg,
                                generator=g,
                            ).images[0]
                    finally:
                        src = None
                        _restore_openvino_after_edit()
                        snap = _rss_snapshot()
                        _MEM["last_edit_rss_mb"] = snap["rss_mb"]
                        _MEM["peak_edit_rss_mb"] = max(int(_MEM.get("peak_edit_rss_mb") or 0), snap["rss_mb"], snap["hwm_mb"])
                        _release_request_memory()
                self._send_png(img)
            except Exception as e:
                self._send_json(500, {"error": f"sd-node /edit: {type(e).__name__}: {e}"})
            return

        if self.path == "/lineart":
            try:
                img_b64 = str(body.get("image_b64", "")).strip()
                if not img_b64:
                    self._send_json(400, {"error": "нужно исходное изображение"})
                    return
                detail = str(body.get("detail") or "normal")
                long_side = int(body.get("long_side") or 1024)
                long_side = max(512, min(1280, long_side))
                lineart_mod = _load_lineart_module()
                if not lineart_mod.weights_ready():
                    self._send_json(503, {"error": "lineart model missing"})
                    return
                bgr = _decode_lineart_bgr(img_b64)
                with _lock:
                    result = lineart_mod.infer_lineart(bgr, detail=detail, long_side=long_side)
                    snap = _rss_snapshot()
                    _MEM["last_lineart_rss_mb"] = snap["rss_mb"]
                    _MEM["peak_lineart_rss_mb"] = max(
                        int(_MEM.get("peak_lineart_rss_mb") or 0), snap["rss_mb"], snap["hwm_mb"]
                    )
                    _release_request_memory()
                if Image is None:
                    from PIL import Image as PILImage
                else:
                    PILImage = Image
                png = io.BytesIO()
                PILImage.fromarray(result["gray"], mode="L").save(png, format="PNG")
                self._send_json(
                    200,
                    {
                        "image_b64": base64.b64encode(png.getvalue()).decode("ascii"),
                        "model": result.get("model"),
                        "kind": result.get("kind"),
                        "seconds": result.get("seconds"),
                        "rss_mb": snap["rss_mb"],
                        "rss_delta_mb": result.get("rss_delta_mb"),
                        "width": result.get("width"),
                        "height": result.get("height"),
                    },
                )
            except Exception as e:
                self._send_json(500, {"error": f"sd-node /lineart: {type(e).__name__}: {e}"})
            return

        self.send_response(404)
        self.end_headers()

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_png(self, img: Image.Image) -> None:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = buf.getvalue()
        buf.close()
        _release_request_memory()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:  # noqa: ANN002
        return


if __name__ == "__main__":
    load_runtime()
    ThreadingHTTPServer(("0.0.0.0", 7860), Handler).serve_forever()
