"""CPU line-art annotator for coloring pages.

Informative Drawings generators from Hugging Face ``lllyasviel/Annotators``:
``sk_model.pth`` (fine) and ``sk_model2.pth`` (coarse). The module is imported
by sd_node and, when torch is present, by the AYVIA photo-ops process.
"""
from __future__ import annotations

import gc
import os
import threading
import time
from pathlib import Path

LINEART_SIDE = 1024
FINE_NAME = "sk_model.pth"
COARSE_NAME = "sk_model2.pth"
HF_REPO = "lllyasviel/Annotators"

_lock = threading.Lock()
_models: dict[str, object] = {}
_load_error: str | None = None


def _rss_mb() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except Exception:
        return 0
    return 0


def candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    env = (os.getenv("LINEART_MODEL_DIR") or "").strip()
    if env:
        dirs.append(Path(env))
    here = Path(__file__).resolve().parent
    dirs.extend(
        [
            here / "lineart_models",
            here.parent / "assets" / "models" / "lineart",
            Path(os.getenv("SD_NODE_BASE_DIR") or "/home/n-ayvia/ayvia_image_node") / "lineart_models",
            Path.home() / "ayvia_image_node" / "lineart_models",
        ]
    )
    seen: set[str] = set()
    out: list[Path] = []
    for path in dirs:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def find_weight(name: str) -> Path | None:
    for folder in candidate_dirs():
        path = folder / name
        if path.is_file() and path.stat().st_size > 1_000_000:
            return path
    return None


def weights_ready() -> bool:
    return find_weight(FINE_NAME) is not None


def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


def _build_generator():
    torch, nn = _torch()

    class ResidualBlock(nn.Module):
        def __init__(self, in_features: int):
            super().__init__()
            self.conv_block = nn.Sequential(
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_features, in_features, 3),
                nn.InstanceNorm2d(in_features),
                nn.ReLU(inplace=True),
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_features, in_features, 3),
                nn.InstanceNorm2d(in_features),
            )

        def forward(self, x):
            return x + self.conv_block(x)

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            self.model0 = nn.Sequential(
                nn.ReflectionPad2d(3),
                nn.Conv2d(3, 64, 7),
                nn.InstanceNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.model1 = nn.Sequential(
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.InstanceNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, stride=2, padding=1),
                nn.InstanceNorm2d(256),
                nn.ReLU(inplace=True),
            )
            self.model2 = nn.Sequential(*[ResidualBlock(256) for _ in range(3)])
            self.model3 = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.model4 = nn.Sequential(
                nn.ReflectionPad2d(3),
                nn.Conv2d(64, 1, 7),
                nn.Sigmoid(),
            )

        def forward(self, x):
            out = self.model0(x)
            out = self.model1(out)
            out = self.model2(out)
            out = self.model3(out)
            return self.model4(out)

    return Generator()


def _load_state(path: Path):
    torch, _nn = _torch()
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    if isinstance(ckpt, dict):
        ckpt = {str(k).replace("module.", ""): v for k, v in ckpt.items()}
    return ckpt


def load_model(kind: str = "fine"):
    """Load and cache one Informative Drawings generator on CPU."""
    global _load_error
    name = COARSE_NAME if kind == "coarse" else FINE_NAME
    with _lock:
        cached = _models.get(name)
        if cached is not None:
            return cached
        path = find_weight(name)
        if path is None:
            _load_error = f"missing {name}"
            raise FileNotFoundError(_load_error)
        torch, _nn = _torch()
        model = _build_generator()
        model.load_state_dict(_load_state(path), strict=True)
        model.eval()
        model.to("cpu")
        _models[name] = model
        _load_error = None
        torch.set_grad_enabled(False)
        return model


def unload_models() -> None:
    with _lock:
        _models.clear()
    gc.collect()


def choose_kind(detail: str) -> str:
    """Fine weights keep faces and props; coarse scribbles rugs and furniture."""
    del detail
    return "fine"


def _resize_long_side(bgr, side: int):
    import numpy as np
    from PIL import Image

    h, w = bgr.shape[:2]
    scale = side / float(max(h, w))
    if abs(scale - 1.0) < 0.01:
        return bgr
    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    rgb = bgr[:, :, ::-1]
    im = Image.fromarray(np.ascontiguousarray(rgb))
    resample = Image.Resampling.BOX if scale < 1.0 else Image.Resampling.BICUBIC
    im = im.resize((nw, nh), resample)
    out = np.array(im)
    return out[:, :, ::-1]


def infer_lineart(bgr, detail: str = "normal", long_side: int = LINEART_SIDE) -> dict:
    """Return a grayscale line map: dark lines on a light background."""
    import numpy as np

    t0 = time.time()
    rss_before = _rss_mb()
    kind = choose_kind(detail)
    model = load_model(kind)
    torch, _nn = _torch()
    work = _resize_long_side(bgr, int(long_side) or LINEART_SIDE)
    h, w = work.shape[:2]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        work_pad = np.pad(work, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    else:
        work_pad = work
    rgb = np.ascontiguousarray(work_pad[:, :, ::-1])
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    with torch.inference_mode():
        pred = model(tensor)[0, 0].detach().cpu().numpy()
    gray = (pred[:h, :w] * 255.0).clip(0, 255).astype(np.uint8)
    if float(gray.mean()) < 127.0:
        gray = 255 - gray
    del tensor, pred
    keep = (os.getenv("LINEART_KEEP_MODEL") or "1").strip() != "0"
    if not keep:
        unload_models()
    rss_after = _rss_mb()
    return {
        "gray": gray,
        "model": COARSE_NAME if kind == "coarse" else FINE_NAME,
        "kind": kind,
        "seconds": round(time.time() - t0, 3),
        "rss_mb": rss_after,
        "rss_delta_mb": max(0, rss_after - rss_before),
        "width": int(w),
        "height": int(h),
    }


def status() -> dict:
    return {
        "ok": weights_ready(),
        "fine": str(find_weight(FINE_NAME) or ""),
        "coarse": str(find_weight(COARSE_NAME) or ""),
        "loaded": sorted(_models),
        "load_error": _load_error,
        "rss_mb": _rss_mb(),
        "keep_model": (os.getenv("LINEART_KEEP_MODEL") or "1").strip() != "0",
    }
