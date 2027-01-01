from __future__ import annotations

import importlib.util
from pathlib import Path

import media

ROOT = Path(__file__).resolve().parent.parent
SD_NODE = ROOT / "image_node" / "sd_node.py"


def safetensors_bytes(tensors: dict[str, list[int]]) -> bytes:
    import json

    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    payload = bytearray()
    for name, shape in tensors.items():
        count = 1
        for dim in shape:
            count *= max(int(dim), 1)
        nbytes = count * 4
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        payload.extend(b"\0" * nbytes)
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(raw) % 8)) % 8
    raw = raw + (b" " * pad)
    return len(raw).to_bytes(8, "little") + raw + bytes(payload)


def write_sdxl_lora(path: Path) -> Path:
    path.write_bytes(
        safetensors_bytes(
            {
                "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight": [2, 2048],
                "text_encoder_2.text_model.encoder.layers.0.self_attn.q_proj.lora_A.weight": [2, 1280],
            }
        )
    )
    return path


def write_sd15_lora(path: Path) -> Path:
    path.write_bytes(
        safetensors_bytes(
            {
                "base_model.model.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight": [16, 768],
            }
        )
    )
    return path


def _load_sd_node(name: str = "ayvia_sd_node_openvino"):
    spec = importlib.util.spec_from_file_location(name, SD_NODE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _fake_ov_dir(tmp_path: Path) -> Path:
    ov = tmp_path / "openvino_realvisxl_int8"
    (ov / "unet").mkdir(parents=True)
    (ov / "model_index.json").write_text("{}", encoding="utf-8")
    (ov / "unet" / "openvino_model.xml").write_text("<xml/>", encoding="utf-8")
    return ov


class _FakePipe:
    def __init__(self):
        self.scheduler = type("S", (), {"config": {}})()


def _patch_pytorch_runtime(sd, monkeypatch, tmp_path):
    calls = {"default": 0}

    def fake_default():
        calls["default"] += 1
        return _FakePipe()

    class _Img2Img:
        @staticmethod
        def from_pipe(p):
            return p

    monkeypatch.setattr(sd, "_RUNTIME_OK", True)
    monkeypatch.setattr(sd, "DEVICE", "cpu")
    monkeypatch.setattr(sd, "_load_sdxl_pipe", fake_default)
    monkeypatch.setattr(sd, "_prepare_pipe", lambda p: p)
    monkeypatch.setattr(sd, "CACHE_DIR", tmp_path / "models_sdxl")
    monkeypatch.setattr(sd, "StableDiffusionXLImg2ImgPipeline", _Img2Img)
    return calls


def test_realvisxl_lightning_defaults_to_six_steps(monkeypatch):
    monkeypatch.delenv("SD_STEPS", raising=False)
    monkeypatch.delenv("SD_CFG", raising=False)
    sd = _load_sd_node("ayvia_sd_node_steps_default")
    assert sd.MODEL_ID == "SG161222/RealVisXL_V4.0_Lightning"
    assert sd.DEFAULT_STEPS == 6
    assert sd.DEFAULT_CFG == 2.1
    assert sd._clamp_steps(6) == 6
    assert sd.status_payload()["steps"] == 6
    assert sd.status_payload()["cfg"] == 2.1
    monkeypatch.delenv("SD_STEPS", raising=False)
    monkeypatch.delenv("SD_CFG", raising=False)
    assert media._lightning_steps() == 6
    assert media._lightning_cfg() == 2.1


def test_sd_steps_env_override(monkeypatch):
    monkeypatch.setenv("SD_STEPS", "6")
    sd = _load_sd_node("ayvia_sd_node_steps_override")
    assert sd.DEFAULT_STEPS == 6
    assert media._lightning_steps() == 6
    monkeypatch.setenv("SD_STEPS", "8")
    sd8 = _load_sd_node("ayvia_sd_node_steps_eight")
    assert sd8.DEFAULT_STEPS == 8
    assert sd8._clamp_steps(8) == 8


def test_backend_auto_missing_dir_is_pytorch(tmp_path, monkeypatch):
    sd = _load_sd_node("ayvia_sd_node_backend_missing")
    monkeypatch.setattr(sd, "DEVICE", "cpu")
    monkeypatch.setenv("SD_CPU_BACKEND", "auto")
    missing = tmp_path / "no-openvino-here"
    assert (
        sd.select_cpu_backend(
            device="cpu",
            backend_pref="auto",
            ov_directory=missing,
            ov_available=True,
        )
        == "pytorch"
    )


def test_backend_pytorch_forced(tmp_path, monkeypatch):
    sd = _load_sd_node("ayvia_sd_node_backend_forced")
    ov = _fake_ov_dir(tmp_path)
    assert (
        sd.select_cpu_backend(
            device="cpu",
            backend_pref="pytorch",
            ov_directory=ov,
            ov_available=True,
        )
        == "pytorch"
    )
    monkeypatch.setenv("SD_CPU_BACKEND", "pytorch")
    monkeypatch.setattr(sd, "ov_dir", lambda: ov)
    monkeypatch.setattr(sd, "optimum_ov_importable", lambda: True)
    monkeypatch.setattr(sd, "DEVICE", "cpu")
    assert sd.select_cpu_backend(ov_directory=ov, ov_available=True) == "pytorch"


def test_backend_auto_mocked_openvino_dir_and_loader(tmp_path, monkeypatch):
    sd = _load_sd_node("ayvia_sd_node_backend_ov")
    ov = _fake_ov_dir(tmp_path)
    assert (
        sd.select_cpu_backend(
            device="cpu",
            backend_pref="auto",
            ov_directory=ov,
            ov_available=True,
        )
        == "openvino"
    )
    calls = _patch_pytorch_runtime(sd, monkeypatch, tmp_path)
    monkeypatch.setattr(sd, "ov_dir", lambda: ov)
    monkeypatch.setattr(sd, "optimum_ov_importable", lambda: True)
    monkeypatch.setenv("SD_CPU_BACKEND", "auto")
    fake_txt = _FakePipe()
    fake_img = _FakePipe()
    monkeypatch.setattr(sd, "_load_openvino_pipelines", lambda path: (fake_txt, fake_img))
    active = sd.load_runtime(
        {
            "custom_model": None,
            "active_lora": None,
            "lora_scale": 0.8,
            "lora_trigger": "",
            "hf_manifest": None,
        }
    )
    assert active["backend"] == "openvino"
    assert active["ov_dir"] == str(ov)
    assert sd.pipe is fake_txt
    assert sd.img2img_pipe is fake_img
    assert calls["default"] == 0
    status = sd.status_payload()
    assert status["backend"] == "openvino"
    assert status["ov_dir"] == str(ov)


def test_openvino_load_exception_falls_back_to_pytorch(tmp_path, monkeypatch):
    sd = _load_sd_node("ayvia_sd_node_backend_fallback")
    ov = _fake_ov_dir(tmp_path)
    calls = _patch_pytorch_runtime(sd, monkeypatch, tmp_path)
    monkeypatch.setattr(sd, "ov_dir", lambda: ov)
    monkeypatch.setattr(sd, "optimum_ov_importable", lambda: True)
    monkeypatch.setenv("SD_CPU_BACKEND", "auto")

    def boom(_path):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(sd, "_load_openvino_pipelines", boom)
    active = sd.load_runtime(
        {
            "custom_model": None,
            "active_lora": None,
            "lora_scale": 0.8,
            "lora_trigger": "",
            "hf_manifest": None,
        }
    )
    assert calls["default"] == 1
    assert active["backend"] == "pytorch"
    assert sd.status_payload()["backend"] == "pytorch"
    assert "ov_dir" not in sd.status_payload()


def test_active_lora_or_custom_model_stays_on_pytorch(tmp_path, monkeypatch):
    sd = _load_sd_node("ayvia_sd_node_backend_lora")
    ov = _fake_ov_dir(tmp_path)
    lora = tmp_path / "face.safetensors"
    write_sdxl_lora(lora)
    custom = tmp_path / "custom.safetensors"
    custom.write_bytes(b"ckpt")
    assert (
        sd.select_cpu_backend(
            device="cpu",
            backend_pref="auto",
            active_lora=str(lora),
            ov_directory=ov,
            ov_available=True,
        )
        == "pytorch"
    )
    assert (
        sd.select_cpu_backend(
            device="cpu",
            backend_pref="openvino",
            custom_model=str(custom),
            ov_directory=ov,
            ov_available=True,
        )
        == "pytorch"
    )

    calls = _patch_pytorch_runtime(sd, monkeypatch, tmp_path)
    monkeypatch.setattr(sd, "ov_dir", lambda: ov)
    monkeypatch.setattr(sd, "optimum_ov_importable", lambda: True)
    monkeypatch.setenv("SD_CPU_BACKEND", "auto")
    monkeypatch.setattr(sd, "_load_custom_checkpoint", lambda path: _FakePipe())
    monkeypatch.setattr(sd, "_apply_lora", lambda pipe, path, scale: pipe)
    ov_calls = {"n": 0}

    def ov_loader(_path):
        ov_calls["n"] += 1
        return _FakePipe(), _FakePipe()

    monkeypatch.setattr(sd, "_load_openvino_pipelines", ov_loader)
    active = sd.load_runtime(
        {
            "custom_model": None,
            "active_lora": str(lora),
            "lora_scale": 0.8,
            "lora_trigger": "ayviaface",
            "hf_manifest": None,
        }
    )
    assert ov_calls["n"] == 0
    assert calls["default"] == 1
    assert active["backend"] == "pytorch"
    assert active["active_lora"] == str(lora)


def test_cuda_always_beats_openvino(tmp_path):
    sd = _load_sd_node("ayvia_sd_node_backend_cuda")
    ov = _fake_ov_dir(tmp_path)
    assert (
        sd.select_cpu_backend(
            device="cuda",
            backend_pref="openvino",
            ov_directory=ov,
            ov_available=True,
        )
        == "pytorch"
    )


def test_status_includes_backend_field(monkeypatch):
    monkeypatch.delenv("SD_STEPS", raising=False)
    sd = _load_sd_node("ayvia_sd_node_status_backend")
    status = sd.status_payload()
    assert "backend" in status
    assert status["backend"] in ("openvino", "pytorch")
    src = SD_NODE.read_text(encoding="utf-8")
    assert '"backend": backend' in src
    assert "SD_CPU_BACKEND" in src
    assert "SD_OV_DIR" in src
    export_src = (ROOT / "image_node" / "export_openvino.py").read_text(encoding="utf-8")
    assert "nncf.compress_weights" in export_src
    assert "RealVisXL_V4.0_Lightning" in export_src
    assert "model_index.json" in export_src
    assert "openvino_model.xml" in export_src
    assert '"unet"' in export_src


def test_incompatible_sd15_lora_keeps_openvino_selection(tmp_path, monkeypatch):
    sd = _load_sd_node("ayvia_sd_node_backend_sd15_guard")
    ov = _fake_ov_dir(tmp_path)
    lora = tmp_path / "adapter_model.safetensors"
    write_sd15_lora(lora)
    assert sd.lora_sdxl_incompatibility(str(lora))
    assert (
        sd.select_cpu_backend(
            device="cpu",
            backend_pref="auto",
            active_lora=None,
            ov_directory=ov,
            ov_available=True,
        )
        == "openvino"
    )

    calls = _patch_pytorch_runtime(sd, monkeypatch, tmp_path)
    monkeypatch.setattr(sd, "ov_dir", lambda: ov)
    monkeypatch.setattr(sd, "optimum_ov_importable", lambda: True)
    monkeypatch.setenv("SD_CPU_BACKEND", "auto")
    fake_txt = _FakePipe()
    fake_img = _FakePipe()
    ov_calls = {"n": 0}

    def ov_loader(_path):
        ov_calls["n"] += 1
        return fake_txt, fake_img

    monkeypatch.setattr(sd, "_load_openvino_pipelines", ov_loader)
    active = sd.load_runtime(
        {
            "custom_model": None,
            "active_lora": str(lora),
            "lora_scale": 0.8,
            "lora_trigger": "",
            "hf_manifest": None,
        }
    )
    assert ov_calls["n"] == 1
    assert calls["default"] == 0
    assert active["backend"] == "openvino"
    assert active["active_lora"] is None
    assert active["load_error"]
    assert "SD1.5" in active["load_error"] or "768" in active["load_error"]
    status = sd.status_payload()
    assert status["backend"] == "openvino"
    assert status["active_lora"] is None
