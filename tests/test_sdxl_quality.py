from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SD_NODE = (ROOT / "image_node" / "sd_node.py").read_text(encoding="utf-8")


def test_lightning_defaults_stay_in_safe_range():
    assert 'DEFAULT_STEPS = int(os.getenv("SD_STEPS", "6"))' in SD_NODE
    assert 'DEFAULT_CFG = float(os.getenv("SD_CFG", "1.5"))' in SD_NODE
    assert "LIGHTNING_MAX_CFG = 2.0" in SD_NODE
    assert "LIGHTNING_MAX_STEPS = 6" in SD_NODE
    assert "_clamp_cfg(" in SD_NODE
    assert "_clamp_steps(" in SD_NODE


def test_lightning_scheduler_uses_trailing_timesteps():
    assert 'algorithm_type="sde-dpmsolver++"' in SD_NODE
    assert "use_karras_sigmas=True" in SD_NODE
    assert 'timestep_spacing="trailing"' in SD_NODE


def test_vae_is_upcast_on_cpu_and_cuda():
    assert "pipe.upcast_vae()" in SD_NODE
    assert 'if DEVICE == "cuda" and hasattr(pipe, "upcast_vae")' not in SD_NODE
    assert "force_upcast = True" in SD_NODE


def test_native_sdxl_sizes_replace_starved_cpu_768():
    assert "(832, 1216)" in SD_NODE
    assert "(1216, 832)" in SD_NODE
    assert "(1024, 1024)" in SD_NODE
    assert "(768, 960)" not in SD_NODE
    assert "(768, 768)" not in SD_NODE
    assert "return 1216" in SD_NODE


def test_memory_optimizations_and_no_sdxl_lora_stay_in_place():
    assert '"low_cpu_mem_usage": True' in SD_NODE
    assert "pipe.vae.enable_tiling()" in SD_NODE
    assert "pipe.vae.enable_slicing()" in SD_NODE
    assert "enable_attention_slicing" in SD_NODE
    assert "RealVisXL_V4.0_Lightning" in SD_NODE
    assert "load_lora" not in SD_NODE
    assert "torch_dtype" in SD_NODE
    assert '"dtype"' in SD_NODE or "'dtype'" in SD_NODE
