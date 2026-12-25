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
    assert 'algorithm_type="dpmsolver++"' in SD_NODE
    assert 'algorithm_type="sde-dpmsolver++"' not in SD_NODE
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


def test_cpu_threads_leave_room_for_chat_and_ollama():
    assert "def _cpu_infer_threads()" in SD_NODE
    assert "reserved = 4" in SD_NODE
    assert "torch.set_num_threads(_THREADS)" in SD_NODE
    assert "torch.set_num_interop_threads(1)" in SD_NODE
    assert "torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))" not in SD_NODE


def test_default_prompts_prefer_raw_dslr_photography():
    assert "raw DSLR photograph" in SD_NODE
    assert "natural skin pores" in SD_NODE
    assert "sharp individual hair strands" in SD_NODE
    assert "oil painting, painting, painterly, brush strokes" in SD_NODE
    assert "digital art, cgi, 3d render, airbrushed, smudged, plastic skin" in SD_NODE
    assert "deep fried, deformed face" in SD_NODE
    assert "float32" in SD_NODE
    media_py = (ROOT / "media.py").read_text(encoding="utf-8")
    assert "raw DSLR photograph" in media_py
    assert "sharp focus, 8k" not in media_py
    assert "_neutralize_photo_prompt" in media_py
    assert "_mostly_english" in media_py


def test_art_trigger_buzzwords_are_stripped_from_user_prompts():
    import re

    import media

    raw = (
        "Tall woman with long wavy black hair, pale skin, pressed against a dark wall, "
        "dramatic side lighting, explicit, 8k, masterpiece, hyperrealistic, 4k uhd"
    )
    cleaned = media._neutralize_photo_prompt(raw)
    src = SD_NODE
    start = src.index("_ART_TRIGGER_RE")
    end = src.index("def _build_prompt")
    ns: dict = {"re": re}
    exec(src[start:end], ns)
    node_cleaned = ns["_neutralize_photo_prompt"](raw)
    for blob in (cleaned, node_cleaned):
        low = blob.lower()
        assert "8k" not in low
        assert "4k" not in low
        assert "uhd" not in low
        assert "masterpiece" not in low
        assert "hyperrealistic" not in low
        assert "dark wall" in low
        assert "dramatic side lighting" in low
        assert "wavy black hair" in low


def test_memory_optimizations_and_optional_sdxl_lora_stay_in_place():
    assert '"low_cpu_mem_usage": True' in SD_NODE
    assert "pipe.vae.enable_tiling()" in SD_NODE
    assert "pipe.vae.enable_slicing()" in SD_NODE
    assert "enable_attention_slicing" in SD_NODE
    assert "RealVisXL_V4.0_Lightning" in SD_NODE
    assert "load_lora_weights" in SD_NODE
    assert "from_single_file" in SD_NODE
    assert "falling back to" in SD_NODE
    assert "torch_dtype" in SD_NODE
    assert '"dtype"' in SD_NODE or "'dtype'" in SD_NODE
