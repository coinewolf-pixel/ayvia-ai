from __future__ import annotations
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SD_NODE = (ROOT / "image_node" / "sd_node.py").read_text(encoding="utf-8")


def _load_sd_node():
    spec = importlib.util.spec_from_file_location(
        "ayvia_sd_node_quality", ROOT / "image_node" / "sd_node.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_lightning_defaults_stay_in_safe_range():
    assert 'DEFAULT_STEPS = int(os.getenv("SD_STEPS", "6"))' in SD_NODE
    assert 'DEFAULT_CFG = float(os.getenv("SD_CFG", "2.1"))' in SD_NODE
    assert "LIGHTNING_MAX_CFG = 2.5" in SD_NODE
    assert "LIGHTNING_MAX_STEPS = 8" in SD_NODE
    assert "_clamp_cfg(" in SD_NODE
    assert "_clamp_steps(" in SD_NODE
    media_py = (ROOT / "media.py").read_text(encoding="utf-8")
    assert 'os.getenv("SD_STEPS", "6")' in media_py
    assert 'os.getenv("SD_CFG", "2.1")' in media_py


def test_lightning_scheduler_uses_trailing_timesteps():
    assert "EulerDiscreteScheduler.from_config(" in SD_NODE
    assert 'timestep_spacing="trailing"' in SD_NODE
    assert '"scheduler": "euler_trailing"' in SD_NODE
    assert "DPMSolverMultistepScheduler" not in SD_NODE
    assert "use_karras_sigmas=True" not in SD_NODE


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
    assert "candid raw DSLR photograph" in SD_NODE
    assert "clean natural skin" in SD_NODE
    assert "soft natural daylight" in SD_NODE
    assert "subtle natural freckles" not in SD_NODE
    assert "three legs, extra legs, extra feet, duplicate limbs, malformed legs, twisted legs" in SD_NODE
    assert "extra limbs, extra arms, detached limb" in SD_NODE
    assert "deformed mouth" in SD_NODE
    assert "bad teeth" in SD_NODE
    assert "pixelated" in SD_NODE
    assert "oil painting, painterly, illustration, cgi, 3d render, plastic skin" in SD_NODE
    assert "float32" in SD_NODE
    media_py = (ROOT / "media.py").read_text(encoding="utf-8")
    assert "raw DSLR photograph" in media_py
    assert "sharp focus, 8k" not in media_py
    assert "_neutralize_photo_prompt" in media_py
    assert "_mostly_english" in media_py


def test_photo_prompts_do_not_inject_freckles_and_keep_subject_first():
    sd = _load_sd_node()
    subject = "woman sitting on a bed, one knee raised, looking at the camera"
    photo, neg, is_col = sd._build_prompt(subject)
    assert is_col is False
    assert "subtle natural freckles" not in photo.lower()
    assert "freckles" not in photo.lower()
    assert photo.startswith(subject)
    assert photo.index(subject) < photo.index("candid raw DSLR photograph")
    assert "clean natural skin" in photo
    assert "soft natural daylight" in photo
    assert neg == sd.NEG


def test_negative_prompt_keeps_anatomy_terms_in_clip_window():
    sd = _load_sd_node()
    words = sd.NEG.replace(",", " ").split()
    assert len(words) < 70
    front = sd.NEG.lower()
    for term in (
        "three legs",
        "extra legs",
        "extra feet",
        "duplicate limbs",
        "malformed legs",
        "twisted legs",
        "extra limbs",
        "detached limb",
        "bad anatomy",
    ):
        assert term in front
        assert front.index(term) < front.index("oil painting")
        assert front.index(term) < front.index("cgi")
    assert front.startswith(
        "three legs, extra legs, extra feet, duplicate limbs, malformed legs, twisted legs"
    )


def test_lightning_steps_and_cfg_allow_eight_and_two_point_five():
    sd = _load_sd_node()
    assert sd.DEFAULT_STEPS == 6
    assert sd.DEFAULT_CFG == 2.1
    assert sd.LIGHTNING_MAX_STEPS == 8
    assert sd.LIGHTNING_MAX_CFG == 2.5
    assert sd._clamp_steps(8) == 8
    assert sd._clamp_steps(9) == 8
    assert sd._clamp_steps(3) == 4
    assert sd._clamp_cfg(2.5) == 2.5
    assert sd._clamp_cfg(3.0) == 2.5
    assert sd._clamp_cfg(0.5) == 1.0
    status = sd.status_payload()
    assert status["scheduler"] == "euler_trailing"
    assert status["steps"] == 6
    assert status["cfg"] == 2.1


def test_pick_size_uses_portrait_for_body_and_pose_scenes():
    sd = _load_sd_node()
    portrait = (832, 1216)
    landscape = (1216, 832)
    square = (1024, 1024)
    for prompt in (
        "lying on a bed, legs raised",
        "sitting, knees up",
        "nude on bed",
        "bikini on the beach",
        "full body standing",
        "лежит на кровати",
        "сидит на кровати, ноги",
        "lezhit na krovati",
        "sidit, nogi",
        "golaya na krovati",
        "woman sitting on a bed, one knee raised, looking at the camera",
    ):
        assert sd._pick_size(prompt, {}) == portrait, prompt
    assert sd._pick_size("wide cinematic landscape", {}) == landscape
    assert sd._pick_size("lying on a bed, wide cinematic shot", {}) == landscape
    assert sd._pick_size("cat on a windowsill", {}) == square
    assert sd._pick_size("somebody walking downtown", {}) == square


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
