from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import hf_model_sync as sync
from hf_sync_api import router as hf_sync_router
from tests.conftest import register

ROOT = Path(__file__).resolve().parent.parent


def safetensors_bytes(tensors: dict[str, list[int]]) -> bytes:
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


def sdxl_lora_bytes() -> bytes:
    return safetensors_bytes(
        {
            "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight": [2, 2048],
            "text_encoder_2.text_model.encoder.layers.0.self_attn.q_proj.lora_A.weight": [2, 1280],
        }
    )


def sd15_lora_bytes() -> bytes:
    return safetensors_bytes(
        {
            "base_model.model.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight": [16, 768],
            "base_model.model.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v.lora_A.weight": [16, 768],
        }
    )


def _load_sd_node():
    spec = importlib.util.spec_from_file_location("ayvia_sd_node", ROOT / "image_node" / "sd_node.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class FakeHf:
    def __init__(self, repos: dict[str, dict]):
        self.repos = repos
        self.downloads: list[tuple[str, str]] = []
        self.snapshots = 0

    def snapshot(self, repo: str) -> sync.RepoSnapshot:
        self.snapshots += 1
        data = self.repos[repo]
        files = []
        for item in data["files"]:
            files.append(
                sync.RepoFile(
                    path=item["path"],
                    size=item.get("size"),
                    sha256=item.get("sha256"),
                )
            )
        return sync.RepoSnapshot(repo=repo, sha=data["sha"], files=sync.classify_repo_files(files))

    def download_file(self, repo, remote_path, dest, revision, expected_size=None, expected_sha256=None):
        self.downloads.append((repo, remote_path))
        payload = self.repos[repo]["blobs"][remote_path]
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(payload)
        if expected_size and len(payload) != expected_size:
            part.unlink()
            raise RuntimeError("size mismatch")
        if expected_sha256 and hashlib.sha256(payload).hexdigest() != expected_sha256:
            part.unlink()
            raise RuntimeError("sha mismatch")
        os.replace(part, dest)
        return dest


@pytest.fixture()
def sync_env(tmp_path, monkeypatch):
    chat_dir = tmp_path / "hf_sync"
    image_dir = tmp_path / "hf_models"
    env_file = tmp_path / ".env"
    state_file = tmp_path / "hf_sync_state.json"
    env_file.write_text(
        "AYVIA_MODEL=huihui_ai/gemma3-abliterated\n"
        "OLLAMA_MODEL=huihui_ai/gemma3-abliterated\n"
        "NSFW_MODEL=huihui_ai/gemma3-abliterated\n"
        "ALLOW_NSFW=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_SYNC_TESTING", "1")
    monkeypatch.setenv("AYVIA_AI_DIR", str(tmp_path))
    monkeypatch.setenv("AYVIA_ENV_FILE", str(env_file))
    monkeypatch.setenv("HF_SYNC_STATE", str(state_file))
    monkeypatch.setenv("HF_SYNC_DIR", str(chat_dir))
    monkeypatch.setenv("SD_HF_MODELS_DIR", str(image_dir))
    monkeypatch.setenv("HF_MODELS_REPO", "wolf77771/ayvia-models")
    monkeypatch.setenv("HF_AUTO_RESTART", "1")
    monkeypatch.setenv("HF_OLLAMA_MODEL_NAME", "ayvia-hf-latest")
    monkeypatch.delenv("HF_CHAT_MODELS_REPO", raising=False)
    monkeypatch.delenv("HF_IMAGE_MODELS_REPO", raising=False)
    monkeypatch.delenv("HF_CHAT_GGUF_PATTERN", raising=False)
    monkeypatch.delenv("SD_LORA_TRIGGER", raising=False)
    monkeypatch.delenv("SD_LORA_PATH", raising=False)
    monkeypatch.delenv("SD_LORA_SCALE", raising=False)
    monkeypatch.delenv("SD_CUSTOM_MODEL_PATH", raising=False)
    sync.reset_for_tests()
    yield {
        "tmp": tmp_path,
        "chat_dir": chat_dir,
        "image_dir": image_dir,
        "env_file": env_file,
        "state_file": state_file,
    }
    sync.reset_for_tests()


def test_classify_gguf_lora_and_full_sdxl():
    files = sync.classify_repo_files(
        [
            sync.RepoFile("chat/model-Q4_K_M.gguf", size=4_000_000_000),
            sync.RepoFile("lora/ayvia_sdxl.safetensors", size=180_000_000),
            sync.RepoFile("photo_style.safetensors", size=220_000_000),
            sync.RepoFile("checkpoints/realvis_full.safetensors", size=6_500_000_000),
            sync.RepoFile("diffusers/model_index.json", size=600),
            sync.RepoFile("diffusers/unet/diffusion_pytorch_model.safetensors", size=5_000_000_000),
        ]
    )
    kinds = {f.path: f.kind for f in files}
    assert kinds["chat/model-Q4_K_M.gguf"] == "gguf"
    assert kinds["lora/ayvia_sdxl.safetensors"] == "lora"
    assert kinds["photo_style.safetensors"] == "lora"
    assert kinds["checkpoints/realvis_full.safetensors"] == "sdxl_checkpoint"
    assert kinds["diffusers/model_index.json"] == "diffusers_index"
    assert kinds["diffusers/unet/diffusion_pytorch_model.safetensors"] == "diffusers_part"


def test_pick_gguf_prefers_q4_k_m():
    files = sync.classify_repo_files(
        [
            sync.RepoFile("a-Q8_0.gguf", size=8),
            sync.RepoFile("b-Q5_K_M.gguf", size=5),
            sync.RepoFile("c-Q4_K_M.gguf", size=4),
        ]
    )
    picked = sync.pick_gguf(files)
    assert picked is not None
    assert picked.name == "c-Q4_K_M.gguf"


def test_no_gguf_leaves_gemma_untouched(sync_env):
    blob = sdxl_lora_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "aaa111",
                "files": [{"path": "lora/ayvia.safetensors", "size": len(blob), "sha256": sha}],
                "blobs": {"lora/ayvia.safetensors": blob},
            }
        }
    )
    ollama_calls = []
    result = sync.run_sync(client=fake, ollama_runner=lambda cmd: ollama_calls.append(cmd))
    assert result["ok"] is True
    assert result["skipped_chat"] is True
    assert result["chat_updated"] is False
    assert ollama_calls == []
    env = sync_env["env_file"].read_text(encoding="utf-8")
    assert "AYVIA_MODEL=huihui_ai/gemma3-abliterated" in env
    assert "OLLAMA_MODEL=huihui_ai/gemma3-abliterated" in env
    assert "NSFW_MODEL=huihui_ai/gemma3-abliterated" in env
    assert result["image_updated"] is True
    manifest = json.loads((sync_env["image_dir"] / "active_image_model.json").read_text(encoding="utf-8"))
    assert manifest["lora_path"].endswith("ayvia.safetensors")


def test_only_gguf_does_not_touch_image_manifest(sync_env):
    blob = b"gguf-bytes-" + b"y" * 80
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "bbb222",
                "files": [{"path": "ayvia-Q5_K_M.gguf", "size": len(blob)}],
                "blobs": {"ayvia-Q5_K_M.gguf": blob},
            }
        }
    )
    created = []
    result = sync.run_sync(client=fake, ollama_runner=lambda cmd: created.append(cmd))
    assert result["chat_updated"] is True
    assert result["skipped_image"] is True
    assert result["image_updated"] is False
    assert not (sync_env["image_dir"] / "active_image_model.json").exists()
    assert created and created[0][:3] == ["ollama", "create", "ayvia-hf-latest"]


def test_new_gguf_is_preferred_over_previous_filename(sync_env):
    old = b"old-gguf-" + b"a" * 40
    new = b"new-gguf-" + b"b" * 40
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "oldsha",
                "files": [{"path": "ayvia-Q4_K_M.gguf", "size": len(old)}],
                "blobs": {"ayvia-Q4_K_M.gguf": old},
            }
        }
    )
    first = sync.run_sync(client=fake, ollama_runner=lambda cmd: None)
    assert first["chat_updated"] is True
    fake.repos["wolf77771/ayvia-models"] = {
        "sha": "newsha",
        "files": [
            {"path": "ayvia-Q4_K_M.gguf", "size": len(old)},
            {"path": "trained-new-Q5_K_M.gguf", "size": len(new)},
        ],
        "blobs": {"ayvia-Q4_K_M.gguf": old, "trained-new-Q5_K_M.gguf": new},
    }
    second = sync.run_sync(client=fake, ollama_runner=lambda cmd: None)
    assert second["chat_updated"] is True
    assert second["chat_file"] == "trained-new-Q5_K_M.gguf"
    assert (sync_env["chat_dir"] / "trained-new-Q5_K_M.gguf").is_file()


def test_verify_failure_does_not_switch_active_model(sync_env):
    blob = b"gguf-bytes-" + b"c" * 40
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "verifysha",
                "files": [{"path": "broken-Q4_K_M.gguf", "size": len(blob)}],
                "blobs": {"broken-Q4_K_M.gguf": blob},
            }
        }
    )

    def boom(_name):
        raise RuntimeError("model failed to load")

    result = sync.run_sync(
        client=fake,
        ollama_runner=lambda cmd: None,
        verify_runner=boom,
    )
    assert result["ok"] is False
    assert result["chat_updated"] is False
    env = sync_env["env_file"].read_text(encoding="utf-8")
    assert "AYVIA_MODEL=huihui_ai/gemma3-abliterated" in env
    assert "OLLAMA_MODEL=huihui_ai/gemma3-abliterated" in env


def test_hf_sync_unit_allows_long_downloads_and_enable_script():
    service = (ROOT / "deploy" / "ayvia-hf-sync.service").read_text(encoding="utf-8")
    timer = (ROOT / "deploy" / "ayvia-hf-sync.timer").read_text(encoding="utf-8")
    script = (ROOT / "deploy" / "enable-hf-sync.sh").read_text(encoding="utf-8")
    docs = (ROOT / "docs" / "HF_SYNC.md").read_text(encoding="utf-8")
    assert "TimeoutStartSec=0" in service
    assert "OnUnitActiveSec=15min" in timer
    assert "ayvia-hf-sync.timer" in script
    assert "HF_TOKEN" in docs
    assert "wolf77771/ayvia-models" in docs


def test_unchanged_sha_skips_download_and_restart(sync_env):
    gguf = b"gguf-" + b"z" * 50
    lora = sdxl_lora_bytes()
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "ccc333",
                "files": [
                    {"path": "model-Q4_K_M.gguf", "size": len(gguf)},
                    {"path": "lora/face.safetensors", "size": len(lora)},
                ],
                "blobs": {"model-Q4_K_M.gguf": gguf, "lora/face.safetensors": lora},
            }
        }
    )
    restarts = []
    first = sync.run_sync(
        client=fake,
        ollama_runner=lambda cmd: None,
        restart_runner=lambda cmd: restarts.append(cmd),
    )
    assert first["chat_updated"] and first["image_updated"]
    downloads_after_first = list(fake.downloads)
    second = sync.run_sync(
        client=fake,
        ollama_runner=lambda cmd: None,
        restart_runner=lambda cmd: restarts.append(cmd),
    )
    assert second["noop"] is True
    assert second["chat_updated"] is False
    assert second["image_updated"] is False
    assert fake.downloads == downloads_after_first
    # HF_AUTO_RESTART is on, but tests never restart; unchanged run is still a no-op.
    assert second["restarted"] == []
    state = json.loads(sync_env["state_file"].read_text(encoding="utf-8"))
    assert state["chat"]["sha"] == "ccc333"
    assert state["image"]["sha"] == "ccc333"
    assert state["last_result"] == "noop"


def test_atomic_part_download_modelfile_and_env_update(sync_env):
    payload = b"GGUFDATA" + b"m" * 64
    digest = hashlib.sha256(payload).hexdigest()
    dest = sync_env["chat_dir"] / "model-Q4_K_M.gguf"

    def opener(url, headers):
        if "/api/models/" in url and "/tree/" not in url:
            body = {
                "sha": "ddd444",
                "siblings": [{"rfilename": "model-Q4_K_M.gguf", "size": len(payload), "lfs": {"sha256": digest, "size": len(payload)}}],
            }
            return json.dumps(body).encode(), {}
        if "/tree/" in url:
            body = [{"type": "file", "path": "model-Q4_K_M.gguf", "size": len(payload), "lfs": {"sha256": digest}}]
            return json.dumps(body).encode(), {}
        if "/resolve/" in url:
            return payload, {"ETag": f'"{digest}"'}
        raise AssertionError(url)

    client = sync.HfClient(token=None, opener=opener)
    # Force REST path even if huggingface_hub is installed.
    snap = client._snapshot_rest("wolf77771/ayvia-models")
    assert snap.sha == "ddd444"
    gguf = sync.pick_gguf(snap.files)
    assert gguf is not None
    client.download_file(
        snap.repo,
        gguf.path,
        dest,
        revision=snap.sha,
        expected_size=gguf.size,
        expected_sha256=gguf.sha256,
    )
    assert dest.is_file()
    assert dest.read_bytes() == payload
    assert not dest.with_name(dest.name + ".part").exists()

    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "ddd444",
                "files": [{"path": "model-Q4_K_M.gguf", "size": len(payload), "sha256": digest}],
                "blobs": {"model-Q4_K_M.gguf": payload},
            }
        }
    )
    created = []
    result = sync.run_sync(client=fake, ollama_runner=lambda cmd: created.append(cmd))
    assert result["ok"] is True
    modelfile = sync_env["chat_dir"] / "Modelfile"
    assert modelfile.is_file()
    text = modelfile.read_text(encoding="utf-8")
    assert text.startswith("FROM ")
    assert str((sync_env["chat_dir"] / "model-Q4_K_M.gguf").resolve()) in text
    env = sync_env["env_file"].read_text(encoding="utf-8")
    assert "AYVIA_MODEL=ayvia-hf-latest" in env
    assert "OLLAMA_MODEL=ayvia-hf-latest" in env
    assert "NSFW_MODEL=ayvia-hf-latest" in env
    assert "ALLOW_NSFW=1" in env
    assert created[0][0:2] == ["ollama", "create"]


def test_empty_download_is_rejected(tmp_path):
    dest = tmp_path / "empty.gguf"

    def opener(url, headers):
        return b"", {}

    client = sync.HfClient(token=None, opener=opener)
    with pytest.raises(RuntimeError, match="empty download"):
        client.download_file("repo/name", "empty.gguf", dest, revision="abc")
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


def test_sd_node_manifest_lora_trigger_and_status_fields(tmp_path, monkeypatch):
    sd = _load_sd_node()
    image_dir = tmp_path / "hf_models"
    image_dir.mkdir()
    lora = image_dir / "ayvia.safetensors"
    lora.write_bytes(b"lora")
    manifest = {
        "custom_model_path": None,
        "lora_path": str(lora),
        "lora_scale": 0.8,
        "lora_trigger": "ayviaface",
        "repo": "wolf77771/ayvia-models",
        "sha": "eee555",
    }
    (image_dir / "active_image_model.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("SD_HF_MODELS_DIR", str(image_dir))
    monkeypatch.delenv("SD_LORA_PATH", raising=False)
    monkeypatch.delenv("SD_LORA_TRIGGER", raising=False)
    monkeypatch.delenv("SD_CUSTOM_MODEL_PATH", raising=False)
    sel = sd.resolve_image_selection()
    assert sel["active_lora"] == str(lora)
    assert sel["lora_scale"] == 0.8
    assert sel["lora_trigger"] == "ayviaface"
    sd._ACTIVE.update(sel)
    photo, _neg, is_col = sd._build_prompt("portrait of a woman by a window")
    assert is_col is False
    assert photo.startswith("ayviaface, ")
    assert "raw DSLR photograph" in photo
    again = sd.apply_lora_trigger(photo, "ayviaface")
    assert again == photo
    status = sd.status_payload()
    for key in ("active_lora", "custom_model", "lora_scale", "lora_trigger", "hf_manifest"):
        assert key in status
    assert status["active_lora"] == str(lora)
    assert status["lora_trigger"] == "ayviaface"
    assert status["hf_manifest"]["sha"] == "eee555"


def test_sd_node_falls_back_to_realvis_on_load_error(monkeypatch):
    sd = _load_sd_node()
    calls = {"default": 0, "custom": 0, "lora": 0}

    def fake_default():
        calls["default"] += 1
        return object()

    def fake_custom(path):
        calls["custom"] += 1
        raise RuntimeError("corrupt checkpoint")

    def fake_lora(pipe, path, scale):
        calls["lora"] += 1
        raise RuntimeError("incompatible lora")

    monkeypatch.setattr(sd, "_RUNTIME_OK", True)
    monkeypatch.setattr(sd, "_load_sdxl_pipe", fake_default)
    monkeypatch.setattr(sd, "_load_custom_checkpoint", fake_custom)
    monkeypatch.setattr(sd, "_apply_lora", fake_lora)
    monkeypatch.setattr(sd, "_prepare_pipe", lambda p: p)
    monkeypatch.setattr(sd, "CACHE_DIR", Path("/tmp/ayvia-sd-cache-test"))

    class _Img2Img:
        @staticmethod
        def from_pipe(p):
            return p

    monkeypatch.setattr(sd, "StableDiffusionXLImg2ImgPipeline", _Img2Img)
    active = sd.load_runtime(
        {
            "custom_model": "/tmp/broken.safetensors",
            "active_lora": "/tmp/broken-lora.safetensors",
            "lora_scale": 0.8,
            "lora_trigger": "ayviaface",
            "hf_manifest": {"sha": "fff"},
        }
    )
    assert calls["custom"] == 1
    assert calls["default"] == 1
    assert active["model"] == "SG161222/RealVisXL_V4.0_Lightning"
    assert active["load_error"]
    assert "corrupt checkpoint" in active["load_error"]
    assert active["custom_model"] is None
    assert active["active_lora"] is None


def test_hf_sync_api_auth_and_background_run(iso_env, sync_env, monkeypatch):
    monkeypatch.setenv("AYVIA_ADMIN_KEY", "admin-secret")
    app = FastAPI()
    app.include_router(hf_sync_router)
    from auth_api import router as auth_router

    app.include_router(auth_router)
    client = TestClient(app)

    denied = client.get("/api/hf-sync/status")
    assert denied.status_code == 401
    denied_run = client.post("/api/hf-sync/run")
    assert denied_run.status_code == 401

    bad = client.get("/api/hf-sync/status", params={"key": "wrong"})
    assert bad.status_code == 401

    ok = client.get("/api/hf-sync/status", params={"key": "admin-secret"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["ok"] is True
    assert "state" in body
    assert body["chat_repo"] == "wolf77771/ayvia-models"

    user = register(client, "hf-sync@example.com")
    user_ok = client.get("/api/hf-sync/status", headers=user["headers"])
    assert user_ok.status_code == 200

    ran = {"n": 0}

    def fake_run(**kwargs):
        ran["n"] += 1
        return {"ok": True, "noop": True, "chat_updated": False, "image_updated": False}

    monkeypatch.setattr(sync, "run_sync", fake_run)
    started = client.post("/api/hf-sync/run", headers={"X-Ayvia-Admin-Key": "admin-secret"})
    assert started.status_code == 200
    payload = started.json()
    assert payload["ok"] is True
    assert payload.get("started") in (True, False)
    deadline = time.time() + 2
    while time.time() < deadline and ran["n"] == 0:
        time.sleep(0.05)
    assert ran["n"] == 1
    sync.wait_for_background(timeout=2)


def test_server_exposes_real_hf_sync_routes(iso_env, monkeypatch):
    monkeypatch.setenv("AYVIA_ADMIN_KEY", "admin-secret")
    import server

    with TestClient(server.app) as client:
        r = client.get("/api/hf-sync/status", params={"key": "admin-secret"})
        assert r.status_code == 200
        assert r.json()["ok"] is True
        root = client.get("/").json()
        assert "/api/hf-sync/status" in root["endpoints"]
        assert "/api/hf-sync/run" in root["endpoints"]


def test_sd15_vs_sdxl_lora_header_detection(tmp_path):
    sd15 = tmp_path / "adapter_model.safetensors"
    sdxl = tmp_path / "face_sdxl.safetensors"
    sd15.write_bytes(sd15_lora_bytes())
    sdxl.write_bytes(sdxl_lora_bytes())

    ok15, reason15 = sync.inspect_lora_sdxl_compat(
        sd15, remote_path="ayvia_sd15_lora/adapter_model.safetensors"
    )
    okxl, reasonxl = sync.inspect_lora_sdxl_compat(sdxl, remote_path="lora/face_sdxl.safetensors")
    assert ok15 is False
    assert "SD1.5" in reason15 or "768" in reason15
    assert okxl is True
    assert reasonxl == "sdxl"

    header = sync.read_safetensors_header(sd15)
    assert "base_model.model.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight" in header
    # Header-only read must not require the tensor payload to stay mapped as a full model.
    assert sd15.stat().st_size > 8


def test_sync_skips_sd15_lora_and_does_not_write_env(sync_env):
    blob = sd15_lora_bytes()
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "sd15sha",
                "files": [
                    {
                        "path": "ayvia_sd15_lora/adapter_model.safetensors",
                        "size": len(blob),
                    }
                ],
                "blobs": {"ayvia_sd15_lora/adapter_model.safetensors": blob},
            }
        }
    )
    result = sync.run_sync(client=fake, ollama_runner=lambda cmd: None)
    assert result["ok"] is True
    assert result["image_updated"] is False
    assert result["skipped_image"] is True
    assert "incompatible" in (result.get("image_reason") or "").lower() or "sd1.5" in (
        result.get("image_reason") or ""
    ).lower()
    env = sync_env["env_file"].read_text(encoding="utf-8")
    assert "SD_LORA_PATH=" not in env
    assert not (sync_env["image_dir"] / "active_image_model.json").exists()
    state = json.loads(sync_env["state_file"].read_text(encoding="utf-8"))
    assert state["image"]["sha"] == "sd15sha"
    assert state["image"]["lora_path"] is None


def test_sync_clears_previously_activated_sd15_lora(sync_env):
    blob = sd15_lora_bytes()
    image_dir = sync_env["image_dir"]
    lora_path = image_dir / "lora" / "adapter_model.safetensors"
    lora_path.parent.mkdir(parents=True)
    lora_path.write_bytes(blob)
    manifest = {
        "custom_model_path": None,
        "lora_path": str(lora_path),
        "lora_scale": 0.8,
        "lora_trigger": "",
        "repo": "wolf77771/ayvia-models",
        "sha": "f4b2c6e1bc375449de8badaa0c463219fcf0ac96",
        "lora_file": "ayvia_sd15_lora/adapter_model.safetensors",
    }
    (image_dir / "active_image_model.json").write_text(json.dumps(manifest), encoding="utf-8")
    env_file = sync_env["env_file"]
    env_file.write_text(env_file.read_text(encoding="utf-8") + f"SD_LORA_PATH={lora_path}\n", encoding="utf-8")
    sync.save_state(
        {
            "image": {
                "repo": "wolf77771/ayvia-models",
                "sha": "f4b2c6e1bc375449de8badaa0c463219fcf0ac96",
                "lora": "ayvia_sd15_lora/adapter_model.safetensors",
                "checkpoint": None,
                "diffusers": None,
                "lora_path": str(lora_path),
            }
        }
    )
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "f4b2c6e1bc375449de8badaa0c463219fcf0ac96",
                "files": [
                    {
                        "path": "ayvia_sd15_lora/adapter_model.safetensors",
                        "size": len(blob),
                    }
                ],
                "blobs": {"ayvia_sd15_lora/adapter_model.safetensors": blob},
            }
        }
    )
    result = sync.run_sync(client=fake, ollama_runner=lambda cmd: None)
    assert result["image_updated"] is True
    assert "cleared incompatible LoRA" in (result.get("image_reason") or "")
    cleared = json.loads((image_dir / "active_image_model.json").read_text(encoding="utf-8"))
    assert cleared["lora_path"] is None
    env = env_file.read_text(encoding="utf-8")
    assert "SD_LORA_PATH=\n" in env or env.rstrip().endswith("SD_LORA_PATH=")
    second = sync.run_sync(client=fake, ollama_runner=lambda cmd: None)
    assert second["noop"] is True
    assert second["image_reason"] == "unchanged sha"


def test_unchanged_sha_does_not_call_ollama_or_verify(sync_env):
    gguf = b"gguf-" + b"n" * 40
    lora = sdxl_lora_bytes()
    fake = FakeHf(
        {
            "wolf77771/ayvia-models": {
                "sha": "noopsha",
                "files": [
                    {"path": "model-Q4_K_M.gguf", "size": len(gguf)},
                    {"path": "lora/face.safetensors", "size": len(lora)},
                ],
                "blobs": {"model-Q4_K_M.gguf": gguf, "lora/face.safetensors": lora},
            }
        }
    )
    created = []
    verified = []
    first = sync.run_sync(
        client=fake,
        ollama_runner=lambda cmd: created.append(cmd),
        verify_runner=lambda name: verified.append(name),
    )
    assert first["chat_updated"] is True
    created.clear()
    verified.clear()
    second = sync.run_sync(
        client=fake,
        ollama_runner=lambda cmd: created.append(cmd),
        verify_runner=lambda name: verified.append(name),
    )
    assert second["noop"] is True
    assert created == []
    assert verified == []
    assert second["chat_reason"] == "unchanged sha"
    assert second["image_reason"] == "unchanged sha"
