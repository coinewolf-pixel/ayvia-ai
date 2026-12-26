from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import intent
import router
from tests.conftest import register

ROOT = Path(__file__).resolve().parent.parent
SD_NODE = (ROOT / "image_node" / "sd_node.py").read_text(encoding="utf-8")


def _load_sd_node():
    spec = importlib.util.spec_from_file_location(
        "ayvia_sd_node_reliability", ROOT / "image_node" / "sd_node.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _clip_token_estimate(text: str) -> int:
    """Conservative CLIP budget: BOS/EOS plus punctuation-split pieces."""
    pieces = re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text or "")
    return len(pieces) + 2


def test_cpu_infer_threads_respect_explicit_env(monkeypatch):
    sd = _load_sd_node()
    monkeypatch.setattr(sd.os, "cpu_count", lambda: 12)
    monkeypatch.delenv("SD_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert sd._cpu_infer_threads() == 8

    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    assert sd._cpu_infer_threads() == 6

    monkeypatch.setenv("SD_NUM_THREADS", "4")
    assert sd._cpu_infer_threads() == 4

    monkeypatch.setenv("SD_NUM_THREADS", "99")
    assert sd._cpu_infer_threads() == 12


def test_negative_prompt_covers_mouth_teeth_pixelation_within_clip_budget():
    sd = _load_sd_node()
    neg = sd.NEG.lower()
    for term in (
        "three legs",
        "extra feet",
        "duplicate limbs",
        "malformed legs",
        "twisted legs",
        "deformed mouth",
        "bad teeth",
        "pixelated",
        "artifacts",
    ):
        assert term in neg
        assert neg.index(term) < neg.index("oil painting")
    words = sd.NEG.replace(",", " ").split()
    assert len(words) < 70
    assert _clip_token_estimate(sd.NEG) <= 77
    photo, built_neg, is_col = sd._build_prompt("portrait of a woman looking at the camera")
    assert is_col is False
    assert built_neg == sd.NEG
    assert "candid raw DSLR photograph" in photo
    assert "(832, 1216)" in SD_NODE
    assert "return 1216" in SD_NODE


def test_update_sh_syncs_deployed_sd_node():
    script = (ROOT / "update.sh").read_text(encoding="utf-8")
    assert "/home/n-ayvia/ayvia_image_node/sd_node.py" in script
    assert "image_node/sd_node.py" in script
    assert "cmp -s" in script
    assert ".bak." in script
    assert "ayvia-sd-node" in script
    assert "sync_sd_node" in script


def test_plain_chat_skips_ollama_classify(monkeypatch):
    calls = []

    def boom(*_a, **_k):
        calls.append(True)
        raise AssertionError("plain chat must not call the classify LLM")

    monkeypatch.setattr(router, "_oa", boom)
    router._classify_cache.clear()
    assert router.classify("привет, как дела?") == "chat"
    assert router.classify("What is 8k resolution in photography?") == "chat"
    assert router.classify("хочу красивую девушку можешь найти девушку") == "chat"
    assert calls == []
    assert router.classify("https://example.com/docs") == "browse"
    assert router.classify("сделай фото кота") == "image"
    assert router.classify("Найди свежие новости про искусственный интеллект") == "search"


def test_assistant_plain_chat_does_not_call_classify_llm(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def boom(*_a, **_k):
        raise AssertionError("classify LLM must not run for plain chat")

    monkeypatch.setattr(router, "_oa", boom)
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "Привет, я на связи.")
    router._classify_cache.clear()

    with TestClient(server.app) as client:
        user = register(client, "plain-chat@example.com", name="Plain")
        r = client.post(
            "/assistant",
            headers=user["headers"],
            json={
                "messages": [{"role": "user", "content": "привет, как дела?"}],
                "background": True,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["type"] == "chat"
        assert "связи" in body["answer"]


def test_stats_and_ledger_return_200_when_chain_is_down(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    def boom(*_a, **_k):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(server.httpx, "get", boom)

    with TestClient(server.app) as client:
        stats = client.get("/stats")
        ledger = client.get("/ledger")
        balance = client.get("/balance/worker-test-1")
        assert stats.status_code == 200, stats.text
        assert ledger.status_code == 200, ledger.text
        assert balance.status_code == 200, balance.text
        b = balance.json()
        assert b["chain_available"] is False
        assert b["credits"] is None
        s = stats.json()
        l = ledger.json()
        assert s["chain_available"] is False
        assert s["blocks"] is None
        assert s["participants"] is None
        assert s["total_credits"] is None
        assert s["leaderboard"] == []
        assert l["chain_available"] is False
        assert l["blocks"] == []
        assert l["balances"] == {}
        assert l["length"] is None
        js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        assert "chain_available === false" in js
        assert "data.total_credits == null" in js
        wallet = (ROOT / "web" / "wallet.html").read_text(encoding="utf-8")
        assert "b.credits==null" in wallet
        assert "b.credits??0" not in wallet


def test_hf_sync_status_hides_paths_from_non_admin(iso_env, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import hf_model_sync as sync
    import server

    monkeypatch.setenv("AYVIA_ADMIN_KEY", "admin-secret")
    state_file = tmp_path / "hf_sync_state.json"
    chat_dir = tmp_path / "secret_chat_models"
    image_dir = tmp_path / "secret_image_models"
    monkeypatch.setenv("HF_SYNC_STATE", str(state_file))
    monkeypatch.setenv("HF_SYNC_DIR", str(chat_dir))
    monkeypatch.setenv("SD_HF_MODELS_DIR", str(image_dir))
    sync.save_state(
        {
            "chat": {
                "repo": "wolf77771/ayvia-models",
                "sha": "abc",
                "local_path": str(chat_dir / "model.gguf"),
                "modelfile": str(chat_dir / "Modelfile"),
            },
            "image": {
                "repo": "wolf77771/ayvia-models",
                "lora_path": str(image_dir / "lora" / "face.safetensors"),
                "custom_model_path": str(image_dir / "checkpoints" / "full.safetensors"),
                "manifest": str(image_dir / "active_image_model.json"),
            },
        }
    )

    with TestClient(server.app) as client:
        denied = client.get("/api/hf-sync/status")
        assert denied.status_code == 401

        admin = client.get("/api/hf-sync/status", params={"key": "admin-secret"})
        assert admin.status_code == 200
        admin_body = admin.json()
        assert admin_body["chat_dir"] == str(chat_dir)
        assert admin_body["image_dir"] == str(image_dir)
        assert admin_body["state"]["chat"]["local_path"].endswith("model.gguf")

        user = register(client, "hf-user@example.com")
        user_status = client.get("/api/hf-sync/status", headers=user["headers"])
        assert user_status.status_code == 200
        body = user_status.json()
        blob = str(body)
        assert "chat_dir" not in body
        assert "image_dir" not in body
        assert str(chat_dir) not in blob
        assert str(image_dir) not in blob
        assert "/home/" not in blob
        assert body["ok"] is True
        assert body["chat_repo"] == "wolf77771/ayvia-models"
        assert "state" in body
        assert "local_path" not in (body.get("state") or {}).get("chat", {})
        assert "lora_path" not in (body.get("state") or {}).get("image", {})


def test_custom_bot_routes_screen_agent_commands(iso_env, monkeypatch):
    from fastapi.testclient import TestClient
    import ai_backend
    import autonomous_agent as aa
    import server

    monkeypatch.setattr(
        ai_backend,
        "chat",
        lambda *_a, **_k: '{"action":"done","thought":"ok","answer":"открыл сайт"}',
    )
    monkeypatch.setattr(server, "chat", lambda *_a, **_k: "обычный ответ бота")
    monkeypatch.setattr("bots_manager.chat_as_bot", lambda *_a, **_k: "обычный ответ бота")

    assert intent.wants_screen_agent("открой https://example.com и найди что интересного") is True
    assert intent.wants_screen_agent("привет как дела") is False
    assert intent.wants_screen_agent("хочу красивую девушку можешь найти девушку") is False

    with TestClient(server.app) as client:
        user = register(client, "bot-screen@example.com", name="Screen")
        headers = user["headers"]
        bot = client.post("/bots", headers=headers, json={"name": "Lina"}).json()["bot"]
        other = client.post("/bots", headers=headers, json={"name": "Nika"}).json()["bot"]
        sid = client.post(
            "/chats", headers=headers, json={"title": "Lina", "bot_id": bot["bot_id"]}
        ).json()["session"]["id"]

        chat_only = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "привет, как настроение?"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert chat_only.status_code == 200, chat_only.text
        assert chat_only.json().get("screen_agent") in (None, False)
        assert chat_only.json()["answer"] == "обычный ответ бота"

        started = client.post(
            "/assistant",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "открой https://example.com и скачай интересное"}],
                "session_id": sid,
                "chat_id": sid,
                "bot_id": bot["bot_id"],
                "background": True,
            },
        )
        assert started.status_code == 200, started.text
        body = started.json()
        assert body["type"] == "chat"
        assert body["screen_agent"] is True
        assert body["bot_id"] == bot["bot_id"]
        assert "Экран ИИ" in body["answer"]
        assert body["screen_started"]["ok"] is True
        assert body["screen_started"]["user_id"] == user["user_id"]

        status = client.get("/agent/auto-status", headers=headers).json()
        assert status["user_id"] == user["user_id"]
        assert "example.com" in (status.get("goal") or "")

        api_chat = client.post(
            f"/bots/{user['user_id']}/{other['bot_id']}/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "зайди на https://example.org и найди в браузере новости"}]},
        )
        assert api_chat.status_code == 200, api_chat.text
        api_body = api_chat.json()
        assert api_body["screen_agent"] is True
        assert api_body["bot_id"] == other["bot_id"]

        hist_lina = client.get(
            f"/bots/{user['user_id']}/{bot['bot_id']}/history", headers=headers
        ).json()["history"]
        hist_nika = client.get(
            f"/bots/{user['user_id']}/{other['bot_id']}/history", headers=headers
        ).json()["history"]
        assert any("example.com" in str(x.get("content")) for x in hist_lina)
        assert all("example.org" not in str(x.get("content")) for x in hist_lina)
        assert any("example.org" in str(x.get("content")) for x in hist_nika)

        aa.reset_for_tests()
