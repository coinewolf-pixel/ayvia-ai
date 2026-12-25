from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from tests.conftest import register


def _screen_bytes(payload: dict) -> bytes:
    raw = payload.get("image_b64") or ""
    return base64.b64decode(raw) if raw else b""


def test_agent_screen_requires_auth(iso_env):
    import server

    with TestClient(server.app) as client:
        assert client.get("/agent/screen").status_code == 401
        assert client.get("/agent/auto-status").status_code == 401
        assert client.post("/manual/open", json={"url": "https://example.com"}).status_code == 401
        assert client.post("/agent/auto-run", json={"goal": "открой example.com"}).status_code == 401
        assert client.post("/agent/auto-stop").status_code == 401


def test_two_users_have_isolated_ai_screens(iso_env):
    import manual_browser as mb
    import server

    with TestClient(server.app) as client:
        alice = register(client, "alice-screen@example.com", name="Alice")
        bob = register(client, "bob-screen@example.com", name="Bob")
        ha, hb = alice["headers"], bob["headers"]

        opened_a = client.post("/manual/open", headers=ha, json={"url": "https://alice.example/claude"})
        opened_b = client.post("/manual/open", headers=hb, json={"url": "https://bob.example/other"})
        assert opened_a.status_code == 200, opened_a.text
        assert opened_b.status_code == 200, opened_b.text
        assert opened_a.json().get("ok") is True
        assert opened_b.json().get("ok") is True

        typed_a = client.post("/manual/type", headers=ha, json={"text": "alice-secret", "enter": False})
        typed_b = client.post("/manual/type", headers=hb, json={"text": "bob-secret", "enter": False})
        assert typed_a.status_code == 200 and typed_b.status_code == 200

        click_a = client.post("/manual/click", headers=ha, json={"x": 12, "y": 34})
        assert click_a.status_code == 200

        screen_a = client.get("/agent/screen", headers=ha)
        screen_b = client.get("/agent/screen", headers=hb)
        assert screen_a.status_code == 200 and screen_b.status_code == 200
        da, db = screen_a.json(), screen_b.json()
        assert da.get("ok") is True and db.get("ok") is True
        assert da.get("user_id") == alice["user_id"]
        assert db.get("user_id") == bob["user_id"]
        bytes_a, bytes_b = _screen_bytes(da), _screen_bytes(db)
        assert bytes_a and bytes_b
        assert bytes_a != bytes_b
        assert mb.current_url(alice["user_id"]) == "https://alice.example/claude"
        assert mb.current_url(bob["user_id"]) == "https://bob.example/other"
        assert mb._stub_sessions[alice["user_id"]]["typed"] == "alice-secret"
        assert mb._stub_sessions[bob["user_id"]]["typed"] == "bob-secret"
        assert mb._stub_sessions[alice["user_id"]]["clicks"]
        assert mb._stub_sessions[bob["user_id"]]["clicks"] == []

        # Alice closing her screen must not wipe Bob
        closed = client.post("/manual/close", headers=ha)
        assert closed.status_code == 200
        still_b = client.get("/agent/screen", headers=hb).json()
        assert still_b.get("ok") is True
        assert mb.current_url(bob["user_id"]) == "https://bob.example/other"
        gone_a = client.get("/agent/screen", headers=ha).json()
        assert gone_a.get("ok") is False


def test_agent_status_and_stop_are_per_user(iso_env, monkeypatch):
    import autonomous_agent as aa
    import server

    import ai_backend
    monkeypatch.setattr(
        ai_backend,
        "chat",
        lambda *_a, **_k: '{"action":"done","thought":"ok","answer":"готово"}',
    )

    with TestClient(server.app) as client:
        alice = register(client, "alice-agent@example.com", name="Alice")
        bob = register(client, "bob-agent@example.com", name="Bob")
        ha, hb = alice["headers"], bob["headers"]

        started = client.post(
            "/agent/auto-run",
            headers=ha,
            json={"goal": "открой https://alice.example", "max_steps": 1},
        )
        assert started.status_code == 200, started.text
        assert started.json().get("ok") is True
        assert started.json().get("user_id") == alice["user_id"]

        # Bob must not see or stop Alice's run as his own session
        bob_status = client.get("/agent/auto-status", headers=hb).json()
        assert bob_status.get("user_id") == bob["user_id"]
        assert bob_status.get("goal") in ("", None)
        assert bob_status.get("running") is False

        stop_bob = client.post("/agent/auto-stop", headers=hb)
        assert stop_bob.status_code == 200

        alice_status = client.get("/agent/auto-status", headers=ha).json()
        assert alice_status.get("user_id") == alice["user_id"]
        # Alice can stop only her own agent
        stop_alice = client.post("/agent/auto-stop", headers=ha)
        assert stop_alice.status_code == 200


def test_idle_stub_sessions_are_reaped(iso_env, monkeypatch):
    import manual_browser as mb

    monkeypatch.setenv("AYVIA_BROWSER_IDLE_SEC", "30")
    mb.do_for_user("user-idle", "open", url="https://idle.example")
    assert "user-idle" in mb._stub_sessions
    mb._stub_sessions["user-idle"]["last_used"] = 0
    mb._stub_reap()
    assert "user-idle" not in mb._stub_sessions
