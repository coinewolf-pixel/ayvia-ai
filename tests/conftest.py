from __future__ import annotations
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def iso_env(tmp_path, monkeypatch):
    db = tmp_path / "ayvia_core.db"
    monkeypatch.setenv("AYVIA_CORE_DB", str(db))
    monkeypatch.setenv("AYVIA_PHOTO_MODELS_DIR", str(tmp_path / "photo_models"))
    monkeypatch.setenv("AYVIA_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("AYVIA_BOT_AVATARS_DIR", str(tmp_path / "bot_avatars"))
    monkeypatch.setenv("SD_NODE_URL", "http://127.0.0.1:7860")
    monkeypatch.setenv("AYVIA_BROWSER_STUB", "1")
    monkeypatch.setenv("AYVIA_AGENT_SCREEN_DIR", str(tmp_path / "agent_screens"))
    monkeypatch.setenv("AYVIA_AGENT_ACTIVITY_DIR", str(tmp_path / "agent_activity"))
    monkeypatch.setenv("AYVIA_BROWSER_IDLE_SEC", "30")
    import core_store as store
    store.configure(db)
    import bots_manager as bm
    bm._migrated = True
    import task_runner as tr
    tr.reset_for_tests()
    try:
        import manual_browser as mb
        mb.reset_for_tests()
    except Exception:
        pass
    try:
        import autonomous_agent as aa
        aa.reset_for_tests()
    except Exception:
        pass
    yield tmp_path
    tr.reset_for_tests()
    try:
        import manual_browser as mb
        mb.reset_for_tests()
    except Exception:
        pass
    store.close()


@pytest.fixture()
def api_client(iso_env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from auth_api import router as auth_router
    from bots_api import router as bots_router, api_router as bots_api_router
    from core_api import router as core_router

    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(bots_router)
    app.include_router(bots_api_router)
    app.include_router(core_router)
    with TestClient(app) as client:
        yield client


def register(client, email: str, password: str = "secret1", name: str = "") -> dict:
    r = client.post("/auth/register", json={"email": email, "password": password, "display_name": name or email})
    assert r.status_code == 200, r.text
    data = r.json()
    data["headers"] = {"Authorization": f"Bearer {data['token']}"}
    return data
