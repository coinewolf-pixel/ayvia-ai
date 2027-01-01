from __future__ import annotations
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def test_studio_assets_are_versioned_and_not_cached(iso_env):
    import server

    html = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    assert 'href="app.css?v=20270101-2"' in html
    assert 'href="mobile.css?v=20270101-2"' in html
    assert 'src="app.js?v=20270101-2"' in html
    assert 'src="agent_widget.js?v=20270101-2"' in html
    assert "</script>" in html

    with TestClient(server.app) as client:
        page = client.get("/app.html")
        assert page.status_code == 200
        assert "no-store" in (page.headers.get("cache-control") or "").lower()
        assert "app.css?v=20270101-2" in page.text
        assert "app.js?v=20270101-2" in page.text
        assert "agent_widget.js?v=20270101-2" in page.text

        css = client.get("/app.css")
        assert css.status_code == 200
        cache = (css.headers.get("cache-control") or "").lower()
        assert "no-cache" in cache
        assert "must-revalidate" in cache
        assert "text/css" in (css.headers.get("content-type") or "")

        mobile = client.get("/mobile.css")
        assert mobile.status_code == 200
        mcache = (mobile.headers.get("cache-control") or "").lower()
        assert "no-cache" in mcache
        assert "must-revalidate" in mcache

        js = client.get("/app.js?v=20270101-2")
        assert js.status_code == 200
        jcache = (js.headers.get("cache-control") or "").lower()
        assert "no-cache" in jcache
        assert "must-revalidate" in jcache

        widget = client.get("/agent_widget.js?v=20270101-2")
        assert widget.status_code == 200
        wcache = (widget.headers.get("cache-control") or "").lower()
        assert "no-cache" in wcache
        assert "must-revalidate" in wcache
        assert "authHeaders" in widget.text
        assert "ayviaResetScreen" in widget.text
        assert "ayviaOpenScreenAgent" in widget.text
        assert "ayviaResetScreen" in (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        assert "ayviaOpenScreenAgent" in (ROOT / "web" / "app.js").read_text(encoding="utf-8")
