from __future__ import annotations

import json
import time

import pytest

import page_guard
import websearch


SEARX_JSON = {
    "query": "ayvia",
    "results": [
        {"title": "Ayvia", "url": "https://example.com/ayvia", "content": "local assistant"},
        {"title": "Docs", "url": "https://example.com/docs", "content": "setup"},
    ],
}

DDG_HTML = """
<html><body>
<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fgame">Yerevan City</a>
<a class="result__snippet">download page</a>
</body></html>
"""

BING_HTML = """
<html><body>
<li class="b_algo"><h2><a href="https://example.net/bing-hit">Bing hit</a></h2></li>
</body></html>
"""

GOOGLE_SORRY = """
<html><head><title>https://www.google.com/search?q=test</title></head>
<body>
Our systems have detected unusual traffic from your computer network.
<div class="g-recaptcha" data-sitekey="x"></div>
Please select all images with hydrants.
</body></html>
"""

CLOUDFLARE = """
<html><head><title>Just a moment...</title></head>
<body>
<div id="cf-challenge-running">Checking if the site connection is secure</div>
Enable JavaScript and cookies to continue
cf-browser-verification
</body></html>
"""

RECAPTCHA_PAGE = """
<html><head><title>Verify you are human</title></head>
<body>
<div class="g-recaptcha"></div>
Please complete the captcha. I'm not a robot.
</body></html>
"""


class _Resp:
    def __init__(self, status=200, text="", payload=None, url="https://example.com"):
        self.status_code = status
        self.text = text
        self.content = (text or json.dumps(payload or {})).encode("utf-8")
        self.url = url
        self._payload = payload

    def json(self):
        if self._payload is not None:
            return self._payload
        return json.loads(self.text or "{}")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http {self.status_code}")


@pytest.fixture(autouse=True)
def _reset_search():
    websearch.reset_for_tests()
    yield
    websearch.reset_for_tests()


def test_searxng_json_parsing(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None, follow_redirects=None):
        assert "format" in (params or {})
        assert params["format"] == "json"
        return _Resp(200, payload=SEARX_JSON, url=str(url))

    monkeypatch.setattr(websearch.httpx, "get", fake_get)
    rows = websearch.search("ayvia", k=6)
    assert rows[0]["url"] == "https://example.com/ayvia"
    assert rows[0]["title"] == "Ayvia"
    assert rows[0]["snippet"] == "local assistant"


def test_ddg_fallback_when_searxng_down(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None, follow_redirects=None):
        raise RuntimeError("searxng down")

    def fake_post(url, data=None, headers=None, timeout=None, follow_redirects=None):
        if "html.duckduckgo.com" in str(url):
            return _Resp(200, text=DDG_HTML, url=str(url))
        raise RuntimeError("no lite")

    monkeypatch.setattr(websearch.httpx, "get", fake_get)
    monkeypatch.setattr(websearch.httpx, "post", fake_post)
    rows = websearch.search("yerevan city supermarket", k=4)
    assert rows
    assert rows[0]["url"] == "https://example.org/game"
    assert "Yerevan" in rows[0]["title"]


def test_parallel_timeout_returns_fast_source(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None, follow_redirects=None):
        u = str(url)
        if "8888" in u or "/search" in u and "bing.com" not in u and "brave.com" not in u:
            raise RuntimeError("searxng down")
        if "bing.com" in u:
            time.sleep(8)
            return _Resp(200, text=BING_HTML, url=u)
        if "brave.com" in u:
            time.sleep(8)
            return _Resp(200, text="", url=u)
        raise RuntimeError("nope")

    def fake_post(url, data=None, headers=None, timeout=None, follow_redirects=None):
        return _Resp(200, text=DDG_HTML, url=str(url))

    monkeypatch.setattr(websearch.httpx, "get", fake_get)
    monkeypatch.setattr(websearch.httpx, "post", fake_post)
    t0 = time.time()
    rows = websearch.search("fast fallback", k=4)
    elapsed = time.time() - t0
    assert rows
    assert rows[0]["url"] == "https://example.org/game"
    assert elapsed < 6.5


def test_google_sorry_page_is_captcha():
    assert page_guard.is_challenge_page(
        GOOGLE_SORRY,
        url="https://www.google.com/sorry/index?continue=https://www.google.com/search%3Fq%3Dx",
        title="https://www.google.com/search?q=test",
    )


def test_cloudflare_challenge_is_captcha():
    assert page_guard.is_challenge_page(
        CLOUDFLARE,
        url="https://blocked.example/",
        title="Just a moment...",
    )
    assert page_guard.challenge_reason(CLOUDFLARE, title="Just a moment...") == "cloudflare"


def test_recaptcha_page_is_captcha():
    assert page_guard.is_challenge_page(
        RECAPTCHA_PAGE,
        url="https://example.com/login",
        title="Verify you are human",
    )


def test_normal_page_is_not_captcha():
    html = "<html><title>Yerevan City supermarket</title><body>Fresh bread and milk. Open 24h.</body></html>"
    assert page_guard.is_challenge_page(html, url="https://yerevan-city.example/", title="Yerevan City supermarket") is False


def test_health_reports_searxng(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None, follow_redirects=None):
        if "8888" in str(url) or str(url).endswith("/search"):
            return _Resp(200, payload={"results": []}, url=str(url))
        raise RuntimeError("unexpected")

    monkeypatch.setattr(websearch.httpx, "get", fake_get)
    out = websearch.search_available()
    assert out["ok"] is True
    assert out["engine"] == "searxng"


def test_health_reports_fallback(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None, follow_redirects=None):
        raise RuntimeError("searxng down")

    def fake_post(url, data=None, headers=None, timeout=None, follow_redirects=None):
        return _Resp(200, text=DDG_HTML, url=str(url))

    monkeypatch.setattr(websearch.httpx, "get", fake_get)
    monkeypatch.setattr(websearch.httpx, "post", fake_post)
    out = websearch.search_available()
    assert out["ok"] is True
    assert out["engine"] == "fallback"
    assert out["searxng"] is False


def test_health_reports_all_down(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("down")

    monkeypatch.setattr(websearch.httpx, "get", boom)
    monkeypatch.setattr(websearch.httpx, "post", boom)
    out = websearch.search_available()
    assert out["ok"] is False
    assert "не ответили" in (out.get("error") or "")


def test_browse_search_query_uses_backend_not_google(monkeypatch):
    import live_browser

    monkeypatch.setattr(
        live_browser,
        "search_result_urls",
        lambda q, k=6: ["https://example.org/download-game"],
    )
    urls, extra = live_browser.resolve_browse_urls(
        "скачать игру Yerevansity supermarkt vs Strix codi"
    )
    assert urls == ["https://example.org/download-game"]
    assert "google.com/search" not in urls[0]
    target, _ = live_browser._resolve_target("найди ссылку для скачивания")
    assert target == "https://example.org/download-game"


def test_google_search_url_is_rewritten_through_backend(monkeypatch):
    import live_browser

    monkeypatch.setattr(
        live_browser,
        "search_result_urls",
        lambda q, k=6: ["https://example.org/from-query"],
    )
    urls, extra = live_browser.resolve_browse_urls(
        "https://www.google.com/search?hl=ru&q=strix+codi"
    )
    assert urls == ["https://example.org/from-query"]
    assert extra == "strix codi"
