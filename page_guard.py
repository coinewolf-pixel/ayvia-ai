from __future__ import annotations
"""Detect captcha / anti-bot interstitial pages so they are never shown to users."""

import re
from urllib.parse import urlparse

_CHALLENGE_URL = re.compile(
    r"("
    r"google\.[^/]+/sorry|"
    r"/sorry/index|"
    r"/cdn-cgi/challenge|"
    r"challenges\.cloudflare\.com|"
    r"captcha-delivery\.com|"
    r"geo\.captcha-delivery\.com|"
    r"hcaptcha\.com/captcha|"
    r"recaptcha/api2/anchor|"
    r"recaptcha/enterprise"
    r")",
    re.I,
)

_TITLE_MARKERS = (
    "unusual traffic",
    "just a moment",
    "attention required",
    "access denied",
    "verify you are human",
    "are you a robot",
    "captcha",
    "security check",
    "один момент",
    "проверка безопасности",
)

_BODY_MARKERS = (
    "unusual traffic from your computer network",
    "our systems have detected unusual traffic",
    "detected unusual traffic",
    "select all images",
    "select all squares with",
    "i'm not a robot",
    "verify you are human",
    "verify that you are human",
    "checking if the site connection is secure",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "cf-browser-verification",
    "cf-challenge-running",
    "challenge-platform",
    "attention required! | cloudflare",
    "please complete the security check",
    "why have i been blocked",
    "hcaptcha",
    "g-recaptcha",
    "recaptcha/api",
    "captcha-delivery",
    "подтвердите, что вы не робот",
    "необычный трафик",
    "системы google зафиксировали",
)

_STRONG_MARKERS = (
    "unusual traffic from your computer network",
    "our systems have detected unusual traffic",
    "detected unusual traffic",
    "cf-browser-verification",
    "cf-challenge-running",
    "challenge-platform",
    "checking if the site connection is secure",
    "checking your browser before accessing",
    "please complete the security check to access",
    "необычный трафик",
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def is_challenge_page(
    html_or_text: str = "",
    url: str = "",
    title: str = "",
) -> bool:
    """True when the fetched document is a captcha or anti-bot interstitial."""
    url_l = (url or "").strip().lower()
    if url_l and _CHALLENGE_URL.search(url_l):
        return True
    host = ""
    try:
        host = (urlparse(url_l).hostname or "").lower()
    except Exception:
        host = ""
    title_l = _norm(title)
    body_l = _norm(html_or_text)
    blob = f"{title_l} {body_l}"
    if any(m in blob for m in _STRONG_MARKERS):
        return True
    if title_l and any(m in title_l for m in _TITLE_MARKERS):
        # Title alone is enough for well-known interstitial titles.
        if any(m in title_l for m in ("unusual traffic", "just a moment", "attention required", "captcha", "verify you are human")):
            return True
    widget = any(m in blob for m in ("g-recaptcha", "hcaptcha", "h-captcha", "recaptcha", "captcha-delivery"))
    challenge_words = any(
        m in blob
        for m in (
            "unusual traffic",
            "not a robot",
            "are you a robot",
            "verify you are human",
            "security check",
            "complete the captcha",
            "select all images",
            "select all squares",
        )
    )
    if widget and challenge_words:
        return True
    # Short interstitial pages that are almost only a captcha widget.
    if widget and len(body_l) < 2500 and challenge_words:
        return True
    if host.endswith("google.com") and "/sorry" in url_l:
        return True
    if "cloudflare" in blob and any(m in blob for m in ("just a moment", "checking your browser", "cf-ray")):
        if len(body_l) < 8000:
            return True
    return False


def challenge_reason(html_or_text: str = "", url: str = "", title: str = "") -> str:
    if not is_challenge_page(html_or_text, url=url, title=title):
        return ""
    blob = _norm(f"{title} {html_or_text} {url}")
    if "cloudflare" in blob or "cf-challenge" in blob or "just a moment" in blob:
        return "cloudflare"
    if "hcaptcha" in blob:
        return "hcaptcha"
    if "recaptcha" in blob or "unusual traffic" in blob or "/sorry" in (url or "").lower():
        return "recaptcha"
    return "captcha"
