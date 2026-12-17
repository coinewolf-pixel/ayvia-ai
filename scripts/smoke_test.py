#!/usr/bin/env python3
from __future__ import annotations
"""Дымовой тест API без GPU. Запуск: python scripts/smoke_test.py"""
import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.getenv("AYVIA_SERVER", "http://127.0.0.1:8187").rstrip("/")


def post(path: str, body: dict, timeout: float = 90) -> tuple[int, dict | str]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except Exception as e:
        return 0, str(e)


def get(path: str, timeout: float = 10) -> tuple[int, dict | str]:
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
            raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, raw
    except Exception as e:
        return 0, str(e)


def main() -> int:
    print(f"smoke -> {BASE}")
    fails = 0

    code, body = get("/")
    print(f"GET / -> {code}")
    if code != 200:
        fails += 1

    code, body = get("/train/status")
    print(f"GET /train/status -> {code} {body if isinstance(body, dict) else body[:120]}")
    if code != 200:
        fails += 1

    code, body = post("/chat", {"messages": [{"role": "user", "content": "ответь одним словом: pong"}]})
    print(f"POST /chat -> {code}")
    if code == 200 and isinstance(body, dict) and body.get("answer"):
        print(f"  answer: {str(body.get('answer'))[:120]}")
    else:
        print(f"  body: {body}")
        fails += 1

    print(f"fails={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
