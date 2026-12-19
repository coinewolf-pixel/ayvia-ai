#!/usr/bin/env python3
"""Идемпотентно вставляет mount platform в server.py."""
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "server.py"
t = p.read_text(encoding="utf-8")
if "platform_hooks" in t:
    print("platform already mounted")
else:
    needle = "app.include_router(bots_router)"
    if needle not in t:
        print("bots_router not found — skip")
    else:
        insert = (
            "app.include_router(bots_router)\n"
            "from platform_hooks import mount as mount_platform  # noqa: E402\n"
            "mount_platform(app)\n"
        )
        t = t.replace(needle, insert, 1)
        p.write_text(t, encoding="utf-8")
        print("mounted platform_hooks")
