from __future__ import annotations
"""Подключение AYVIA Platform + realtime к FastAPI app (2–3 строки в server)."""

def mount(app) -> None:
    try:
        from ayvia_platform.api import router as platform_router
        app.include_router(platform_router)
    except Exception as e:
        print("[platform] skip:", e)
    try:
        from realtime.signaling import router as signal_router
        app.include_router(signal_router)
    except Exception as e:
        print("[realtime] skip:", e)
    # static voice UI
    try:
        from fastapi.staticfiles import StaticFiles
        from pathlib import Path
        fe = Path(__file__).parent / "frontend"
        if fe.is_dir():
            app.mount("/voice-ui", StaticFiles(directory=str(fe), html=True), name="voice-ui")
    except Exception as e:
        print("[frontend] skip:", e)
