from __future__ import annotations
import logging

logger = logging.getLogger("ayvia.audio_tx")


async def send_tts_to_peer(pc, text: str, voice: str = "irina") -> None:
    try:
        from ayvia_platform.tts_engine import synthesize
        out = synthesize(text, voice=voice)
        logger.info("TTS ok engine=%s len=%s", out.get("engine"), len(out.get("audio_b64") or ""))
    except Exception:
        logger.exception("TTS failed")
