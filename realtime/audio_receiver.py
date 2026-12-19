from __future__ import annotations
import asyncio
import logging

logger = logging.getLogger("ayvia.audio_rx")


async def on_audio_track(track, room_id: str, pc) -> None:
    logger.info("audio track started room=%s", room_id)
    await asyncio.sleep(0.5)
    try:
        from realtime.audio_sender import send_tts_to_peer
        await send_tts_to_peer(pc, "Слушаю вас. Голосовой канал AYVIA активен.")
    except Exception:
        logger.exception("send_tts")
