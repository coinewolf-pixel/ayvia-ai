from __future__ import annotations
"""Приём аудио с WebRTC → STT → Brain → TTS → audio_sender."""
import asyncio
import logging

logger = logging.getLogger("ayvia.audio_rx")


async def on_audio_track(track, room_id: str, pc) -> None:
    """
    Упрощённый цикл: копит короткий фрагмент, STT, ответ голосом.
    Полный realtime streaming — этап 4 (буферизация кадров aiortc).
    """
    try:
        from realtime.audio_sender import send_tts_to_peer
    except Exception:
        send_tts_to_peer = None

    # Заглушка production-ready каркаса: реальная нарезка PCM из MediaStreamTrack
    # требует AudioFrame pipeline (этап 4). Пока логируем и шлём тестовый TTS.
    logger.info("audio track started room=%s", room_id)
    await asyncio.sleep(0.5)
    if send_tts_to_peer:
        try:
            await send_tts_to_peer(pc, "Слушаю вас. Голосовой канал AYVIA активен.")
        except Exception:
            logger.exception("send_tts")
