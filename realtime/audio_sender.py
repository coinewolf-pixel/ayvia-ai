from __future__ import annotations
"""Передача синтезированной речи в WebRTC peer."""
import logging

logger = logging.getLogger("ayvia.audio_tx")


async def send_tts_to_peer(pc, text: str, voice: str = "irina") -> None:
    """
    Синтез Piper → (в будущем) AudioStreamTrack в pc.
    Сейчас: синтез на диск/память для проверки TTS path.
    """
    try:
        from platform.tts_engine import synthesize

        out = synthesize(text, voice=voice)
        logger.info("TTS ok engine=%s bytes_b64=%s", out.get("engine"), len(out.get("audio_b64") or ""))
        # Полная отправка в WebRTC AudioStreamTrack — следующий инкремент (aiortc MediaPlayer)
    except Exception:
        logger.exception("TTS failed")
