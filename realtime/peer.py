from __future__ import annotations
"""
Управление WebRTC peer (aiortc).
aiortc опционален: если не установлен — signaling работает, media-peer нет.
"""
import logging

logger = logging.getLogger("ayvia.peer")

try:
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from aiortc.contrib.media import MediaBlackhole, MediaRelay

    _HAS_AIORTC = True
except Exception:
    _HAS_AIORTC = False

_PCS: dict[str, object] = {}


def available() -> bool:
    return _HAS_AIORTC


async def handle_offer(msg: dict, room_id: str) -> dict | None:
    if not _HAS_AIORTC:
        return {
            "type": "error",
            "detail": "aiortc не установлен. pip install aiortc av",
        }
    sdp = msg.get("sdp")
    if not sdp:
        return None
    pc = RTCPeerConnection()
    _PCS[room_id] = pc

    @pc.on("track")
    async def on_track(track):
        logger.info("track %s", track.kind)
        if track.kind == "audio":
            try:
                from realtime.audio_receiver import on_audio_track

                await on_audio_track(track, room_id, pc)
            except Exception:
                logger.exception("audio_receiver")

    offer = RTCSessionDescription(sdp=sdp, type=msg.get("sdpType") or "offer")
    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return {
        "type": "ayvia_answer",
        "sdp": pc.localDescription.sdp,
        "sdpType": pc.localDescription.type,
    }
