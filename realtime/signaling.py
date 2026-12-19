from __future__ import annotations
"""
Собственный WebRTC signaling (WebSocket) — без LiveKit облака.
Клиент шлёт offer/answer/ice; сервер отвечает через aiortc peer.
"""
import json
import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger("ayvia.signaling")
router = APIRouter(tags=["realtime"])

# room_id -> set of websockets
_ROOMS: dict[str, set[WebSocket]] = {}


@router.websocket("/ws/signal/{room_id}")
async def signal(ws: WebSocket, room_id: str):
    await ws.accept()
    room = _ROOMS.setdefault(room_id, set())
    room.add(ws)
    try:
        await ws.send_json({"type": "welcome", "room": room_id, "peers": len(room)})
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            # broadcast to others in room
            dead = []
            for peer in list(room):
                if peer is ws:
                    continue
                try:
                    await peer.send_text(raw)
                except Exception:
                    dead.append(peer)
            for d in dead:
                room.discard(d)
            # server-side AI voice peer (optional hook)
            if msg.get("type") == "ayvia_offer":
                try:
                    from realtime.peer import handle_offer

                    answer = await handle_offer(msg, room_id)
                    if answer:
                        await ws.send_json(answer)
                except Exception as e:
                    logger.exception("peer offer failed")
                    await ws.send_json({"type": "error", "detail": str(e)})
    except WebSocketDisconnect:
        pass
    finally:
        room.discard(ws)
        if not room:
            _ROOMS.pop(room_id, None)
