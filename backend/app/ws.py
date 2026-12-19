"""WebSocket connection manager with reconnect-safe full snapshots.

Messages sent by the server:
  snapshot            full board snapshot (on connect, after reset)
  score_published     {queue, counts, queue_version, item, cause}
  deterioration_alert {alert, queue_version}   (warning/critical re-score alerts only)
  override_recorded   {queue, counts, queue_version, item, override}
  mode_changed        {mode, queue_version}
  surge_update        {surge}
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import WebSocket

log = logging.getLogger("pulsequeue.ws")


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    @property
    def count(self) -> int:
        return len(self._connections)

    async def broadcast(self, message: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._connections)
        if not targets:
            return

        async def _send(ws: WebSocket):
            try:
                await ws.send_json(message)
                return None
            except Exception:
                return ws

        results = await asyncio.gather(*(_send(ws) for ws in targets), return_exceptions=True)
        for ws in results:
            if isinstance(ws, WebSocket):
                self.disconnect(ws)
