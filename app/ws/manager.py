"""WebSocket connection manager for live subtitle broadcasting."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import WebSocket

log = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    @property
    def count(self) -> int:
        return len(self._connections)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        """Send ``message`` as JSON to every connected client; drop broken sockets."""
        async with self._lock:
            targets = list(self._connections)
        if not targets:
            return
        text = json.dumps(message, ensure_ascii=False)
        dead: list[WebSocket] = []
        for websocket in targets:
            try:
                await websocket.send_text(text)
            except Exception as exc:  # noqa: BLE001 - one dead client must not block others
                log.debug("Dropping WebSocket client after send failure: %s", exc)
                dead.append(websocket)
        if dead:
            async with self._lock:
                for websocket in dead:
                    self._connections.discard(websocket)

    async def close_all(self) -> None:
        async with self._lock:
            targets = list(self._connections)
            self._connections.clear()
        for websocket in targets:
            try:
                await websocket.close()
            except Exception:  # noqa: BLE001
                pass
