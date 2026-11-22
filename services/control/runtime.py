"""Runtime supervisor: one active backend instance, applied config, restarts.

Tracks applied vs pending configuration (spec A6/A8). Restart is the only way
config changes reach a running llama.cpp; nothing restarts silently.
"""
from __future__ import annotations

import asyncio
import logging
import socket
import time
from typing import Any

from ..backends.base import BackendAdapter, RuntimeConfig

log = logging.getLogger("nis.runtime")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class RuntimeManager:
    def __init__(self, adapter: BackendAdapter):
        self.adapter = adapter
        self.state: str = "idle"           # idle|starting|loading|ready|stopping|error
        self.detail: str | None = None
        self.applied: dict[str, Any] | None = None
        self.port: int | None = None
        self.artifact_id: str | None = None
        self.started_at: float | None = None
        self._lock = asyncio.Lock()

    async def start(self, config: RuntimeConfig, artifact_id: str | None = None,
                    timeout_s: float = 600) -> dict[str, Any]:
        async with self._lock:
            self.state = "starting"
            self.detail = None
            try:
                ok, problems = await self.adapter.validate_config(config)
                if not ok:
                    self.state = "error"
                    self.detail = "; ".join(problems)
                    return {"ok": False, "problems": problems}
                self.port = free_port()
                await self.adapter.start(config, self.port)
                self.state = "loading"
                ready = await self.adapter.wait_ready(timeout_s)
                if not ready:
                    logs = await self.adapter.tail_logs(40) if hasattr(self.adapter, "tail_logs") else []
                    self.state = "error"
                    self.detail = "backend failed to reach ready state; see logs"
                    return {"ok": False, "problems": [self.detail], "logs": logs}
                self.state = "ready"
                self.applied = config.__dict__.copy()
                self.artifact_id = artifact_id
                self.started_at = time.time()
                return {"ok": True, "port": self.port, "config": self.applied}
            except Exception as e:
                self.state = "error"
                self.detail = str(e)[:400]
                log.exception("runtime start failed")
                return {"ok": False, "problems": [self.detail]}

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            self.state = "stopping"
            await self.adapter.stop()
            self.state = "idle"
            self.applied = None
            self.port = None
            self.started_at = None
            return {"ok": True}

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "detail": self.detail,
            "port": self.port,
            "artifact_id": self.artifact_id,
            "applied_config": self.applied,
            "uptime_s": (time.time() - self.started_at) if self.started_at else None,
        }
