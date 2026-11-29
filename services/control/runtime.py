"""Runtime supervisor: one active backend instance, applied config, restarts.

Tracks applied vs pending configuration (spec A6/A8). Restart is the only way
config changes reach a running llama.cpp; nothing restarts silently.

Three views of placement are kept apart on purpose:

- ``applied``      — what was *requested* (the RuntimeConfig),
- ``predicted``    — what the memory planner *predicted* (set by the caller),
- ``measured``     — what the backend *allocated*, read from its own load log.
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
        self.measured: dict[str, Any] | None = None
        self.predicted: dict[str, Any] | None = None
        self.planner_gap: dict[str, Any] | None = None   # predicted vs measured, once both exist
        self.load_s: float | None = None
        self.exit_logs: list[str] = []
        self.verified: bool = False
        self.model_loaded: bool | None = None   # None = engine does not report it
        self._lock = asyncio.Lock()
        self._owner: str | None = None     # exclusive job that holds the runtime

    def owned_by(self) -> str | None:
        return self._owner

    async def start(self, config: RuntimeConfig, artifact_id: str | None = None,
                    timeout_s: float = 600, adapter: BackendAdapter | None = None,
                    predicted: dict[str, Any] | None = None, owner: str | None = None) -> dict[str, Any]:
        async with self._lock:
            target = adapter or self.adapter
            if target is None:
                return {"ok": False, "problems": ["backend unavailable"]}
            old_state = self.state
            self.state = "starting"
            try:
                ok, problems = await target.validate_config(config)
            except Exception as exc:
                ok, problems = False, [str(exc)]
            if not ok:
                self.state = old_state
                return {"ok": False, "problems": problems}
            self.detail = None
            try:
                if self.adapter is not None and self.adapter is not target:
                    await self.adapter.stop()
                self.adapter = target
                self._owner = owner
                self.applied = self.artifact_id = self.started_at = None
                self.measured = self.predicted = self.planner_gap = self.load_s = None
                self.verified = False
                self.model_loaded = None
                self.port = free_port()
                t0 = time.time()
                await self.adapter.start(config, self.port)
                self.state = "loading"
                ready = await self.adapter.wait_ready(timeout_s)
                if not ready:
                    logs = await self.adapter.tail_logs(40) if hasattr(self.adapter, "tail_logs") else []
                    self.exit_logs = logs[-15:]
                    self.state = "error"
                    await self.adapter.stop()
                    self.detail = "backend failed to reach ready state; see logs"
                    return {"ok": False, "problems": [self.detail], "logs": logs}
                self.state = "ready"
                self.applied = config.__dict__.copy()
                self.artifact_id = artifact_id
                self.started_at = time.time()
                self.load_s = round(time.time() - t0, 2)
                self.predicted = predicted
                return {"ok": True, "port": self.port, "config": self.applied, "load_s": self.load_s}
            except Exception as e:
                self.state = "error"
                self.detail = str(e)[:400]
                log.exception("runtime start failed")
                try:
                    await self.adapter.stop()
                except Exception:
                    pass
                return {"ok": False, "problems": [self.detail]}
            except asyncio.CancelledError:
                # A cancelled start (the optimizer was cancelled mid-load) must still
                # take back the engine it just started: a bare except above never runs
                # for BaseException, and the server would keep its VRAM with nobody
                # owning it (found by the Phase 21 acceptance run).
                self.state = "error"
                self.detail = "start cancelled"
                try:
                    await self.adapter.stop()
                except Exception:               # noqa: BLE001 — best-effort cleanup
                    pass
                raise

    async def stop(self) -> dict[str, Any]:
        """Stop the backend and return once its process is really gone."""
        async with self._lock:
            self.state = "stopping"
            self.measured = self.predicted = self.planner_gap = None
            if self.adapter is not None:
                try:
                    await self.adapter.stop()
                except Exception as e:
                    log.warning("backend stop failed: %s", e)
            self.artifact_id = None
            self.state = "idle"
            self.applied = None
            self.port = None
            self.started_at = None
            self.load_s = None
            self.verified = False
            self.model_loaded = None
            self._owner = None
            return {"ok": True}

    def mark_verified(self) -> None:
        """The loaded configuration passed the correctness gate on this machine."""
        self.verified = True

    async def poll(self) -> bool:
        """Reconcile state with the real process. Returns True when something changed."""
        a = self.adapter
        if a is None:
            return False
        changed = False
        if self.state in ("ready", "loading") and not a.alive():
            logs = await a.tail_logs(15) if hasattr(a, "tail_logs") else []
            self.exit_logs = logs
            self.state = "error"
            self.detail = "backend process exited unexpectedly"
            self.measured = None
            log.error("backend exited unexpectedly; tail: %s", logs[-3:])
            changed = True
        elif self.state == "ready" and self.measured is None and self.started_at:
            placement = await a.measured_placement()
            if placement and placement.get("complete"):
                self.measured = placement
                changed = True
        if self.state == "ready":
            # Phase 23 — accurate loaded/unloaded status: an engine with native idle
            # unload (Strata) keeps its server up with the model unloaded. That is not
            # an error; the UI shows it as "unloaded — reloads on the next request".
            try:
                h = await a.health()
                loaded = h.get("loaded")
                if isinstance(loaded, bool) and loaded != self.model_loaded:
                    self.model_loaded = loaded
                    changed = True
            except Exception:  # noqa: BLE001 — health read failure is not a state change
                pass
        return changed

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "detail": self.detail,
            "port": self.port,
            "artifact_id": self.artifact_id,
            "applied_config": self.applied,
            "uptime_s": (time.time() - self.started_at) if self.started_at else None,
            "load_s": self.load_s,
            "predicted_placement": self.predicted,
            "measured_placement": self.measured,
            "planner_gap": self.planner_gap,
            "verified": self.verified,
            "model_loaded": self.model_loaded,
            "owned_by_job": self._owner,
            "exit_logs": self.exit_logs[-5:] if self.state == "error" else [],
        }
