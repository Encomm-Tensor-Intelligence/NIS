"""Background work registry.

Two classes of jobs, because they must not block each other:

- ``exclusive`` jobs own the inference runtime (benchmarks, optimizer runs,
  backend competitions, the official MoE tuner). While one is active the
  runtime cannot be started or stopped by anyone else, and chat is refused
  with a precise reason instead of silently racing a model load.
- ``background`` jobs never touch the runtime (folder scans, conversions,
  backend downloads). They run alongside a loaded model and an open chat.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

log = logging.getLogger("nis.jobs")


class JobRegistry:
    def __init__(self) -> None:
        self.exclusive: dict[str, dict[str, Any]] = {}
        self.background: dict[str, dict[str, Any]] = {}
        self.progress: dict[str, dict[str, Any]] = {}

    def start(self, exclusive: bool, job_id: str, kind: str, coro: Awaitable[Any],
              cancel: Callable[[], None] | None = None, progress: dict[str, Any] | None = None) -> asyncio.Task:
        bucket = self.exclusive if exclusive else self.background
        record: dict[str, Any] = {"kind": kind, "started": time.time(), "cancel": cancel, "error": None}
        record["task"] = asyncio.get_event_loop().create_task(self._guard(record, kind, job_id, coro))
        bucket[job_id] = record
        if progress is not None:
            progress.setdefault("kind", kind)
            self.progress[job_id] = progress
        return record["task"]

    @staticmethod
    async def _guard(record: dict[str, Any], kind: str, job_id: str, coro: Awaitable[Any]) -> Any:
        """Record why a job ended; a failed background task must never look like it is still running."""
        try:
            return await coro
        except asyncio.CancelledError:
            record["canceled"] = True
            raise
        except Exception as exc:  # re-raised: the owner decides how to surface it
            record["error"] = f"{type(exc).__name__}: {exc}"[:400]
            log.error("%s job '%s' failed: %s", kind, job_id, record["error"])
            raise

    def running(self, exclusive_only: bool = False) -> list[str]:
        ids = self.running_exclusive()
        return ids if exclusive_only else ids + self.running_background()

    def running_exclusive(self) -> list[str]:
        return [k for k, j in self.exclusive.items() if not j["task"].done()]

    def running_background(self) -> list[str]:
        return [k for k, j in self.background.items() if not j["task"].done()]

    def error_of(self, job_id: str) -> str | None:
        job = self.find(job_id)
        return job.get("error") if job else None

    def runtime_blocked_reason(self) -> str | None:
        for job_id, job in self.exclusive.items():
            if not job["task"].done():
                return f"{job['kind']} '{job_id}' is using the inference runtime"
        return None

    def find(self, job_id: str) -> dict[str, Any] | None:
        return self.exclusive.get(job_id) or self.background.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.find(job_id)
        if not job or job["task"].done():
            return False
        if job["cancel"]:
            job["cancel"]()
        else:
            job["task"].cancel()
        return True

    async def shutdown(self) -> None:
        """Cooperative stop at process exit: signal, wait briefly, then cancel."""
        for bucket in (self.exclusive, self.background):
            for job in bucket.values():
                if not job["task"].done():
                    if job["cancel"]:
                        job["cancel"]()
                    else:
                        job["task"].cancel()
        pending = [j["task"] for j in (*self.exclusive.values(), *self.background.values())
                   if not j["task"].done()]
        if pending:
            await asyncio.wait(pending, timeout=5)

    def prune(self) -> None:
        for bucket in (self.exclusive, self.background):
            for job_id, job in list(bucket.items()):
                if job["task"].done() and job["task"] is not None and not job.get("keep"):
                    bucket.pop(job_id, None)
