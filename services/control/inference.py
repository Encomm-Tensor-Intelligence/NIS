"""Live inference metrics with provenance.

Two independent sources, never blended:

- ``client``: boundaries observed by the control plane while relaying a
  stream (submit time, first and last content piece, piece counts). Available
  for every backend because it is measured at the proxy.
- ``backend``: the engine's own ``timings`` object when it exports one.
  Missing for a backend or a request means UNAVAILABLE, not zero.

One SSE piece is treated as one generated token, which is exact for servers
that stream token by token and an approximation for servers that batch pieces
(the label says so).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

CLIENT_PROVENANCE = "MEASURED(client-boundaries; 1 SSE piece counted as 1 token)"
BACKEND_PROVENANCE = "MEASURED(backend-timings)"
HISTORY = 200


class InferenceMonitor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.total_requests = 0
        self.failed_requests = 0
        #: wall-clock of the last request start/end — the residency policy's idle clock.
        self.last_activity_wall: float | None = None
        self.history: deque[dict[str, Any]] = deque(maxlen=HISTORY)
        self._live: dict[int, dict[str, Any]] = {}
        self._next_id = 0
        self.expert_cache_hit_rate: float | None = None  # no backend exports it; stays None

    # ---------------------------------------------------------------- live
    def begin(self, path: str, streaming: bool) -> int:
        with self._lock:
            self.last_activity_wall = time.time()
            self._next_id += 1
            rid = self._next_id
            self.active += 1
            self.total_requests += 1
            self._live[rid] = {"id": rid, "path": path, "streaming": streaming,
                               "t_submit": time.perf_counter(), "t_first": None, "t_last": None,
                               "pieces": 0, "prompt_pieces": 0}
        return rid

    def chunk(self, rid: int, content_pieces: int = 1) -> None:
        if not content_pieces:
            return
        with self._lock:
            tr = self._live.get(rid)
            if tr is None:
                return
            now = time.perf_counter()
            if tr["t_first"] is None:
                tr["t_first"] = now
            tr["t_last"] = now
            tr["pieces"] += content_pieces

    def end(self, rid: int, usage: dict | None = None, timings: dict | None = None,
            ok: bool = True, error: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            self.last_activity_wall = time.time()
            tr = self._live.pop(rid, None)
            self.active = max(0, self.active - 1)
            if tr is None:
                return None
            if not ok:
                self.failed_requests += 1
            now = time.perf_counter()
            t_first, t_last = tr["t_first"], tr["t_last"]
            decode_s = (t_last - t_first) if t_first and t_last and t_last > t_first else None
            prompt_n = (usage or {}).get("prompt_tokens")
            completion_n = (usage or {}).get("completion_tokens")
            if completion_n is None and timings and timings.get("predicted_n") is not None:
                completion_n = timings["predicted_n"]
            if prompt_n is None and timings and timings.get("prompt_n") is not None:
                prompt_n = timings["prompt_n"] + (timings.get("cache_n") or 0)
            row = {
                "id": rid, "path": tr["path"], "finished_at": time.time(), "ok": ok, "error": error,
                "ttft_ms": round((t_first - tr["t_submit"]) * 1000, 1) if t_first else None,
                "decode_tps": (round((tr["pieces"] - 1) / decode_s, 2)
                               if decode_s and tr["pieces"] > 1 else None),
                "pieces": tr["pieces"], "total_s": round(now - tr["t_submit"], 3),
                "prompt_tokens": prompt_n, "output_tokens": completion_n or (tr["pieces"] or None),
                "backend": ({
                    "prefill_tps": timings.get("prompt_per_second"),
                    "decode_tps": timings.get("predicted_per_second"),
                    "prompt_ms": timings.get("prompt_ms"), "cache_n": timings.get("cache_n"),
                    "predicted_n": timings.get("predicted_n"), "prompt_n": timings.get("prompt_n"),
                } if timings else None),
                "provenance": {"client": CLIENT_PROVENANCE, "backend": BACKEND_PROVENANCE if timings else None},
            }
            self.history.append(row)
            return row

    def annotate(self, rid: int, backend: dict[str, Any] | None) -> dict[str, Any] | None:
        """Attach the backend's own account of a request (from its log) to a finished record.

        Uses the same keys as ``end()``, so a consumer sees one shape whether the
        numbers arrived with the response or were read from the backend's log.
        """
        if not backend:
            return None
        with self._lock:
            for row in reversed(self.history):
                if row.get("id") == rid and row.get("path"):
                    row["backend"] = {
                        "prefill_tps": backend.get("prompt_per_second"),
                        "decode_tps": backend.get("predicted_per_second"),
                        "prompt_ms": backend.get("prompt_ms"), "cache_n": backend.get("cache_n"),
                        "predicted_n": backend.get("predicted_n"), "prompt_n": backend.get("prompt_n"),
                        "ttft_ms": backend.get("ttft_ms"), "total_ms": backend.get("total_ms"),
                    }
                    row["draft"] = backend.get("draft")
                    row["provenance"]["backend"] = backend.get("provenance")
                    if backend.get("predicted_n"):
                        row["output_tokens"] = backend["predicted_n"]
                    return row
            return None

    def record_trial(self, row: dict[str, Any]) -> None:
        """A benchmark trial completed (the runner talks to the backend directly)."""
        with self._lock:
            self.history.append({**row, "finished_at": time.time(), "source": "benchmark",
                                 "provenance": {"client": row.get("decode_provenance") or CLIENT_PROVENANCE,
                                                "backend": BACKEND_PROVENANCE if row.get("backend_timings") else None}})

    # ------------------------------------------------------------- views
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.perf_counter()
            live = []
            for tr in self._live.values():
                first, last = tr["t_first"], tr["t_last"]
                streaming_now = bool(first and tr["pieces"] > 1 and now - last < 3 and now > first)
                live.append({"id": tr["id"], "streaming": tr["streaming"],
                             "ttft_ms": round((first - tr["t_submit"]) * 1000, 1) if first else None,
                             "waiting_s": round(now - tr["t_submit"], 2) if first is None else None,
                             # Average since the first piece while pieces keep arriving; None once idle.
                             "decode_tps": round((tr["pieces"] - 1) / (now - first), 2) if streaming_now else None,
                             "pieces": tr["pieces"]})
            last = self.history[-1] if self.history else None
            totals = {"requests": self.total_requests, "failed": self.failed_requests,
                      "output_pieces": sum((r.get("pieces") or 0) for r in self.history)}
            return {"active_requests": self.active, "live": live, "last_request": last,
                    "totals": totals, "history": list(self.history)[-60:],
                    "expert_cache_hit_rate": self.expert_cache_hit_rate,
                    "expert_cache_hit_rate_provenance": "UNAVAILABLE(not exported by backend)"}

    def session_totals(self) -> dict[str, Any]:
        with self._lock:
            return {"requests": self.total_requests, "failed": self.failed_requests,
                    "history_len": len(self.history)}
