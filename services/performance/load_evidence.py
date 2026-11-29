"""Measured model-load times per engine and artifact — the cold-start evidence.

Cold and warm are different user experiences and are recorded separately:

- **cold**: a load into an engine process that has not loaded this model before
  (first Run after NIS starts, or after the model was changed).
- **warm**: a load whose file pages are already in the operating-system file cache —
  a clean unload followed by another load, or an engine's native idle-unload reload.

The evidence is written from real loads (acceptance runs, the cold-start investigation)
and read by the engine recommendation. When it is missing, the recommendation says so
instead of inventing a prediction.
"""
from __future__ import annotations

import time
from typing import Any

_KEY = "load-times:{backend}:{sha12}"
_TTL_DAYS = 60


def _key(backend_id: str, artifact_sha: str | None) -> str | None:
    if not artifact_sha:
        return None
    return _KEY.format(backend=backend_id, sha12=str(artifact_sha)[:12])


def record(db: Any, backend_id: str, artifact_sha: str | None, *,
           cold_s: float | None = None, warm_s: float | None = None,
           source: str = "measured") -> dict[str, Any] | None:
    """Merge one real load measurement into the evidence record."""
    key = _key(backend_id, artifact_sha)
    if not key or not (cold_s or warm_s):
        return None
    rec = db.get_json(key) or {"backend_id": backend_id, "artifact_sha256": artifact_sha,
                               "source": source}
    if cold_s:
        prev = rec.get("cold_s")
        # keep the slowest observed cold load: a warm-cache load that was mistaken for
        # cold must not hide the slower first experience a user can hit
        rec["cold_s"] = round(max(float(cold_s), float(prev) if prev else 0.0) or cold_s, 1)
        rec["cold_measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if warm_s:
        prev = rec.get("warm_s")
        rec["warm_s"] = round(min(float(warm_s), float(prev)) if prev else float(warm_s), 1)
        rec["warm_measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["source"] = source
    rec["samples"] = int(rec.get("samples") or 0) + 1
    db.set_json(key, rec)
    return rec


def get(db: Any, backend_id: str, artifact_sha: str | None) -> dict[str, Any] | None:
    key = _key(backend_id, artifact_sha)
    if not key:
        return None
    rec = db.get_json(key)
    if not rec:
        return None
    out = dict(rec)
    out["uncertain"] = not (rec.get("cold_s") or rec.get("warm_s"))
    return out
