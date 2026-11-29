"""Backend competition orchestrator (Phase C).

For every backend that supports the selected model: feasibility check → safe
load → warm-up → standardized UNCACHED prefill → decode after context → TTFT →
peak VRAM/RAM → correctness validation → repeats with variation. Contexts are
expanded only after verified feasibility (4K→32K; 64K+ requires a proven fit).
Different quantizations are compared honestly: the artifact filename/quant is
carried on every row, and rows are only comparable within the same artifact.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import logging
import time
import uuid
from typing import Any, Callable

from ..backends.base import RuntimeConfig

log = logging.getLogger("nis.competition")

SAFE_CONTEXTS = [4096, 8192, 16384, 32768]
EXTENDED_CONTEXTS = [65536, 131072, 262144]


def _stamp(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(max(epoch, 0)))


def _peaks(telemetry: Any, t0: float) -> dict[str, Any]:
    """Device-wide VRAM and backend-process memory over one load's lifetime (sampled)."""
    if telemetry is None:
        return {}
    window = telemetry.window(t0, time.time(), names=["gpu_vram_used_mib", "gpu_vram_free_mib", "backend_ram_mib",
                                                      "backend_commit_mib", "ram_available_mib"])
    get = lambda name, key: (window.get(name) or {}).get(key)  # noqa: E731
    return {"peak_vram_mib": get("gpu_vram_used_mib", "peak"), "min_free_vram_mib": get("gpu_vram_free_mib", "min"),
            "peak_ram_mib": get("backend_ram_mib", "peak"), "peak_commit_mib": get("backend_commit_mib", "peak"),
            "min_free_ram_mib": get("ram_available_mib", "min"),
            "memory_provenance": "MEASURED(telemetry samples; device-wide VRAM includes the desktop)"}


class CompetitionRunner:
    def __init__(self, adapters: dict[str, Any], runtime: Any, runner: Any, db,
                 telemetry: Any, hardware: dict[str, Any] | None,
                 vram_free_mib: int | None = None, ram_available_mib: int | None = None):
        self.adapters = adapters            # backend_id -> adapter instance
        self.runtime = runtime
        self.runner = runner
        self.db = db
        self.telemetry = telemetry
        self.hardware = hardware or {}
        # Free memory when the run started. A scan can be hours old; a model that is
        # loaded right now is not in it.
        self.vram_free_mib = vram_free_mib
        self.ram_available_mib = ram_available_mib
        self.cancel = False

    def _plan(self, art: dict[str, Any], cfg: dict[str, Any], backend_id: str,
               ram_avail: int | None) -> dict[str, Any] | None:
        """Planner verdict for one backend × configuration (GGUF and .ninfer artifacts)."""
        from ..models.gguf import read_metadata_shards
        from ..models.ninfer import read_ninfer_manifest
        from .memory_plan import memory_plan, ninfer_memory_plan
        from pathlib import Path
        gpu = (self.hardware.get("gpus") or [{}])[0]
        total = gpu.get("vram_total_mib")
        free = self.vram_free_mib if self.vram_free_mib is not None else gpu.get("vram_free_mib")
        path = str(art["local_path"])
        if art.get("artifact_kind") == "ninfer" or path.lower().endswith(".ninfer"):
            manifest = read_ninfer_manifest(path)
            measured = None
            if self.db is not None and hasattr(self.db, "get_json"):
                measured = self.db.get_json(f"measured_placement:ninfer:{art.get('id')}")
            return ninfer_memory_plan(Path(path).stat().st_size, cfg, total, free, ram_avail,
                                      manifest=manifest, measured=measured)
        return memory_plan(read_metadata_shards(path), cfg, total, free, ram_avail)

    def _record(self, art: dict[str, Any], adapter: Any, backend_id: str, cfg_base: dict[str, Any],
                row: dict[str, Any], peaks: dict[str, Any], load_s: float) -> None:
        """Store a valid competition row as benchmark evidence (never overwrites anything)."""
        if self.db is None or not hasattr(self.db, "exec"):
            return
        try:
            from .evidence import evidence_identity
            fp = evidence_identity(art, adapter) or "unavailable"
            self.db.exec(
                """INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,
                   prefill_tps,decode_tps,ttft_ms,e2e_tps,prompt_tokens,output_tokens,peak_vram_mib,peak_ram_mib,
                   repeats,p10_decode,p90_decode,p10_prefill,p90_prefill,quality_ok,started_at,finished_at,provenance,source,load_s)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex[:12], art["id"], backend_id,
                 getattr(getattr(adapter, "manifest", None), "build", None),
                 json.dumps(cfg_base), json.dumps(row), fp,
                 row.get("prefill_tps"), row.get("decode_tps"), row.get("ttft_ms"), row.get("e2e_tps"),
                 row.get("prompt_tokens"), row.get("output_tokens"), peaks.get("peak_vram_mib"), peaks.get("peak_ram_mib"),
                 row.get("repeats_ok"), row.get("p10_decode"), row.get("p90_decode"),
                 row.get("p10_prefill"), row.get("p90_prefill"), 1,
                 _stamp(time.time() - (row.get("wall_s") or 0)), _stamp(time.time()),
                 row.get("provenance") or "client-boundaries", "competition", load_s))
        except Exception as exc:  # evidence storage must never abort a running comparison
            log.warning("could not record competition evidence: %s", exc)

    def memory_feasible(self, backend_id: str, plan: dict[str, Any] | None,
                        ctx: int) -> tuple[bool, str]:
        """Planner gate for one trial.

        A placement the planner says does not fit is skipped rather than loaded: an
        over-subscribed GPU on Windows pages instead of failing and then crawls, which
        would produce a slow number that says nothing about the backend. "Fits with
        risk" (short host RAM) is still measured, because it does run.
        """
        if plan is None:
            return (ctx <= 32768, "no plan for requested capacity")
        fits = plan.get("feasibility")
        if ctx > 32768 and fits != "FITS_PREDICTED":
            return False, f"extended context {ctx} requires a proven fit (planner: {fits})"
        if fits == "NEEDS_MORE_MEMORY":
            return False, "planner says NEEDS_MORE_MEMORY at ctx=%d: %s" % (
                ctx, (plan.get("warnings") or ["does not fit"])[0][:120])
        if fits == "FITS_WITH_RISK":
            return True, "fits the GPU; host memory is short (measured anyway)"
        return True, "ok"

    async def run(self, artifact: dict[str, Any], backends: list[str], contexts: list[int],
                  workloads: list[dict[str, int]], repeats: int,
                  per_backend_config: dict[str, dict[str, Any]] | None,
                  progress_cb: Callable | None = None,
                  artifacts_by_backend: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """Run standardized trials per backend. Cross-format models pass
        artifacts_by_backend (backend_id -> artifact row) because backends execute
        different artifact formats/quantizations — every row carries the exact
        artifact + quant so comparisons stay honest."""
        per_backend_config = per_backend_config or {}
        artifacts_by_backend = artifacts_by_backend or {}
        comp_id = uuid.uuid4().hex[:12]
        rows: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        total_units = len(backends) * len(contexts)
        done = 0

        def emit(e: dict) -> None:
            e["ts"] = time.time()
            events.append(e)
            if progress_cb:
                progress_cb(e)

        emit({"stage": "start", "artifact": artifact["file_name"], "backends": backends,
              "contexts": contexts})
        for backend_id in backends:
            if self.cancel:
                break
            art_b = artifacts_by_backend.get(backend_id, artifact)
            adapter = self.adapters.get(backend_id)
            if adapter is None:
                rows.append({"backend_id": backend_id, "error": "adapter unavailable",
                             "artifact": art_b["file_name"]})
                continue
            # compatibility gate (spec: honest status per artifact × backend)
            insp = await adapter.inspect_model(art_b["local_path"])
            if not insp.supported:
                rows.append({"backend_id": backend_id, "compat_status": insp.status.value,
                             "error": f"incompatible: {insp.reason}",
                             "artifact": art_b["file_name"]})
                emit({"stage": "skipped", "backend": backend_id, "reason": insp.reason})
                continue
            for ctx in contexts:
                if self.cancel:
                    break
                done += 1
                cfg_base = dict(per_backend_config.get(backend_id, {}))
                cfg_base.update({"context_tokens": ctx})
                # memory feasibility gate, on the memory that is free right now
                plan = None
                try:
                    ram_avail = self.ram_available_mib
                    if ram_avail is None:
                        import psutil as _ps
                        ram_avail = int(_ps.virtual_memory().available / 1048576)
                    plan = await asyncio.to_thread(self._plan, art_b, cfg_base, backend_id, ram_avail)
                except Exception as e:
                    emit({"stage": "plan_skipped", "backend": backend_id, "ctx": ctx,
                          "reason": f"{type(e).__name__}: {e}"[:160]})
                ok, why = self.memory_feasible(backend_id, plan, ctx)
                if not ok:
                    rows.append({"backend_id": backend_id, "ctx": ctx,
                                 "artifact": art_b["file_name"], "error": f"not feasible: {why}",
                                 "planner_warnings": (plan or {}).get("warnings")})
                    emit({"stage": "skipped", "backend": backend_id, "ctx": ctx, "reason": why})
                    continue
                emit({"stage": "trial", "backend": backend_id, "ctx": ctx, "done": done,
                      "total": total_units})
                t0 = time.time()
                try:
                    cfg = RuntimeConfig(model_path=art_b["local_path"], **cfg_base)
                    # RuntimeManager switches adapters while holding its lifecycle lock.
                    start = await self.runtime.start(cfg, artifact_id=art_b["id"], timeout_s=480, adapter=adapter,
                                                    predicted=plan)
                    if not start.get("ok"):
                        raise RuntimeError(f"start failed: {start.get('problems')}")
                    port = self.runtime.port
                    load_s = start.get("load_s") or round(time.time() - t0, 2)
                    health = await adapter.health()
                    self.telemetry.set_backend_pid(health.get("pid"))
                    if getattr(self.runner, "telemetry", None) is self.telemetry and callable(getattr(adapter, "auth_headers", None)):
                        self.runner.auth_headers = adapter.auth_headers()
                        self.runner.cache_prompt_default = False if backend_id == "llama.cpp" else None
                    results = await self.runner.run_suite(port, workloads, repeats=repeats)
                    self.runner.auth_headers, self.runner.cache_prompt_default = {}, None
                    peaks = _peaks(self.telemetry, t0)
                    for r in results:
                        r["backend_id"] = backend_id
                        r["ctx"] = ctx
                        r["artifact"] = art_b["file_name"]
                        r["artifact_sha256"] = art_b.get("sha256")
                        r["backend_version"] = str(getattr(adapter.manifest, "executable_version", None))
                        r["backend_sha256"] = adapter.manifest.executable_sha256
                        r["quant"] = art_b.get("quant")
                        r["load_to_ready_s"] = load_s
                        r["config"] = cfg_base
                        r["wall_s"] = round(time.time() - t0, 1)
                        r.update(peaks)
                        measured = getattr(self.runtime, "measured", None)
                        if measured:
                            r["measured_placement"] = measured
                        rows.append(r)
                        if r.get("quality_ok") and r.get("decode_tps"):
                            # A valid measurement is evidence the estimator can reuse later.
                            await asyncio.to_thread(self._record, art_b, adapter, backend_id, cfg_base, r, peaks, load_s)
                except Exception as e:
                    err = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                    rows.append({"backend_id": backend_id, "ctx": ctx,
                                 "artifact": art_b["file_name"], "error": err[:300],
                                 "backend_errors": (getattr(self.runtime, "measured", None) or {}).get("errors")})
                    emit({"stage": "error", "backend": backend_id, "ctx": ctx,
                          "error": err[:200]})
                finally:
                    self.runner.auth_headers, self.runner.cache_prompt_default = {}, None
                    await self.runtime.stop()

        # verdict per backend (aggregate over contexts) — honest: quality-gated AND
        # must contain an actual measured decode number (empty rows never count)
        verdicts: dict[str, Any] = {}
        for backend_id in backends:
            brows = [r for r in rows if r.get("backend_id") == backend_id and not r.get("error")
                     and r.get("quality_ok") is True and r.get("decode_tps") is not None]
            if not brows:
                verdicts[backend_id] = {"status": "no-valid-runs",
                                        "reason": "all trials failed or failed sanity checks"}
                continue
            dec = [r["decode_tps"] for r in brows if r.get("decode_tps")]
            pre = [r["prefill_tps"] for r in brows if r.get("prefill_tps")]
            ttf = [r["ttft_ms"] for r in brows if r.get("ttft_ms") is not None]
            verdicts[backend_id] = {
                "status": "valid",
                "decode_tps_median": statistics.median(dec) if dec else None,
                "prefill_tps_median": statistics.median(pre) if pre else None,
                "ttft_ms_median": statistics.median(ttf) if ttf else None,
                "contexts_valid": sorted({r["ctx"] for r in brows}),
                "repeats": sum(r["repeats_ok"] for r in brows),
            }
        return {"competition_id": comp_id, "rows": rows, "verdicts": verdicts,
                "events": events, "canceled": self.cancel}
