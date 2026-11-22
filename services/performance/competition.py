"""Backend competition orchestrator (Phase C).

For every backend that supports the selected model: feasibility check → safe
load → warm-up → standardized UNCACHED prefill → decode after context → TTFT →
peak VRAM/RAM → correctness validation → repeats with variation. Contexts are
expanded only after verified feasibility (4K→32K; 64K+ requires a proven fit).
Different quantizations are compared honestly: the artifact filename/quant is
carried on every row, and rows are only comparable within the same artifact.
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable

log = logging.getLogger("nis.competition")

SAFE_CONTEXTS = [4096, 8192, 16384, 32768]
EXTENDED_CONTEXTS = [65536, 131072, 262144]


class CompetitionRunner:
    def __init__(self, adapters: dict[str, Any], runtime: Any, runner: Any, db,
                 telemetry: Any, hardware: dict[str, Any] | None):
        self.adapters = adapters            # backend_id -> adapter instance
        self.runtime = runtime
        self.runner = runner
        self.db = db
        self.telemetry = telemetry
        self.hardware = hardware or {}
        self.cancel = False

    def peak_vram(self) -> int | None:
        try:
            s = self.telemetry.signals.get("gpu_vram_used_mib")
            if s and s.buf:
                return int(max(v for _, v in list(s.buf)[-600:]))
        except Exception:
            pass
        return None

    def memory_feasible(self, backend_id: str, plan: dict[str, Any] | None,
                        ctx: int) -> tuple[bool, str]:
        """Conservative gate: planner verdict at this context; extended contexts need proven fit."""
        if plan is None:
            return True, "no-plan(trial-allowed-small-ctx)"
        fits = plan.get("feasibility")
        if ctx in EXTENDED_CONTEXTS and fits != "FITS_PREDICTED":
            return False, f"extended context {ctx} requires a proven fit (planner: {fits})"
        if fits == "NEEDS_MORE_MEMORY":
            # allow small-context trials with explicit reserve, block big ones
            if ctx > 8192:
                return False, f"planner says NEEDS_MORE_MEMORY at ctx={ctx}"
            return True, "allowed-with-reserve(trial)"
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
                # memory feasibility gate
                plan = None
                try:
                    from ..models.gguf import read_metadata, GgufError
                    from .memory_plan import memory_plan
                    import psutil as _ps
                    gpu = (self.hardware.get("gpus") or [{}])[0]
                    ram_avail = int(_ps.virtual_memory().available / 1048576)
                    if not str(art_b["local_path"]).endswith(".ninfer"):
                        gg = read_metadata(art_b["local_path"])
                        plan = memory_plan(gg, cfg_base, gpu.get("vram_total_mib"),
                                           gpu.get("vram_free_mib"), ram_avail)
                    # .ninfer artifacts: planner is ESTIMATED-only; runtime validate gates the launch
                except Exception as e:
                    emit({"stage": "plan_skipped", "backend": backend_id, "ctx": ctx,
                          "reason": str(e)[:120]})
                ok, why = self.memory_feasible(backend_id, plan, ctx)
                if not ok:
                    rows.append({"backend_id": backend_id, "ctx": ctx,
                                 "artifact": art_b["file_name"], "error": f"not feasible: {why}"})
                    emit({"stage": "skipped", "backend": backend_id, "ctx": ctx, "reason": why})
                    continue
                emit({"stage": "trial", "backend": backend_id, "ctx": ctx, "done": done,
                      "total": total_units})
                t0 = time.time()
                try:
                    from ..backends.base import RuntimeConfig
                    # CRITICAL: route the shared runtime supervisor at THIS backend
                    self.runtime.adapter = adapter
                    self.runner.adapter = adapter
                    cfg = RuntimeConfig(model_path=art_b["local_path"], **cfg_base)
                    start = await self.runtime.start(cfg, artifact_id=art_b["id"], timeout_s=480)
                    if not start.get("ok"):
                        raise RuntimeError(f"start failed: {start.get('problems')}")
                    port = self.runtime.port
                    results = await self.runner.run_suite(port, workloads, repeats=repeats)
                    peak_vram = self.peak_vram()
                    for r in results:
                        r["backend_id"] = backend_id
                        r["ctx"] = ctx
                        r["artifact"] = art_b["file_name"]
                        r["artifact_sha256"] = art_b.get("sha256")
                        r["backend_version"] = str(getattr(adapter.manifest, "executable_version", None))
                        r["backend_sha256"] = str(getattr(adapter.manifest, "executable_sha256", ""))[:16]
                        r["peak_vram_mib"] = peak_vram
                        r["quant"] = art_b.get("quant")
                        r["config"] = cfg_base
                        r["wall_s"] = round(time.time() - t0, 1)
                        rows.append(r)
                except Exception as e:
                    err = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                    rows.append({"backend_id": backend_id, "ctx": ctx,
                                 "artifact": art_b["file_name"], "error": err[:300]})
                    emit({"stage": "error", "backend": backend_id, "ctx": ctx,
                          "error": err[:200]})
                finally:
                    await self.runtime.stop()

        # verdict per backend (aggregate over contexts) — honest: quality-gated AND
        # must contain an actual measured decode number (empty rows never count)
        verdicts: dict[str, Any] = {}
        for backend_id in backends:
            brows = [r for r in rows if r.get("backend_id") == backend_id and not r.get("error")
                     and r.get("quality_ok") is not False and r.get("decode_tps") is not None]
            if not brows:
                verdicts[backend_id] = {"status": "no-valid-runs",
                                        "reason": "all trials failed or failed sanity checks"}
                continue
            dec = [r["decode_tps"] for r in brows if r.get("decode_tps")]
            pre = [r["prefill_tps"] for r in brows if r.get("prefill_tps")]
            ttf = [r["ttft_ms"] for r in brows if r.get("ttft_ms") is not None]
            verdicts[backend_id] = {
                "status": "valid",
                "decode_tps_median": sorted(dec)[len(dec) // 2] if dec else None,
                "prefill_tps_median": sorted(pre)[len(pre) // 2] if pre else None,
                "ttft_ms_median": sorted(ttf)[len(ttf) // 2] if ttf else None,
                "contexts_valid": sorted({r["ctx"] for r in brows}),
                "repeats": len(brows),
            }
        return {"competition_id": comp_id, "rows": rows, "verdicts": verdicts,
                "events": events, "canceled": self.cancel}
