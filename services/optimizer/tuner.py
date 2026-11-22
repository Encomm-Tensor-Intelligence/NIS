"""Bounded auto-optimizer (spec A7): staged trials over supported knobs only.

Strategy: coarse grid over the adapter's verified tuning dimensions, staged by
successive halving — each candidate gets a short trial, only survivors get the
verification budget. Quant quality is never changed. Any candidate that errors,
OOMs or fails the output sanity check is rejected outright. Final winner must
beat baseline within sampling uncertainty on the tested workload, else the
baseline is truthfully retained.
"""
from __future__ import annotations

import logging
import time
from typing import Any, AsyncIterator

log = logging.getLogger("nis.optimizer")


def candidate_grid(is_moe: bool, has_moe_flags: bool, vram_free_mib: int | None) -> list[dict[str, Any]]:
    """Coarse, safe candidates informed by Phase A forensics: auto-fit (no -ngl)
    measured fastest for CPU-MoE models; dense-layer residency dominates."""
    cands: list[dict[str, Any]] = [
        {"gpu_layers": None, "kv_k": "auto", "kv_v": "auto", "flash_attn": "auto"},  # auto-fit
        {"gpu_layers": 999, "kv_k": "auto", "kv_v": "auto", "flash_attn": "auto"},
    ]
    if is_moe and has_moe_flags:
        # Phase A evidence: bigger cache hurt when it steals dense-layer VRAM; keep 512
        cands.append({"gpu_layers": None, "kv_k": "q8_0", "kv_v": "q8_0", "flash_attn": "on",
                      "cpu_moe": True, "moe_cache_mib": 512, "moe_cache_cpu_share": 0.5})
        if vram_free_mib and vram_free_mib > 4096:
            cands.append({"gpu_layers": None, "kv_k": "q8_0", "kv_v": "q8_0", "flash_attn": "on",
                          "cpu_moe": True, "moe_cache_mib": 2048, "moe_cache_cpu_share": 0.5})
    else:
        cands.append({"gpu_layers": 999, "kv_k": "q8_0", "kv_v": "q8_0", "flash_attn": "on"})
    return cands


def score(r: dict[str, Any], objective: str) -> float | None:
    """Pareto-style scalarization per objective. Reliability gates first."""
    if r.get("error") or r.get("quality_ok") is False:
        return None
    d = r.get("decode_tps")
    p = r.get("prefill_tps")
    if d is None:
        return None
    if objective == "speed":
        return float(d) + 0.15 * float(p or 0)
    if objective == "max_context":
        # prefer configs that keep KV cheap so bigger contexts fit
        kv_penalty = 1.0 if (r.get("kv_k") in ("q8_0",) or r.get("kv_v") in ("q8_0",)) else 0.85
        return float(d) * kv_penalty + 0.1 * float(p or 0)
    # balanced
    return float(d) * 0.7 + 0.3 * float(p or d)


class AutoTuner:
    def __init__(self, runner, runtime: Any, adapter: Any, db, artifact_path: str,
                 artifact_id: str, is_moe: bool):
        self.runner = runner
        self.runtime = runtime
        self.adapter = adapter
        self.db = db
        self.artifact_path = artifact_path
        self.artifact_id = artifact_id
        self.is_moe = is_moe
        self.cancel = False
        self.events: list[dict[str, Any]] = []

    def _emit(self, e: dict[str, Any]) -> None:
        e["ts"] = time.time()
        self.events.append(e)

    async def run(self, objective: str = "balanced", trial_repeats: int = 1,
                  verify_repeats: int = 3, progress_cb=None) -> dict[str, Any]:
        from ..backends.base import RuntimeConfig

        workload = {"prompt_tokens": 1024, "output_tokens": 256}
        has_moe_flags = any(d.key in ("cpu_moe", "moe_cache_mib") for d in self.adapter.tuning_dimensions())
        vram_free = None
        try:
            from ..hardware.profiler import probe_gpus
            gpus, _, _, _ = probe_gpus()
            if gpus:
                vram_free = gpus[0].vram_free_mib
        except Exception:
            pass
        cands = candidate_grid(self.is_moe, has_moe_flags, vram_free)
        self._emit({"stage": "plan", "candidates": len(cands), "objective": objective})

        # baseline = first candidate applied
        results: list[dict[str, Any]] = []
        for i, cand in enumerate(cands):
            if self.cancel:
                self._emit({"stage": "canceled"})
                break
            cfg = RuntimeConfig(model_path=self.artifact_path, context_tokens=4096, **cand)
            port = None
            t0 = time.time()
            try:
                start = await self.runtime.start(cfg, artifact_id=self.artifact_id, timeout_s=420)
                if not start.get("ok"):
                    results.append({"config": cand, "error": start.get("problems")})
                    self._emit({"stage": "trial_start_failed", "config": cand,
                                "problems": start.get("problems")})
                    if progress_cb:
                        await progress_cb({"stage": "trial", "index": i, "config": cand,
                                           "status": "start-failed"})
                    continue
                port = self.runtime.port
                trial = await self.runner.run_suite(port, [workload], repeats=trial_repeats)
                agg = trial[0] if trial else {"error": "no result"}
                agg["config"] = cand
                agg["score"] = score(agg, objective)
                results.append(agg)
                self._emit({"stage": "trial_done", "index": i, "config": cand,
                            "decode_tps": agg.get("decode_tps"), "score": agg.get("score"),
                            "wall_s": round(time.time() - t0, 1)})
                if progress_cb:
                    await progress_cb({"stage": "trial", "index": i, "config": cand,
                                       "decode_tps": agg.get("decode_tps"),
                                       "score": agg.get("score")})
            except Exception as e:
                results.append({"config": cand, "error": str(e)[:300]})
                self._emit({"stage": "trial_error", "index": i, "error": str(e)[:300]})
            finally:
                await self.runtime.stop()

        valid = [r for r in results if r.get("score") is not None]
        if not valid:
            return {"ok": False, "reason": "no candidate completed with valid output", "results": results,
                    "events": self.events}

        valid.sort(key=lambda r: r["score"], reverse=True)
        best = valid[0]
        baseline = next((r for r in results if r["config"] == cands[0]), None)
        # verification pass on the winner
        self._emit({"stage": "verify", "config": best["config"]})
        cfg = RuntimeConfig(model_path=self.artifact_path, context_tokens=4096, **best["config"])
        start = await self.runtime.start(cfg, artifact_id=self.artifact_id, timeout_s=420)
        if start.get("ok"):
            verify = await self.runner.run_suite(self.runtime.port, [workload], repeats=verify_repeats)
            v = verify[0] if verify else {}
            await self.runtime.stop()
            if v.get("decode_tps") and best.get("decode_tps") and v["decode_tps"] < best["decode_tps"] * 0.85:
                self._emit({"stage": "verify_failed", "verify_decode": v.get("decode_tps")})
                best = {**best, "verify": v, "verified": False}
            else:
                best = {**best, "verify": v, "verified": True}
        else:
            best["verified"] = False

        improved = True
        if baseline and baseline.get("decode_tps") and best.get("decode_tps"):
            margin = 0.10  # within-noise guard: require >10% median gain to claim a win
            improved = best["decode_tps"] > baseline["decode_tps"] * (1 + margin)

        winner = best if (improved and best.get("verified")) else baseline
        conclusion = ("candidate-wins" if winner is best and improved else
                      ("baseline-retained-no-significant-win" if baseline else "candidate-selected-no-baseline"))
        if winner is None:
            winner = best
            conclusion = "candidate-selected-no-baseline-measured"
        self._emit({"stage": "done", "conclusion": conclusion,
                    "winner": winner.get("config")})
        return {
            "ok": True, "conclusion": conclusion, "winner": winner, "baseline": baseline,
            "results": results, "events": self.events,
            "objective": objective,
        }
