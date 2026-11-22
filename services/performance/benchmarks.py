"""Benchmark runner: controlled prefill/decode trials with correctness checks.

Timing provenance is explicit: 'backend-timings' when the server exports
timings, else 'client-boundaries' (wall clock around SSE first/last token).
A benchmark that crashes or fails the sanity check is recorded as an error —
it can never become a winner (spec C).
"""
from __future__ import annotations

import asyncio
import logging
import random
import statistics
import time
from typing import Any

import httpx

log = logging.getLogger("nis.bench")

MARKER_WORDS = """algebra fortress lantern migrate obsidian harbor velvet cactus raven timber
copper meadow thistle quartz zephyr marble beacon grove summit cascade fossil amber prairie""".split()


def build_prompt(approx_tokens: int, salt: int = 0) -> str:
    """Varied-word prompt that undershoots the requested token count (~1.45 tok/word
    measured for this vocabulary; undershoot beats overshooting the context).
    Distinct salts produce genuinely uncached prefill across trials (Phase A/C)."""
    n_words = max(int(approx_tokens / 1.45), 8)
    rnd = random.Random(90210 + salt * 7919 + approx_tokens)
    return " ".join(rnd.choice(MARKER_WORDS) for _ in range(n_words))


class BenchmarkRunner:
    def __init__(self, adapter, telemetry, db):
        self.adapter = adapter
        self.telemetry = telemetry
        self.db = db

    async def _peak_vram(self) -> int | None:
        try:
            s = self.telemetry.signals.get("gpu_vram_used_mib")
            if s and s.buf:
                return int(max(v for _, v in list(s.buf)[-600:]))
        except Exception:
            pass
        return None

    async def one_run(self, port: int, prompt_tokens: int, output_tokens: int,
                      timeout_s: float = 600, salt: int = 0,
                      use_chat: bool = True) -> dict[str, Any]:
        """One timed trial. Chat endpoint by default: chat-tuned models (Inkling,
        Qwen3) degenerate on raw text continuation of synthetic prompts — the chat
        template is the supported and product-representative path. All streamed
        tokens (content + reasoning) count as decode workload."""
        base = f"http://127.0.0.1:{port}"
        prompt = build_prompt(prompt_tokens, salt=salt)
        if use_chat:
            body: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                # thinking models (Inkling/Qwen3) spend tokens on template-suppressed
                # reasoning before visible content; give headroom so visible text exists
                "max_tokens": output_tokens + 256,
                "temperature": 0.7, "top_p": 0.9,
                "stream": True, "stream_options": {"include_usage": True},
            }
        else:
            body = {
                "prompt": prompt, "max_tokens": output_tokens,
                "temperature": 0.7, "top_p": 0.9,
                "stream": True, "stream_options": {"include_usage": True},
            }
        path = "/v1/chat/completions" if use_chat else "/v1/completions"
        t_submit = time.perf_counter()
        t_first: float | None = None
        t_last: float | None = None
        out_chars = 0
        usage: dict[str, Any] = {}
        backend_timings: dict[str, Any] | None = None
        text_parts: list[str] = []
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=timeout_s, write=10, pool=10)) as client:
            async with client.stream("POST", base + path, json=body) as r:
                if r.status_code != 200:
                    detail = (await r.aread()).decode("utf-8", "replace")[:300]
                    return {"error": f"backend {r.status_code}: {detail}"}
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    import json
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    if obj.get("timings"):
                        backend_timings = obj["timings"]
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    delta = (choices[0].get("delta") if choices and use_chat else None) or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if not use_chat:
                        piece = (choices[0].get("text") if choices else None) or ""
                    if piece and t_first is None:
                        t_first = time.perf_counter()
                    if piece:
                        t_last = time.perf_counter()
                        out_chars += len(piece)
                        text_parts.append(piece)
        t_end = time.perf_counter()
        if t_first is None:
            return {"error": "no tokens streamed (template-suppressed reasoning consumed max_tokens?)",
                "text_head": "".join(text_parts)[:200], "usage_seen": usage}
        text = "".join(text_parts)
        ttft_s = t_first - t_submit
        decode_s = (t_last - t_first) if t_last and t_first and t_last > t_first else None
        prompt_n = usage.get("prompt_tokens")
        pred_n = usage.get("completion_tokens") or usage.get("predicted_tokens")
        # cache honesty: prompt_n excludes prefix-cached tokens; cache_n counts reused ones
        cache_n = (backend_timings or {}).get("cache_n")
        # provenance-flagged metrics
        if backend_timings and backend_timings.get("prompt_ms"):
            new_tokens = backend_timings.get("prompt_n") or prompt_n
            prefill_tps = new_tokens / (backend_timings["prompt_ms"] / 1000.0) if new_tokens else None
            prov = "backend-timings"
        elif prompt_n and ttft_s > 0:
            prefill_tps = prompt_n / ttft_s
            prov = "client-boundaries"
        else:
            prefill_tps = None
            prov = "unavailable"
        decode_tps = ((pred_n - 1) / decode_s) if (decode_s and pred_n and pred_n > 1) else None
        # sanity check: reject crashes, empty output, degenerate single-char repetition.
        # (Do not style-police completions: chat-tuned models may legitimately continue
        # a marker-word prompt with few unique words.)
        ok = len(text) > 3 and len(set(text)) > 8
        if ok and pred_n and pred_n >= 8:
            ok = len(set(text.split())) >= 2 or len(text) > 24
        return {
            "prefill_tps": prefill_tps, "decode_tps": decode_tps,
            "ttft_ms": ttft_s * 1000.0,
            "e2e_tps": (pred_n / (t_end - t_submit)) if pred_n else None,
            "prompt_tokens": prompt_n, "output_tokens": pred_n,
            "cache_n": cache_n,
            "provenance": prov, "backend_timings": backend_timings,
            "quality_head": text[:120], "quality_ok": ok,
            "decode_wall_s": decode_s, "total_wall_s": t_end - t_submit,
        }

    async def run_suite(self, port: int, workloads: list[dict[str, int]], repeats: int = 2,
                        progress_cb=None) -> list[dict[str, Any]]:
        results = []
        total = len(workloads) * (repeats + 1)  # +1 warmup
        done = 0
        for w in workloads:
            warm = await self.one_run(port, w["prompt_tokens"], w["output_tokens"], salt=0)
            done += 1
            if progress_cb:
                await progress_cb({"stage": "warmup", "workload": w, "done": done, "total": total})
            if warm.get("error"):
                results.append({**w, "error": warm["error"]})
                continue
            trials = []
            all_repeat_results = []
            for rep in range(repeats):
                r = await self.one_run(port, w["prompt_tokens"], w["output_tokens"],
                                       salt=rep + 1)
                done += 1
                all_repeat_results.append(r)
                if progress_cb:
                    await progress_cb({"stage": "trial", "workload": w, "done": done, "total": total})
                if not r.get("error") and r.get("quality_ok"):
                    trials.append(r)
            if not trials:
                results.append({**w, "error": "all repeats failed or failed sanity check",
                                "failed_quality_heads": [
                                    (t.get("quality_head") or t.get("error", ""))[:60]
                                    for t in all_repeat_results]})
                continue
            dec = [t["decode_tps"] for t in trials if t.get("decode_tps")]
            pre = [t["prefill_tps"] for t in trials if t.get("prefill_tps")]
            ttf = [t["ttft_ms"] for t in trials if t.get("ttft_ms") is not None]
            agg = {
                **w,
                "decode_tps": statistics.median(dec) if dec else None,
                "prefill_tps": statistics.median(pre) if pre else None,
                "ttft_ms": statistics.median(ttf) if ttf else None,
                "p10_decode": (sorted(dec)[max(0, int(len(dec) * 0.1) - 1)] if dec else None),
                "p90_decode": (sorted(dec)[min(len(dec) - 1, int(len(dec) * 0.9))] if dec else None),
                "p10_prefill": (sorted(pre)[max(0, int(len(pre) * 0.1) - 1)] if pre else None),
                "p90_prefill": (sorted(pre)[min(len(pre) - 1, int(len(pre) * 0.9))] if pre else None),
                "repeats_ok": len(trials),
                "repeats_total": repeats,
                "quality_ok": all(t.get("quality_ok") for t in trials),
                "provenance": trials[0].get("provenance"),
            }
            results.append(agg)
        return results

    async def prompt_only_prefill(self, port: int, prompt_tokens: int, timeout_s: float = 300,
                                  salt: int = 100) -> dict[str, Any]:
        """Prefill measurement via max_tokens=1 (or echo) to isolate prefill cost."""
        prompt = build_prompt(prompt_tokens, salt=salt)
        body = {"prompt": prompt, "max_tokens": 1, "temperature": 0.0, "stream": False}
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=timeout_s, write=10, pool=10)) as client:
            r = await client.post(f"http://127.0.0.1:{port}/v1/completions", json=body)
            wall = time.perf_counter() - t0
            if r.status_code != 200:
                return {"error": f"backend {r.status_code}: {r.text[:200]}"}
            obj = r.json()
        usage = obj.get("usage", {})
        timings = obj.get("timings") or {}
        prompt_n = usage.get("prompt_tokens")
        if timings.get("prompt_ms"):
            return {"prefill_tps": prompt_n / (timings["prompt_ms"] / 1000.0), "prompt_tokens": prompt_n,
                    "provenance": "backend-timings"}
        if prompt_n:
            return {"prefill_tps": prompt_n / wall, "prompt_tokens": prompt_n,
                    "provenance": "client-boundaries(includes-ttft-overhead)"}
        return {"error": "no usage reported"}
