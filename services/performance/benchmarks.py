"""Benchmark runner: controlled prefill/decode trials with correctness checks.

Timing provenance is explicit: 'backend-timings' when the server exports
timings, else 'client-boundaries' (wall clock around SSE first/last token).
A benchmark that crashes or fails the sanity check is recorded as an error —
it can never become a winner (spec C).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
import statistics
import time
from pathlib import Path
from contextlib import AsyncExitStack
from typing import Any

import httpx

from ..backends.base import loopback_client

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


def chat_workload(target_tokens: int, salt: int) -> tuple[str, str]:
    """A seeded handoff-summary task with an independently checkable retrieval item."""
    rng = random.Random(90210 + 7919 * salt + target_tokens)
    code = f"NIS-{rng.randrange(100000, 1000000)}"
    notes = []
    for _ in range(max(2, (target_tokens - 48) // 24)):
        project, dependency = rng.sample(MARKER_WORDS, 2)
        days = rng.randrange(1, 15)
        state = rng.choice(("awaits review", "passed inspection", "needs a replacement"))
        notes.append(f"The {project} shipment {state}. Its {dependency} component is due in {days} days.")
    notes.insert(rng.randrange(len(notes)), f"The handoff verification code is {code}.")
    notes.append("Write a short shift handoff. Start with the verification code, then summarize "
                 "two shipments and the next action for each.")
    return "\n".join(notes), code


def visible_answer(content: str) -> str:
    """Some chat templates inline their reasoning, including an unfinished final block."""
    return re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.S | re.I)


#: Reasoning headroom: a thinking model spends its first tokens deliberating before the
#: visible answer (Inkling measured at ~1.8× the prompt length in the Phase 21 acceptance
#: run, and its documented ``reasoning_effort`` switch is advisory only). The reply budget
#: is the workload's output PLUS this headroom scaled by the prompt, so the answer fits.
#: Every generated token — reasoning included — is the model's real latency for the
#: workload and is counted in the rates; the retrieval gate still proves the answer.
REASONING_HEADROOM_MIN = 256
REASONING_HEADROOM_PER_PROMPT_TOKEN = 2.0


def reply_budget(prompt_tokens: int, output_tokens: int) -> int:
    return output_tokens + max(REASONING_HEADROOM_MIN,
                               int(REASONING_HEADROOM_PER_PROMPT_TOKEN * max(1, prompt_tokens)))


class BenchmarkRunner:
    def __init__(self, adapter, telemetry, db):
        self.adapter = adapter
        self.telemetry = telemetry
        self.db = db
        # Set by the caller before a run:
        self.auth_headers: dict[str, str] = {}      # backend API key for direct requests
        self.cache_prompt_default: bool | None = None  # None = let the backend decide
        self.context_capacity: int | None = None    # tokens the configured context can hold
        self.record_repeat = None
        self.on_correct = None                      # called when the correctness gate passes
        self.monitor = None                         # optional InferenceMonitor
        self._client: Any = None                    # reused loopback client (see _http)
        self._client_loop: Any = None

    def _http(self):
        """One HTTP client per event loop.

        Building a client (its TLS context) costs ~250 ms on some machines. That must not land
        inside a timed trial, and it must not be paid again for every trial.
        """
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            self._client = loopback_client(httpx.Timeout(connect=10, read=None, write=10, pool=10))
            self._client_loop = loop
        return self._client

    @staticmethod
    def _no_think() -> dict[str, Any]:
        """Ask the chat template to skip or bound its "thinking" phase.

        Thinking models can spend the whole reply budget on hidden reasoning and never
        show the answer; a correctness check that only sees the visible text then rejects
        every configuration, and a timed reply measures only deliberation. Each engine
        template documents its own switch: Qwen3-class templates read
        ``enable_thinking``; Inkling-class templates read ``reasoning_effort``
        ("none" | "minimal" | … | "max", default "high"-ish) — the Phase 21 acceptance
        run found Inkling thinking through a full 256-token reply at its 0.9 default.
        A template that knows neither switch ignores both, and the model simply thinks
        as usual (the trials then report reasoning_only honestly).
        """
        return {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"}}

    async def check_answer(self, port: int) -> dict[str, Any]:
        """Independent, untimed numerical smoke fixture for the chat path."""
        body = {"messages": [{"role": "user", "content":
                "What is 17 + 26? Reply with only the integer."}],
                "temperature": 0, "max_tokens": 256, "stream": False, **self._no_think()}
        response = await self._http().post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                                           headers=self.auth_headers, timeout=300)
        response.raise_for_status()
        payload = response.json()
        choice = payload["choices"][0]
        message = choice["message"]
        answer = visible_answer(message.get("content") or "").strip()
        passed = re.fullmatch(r"(?:17\s*\+\s*26\s*=\s*|(?:the\s+)?answer\s+is\s+)?43[.!]?",
                              answer.replace("**", "").strip(), re.I) is not None
        if passed and self.on_correct:
            self.on_correct()
        return {"fixture": "add-17-26-v1", "passed": passed, "answer": answer[:120],
                "reasoning_only": bool(message.get("reasoning_content") or message.get("reasoning")
                                       or message.get("content")) and not answer,
                "finish_reason": choice.get("finish_reason"), "usage": payload.get("usage")}

    async def one_run(self, port: int, prompt_tokens: int, output_tokens: int,
                      timeout_s: float = 600, salt: int = 0,
                      use_chat: bool = True, cache_prompt: bool | None = None,
                      capture_dir: Path | None = None) -> dict[str, Any]:
        """One timed trial. Chat endpoint by default: chat-tuned models (Inkling,
        Qwen3) degenerate on raw text continuation of synthetic prompts — the chat
        template is the supported and product-representative path. All streamed
        tokens (content + reasoning) count as decode workload."""
        base = f"http://127.0.0.1:{port}"
        if cache_prompt is None:
            cache_prompt = self.cache_prompt_default
        prompt, expected = chat_workload(prompt_tokens, salt) if use_chat else (build_prompt(prompt_tokens, salt), None)
        budget = reply_budget(prompt_tokens, output_tokens) if use_chat else output_tokens
        if use_chat and self.context_capacity:
            # The headroom must never ask for more than the configured context can hold:
            # prompt + reply fit inside the capacity the engine granted (found by the
            # Phase 21 tuning run: a 2304-token budget against a 2048 context is a
            # request the engine must refuse or truncate).
            budget = min(budget, max(output_tokens, self.context_capacity - prompt_tokens - 16))
        if use_chat:
            body: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": budget,
                "temperature": 0.0,
                "stream": True, "stream_options": {"include_usage": True},
                **self._no_think(),
            }
        else:
            body = {
                "prompt": prompt, "max_tokens": budget,
                "temperature": 0.0,
                "stream": True, "stream_options": {"include_usage": True},
            }
        path = "/v1/chat/completions" if use_chat else "/v1/completions"
        if cache_prompt is not None:
            body["cache_prompt"] = cache_prompt
        if capture_dir is not None:
            (capture_dir / "request.json").write_text(json.dumps(body), encoding="utf8")
        # The client exists before the clock starts: its setup is not the model's time-to-first-token.
        client = self._http()
        wall_start = time.time()
        t_submit = time.perf_counter()
        t_first: float | None = None
        first_visible = None
        t_last: float | None = None
        prev_piece: float | None = None
        max_stall_s = 0.0
        finished = False
        finish_reason = None
        usage: dict[str, Any] = {}
        backend_timings: dict[str, Any] | None = None
        text_parts: list[str] = []
        visible: list[str] = []
        thought: list[str] = []
        async with AsyncExitStack() as stack:
            stream_log = stack.enter_context((capture_dir / "stream.jsonl").open("x", encoding="utf8")) if capture_dir else None
            async with client.stream("POST", base + path, json=body, headers=self.auth_headers,
                                     timeout=httpx.Timeout(connect=10, read=timeout_s, write=10, pool=10)) as r:
                if r.status_code != 200:
                    detail = (await r.aread()).decode("utf-8", "replace")[:300]
                    return {"error": f"backend {r.status_code}: {detail}"}
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if stream_log:
                        print(json.dumps(data), file=stream_log)
                    if data == "[DONE]":
                        finished = True
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        return {"error": "invalid SSE JSON"}
                    if obj.get("error"):
                        return {"error": str(obj["error"])[:300]}
                    if obj.get("timings"):
                        backend_timings = obj["timings"]
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices and choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    delta = (choices[0].get("delta") if choices and use_chat else None) or {}
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    piece = reasoning + (delta.get("content") or "")
                    if delta.get("content"):
                        visible.append(delta["content"])
                    if reasoning:
                        thought.append(reasoning)
                    if not use_chat:
                        piece = (choices[0].get("text") if choices else None) or ""
                    if piece:
                        t_last = time.perf_counter()
                        if prev_piece is not None:
                            max_stall_s = max(max_stall_s, t_last - prev_piece)
                        prev_piece = t_last
                        if first_visible is None and (not use_chat or delta.get("content")):
                            first_visible = t_last
                        if t_first is None:
                            t_first = t_last
                        text_parts.append(piece)
        t_end = time.perf_counter()
        if t_first is None:
            return {"error": f"no text or reasoning streamed (finish={finish_reason or 'unreported'}, "
                             f"completion tokens={usage.get('completion_tokens', 'unreported')})",
                    "usage_seen": usage, "finish_reason": finish_reason, "sse_done_seen": finished,
                    "backend_timings": backend_timings, "output_target": output_tokens}
        text = "".join(text_parts)
        ttft_s = t_first - t_submit
        decode_s = (t_last - t_first) if t_last and t_first and t_last > t_first else None
        prompt_n = usage.get("prompt_tokens")
        pred_n = usage.get("completion_tokens") or usage.get("predicted_tokens")
        timings = backend_timings or {}
        cache_n = timings.get("cache_n")
        processed = timings.get("prompt_n")
        prompt_ms = timings.get("prompt_ms")
        prefill_tps = (1000 * processed / prompt_ms
                       if processed is not None and prompt_ms and prompt_ms > 0 else None)
        prov = "backend-timings" if prefill_tps is not None else "unavailable"
        # The rate uses only newly processed tokens, so cached tokens never inflate it;
        # cache_n is kept as evidence and the prefill objective additionally requires 0.
        decode_tps = ((pred_n - 1) / decode_s) if (decode_s and pred_n and pred_n > 1) else None
        # sanity check: reject crashes, empty output, degenerate single-char repetition.
        # (Do not style-police completions: chat-tuned models may legitimately continue
        # a marker-word prompt with few unique words.)
        ok = len(text) > 3 and len(set(text)) > 8
        if ok and pred_n and pred_n >= 8:
            ok = len(set(text.split())) >= 2 or len(text) > 24
        # The code must be in the VISIBLE answer: a user never sees the reasoning, so a code
        # quoted only while thinking is not a verified reply.
        content = "".join(visible)
        answer = visible_answer(content)
        retrieval_ok = expected in answer if expected else None
        # A model that thinks despite the request spends the whole reply budget on reasoning.
        # That is a workload that was never answered, not a failed retrieval — say which.
        reasoning_only = bool(thought or content.strip()) and not answer.strip()
        if content != answer:
            # Stream boundaries can split a template tag. Only report latency we can attribute.
            first_visible = None
        ok = ok and retrieval_ok is not False
        # The output target is part of the workload definition: a reply that stopped early
        # did less work than one that ran to the cap, and must not be scored as equal.
        target_met = bool(pred_n) and pred_n >= output_tokens
        row = {
            "retrieval_expected": expected, "retrieval_passed": retrieval_ok,
            "reasoning_only": reasoning_only,
            "telemetry": self.telemetry.window(wall_start, time.time()) if self.telemetry else {},
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "salt": salt, "stream_complete": finished or finish_reason in ("length", "stop"),
            "sse_done_seen": finished,
            "finish_reason": finish_reason, "processed_prompt_tokens": processed,
            "filled_context_start": prompt_n, "prefill_ms": prompt_ms,
            "prefill_tps": prefill_tps, "decode_tps": decode_tps,
            "ttft_ms": ttft_s * 1000.0,
            "first_visible_ms": (first_visible - t_submit) * 1000 if first_visible is not None else None,
            "e2e_tps": (pred_n / (t_end - t_submit)) if pred_n else None,
            "prompt_tokens": prompt_n, "output_tokens": pred_n,
            "cache_n": cache_n, "output_target": output_tokens, "output_target_met": target_met,
            "reply_budget": budget, "reasoning_headroom": budget - output_tokens,
            "max_stall_ms": round(max_stall_s * 1000.0, 1),            "provenance": prov, "backend_timings": backend_timings,
            "quality_head": text[:120], "quality_ok": ok,
            "decode_provenance": "usage-count/client-first-last-piece",
            "decode_wall_s": decode_s, "total_wall_s": t_end - t_submit,
        }
        if self.monitor is not None and ok:
            self.monitor.record_trial(row)
        return row

    async def run_suite(self, port: int, workloads: list[dict[str, int]], repeats: int = 2,
                        progress_cb=None) -> list[dict[str, Any]]:
        try:
            check = await self.check_answer(port)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as exc:
            check = {"fixture": "add-17-26-v1", "passed": False, "error": str(exc)[:200]}
        if not check["passed"]:
            return [{"requested": dict(w), "quality_ok": False, "error": "numerical fixture failed",
                     "correctness": check, "trials": []} for w in workloads]
        results = []
        async def trial(w, salt):
            try:
                return await self.one_run(port, w["prompt_tokens"], w["output_tokens"], salt=salt)
            except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
                return {"salt": salt, "error": f"{type(exc).__name__}: {exc}"[:300]}

        total = len(workloads) * (repeats + 1)  # +1 warmup
        done = 0
        for w in workloads:
            warm = await trial(w, 0)
            done += 1
            if progress_cb:
                await progress_cb({"stage": "warmup", "workload": w, "done": done, "total": total})
            if warm.get("error"):
                results.append({**w, "error": warm["error"], "warmup": warm, "correctness": check})
                continue
            trials = []
            all_repeat_results = []
            for rep in range(repeats):
                r = await trial(w, rep + 1)
                done += 1
                if self.record_repeat:
                    self.record_repeat(rep + 1, 0, r)
                all_repeat_results.append(r)
                if progress_cb:
                    await progress_cb({"stage": "trial", "workload": w, "done": done, "total": total})
                if not r.get("error") and r.get("quality_ok") and r.get("stream_complete"):
                    trials.append(r)
            evidence = {"requested": dict(w), "correctness": check, "warmup": warm,
                        "trials": all_repeat_results, "repeats_total": repeats,
                        "repeats_ok": len(trials)}
            if len(trials) != repeats or not trials:

                results.append({**evidence, "quality_ok": False, "error": "incomplete trials or failed correctness check",
                                "failed_quality_heads": [
                                    (t.get("quality_head") or t.get("error", ""))[:60]
                                    for t in all_repeat_results]})
                continue
            dec = [t["decode_tps"] for t in trials if t.get("decode_tps")]
            pre = [t["prefill_tps"] for t in trials if t.get("prefill_tps")]
            ttf = [t["ttft_ms"] for t in trials if t.get("ttft_ms") is not None]
            # Greedy decoding at temperature 0 should be reproducible run to run for one
            # configuration. Reported, not gated: a value below 1 means the repeats diverged.
            hashes = [t.get("output_sha256") for t in trials]
            stability = (hashes.count(max(set(hashes), key=hashes.count)) / len(hashes)) if hashes else None
            agg = {
                **evidence,
                "prompt_tokens": statistics.median([t["prompt_tokens"] for t in trials])
                    if all(t["prompt_tokens"] is not None for t in trials) else None,
                "output_tokens": statistics.median([t["output_tokens"] for t in trials])
                    if all(t["output_tokens"] is not None for t in trials) else None,
                "e2e_tps": statistics.median(t["e2e_tps"] for t in trials)
                    if all(t.get("e2e_tps") is not None for t in trials) else None,
                "total_wall_s": statistics.median(t["total_wall_s"] for t in trials),
                "decode_tps": statistics.median(dec) if len(dec) == repeats else None,
                "prefill_tps": statistics.median(pre) if len(pre) == repeats else None,
                "ttft_ms": statistics.median(ttf) if ttf else None,
                "p10_decode": (sorted(dec)[max(0, int(len(dec) * 0.1) - 1)] if dec else None),
                "p90_decode": (sorted(dec)[min(len(dec) - 1, int(len(dec) * 0.9))] if dec else None),
                "p10_prefill": (sorted(pre)[max(0, int(len(pre) * 0.1) - 1)] if pre else None),
                "p90_prefill": (sorted(pre)[min(len(pre) - 1, int(len(pre) * 0.9))] if pre else None),
                "decode_min": min(dec) if dec else None, "decode_max": max(dec) if dec else None,
                "decode_spread_pct": (round(100.0 * (max(dec) - min(dec)) / statistics.median(dec), 1)
                                      if len(dec) > 1 and statistics.median(dec) else None),
                "ttft_min": min(ttf) if ttf else None, "ttft_max": max(ttf) if ttf else None,
                "max_stall_ms": max((t.get("max_stall_ms") or 0) for t in trials) if trials else None,
                "output_target_met": all(t.get("output_target_met") for t in trials),
                "output_stability": round(stability, 2) if stability is not None else None,
                "repeats_ok": len(trials),
                "repeats_total": repeats,
                "quality_ok": all(t.get("quality_ok") for t in trials),
                "provenance": trials[0].get("provenance"),
            }
            results.append(agg)
        return results

    async def concurrent_suite(self, port: int, workload: dict, repeats: int, clients: int) -> dict:
        """Synchronized bursts. Independent salts per client, warm-up excluded."""
        fixture = await self.check_answer(port)
        evidence = {"requested": workload, "clients": clients, "correctness": fixture,
                    "trials": [], "repeats_total": repeats, "quality_ok": False}
        if not fixture["passed"]:
            return {**evidence, "error": "numerical fixture failed"}
        for rep in range(repeats + 1):
            start = time.perf_counter()
            async def request(client):
                try:
                    row = await self.one_run(port, **workload, salt=rep * clients + client)
                except Exception as exc:
                    row = {"error": str(exc) or type(exc).__name__}
                finished = time.perf_counter()
                if rep and self.record_repeat:
                    await asyncio.to_thread(self.record_repeat, rep, client, row)
                return row, finished
            responses = await asyncio.gather(*(request(client) for client in range(clients)))
            elapsed = max(end for _, end in responses) - start
            rows = [row for row, _ in responses]
            group = {"requests": rows, "total_wall_s": elapsed}
            if rep:
                evidence["trials"].append(group)
            else:
                evidence["warmup"] = group
            if not all(r.get("quality_ok") and r.get("stream_complete") and r.get("prompt_tokens")
                       and r.get("output_tokens") for r in rows):
                return {**evidence, "error": "incomplete concurrent burst"}
            group["server_tps"] = sum(r["output_tokens"] for r in rows) / elapsed
            group["quality_ok"] = group["stream_complete"] = True
            for key in ("prompt_tokens", "output_tokens", "decode_tps", "prefill_tps", "ttft_ms"):
                group[key] = statistics.median(r[key] for r in rows) if all(r.get(key) is not None for r in rows) else None
        trials = evidence["trials"]
        for key in ("server_tps", "total_wall_s", "decode_tps", "prefill_tps", "ttft_ms", "prompt_tokens", "output_tokens"):
            evidence[key] = statistics.median(t[key] for t in trials) if all(t[key] is not None for t in trials) else None
        return {**evidence, "quality_ok": True, "repeats_ok": repeats}

    async def prompt_only_prefill(self, port: int, prompt_tokens: int, timeout_s: float = 300,
                                  salt: int = 100) -> dict[str, Any]:
        """Prefill measurement via max_tokens=1 (or echo) to isolate prefill cost."""
        prompt = build_prompt(prompt_tokens, salt=salt)
        body = {"prompt": prompt, "max_tokens": 1, "temperature": 0.0, "stream": False}
        t0 = time.perf_counter()
        r = await self._http().post(f"http://127.0.0.1:{port}/v1/completions", json=body, headers=self.auth_headers,
                                    timeout=httpx.Timeout(connect=10, read=timeout_s, write=10, pool=10))
        wall = time.perf_counter() - t0
        if r.status_code != 200:
            return {"error": f"backend {r.status_code}: {r.text[:200]}"}
        obj = r.json()
        usage = obj.get("usage", {})
        timings = obj.get("timings") or {}
        prompt_n = usage.get("prompt_tokens")
        processed = timings.get("prompt_n")
        ms = timings.get("prompt_ms")
        return {"prefill_tps": 1000 * processed / ms if processed is not None and ms and ms > 0 else None,
                "prompt_tokens": prompt_n, "processed_prompt_tokens": processed,
                "cache_n": timings.get("cache_n"), "prefill_ms": ms, "total_wall_s": wall,
                "provenance": "backend-timings" if processed is not None and ms and ms > 0 else "unavailable"}
