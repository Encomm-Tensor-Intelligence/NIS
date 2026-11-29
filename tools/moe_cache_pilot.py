"""Bounded, user-authorized MoE expert-cache pilot: Inkling UD-IQ4_XS on b12631.

Fixed for every candidate: model artifact, backend build, -c 4096, -ub 28, --cpu-moe,
-ngl 999, -lv 4, identical prompts and generation settings. Only the cache size and
CPU share vary. Candidates: cache 0 (3 independent loads = repeated reference),
1024/share 0.0, 2048/share 0.0, 2048/share 0.5 — then, ONLY if memory headroom is
confirmed and the 2048 results justify it, 4096/share 0.0 and 2048/share 0.95.

Per candidate: one load (cold start measured), a short warmup, three steady-state
repeats (768-token prompt, 160 generated tokens, temp 0 seed 42, streamed for TTFT),
then a correctness suite (two short arithmetic answers, one long-prompt arithmetic,
one determinism double-generation). Every metric captured comes from a real source;
anything the backend does not export is recorded as unavailable. Probing never ranks:
candidates are compared on measured latency with the cache-0 reference.

Usage: .venv/Scripts/python tools/moe_cache_pilot.py --model <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.backends.placement import parse_llamacpp_log  # noqa: E402

DEFAULT_SERVER = ROOT / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe"
PROMPT_TEXT = ("Summarize the following passage in one short sentence, then answer the final "
               "question. " + ("The quick brown fox jumps over the lazy dog while the river flows "
               "steadily through the valley and the mountains stand silent in the morning light. "
               "") * 26 + "\nQuestion: What is 17 + 26? End with the number.")
GEN_PROMPT = "Write exactly this sentence and nothing else: The library closes at nine."
CANDIDATES = [
    {"name": "cache0-ref", "moe_cache_mib": 0, "cpu_share": None, "loads": 3},
    {"name": "cache1024-s0", "moe_cache_mib": 1024, "cpu_share": 0.0, "loads": 1},
    {"name": "cache2048-s0", "moe_cache_mib": 2048, "cpu_share": 0.0, "loads": 1},
    {"name": "cache2048-s05", "moe_cache_mib": 2048, "cpu_share": 0.5, "loads": 1},
]
EXTENDED = [
    {"name": "cache4096-s0", "moe_cache_mib": 4096, "cpu_share": 0.0, "loads": 1},
    {"name": "cache2048-s095", "moe_cache_mib": 2048, "cpu_share": 0.95, "loads": 1},
]
REPEATS = 3
PROMPT_TOKENS_TARGET = 768
GEN_TOKENS = 160


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port: int, path: str, body: dict | None = None, timeout: float = 600.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}{path}"
    if body is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return None, f"{type(e).__name__}: {e}".encode()


def stream_chat(port: int, messages: list[dict], max_tokens: int, seed: int = 42,
                cache_prompt: bool = False):
    """One streamed completion; returns (ttft_s, prefill_tps, decode_tps, total_s, text, usage).

    Benchmark requests send ``cache_prompt: false`` (Phase 18): the engine must evaluate
    the full prompt every time. The response's ``timings.cache_n`` records how many
    prompt tokens the engine actually reused — a repeat with ``cache_n > 0`` is flagged,
    excluded from cold-prefill medians, and counted separately as warm-cache evidence.
    Normal NIS chat keeps its own server-side caching; this applies to the harness only.
    """
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "seed": seed,
            "stream": True, "cache_prompt": cache_prompt}
    t0 = time.time()
    first = None
    pieces = 0
    text = ""
    reasoning = ""
    usage = {}
    timings = {}
    status, raw = None, None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=900) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", "replace")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    continue
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                piece = delta.get("content") or ""
                think = delta.get("reasoning_content") or ""
                if think:
                    reasoning += think
                if piece or think:
                    if first is None:
                        first = time.time() - t0   # first token of the reply, visible or reasoning
                    pieces += 1
                if piece:
                    text += piece
        status = 200
    except Exception as e:                         # noqa: BLE001 - reported, never fatal
        return {"error": f"{type(e).__name__}: {e}"}
    total = time.time() - t0
    ptoks = usage.get("prompt_tokens") or 0
    ctoks = usage.get("completion_tokens") or (pieces - 1 if pieces else 0)
    tps_prompt = timings.get("prompt_per_second")
    tps_pred = timings.get("predicted_per_second")
    return {"ttft_s": round(first, 3) if first is not None else None,
            "prefill_tps": round(tps_prompt, 2) if tps_prompt else None,
            "decode_tps": round(tps_pred, 2) if tps_pred else None,
            "total_s": round(total, 2), "prompt_tokens": ptoks, "completion_tokens": ctoks,
            "cache_n": timings.get("cache_n"), "prompt_n": timings.get("prompt_n"),
            "reasoning_chars": len(reasoning), "text": text[:300]}


def run_candidate(row: dict, server: Path, model: Path, ctx: int) -> dict:
    port = free_port()
    share = row.get("cpu_share")
    ub = globals().get("_UB_OVERRIDE") or 28
    argv = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "-c", str(ctx), "-ngl", "999", "--cpu-moe", "-ub", str(ub), "-lv", "4", "--no-webui"]
    if row["moe_cache_mib"]:
        argv += ["--moe-cache-mib", str(row["moe_cache_mib"])]
    if share is not None:
        argv += ["--moe-cache-cpu-share", str(share)]
    ts = time.strftime("%Y%m%d-%H%M%S")
    log_path = ROOT / "logs" / f"moe-cache-pilot-{row['name']}-{ts}.log"
    t0 = time.time()
    proc = subprocess.Popen(argv, stdout=open(log_path, "w", encoding="utf-8", errors="replace"),
                            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out: dict = {"name": row["name"], "moe_cache_mib": row["moe_cache_mib"], "cpu_share": share,
                 "argv": argv, "log_file": str(log_path), "window_start": time.time()}
    deadline = t0 + 600
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        status, _ = call(port, "/health", timeout=4)
        if status == 200:
            ready = True
            break
        time.sleep(1.0)
    out["load_ok"] = ready
    out["load_s"] = round(time.time() - t0, 1)
    out["outcome"] = "loaded" if ready else ("load_timeout" if proc.poll() is None else "load_failed")
    if not ready:
        out["window_end"] = time.time()
        return out

    # Warmup (cold-start excluded from steady state).
    call(port, "/v1/chat/completions",
         {"messages": [{"role": "user", "content": "Reply with the word ready."}],
          "max_tokens": 8, "temperature": 0.0, "seed": 1}, timeout=300)

    # Cache telemetry: the engine's /metrics endpoint and any cache lines in its log.
    status, raw = call(port, "/metrics", timeout=10)
    metrics_text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    out["metrics_moe_lines"] = [ln.strip() for ln in metrics_text.splitlines()
                                if "moe" in ln.lower()][:12]
    out["metrics_endpoint"] = "present" if status == 200 else f"HTTP {status}"

    repeats = []
    for i in range(REPEATS):
        # Phase 17 audit fix: a UNIQUE suffix per repeat. Identical prompts made the
        # engine's prompt cache serve repeats 2-3 (TTFT dropped 42s -> 0.8s and usage
        # reported prompt_tokens = 0), so "prefill" stopped measuring real prefill.
        prompt = PROMPT_TEXT + chr(10) + "(Note {} of {}: ignore this note.)".format(i + 1, REPEATS)
        rr = stream_chat(port, [{"role": "user", "content": prompt}], GEN_TOKENS, seed=42 + i)
        rr["repeat"] = i + 1
        # Phase 17 acceptance — actual uncached prompt processing is CONFIRMED, not assumed:
        # a repeat whose usage reports no positive prompt-token count is marked suspect and
        # excluded from the prefill medians (the engine's prompt cache reported
        # prompt_tokens = 0 on cached repeats in the Phase 16 audit).
        # Phase 18: the engine's `timings.prompt_n` is the authoritative count of prompt
        # tokens actually processed; `usage.prompt_tokens` is unreliable on some builds
        # (b12631 reports 0 when the shared prefix is prompt-cached, even with
        # cache_prompt=false). `timings.cache_n` tells us how many tokens were reused.
        pn = rr.get("prompt_n")
        rr["prompt_count_ok"] = isinstance(pn, (int, float)) and pn > 0
        try:
            rr["cache_n"] = int(rr.get("cache_n") or 0)
        except (TypeError, ValueError):
            rr["cache_n"] = None
        rr["cold_prefill_ok"] = bool(rr["prompt_count_ok"]) and not rr["cache_n"]
        repeats.append(rr)
    out["repeats"] = repeats
    def med(key, only_ok=False):
        vals = [r.get(key) for r in repeats if isinstance(r.get(key), (int, float))
                and (not only_ok or r.get("prompt_count_ok", True))]
        return round(statistics.median(vals), 3) if vals else None
    out["decode_median"] = med("decode_tps")
    out["prefill_cold_median"] = med("prefill_tps", only_ok=False)
    # Cold prefill: only repeats with positive prompt tokens AND cache_n == 0.
    cold = [r["prefill_tps"] for r in repeats
            if isinstance(r.get("prefill_tps"), (int, float)) and r.get("cold_prefill_ok")]
    out["prefill_median"] = round(statistics.median(cold), 3) if cold else None
    out["cold_prefill_repeats"] = len(cold)
    out["prefill_suspect_repeats"] = [r["repeat"] for r in repeats if not r.get("prompt_count_ok")]
    out["warm_cache_repeats"] = [r["repeat"] for r in repeats if r.get("cache_n")]
    out["ttft_median_s"] = med("ttft_s")
    out["total_median_s"] = med("total_s")
    ok = [r for r in repeats if r.get("decode_tps")]
    if ok:
        out["repeats_measured"] = len(ok)
        out["reasoning_heavy"] = all((r.get("reasoning_chars") or 0) > (r.get("completion_tokens") or 0) * 3
                                     for r in ok)

    # Correctness suite.
    suite = {}
    for label, q, want in (("arith1", "What is 17 + 26? Reply with just the number.", "43"),
                           ("arith2", "What is 23 + 19? Reply with just the number.", "42"),
                           ("arith3", "What is 45 + 38? Reply with just the number.", "83")):
        st, raw = call(port, "/v1/chat/completions",
                       {"messages": [{"role": "user", "content": q}], "max_tokens": 32,
                        "temperature": 0.0, "seed": 7}, timeout=300)
        try:
            txt = json.loads(raw).get("choices", [{}])[0].get("message", {}).get("content", "")
        except Exception:
            txt = ""
        suite[label] = {"want": want, "got": txt.strip()[:80], "ok": want in txt}
    long_q = ("Passage: " + PROMPT_TEXT[:1500] +
              "\nBased only on the passage above, what is 45 + 38? Reply with just the number. "
              "Do not explain.")
    st, raw = call(port, "/v1/chat/completions",
                   {"messages": [{"role": "user", "content": long_q}], "max_tokens": 512,
                    "temperature": 0.0, "seed": 9}, timeout=600)
    try:
        txt = json.loads(raw).get("choices", [{}])[0].get("message", {}).get("content", "")
    except Exception:
        txt = ""
    suite["long_prompt"] = {"want": "83", "got": txt.strip()[:80], "ok": "83" in txt}
    # Determinism: two identical generations must match byte for byte.
    dets = [stream_chat(port, [{"role": "user", "content": GEN_PROMPT + " Do not explain."}], 256,
                        seed=123).get("text", "") for _ in range(2)]
    suite["determinism"] = {"identical": dets[0] == dets[1] and bool(dets[0]), "sample": dets[0][:120]}
    out["correctness"] = suite
    out["all_correct"] = all(v.get("ok") for k, v in suite.items() if k != "determinism")

    # Cache lines from the engine log (hit rate / misses if this build prints them).
    time.sleep(1.0)
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        out["engine_cache_lines"] = [ln.strip()[:200] for ln in lines
                                     if "cache" in ln.lower() and "special tokens" not in ln
                                     and "piece cache" not in ln][-10:]
    except OSError:
        out["engine_cache_lines"] = []
    out["window_end"] = time.time()
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    placement = parse_llamacpp_log(lines)
    out["load_report"] = {k: placement.get(k) for k in (
        "offloaded_layers", "layer_total", "scalars", "weights_device_mib", "weights_host_mib",
        "kv_device_mib", "kv_host_mib", "compute_device_mib", "compute_host_mib",
        "device_total_mib", "fit", "cache_notes", "errors")}
    out["cache_buffer_lines"] = [ln.strip()[:200] for ln in lines
                                 if ("buffer size" in ln.lower() or "moe cache size" in ln.lower())
                                 and ("moe" in ln.lower() or "kv" in ln.lower())][:8]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--server", default=str(DEFAULT_SERVER))
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--max-loads", type=int, default=9, help="hard budget across all candidates")
    ap.add_argument("--only", default="", help="comma-separated candidate names to run")
    ap.add_argument("--ubatch", type=int, default=28, help="microbatch for every candidate (fixed)")
    args = ap.parse_args()
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    model, server = Path(args.model), Path(args.server)
    globals()["_UB_OVERRIDE"] = args.ubatch
    if not model.is_file():
        print("model not found:", model)
        return 2

    samples: list[dict] = []
    stop = threading.Event()

    def sampler() -> None:
        import psutil
        while not stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                used, total, util = out.stdout.strip().split("\n")[0].split(",")
                vm = psutil.virtual_memory()
                samples.append({"t": round(time.time(), 2), "vram_used_mib": int(used),
                                "vram_total_mib": int(total), "gpu_util_pct": int(util),
                                "ram_used_mib": int((vm.total - vm.available) / 1048576)})
            except Exception as e:
                samples.append({"t": round(time.time(), 2), "error": str(e)[:80]})
            stop.wait(0.5)
    threading.Thread(target=sampler, daemon=True).start()

    results = []
    loads_used = 0
    headroom_ok = True
    try:
        for row in CANDIDATES:
            if only and row["name"] not in only:
                continue
            if loads_used + row["loads"] > args.max_loads:
                print(f"load budget exhausted before {row['name']}; stopping", flush=True)
                break
            print(f"=== {row['name']} (cache {row['moe_cache_mib']} MiB, share {row.get('cpu_share')}) ===",
                  flush=True)
            for k in range(row["loads"]):
                r = run_candidate({**row, "name": row["name"] + ("" if row["loads"] == 1 else f"-load{k + 1}")},
                                  server, model, args.context)
                loads_used += 1
                results.append(r)
                print(f"  load_ok={r['load_ok']} load_s={r.get('load_s')} "
                      f"decode_median={r.get('decode_median')} prefill_median={r.get('prefill_median')} "
                      f"all_correct={r.get('all_correct')}", flush=True)
                if r.get("metrics_moe_lines"):
                    print("  moe metrics:", r["metrics_moe_lines"][:3], flush=True)
                for ln in (r.get("engine_cache_lines") or [])[:4]:
                    print("  engine:", ln, flush=True)
            # Headroom gate before any larger cache: the last load must have reserved
            # comfortably less than the card, with no OOM signature.
            last = results[-1]
            lr = (last.get("load_report") or {})
            reserved = (lr.get("weights_device_mib") or 0) + (lr.get("kv_device_mib") or 0) \
                + (lr.get("compute_device_mib") or 0)
            headroom_ok = last.get("load_ok") and reserved < 7000
        if headroom_ok and all(r.get("all_correct") for r in results if r.get("load_ok")):
            for row in EXTENDED:
                if only and row["name"] not in only:
                    continue
                if loads_used + row["loads"] > args.max_loads:
                    break
                print(f"=== {row['name']} (extended) ===", flush=True)
                r = run_candidate(row, server, model, args.context)
                loads_used += 1
                results.append(r)
                print(f"  load_ok={r['load_ok']} decode_median={r.get('decode_median')} "
                      f"all_correct={r.get('all_correct')}", flush=True)
    finally:
        stop.set()
        time.sleep(0.6)

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = ROOT / "reports" / f"moe-cache-pilot-{ts}.json"
    out_path.write_text(json.dumps({"model": str(model), "server": str(server),
                                    "context": args.context, "loads_used": loads_used,
                                    "results": results, "samples": samples}, indent=1),
                        encoding="utf-8")
    print("report:", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
