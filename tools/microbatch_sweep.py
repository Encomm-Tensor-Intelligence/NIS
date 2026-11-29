"""Bounded microbatch sweep: find the best performance/memory trade-off on b12833.

Tests a small set of microbatch sizes around the known regimes (28 = safe, 512 = fast
but 6.8 GiB compute) to find the inflection point where prefill speed gains vs memory
cost trade off. Uses the same artifact, prompts, seeds and correctness suite as the
Phase 16/18 pilots. Run only with explicit user authorization.

Usage:
  .venv/Scripts/python tools/microbatch_sweep.py --model <path> [--ubs 64,128,256]
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import urllib.request
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.backends.placement import parse_llamacpp_log  # noqa: E402

BASE_ARGS = ["-ngl", "999", "--cpu-moe", "-lv", "4", "--no-webui"]


def sweep(model: Path, server: Path, ctx: int, ubs: list[int], repeats: int = 3) -> list[dict]:
    """One load per microbatch: capture compute allocation, prefill/decode, correctness."""
    results = []
    for ub in ubs:
        port = _free_port()
        ts = time.strftime("%Y%m%d-%H%M%S")
        log_path = ROOT / "logs" / f"microbatch-sweep-ub{ub}-{ts}.log"
        argv = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                "-c", str(ctx), *BASE_ARGS, "-ub", str(ub)]
        proc = subprocess.Popen(argv, stdout=open(log_path, "w", encoding="utf-8", errors="replace"),
                                stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        row: dict = {"ubatch": ub, "log_file": str(log_path), "window_start": time.time()}
        t0 = time.time()
        deadline = t0 + 900
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            # The engine's own log line is the definitive readiness signal: b12833 binds
            # the port immediately but /health doesn't respond until the CUDA context
            # finishes allocating all buffers (~6.8 GiB at ub >= 29 on this model).
            try:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if any("model loaded" in ln for ln in lines):
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(1)
        row["load_ok"] = ready
        row["load_s"] = round(time.time() - t0, 1)

        if ready:
            # Warmup, then 3 measured repeats with cache_prompt=false.
            from tools.moe_cache_pilot import stream_chat, PROMPT_TEXT
            for _ in range(1):
                stream_chat(port, [{"role": "user", "content": "Reply ready."}], 8)
            reps = []
            for i in range(repeats):
                prompt = PROMPT_TEXT + chr(10) + f"(Sweep note {i + 1}/{repeats} at ub {ub}: ignore.)"
                rr = stream_chat(port, [{"role": "user", "content": prompt}], 160, seed=42 + i)
                rr["repeat"] = i + 1
                pn = rr.get("prompt_n")
                rr["cold_ok"] = isinstance(pn, (int, float)) and pn > 0 and not rr.get("cache_n")
                reps.append(rr)
            cold_pre = [r["prefill_tps"] for r in reps
                        if isinstance(r.get("prefill_tps"), (int, float)) and r.get("cold_ok")]
            dec = [r["decode_tps"] for r in reps if isinstance(r.get("decode_tps"), (int, float))]
            row["prefill_cold_median"] = round(statistics.median(cold), 2) if cold_pre else None
            row["decode_median"] = round(statistics.median(dec), 2) if dec else None
            row["ttft_first_s"] = reps[0].get("ttft_s")
            row["repeats"] = reps
            # Correctness: arithmetic
            import urllib.request as _ur
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            body = json.dumps({"messages": [{"role": "user", "content": "What is 17 + 26? "
                                                                 "Reply with just the number."}],
                               "max_tokens": 32, "temperature": 0.0}).encode()
            req = _ur.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                              headers={"Content-Type": "application/json"})
            try:
                with opener.open(req, timeout=120) as resp:
                    txt = json.loads(resp.read()).get("choices", [{}])[0].get("message", {}).get("content", "")
                row["correct_43"] = "43" in txt
            except Exception:
                row["correct_43"] = False

        # Stop the engine and parse its load report.
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        placement = parse_llamacpp_log(lines)
        lr = {k: placement.get(k) for k in (
            "compute_device_mib", "kv_device_mib", "weights_device_mib", "weights_host_mib",
            "device_total_mib", "scalars")}
        row["load_report"] = lr
        breakdown = [ln.strip()[:220] for ln in lines
                     if "memory breakdown" in ln.lower() and "CUDA0" in ln]
        row["engine_breakdown"] = breakdown[:2]
        row["window_end"] = time.time()
        results.append(row)
        print(f"  ub {ub}: compute={lr.get('compute_device_mib')} MiB · "
              f"prefill_cold={row.get('prefill_cold_median')} · decode={row.get('decode_median')} · "
              f"correct={row.get('correct_43')}", flush=True)
    return results


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--server", default=str(ROOT / "backend_store" / "llama.cpp" / "b12833" / "bin" / "llama-server.exe"))
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--ubs", default="64,128,256", help="comma-separated microbatch sizes to sweep")
    args = ap.parse_args()
    ubs = sorted(int(x) for x in args.ubs.split(","))
    print(f"microbatch sweep: {args.ubs} on {args.server} (b12833)", flush=True)
    results = sweep(Path(args.model), Path(args.server), args.context, ubs)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ROOT / "reports" / f"microbatch-sweep-{ts}.json"
    out.write_text(json.dumps({"model": str(args.model), "server": str(args.server),
                               "context": args.context, "results": results}, indent=1),
                   encoding="utf-8")
    print("report:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
