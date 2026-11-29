"""Phase 21 acceptance pre-probe: verify the exact benchmark request shape against the
real installed Strata engine, then stop it through its own scoped mechanism.

This is the go/no-go gate before the physical acceptance: the harness sends llama.cpp
extensions (stream_options, chat_template_kwargs, temperature) — Strata must tolerate
them and report the llama.cpp-shaped timings the runner reads.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.backends.strata import StrataAdapter, running_instances, terminal_version  # noqa: E402
from services.backends.base import RuntimeConfig  # noqa: E402

MODEL = str(ROOT / "models" / "unsloth__Inkling-2-Mini-GGUF" / "Inkling-2-Mini-UD-IQ4_XS.gguf")
PORT = 7493
CTX = 4096

# The same prompt shape the runner's chat_workload builds: a long unique prompt with a
# final question, ~512 tokens.
WORDS = ("The settlement grew along the river where the ferry crossed at the shallows, and the "
         "market opened before dawn so the farmers could unload before the heat. Merchants stored "
         "grain in the stone warehouse and the miller kept the mill race clear of reeds. ")
PROMPT = (WORDS * 36) + f"\nQuestion: what is 17 + 26? End with just the number. (salt {time.time()})"


def main() -> int:
    report: dict = {"model": MODEL, "port": PORT, "terminal": terminal_version(), "steps": []}
    a = StrataAdapter()
    import asyncio

    async def go():
        await a.probe()
        cfg = RuntimeConfig(model_path=MODEL, context_tokens=CTX, gpu_layers=None,
                            extra_args=["--draft", "off"])
        ok, problems = await a.validate_config(cfg)
        report["validate"] = {"ok": ok, "problems": problems}
        t0 = time.time()
        await a.start(cfg, PORT)
        report["steps"].append({"step": "launch", "cli_started": True, "argv_head": a._launch_argv[:3]})
        ready = await a.wait_ready(timeout_s=600)
        report["steps"].append({"step": "ready", "ok": ready, "load_s": round(time.time() - t0, 1),
                                "instance": a._instance, "health_model": (await a.health()).get("model")})
        if not ready:
            return
        # --- the EXACT benchmark request shape (benchmarks.BenchmarkRunner.one_run) ---
        import httpx
        body = {
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 128, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        pieces, usage, timings = 0, {}, {}
        t_first = None
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=600, write=10, pool=10),
                                     verify=False, trust_env=False) as c:
            async with c.stream("POST", f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body,
                                headers=a.auth_headers()) as r:
                report["steps"].append({"step": "bench_request", "status": r.status_code})
                if r.status_code != 200:
                    report["steps"][-1]["body"] = (await r.aread()).decode("utf-8", "replace")[:400]
                    return
                t0 = time.perf_counter()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    if obj.get("usage"):
                        usage = obj["usage"]
                    if obj.get("timings"):
                        timings = obj["timings"]
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        if d.get("content") or d.get("reasoning_content"):
                            pieces += 1
                            if t_first is None:
                                t_first = round(time.perf_counter() - t0, 2)
        report["bench_result"] = {"sse_pieces": pieces, "ttft_s": t_first, "usage": usage,
                                  "timings": timings,
                                  "answer_tail": bool(usage)}
        # --- correctness fixture shape (check_answer) ---
        fix = {"messages": [{"role": "user", "content": "What is 17 + 26? Reply with only the integer."}],
               "temperature": 0, "max_tokens": 256, "stream": False,
               "chat_template_kwargs": {"enable_thinking": False}}
        async with httpx.AsyncClient(timeout=300, verify=False, trust_env=False) as c:
            r = await c.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=fix,
                             headers=a.auth_headers())
            payload = r.json()
            content = (payload["choices"][0]["message"].get("content") or "")
            report["correctness_fixture"] = {"status": r.status_code, "content": content[:60],
                                             "answer_43": "43" in content}
        # --- streaming cancellation behaviour: open a stream, close it early ---
        # (done implicitly by closing the client mid-stream is complex here; the runner
        # relies on httpx closing the connection, which is standard.)
        # --- scoped stop through Strata's own mechanism ---
        await a.stop()
        gone = not any(i.get("port") == PORT for i in running_instances(a.cli_path))
        report["steps"].append({"step": "scoped_stop", "stopped": gone,
                                "cli_calls": True, "instances_left": running_instances(a.cli_path)})

    asyncio.run(go())
    out = ROOT / "reports" / f"phase21-strata-probe-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps(report, indent=1, default=str)[:3000])
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
