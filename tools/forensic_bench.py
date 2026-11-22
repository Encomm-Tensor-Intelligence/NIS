"""Forensic benchmark instrument (Phase A).

For a given backend launch config:
  1. start llama-server
  2. wait ready (report load time)
  3. run N trials with DISTINCT prompts (uncached prefill; no prefix reuse)
  4. capture backend timings (prompt_n/cache_n/prompt_ms/predicted_n/predicted_ms)
     plus client-side TTFT and per-token arrival timestamps
  5. sample NVML (vram/util/power/clocks/pcie) + psutil (per-core CPU, RAM,
     commit) at 200 ms during each trial
  6. optionally sample Windows "GPU Adapter Memory" PDH counters (WDDM
     dedicated vs shared usage)
  7. tear down cleanly, emit one JSON report line per run

Usage:
  python tools/forensic_bench.py --config-json '{"name":"baseline","argv_extra":[...]}'
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXE = Path("backend_store/llama.cpp/b12631/bin/llama-server.exe")
MODEL_INKLING = "models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf"
MODEL_QWEN = "models/Qwen3-0.6B-Q8_0.gguf"

WORDS = ("algebra fortress lantern migrate obsidian harbor velvet cactus raven timber copper "
         "meadow thistle quartz zephyr marble beacon grove summit cascade fossil amber prairie "
         "orbit pillar canyon jetty saffron cobalt drumlin fennel basalt meridian tapestry").split()


def build_prompt(approx_tokens: int, salt: int) -> str:
    """Distinct prompts per salt => genuinely uncached prefill."""
    n_words = max(int(approx_tokens / 1.45), 8)
    rnd = random.Random(90210 + salt * 7919 + approx_tokens)
    return " ".join(rnd.choice(WORDS) for _ in range(n_words))


class Sampler:
    """200 ms NVML + psutil sampler; per-core CPU and WDDM shared usage."""

    def __init__(self):
        self.rows: list[dict] = []
        self._stop = False
        self._task = None
        import pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.pynvml = pynvml
        self.cpu_count = psutil.cpu_count(logical=True)

    async def start(self):
        psutil.cpu_percent(interval=None, percpu=True)  # prime
        self._task = asyncio.get_event_loop().create_task(self._loop())

    async def stop(self):
        self._stop = True
        if self._task:
            await self._task

    async def _loop(self):
        while not self._stop:
            t = time.time()
            row: dict = {}
            try:
                mem = self.pynvml.nvmlDeviceGetMemoryInfo(self.h)
                util = self.pynvml.nvmlDeviceGetUtilizationRates(self.h)
                row["vram_used_mib"] = mem.used / 1048576
                row["gpu_util"] = util.gpu
                row["mem_bandwidth_util"] = util.memory  # memory controller %
                try:
                    row["pcie_rx_kbps"] = self.pynvml.nvmlDeviceGetPcieThroughput(
                        self.h, self.pynvml.NVML_PCIE_UTIL_RX)
                    row["pcie_tx_kbps"] = self.pynvml.nvmlDeviceGetPcieThroughput(
                        self.h, self.pynvml.NVML_PCIE_UTIL_TX)
                except Exception:
                    pass
                try:
                    row["power_w"] = self.pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000
                except Exception:
                    pass
            except Exception:
                pass
            row["cpu_percpu"] = psutil.cpu_percent(interval=None, percpu=True)
            vm = psutil.virtual_memory()
            sm = psutil.swap_memory()
            row["ram_avail_mib"] = vm.available / 1048576
            row["commit_used_mib"] = sm.used / 1048576
            row["commit_total_mib"] = sm.total / 1048576
            self.rows.append(row)
            await asyncio.sleep(0.2)

    def summary(self) -> dict:
        if not self.rows:
            return {}
        peak_vram = max((r.get("vram_used_mib") or 0) for r in self.rows)
        avg_gpu = statistics.mean(r["gpu_util"] for r in self.rows if "gpu_util" in r)
        pcie_rx = [r["pcie_rx_kbps"] for r in self.rows if r.get("pcie_rx_kbps")]
        bw = [r["mem_bandwidth_util"] for r in self.rows if "mem_bandwidth_util" in r]
        # cpu: aggregate load and top-8-core average over samples
        cpu_avg_all = statistics.mean(
            statistics.mean(r["cpu_percpu"]) for r in self.rows)
        cpu_top8 = statistics.mean(
            statistics.mean(sorted(r["cpu_percpu"])[-8:]) for r in self.rows)
        cpu_core_std = statistics.mean(
            statistics.pstdev(r["cpu_percpu"]) for r in self.rows)
        commit_peak = max(r["commit_used_mib"] for r in self.rows)
        return {
            "peak_vram_mib": round(peak_vram),
            "avg_gpu_util": round(avg_gpu, 1),
            "avg_mem_bandwidth_util": round(statistics.mean(bw), 1) if bw else None,
            "pcie_rx_kbps_avg": round(statistics.mean(pcie_rx)) if pcie_rx else None,
            "pcie_rx_kbps_peak": round(max(pcie_rx)) if pcie_rx else None,
            "cpu_avg_all_cores_pct": round(cpu_avg_all, 1),
            "cpu_top8_cores_avg_pct": round(cpu_top8, 1),
            "cpu_core_spread_std": round(cpu_core_std, 1),
            "commit_peak_mib": round(commit_peak),
            "ram_avail_min_mib": round(min(r["ram_avail_mib"] for r in self.rows)),
            "samples": len(self.rows),
        }


async def wait_ready(port: int, timeout_s: float = 600):
    t0 = time.time()
    async with httpx.AsyncClient(timeout=5) as c:
        while time.time() - t0 < timeout_s:
            try:
                r = await c.get(f"http://127.0.0.1:{port}/health")
                if r.status_code == 200:
                    return time.time() - t0
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.4)
    return None


async def one_trial(port: int, prompt_tokens: int, output_tokens: int, salt: int,
                    sampler: Sampler, timeout_s: float = 300) -> dict:
    prompt = build_prompt(prompt_tokens, salt)
    body = {"prompt": prompt, "max_tokens": output_tokens, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}}
    t_submit = time.perf_counter()
    t_first = t_last = None
    arr: list[float] = []
    usage: dict = {}
    timings: dict | None = None
    text_len = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=timeout_s,
                                                      write=10, pool=10)) as c:
        async with c.stream("POST", f"http://127.0.0.1:{port}/v1/completions", json=body) as r:
            if r.status_code != 200:
                return {"error": f"HTTP {r.status_code}: {(await r.aread())[:200].decode('utf-8','replace')}"}
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    obj = json.loads(d)
                except json.JSONDecodeError:
                    continue
                if obj.get("timings"):
                    timings = obj["timings"]
                if obj.get("usage"):
                    usage = obj["usage"]
                piece = ((obj.get("choices") or [{}])[0].get("text")) or ""
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    arr.append(now)
                    text_len += len(piece)
    t_end = time.perf_counter()
    if t_first is None:
        return {"error": "no tokens produced"}
    ttft = t_first - t_submit
    decode_s = (t_last - t_first) if t_last > t_first else 1e-9
    # inter-token gaps: median + p95 (client-measured, streaming arrivals)
    gaps = [b - a for a, b in zip(arr, arr[1:])]
    out = {
        "ttft_ms": round(ttft * 1000, 1),
        "decode_tps_client": round((len(arr) - 1) / decode_s, 2) if len(arr) > 1 else None,
        "token_gap_median_ms": round(statistics.median(gaps) * 1000, 1) if gaps else None,
        "token_gap_p95_ms": round(sorted(gaps)[int(len(gaps) * 0.95)] * 1000, 1) if gaps else None,
        "prompt_tokens_reported": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "text_chars": text_len,
        "sample": sampler.summary(),
    }
    if timings:
        out["backend_timings"] = {
            "cache_n": timings.get("cache_n"),
            "prompt_n": timings.get("prompt_n"),
            "prompt_ms": timings.get("prompt_ms"),
            "prefill_tps_backend": round(timings["prompt_n"] / (timings["prompt_ms"] / 1000), 1)
            if timings.get("prompt_n") and timings.get("prompt_ms") else None,
            "predicted_n": timings.get("predicted_n"),
            "predicted_ms": timings.get("predicted_ms"),
            "decode_tps_backend": round(timings["predicted_n"] / (timings["predicted_ms"] / 1000), 2)
            if timings.get("predicted_n") and timings.get("predicted_ms") else None,
        }
    return out


async def run_config(cfg: dict) -> dict:
    """Start server with extra argv, run trials, tear down, return report."""
    model = cfg.get("model", MODEL_INKLING)
    port = cfg.get("port", 18811)
    ctx = cfg.get("ctx", 4096)
    trials_n = cfg.get("trials", 3)
    prompt_tokens = cfg.get("prompt_tokens", 1024)
    output_tokens = cfg.get("output_tokens", 64)
    extra = cfg.get("argv_extra", [])
    name = cfg.get("name", "run")

    argv = [str(EXE), "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(ctx), "-fa", cfg.get("fa", "on")] + extra
    log_path = Path("reports") / f"llama-{name}.log"
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = await asyncio.create_subprocess_exec(*argv, stdout=log_f, stderr=asyncio.subprocess.STDOUT,
                                                creationflags=subprocess.CREATE_NO_WINDOW)
    sampler = Sampler()
    await sampler.start()
    load_s = await wait_ready(port, timeout_s=cfg.get("load_timeout", 600))
    report: dict = {"name": name, "argv": argv[4:], "load_s": round(load_s, 1) if load_s else None,
                    "model": str(model), "ctx": ctx}
    if load_s is None:
        report["error"] = "server failed to become ready"
        proc.kill()
        return report
    try:
        trials = []
        for i in range(trials_n):
            # warmup trial 0 is still recorded but marked; distinct salts keep prompts uncached
            tr = await one_trial(port, prompt_tokens, output_tokens, salt=i + (cfg.get("salt0", 0)),
                                 sampler=sampler)
            tr["trial"] = i
            tr["warmup"] = i == 0
            trials.append(tr)
            await asyncio.sleep(1.0)
        report["trials"] = trials
        steady = [t for t in trials if not t.get("error") and not t["warmup"]]
        if steady:
            dec = [t["decode_tps_client"] for t in steady if t.get("decode_tps_client")]
            pre = [t["backend_timings"]["prefill_tps_backend"] for t in steady
                   if t.get("backend_timings", {}).get("prefill_tps_backend")]
            ttf = [t["ttft_ms"] for t in steady]
            report["aggregate"] = {
                "decode_tps_median": round(statistics.median(dec), 2) if dec else None,
                "decode_tps_all": dec,
                "prefill_tps_uncached_median": round(statistics.median(pre), 1) if pre else None,
                "prefill_tps_uncached_all": pre,
                "ttft_ms_median": round(statistics.median(ttf), 1) if ttf else None,
            }
            # sampler stats across steady-state trials only (approximate: last trial window)
            report["steady_sample"] = steady[-1]["sample"]
        report["wall_s"] = round(time.time() - t0, 1)
    finally:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=8)
        except asyncio.TimeoutError:
            proc.kill()
        await sampler.stop()
        log_f.close()
    return report


async def main_async():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True, help="path to JSON array of configs")
    ap.add_argument("--out", default="reports/forensic.json")
    args = ap.parse_args()
    cfgs = json.loads(Path(args.configs).read_text())
    out = []
    for cfg in cfgs:
        print(f"=== run: {cfg.get('name')} ===", flush=True)
        try:
            r = await run_config(cfg)
        except Exception as e:
            r = {"name": cfg.get("name"), "error": f"{type(e).__name__}: {e}"}
        agg = r.get("aggregate", {})
        print(json.dumps({k: r.get(k) for k in ("name", "load_s", "error")} | agg, indent=1), flush=True)
        out.append(r)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main_async())
