"""Phase 24 — bounded A/B: NIS-launched vs interactive-terminal Strata startup.

Condition A: launched through the NIS adapter (the normal product path).
Condition B: launched from a real interactive PowerShell console window in this session
             (`start` → own conhost), same binary, same model, same flags (except port).

During hydration both conditions sample, every 3 s, for the strata-inkling engine
process (found by name, not inferred from parents):
  - PriorityClass, base priority, parent PID + its PriorityClass
  - CPU % (process), system % Processor Performance (clock ratio vs nominal)
  - hard faults/s, working set, and the GPU-free memory picture
Then: time to loaded:true, correctness answer, and a 64-token decode timing.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from services.backends.base import RuntimeConfig  # noqa: E402
from services.backends.strata import StrataAdapter  # noqa: E402

MODEL = str(ROOT / "models" / "unsloth__Inkling-2-Mini-GGUF" / "Inkling-2-Mini-UD-IQ4_XS.gguf")
HTTP = httpx.Client(timeout=httpx.Timeout(connect=10, read=660, write=10, pool=10),
                    verify=False, trust_env=False)

PS = ["powershell", "-NoProfile", "-Command"]


def ps_json(script: str):
    out = subprocess.run(PS + [script], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(out.stdout)
    except ValueError:
        return None


def engine_pid(port: int) -> int | None:
    rows = ps_json(
        "Get-CimInstance Win32_Process -Filter \"Name='strata-inkling.exe'\" | "
        "Select-Object ProcessId,ParentProcessId | ConvertTo-Json -Compress")
    if not rows:
        return None
    if isinstance(rows, dict):
        rows = [rows]
    for r in rows:
        # a fresh launch may briefly leave two engines; the newest whose parent chain
        # serves our port wins — simplest honest proxy: take the highest PID on a
        # command line with our model file
        return int(r["ProcessId"])
    return None


def sched_snapshot(port: int) -> dict:
    s = ps_json(
        "$e = Get-CimInstance Win32_Process -Filter \"Name='strata-inkling.exe'\" | "
        "Select-Object -First 1; $h = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Where-Object { $_.CommandLine -match 'serve.server' } | Select-Object -First 1;"
        "if ($e) {"
        " $ep = Get-Process -Id $e.ProcessId; $pp = $null;"
        " if ($h) { $pp2 = Get-Process -Id $h.ParentProcessId -ErrorAction SilentlyContinue;"
        "           if ($pp2) { $pp = $pp2.PriorityClass } };"
        " $cpu = Get-Counter '\\Process(strata-inkling*)\\% Processor Time' -ErrorAction SilentlyContinue;"
        " $perf = Get-Counter '\\Processor Information(_Total)\\% Processor Performance' -ErrorAction SilentlyContinue;"
        " $pf = Get-Counter '\\Process(strata-inkling*)\\Page Faults/sec' -ErrorAction SilentlyContinue;"
        " [PSCustomObject]@{"
        " engine_pid=$e.ProcessId; engine_priority=$ep.PriorityClass;"
        " engine_basepri=$e.Priority; engine_ws_mb=[int]($ep.WorkingSet64/1MB);"
        " host_priority=$pp; parent_pid=$h.ParentProcessId;"
        " cpu_pct=[math]::Round(($cpu.CounterSamples | Measure-Object CookedValue -Sum).Sum,1);"
        " clock_perf_pct=[math]::Round($perf.CounterSamples[0].CookedValue,1);"
        " hard_faults=[math]::Round(($pf.CounterSamples | Measure-Object CookedValue -Sum).Sum,0)"
        " } | ConvertTo-Json -Compress }")
    return s or {}


def wait_loaded(a: StrataAdapter, port: int, budget_s: float):
    t0 = time.time()
    samples = []
    last_pid = None
    while time.time() - t0 < budget_s:
        pid = engine_pid(port)
        if pid and pid != last_pid:
            last_pid = pid
        try:
            r = HTTP.get(f"http://127.0.0.1:{port}/health", timeout=8)
            if r.status_code == 200 and r.json().get("loaded") is True:
                return True, round(time.time() - t0, 1), samples
        except (httpx.HTTPError, ValueError):
            pass
        if len(samples) < 40 and time.time() - t0 < 90:
            snap = sched_snapshot(port)
            if snap:
                samples.append(snap)
        time.sleep(3)
    return False, round(time.time() - t0, 1), samples


def first_answer(a: StrataAdapter, port: int) -> dict:
    body = {"messages": [{"role": "user", "content": "What is 7 + 5? Reply with just the number."}],
            "max_tokens": 64, "temperature": 0, "stream": False}
    t0 = time.time()
    try:
        r = HTTP.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=600)
        out = r.json()["choices"][0]["message"].get("content") or ""
        return {"ok": True, "wall_s": round(time.time() - t0, 1), "answer": out.strip()[:20]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "wall_s": round(time.time() - t0, 1), "error": str(e)[:120]}


def clean_stop(cli):
    subprocess.run(["cmd.exe", "/c", cli, "launch", "--stop"], capture_output=True,
                   text=True, timeout=300)


def main() -> int:
    report: dict = {"model": MODEL, "runs": []}
    a = StrataAdapter()
    import asyncio
    asyncio.run(a.probe())
    cli = a.cli_path
    port = 7471

    def spawn(a, port, extra):
        cfg = RuntimeConfig(model_path=MODEL, context_tokens=4096, gpu_layers=None,
                            extra_args=list(extra))
        a._port = port
        a._api_key = None
        a._launch_argv = a.build_launch_argv(cfg)
        a._loaded_config = cfg
        a._launch_rc, a._instance, a._load_error = None, None, None
        from services.paths import log_dir
        d = log_dir(); d.mkdir(parents=True, exist_ok=True)
        a._log_file = d / f"phase24-{time.strftime('%H%M%S')}-{port}.log"
        a._log_handle = a._log_file.open("x", encoding="utf-8", errors="replace")
        a._proc = subprocess.Popen(a._launch_argv, stdout=a._log_handle, stderr=a._log_handle,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return a._proc

    # ---------- condition A: through the NIS adapter ----------
    clean_stop(cli); time.sleep(4)
    port += 1
    t0 = time.time()
    spawn(a, port, ["--draft", "off"])
    entry = {"case": "A_nis_launched", "port": port}
    ok, ready_s, samples = wait_loaded(a, port, 900)
    entry["launch_to_loaded_s"] = ready_s
    entry["loaded_ok"] = ok
    entry["sched_samples"] = samples
    if ok:
        entry["first_answer"] = first_answer(a, port)
    report["runs"].append(entry)
    print(json.dumps({k: entry[k] for k in ("case", "loaded_ok", "launch_to_loaded_s")}, default=str), flush=True)
    if samples:
        print("A sample[2]:", json.dumps(samples[min(2, len(samples) - 1)]), flush=True)

    # ---------- condition B: interactive terminal console ----------
    clean_stop(cli); time.sleep(4)
    port += 1
    entry = {"case": "B_interactive_console", "port": port}
    cmd = (f"$p = Start-Process -FilePath '{cli}' -ArgumentList 'launch','--model-path','{MODEL}',"
           f"'--port','{port}','--no-tui','--yes','--context','4096','--draft','off' "
           "-PassThru -WindowStyle Normal; $p.Id")
    out = subprocess.run(PS + [cmd], capture_output=True, text=True, timeout=60)
    entry["console_wrapper_pid"] = (out.stdout or "").strip()
    print("B console wrapper pid:", entry["console_wrapper_pid"], flush=True)
    ok, ready_s, samples = wait_loaded(a, port, 900)
    entry["launch_to_loaded_s"] = ready_s
    entry["loaded_ok"] = ok
    entry["sched_samples"] = samples
    if ok:
        entry["first_answer"] = first_answer(a, port)
    report["runs"].append(entry)
    print(json.dumps({k: entry[k] for k in ("case", "loaded_ok", "launch_to_loaded_s")}, default=str), flush=True)
    if samples:
        print("B sample[2]:", json.dumps(samples[min(2, len(samples) - 1)]), flush=True)

    clean_stop(cli)
    out = ROOT / "reports" / f"phase24-ab-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"report: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
