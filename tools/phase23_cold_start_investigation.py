"""Phase 23 — bounded cold-start investigation for Strata + Inkling (documented options only).

Phases measured, each with its own engine process and telemetry sampling:
  1. cold          — first load after the engine process starts (OS cache state noted)
  2. reload        — clean unload (strata launch --stop), then a fresh launch (cache warm)
  3. native-idle   — launched with --idle-unload 90; the server unloads itself; a request
                     then triggers Strata's own reload (the documented warm path)
  4. lazy-ready    — launched with --lazy: time to a ready API with the model unloaded
 Telemetry every 2 s: available RAM, commit charge, hard faults/s, pagefile use, disk
 read bytes/s. Phase timings come from the engine's own log lines, not from guessing.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.backends.base import RuntimeConfig  # noqa: E402
from services.backends.strata import (  # noqa: E402
    StrataAdapter, running_instances, instance_for_port,
)
import httpx  # noqa: E402

MODEL = str(ROOT / "models" / "unsloth__Inkling-2-Mini-GGUF" / "Inkling-2-Mini-UD-IQ4_XS.gguf")
BASE_PORT = 7481
SAMPLE_EVERY_S = 2.0


def telemetry(stop_flag: threading.Event, sink: list) -> None:
    script = (
        "while($true){"
        "$os=Get-CimInstance Win32_OperatingSystem;"
        "$cs=Get-CimInstance Win32_PageFileUsage;"
        "$pf=($cs|Measure-Object CurrentUsage -Sum).Sum;"
        "$d=Get-Counter '\\Memory\\Pages/sec' -ErrorAction SilentlyContinue;"
        " [PSCustomObject]@{t=(Get-Date).ToUniversalTime().ToString('o');"
        " ramFreeMB=[int]($os.FreePhysicalMemory/1KB);"
        " ramTotalMB=[int]($os.TotalVisibleMemorySize/1KB);"
        " commitMB=[int](($os.TotalVirtualMemorySize-$os.FreeVirtualMemory)/1KB);"
        " pagefileUsedMB=[int]$pf;"
        " hardFaultsPerSec=[int]$d.CounterSamples[0].CookedValue}|ConvertTo-Json -Compress;"
        " Start-Sleep -Seconds 2}"
    )
    ps = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                        capture_output=True, text=True)
    for line in ps.stdout.splitlines():
        if stop_flag.is_set():
            break
        line = line.strip()
        if line.startswith("{"):
            try:
                sink.append(json.loads(line))
            except ValueError:
                pass


def disk_info() -> dict:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType | Convert-ToJson"],
                         capture_output=True, text=True)
    try:
        return json.loads(out.stdout)
    except ValueError:
        return {}


def engine_phases(log_path: Path) -> dict:
    """Phase timings from the engine's own output (server log + NIS launch log)."""
    phases: dict[str, float | None] = {"trunk_s": None, "experts_s": None, "probe_lines": 0,
                                       "ready_s": None}
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return phases
    m = re.search(r"trunk=([\d.]+) ?GB \(([\d.]+)s\), experts=(\d+) GPU\d* \+ \d+ GPU-\d+ / (\d+) host \(([\d.]+)s", text)
    if m:
        phases["trunk_s"] = float(m.group(2))
        phases["experts_s"] = float(m.group(5))
        phases["experts_gpu"] = int(m.group(3))
        phases["experts_host"] = int(m.group(4))
    phases["probe_lines"] = len(re.findall(r"cold experts: launch probe", text))
    return phases


HTTP = httpx.Client(timeout=httpx.Timeout(connect=10, read=660, write=10, pool=10),
                    verify=False, trust_env=False)


def wait_loaded(a: StrataAdapter, budget_s: float) -> tuple[bool, float, str | None]:
    t0 = time.time()
    while time.time() - t0 < budget_s:
        try:
            r = HTTP.get(a._health_url, timeout=8)
            if r.status_code == 200:
                body = r.json()
                if body.get("loaded") is True:
                    return True, round(time.time() - t0, 1), a._log_tail(4)
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(2)
    return False, round(time.time() - t0, 1), a._log_tail(12)


def first_request(a: StrataAdapter) -> dict:
    body = {"messages": [{"role": "user", "content": "What is 7 + 5? Reply with just the number."}],
            "max_tokens": 64, "temperature": 0, "stream": False}
    t0 = time.time()
    try:
        r = HTTP.post(f"http://127.0.0.1:{a._port}/v1/chat/completions", json=body, timeout=600)
        content = (r.json()["choices"][0]["message"].get("content") or "").strip()
        return {"ok": True, "wall_s": round(time.time() - t0, 1), "answer": content[:20]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "wall_s": round(time.time() - t0, 1), "error": str(e)[:150]}


def launch(a: StrataAdapter, port: int, extra: list[str]) -> None:
    cfg = RuntimeConfig(model_path=MODEL, context_tokens=4096, gpu_layers=None,
                        extra_args=list(extra))
    a._port = port
    a._api_key = None
    a._launch_argv = a.build_launch_argv(cfg)
    a._launch_rc, a._instance, a._load_error = None, None, None
    a._loaded_config = cfg
    from services.paths import log_dir
    d = log_dir()
    d.mkdir(parents=True, exist_ok=True)
    a._log_file = d / f"phase23-{time.strftime('%H%M%S')}-{port}.log"
    a._log_handle = a._log_file.open("x", encoding="utf-8", errors="replace")
    a._proc = subprocess.Popen(a._launch_argv, stdout=a._log_handle, stderr=a._log_handle,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def find_cli_fallback() -> str | None:
    from services.backends.strata import find_strata_cli
    return find_strata_cli()


def clean_stop(cli: str) -> None:
    subprocess.run(["cmd.exe", "/c", cli, "launch", "--stop"], capture_output=True,
                   text=True, timeout=300)


def main() -> int:
    report: dict = {"model": MODEL, "disk": disk_info(), "runs": []}
    a = StrataAdapter()
    import asyncio
    asyncio.run(a.probe())
    cli = a.cli_path or find_cli_fallback()
    port = BASE_PORT

    def run_case(name: str, extra: list[str], *, expect_lazy: bool = False,
                 native_idle: float | None = None, stop_first: bool = True) -> None:
        nonlocal port
        if stop_first:
            clean_stop(cli)
            time.sleep(4)
        port += 1
        entry: dict = {"case": name, "port": port, "extra_args": extra}
        sink: list = []
        stop_flag = threading.Event()
        th = threading.Thread(target=telemetry, args=(stop_flag, sink), daemon=True)
        th.start()
        t0 = time.time()
        launch(a, port, extra)
        entry["cli_to_process_s"] = round(time.time() - t0, 1)
        ok, ready_s, tail = wait_loaded(a, 900)
        entry["ready_to_loaded_s"] = ready_s          # time from launch to health loaded:true
        entry["loaded_ok"] = ok
        entry["engine_phases"] = engine_phases(
            Path(os.environ.get("LOCALAPPDATA", "")) / "Strata" / "launch" / "ud-iq4_xs-4k.engine.log")
        if ok:
            fr = first_request(a)
            entry["first_request"] = fr
            entry["time_to_first_answer_s"] = round(ready_s + (fr.get("wall_s") or 0), 1)
        else:
            entry["tail"] = tail
        if native_idle:
            # wait for Strata's OWN unload, then ask again (the documented warm reload)
            t0 = time.time()
            unloaded = False
            while time.time() - t0 < native_idle + 120:
                rec = instance_for_port(port)
                h = {}
                try:
                    h = HTTP.get(a._health_url, timeout=8).json()
                except (httpx.HTTPError, ValueError):
                    pass
                if h.get("loaded") is False:
                    unloaded = True
                    entry["native_idle_unload_after_s"] = round(time.time() - t0, 1)
                    break
                time.sleep(3)
            entry["native_self_unloaded"] = unloaded
            if unloaded:
                reload = first_request(a)
                entry["warm_reload_request"] = reload
        entry["telemetry_samples"] = sink
        entry["telemetry_summary"] = {
            "ram_free_min_mb": min((s["ramFreeMB"] for s in sink), default=None),
            "commit_max_mb": max((s["commitMB"] for s in sink), default=None),
            "pagefile_max_mb": max((s["pagefileUsedMB"] for s in sink), default=None),
            "hard_faults_peak": max((s["hardFaultsPerSec"] for s in sink), default=None),
        }
        stop_flag.set()
        time.sleep(1)
        report["runs"].append(entry)
        print(json.dumps({k: entry[k] for k in ("case", "loaded_ok", "ready_to_loaded_s",
                                                "engine_phases", "time_to_first_answer_s")
                          if k in entry}, default=str), flush=True)

    # 1. cold: first load of a fresh engine process
    run_case("cold", ["--draft", "off"])
    # 2. reload after a clean unload (OS cache warm from run 1)
    run_case("reload_after_clean_unload", ["--draft", "off"])
    # 3. native idle unload (documented `--set idle-unload=SECONDS`) + its own warm reload
    run_case("native_idle_unload_90s", ["--draft", "off", "--set", "idle-unload=90"], native_idle=90)
    # 4. lazy (documented `--set lazy-load=true`): API ready with the model unloaded
    clean_stop(cli)
    time.sleep(4)
    port += 1
    entry = {"case": "lazy_ready", "port": port, "extra_args": ["--draft", "off", "--set", "lazy-load=true"]}
    t0 = time.time()
    launch(a, port, ["--draft", "off", "--set", "lazy-load=true"])
    entry["cli_to_process_s"] = round(time.time() - t0, 1)
    # readiness with lazy = the API answers /health (loaded stays false)
    t0 = time.time()
    api_up = False
    while time.time() - t0 < 300:
        try:
            if HTTP.get(a._health_url, timeout=8).status_code == 200:
                api_up = True
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)
    entry["lazy_api_ready_s"] = round(time.time() - t0, 1) if api_up else None
    if api_up:
        loaded_now = HTTP.get(a._health_url, timeout=8).json().get("loaded")
        entry["lazy_loaded_at_ready"] = loaded_now
        fr = first_request(a)
        entry["first_request_includes_load"] = fr
    report["runs"].append(entry)
    clean_stop(cli)
    out = ROOT / "reports" / f"phase23-cold-start-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
