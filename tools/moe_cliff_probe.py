"""User-triggered Inkling memory-cliff diagnostic (A/B/C) — llama.cpp b12631, one model.

Rows (identical model, context, flags — one variable each):
  A. historical baseline           (no microbatch flag; the defective default path)
  B. bounded microbatch            (-ub 28, below the documented cliff)
  C. threshold investigation       (-ub 32, just above the documented cliff)

Acceptance criteria (reliability concern 3): the baseline row MAY legitimately fail --
allocating GiB-scale buffers on a small card is the defect under investigation, not a
script error. Every load outcome is recorded (loaded / failed / timed out, with OOM
diagnostics from the engine log); the correctness question runs only for successful
loads; prefill/decode are reported for whatever answered. The script identifies every
configuration with valid output and feasible memory use, and its verdict is: one or more
valid candidates -> diagnostic SUCCESS, continue investigation with Auto Optimize --
which still applies its own correctness, matched-work, repeat and placement gates before
anything becomes a profile. NO configuration is selected here, and none is chosen for
using less VRAM: ranking belongs exclusively to measured Auto Optimize latency.

Usage (from the repo root):
  .venv/Scripts/python tools/moe_cliff_probe.py --model <path-to-Inkling.gguf> [--context 4096]

The model is NOT downloaded by this script: pass a path to a file that is already on disk.
Results are printed as a table and written to reports/cliff-probe-<ts>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.backends.placement import parse_llamacpp_log  # noqa: E402

DEFAULT_SERVER = ROOT / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe"
ROWS = [("A-baseline", []), ("B-ub28", ["-ub", "28"]), ("C-ub32", ["-ub", "32"])]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_row(name: str, extra: list[str], server: Path, model: Path, ctx: int,
              timeout_s: float = 900.0) -> dict:
    port = free_port()
    log_path = ROOT / "logs" / f"cliff-probe-{name}-{int(time.time())}.log"
    argv = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "-c", str(ctx), "-ngl", "999", "--cpu-moe", "-lv", "4", "--no-webui", *extra]
    row: dict = {"row": name, "flags": extra, "context_tokens": ctx, "argv": argv}
    t0 = time.time()
    proc = subprocess.Popen(argv, stdout=open(log_path, "w", encoding="utf-8", errors="replace"),
                            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        deadline = t0 + timeout_s
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break                                    # the load itself failed
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=4) as r:
                    if r.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(1.0)
        row["load_ok"] = ready
        row["load_s"] = round(time.time() - t0, 1)
        if not ready:
            # Concern 3: a baseline failure is a RESULT, not a script error. Classify it
            # and keep the engine's own diagnostics (stdout+stderr both go to the log).
            timed_out = proc.poll() is None
            row["outcome"] = "load_timeout" if timed_out else "load_failed"
            row["exit_code"] = proc.poll()
            row["note"] = ("the load did not become ready in time" if timed_out else
                           "the engine exited during load; see load_report.errors and the log file")
            return row
        row["outcome"] = "loaded"
        # One correctness request: the reply must contain the answer.
        body = json.dumps({"messages": [{"role": "user", "content": "What is 17 + 26? "
                                                              "Reply with just the number."}],
                           "max_tokens": 64, "temperature": 0, "stream": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=600) as r:
            out = json.loads(r.read())
        choice = (out.get("choices") or [{}])[0].get("message", {}).get("content", "")
        usage = out.get("usage") or {}
        timings = out.get("timings") or {}
        row.update({
            "output": choice.strip()[:200],
            "correct": "43" in choice,
            "prompt_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
            "prefill_tps": timings.get("prompt_per_second"), "decode_tps": timings.get("predicted_per_second"),
        })
        return row
    except Exception as e:                              # noqa: BLE001 - a probe reports, never raises
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        placement = parse_llamacpp_log(lines)
        row["load_report"] = {k: placement.get(k) for k in (
            "offloaded_layers", "layer_total", "scalars", "weights_device_mib", "weights_host_mib",
            "kv_device_mib", "kv_host_mib", "compute_device_mib", "compute_host_mib",
            "device_total_mib", "fit", "cache_notes", "errors")}
        allocation = [ln.strip()[:220] for ln in lines
                      if any(k in ln.lower() for k in ("out of memory", "failed to allocate",
                                                       "cuda error", "ggml_cuda"))]
        row["allocation_diagnostics"] = allocation[:8]
        row["oom"] = bool(allocation) and not row.get("load_ok")
        row["log_file"] = str(log_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="path to the Inkling GGUF (must already exist)")
    ap.add_argument("--server", default=str(DEFAULT_SERVER))
    ap.add_argument("--context", type=int, default=4096)
    args = ap.parse_args()
    model, server = Path(args.model), Path(args.server)
    if not model.is_file():
        print(f"model not found: {model}\nThis script never downloads: fetch the model yourself first.")
        return 2
    if not server.is_file():
        print(f"llama-server not found: {server}")
        return 2
    digest = sha256_file(model)
    ver = subprocess.run([str(server), "--version"], capture_output=True, text=True, timeout=60)
    version = (ver.stdout + ver.stderr).strip().splitlines()[0] if (ver.stdout + ver.stderr).strip() else "?"
    print(f"model: {model.name}\n  sha256: {digest}\n  server: {server}\n  version: {version}\n")
    rows = [probe_row(name, extra, server, model, args.context) for name, extra in ROWS]
    for r in rows:
        lr = r.get("load_report") or {}
        print(f"[{r['row']}] outcome={r.get('outcome')} in {r.get('load_s')}s · "
              f"compute={lr.get('compute_device_mib')} MiB · KV={lr.get('kv_device_mib')} MiB · "
              f"layers={lr.get('offloaded_layers')}/{lr.get('layer_total')}"
              f"{' · OOM' if r.get('oom') else ''}")
        if r.get("load_ok"):
            print(f"    output={r.get('output')!r} correct={r.get('correct')} "
                  f"prefill={r.get('prefill_tps')} tok/s decode={r.get('decode_tps')} tok/s")
        if r.get("error") or r.get("note"):
            print(f"    {r.get('error') or r.get('note')}")
        for d in (r.get("allocation_diagnostics") or [])[:2]:
            print(f"    ! {d}")
    out = ROOT / "reports" / f"cliff-probe-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": str(model), "sha256": digest, "server": str(server),
                               "server_version": version, "context_tokens": args.context,
                               "rows": rows}, indent=1), encoding="utf-8")
    print(f"\nfull report written to {out}")
    # Concern 3 -- the verdict: the baseline MAY fail; one valid candidate is enough to
    # continue investigating. Nothing is selected here, and never by VRAM usage.
    valid = [r["row"] for r in rows if r.get("load_ok") and r.get("correct")]
    print("valid candidates (loaded AND answered correctly): "
          + (", ".join(valid) if valid else "none"))
    if valid:
        print("DIAGNOSTIC SUCCESS -- continue investigating with Auto Optimize on the valid "
              "candidate(s). It must still pass its own correctness, matched-work, repeat "
              "and placement gates before any configuration becomes an optimized profile.")
        return 0
    print("DIAGNOSTIC INCOMPLETE -- no configuration loaded and answered correctly. Do not "
          "start the Auto Optimize sweep; inspect the load reports above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
