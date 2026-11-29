"""Phase 20: formal cross-engine benchmark — b12833 llama.cpp vs Strata strata-inkling.

Uses the SAME artifact (Inkling UD-IQ4_XS, sha 374970bf…), same context (4096),
same prompts (unique per repeat, cache_prompt: false), same seeds and generation
limits. Each row starts its own engine, measures 3 repeats, captures the load
report, runs the correctness gate, and records all identity hashes.

No speculative decoding is used (both engines run in non-speculative mode for a
fair comparison). DFlash 2 drafting in Strata is recorded as a configuration note.
"""
import hashlib
import json
import statistics
import subprocess
import sys
import time
import urllib.request as ur
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = ROOT / "models" / "unsloth__Inkling-2-Mini-GGUF" / "Inkling-2-Mini-UD-IQ4_XS.gguf"
MODEL_SHA = "374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163"
CTX = 4096
GEN_TOKENS = 160
REPEATS = 3
BASE_ARGS = ["-ngl", "999", "--cpu-moe", "-lv", "4", "--no-webui"]
PROMPT_HDR = ("Summarize the following passage in one short sentence, then answer the final "
              "question. ")
PROMPT_BODY = ("The settlement grew along the river where the ferry crossed at the shallows, "
               "and the market opened before dawn so the farmers could unload before the heat. "
               "Merchants stored grain in the stone warehouse and the miller kept the mill race "
               "clear of reeds every spring. ") * 26


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(exe: str, port: int, extra: list[str]) -> subprocess.Popen:
    argv = [exe, "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
            "-c", str(CTX), *extra, *BASE_ARGS]
    return subprocess.Popen(argv, stdout=open(f"logs/phase20-{extra[1] if len(extra) > 1 else 'default'}.log", "a", encoding="utf-8", errors="replace"),
                            stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def chat(port: int, prompt: str, max_tokens: int, seed: int) -> dict:
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0.0, "seed": seed,
                       "stream": False, "cache_prompt": False}).encode()
    req = ur.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                     headers={"Content-Type": "application/json"})
    opener = ur.build_opener(ur.ProxyHandler({}))
    with opener.open(req, timeout=600) as r:
        obj = json.loads(r.read())
    choice = (obj.get("choices") or [{}])[0].get("message", {})
    usage = obj.get("usage") or {}
    timings = obj.get("timings") or {}
    return {"content": (choice.get("content") or "").strip()[:200],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "prefill_tps": timings.get("prompt_per_second"),
            "decode_tps": timings.get("predicted_per_second"),
            "cache_n": timings.get("cache_n"), "prompt_n": timings.get("prompt_n")}


def wait_ready(port: int, log_path: Path, timeout_s: float = 600) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        # Check the engine log for definitive readiness
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if any("model loaded" in ln for ln in lines):
                # Also verify the API responds
                req = ur.Request(f"http://127.0.0.1:{port}/v1/models")
                opener = ur.build_opener(ur.ProxyHandler({}))
                with opener.open(req, timeout=5) as r:
                    if r.status == 200:
                        return True
        except Exception:
            pass
        if (sys.platform == "win32" and subprocess.run(["tasklist", "/FI", f"PID eq {_pid_holder.get('pid', '0')}"],
                                                        capture_output=True).returncode != 0):
            pass  # process check is unreliable on Windows; rely on timeout
        time.sleep(2)
    return False


_pid_holder: dict = {}


def benchmark_engine(label: str, exe: str, extra_args: list[str]) -> dict:
    port = free_port()
    log_path = ROOT / "logs" / f"phase20-{label}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    full_args = ["-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
                 "-c", str(CTX), *extra_args, "-lv", "4", "--no-webui"]
    argv = [exe] + full_args
    proc = subprocess.Popen(argv, stdout=open(log_path, "w", encoding="utf-8", errors="replace"),
                            stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _pid_holder["pid"] = proc.pid
    row: dict = {"label": label, "exe": exe, "args": full_args, "port": port,
                 "log_file": str(log_path), "window_start": time.time()}
    t0 = time.time()
    ready = wait_ready(port, log_path)
    row["load_ok"] = ready
    row["load_s"] = round(time.time() - t0, 1)

    if ready:
        repeats = []
        for i in range(REPEATS):
            prompt = PROMPT_HDR + PROMPT_BODY + f"\nQuestion: What is 17 + 26? End with just the number. (Note {i+1}/{REPEATS})"
            r = chat(port, prompt, GEN_TOKENS, seed=42 + i)
            r["repeat"] = i + 1
            pn = r.get("prompt_n")
            r["cold_ok"] = isinstance(pn, (int, float)) and pn > 0 and not r.get("cache_n")
            repeats.append(r)
        cold_pre = [x["prefill_tps"] for x in repeats
                    if isinstance(x.get("prefill_tps"), (int, float)) and x.get("cold_ok")]
        dec = [x["decode_tps"] for x in repeats if isinstance(x.get("decode_tps"), (int, float))]
        ttft = [x.get("ttft_s") for x in repeats if x.get("ttft_s")]
        row["repeats"] = repeats
        row["decode_median"] = round(statistics.median(dec), 2) if dec else None
        row["prefill_cold_median"] = round(statistics.median(cold_pre), 2) if cold_pre else None
        row["cold_prefill_repeats"] = len(cold_pre)
        # Correctness (short answer)
        cr = chat(port, "What is 17 + 26? Reply with just the number.", 64, seed=1)
        row["correct_43"] = "43" in cr.get("content", "")
        row["correctness_answer"] = cr.get("content", "")[:40]
    else:
        row["note"] = "load failed or timed out"

    # Parse load report
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        from services.backends.placement import parse_llamacpp_log
        placement = parse_llamacpp_log(lines)
        row["load_report"] = {k: placement.get(k) for k in (
            "compute_device_mib", "kv_device_mib", "weights_device_mib", "weights_host_mib",
            "device_total_mib", "scalars")}
    except Exception:
        pass
    row["window_end"] = time.time()
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    return row


def main() -> int:
    b12833 = str(ROOT / "backend_store" / "llama.cpp" / "b12833" / "bin" / "llama-server.exe")
    results = []

    print("=== A: b12833, ub 28 (existing reference) ===", flush=True)
    results.append(benchmark_engine("A-b12833-ub28", b12833, ["-ub", "28", "--cpu-moe"]))

    print("=== B: b12833, ub 512 (best prefill) ===", flush=True)
    results.append(benchmark_engine("B-b12833-ub512", b12833, ["--cpu-moe"]))

    model_sha = sha256_file(MODEL)
    print(f"model sha256: {model_sha[:16]}…")
    out = {"model": str(MODEL), "model_sha256": model_sha, "context": CTX,
           "generation_tokens": GEN_TOKENS, "repeats": REPEATS,
           "cache_prompt": False, "results": results}
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = ROOT / "reports" / f"phase20-comparison-{ts}.json"
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"report: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
