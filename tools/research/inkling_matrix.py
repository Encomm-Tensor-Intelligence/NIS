"""Print the offline Inkling matrix. Execution requires an explicit case and mode."""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import time
import uuid
from pathlib import Path

from services.backends.base import RuntimeConfig
from services.backends.llamacpp import LlamaCppAdapter
from services.backends.ninfer import NInferAdapter
from services.control.runtime import RuntimeManager
from services.hardware.profiler import scan, to_dict
from services.models.gguf import read_metadata
from services.performance.benchmarks import BenchmarkRunner
from services.telemetry.collector import TelemetryCollector
from tools.research.inkling_evidence import load_evidence, native_host_evidence, profile_window, trial_issues

ROOT = Path(__file__).resolve().parents[2]
GGUF = ROOT / "models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf"
NATIVE = ROOT / "models/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer"
WORKLOADS = ((256, 128), (1024, 128))
REPEATS = 5


def matrix(ngl):
    common = dict(context_tokens=4096, parallel_slots=0, threads=8, flash_attn="on", kv_k="q8_0", kv_v="q8_0")
    cases = {"auto": dict(common, gpu_layers=None)}
    for layers in sorted({14, ngl}):
        for cache in (0, 256, 512, 1024, 2048):
            for share in ((0, 50, 100) if cache else (0,)):
                name = f"layers{layers}-cache{cache}-cpu{share}"
                cases[name] = dict(common, gpu_layers=layers, cpu_moe=True, moe_cache_mib=cache,
                                   moe_cache_cpu_share=share/100, extra_args=[])
    cases["ninfer-host"] = dict(context_tokens=4096, parallel_slots=1, cpu_moe=True, threads=8,
                                extra_args=["--expert-host-mib", "6144", "--host-kv-mib", "1024"])
    return cases


def schedule(cases, block):
    order = sorted(cases)
    random.Random(3070 + block).shuffle(order)
    return order


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as output:
        json.dump(obj, output, ensure_ascii=False, allow_nan=False, indent=2)


def read_log(path, start=0):
    with path.open("rb") as source:
        source.seek(start)
        return source.read().decode("utf-8", "replace")


async def record_samples(telemetry, journal):
    queue = telemetry.subscribe()
    try:
        while True:
            snapshot = await queue.get()
            values = {key: {k: signal[k] for k in ("value", "timestamp", "status")}
                      for key, signal in snapshot["signals"].items()}
            print(json.dumps({"time": snapshot["timestamp"], "signals": values}), file=journal, flush=True)
    finally:
        telemetry.unsubscribe(queue)


async def run(args, settings):
    native = args.case == "ninfer-host"
    exe = args.executable.resolve(strict=True)
    model = (NATIVE if native else GGUF).resolve(strict=True)
    case_dir = args.output / f"{args.case}-{args.mode}-b{args.block}-{uuid.uuid4().hex}"
    case_dir.mkdir(parents=True, exist_ok=False)
    print(case_dir.resolve(), flush=True)
    os.environ["NIS_LOG_DIR"] = str(case_dir.resolve())
    # A fresh process for each invocation. Reject inherited overrides which would change the protocol.
    if any(k.startswith("LLAMA_ARG_") for k in os.environ):
        raise ValueError("clear LLAMA_ARG_* overrides before this controlled run")
    os.environ.pop("NIS_MOE_PROFILE", None)
    os.environ["NIS_MOE_OBSERVER"] = "1"
    if args.mode == "profile":
        os.environ["NIS_MOE_PROFILE"] = "1"
    adapter = (NInferAdapter if native else LlamaCppAdapter)(exe)
    config = RuntimeConfig(model_path=str(model), **settings)
    runtime = RuntimeManager(adapter)
    telemetry = TelemetryCollector(interval_s=0.5)
    runner = BenchmarkRunner(adapter, telemetry, None)
    manifest = await adapter.probe()
    missing = [arg for arg in config.extra_args if arg.startswith("--") and arg not in manifest.verified_flags]
    if missing:
        raise ValueError(f"unsupported research controls: {missing}")
    expected = {} if native else {k: t.stored_bytes for k, t in read_metadata(model).tensors.items()}
    save(case_dir / "session.json", dict(case=args.case, block=args.block, mode=args.mode, settings=settings,
         protocol="inkling-handoff-v1", hardware=to_dict(scan()), python=platform.python_version(),
         model=str(model), executable=str(exe), backend=vars(manifest), workloads=WORKLOADS, repeats=REPEATS,
         executable_sha256=digest(exe), libraries={p.name: digest(p) for p in sorted(exe.parent.glob("*.dll"))}))
    with (case_dir / "telemetry.jsonl").open("x", encoding="utf8") as stream:
        sampling = asyncio.create_task(record_samples(telemetry, stream))
        await telemetry.start()
        try:
            start = time.time()
            loaded = await runtime.start(config, timeout_s=900)
            save(case_dir / "load.json", dict(result=loaded, start=start, end=time.time(),
                                              argv=adapter.build_launch_argv(config)))
            if not loaded["ok"]:
                return
            health = await adapter.health()
            telemetry.set_backend_pid(health["pid"])
            log, = case_dir.glob("*.log")
            evidence = native_host_evidence(read_log(log)) if native else load_evidence(read_log(log), expected)
            save(case_dir / "placement.json", evidence)
            if native:
                if not evidence["host_mode_seen"]:
                    return
            else:
                issues = list(evidence["errors"])
                if args.case == "auto" and evidence["fit"] != "success":
                    issues.append("automatic fitting did not succeed")
                if evidence["slots_and_context"] != [4, 4096]:
                    issues.append("server geometry differs from archived baseline")
                if evidence["context"] != ("4096", "4096", "4", "1", "1", "q8_0", "q8_0"):
                    issues.append("actual KV pool, slots, flash attention or KV types differ")
                if args.case != "auto" and evidence["cache"]:
                    active = evidence["cache"]
                    if active["context_budget_bytes"] != config.moe_cache_mib * 1048576 or (
                            config.moe_cache_mib and active["context_cpu_share"] != config.moe_cache_cpu_share):
                        issues.append("effective cache configuration differs from request")
                if args.mode == "profile" and not evidence["cuda_profile"]:
                    issues.append("CUDA observer missing")
                if issues:
                    save(case_dir / "ineligible-load.json", issues)
                    return
            fixture = await runner.check_answer(runtime.port)
            save(case_dir / "arithmetic.json", fixture)
            if not fixture["passed"]:
                return
            for prompt, target in WORKLOADS:
                for rep in range(REPEATS + 1):
                    trial = case_dir / f"p{prompt}-r{rep}"
                    trial.mkdir()
                    start = time.time()
                    offset = log.stat().st_size
                    request_failure = None
                    try:
                        result = await runner.one_run(runtime.port, prompt, target, salt=args.block * 100 + rep,
                                                      cache_prompt=None if native else False, capture_dir=trial)
                    except Exception as exc:
                        request_failure = exc
                        result = {"error": f"{type(exc).__name__}: {exc}"}
                    finish = time.time()
                    end = log.stat().st_size
                    with log.open("rb") as source:
                        source.seek(offset)
                        trace = source.read(end-offset).decode("utf8", "replace")
                    counters = profile_window(trace, evidence.get("cuda_profile", False)) if args.mode == "profile" else None
                    issues = trial_issues(result, target)
                    if counters is not None and (not counters["cpu_hook_seen"] or not counters["by_graph_size"]):
                        issues.append("incomplete native profile")
                    save(trial / "result.json", dict(warmup=rep == 0, repeat=rep, prompt_target=prompt, output_target=target,
                         utc_start=start, utc_end=finish, placement="../placement.json", telemetry_log="../telemetry.jsonl",
                         server_log="../" + log.name, log_byte_range=[offset, end], profile=counters, result=result,
                         trial_issues=issues, cohort="native-variant" if native else "gguf"))
                    if request_failure:
                        raise request_failure
        except Exception as exc:
            save(case_dir / "failure.json", {"type": type(exc).__name__, "detail": str(exc)})
            raise
        finally:
            await runtime.stop()
            await telemetry.stop()
            sampling.cancel()
            await asyncio.gather(sampling, return_exceptions=True)
            await adapter._client.aclose()
            # Keep full-file reads outside the timing windows.
            save(case_dir / "artifact.json", {"path": str(model), "bytes": model.stat().st_size, "sha256": digest(model)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-layers", type=int, default=49, choices=range(14, 50), metavar="14..49")
    parser.add_argument("--block", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--mode", choices=("timing", "profile"))
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = matrix(args.max_layers)
    if not args.execute:
        print(json.dumps(dict(block=args.block, order=schedule(cases, args.block), cases=cases,
                              salt_base=args.block*100, warmups=1, repeats=REPEATS, workloads=WORKLOADS), indent=2))
        return
    if args.case not in cases or not all((args.mode, args.executable, args.output)):
        parser.error("execution requires a listed case, mode, executable and output directory")
    if args.case == "ninfer-host" and args.mode == "profile":
        parser.error("native artifact has no matching source observer")
    asyncio.run(run(args, cases[args.case]))


if __name__ == "__main__":
    main()
