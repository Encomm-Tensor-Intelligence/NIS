"""Manual single-backend research session. Launches the model only when invoked."""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import time
import uuid
from pathlib import Path

from services.backends.base import RuntimeConfig
from services.backends.llamacpp import LlamaCppAdapter
from services.backends.ninfer import NInferAdapter
from services.control.runtime import RuntimeManager
from services.hardware.profiler import scan, to_dict
from services.performance.benchmarks import BenchmarkRunner
from services.telemetry.collector import TelemetryCollector


async def collect(args):
    spec = json.loads(args.spec.read_text(encoding="utf-8-sig"))
    model = Path(spec["model"]).resolve(strict=True)
    exe = Path(spec["executable"]).resolve(strict=True)
    adapters = {"llama.cpp": LlamaCppAdapter, "ninfer": NInferAdapter}
    adapter = adapters[spec["backend"]](exe)
    configs = spec["configs"]
    if not configs or spec["repeats"] < 1 or not spec["workloads"]:
        raise ValueError("provide configurations, workloads and positive repeats")
    run_dir = args.output / uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=False)
    print(run_dir.resolve(), flush=True)
    os.environ["NIS_LOG_DIR"] = str(run_dir.resolve())
    telemetry = TelemetryCollector()
    runtime = RuntimeManager(adapter)
    runner = BenchmarkRunner(adapter, telemetry, None)
    with (run_dir / "events.jsonl").open("x", encoding="utf8") as journal:
        def record(event, **fields):
            print(json.dumps({"event": event, "time": time.time(), **fields}, allow_nan=False),
                  file=journal, flush=True)

        record("session", spec=spec, hardware=to_dict(scan()), python=platform.python_version(),
               model=str(model), bytes=model.stat().st_size, protocol="handoff-greedy-retrieval-v2")
        manifest = await adapter.probe()
        record("backend", manifest=vars(manifest))
        await telemetry.start()
        try:
            for index, settings in enumerate(configs):
                config = RuntimeConfig(model_path=str(model), **settings)
                t0 = time.perf_counter()
                try:
                    start = await runtime.start(config)
                    record("load", index=index, config=settings, result=start,
                           seconds=time.perf_counter() - t0, argv=adapter.build_launch_argv(config))
                    if not start["ok"]:
                        continue
                    health = await adapter.health()
                    telemetry.set_backend_pid(health.get("pid"))
                    correctness = await runner.check_answer(runtime.port)
                    record("correctness", index=index, result=correctness)
                    if not correctness["passed"]:
                        continue
                    for w in spec["workloads"]:
                        for rep in range(spec["repeats"] + 1):
                            result = await runner.one_run(runtime.port, **w, salt=rep)
                            record("warmup" if rep == 0 else "trial", index=index, workload=w,
                                   repeat=rep, result=result)
                        if spec.get("repeat_prefix"):
                            result = await runner.one_run(runtime.port, **w, salt=spec["repeats"])
                            record("repeated_prompt", index=index, workload=w, result=result)
                except Exception as exc:
                    record("error", index=index, detail=f"{type(exc).__name__}: {exc}")
                finally:
                    await runtime.stop()
                    telemetry.set_backend_pid(None)
        finally:
            await telemetry.stop()
        # Hash after timing. Reading all weights first would warm the OS page cache.
        files = [model]
        import re
        shard = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", model.name, re.I)
        if shard:
            files = sorted(model.parent.glob(f"{shard[1]}-?????-of-{shard[2]}.gguf"))
        for path in files:
            with path.open("rb") as source:
                record("artifact_digest", file=str(path), sha256=hashlib.file_digest(source, "sha256").hexdigest())
        record("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="parent for a new unique run directory")
    asyncio.run(collect(parser.parse_args()))
