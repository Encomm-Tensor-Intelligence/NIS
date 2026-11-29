"""Control-plane integration tests: real FastAPI app + real planner/runner/tuner, fake backend.

A tiny OpenAI-compatible server stands in for llama-server. Its speed depends on
the configuration NIS launches it with, so the optimizer has something real to
find. Nothing here loads a model or touches the GPU.
"""
import asyncio
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from services.backends.base import (
    BackendAdapter, BackendManifest, CompatStatus, InspectResult, RuntimeConfig, TuningDimension, validate_common,
)
from services.backends.placement import parse_llamacpp_log
from services.control.db import DB
from services.control.jobs import JobRegistry
from services.control.runtime import RuntimeManager
from services.hub.downloads import DownloadManager
from services.hub.library import ModelLibrary
from services.backends.ninfer_convert import NinferConverter
from services.models.gguf import arch_of, read_metadata
from services.performance.benchmarks import BenchmarkRunner
from test_gguf import _make_minimal_gguf

MIB = 1 << 20
# Like the real engine, the stand-in issues a NEW key on every start: a caller that reads the
# key before starting the engine holds the previous instance's key and gets 401s.
SERVER: dict = {"sleep": 0.0, "prompt_ms": 120.0, "prompt_tokens": 200, "api_key": "test-key"}

fake_app = FastAPI()


def _authorized(request: Request) -> bool:
    return request.headers.get("authorization") == f'Bearer {SERVER["api_key"]}'


@fake_app.get("/health")
async def _health(request: Request):
    return {"status": "ok"} if _authorized(request) else JSONResponse({"error": "unauthorized"}, status_code=401)


@fake_app.get("/metrics")
async def _metrics(request: Request):
    if not _authorized(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    return JSONResponse({"llama_kv_cache_used_cells{slot=\"0\"}": "0.0"})


@fake_app.post("/v1/chat/completions")
async def _chat(request: Request):
    if not _authorized(request):
        return JSONResponse({"error": {"message": "unauthorized"}}, status_code=401)
    body = await request.json()
    text = " ".join(str(m.get("content") or "") for m in body.get("messages", []))
    code = re.search(r"NIS-\d{6}", text)
    max_tokens = int(body.get("max_tokens") or 16)
    # Tests fix the reported count (200). The UI harness can ask for an engine-like count instead:
    # a real engine counts the prompt itself, so a "1024-token" prompt is reported near, not at, 1024.
    prompt_n = (max(1, round(len(text.split()) * 1.85)) if SERVER.get("count_prompt_words")
                else SERVER["prompt_tokens"])

    def timings(n):
        return {"prompt_n": prompt_n, "prompt_ms": SERVER["prompt_ms"], "cache_n": 0, "predicted_n": n,
                "predicted_ms": n * SERVER["sleep"] * 1000.0,
                "prompt_per_second": 1000.0 * prompt_n / SERVER["prompt_ms"],
                "predicted_per_second": None}

    if not body.get("stream"):
        content = "43" if "17 + 26" in text else (f"Code {code[0]}." if code else "ok")
        return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_n, "completion_tokens": len(content.split())},
                "timings": timings(len(content.split()))}

    pieces = ([f"Handoff code {code[0]}. "] + ["shipment awaits review. "] * (max_tokens - 1)) if code \
        else ["word "] * max_tokens
    # Token accounting (usage.completion_tokens) is what the runner scores against the output target.
    # Streaming every one of 256 tokens costs ~1.3 ms of event-loop overhead each on Windows, so the
    # fake streams a short prefix and reports the full count.
    streamed = pieces[:16]

    async def gen():
        for piece in streamed:
            await asyncio.sleep(SERVER["sleep"])
            yield "data: " + json.dumps({"choices": [{"delta": {"content": piece}, "finish_reason": None}]}) + "\n\n"
        yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}],
                                     "usage": {"prompt_tokens": prompt_n, "completion_tokens": len(pieces)},
                                     "timings": timings(len(pieces))}) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


def _serve(port: int):
    import uvicorn
    config = uvicorn.Config(fake_app, host="127.0.0.1", port=port, log_level="critical", lifespan="off")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.time() + 10
    while time.time() < deadline and not server.started:
        time.sleep(0.01)
    assert server.started, "fake backend did not start"
    return server


# Synthetic llama-server load log in the format strings of the pinned revision.
LOAD_LOG = [
    "0.00.001.000 I srv  llama_server: initializing ...",
    "0.01.100.000 I load_tensors: offloading output layer to GPU",
    "0.01.100.100 I load_tensors: offloading 27 repeating layers to GPU",
    "0.01.100.200 I load_tensors: offloaded 28/29 layers to GPU",
    "0.01.101.000 I load_tensors:           CUDA0 model buffer size =    469.16 MiB",
    "0.01.101.100 I load_tensors:             CPU model buffer size =    135.40 MiB",
    "0.02.000.000 I llama_kv_cache:        CUDA0 KV buffer size =    112.00 MiB",
    "0.02.100.000 I llama_context:          CUDA0 compute buffer size =    208.00 MiB",
    "0.02.100.500 I llama_context: n_ctx                 = 1024",
    "0.02.100.600 I llama_context: n_ubatch              = 512",
    "0.03.000.000 I srv  server_run_i: model loaded",
]


class FakeAdapter(BackendAdapter):
    """Stands in for llama.cpp: same contract, speed driven by the launched configuration."""
    backend_id = "llama.cpp"

    def __init__(self, exe: Path):
        self.exe = Path(exe)
        self.manifest = BackendManifest(backend_id=self.backend_id, formats=["gguf"], modalities=["text"],
                                        executable_version="fake-b1", build="1", executable_sha256="f" * 64)
        self.manifest.verified_flags_verified_at = "now"
        self.server = None
        self.alive_flag = False
        self.config: RuntimeConfig | None = None
        self.loads: list[RuntimeConfig] = []
        self.key = SERVER["api_key"]                          # the key of the engine started last (none yet)
        self.verified: set[str] = set()
        self.evidence = None

    async def probe(self):
        return self.manifest

    async def inspect_model(self, path):
        arch = arch_of(read_metadata(path).kv)
        status = CompatStatus.VERIFIED_LOCALLY if arch in self.verified else CompatStatus.SUPPORTED_UNTESTED
        return InspectResult(True, status, f"arch {arch}", arch=arch)

    def arch_verified(self, arch):
        return arch in self.verified

    def arch_support(self, arch):
        # The real adapter reads the installed engine's library; the stand-in only knows its own.
        return {"level": "verified" if arch in self.verified else "builtin", "builtin_source": "test double"}

    def note_verified_arch(self, arch):
        if arch:
            self.verified.add(arch)

    async def validate_config(self, config):
        problems = validate_common(config)
        return (not problems, problems)

    def running_command(self):
        return None, self.build_launch_argv(self.config)

    def build_launch_argv(self, config):
        return ["llama-server.exe", "-m", config.model_path, "--api-key", self.key]

    def auth_headers(self):
        return {"Authorization": f"Bearer {self.key}"}

    async def start(self, config, port):
        await self.stop()
        self.config, self.port = config, port
        self.key = f"test-key-{secrets.token_hex(6)}"          # new for this engine instance
        SERVER["api_key"] = self.key
        self.loads.append(config)
        # On this pretend machine flash attention triples prefill speed. The difference is carried
        # by the timings the backend reports (as with the real server's own measurements): Windows
        # timers resolve to ~15.6 ms, so wall-clock sleeps cannot make sub-millisecond distinctions.
        SERVER["sleep"] = 0.0
        SERVER["prompt_ms"] = 40.0 if config.flash_attn == "on" else 120.0
        self.server = _serve(port)
        self.alive_flag = True

    async def wait_ready(self, timeout_s=300):
        return True

    def alive(self):
        return self.alive_flag

    async def health(self):
        return {"ready": self.alive_flag, "pid": None, "state": "ok" if self.alive_flag else "exited", "port": self.port}

    async def stop(self, graceful=True):
        self.alive_flag = False
        if self.server is not None:
            self.server.should_exit = True
            self.server = None

    def _log_lines(self):
        # The engine reports the context it actually granted. A static log would claim
        # 1024 while the search asks for 2048 — and the placement/context verification
        # (which reads this report) would rightly refuse every trial.
        ctx = self.config.context_tokens if self.config else 1024
        return [line.replace("n_ctx                 = 1024", f"n_ctx                 = {ctx}")
                for line in LOAD_LOG]

    async def tail_logs(self, n=100):
        return self._log_lines()[-n:]

    async def measured_placement(self):
        return parse_llamacpp_log(self._log_lines())

    async def stream_completion(self, payload):  # pragma: no cover - the proxy talks HTTP directly
        raise NotImplementedError

    def tuning_dimensions(self):
        return [TuningDimension(k, k, True, "int") for k in
                ("context_tokens", "gpu_layers", "threads", "load_mode", "moe_cache_mib")] + [
            TuningDimension("cpu_moe", "cpu_moe", True, "bool"),
            TuningDimension("flash_attn", "flash_attn", True, "enum"),
            TuningDimension("kv_k", "kv_k", True, "enum")]

    async def parse_metrics(self):
        return {"kv_cache_used_cells": [{"labels": "x", "value": 0.0}]}


def make_model(tmp_path: Path) -> Path:
    tensors = [("token_embd.weight", [64, 256], 0, 64 * 256 * 4)]
    for block in range(4):
        tensors += [(f"blk.{block}.attn_q.weight", [256, 256], 0, 256 * 256 * 4),
                    (f"blk.{block}.ffn_up.weight", [256, 512], 0, 256 * 512 * 4),
                    (f"blk.{block}.ffn_down.weight", [512, 256], 0, 256 * 512 * 4)]
    meta = {"general.architecture": "fixture", "fixture.block_count": 4, "fixture.context_length": 8192,
            "fixture.embedding_length": 256, "fixture.attention.head_count": 4,
            "fixture.attention.head_count_kv": 2, "fixture.attention.key_length": 64,
            "fixture.attention.value_length": 64}
    return _make_minimal_gguf(tmp_path / "Fixture-1B-Q8_0.gguf", meta, tensors=tensors)


@pytest.fixture()
def control(tmp_path, monkeypatch):
    import services.control.main as control
    db = DB(tmp_path / "state.sqlite3")
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")
    adapter = FakeAdapter(exe)
    monkeypatch.setattr(control, "db", db)
    monkeypatch.setattr(control, "BACKEND_EXE", str(exe))
    monkeypatch.setattr(control, "downloads", DownloadManager(db, tmp_path / "models"))
    monkeypatch.setattr(control, "library", ModelLibrary(db))
    monkeypatch.setattr(control, "converter", NinferConverter(db, tmp_path))
    monkeypatch.setattr(control, "jobs", JobRegistry())
    monkeypatch.setattr(control, "runtime", RuntimeManager(adapter))
    monkeypatch.setattr(control, "runner", BenchmarkRunner(adapter, control.telemetry, db))
    control.runner.monitor = control.inference
    control.runner.on_correct = control._mark_verified
    def _resolve_adapter(backend_id):
        # Phase 21: the double stands in for llama.cpp only; other engines answer
        # fail-closed, exactly as the real resolver does for engines it cannot resolve.
        if backend_id not in ("llama.cpp", "llamacpp"):
            raise control.HTTPException(409, f"{backend_id} is not installed in this test")
        return adapter
    monkeypatch.setattr(control, "resolve_adapter", _resolve_adapter)
    monkeypatch.setattr(control, "get_adapter", lambda: adapter)
    monkeypatch.setattr(control, "find_ninfer_exe", lambda: None)
    monkeypatch.setattr(control, "evidence_identity", lambda art, ad: "research-v1-fixture")
    monkeypatch.setattr(control, "resource_band", lambda: [16, 28])
    monkeypatch.setattr(control, "live_memory", _live_memory)
    monkeypatch.setattr(control, "_state", {
        "adapter": adapter, "ninfer_adapter": None, "hardware": {"gpus": [{"name": "Fixture GPU", "vram_total_mib": 8192}]},
        "hardware_fingerprint": "hw-fixture", "optimize_jobs": {}, "bench_progress": {}, "backend_installs": {},
        "toolchain": {"nvcc": None, "msvc": None, "python_310_plus": True, "git": None, "pythons": []},
    })
    control._INSPECT_CACHE.clear()
    model = make_model(tmp_path)
    art_id = control.register_artifact(model, source="import")
    # The client context keeps ONE event loop alive for the whole test (and runs the app's
    # lifespan). Without it every request gets a throwaway loop and background jobs are
    # cancelled the moment the request that started them returns.
    with TestClient(control.app) as client:
        yield SimpleNamespace(mod=control, db=db, adapter=adapter, art_id=art_id, model=model, tmp=tmp_path, client=client)
        control.runtime.state = "idle"


async def _live_memory():
    return 7000, 16000


def _await_job(control, kind: str, job_id: str, timeout: float = 60.0) -> dict:
    record = control.jobs.find(job_id)
    deadline = time.time() + timeout
    while time.time() < deadline and not record["task"].done():
        time.sleep(0.02)
    assert record["task"].done(), f"{kind} job did not finish"
    return record["task"].result()


# ------------------------------------------------------------------ estimator
def test_estimate_uses_planner_and_refuses_bogus_settings(control):
    r = control.client.post("/api/estimate", json={"artifact_id": control.art_id, "context_capacity_tokens": 8192,
                                                   "planned_prompt_tokens": 2048, "settings": {"gpu_layers": 2}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["can_run"] is True and body["provenance"] == "uncalibrated"
    assert body["predictions"]["decode_tps"] is None            # no benchmark yet: never a made-up number
    assert body["hardware"]["provenance"].startswith("MEASURED")
    plan = body["memory_plan"]
    # -ngl 2 is the output layer plus the last block: blocks 0..2 stay on the host.
    assert plan["summary"]["weight_placement"]["gpu_block_first_index"] == 3
    assert plan["components"]["weights_cpu_layers_ram_mib"] > 0
    # 2 KiB of KV per token x 20M tokens ≈ 39 GiB: far beyond the card, and the verdict must say why.
    huge = control.client.post("/api/estimate", json={"artifact_id": control.art_id, "context_capacity_tokens": 20_000_000}).json()
    assert huge["can_run"] is False and huge["memory_plan"]["limiting_factor"] == "dedicated_vram"
    assert any("VRAM" in w for w in huge["warnings"])


# ------------------------------------------------------------------ one-click optimize
def test_auto_optimize_finds_verifies_saves_and_reuses(control):
    c = control.mod
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "objective": "prefill",
                                                         "context_tokens": 2048})
    assert started.status_code == 200, started.text
    job_id = started.json()["optimize_id"]
    result = _await_job(c, "optimizer", job_id)
    assert result["ok"], result
    labels = [e["label"] for e in result["events"]]
    for stage in ("Inspecting", "Preparing", "Planning", "Benchmarking", "Validating", "Selecting", "Saving"):
        assert stage in labels, stage
    assert labels.index("Preparing") < labels.index("Planning") < labels.index("Validating") < labels.index("Saving")
    # The pretend machine is faster with flash attention: the search must have found it.
    assert result["winner"]["config"]["flash_attn"] == "on", result["winner"]["config"]
    assert result["winner"]["verified"] is True and result["conclusion"] == "candidate-wins"
    assert result["winner"]["repeats_ok"] == 3
    assert result["baseline"]["config"]["flash_attn"] != "on"
    gain = result["uncertainty"]["challengers"][0]["median_gain_pct"]
    assert gain and gain > 10
    assert result["winner"]["measured_placement"]["device_total_mib"] == pytest.approx(469.16 + 112 + 208, abs=0.01)
    assert result["coverage"]["backends_tested"] == ["llama.cpp"]

    profile = c.db.query("SELECT * FROM profiles")
    assert len(profile) == 1 and profile[0]["recommended"] == 1 and profile[0]["validation_state"] == "validated"
    assert profile[0]["conclusion"] == "candidate-wins" and json.loads(profile[0]["uncertainty"])["challengers"]
    bench = c.db.query("SELECT * FROM benchmarks WHERE source='optimizer' AND provenance='verified-workload'")
    assert len(bench) == 1 and bench[0]["fingerprint"] == "research-v1-fixture"
    # Every screened trial is persisted too, tagged with the job that measured it (Phase 12).
    trials = c.db.query("SELECT * FROM benchmarks WHERE source='optimizer' AND provenance='trial'")
    assert trials and all(t["job_id"] == job_id for t in trials)
    runs = c.db.query("SELECT * FROM opt_runs")
    assert len(runs) == 1 and runs[0]["status"] in ("COMPLETED_WITH_WINNER", "COMPLETED_BASELINE_RETAINED")
    assert runs[0]["winner_profile_id"] == profile[0]["id"]
    # The runtime is released and the architecture is now verified on this "machine".
    assert c.runtime.state == "idle" and c.jobs.running_exclusive() == []
    assert control.adapter.verified == {"fixture"}
    listed = control.client.get("/api/models/local").json()[0]
    assert listed["compat"]["llama.cpp"]["status"] == "VERIFIED_LOCALLY"
    assert listed["profile"]["id"] == result["profile_id"]            # My Models card picks it up

    # Same identity, same free memory: the second run reuses the measurement instead of re-running.
    again = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "objective": "prefill",
                                                       "context_tokens": 2048})
    second = _await_job(c, "optimizer", again.json()["optimize_id"])
    assert second["reused"] is True and second["profile_id"] == result["profile_id"]
    assert len(c.db.query("SELECT * FROM profiles")) == 1
    # An explicit refresh re-measures even when evidence exists.
    refresh = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "objective": "prefill",
                                                         "context_tokens": 2048, "refresh": True})
    challenged = _await_job(c, "optimizer", refresh.json()["optimize_id"])
    assert challenged.get("reused") is not True and challenged["ok"]
    assert challenged["reference_source"] == "saved incumbent"
    assert challenged["baseline"]["config"] == result["winner"]["config"]
    assert challenged["profile_id"] == result["profile_id"]
    assert c.db.query("SELECT * FROM profiles") == profile
    records = control.client.get(f"/api/optimize/{job_id}/repeats?limit=500").json()["repeats"]
    verified = [r for r in records if r["evidence"]["stage"] == "verify_reference"]
    assert [r["repeat_no"] for r in verified] == [1, 2, 3]
    assert all(Path(r["evidence"]["launch"]["model_path"]) == control.model for r in verified)


def test_server_objective_verifies_each_request_and_restores_parallel_slots(control):
    response = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                   "objective": "server", "context_tokens": 4096, "concurrency": 2})
    result = _await_job(control.mod, "optimizer", response.json()["job_id"])
    assert result["ok"], result.get("detail")
    winner = result["winner"]
    assert winner["server_tps"] > 0 and winner["repeats_ok"] == 3
    for burst in winner["trials"]:
        assert len(burst["requests"]) == 2 and all(r["retrieval_passed"] for r in burst["requests"])
    assert control.client.post(f"/api/profiles/{result['profile_id']}/apply").json()["ok"]
    assert control.mod.runtime.applied["parallel_slots"] == 2


def test_optimize_refuses_to_run_while_runtime_is_owned_and_can_cancel(control):
    c = control.mod
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "objective": "prefill",
                                                         "context_tokens": 2048})
    job_id = started.json()["optimize_id"]
    blocked = control.client.post("/api/runtime/start", json={"artifact_id": control.art_id})
    assert blocked.status_code == 409 and "optimizer" in blocked.json()["detail"]
    chat = control.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert chat.status_code == 409
    control.client.post(f"/api/optimize/{job_id}/cancel")
    result = _await_job(c, "optimizer", job_id)
    assert result["ok"] is False and result["reason"] == "canceled"
    assert c.runtime.state == "idle"
    assert c.db.query("SELECT * FROM profiles") == []


# ------------------------------------------------------------------ apply, run, chat
def test_apply_profile_runs_saved_settings_and_proxy_reports_measured_metrics(control):
    c = control.mod
    c.db.recommend(dict(
        id="p1", name="opt", artifact_id=control.art_id, backend_id="llama.cpp", backend_build="1",
        config_json=json.dumps({"gpu_layers": 2, "flash_attn": "on", "load_mode": "none"}), fingerprint="research-v1-fixture",
        objective="speed", created_at="t", updated_at="t", validation_state="validated", recommended=1,
        decode_tps=12.5, prefill_tps=900.0, ttft_ms=80.0, tested_ctx=4096, workload="{}"), None)
    applied = control.client.post("/api/profiles/p1/apply")
    assert applied.status_code == 200, applied.text
    assert applied.json()["ok"] and applied.json()["config"]["flash_attn"] == "on"
    assert applied.json()["config"]["gpu_layers"] == 2 and applied.json()["config"]["context_tokens"] == 4096
    status = control.client.get("/api/runtime/status").json()
    assert status["state"] == "ready" and status["measured_placement"]["weights_device_mib"] == pytest.approx(469.16)
    assert status["predicted_placement"]["summary"]["weight_placement"]["gpu_block_first_index"] == 3

    # Streaming chat passes through untouched (one [DONE]) and is measured at the proxy.
    r = control.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}],
                                                          "stream": True, "max_tokens": 12})
    body = r.text
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert body.count("data: [DONE]") == 1 and body.count('"delta"') == 13
    live = control.client.get("/api/inference/current").json()
    last = live["last_request"]
    assert last["pieces"] == 12 and last["decode_tps"] and last["backend"]["prefill_tps"] == pytest.approx(5000.0)
    assert last["provenance"]["backend"].startswith("MEASURED")
    non_stream = control.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "What is 17 + 26?"}]})
    assert non_stream.status_code == 200 and non_stream.json()["choices"][0]["message"]["content"] == "43"
    assert control.client.get("/v1/models").json()["data"][0]["meta"]["model"] == "Fixture-1B-Q8_0.gguf"
    # Settings that do not exist are refused before any load.
    bad = control.client.post("/api/runtime/start", json={"artifact_id": control.art_id, "n_gpu_layerz": 5})
    assert bad.status_code == 422 and "n_gpu_layerz" in bad.text
    assert control.client.post("/api/runtime/stop").json()["ok"]


def test_crashed_backend_is_reported_and_chat_returns_503(control):
    c = control.mod
    assert control.client.post("/api/runtime/start", json={"artifact_id": control.art_id, "gpu_layers": None}).status_code == 200
    control.adapter.alive_flag = False        # the process died behind our back
    status = control.client.get("/api/runtime/status").json()
    assert status["state"] == "error" and "exited" in status["detail"]
    chat = control.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert chat.status_code == 503


# ------------------------------------------------------------------ jobs and gating
def test_background_jobs_do_not_block_the_runtime(control, monkeypatch):
    c = control.mod
    folder = control.tmp / "library"
    folder.mkdir()
    (folder / "b.gguf").write_bytes(control.model.read_bytes())
    row = c.library.add_folder(str(folder))
    started = control.client.post(f"/api/library/folders/{row['id']}/scan")
    assert started.status_code == 200
    deadline = time.time() + 5
    while "scan-" + row["id"] in c.jobs.running_background() and time.time() < deadline:
        time.sleep(0.01)
    found = c.db.query("SELECT local_path FROM model_artifacts WHERE folder_id=?", (row["id"],))
    assert len(found) == 1
    assert control.client.post("/api/runtime/start", json={"artifact_id": control.art_id}).status_code == 200   # never blocked
    assert control.client.post("/api/library/scan/scan-all/cancel").status_code == 404     # nothing is running
    started = control.client.post("/api/library/scan-all")
    assert started.status_code == 200
    deadline = time.time() + 5
    while "scan-all" in c.jobs.running_background() and time.time() < deadline:
        time.sleep(0.01)
    progress = control.client.get("/api/library/scan/scan-all/progress").json()
    assert progress["status"] == "done" and progress["total"] == 1 and progress["scans"][0]["status"] == "done"


def test_benchmark_records_measured_peaks_and_identity(control):
    c = control.mod
    started = control.client.post("/api/benchmarks", json={
        "artifact_id": control.art_id, "backend_id": "llama.cpp", "context_tokens": 2048, "repeats": 2,
        "config": {"flash_attn": "on"}, "workloads": [{"prompt_tokens": 128, "output_tokens": 16}]})
    assert started.status_code == 200, started.text
    _await_job(c, "benchmark", started.json()["benchmark_id"])
    status = control.client.get(f"/api/benchmarks/{started.json()['benchmark_id']}").json()
    assert status["status"] == "done", status
    row = status["results"][0]
    assert row["prefill_tps"] == pytest.approx(5000.0) and row["quality_ok"] and row["repeats_ok"] == 2
    stored = c.db.query("SELECT * FROM benchmarks")
    assert stored[0]["hardware_fingerprint"] == "hw-fixture" and stored[0]["source"] == "benchmark"
    # With a measurement for exactly these settings, the estimator becomes calibrated with a range.
    # Ask for the measured fill (200 prompt tokens): a single calibration point supports no extrapolation.
    est = control.client.post("/api/estimate", json={"artifact_id": control.art_id, "context_capacity_tokens": 2048,
                                                     "planned_prompt_tokens": 200, "settings": {"flash_attn": "on"}}).json()
    # The fake reports prefill but streams its tokens faster than the clock resolves, so decode is
    # honestly unavailable while the measured prefill is still used.
    assert est["provenance"] == "calibrated" and est["predictions"]["prefill_tps"] == pytest.approx(5000.0)
    assert est["predictions"]["peak_vram_mib"] is not None            # from the plan until a peak is measured
    assert est["ranges"]["prefill_tps"]["provenance"] == "measured"
    other = control.client.post("/api/estimate", json={"artifact_id": control.art_id, "context_capacity_tokens": 2048,
                                                       "planned_prompt_tokens": 128, "settings": {"flash_attn": "off"}}).json()
    assert other["provenance"] == "uncalibrated"                # nothing measured for exactly those settings
    # The settings screen spells "leave it to the engine" as "auto" and sends unset knobs as null,
    # where the engine default is None. Both spellings must match what was measured, or a model's
    # own saved best settings would read "cannot be predicted".
    screen = control.client.post("/api/estimate", json={"artifact_id": control.art_id, "context_capacity_tokens": 2048,
                                                        "planned_prompt_tokens": 200,
                                                        "settings": {"flash_attn": "on", "kv_k": "auto", "kv_v": "auto",
                                                                     "load_mode": "auto", "threads": None, "ubatch": None,
                                                                     "gpu_layers": 999}}).json()
    assert screen["provenance"] == "calibrated" and screen["predictions"]["prefill_tps"] == pytest.approx(5000.0)
    auto_fit = control.client.post("/api/estimate", json={"artifact_id": control.art_id, "context_capacity_tokens": 2048,
                                                          "planned_prompt_tokens": 200,
                                                          "settings": {"flash_attn": "on", "gpu_layers": None}}).json()
    assert auto_fit["provenance"] == "uncalibrated"            # automatic placement is not the measured "all layers"
    short = control.client.post("/api/estimate", json={"artifact_id": control.art_id, "context_capacity_tokens": 2048,
                                                       "planned_prompt_tokens": 128, "settings": {"flash_attn": "on"}}).json()
    assert short["provenance"] == "uncalibrated" and short["predictions"]["prefill_tps"] is None   # no guessing beyond the data


# ------------------------------------------------------------------ library, downloads, settings
def test_remove_model_forgets_by_default_and_never_deletes_user_files(control):
    c = control.mod
    before = control.model.read_bytes()
    gone = control.client.delete(f"/api/models/local/{control.art_id}")
    assert gone.status_code == 200 and gone.json()["file_deleted"] is False
    assert control.model.read_bytes() == before
    forced = control.client.delete(f"/api/models/local/{control.art_id}?delete_file=true")
    assert forced.status_code == 404                                   # already forgotten
    again = c.register_artifact(control.model, source="discovered")
    forced = control.client.delete(f"/api/models/local/{again}?delete_file=true")
    assert forced.json()["file_deleted"] is False and "not downloaded by NIS" in forced.json()["reason"]
    assert control.model.exists()


def test_download_dir_is_saved_and_typed_paths_create_nothing(control):
    target = control.tmp / "typed" / "sub"
    free = control.client.get("/api/library/disk-free", params={"path": str(target / "more")})
    assert free.status_code == 200 and free.json()["exists"] is False and not target.exists()
    saved = control.client.post("/api/library/download-dir", json={"path": str(target)})
    assert saved.status_code == 200 and saved.json()["free_gib"] is not None     # used to raise NameError: psutil
    assert target.is_dir() and control.client.get("/api/library/folders").json()["download_dir"] == str(target.resolve())


def test_maya_status_is_evidence_not_a_hardcoded_verdict(control):
    entry = next(b for b in control.client.get("/api/backends").json() if b["backend_id"] == "maya")
    assert entry["status"] == "ATTACH_ONLY" and entry["managed"] is False
    assert entry["build_prerequisites"]["all_present"] is False and entry["build_note"]
    control.client.post("/api/backends/maya/install")                          # nothing to install
    assert control.client.post("/api/backends/maya/install").status_code == 409
    # Diagnostics describe what was measured on this machine, never a canned capability table.
    diag = control.client.get("/api/diagnostics/export")
    assert diag.status_code == 200, diag.text
    body = diag.json()
    assert {b["backend_id"] for b in body["backends"]} == {"llama.cpp", "ninfer", "maya"}
    assert body["backend_active"]["id"] == "llama.cpp" and body["hardware_fingerprint"] == "hw-fixture"
    assert "local_path" not in json.dumps(body["models"])                       # paths are not exported
    settings = control.client.get("/api/settings")
    assert settings.status_code == 200 and settings.json()["evidence_ttl_hours"] == 24
    assert control.client.post("/api/settings", json={"evidence_ttl_hours": 0}).status_code == 422
    assert control.client.post("/api/settings", json={"evidence_ttl_hours": 48}).json()["evidence_ttl_hours"] == 48


def test_measured_placement_is_kept_and_compared_with_the_plan(control):
    c = control.mod
    assert control.client.post("/api/runtime/start", json={"artifact_id": control.art_id, "gpu_layers": 999}).status_code == 200
    control.client.get("/api/runtime/status")                                   # first poll reads the load report
    status = control.client.get("/api/runtime/status").json()
    measured = status["measured_placement"]
    assert measured["offloaded_layers"] == 28 and measured["weights_device_mib"] == pytest.approx(469.16)
    gap = status["planner_gap"]
    # The fixture model really has ~2 MiB of weights; the pretend backend reports 469 MiB, so the
    # planner is shown to have under-estimated by a wide margin rather than silently disagreeing.
    assert gap["device_weights"]["accuracy"] == "planner under-estimated" and gap["device_weights"]["delta_pct"] > 1000
    saved = c.db.get_json(f"measured_placement:llama.cpp:{control.art_id}")
    assert saved["offloaded_layers"] == 28 and saved["config"]["gpu_layers"] == 999
    assert saved["planner_gap"]["kv_cache"]["measured_mib"] == 112.0
    assert control.client.get("/api/runtime/status").json()["planner_gap"] == gap   # saved once per load


def test_loopback_guard_rejects_cross_site_and_foreign_hosts(control):
    for headers in ({"Origin": "https://evil.example"}, {"Host": "evil.example:7331"},
                    {"sec-fetch-site": "cross-site"}):
        r = control.client.post("/api/library/download-dir", json={"path": str(control.tmp / "x")}, headers=headers)
        assert r.status_code == 403, headers
        assert not (control.tmp / "x").exists()                                # rejected before any side effect
    own = control.client.post("/api/library/availability/refresh", headers={"Origin": "http://127.0.0.1:7331"})
    assert own.status_code == 200                                          # loopback origins are allowed through


def test_vision_projector_is_an_accessory_and_can_never_be_run(control):
    c = control.mod
    projector = _make_minimal_gguf(control.tmp / "mmproj-Fixture-F16.gguf", {"general.architecture": "clip"},
                                   tensors=[("v.patch_embd.weight", [4, 4], 0, 64)])
    aid = c.register_artifact(projector, source="import")
    assert c.db.query("SELECT artifact_kind FROM model_artifacts WHERE id = ?", (aid,))[0]["artifact_kind"] == "mmproj"
    listed = {m["id"]: m for m in control.client.get("/api/models/local").json()}
    assert listed[aid]["artifact_kind"] == "mmproj"
    assert listed[aid]["compat"]["llama.cpp"]["status"] == "ACCESSORY" and "vision projector" in listed[aid]["compat"]["llama.cpp"]["reason"]
    assert listed[control.art_id]["compat"]["llama.cpp"]["status"] == "SUPPORTED_UNTESTED"  # the model beside it is unaffected
    for call in (lambda: control.client.post("/api/runtime/start", json={"artifact_id": aid}),
                 lambda: control.client.post("/api/optimize", json={"artifact_id": aid}),
                 lambda: control.client.post("/api/benchmarks", json={"artifact_id": aid}),
                 lambda: control.client.post("/api/competition", json={"artifact_id": control.art_id, "artifacts_by_backend": {"llama.cpp": aid}})):
        r = call()
        assert r.status_code == 422 and "vision projector" in r.text, (r.status_code, r.text)
    # No profile can be created for a projector through the API; a stale record that names one is still refused.
    c.db.exec("INSERT INTO profiles(id,name,artifact_id,backend_id,config_json,fingerprint,objective,created_at,updated_at,"
              "validation_state) VALUES(?,?,?,?,?,?,?,?,?,?)",
              ("stale", "stale", aid, "llama.cpp", "{}", "research-v1-fixture", "decode", "2026-01-01", "2026-01-01", "validated"))
    r = control.client.post(f"/api/profiles/stale/apply")
    assert r.status_code == 422 and "vision projector" in r.text
    assert control.adapter.loads == []                                  # nothing was ever started
    assert projector.is_file()


def test_health_carries_the_instance_banner(control, monkeypatch):
    assert control.client.get("/api/health").json()["banner"] is None       # a normal install claims nothing extra
    monkeypatch.setattr(control.mod, "BANNER", "TEST INSTANCE - stand-in engine")
    assert control.client.get("/api/health").json()["banner"] == "TEST INSTANCE - stand-in engine"


def test_verified_here_means_this_file_ran_not_just_its_architecture(control):
    c = control.mod
    def chip():
        return {m["id"]: m for m in control.client.get("/api/models/local").json()}[control.art_id]["compat"]["llama.cpp"]
    assert chip()["status"] == "SUPPORTED_UNTESTED"
    control.adapter.verified.add("fixture")                    # another file of this architecture ran here
    assert chip()["status"] == "SUPPORTED_UNTESTED" and "other models" in chip()["reason"]
    control.adapter.verified.discard("fixture")
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,"
              "quality_ok,started_at,finished_at,provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
              ("oldengine", control.art_id, "llama.cpp", "b00000", "{}", "{}", "x", 1, "t", "t", "measured"))
    assert chip()["status"] == "SUPPORTED_UNTESTED"             # evidence from another engine build does not carry over
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,"
              "quality_ok,started_at,finished_at,provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
              ("thisone", control.art_id, "llama.cpp", "1", "{}", "{}", "x", 1, "t", "t", "measured"))
    assert chip()["status"] == "VERIFIED_LOCALLY" and "this exact file" in chip()["reason"]
    assert control.client.get(f"/api/models/{control.art_id}/compat").json()["compat"]["llama.cpp"]["status"] == "VERIFIED_LOCALLY"


def test_shutdown_endpoint_stops_the_server_cleanly(control):
    c = control.mod
    class Server:
        should_exit = False
    server = Server()
    c._server = server                                   # normally set by serve()
    r = control.client.post("/api/shutdown")
    assert r.status_code == 200 and r.json() == {"ok": True, "stopping": True}
    deadline = time.time() + 3                            # the reply goes out first, the stop follows
    while not server.should_exit and time.time() < deadline:
        time.sleep(0.02)
    assert server.should_exit is True
    c._server = None


def test_parent_watch_stops_the_control_plane_only_when_the_shell_asked(control, monkeypatch):
    import psutil
    c = control.mod
    monkeypatch.setattr(c, "_WATCH_INTERVAL_S", 0.02)
    alive = {"parent": True}
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(is_running=lambda: alive["parent"]))

    class Server:
        should_exit = False
    by_hand = Server()
    monkeypatch.delenv("NIS_PARENT_WATCH", raising=False)
    c._watch_parent(by_hand)                              # started by hand: never watched, never stopped
    assert not any(t.name == "nis-parent-watch" for t in threading.enumerate())

    monkeypatch.setenv("NIS_PARENT_WATCH", "1")
    monkeypatch.setenv("NIS_PARENT_PID", "4242")         # the shell names itself: its launcher is not watched
    watched = []
    monkeypatch.setattr(psutil, "Process", lambda pid: watched.append(pid) or
                        SimpleNamespace(is_running=lambda: alive["parent"]))
    owned = Server()
    c._watch_parent(owned)
    assert watched == [4242]
    time.sleep(0.15)
    assert owned.should_exit is False                    # the shell is still there
    alive["parent"] = False                               # the shell crashed or was killed
    deadline = time.time() + 3
    while not owned.should_exit and time.time() < deadline:
        time.sleep(0.02)
    assert owned.should_exit is True
    deadline = time.time() + 2                            # and the watch thread ends with it
    while any(t.name == "nis-parent-watch" and t.is_alive() for t in threading.enumerate())             and time.time() < deadline:
        time.sleep(0.02)
    assert not any(t.name == "nis-parent-watch" and t.is_alive() for t in threading.enumerate())
    assert by_hand.should_exit is False


# ------------------------------------------------------------------ the whole journey, before and after download
def test_from_search_to_verified_optimum_through_a_reused_download(control, monkeypatch):
    """Search -> check before download -> recommended version -> download folder -> reuse of the
    file -> My Models -> the predicted configuration seeds Auto Optimize -> a verified winner
    -> run/chat -> the measurement feeds later predictions and the accuracy report.

    Runs on the stand-in engine: this proves the wiring, not real hardware performance.
    """
    c = control.mod
    repo, name = "acme/chain", "Fixture-1B-Q8_0.gguf"
    from tests.unit.test_preflight_api import FakeHub
    import hashlib
    model = read_metadata(control.model)
    digest = hashlib.sha256(control.model.read_bytes()).hexdigest()
    c._state["hardware"] = {                        # a GPU the cost model knows, so it can estimate
        "gpus": [{"name": "NVIDIA GeForce RTX 3070", "vram_total_mib": 8192, "vram_free_mib": 7000}],
        "cpu_physical_cores": 8, "cpu_logical_cores": 16, "ram_total_mib": 16000, "ram_available_mib": 12000}
    monkeypatch.setattr(c.catalog, "search_models", lambda **kw: [{"repo_id": repo, "downloads": 5}])
    monkeypatch.setattr(c.catalog, "model_detail", lambda repo_id, revision=None: {
        "repo_id": repo, "sha": "c" * 40, "gated": False, "private": False, "tags": [], "other_files": [],
        "gguf_files": [{"name": name, "size": control.model.stat().st_size, "lfs_sha256": digest, "quant": "Q8_0"}]})
    c.preflight.db = c.db
    c.preflight.inspector = FakeHub({name: model})
    c._repo_memo._data.clear()

    # 1-2. Search, then the repository's versions.
    found = control.client.get("/api/catalog/search", params={"q": "fixture"}).json()
    assert [r["repo_id"] for r in found["results"]] == [repo]
    # 3-5. Compatibility, estimated performance and the recommended version — before any download.
    pre = control.client.get(f"/api/catalog/models/{repo}/preflight", params={"context": 4096}).json()
    assert pre["stage"] == "PREDICTED" and pre["recommended"]["file"] == name
    v = pre["variants"][0]
    assert v["verdict"] == "GOOD FIT" and v["verdict_code"] == "SUPPORTED_GOOD_FIT"
    assert v["speed_provenance"] == "ANALYTICAL ESTIMATE" and v["decode_tps"]["low"] > 0
    predicted = v["config"]
    assert predicted["gpu_layers"] == 5 and predicted["threads"] == 8          # 4 blocks + the output layer
    assert v["metadata_confirmed"] is True
    # 6-7. A download folder is chosen; the identical file is already there, so it is reused.
    dest = control.tmp / "chosen" / "downloads"
    (dest / "acme__chain").mkdir(parents=True)
    import shutil
    shutil.copyfile(control.model, dest / "acme__chain" / name)
    dl = control.client.post("/api/downloads", json={"repo_id": repo, "file_name": name, "dest_dir": str(dest),
                                                     "sha256": digest, "kind": "gguf"})
    assert dl.status_code == 200, dl.text
    assert dl.json()["reused"] is True and "already in your library" in dl.json()["note"]
    aid = dl.json()["artifact"]["id"]
    assert aid == control.art_id                                     # the library's copy is reused: nothing downloaded
    # 8. It is in My Models, carrying the prediction and nothing verified yet.
    listed = next(m for m in control.client.get("/api/models/local").json() if m["id"] == aid)
    assert listed["predicted"]["status"] == "BEST PREDICTED" and listed["predicted"]["applicable"] is True
    assert listed["predicted"]["config"] == predicted and listed["profile"] is None
    # 9. Auto Optimize measures the predicted configuration first, as a candidate.
    started = control.client.post("/api/optimize", json={"artifact_id": aid, "context_tokens": 4096})
    assert started.status_code == 200, started.text
    job_id = started.json()["optimize_id"]
    tuner = c._state["optimize_jobs"][job_id]["tuner"]
    assert tuner.seed == predicted                        # exactly what was predicted, nothing else
    # 10-11. Only now is anything measured.
    result = _await_job(c, "optimizer", job_id)
    assert result["ok"] and result.get("stage") != "PREDICTED"       # measured, never a prediction
    trials = [e for e in tuner.events if e.get("stage") == "trial"]
    assert any(t["config"] == {"gpu_layers": 5, "threads": 8} for t in trials)
    winner = result["winner"]
    assert winner["decode_tps"] > 0 and winner["measured_placement"]        # measured by the engine, not predicted
    verified = c.db.query("SELECT quality_ok, provenance FROM benchmarks WHERE source='optimizer' AND provenance='verified-workload'")
    assert verified and all(r["quality_ok"] == 1 for r in verified)   # the winner answered correctly
    trials = c.db.query("SELECT job_id, quality_ok FROM benchmarks WHERE source='optimizer' AND provenance='trial'")
    assert trials and all(t["job_id"] == job_id for t in trials)      # every trial belongs to this run
    # 12-13. Measured beside predicted; the verified profile is saved and takes precedence.
    after = next(m for m in control.client.get("/api/models/local").json() if m["id"] == aid)
    assert after["profile"]["id"] == result["profile_id"] and after["profile"]["validation_state"] == "validated"
    assert after["predicted"]["status"] == "BEST PREDICTED" and after["predicted"]["applicable"] is False
    est = after["predicted"]["speed"]["decode"]["value"]
    assert est > 0 and after["profile"]["decode_tps"] == pytest.approx(winner["decode_tps"])
    assert c.db.query("SELECT COUNT(*) AS n FROM profiles")[0]["n"] == 1
    # 14. Run / Chat on the verified winner.
    applied = control.client.post(f"/api/profiles/{result['profile_id']}/apply")
    assert applied.status_code == 200 and applied.json()["ok"]
    chat = control.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "What is 17 + 26?"}]})
    assert chat.status_code == 200 and chat.json()["choices"][0]["message"]["content"] == "43"
    live = control.client.get("/api/inference/current").json()["last_request"]
    assert live["provenance"]["backend"].startswith("MEASURED")     # live, measured — not an estimate
    assert control.client.post("/api/runtime/stop").json()["ok"]
    # 15. The measurement now stands behind later predictions for this kind of model ...
    refs = c.preflight.references()
    assert refs and refs[0].decode_tps == pytest.approx(winner["decode_tps"])
    later = control.client.get(f"/api/catalog/models/{repo}/preflight", params={"context": 4096}).json()
    assert later["cached"] is False                                   # the old estimate was not served from cache
    assert later["variants"][0]["speed_provenance"] == "CALIBRATED ESTIMATE"
    assert later["variants"][0]["low_confidence"] is True             # one measured model is little evidence
    # ... and the accuracy report counts it, without claiming accuracy from a single run.
    report = control.client.get("/api/prediction/validation").json()
    assert report["stage"] == "VALIDATION" and report["counts"]["observations"] >= 1
    assert report["status"] == "INSUFFICIENT_DATA" and "cannot be measured yet" in report["statement"]




# ------------------------------------------------------------------ Phase 12: results lifecycle
def test_max_context_run_saves_its_result_and_survives_a_restart(control):
    """Regression for the reported failure: a successful max_context run used to return a
    shape without `ok`/`winner`, so the saver skipped it, no profile was stored, and the UI
    said "Optimization could not finish: unknown reason" after visibly measuring 110+ tok/s."""
    c = control.mod
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "objective": "max_context",
                                                         "context_tokens": 16384})
    assert started.status_code == 200, started.text
    job_id = started.json()["optimize_id"]
    result = _await_job(c, "optimizer", job_id)
    assert result["ok"] is True and result.get("winner"), result
    assert result.get("conclusion") == "longest-verified-fill"
    assert result.get("profile_id") and result["winner"].get("decode_tps", 0) > 0
    record = c.db.opt_run_get(job_id)
    assert record["status"] == "COMPLETED_WITH_WINNER"
    assert record["winner_profile_id"] == result["profile_id"] and (record["decode_tps"] or 0) > 0
    assert record["started_at"] and record["finished_at"]
    # The context climb itself was persisted while it ran, tagged with this job.
    fills = c.db.query("SELECT * FROM benchmarks WHERE job_id=? AND provenance='verify_context'", (job_id,))
    assert len(fills) >= 2 and all(f["decode_tps"] for f in fills)
    profile = c.db.query("SELECT * FROM profiles WHERE id=?", (result["profile_id"],))[0]
    assert profile["objective"] == "max_context" and profile["validation_state"] == "validated"
    assert profile["recommended"] == 1
    # Restart: the in-memory job table is gone, but the durable record answers for the UI.
    c._state["optimize_jobs"].clear()
    status = control.client.get(f"/api/optimize/{job_id}").json()
    assert status["done"] is True and status["status"] == "COMPLETED_WITH_WINNER"
    assert status["result"]["winner"]["decode_tps"] > 0 and status["profile_id"] == result["profile_id"]
    history = control.client.get("/api/optimize/history", params={"artifact_id": control.art_id}).json()
    assert job_id in [r["id"] for r in history["runs"]]
    mine = next(r for r in history["runs"] if r["id"] == job_id)
    assert mine["model_label"] == control.model.name and mine["trials"]
    assert mine["minimum_tested_fill"] == record["tested_ctx"] == result["winner"]["minimum_tested_fill"]
    assert any(t["stage"] == "verify_context_done" for t in mine["trials"])
    assert json.loads(fills[0]["workload_json"])["trials"][0]["retrieval_passed"]


def test_no_eligible_trial_is_recorded_with_its_evidence(control, monkeypatch):
    """Reproduces the reported smaller-model run: the model loads but streams no tokens
    (template-suppressed reasoning consumed max_tokens?). The run must finish with a visible
    diagnostic result, and the failed trial must be kept as evidence."""
    c = control.mod

    async def silent_suite(port, workloads, repeats=1, **kw):
        return [{"error": "no tokens streamed (template-suppressed reasoning consumed max_tokens?)",
                 "config": {"gpu_layers": None}, "quality_ok": False}]
    monkeypatch.setattr(c.runner, "run_suite", silent_suite)
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "context_tokens": 4096})
    job_id = started.json()["optimize_id"]
    result = _await_job(c, "optimizer", job_id)
    assert result["ok"] is False and result["reason"] == "no eligible trial"
    assert result.get("profile_id") is None              # never report a win that was not measured
    record = c.db.opt_run_get(job_id)
    assert record["status"] == "COMPLETED_NO_VALID_CANDIDATE" and record["finished_at"]
    trials = c.db.query("SELECT * FROM benchmarks WHERE job_id=?", (job_id,))
    assert trials and all("no tokens streamed" in (t["error"] or "") for t in trials)
    status = control.client.get(f"/api/optimize/{job_id}").json()
    assert status["status"] == "COMPLETED_NO_VALID_CANDIDATE" and status["result"]["reason"] == "no eligible trial"
    history = control.client.get("/api/optimize/history").json()["runs"]
    mine = next(r for r in history if r["id"] == job_id)
    assert mine["trials"][0]["error"].startswith("no tokens streamed") and mine["reason"] == "no eligible trial"


def test_canceled_run_is_marked_and_keeps_what_it_measured(control, monkeypatch):
    import asyncio as _asyncio
    c = control.mod
    original = BenchmarkRunner.run_suite

    async def slow_suite(port, workloads, repeats=1, **kw):   # instance attr: no self is passed
        await _asyncio.sleep(1.5)
        return await original(port, workloads, repeats=repeats, **kw)
    monkeypatch.setattr(c.runner, "run_suite", slow_suite)
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "context_tokens": 4096})
    job_id = started.json()["optimize_id"]
    import time as _time
    _time.sleep(0.4)
    assert control.client.post(f"/api/optimize/{job_id}/cancel").status_code == 200
    result = _await_job(c, "optimizer", job_id)
    assert result["ok"] is False and result["reason"] == "canceled"
    assert c.db.opt_run_get(job_id)["status"] == "CANCELLED"
    # Whatever was measured before the cancel stays in the benchmarks table under this job.
    kept = c.db.query("SELECT * FROM benchmarks WHERE job_id=?", (job_id,))
    assert all(t["job_id"] == job_id for t in kept)


def test_a_failure_while_saving_keeps_every_trial(control, monkeypatch):
    c = control.mod

    def boom(profile, benchmark):
        raise RuntimeError("disk full while saving the profile")
    monkeypatch.setattr(control.db, "recommend", boom)
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "context_tokens": 4096})
    job_id = started.json()["optimize_id"]
    with pytest.raises(RuntimeError):
        _await_job(c, "optimizer", job_id)
    record = c.db.opt_run_get(job_id)
    assert record["status"] == "FAILED" and "disk full" in record["error"]
    assert c.db.get_json("opt-evidence:" + job_id) is None
    trials = c.db.query("SELECT * FROM benchmarks WHERE job_id=?", (job_id,))
    assert len(trials) >= 3 and all(t["job_id"] == job_id for t in trials)   # measured evidence survives
    status = control.client.get(f"/api/optimize/{job_id}").json()
    assert status["status"] == "FAILED" and "disk full" in status["error"]
    # The model itself is untouched: a later run can start fresh.
    again = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "context_tokens": 4096})
    assert again.status_code == 200


def test_a_run_interrupted_by_a_restart_is_marked_and_still_listed(tmp_path):
    """Closing the app mid-run must not erase or fake the run: it becomes INTERRUPTED, its
    trials stay, and the completed runs next to it are unchanged."""
    path = tmp_path / "state.sqlite3"
    db = DB(path)
    db.opt_run_start({"id": "run-x", "model_label": "M.gguf", "objective": "balanced", "status": "RUNNING",
                      "started_at": "2026-11-27T10:00:00Z", "trials_json": "[]"})
    db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,job_id,"
            "source,provenance,decode_tps,quality_ok,started_at,finished_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("t1", "a", "llama.cpp", "{}", "{}", "fp", "run-x", "optimizer", "trial", 10.0, 0,
             "2026-11-27T10:01:00Z", "2026-11-27T10:01:00Z"))
    db.opt_run_start({"id": "run-done", "model_label": "N.gguf", "objective": "speed",
                      "status": "COMPLETED_WITH_WINNER", "started_at": "2026-11-27T09:00:00Z",
                      "finished_at": "2026-11-27T09:05:00Z", "decode_tps": 99.0, "winner_profile_id": "p1"})
    # Application restart: a fresh DB instance on the same file runs the startup migration.
    db2 = DB(path)
    assert db2.mark_interrupted_optimizations() == 1
    rows = {r["id"]: r for r in db2.opt_runs_list()}
    assert rows["run-x"]["status"] == "INTERRUPTED" and "restarted" in rows["run-x"]["error"]
    assert rows["run-x"]["finished_at"]
    assert rows["run-done"]["status"] == "COMPLETED_WITH_WINNER" and rows["run-done"]["decode_tps"] == 99.0
    trials = db2.query("SELECT * FROM benchmarks WHERE job_id='run-x'")
    assert len(trials) == 1 and trials[0]["decode_tps"] == 10.0        # the interrupted run's evidence stays
    assert db2.mark_interrupted_optimizations() == 0                    # idempotent


def test_history_is_per_model_and_never_mixes_runs(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    for rid, art in (("r-1", "art-a"), ("r-2", "art-a"), ("r-3", "art-b")):
        db.opt_run_start({"id": rid, "artifact_id": art, "model_label": art, "objective": "speed",
                          "status": "COMPLETED_WITH_WINNER", "started_at": "2026-11-27T10:00:00Z",
                          "finished_at": "2026-11-27T10:01:00Z", "decode_tps": 10.0})
    assert [r["id"] for r in db.opt_runs_list("art-a")] == ["r-2", "r-1"]   # newest first, this model only
    assert {r["id"] for r in db.opt_runs_list("art-b")} == {"r-3"}
    assert len(db.opt_runs_list(None, 2)) == 2                              # global list honours the limit


def test_second_service_cannot_take_ownership_during_recovery(tmp_path):
    first, second = [DB(tmp_path / "shared.sqlite") for _ in range(2)]
    with first.service_lease():
        with pytest.raises(RuntimeError, match="ownership"), second.service_lease():
            pytest.fail("second service reached startup recovery")
    with second.service_lease():
        assert second.mark_interrupted_optimizations() == 0




def test_legacy_optimization_results_are_imported_into_the_history(tmp_path):
    """Runs saved before the results history existed (opaque kv blobs) must appear in it."""
    import json as _json
    path = tmp_path / "legacy.sqlite3"
    db = DB(path)
    legacy = {"ok": True, "objective": "max_context", "conclusion": "longest-verified-fill",
              "context_tokens": 131072, "backend_id": "llama.cpp", "decode_tps": 115.94,
              "prefill_tps": 19147.0, "profile_id": None,
              "events": [{"stage": "inspect", "ts": 1764000000.0}, {"stage": "done", "ts": 1764000200.0}],
              "results": [{"config": {"gpu_layers": 999}, "decode_tps": 120.7, "error": None}]}
    db.set_json("opt-run:legacy1", legacy)
    db.set_json("opt-run:legacy2", {"ok": False, "reason": "canceled", "objective": "balanced", "events": []})
    assert db.import_legacy_opt_runs() == 2 and db.import_legacy_opt_runs() == 0   # idempotent
    rows = {r["id"]: r for r in db.opt_runs_list()}
    assert rows["legacy1"]["status"] == "COMPLETED_WITH_WINNER"
    assert rows["legacy1"]["decode_tps"] == pytest.approx(115.94)
    assert rows["legacy1"]["started_at"].startswith(time.strftime("%Y-%m-%d", time.gmtime(1764000000)))
    assert rows["legacy1"]["trials_json"] and "gpu_layers" in rows["legacy1"]["trials_json"]
    assert rows["legacy2"]["status"] == "CANCELLED"
    assert db.get_json("opt-run:legacy1") is not None               # the original blobs are preserved


def test_runtime_start_rechecks_availability_after_planning(control, monkeypatch):
    """The runtime is not reserved while planning awaits: an exclusive job that claims it in
    that window must make the start fail with 409, not race a model load."""
    import asyncio as _asyncio
    c = control.mod

    async def planning_that_loses_the_runtime(art, cfg):
        async def holder():
            await _asyncio.sleep(5)
        c.jobs.start(True, "blocker", "optimizer", holder())
        return {"summary": {}, "components": {}, "feasibility": "FITS_PREDICTED", "warnings": []}
    monkeypatch.setattr(c.mod if hasattr(c, "mod") else control.mod, "plan_for", planning_that_loses_the_runtime)
    r = control.client.post("/api/runtime/start", json={"artifact_id": control.art_id, "context_tokens": 4096})
    assert r.status_code == 409, r.text
    assert "using the inference runtime" in r.text
    # cleanup: release the blocker so other tests start clean
    c.jobs.cancel("blocker")
    deadline = time.time() + 5
    while c.jobs.running_exclusive() and time.time() < deadline:
        time.sleep(0.05)
    assert c.jobs.running_exclusive() == []


# ------------------------------------------------------------------ Phase 14: concurrent runtime starts
def test_concurrent_runtime_starts_are_deterministic_hot_swap_never_a_bypass(control, monkeypatch):
    """Two simultaneous Run requests both pass the post-planning availability check (the
    manager allows ready->start as an intentional hot swap, and the adapter stops the
    previous engine before spawning). Pin the resulting semantics: both requests succeed,
    the second replaces the first, exactly one engine is alive, and neither crashes or
    orphans a process. If this test ever fails, the manager lock or adapter stop-first
    behavior regressed and the race becomes real."""
    import threading as _threading
    c = control.mod
    gate = {"arrived": 0, "event": None}

    async def planning_barrier(art, cfg):
        if gate["event"] is None:
            gate["event"] = asyncio.Event()
        gate["arrived"] += 1
        if gate["arrived"] >= 2:
            gate["event"].set()
        if gate["event"].is_set():
            return {"summary": {}, "components": {}, "feasibility": "FITS_PREDICTED", "warnings": []}
        await asyncio.wait_for(gate["event"].wait(), timeout=8)
        return {"summary": {}, "components": {}, "feasibility": "FITS_PREDICTED", "warnings": []}
    monkeypatch.setattr(c, "plan_for", planning_barrier)

    results: list = []

    def fire():
        results.append(control.client.post("/api/runtime/start",
                                           json={"artifact_id": control.art_id, "context_tokens": 4096}))
    threads = [_threading.Thread(target=fire), _threading.Thread(target=fire)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(results) == 2
    assert all(r.status_code == 200 for r in results), [r.status_code for r in results]
    assert gate["arrived"] == 2                                  # both passed the post-planning check
    # Last-wins hot swap: two engine starts, the first stopped by the second, one alive.
    assert len(control.adapter.loads) == 2
    assert c.runtime.state == "ready" and control.adapter.alive()
    status = control.client.get("/api/runtime/status").json()
    assert status["state"] == "ready" and status["port"] == control.adapter.port
    assert control.client.post("/api/runtime/stop").json()["ok"]


# ------------------------------------------------------------------ Phase 14: duplicate `status` in installer/converter results
def test_backend_install_survives_a_status_field_in_the_installer_result(control, monkeypatch):
    """Regression for the reported failure: install_llama_variant returns
    {"status": "installed"/"already-installed", ...}; merging it as **result beside the
    explicit `status` kwarg raised TypeError: dict.update() got multiple values for keyword
    argument 'status' and marked a finished installation as an error."""
    c = control.mod
    installed = {}

    class InstalledAdapter:
        backend_id = "llama.cpp"

        async def probe(self):
            return {"ok": True}

        async def stop(self, graceful=True):
            pass

    async def fake_install(self, variant, progress_cb=None, force=False):
        installed["called"] = True
        return {"status": "already-installed", "variant": variant, "dir": "store/x", "files": 3}
    monkeypatch.setattr(c.ReleaseInstaller, "install_llama_variant", fake_install)
    monkeypatch.setattr(c, "LlamaCppAdapter", lambda exe: InstalledAdapter())

    r = control.client.post("/api/backends/llama.cpp/install", json={"variant": "cuda-13.5"})
    assert r.status_code == 200, r.text
    inst_id = r.json()["install_id"]
    deadline = time.time() + 10
    while c.jobs.running_background() and time.time() < deadline:
        time.sleep(0.05)
    prog = c._state["backend_installs"][inst_id]
    assert installed.get("called") is True
    # The finished install is "done" — never converted into an error by the bookkeeping.
    assert prog["status"] == "done", (prog.get("error"), prog.get("status"))
    assert prog["installer_status"] == "already-installed"          # installer's own value preserved
    assert prog["dir"] == "store/x" and prog["files"] == 3          # installer metadata preserved
    assert "multiple values" not in json.dumps(prog, default=str)
    # The post-install re-probe and adapter swap (which used to be skipped by the crash) ran.
    assert isinstance(c._state["adapter"], InstalledAdapter)
    assert c.runner.adapter is c._state["adapter"]


def test_conversion_reuse_survives_a_status_field_in_the_result(control, monkeypatch):
    """Same duplicate-kwarg pattern on the conversion path: run_conversion returns
    {"status": "reused", ...} for a cached conversion, which used to raise the same
    TypeError and mark the (cached, successful) conversion as an error."""
    c = control.mod

    def fake_run_conversion(path, cb, cancel, job_id):
        return {"status": "reused", "artifact": str(path), "conversion": "cached"}
    monkeypatch.setattr(c.converter, "run_conversion", fake_run_conversion)
    r = control.client.post(f"/api/models/{control.art_id}/convert/ninfer")
    assert r.status_code == 200, r.text
    job_id = r.json()["convert_id"]
    deadline = time.time() + 10
    while c.jobs.running_background() and time.time() < deadline:
        time.sleep(0.05)
    prog = control.client.get(f"/api/models/convert/{job_id}").json()
    assert prog["status"] == "done", (prog.get("error"), prog.get("status"))
    assert prog["installer_status"] == "reused"
    assert prog["artifact_id"]                                      # the cached artifact was registered
    assert "multiple values" not in json.dumps(prog, default=str)
