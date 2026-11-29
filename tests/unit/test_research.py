"""Regression coverage using synthetic tensors, SSE, telemetry and a fake runtime."""
import asyncio
import json
import os
import struct
from types import SimpleNamespace

import httpx
import pytest

from services.models.gguf import GgufError, expert_memory_split, read_metadata
from services.optimizer.tuner import AutoTuner
from services.performance.benchmarks import BenchmarkRunner
from services.telemetry.collector import TelemetryCollector
from tools.research.placement import schedule


def test_fused_expert_spans_with_unknown_quant(tmp_path):
    tensors = [("blk.0.ffn_gate_up_exps.weight", 64), ("blk.0.attn_q.weight", 0)]
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 2, 0))
    for name, offset in tensors:
        header.extend(struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IQIQ", 1, 32, 999, offset))
    model = tmp_path / "m.gguf"
    model.write_bytes(header + bytes(-len(header) % 32) + bytes(160))
    split = expert_memory_split(read_metadata(model))
    assert split["expert_bytes_est"] == 96
    assert split["non_expert_bytes_est"] == 64
    model.write_bytes(header)
    with pytest.raises(GgufError):
        read_metadata(model)


@pytest.mark.asyncio
@pytest.mark.parametrize("processed,expected", [(0, 0), (10, 100), (None, None)])
async def test_actual_prefill_and_output_cap(monkeypatch, processed, expected):
    def respond(request):
        from services.performance.benchmarks import reply_budget
        assert json.loads(request.content)["max_tokens"] == reply_budget(100, 8)   # 8 + reasoning headroom
        usage = {"prompt_tokens": 100, "completion_tokens": 8}
        timings = {"prompt_ms": 100, "cache_n": 90}
        if processed is not None:
            timings["prompt_n"] = processed
        chunk = {"choices": [{"delta": {"content": "A sufficient variation of text."}}]}
        events = [json.dumps(chunk), json.dumps({"usage": usage, "timings": timings}), "[DONE]"]
        return httpx.Response(200, text="".join(f"data: {event}\n\n" for event in events))
    factory = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: factory(transport=httpx.MockTransport(respond)))
    row = await BenchmarkRunner(None, None, None).one_run(1, 100, 8)
    assert row["prefill_tps"] == expected
    assert row["filled_context_start"] == 100 and row["processed_prompt_tokens"] == processed
    assert row["decode_tps"] is None  # all text arrived in a single SSE packet


def test_memory_window_and_contention():
    telemetry = TelemetryCollector()
    signal = telemetry.signals["gpu_vram_used_mib"]
    signal.push(1, 1000)
    signal.push(5, 100)
    assert telemetry.window(4, 6)[signal.name]["peak"] == 100
    assert not telemetry.window(6, 10)
    group = dict(misses=4, cpu_us=12, gpu_us=2, upload_us=8, hit_gpu_us=0,
                 sync_us=2, copy_slowdown=1, cpu_slowdown=1)
    assert schedule([group])[0]["cpu_misses"] == 2
    assert schedule([{**group, "cpu_slowdown": 10}])[0]["cpu_misses"] == 0


def trial_summary(seconds, repeats):
    trials = [dict(total_wall_s=seconds, quality_ok=True, prompt_sha256=f"p{i}", output_sha256="o",
                   prompt_tokens=100, output_tokens=12, stream_complete=True, cache_n=0,
                   decode_tps=10, prefill_tps=20, ttft_ms=100) for i in range(repeats)]
    return {**trials[0], "requested": {"prompt_tokens": 1024, "output_tokens": 256}, "trials": trials,
            "correctness": {"passed": True}, "repeats_ok": repeats, "repeats_total": repeats}


@pytest.mark.asyncio
@pytest.mark.parametrize("broken,wins", [(True, False), (False, True)])
async def test_verification_and_noise_gate(monkeypatch, broken, wins):
    adapter = SimpleNamespace(backend_id="ninfer", tuning_dimensions=lambda: [SimpleNamespace(key="cpu_moe")])
    class Runtime:
        port = 1
        async def start(self, cfg, **kw):
            self.cfg = cfg
            return {"ok": True}
        async def stop(self):
            pass
    runtime = Runtime()
    class Runner:
        telemetry = None
        async def run_suite(self, port, workloads, repeats):
            if broken and repeats > 1 and runtime.cfg.cpu_moe:
                return []
            return [trial_summary(1 if runtime.cfg.cpu_moe else 2, repeats)]
    monkeypatch.setattr("services.hardware.profiler.probe_gpus", lambda: ([], None, None, []))
    result = await AutoTuner(Runner(), runtime, adapter, None, "model", "id", True).run()
    assert result["ok"] and result["winner"]["verified"]
    assert result["winner"]["config"]["cpu_moe"] is wins
    assert result["winner"]["repeats_ok"] == 3


@pytest.mark.asyncio
async def test_optimizer_status_reuse_and_apply(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("NIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("NIS_MODELS_DIR", str(tmp_path / "models"))
    control = importlib.import_module("services.control.main")
    from services.control.db import DB
    db = DB(tmp_path / "test.sqlite")
    monkeypatch.setattr(control, "db", db)
    model = tmp_path / "test.gguf"
    model.touch()
    db.exec("INSERT INTO model_artifacts(id,file_name,local_path,added_at) VALUES(?,?,?,?)",
            ("m", model.name, str(model), "now"))
    async def _inspect(path):
        from services.backends.base import CompatStatus, InspectResult
        return InspectResult(True, CompatStatus.SUPPORTED_UNTESTED, "test double")
    adapter = SimpleNamespace(backend_id="llama.cpp", manifest=SimpleNamespace(build="test"),
                              inspect_model=_inspect)
    def _resolve_adapter(backend_id):
        if backend_id not in ("llama.cpp", "llamacpp"):
            raise control.HTTPException(409, f"{backend_id} is not installed in this test")
        return adapter
    monkeypatch.setattr(control, "resolve_adapter", _resolve_adapter)
    monkeypatch.setattr(control, "evidence_identity", lambda *args: "research-v1-test")
    monkeypatch.setattr(control, "resource_band", lambda: [16, 28])
    calls = []
    async def fake_run(self, objective, **kw):
        calls.append(kw)
        return {"ok": True, "context_tokens": kw["context_tokens"],
                "winner": {**trial_summary(1, 3), "config": {"gpu_layers": None}, "verified": True}}
    monkeypatch.setattr(AutoTuner, "run", fake_run)
    req = control.OptimizeRequest(artifact_id="m", context_tokens=8192)
    async def run():
        j = (await control.start_optimize(req))["optimize_id"]
        await control._state["optimize_jobs"][j]["task"]
        return await control.optimize_status(j)
    first = await run()
    again = await control.optimize_status(first["job_id"])
    assert again["profile_id"] == first["profile_id"]
    second = await run()
    assert len(calls) == 1 and second["result"]["reused"]
    assert len(db.query("SELECT * FROM profiles")) == 1
    async def capture(cfg, **kw):
        assert cfg.context_tokens == 8192 and cfg.gpu_layers is None and kw["adapter"] is adapter
        return {"ok": True}
    monkeypatch.setattr(control.runtime, "start", capture)
    assert (await control.apply_profile(first["profile_id"]))["ok"]
    monkeypatch.setattr(control, "evidence_identity", lambda *args: "research-v1-changed")
    with pytest.raises(control.HTTPException, match="Recalibrate"):
        await control.apply_profile(first["profile_id"])


@pytest.mark.asyncio
async def test_concurrent_score_counts_all_clients(monkeypatch):
    from services.optimizer.tuner import matched_trials
    runner = BenchmarkRunner(None, None, None)
    async def check(port):
        return {"passed": True}
    async def request(port, prompt_tokens, output_tokens, salt):
        await asyncio.sleep(0)
        return {**trial_summary(1, 1)["trials"][0], "salt": salt, "output_sha256": str(salt)}
    monkeypatch.setattr(runner, "check_answer", check)
    monkeypatch.setattr(runner, "one_run", request)
    summary = await runner.concurrent_suite(1, {"prompt_tokens": 100, "output_tokens": 12}, 2, 2)
    assert summary["repeats_ok"] == 2 and matched_trials(summary, summary)
    group = summary["trials"][0]
    assert [r["salt"] for r in group["requests"]] == [2, 3]
    assert group["server_tps"] * group["total_wall_s"] == pytest.approx(24)
    import copy
    from services.optimizer.tuner import output_identical
    # Equivalent work means same prompts and token counts. Different generated text is allowed:
    # CPU and GPU kernels do not produce bit-identical logits, so text equality cannot gate a win.
    altered = copy.deepcopy(summary)
    altered["trials"][1]["requests"][0]["output_sha256"] = "different-but-valid"
    assert matched_trials(summary, altered)
    assert output_identical(summary, altered) is False
    for field, value in (("prompt_sha256", "another-prompt"), ("prompt_tokens", 99), ("output_tokens", 11)):
        changed = copy.deepcopy(summary)
        changed["trials"][1]["requests"][0][field] = value
        assert not matched_trials(summary, changed), field
    shorter = copy.deepcopy(summary)
    shorter["trials"].pop()
    assert not matched_trials(summary, shorter)      # a repeat that did not complete is not equal work


@pytest.mark.asyncio
async def test_missing_release_digest_blocks_part_download(tmp_path, monkeypatch):
    from services.backends import registry
    installer = registry.ReleaseInstaller()
    async def release(repo):
        return {"tag": "fixture", "assets": [
            {"name": "win.7z.001", "browser_download_url": "part1"},
            {"name": "win.7z.002", "browser_download_url": "part2"},
            {"name": "win.SHA256SUMS", "browser_download_url": "manifest"}]}
    async def download(url, dest, **kw):
        assert url == "manifest"
        dest.write_text("a" * 64 + "  win.7z.001")
        return dest
    monkeypatch.setattr(registry, "STORE", tmp_path)
    monkeypatch.setattr(installer, "github_release", release)
    monkeypatch.setattr(installer, "download_verified", download)
    with pytest.raises(RuntimeError, match="win.7z.002"):
        await installer.download_release("repo", "engine", "win")


@pytest.mark.asyncio
async def test_download_does_not_replace_user_file(tmp_path, monkeypatch):
    from services.hub.downloads import DownloadManager, DownloadJob
    from services.control.db import DB
    dest = tmp_path / "model.gguf"
    dest.write_bytes(b"original")
    factory = httpx.AsyncClient
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b"new"))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: factory(transport=transport))
    manager = DownloadManager(DB(tmp_path / "test.db"), tmp_path)
    job = DownloadJob("fixture", "org/repo", "model.gguf", "revision", dest, 3)
    job.url = "https://fixture.invalid/model"
    await manager._run(job)
    assert job.status == "error"
    assert dest.read_bytes() == b"original"


def test_planner_places_whole_blocks_and_respects_available_ram(tmp_path):
    """Weight placement follows the pinned loader rule (-ngl N offloads the last N layers counting
    the output layer as one), not a layer-count fraction, and host/device bytes are conserved."""
    from services.models.gguf import GgufModel, TensorInfo
    from services.performance.memory_plan import memory_plan, generic_weight_bytes
    mib = 1 << 20
    gg = GgufModel(tmp_path / "model", 3, 3, {
        "general.architecture": "test", "test.block_count": 2, "test.expert_count": 8,
        "test.attention.head_count_kv": 1, "test.attention.key_length": 8, "test.attention.value_length": 8,
    }, {"blk.0.ffn_down_exps.weight": TensorInfo("blk.0.ffn_down_exps.weight", 3, [32, 32, 8], 8, 0, 10*mib),
        "blk.1.attn_q.weight": TensorInfo("blk.1.attn_q.weight", 2, [8, 8], 0, 0, 2*mib),
        "token_embd.weight": TensorInfo("token_embd.weight", 2, [2, 8], 0, 0, 1*mib)})
    # -ngl 1 is the output layer alone: no decoder block is offloaded, so blk.0's experts stay on the host.
    plan = memory_plan(gg, {"gpu_layers": 1}, 8192, 7000, 4)
    assert plan["components"]["weights_expert_vram_mib"] == 0
    assert plan["components"]["weights_expert_ram_mib"] == 10
    # It fits the GPU; the host side is short of RAM. That is a paging risk, not "does not fit":
    # mmap'd host weights still load. The verdict must say which.
    assert plan["feasibility"] == "FITS_WITH_RISK" and plan["limiting_factor"] == "host_ram"
    assert any("RAM is free" in w for w in plan["warnings"])
    tight_vram = memory_plan(gg, {"gpu_layers": 2}, 8, 8, 4000)      # 3 MiB of weights, 64 MiB compute floor, 1024 reserve
    assert tight_vram["feasibility"] == "NEEDS_MORE_MEMORY" and tight_vram["limiting_factor"] == "dedicated_vram"
    full = memory_plan(gg, {"gpu_layers": 999}, 8192, 7000, 4000)
    assert full["components"]["weights_expert_vram_mib"] == 10 and full["components"]["weights_expert_ram_mib"] == 0
    host = memory_plan(gg, {"gpu_layers": 999, "cpu_moe": True}, 8192, 7000, 4000)
    assert host["components"]["weights_expert_ram_mib"] == 10      # --cpu-moe keeps experts on the host
    for cfg in ({"gpu_layers": 1}, {"gpu_layers": 2}, {"gpu_layers": 999, "cpu_moe": True}):
        w = generic_weight_bytes(gg, cfg["gpu_layers"], cfg)
        assert sum(w[k] for k in ("shared_gpu", "shared_host", "expert_gpu", "expert_host")) == 13 * mib


def test_kv_estimate_caps_sliding_window_layers(tmp_path):
    """A sliding-window layer only ever holds `window` tokens, so its KV stops growing at the
    window. 40 of Inkling's 48 execution slots are sliding with a 1024 window."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_gguf import _make_minimal_gguf
    from services.performance.memory_plan import kv_bytes_per_token, kv_bytes_for_context
    meta = {"general.architecture": "t", "t.block_count": 2, "t.attention.head_count_kv": 8,
            "t.attention.key_length": 128, "t.attention.value_length": 128,
            "t.attention.sliding_window": 1024, "t.attention.sliding_window_pattern": [1, 0]}
    gg = read_metadata(_make_minimal_gguf(tmp_path / "swa.gguf", meta))
    kv = kv_bytes_per_token(gg)
    assert (kv["sliding_layers"], kv["full_attention_layers"], kv["window_pattern_known"]) == (1, 1, True)
    per_layer = 8 * 128 * 2 * 2                      # heads x (k + v) x f16
    assert kv["bytes_per_layer"] == [per_layer, per_layer]
    at_32k = kv_bytes_for_context(kv, 32768)
    assert at_32k["swa_capped_bytes"] == per_layer * (1024 + 32768)
    assert at_32k["full_attention_bound_bytes"] == per_layer * 2 * 32768
    assert at_32k["uses_swa_cap"] and at_32k["bytes"] == at_32k["swa_capped_bytes"]
    assert kv_bytes_for_context(kv, 512)["uses_swa_cap"] is False   # below the window nothing is capped
    # A window with no pattern is not guessed at: the full bound is used and labeled.
    blind = {**meta, "t.attention.sliding_window_pattern": "unset"}
    blind.pop("t.attention.sliding_window_pattern")
    kv2 = kv_bytes_per_token(read_metadata(_make_minimal_gguf(tmp_path / "blind.gguf", blind)))
    assert kv2["window_pattern_known"] is False
    assert kv_bytes_for_context(kv2, 32768)["bytes"] == kv2["bytes_per_token_full_attention"] * 32768


@pytest.mark.asyncio
@pytest.mark.parametrize("content,reasoning,passed", [
    ("", "Maybe 43? Actually 42.", False), ("-43", "", False),
    ("4.43", "", False), ("17 + 26 = 43.", "", True), ("**43**", "", True),
])
async def test_arithmetic_gate_requires_the_visible_integer(content, reasoning, passed):
    def respond(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": content, "reasoning": reasoning},
                                                       "finish_reason": "stop"}]})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        runner = BenchmarkRunner(None, None, None)
        runner._http = lambda: client
        assert (await runner.check_answer(1))["passed"] is passed


@pytest.mark.asyncio
async def test_retrieval_requires_visible_answer(monkeypatch):
    from services.performance.benchmarks import chat_workload
    _, code = chat_workload(256, 4)
    factory = httpx.AsyncClient
    for field, passed in [("reasoning_content", False), ("content", True)]:
        def respond(request):
            body = json.loads(request.content)
            assert code in body["messages"][0]["content"]
            data = {"choices": [{"delta": {field: "Handoff code " + code + ". Ready for review."},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 231, "completion_tokens": 12}}
            return httpx.Response(200, text="data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n")
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: factory(transport=httpx.MockTransport(respond)))
        row = await BenchmarkRunner(None, None, None).one_run(1, 256, 64, salt=4)
        assert row["quality_ok"] is passed
        assert (row["first_visible_ms"] is not None) is passed
