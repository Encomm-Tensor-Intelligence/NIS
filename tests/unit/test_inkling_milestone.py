import json
import asyncio
from pathlib import Path

import httpx
import pytest

from services.models.gguf import read_metadata
from services.performance.benchmarks import BenchmarkRunner, chat_workload
from services.performance.memory_plan import inkling_weights, memory_plan
from tools.research.inkling_evidence import load_evidence, native_host_evidence, profile_window, trial_issues
from tools.research.inkling_compare import compare
from tools.research.inkling_matrix import GGUF, WORKLOADS, matrix, schedule


@pytest.mark.skipif(not GGUF.is_file(), reason="local artifact unavailable")
def test_inkling_weight_policy_uses_expanded_runtime_slots_and_physical_storage():
    model = read_metadata(GGUF)
    host = {"cpu_moe": True}
    base = inkling_weights(model, 14, host)
    assert (base["state_slots"], base["first_gpu_slot"]) == (48, 35)
    assert base["preferred_weight_bytes"]["shared_gpu"] == 492125184
    assert inkling_weights(model, 49, host)["preferred_weight_bytes"]["shared_host"] == 492106752
    prefix = inkling_weights(model, 49, {"n_cpu_moe": 16})["preferred_weight_bytes"]
    assert prefix["expert_host"] == sum(t.stored_bytes for t in model.tensors.values()
                                        if "_exps." in t.name and int(t.name.split(".")[1]) < 16)
    plan = memory_plan(model, {"gpu_layers": None}, 8192, 7000, 10000)
    assert plan["feasibility"] == "UNKNOWN" and plan["fits_dedicated_vram"] is None
    kv = [memory_plan(model, {"parallel_slots": i}, None, None, None)["components"]["kv_vram_mib_at_capacity"]
          for i in (0, 1, 4)]
    assert kv[0] > 0 and len(set(kv)) == 1


def test_matrix_reproducible_baseline_and_unconstrained_autofit():
    cases = matrix(49)
    assert cases["auto"]["gpu_layers"] is None and not cases["auto"].get("cpu_moe")
    base = cases["layers14-cache512-cpu50"]
    assert (base["gpu_layers"], base["moe_cache_mib"], base["moe_cache_cpu_share"]) == (14, 512, 0.5)
    zero_share = cases["layers49-cache256-cpu0"]
    assert zero_share["moe_cache_cpu_share"] == 0 and zero_share["extra_args"] == []
    assert schedule(cases, 1) == schedule(cases, 1) != schedule(cases, 2)


def test_only_actual_complete_buffers_are_accepted():
    expected = {"a": 32, "b": 128}
    text = ("NIS_WEIGHT a 32 1 CUDA_Host\nNIS_WEIGHT b 128 0 CUDA0\nNIS_WEIGHTS_END 2\n"
            "NIS_CACHE_BEGIN 1024 0.5\nNIS_CACHE_DEVICE CUDA0 896\nNIS_CACHE_GROUP 2 4 q8_0\nNIS_CACHE_END\n"
            "NIS_CONTEXT 4096 4096 4 1 1 q8_0 q8_0\nNIS_KV CUDA0 4096\n"
            "initializing, n_slots = 4, n_ctx_slot = 4096\nNIS_FIT success\n")
    good = load_evidence(text, expected)
    assert not good["errors"] and good["weights"]["a"]["host"]
    assert good["cache"]["allocated_bytes"] == 896 and good["fit"] == "success"
    for bad in (text.replace("b 128", "b 96"), text.replace("NIS_WEIGHTS_END", "skipped"),
                text.replace(" 1 CUDA_Host", " -1 unallocated"), text + text):
        assert load_evidence(bad, expected)["errors"]
    historic = Path("reports/llama-inkling-autofit.log")
    if historic.exists():
        old = load_evidence(historic.read_text(), expected)
        assert old["errors"] and old["cache"] is None and not old["fit"]
        assert "tensor_buft_overrides" in old["fit_diagnostics"][0]
    assert native_host_evidence("load: use device")["host_mode_seen"] is False


def test_attribution_is_scoped_by_graph_and_missing_hooks_are_unknown():
    trace = ("NIS_H2D 50000\nNIS_GRAPH 1\nNIS_H2D 1024\nNIS_CPU_GRAPH\n"
             "NIS_CPU_EXPERT 1000 1090\nNIS_GRAPH 0\nNIS_LOOKUP 12 1 2 3 64\nNIS_SYNC 2000 2025\n")
    result = profile_window(trace, True)["by_graph_size"]
    assert result["multi_token"]["tensor_set_h2d_bytes"] == 1024
    assert result["multi_token"]["cpu_mul_mat_id_us"] == 90
    assert result["single_token"]["cuda_backend_sync_us"] == 25
    assert result["single_token"]["cache_upload_bytes"] == 64
    blank = profile_window("NIS_GRAPH 0\n", False)["by_graph_size"]["single_token"]
    assert blank["tensor_set_h2d_bytes"] is None and blank["cpu_mul_mat_id_us"] is None


def test_no_inference_trial_fixture_preserves_request_stream_counts_and_correctness(tmp_path, monkeypatch):
    _, code = chat_workload(256, 101)
    real_client = httpx.AsyncClient
    def serve(request):
        body = json.loads(request.content)
        assert body["cache_prompt"] is False and body["temperature"] == 0
        msg = {"choices": [{"delta": {"content": code}, "finish_reason": None}]}
        end = {"choices": [{"delta": {"content": " retrieve shipment data"}, "finish_reason": "length"}],
               "usage": {"prompt_tokens": 237, "completion_tokens": 128},
               "timings": {"cache_n": 0, "prompt_n": 237, "predicted_n": 128, "prompt_ms": 200}}
        data = "\n".join(f"data: {s}\n" for s in [json.dumps(msg), json.dumps(end), "[DONE]"])
        return httpx.Response(200, text=data)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(serve), **kw))
    with asyncio.Runner(loop_factory=asyncio.new_event_loop) as loop:
        out = loop.run(BenchmarkRunner(None, None, None).one_run(0, 256, 128, salt=101,
                                                                 cache_prompt=False, capture_dir=tmp_path))
    assert out["filled_context_start"] == out["processed_prompt_tokens"] == 237
    assert out["retrieval_passed"] and out["output_tokens"] == 128
    from services.performance.benchmarks import reply_budget
    assert json.loads((tmp_path / "request.json").read_text())["max_tokens"] == reply_budget(256, 128)
    assert json.loads((tmp_path / "stream.jsonl").read_text().splitlines()[-1]) == "[DONE]"
    assert trial_issues(out, 128) == ["memory pressure samples"]
    assert "uncached processed prompt count" in trial_issues(dict(out, cache_n=None), 128)
    assert "output token count" in trial_issues(dict(out, output_tokens=127), 128)


def test_pair_requires_exact_fill_and_matching_generated_output(tmp_path):
    def save(root, name, data):
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data))
    left, right = tmp_path / "a", tmp_path / "b"
    for root in (left, right):
        save(root, "session.json", dict(mode="timing", case="baseline", block=1, protocol="test",
             repeats=5, workloads=WORKLOADS, executable_sha256="exe", libraries={}, hardware={"gpus": [], "cpu_model": "cpu"}))
        save(root, "placement.json", {"errors": [], "slots_and_context": [4, 4096]})
        save(root, "artifact.json", {"sha256": "gguf"})
        save(root, "arithmetic.json", {"passed": True})
        for prompt, target in WORKLOADS:
            for rep in range(6):
                data = dict(quality_ok=True, retrieval_passed=True, sse_done_seen=True, cache_n=0, salt=rep,
                            filled_context_start=200, processed_prompt_tokens=200, prompt_sha256="prompt", output_sha256="output",
                            output_tokens=128, backend_timings={"predicted_n": 128}, ttft_ms=300, decode_tps=2,
                            prefill_tps=3, total_wall_s=70, telemetry={k: {"samples": 2} for k in
                            ["gpu_vram_used_mib", "ram_available_mib", "backend_ram_mib", "commit_used_mib"]})
                save(root, f"p{prompt}-r{rep}/result.json", {"trial_issues": [], "result": data})
    assert compare(left, right)[256]["accepted_for_block"]
    file = right / "p256-r1/result.json"
    bad = json.loads(file.read_text())
    bad["result"].update(filled_context_start=201, processed_prompt_tokens=201)
    save(right, "p256-r1/result.json", bad)
    assert compare(left, right)[256]["candidate_over_reference_median_ratio"] is None


def test_profile_session_links_each_trial_to_its_load_and_native_window(tmp_path, monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from tools.research import inkling_matrix as study

    model = tmp_path / "stub.gguf"
    model.write_bytes(b"fixture")
    exe = tmp_path / "stub.exe"
    exe.write_bytes(b"never executed")
    monkeypatch.setattr(study, "GGUF", model)
    monkeypatch.setattr(study, "WORKLOADS", [(256, 128)])
    monkeypatch.setattr(study, "REPEATS", 1)
    monkeypatch.setattr(study, "read_metadata", lambda _: SimpleNamespace(tensors={"w": SimpleNamespace(stored_bytes=32)}))
    monkeypatch.setattr(study, "scan", lambda: {})
    monkeypatch.setattr(study, "to_dict", lambda x: x)
    for key in ("NIS_MOE_PROFILE", "NIS_MOE_OBSERVER", "NIS_LOG_DIR"):
        monkeypatch.setenv(key, "fixture")
    for key in list(study.os.environ):
        if key.startswith("LLAMA_ARG_"):
            monkeypatch.delenv(key)

    adapter = SimpleNamespace(_client=AsyncMock(), probe=AsyncMock(return_value=SimpleNamespace(verified_flags={})),
                              health=AsyncMock(return_value={"pid": 123}), build_launch_argv=lambda cfg: ["stub"])
    monkeypatch.setattr(study, "LlamaCppAdapter", lambda _: adapter)
    def log():
        return Path(study.os.environ["NIS_LOG_DIR"]) / "fixture.log"

    async def load(*args, **kwargs):
        log().write_text("NIS_CUDA_PROFILE\nNIS_WEIGHT w 32 0 CUDA0\nNIS_WEIGHTS_END 1\n"
                         "NIS_CACHE_BEGIN 536870912 0.5\nNIS_CACHE_DEVICE CUDA0 512\nNIS_CACHE_GROUP 1 1 q8_0\n"
                         "NIS_CACHE_END\nNIS_CONTEXT 4096 4096 4 1 1 q8_0 q8_0\nNIS_KV CUDA0 256\n"
                         "initializing, n_slots = 4, n_ctx_slot = 4096\n")
        return {"ok": True}
    monkeypatch.setattr(study, "RuntimeManager", lambda _: SimpleNamespace(start=load, stop=AsyncMock(), port=123))
    class Sensors:
        def __init__(self, **kwargs):
            pass
        start = stop = AsyncMock()
        def subscribe(self):
            return asyncio.Queue()
        def unsubscribe(self, queue):
            pass
        def set_backend_pid(self, pid):
            pass
    monkeypatch.setattr(study, "TelemetryCollector", Sensors)
    async def request(port, prompt, target, *, salt, cache_prompt, capture_dir):
        assert cache_prompt is False
        with log().open("a") as out:
            out.write("NIS_GRAPH 0\nNIS_CPU_GRAPH\nNIS_CPU_EXPERT 10 15\nNIS_H2D 128\nNIS_SYNC 20 22\n")
        return {"salt": salt}
    monkeypatch.setattr(study, "BenchmarkRunner", lambda *args: SimpleNamespace(
        check_answer=AsyncMock(return_value={"passed": True}), one_run=request))
    name = "layers14-cache512-cpu50"
    args = Namespace(case=name, mode="profile", block=1, executable=exe, output=tmp_path / "sessions")
    with asyncio.Runner(loop_factory=asyncio.new_event_loop) as loop:
        loop.run(study.run(args, study.matrix(49)[name]))
    session, = args.output.iterdir()
    trial = session / "p256-r1"
    data = json.loads((trial / "result.json").read_text())
    assert data["trial_issues"] and not data["warmup"]
    assert (trial / data["placement"]).is_file() and (trial / data["telemetry_log"]).is_file()
    start, end = data["log_byte_range"]
    with (trial / data["server_log"]).open("rb") as raw:
        raw.seek(start)
        assert raw.read(end-start).count(b"NIS_H2D") == 1
    phase = data["profile"]["by_graph_size"]["single_token"]
    assert (phase["cpu_mul_mat_id_us"], phase["tensor_set_h2d_bytes"], phase["cuda_backend_sync_us"]) == (5, 128, 2)

