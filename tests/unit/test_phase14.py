"""Phase 14 regressions. All backend measurements here are test doubles."""
import asyncio
from types import SimpleNamespace

import pytest

from services.control.db import DB
from services.optimizer.tuner import AutoTuner, build_plan
from services.performance.benchmarks import BenchmarkRunner
from services.performance import preflight


def test_complete_incumbent_and_fixed_capacity_planner():
    incumbent = {"gpu_layers": 23, "threads": 6, "kv_k": "q8_0", "batch": 64, "ubatch": 32}
    def planner(request):
        return {"recommendation": {"config": {**request, "gpu_layers": 18}}}
    groups = build_plan("llama.cpp", False, set(), vram_total_mib=8192, incumbent=incumbent,
                        planner=planner)["groups"]
    assert groups[0]["configs"] == [incumbent]
    assert any(c.get("gpu_layers") == 18 for g in groups for c in g["configs"])
    assert any(c.get("gpu_layers") is None and c["kv_k"] == "auto" for g in groups for c in g["configs"])
    smaller = lambda _: {"recommendation": {"config": {"gpu_layers": 17, "context_tokens": 512}}}
    assert all(g["name"] != "planner placement" for g in
               build_plan("llama.cpp", False, set(), vram_total_mib=8192, planner=smaller)["groups"])


def test_loader_identity_rejects_another_artifact(tmp_path):
    expected = tmp_path / "mtp.gguf"
    adapter = SimpleNamespace(backend_id="llama.cpp", running_command=lambda: (42, ["engine", "-m", "inkling.gguf"]))
    tuner = AutoTuner(None, SimpleNamespace(artifact_id="mtp"), adapter, None, str(expected), "mtp", False)
    tuner.job_id = "job"
    tuner.fingerprint = "fp"
    with pytest.raises(ValueError, match="model argument"):
        tuner._verify_launch()
    assert tuner._screen({"gpu_layers": None}, 4096, object(), 8192, 16, 1024)[0] == "run"


@pytest.mark.asyncio
@pytest.mark.parametrize("clients", [1, 2])
async def test_interruption_after_first_completed_request(tmp_path, clients):
    path = tmp_path / "history.sqlite"
    db = DB(path)
    db.opt_run_start(dict(id="job", status="RUNNING", started_at="now", objective="server"))
    runner = BenchmarkRunner(None, None, db)
    async def fixture(_):
        return {"passed": True}
    async def one(port, prompt_tokens, output_tokens, salt):
        if salt > clients:
            await asyncio.Event().wait()
        return dict(stream_complete=True, quality_ok=True, prompt_tokens=9, output_tokens=1,
                    decode_tps=10, prefill_tps=100, ttft_ms=2)
    runner.check_answer = fixture
    runner.one_run = one
    runner.record_repeat = lambda rep, client, row: db.record_repeat("job", "measure", rep, client, row)
    w = {"prompt_tokens": 10, "output_tokens": 1}
    suite = runner.run_suite(1, [w], repeats=3) if clients == 1 else runner.concurrent_suite(1, w, 3, clients)
    task = asyncio.create_task(suite)
    async with asyncio.timeout(5):
        while not db.query("SELECT 1 FROM optimizer_repeats"):
            await asyncio.sleep(.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    db.conn.close()
    reopened = DB(path)
    assert reopened.mark_interrupted_optimizations() == 1
    rows = reopened.query("SELECT * FROM optimizer_repeats")
    assert len(rows) == 1 and rows[0]["repeat_no"] == 1 and rows[0]["client"] == 0
    assert reopened.opt_run_get("job")["status"] == "INTERRUPTED"


def test_calibration_uses_full_measured_occupancy(monkeypatch):
    seen = []
    def decode(facts, placement, occupancy, *args, **kwargs):
        seen.append(occupancy)
        return {"seconds": [1, 1, 1]}
    monkeypatch.setattr(preflight.cm, "decode_seconds", decode)
    monkeypatch.setattr(preflight.cm, "prefill_seconds",
                        lambda f, p, n, *a, **kw: {"seconds": [n, n, n]})
    ref = preflight.Ref({}, {}, use_gpu=True, cache_mib=0, decode_tps=80.1, prefill_tps=5298,
                        prompt_tokens=86829, label="fixture", source="fixture")
    result = preflight.calibrate({}, {}, True, 0, 4096, [ref], {})
    assert seen == [4096, 86829]
    assert result["prefill"]["value"] == pytest.approx(5298)

def test_process_exit_rolls_back_only_uncommitted_publication(tmp_path):
    import subprocess
    import sys
    source = """
import os, sys
from services.control.db import DB
db = DB(sys.argv[1])
db.opt_run_start(dict(id='j', status='RUNNING', started_at='now'))
db.record_repeat('j', 'm', 1, 0, {'decode_tps': 3})
with db.transaction():
    db.set_json('opt-evidence:j', {'unpublished': True})
    db.opt_run_update('j', status='COMPLETED_WITH_WINNER')
    os._exit(7)
"""
    path = tmp_path / "interrupted.sqlite"
    assert subprocess.run([sys.executable, "-c", source, str(path)]).returncode == 7
    db = DB(path)
    assert db.mark_interrupted_optimizations() == 1
    assert db.get_json("opt-evidence:j") is None
    assert db.opt_run_get("j")["status"] == "INTERRUPTED"
    assert len(db.query("SELECT * FROM optimizer_repeats WHERE job_id='j'")) == 1
