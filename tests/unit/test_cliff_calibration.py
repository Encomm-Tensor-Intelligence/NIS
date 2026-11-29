"""Automatic memory-cliff detection and load-evidence calibration (follow-up Tasks 1-4).

No GPU, no real loads: the probe is exercised against stub engines that report synthetic
allocation numbers, exactly like the control-plane and research test doubles. Every test
pins the same rule: allocations are evidence; performance is decided only by benchmarks.
"""
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")

from services.performance.memory_plan import (EVIDENCE_ANALYTICAL, EVIDENCE_HEURISTIC,
                                              EVIDENCE_MEASURED_LOCAL, EVIDENCE_MEASURED_UPSTREAM,
                                              architecture_compute_buffers)
from services.optimizer.tuner import (CLIFF_PROBE_MAX_LOADS, AutoTuner, cliff_in_probes,
                                      cliff_probe_ladder, placement_gate)
from tests.unit.synthetic import dense_model, inkling_like_model


# ------------------------------------------------------------------ Task 1: evidence classes
def test_every_allocation_estimate_declares_its_evidence_class():
    # Copy path at the measured context: MEASURED on this machine (b12631, 4K, ub 512).
    local = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631")
    assert local["evidence"] == EVIDENCE_MEASURED_LOCAL
    assert "MEASURED FLOOR(local load" in local["provenance"]
    # Away from the measured context, the slope is an analytical fit, and is labeled so.
    slope = architecture_compute_buffers("inkling2_loop", 16384, 512, "12631")
    assert slope["evidence"] == EVIDENCE_ANALYTICAL and "ANALYTICAL" in slope["evidence_detail"]
    # The sub-cliff number is an INDEPENDENT UPSTREAM measurement, with the universality
    # caveat spelled out — it is not established across model variants, contexts or builds.
    ub28 = architecture_compute_buffers("inkling2_loop", 4096, 28, "12631")
    assert ub28["evidence"] == EVIDENCE_MEASURED_UPSTREAM
    assert "NOT established as universal" in ub28["provenance"]
    assert "a load report on THIS machine replaces it" in ub28["provenance"]
    # --no-op-offload is unknown on this path, not measured anything.
    off = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631", op_offload="off")
    assert off["evidence"] == EVIDENCE_HEURISTIC and off["mib"] is None
    # The modeled copies breakdown is analytical from THIS file's tensor bytes.
    copy = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631", host_repeated_mib=5760.0)
    assert copy["components"]["scheduler_copies_evidence"] == EVIDENCE_ANALYTICAL


# ------------------------------------------------------------------ Task 2: the measured-cliff override
def test_a_measured_cliff_overrides_the_model_only_when_it_matches():
    cliff = {"backend_build": "12631", "context_tokens": 4096, "detected": True,
             "below_ubatch": 28, "below_compute_mib": 61.0,
             "above_ubatch": 58, "above_compute_mib": 7300.0, "probe_loads": 4}
    below = architecture_compute_buffers("inkling2_loop", 4096, 28, "12631", measured_cliff=cliff)
    assert below["applies"] is False and below["mib"] == 61.0
    assert below["evidence"] == EVIDENCE_MEASURED_LOCAL
    above = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631", measured_cliff=cliff)
    assert above["applies"] is True and above["mib"] == 7300.0
    # A record from another build or another context is a different allocation regime.
    for other in ({"backend_build": "12800", "context_tokens": 4096},
                  {"backend_build": "12631", "context_tokens": 8192}):
        mismatched = architecture_compute_buffers(
            "inkling2_loop", int(other["context_tokens"]), 28, other["backend_build"], measured_cliff=cliff)
        assert mismatched["evidence"] == EVIDENCE_MEASURED_UPSTREAM      # fell back to the predicted model
    # A record without a detected cliff never applies.
    assert architecture_compute_buffers(
        "inkling2_loop", 4096, 28, "12631", measured_cliff={**cliff, "detected": False})["evidence"] \
        == EVIDENCE_MEASURED_UPSTREAM


# ------------------------------------------------------------------ Task 2: the detector itself
def test_probe_ladder_is_bounded_and_brackets_the_predicted_cliff():
    ladder = cliff_probe_ladder(inkling_like_model(), "12631")
    assert 2 <= len(ladder) <= CLIFF_PROBE_MAX_LOADS
    ubs = [s["ubatch"] for s in ladder]
    assert ubs == sorted(ubs, reverse=True) and ubs[0] == 512
    assert min(ubs) < 29        # the ladder reaches BELOW the predicted cliff: it measures, not assumes


def test_cliff_detection_requires_a_sharp_drop_not_a_slow_decline():
    sharp = [{"ubatch": 512, "ok": True, "compute_device_mib": 7300.0},
             {"ubatch": 58, "ok": True, "compute_device_mib": 7100.0},
             {"ubatch": 28, "ok": True, "compute_device_mib": 61.0}]
    cliff = cliff_in_probes(sharp)
    assert cliff and cliff["below_ubatch"] == 28 and cliff["above_ubatch"] == 58
    # A gradual decline is NOT a cliff.
    assert cliff_in_probes([{"ubatch": 512, "ok": True, "compute_device_mib": 7300.0},
                            {"ubatch": 58, "ok": True, "compute_device_mib": 7000.0},
                            {"ubatch": 28, "ok": True, "compute_device_mib": 6500.0}]) is None
    # Failed probes are skipped, not treated as zeros.
    assert cliff_in_probes([{"ubatch": 512, "ok": False, "error": "x"},
                            {"ubatch": 28, "ok": True, "compute_device_mib": 61.0}]) is None


@pytest.mark.asyncio
async def test_allocation_probe_measures_persists_and_reuses_evidence(monkeypatch):
    monkeypatch.setattr("services.hardware.profiler.probe_gpus", lambda: ([], None, None, []))
    stored: dict[str, dict] = {}

    class FakeDb:
        def get_json(self, key):
            if key == "hardware_last_scan":
                return {"fingerprint": "hw-1", "hardware": {"gpus": [{"name": "RTX 3070"}]}}
            return stored.get(key)
        def set_json(self, key, value):
            stored[key] = value
        def query(self, sql, params=()):
            if "model_artifacts" in sql:
                return [{"sha256": "a" * 64, "quant": "IQ4_NL"}]
            if "FROM kv" in sql:
                return [{"key": k} for k in stored]
            return []

    class Runtime:
        def __init__(self):
            self.loads = 0
        async def start(self, cfg, **kw):
            self.loads += 1
            self.last = cfg
            return {"ok": True}
        async def stop(self):
            pass

    def placement_for(cfg):
        # The real cliff: ub 28 collapses the reservation; everything above stays GiB-scale.
        big = cfg.ubatch >= 29
        return {"complete": True, "compute_device_mib": 7300.0 if big else 61.0}

    adapter = SimpleNamespace(backend_id="llama.cpp", manifest=SimpleNamespace(build="12631", executable_sha256="f" * 64),
                              tuning_dimensions=lambda: [SimpleNamespace(key="cpu_moe"),
                                                         SimpleNamespace(key="gpu_layers")])
    async def measured_placement():
        return placement_for(runtime.last)
    adapter.measured_placement = measured_placement

    runtime = Runtime()
    t = AutoTuner(None, runtime, adapter, FakeDb(), "m.gguf", "a", True)
    t.owner = "job"
    gg = inkling_like_model()
    cliff = await t._allocation_probe(gg, 4096)
    assert cliff and cliff["detected"] and cliff["below_ubatch"] == 28 and cliff["below_compute_mib"] == 61.0
    assert cliff["backend_build"] == "12631" and cliff["context_tokens"] == 4096
    assert runtime.loads <= CLIFF_PROBE_MAX_LOADS
    from services.performance import alloc_evidence as ae
    dims = t._probe_identity(gg, 4096, t._probe_family({"cpu_moe"}))
    key = ae.exact_key(dims)
    rec = stored[key]
    assert rec["detected"] is True and rec["evidence"] == "MEASURED_LOCAL"
    # Reliability concern 1: the record carries the FULL family identity — model hash and
    # quant, hardware fingerprint and GPU names, backend hash and build.
    f = rec["family"]
    assert f["artifact_sha256"] == "a" * 64 and f["quant"] == "IQ4_NL"
    assert f["hardware_fingerprint"] == "hw-1" and f["gpu_names"] == ["RTX 3070"]
    assert f["backend_build"] == "12631" and f["backend_sha256"] == "f" * 64
    assert f["cpu_moe"] is True and f["context_tokens"] == 4096
    assert ae.exact_match(rec, dims) is True
    # Individual measured points are persisted, not just the derived threshold.
    assert {p["ubatch"] for p in rec["points"]} >= {28, 58}
    # Reuse: a second probe on the same family performs NO loads and returns the same evidence.
    loads_before = runtime.loads
    again = await t._allocation_probe(gg, 4096)
    assert again == cliff and runtime.loads == loads_before
    # And a recorded NO-CLIFF result is also evidence: reused, not re-probed forever.
    stored[key] = {**stored[key], "detected": False, "cliff": None}
    t2 = AutoTuner(None, Runtime(), adapter, FakeDb(), "m.gguf", "a", True)
    t2.owner = "job"
    assert await t2._allocation_probe(gg, 4096) is None
    assert runtime.loads == loads_before


def test_planner_uses_measured_evidence_for_screening(monkeypatch):
    """The tuner's screen must pass the measured cliff to the planner: with local evidence,
    a ub-28 candidate is admitted even where the predicted model alone would differ."""
    gg = inkling_like_model()
    t = AutoTuner(None, SimpleNamespace(), SimpleNamespace(backend_id="llama.cpp"), None, "m.gguf", "a", True)
    t.measured_cliff = {"backend_build": "12631", "context_tokens": 4096, "detected": True,
                        "below_ubatch": 28, "below_compute_mib": 61.0,
                        "above_ubatch": 58, "above_compute_mib": 7300.0, "probe_loads": 4}
    verdict = t._screen({"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 512, "ubatch": 28},
                        4096, gg, 8192, 8192, 28000)
    assert verdict[0] == "run"


# ------------------------------------------------------------------ Task 4: the objective
@pytest.mark.asyncio
async def test_a_memory_tiny_but_slow_candidate_never_wins_on_latency(monkeypatch):
    """Task 4: Auto Optimize favors the fastest valid end-to-end execution. A configuration
    that shrinks VRAM at a large prompt-processing cost is measured and reported — and
    loses to the faster one under the latency objective."""
    import services.optimizer.tuner as tuner_mod
    adapter = SimpleNamespace(backend_id="ninfer", tuning_dimensions=lambda: [SimpleNamespace(key="cpu_moe")])

    class Runtime:
        port = 1
        def __init__(self):
            self.cfg = None
        async def start(self, cfg, **kw):
            self.cfg = cfg
            return {"ok": True}
        async def stop(self):
            pass
    runtime = Runtime()

    class Runner:
        telemetry = None
        async def run_suite(self, port, workloads, repeats):
            # The expert-host placement is memory-tiny but its prompts process 5x slower:
            # end-to-end wall time decides, not the VRAM saving.
            wall = 10.0 if runtime.cfg.cpu_moe else 2.0
            return [trial_row(wall, repeats)]
    monkeypatch.setattr("services.hardware.profiler.probe_gpus", lambda: ([], None, None, []))
    result = await AutoTuner(Runner(), runtime, adapter, None, "model", "id", True).run(
        "balanced", verify_repeats=2, trial_repeats=1)
    assert result["ok"] and result["winner"]["verified"]
    assert result["winner"]["config"].get("cpu_moe") is False, "the slow memory-saving config must not win"
    # The memory-saving candidate WAS measured (its trials are recorded) and lost on
    # end-to-end wall time — screening eliminated it before verification ever ran.
    pool = [r for r in result["results"] if r["config"].get("cpu_moe")]
    assert pool and all(r["score"] is None or r["score"] < result["winner"]["score"] for r in pool)


def trial_row(wall, repeats):
    trials = [dict(total_wall_s=wall, quality_ok=True, prompt_sha256=f"p{i}", output_sha256="o",
                   prompt_tokens=100, output_tokens=12, stream_complete=True, cache_n=0,
                   decode_tps=10, prefill_tps=20, ttft_ms=100) for i in range(repeats)]
    return {**trials[0], "requested": {"prompt_tokens": 1024, "output_tokens": 256}, "trials": trials,
            "correctness": {"passed": True}, "repeats_ok": repeats, "repeats_total": repeats}


# ------------------------------------------------------------------ Task 3: load evidence record
def test_load_evidence_record_carries_the_full_identification(monkeypatch):
    """Task 3: every successful load records identity, configuration and the engine's own
    allocations — separated per backend via the measured_placement key, and never mixed
    with another build's evidence."""
    from services.control import main as control
    stored = {}

    class FakeDb:
        def set_json(self, key, value):
            stored[key] = value
        def get_json(self, key):
            return stored.get(key)

    monkeypatch.setattr(control, "db", FakeDb())     # the module global holds the app's real DB
    monkey_build = SimpleNamespace(build="12631", executable_sha256="f" * 64)
    control._state["adapter"] = SimpleNamespace(manifest=monkey_build)
    measured = {"complete": True, "weights_device_mib": 469.16, "weights_host_mib": 16330.5,
                "kv_device_mib": 112.0, "kv_host_mib": 0.0, "compute_device_mib": 7607.91,
                "scalars": {"n_ctx": 4096, "n_ctx_slot": 4096}}
    status = {"backend_id": "llama.cpp", "artifact_id": "art1",
              "applied_config": {"context_tokens": 4096, "ubatch": 28, "batch": None,
                                  "flash_attn": "auto", "kv_k": "auto", "kv_v": "auto",
                                  "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 512,
                                  "cpu_expert_blocks": [6, 7], "parallel_slots": 1},
              "predicted_placement": {"components": {}}, "load_s": 120.0}
    control._save_measured(status, measured)
    rec = stored["measured_placement:llama.cpp:art1"]
    ev = rec["load_evidence"]
    assert ev["evidence"] == "MEASURED_LOCAL"
    assert ev["backend_build"] == "12631" and ev["executable_sha256"] == "f" * 64
    assert ev["context_tokens"] == 4096 and ev["microbatch"] == 28
    assert ev["expert_placement"] == {"cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 512,
                                      "cpu_expert_blocks": [6, 7]}
    assert ev["compute_reserved_mib"] == 7607.91 and ev["kv_allocated_mib"] == 112.0
    assert ev["weights_placement"] == {"device_mib": 469.16, "host_mib": 16330.5}
    # Dense models are untouched by the loop-specific planner (sanity on the same record path).
    assert "architecture_compute_buffers" not in memory_plan_sanity()


def memory_plan_sanity():
    from services.performance.memory_plan import memory_plan
    return memory_plan(dense_model(), {"context_tokens": 4096}, 8192, 8192, 28000, gpu_layers=999)


def test_placement_gate_still_guards_promotion_after_probe_changes():
    assert placement_gate({"placement_verification": {"checks": {"context": {"match": False}}}}) is False
    assert placement_gate({}) is True

