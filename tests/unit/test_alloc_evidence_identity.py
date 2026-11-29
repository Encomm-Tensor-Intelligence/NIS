"""Allocation-evidence identity and adaptive-probe reliability (concerns 1-2).

Pins the rule the whole calibration system now rests on: a compute-reservation
measurement belongs to ONE exact configuration family (model file, machine, backend
binary, context, placement, execution modes). Related families get a boundary hint for
where to probe next — never the numbers. No GPU, no real loads: probes run against the
same stub engines the other suites use.
"""
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")

from services.performance import alloc_evidence as ae
from services.optimizer.tuner import AutoTuner


def _family(**overrides):
    dims = ae.family_dimensions(
        backend_id="llama.cpp", backend_build="12631", backend_sha256="f" * 64,
        hardware_fingerprint="hw-1", gpu_names=["RTX 3070"], artifact_sha256="a" * 64,
        quant="IQ4_NL", arch="inkling2_loop",
        config={"context_tokens": 4096, "gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 0,
                "flash_attn": "auto", "kv_k": "auto", "kv_v": "auto", "ubatch": 512})
    return {**dims, **overrides} if overrides else dims


def _evidence_record(family):
    return {"family": family, "detected": True, "evidence": "MEASURED_LOCAL",
            "points": [{"ubatch": 512, "ok": True, "compute_device_mib": 7300.0},
                       {"ubatch": 28, "ok": True, "compute_device_mib": 61.0}],
            "cliff": {"above_ubatch": 512, "above_compute_mib": 7300.0,
                      "below_ubatch": 28, "below_compute_mib": 61.0}}


def test_mismatched_identity_can_never_reuse_allocation_measurements():
    dims = _family()
    record = _evidence_record(dims)
    assert ae.exact_match(record, dims)
    mutations = {
        "other model file": {"artifact_sha256": "b" * 64},
        "other quantization": {"quant": "Q8_0"},
        "other machine": {"hardware_fingerprint": "hw-2"},
        "other GPU": {"gpu_names": ["RTX 4090"]},
        "other backend binary": {"backend_sha256": "e" * 64},
        "other backend build": {"backend_build": "12800"},
        "other backend kind": {"backend_id": "ninfer"},
        "other context": {"context_tokens": 8192},
        "other slots": {"parallel_slots": 2},
        "other GPU layers": {"gpu_layers": 26},
        "experts on GPU instead": {"cpu_moe": False},
        "partial host experts": {"n_cpu_moe": 4},
        "different expert override": {"cpu_expert_blocks": [6, 7]},
        "expert cache set": {"moe_cache_mib": 1024},
        "flash attention forced": {"flash_attn": "on"},
        "op-offload disabled": {"op_offload": "off"},
        "batch pinned": {"batch": 256},
        "KV quantized": {"kv_k": "q8_0", "kv_v": "q8_0"},
    }
    for why, mutation in mutations.items():
        assert not ae.exact_match(record, {**dims, **mutation}), f"must not match: {why}"
    # An unattributed record (no stored family) never matches anything.
    assert not ae.exact_match({"points": [{"ubatch": 28, "ok": True}]}, dims)


def test_related_family_gives_a_boundary_hint_never_numbers():
    dims = _family()
    related = _evidence_record(_family(cpu_moe=False, moe_cache_mib=0))
    assert not ae.exact_match(related, dims)
    assert ae.related_match(related, dims)
    assert ae.boundary_hint(related) == {"below_ubatch": 28, "above_ubatch": 512}
    # A cross-model record is not even related: different file, different world.
    assert not ae.related_match(_evidence_record(_family(artifact_sha256="b" * 64, cpu_moe=False)), dims)


def test_planner_override_carries_points_and_regime_numbers():
    out = ae.measured_cliff_for_planner(_evidence_record(_family()))
    assert out["detected"] is True and out["evidence"] == "MEASURED_LOCAL"
    assert out["below_compute_mib"] == 61.0 and out["above_compute_mib"] == 7300.0
    assert {p["ubatch"] for p in out["points"]} == {28, 512}
    # An ok->fail boundary has no above-side number; the planner must handle None.
    rec = _evidence_record(_family())
    rec["cliff"] = {"above_ubatch": 58, "above_compute_mib": None, "above_failed": True,
                    "below_ubatch": 28, "below_compute_mib": 61.0}
    out = ae.measured_cliff_for_planner(rec)
    assert out["above_compute_mib"] is None and out["below_compute_mib"] == 61.0
    from services.performance.memory_plan import architecture_compute_buffers
    charged = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631",
                                           measured_cliff={**out, "context_tokens": 4096})
    # The above regime failed to allocate, but THIS record has a real measured point at
    # ub 512: that measurement is charged directly.
    assert charged["mib"] == 7300.0
    # The truly unmeasured-above case (only the small side loaded) charges the nearest point.
    rec2 = _evidence_record(_family())
    rec2["points"] = [{"ubatch": 28, "ok": True, "compute_device_mib": 61.0}]
    rec2["cliff"] = {"above_ubatch": 58, "above_compute_mib": None, "above_failed": True,
                     "below_ubatch": 28, "below_compute_mib": 61.0}
    out2 = ae.measured_cliff_for_planner(rec2)
    charged2 = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631",
                                            measured_cliff={**out2, "context_tokens": 4096})
    assert charged2["mib"] == 61.0 and "nearest" in charged2["provenance"].lower()


# ------------------------------------------------------------------ adaptive probing
def _probe_env(monkeypatch, start_results, placement_by_ub):
    """A stub world for the probe: start_results maps ubatch -> start dict (a missing key
    means success); placement_by_ub maps ubatch -> measured placement."""
    monkeypatch.setattr("services.hardware.profiler.probe_gpus", lambda: ([], None, None, []))
    stored: dict = {}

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

    state = {"last": None, "loads": 0, "cancel_after": None}

    class Runtime:
        async def start(self, cfg, **kw):
            state["loads"] += 1
            state["last"] = cfg
            t = state.get("tuner")
            if t is not None and state["cancel_after"] and state["loads"] >= state["cancel_after"]:
                t.cancel = True                # the user cancels mid-probe
            result = start_results.get(cfg.ubatch, {"ok": True})
            return result
        async def stop(self):
            pass

    async def measured_placement():
        cfg = state["last"]
        return placement_by_ub.get(cfg.ubatch, {}) if cfg else {}
    adapter = SimpleNamespace(backend_id="llama.cpp", manifest=SimpleNamespace(build="12631",
                                                                              executable_sha256="f" * 64),
                              tuning_dimensions=lambda: [SimpleNamespace(key="cpu_moe")])
    adapter.measured_placement = measured_placement
    tuner = AutoTuner(None, Runtime(), adapter, FakeDb(), "m.gguf", "a", True)
    tuner.owner = "job"
    tuner.state = state
    state["tuner"] = tuner
    return tuner, stored, state


def test_probe_stops_once_a_failed_high_side_brackets_the_cliff(monkeypatch):
    """Two loads, not four: ub 28 loads small, the predicted high side fails to allocate —
    the boundary is already bracketed, and probing 116/232 would clarify nothing."""
    tuner, stored, state = _probe_env(
        monkeypatch,
        start_results={58: {"ok": False, "problems": "CUDA error: out of memory"},
                       116: {"ok": False, "problems": "CUDA error: out of memory"},
                       232: {"ok": False, "problems": "CUDA error: out of memory"}},
        placement_by_ub={28: {"complete": True, "compute_device_mib": 61.0}})
    cliff = tuner.state and asyncio_run_probe(tuner)
    assert cliff and cliff["detected"]
    assert cliff["below_ubatch"] == 28 and cliff["below_compute_mib"] == 61.0
    assert cliff["above_compute_mib"] is None and cliff["above_ubatch"] == 58
    assert state["loads"] == 2


def asyncio_run_probe(tuner):
    import asyncio
    from tests.unit.synthetic import inkling_like_model
    return asyncio.run(tuner._allocation_probe(inkling_like_model(), 4096))


def test_probe_is_cancellable_and_keeps_partial_evidence(monkeypatch):
    tuner, stored, state = _probe_env(
        monkeypatch, start_results={},
        placement_by_ub={28: {"complete": True, "compute_device_mib": 7300.0},
                         58: {"complete": True, "compute_device_mib": 7300.0}})
    state["cancel_after"] = 2                 # the user cancels as the second load begins
    result = asyncio_run_probe(tuner)
    assert result is None                     # cancelled before any cliff was found
    recs = [r for r in stored.values() if isinstance(r, dict) and r.get("points")]
    assert recs and recs[0]["detected"] is False          # partial evidence, honestly undetected
    assert len(recs[0]["points"]) == 2


def test_related_family_hint_moves_the_first_probe(monkeypatch):
    """A related family's discovered boundary is used exactly once: to start THIS family's
    probe at the hinted size instead of the predicted default."""
    from tests.unit.synthetic import inkling_like_model
    tuner, stored, state = _probe_env(
        monkeypatch, start_results={},
        placement_by_ub={20: {"complete": True, "compute_device_mib": 61.0}})
    seen: list[int] = []

    class RecordingRuntime:
        async def start(self, cfg, **kw):
            seen.append(cfg.ubatch)
            state["last"] = cfg
            tuner.cancel = True            # one probe proves the hint was used; then stop
            return {"ok": True}
        async def stop(self):
            pass
    tuner.runtime = RecordingRuntime()

    related_dims = _family(cpu_moe=False)
    rec = _evidence_record(related_dims)
    rec["cliff"] = {"above_ubatch": 40, "above_compute_mib": 7300.0,
                    "below_ubatch": 20, "below_compute_mib": 61.0}
    stored[ae.exact_key(related_dims)] = rec
    import asyncio
    asyncio.run(tuner._allocation_probe(inkling_like_model(), 4096))
    assert seen and seen[0] == 20, f"the hint must start the probe at ub 20, started at {seen}"


def test_exact_evidence_reuse_performs_zero_loads(monkeypatch):
    from tests.unit.synthetic import inkling_like_model
    tuner, stored, state = _probe_env(
        monkeypatch, start_results={}, placement_by_ub={})
    dims = tuner._probe_identity(inkling_like_model(), 4096, tuner._probe_family({"cpu_moe"}))
    stored[ae.exact_key(dims)] = _evidence_record(dims)
    import asyncio
    result = asyncio.run(tuner._allocation_probe(inkling_like_model(), 4096))
    assert result and result["detected"] and result["below_compute_mib"] == 61.0
    assert state["loads"] == 0, "exact-family evidence must be reused without any load"
