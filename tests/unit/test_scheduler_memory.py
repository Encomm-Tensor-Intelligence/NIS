"""Scheduler weight-copy memory model (issue #32910) — planner and optimizer regressions.

The historical ~7.6 GiB Inkling compute buffer is a llama.cpp SCHEDULER DEFECT
(``ggml_backend_sched_split_graph`` caches device-side copies of host-resident weights
for the whole graph; a looped graph visits the same blocks once per pass, so all copies
coexist), not an 8 GB hardware limit. These tests pin the corrected, path-specific
model: charged only on the copy path, avoided (with their own evidence and costs) on
the --no-op-offload and sub-cliff-microbatch paths, and gated on a future merged fix.

Every performance number is synthetic or upstream-documented; no GPU is touched.
"""
import sys

import pytest

sys.path.insert(0, ".")

from services.models.architecture import classify_gguf
from services.performance import costmodel as cm
from services.performance import preflight as pf
from services.performance.memory_plan import (INKLING_UB28_COMPUTE_MEASURED_MIB, MIB,
                                              architecture_compute_buffers, expert_memory_split,
                                              inkling_scheduler_copy_state, memory_plan)
from services.optimizer.tuner import build_plan
from tests.unit.synthetic import dense_model, inkling_like_model

GPU_3070 = {"name": "NVIDIA GeForce RTX 3070", "vram_total_mib": 8192, "vram_free_mib": 8192,
            "pcie_gen": 4, "pcie_link_width": 16}
REPORT_3070 = {"gpus": [GPU_3070], "cpu_physical_cores": 8, "cpu_logical_cores": 16,
               "cpu_model": "AMD Ryzen 7 3700X", "ram_total_mib": 32768,
               "ram_modules": [{"capacity_mib": 16384, "clock_mhz": 3200}] * 2,
               "ram_bus_peak_gbps": 51.2, "ram_bus_peak_provenance": "ESTIMATED(SMBIOS)"}
HW_8G = {"vram_total_mib": 8192, "vram_free_mib": 8192, "ram_total_mib": 32768,
         "ram_available_mib": 28000, "shared_vram_mib": 16384}
LIM = cm.limits(REPORT_3070)
DIM_FULL = {"gpu_layers", "cpu_moe", "moe_cache_mib", "moe_cache_cpu_share", "n_cpu_moe",
            "load_mode", "ubatch", "override_tensor", "op_offload"}


# ------------------------------------------------------------------ the model itself
def test_copy_path_is_charged_only_where_it_applies():
    assert architecture_compute_buffers("llama", 4096, 512) is None
    charged = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631")
    assert charged["applies"] is True and charged["mib"] >= 7100
    assert "scheduler weight-copy lifetime" in charged["provenance"]
    assert "no PR as of 2026-11-28" in charged["fix_status"] or "no released" in charged["fix_status"]


def test_below_the_ub_cliff_the_term_is_avoided_at_a_measured_small_size():
    out = architecture_compute_buffers("inkling2_loop", 4096, 28, "12631")
    assert out["applies"] is False and out["mib"] == INKLING_UB28_COMPUTE_MEASURED_MIB
    assert "microbatch" in out["prefill_penalty"]
    # The cliff boundary itself comes from the upstream report (28 ok, 29 triggers; ROCm 31/32).
    assert inkling_scheduler_copy_state("inkling2_loop", 28, "12631")["applies"] is False
    assert inkling_scheduler_copy_state("inkling2_loop", 29, "12631")["applies"] is True


def test_no_op_offload_avoids_the_term_and_says_what_it_costs():
    out = architecture_compute_buffers("inkling2_loop", 4096, 512, "12631", op_offload="off")
    assert out["applies"] is False and out["mib"] is None
    assert "44 tok/s prefill" in out["prefill_penalty"] and "300" in out["prefill_penalty"]
    assert "UNKNOWN" in out["provenance"] and out["evidence"] == "HEURISTIC"


def test_a_future_merged_fix_turns_the_term_off_for_that_build_only(monkeypatch):
    monkeypatch.setattr("services.performance.memory_plan.INKLING_SCHED_FIXED_MIN_BUILD", 13000)
    assert architecture_compute_buffers("inkling2_loop", 4096, 512, 13000)["applies"] is False
    assert architecture_compute_buffers("inkling2_loop", 4096, 512, 12999)["applies"] is True
    assert architecture_compute_buffers("inkling2_loop", 4096, 512, None)["applies"] is True
    # The graph-side attention-bias gate still works independently.
    monkeypatch.setattr("services.performance.memory_plan.INKLING_SCHED_FIXED_MIN_BUILD", None)
    monkeypatch.setattr("services.performance.memory_plan.INKLING_BIAS_FIX_MIN_BUILD", 13000)
    assert architecture_compute_buffers("inkling2_loop", 4096, 512, 13000)["applies"] is False


def test_the_modeled_copies_come_from_this_files_own_host_resident_tensor_bytes():
    """The breakdown uses exact tensor bytes of the revisited blocks — not a constant."""
    gg = inkling_like_model()
    cfg = {"context_tokens": 4096, "gpu_layers": "max", "cpu_moe": True, "backend_build": "12631"}
    plan = memory_plan(gg, cfg, 12288, 12288, 28000, gpu_layers=999)
    ab = plan["architecture_compute_buffers"]
    assert ab["applies"] is True
    modeled = ab["components"]["scheduler_copies_modeled_mib"]
    # The fixture revisits blocks 6..17; BOTH expert tensors of those blocks (two per
    # block) are exactly the modeled copies.
    expected = sum(t.stored_bytes for t in gg.tensors.values()
                   if t.name.startswith("blk.") and "exps" in t.name
                   and 6 <= int(t.name.split(".")[1]) < 18) / MIB
    assert modeled == pytest.approx(expected, rel=0.01)
    assert modeled > 0
    assert "7,607.91" in ab["components"]["composition_note"]


# ------------------------------------------------------------------ planner outcomes
def test_looped_moe_on_8gb_has_feasible_gpu_bearings_via_the_workaround_paths():
    """The headline correction: the old planner called every GPU-bearing Inkling placement
    impossible on 8 GB because it charged the defective allocation unconditionally. With
    the path-specific model, expert-host placements below the cliff FIT and become
    measurable — while the default path still honestly reports NEEDS_MORE_MEMORY."""
    gg = inkling_like_model()
    base = {"context_tokens": 4096, "gpu_layers": 999, "cpu_moe": True, "backend_build": "12631"}
    default = memory_plan(gg, {**base}, 8192, 8192, 28000, gpu_layers=999)
    assert default["feasibility"] == "NEEDS_MORE_MEMORY"          # the defect, honestly charged
    assert default["components"]["compute_buffers_mib_heuristic"] >= 7000
    workaround = memory_plan(gg, {**base, "ubatch": 28}, 8192, 8192, 28000, gpu_layers=999)
    assert workaround["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK")
    assert workaround["components"]["weights_non_expert_vram_mib"] > 0   # all shared weights on the GPU
    assert workaround["components"]["weights_expert_ram_mib"] > 0        # all experts in host RAM
    assert workaround["components"]["compute_buffers_mib_heuristic"] < 200   # the defect is gone on this path
    assert any("microbatch" in w or "ub" in w for w in workaround["warnings"])
    offload = memory_plan(gg, {**base, "extra_args": ["--no-op-offload"]}, 8192, 8192, 28000, gpu_layers=999)
    assert offload["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK")
    assert any("44 tok/s prefill" in x for x in offload["backend_limits"])
    # Configurations that genuinely cannot fit are still refused: full-GPU experts on 8 GB.
    full_gpu = memory_plan(gg, {**base, "ubatch": 28, "cpu_moe": False}, 8192, 8192, 28000, gpu_layers=999)
    assert full_gpu["feasibility"] == "NEEDS_MORE_MEMORY"


def test_preflight_verdict_is_hybrid_not_unsupported_on_8gb_and_names_the_tradeoff():
    gg = inkling_like_model()
    facts = classify_gguf(gg)
    r = pf.analyze(gg, facts, 4096, HW_8G, LIM, arch_support={"level": "builtin"}, backend_available=True)
    assert r["verdict"]["verdict"] in ("HYBRID", "SLOW EXPECTED")
    assert r["verdict"]["code"] != "INSUFFICIENT_MEMORY"
    assert r["best"]["config"].get("ubatch") == 28
    assert r["scheduler_workaround"]["kind"] == "microbatch"
    assert "much slower" in r["scheduler_workaround"]["note"]
    assert any(c["config"].get("ubatch") == 28 and c["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK")
               for c in r["candidates"])


def test_dense_models_are_never_affected_by_the_looped_model():
    p = memory_plan(dense_model(), {"context_tokens": 4096, "backend_build": "12631"}, 8192, None, None)
    assert "architecture_compute_buffers" not in p
    assert p["components"]["compute_buffers_mib_heuristic"] < 1000
    assert inkling_scheduler_copy_state("llama", 28, "12631")["applies"] is False


# ------------------------------------------------------------------ optimizer integration
def test_tuner_searches_the_workaround_paths_for_looped_models():
    gg = inkling_like_model()
    plan = build_plan("llama.cpp", True, DIM_FULL, gg, context_tokens=4096,
                      vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    ub_group = next(g for g in plan["groups"] if g["stage"] == "ubatch")
    assert ub_group["configs"][0] == {"ubatch": 28}                    # the diagnostic first
    assert {"ubatch": 256} in ub_group["configs"]
    offload = [g for g in plan["groups"] if g["stage"] == "op-offload"]
    assert offload and offload[0]["configs"] == [{"extra_args": ["--no-op-offload"]}]
    assert "slower prompt processing" in offload[0]["name"]            # the cost is named
    # Without the documented flag there is no such candidate; and dense models get neither.
    plan2 = build_plan("llama.cpp", True, DIM_FULL - {"op_offload"}, gg, context_tokens=4096,
                       vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    assert all(g["stage"] != "op-offload" for g in plan2["groups"])
    plan3 = build_plan("llama.cpp", False, DIM_FULL, dense_model(), context_tokens=4096,
                       vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    assert all(g["stage"] != "op-offload" for g in plan3["groups"])
    assert all(c.get("ubatch") != 28 for g in plan3["groups"] for c in g["configs"])


def test_the_screening_planner_skips_only_what_genuinely_cannot_fit():
    """The tuner's screen keeps the workaround candidates (they fit) and still skips the
    defective-path placements — the skip reason names the defect, not 'the hardware'."""
    from services.optimizer.tuner import AutoTuner
    from types import SimpleNamespace
    adapter = SimpleNamespace(backend_id="llama.cpp")
    t = AutoTuner(None, SimpleNamespace(), adapter, None, "x.gguf", "a", True)
    gg = inkling_like_model()
    verdict_defect = t._screen({"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 512}, 4096, gg, 8192, 8192, 28000)
    assert verdict_defect[0] == "skip" and "VRAM" in verdict_defect[1]
    verdict_ub28 = t._screen({"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 512, "ubatch": 28},
                             4096, gg, 8192, 8192, 28000)
    assert verdict_ub28[0] == "run"
