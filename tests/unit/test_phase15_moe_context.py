"""Phase 15: universal MoE planning (Part A) and user-controlled context (Part B/C).

Every model here is synthetic (tests/unit/synthetic.py): no real weights are loaded,
no GPU is touched, and no real benchmark runs. Where the AutoTuner is exercised it
runs against stubs that return synthetic measurements, exactly like test_research.py.
"""
import json
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")

from services.models.architecture import classify_gguf
from services.performance import costmodel as cm
from services.performance import preflight as pf
from services.performance.memory_plan import memory_plan
from services.performance.moe_plan import (BUDGET_KEYS, MIB, cache_ladder, calibrated_cache_candidates,
                                           expert_layer_bytes, measured_cache_points, moe_budgets,
                                           moe_facts, moe_strategies)
from services.optimizer.tuner import (WORKLOAD_PRESETS, AutoTuner, build_plan, seed_config,
                                      verified_request, workload_of)
from tests.unit.synthetic import dense_model, inkling_like_model, moe_model

# An 8 GB card with plenty of system RAM, the reference shape of this project's tests.
GPU_3070 = {"name": "NVIDIA GeForce RTX 3070", "vram_total_mib": 8192, "vram_free_mib": 8192,
            "pcie_gen": 3, "pcie_link_width": 16}
REPORT_3070 = {"gpus": [GPU_3070], "cpu_physical_cores": 8, "cpu_logical_cores": 16,
               "cpu_model": "AMD Ryzen 7 3700X", "ram_total_mib": 32768,
               "ram_modules": [{"capacity_mib": 16384, "clock_mhz": 3200}] * 2,
               "ram_bus_peak_gbps": 51.2, "ram_bus_peak_provenance": "ESTIMATED(SMBIOS)"}
HW_8G = {"vram_total_mib": 8192, "vram_free_mib": 8192, "ram_total_mib": 32768,
         "ram_available_mib": 28000, "shared_vram_mib": 16384, "report": REPORT_3070}
LIM = cm.limits(REPORT_3070)
DIM_FULL = {"gpu_layers", "cpu_moe", "moe_cache_mib", "moe_cache_cpu_share", "n_cpu_moe",
            "load_mode", "ubatch", "batch", "threads"}
DIM_FLAGS = {"--cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share", "--n-cpu-moe", "gpu_layers"}


def plan_of(gg, cfg):
    return memory_plan(gg, cfg, HW_8G["vram_total_mib"], HW_8G["vram_free_mib"],
                       HW_8G["ram_available_mib"], gpu_layers=cfg.get("gpu_layers", 999))


def pf_analyze(gg, ctx=8192, hw=None, **kw):
    facts = classify_gguf(gg)
    kw.setdefault("arch_support", {"level": "builtin"})
    kw.setdefault("backend_available", True)
    return pf.analyze(gg, facts, ctx, hw or HW_8G, LIM, **kw)


# ---------------------------------------------------------------- Part A1
def test_moe_architecture_is_recognized_from_its_own_metadata():
    mf = moe_facts(moe_model())
    assert mf["is_moe"] is True and mf["n_experts"] == 32 and mf["n_experts_active"] == 4
    assert mf["routed_layers"] == 6 and mf["expert_bytes_total"] > 0
    assert mf["expert_fraction_per_token"] == pytest.approx(4 / 32)
    dense = moe_facts(dense_model())
    assert dense["is_moe"] is False and dense["expert_bytes_total"] is None or dense["expert_bytes_total"] == 0
    assert classify_gguf(inkling_like_model())["model_type"] == "looped-moe"


def test_expert_tensor_memory_accounting_is_exact_and_follows_placement():
    gg = moe_model(experts_mib=6000, shared_mib=900)
    layers = expert_layer_bytes(gg)
    assert layers["n_routed_layers"] == 6
    assert layers["expert_bytes_total"] == sum(layers["expert_bytes_per_layer"].values())
    # All experts host-resident: their full stored size is in RAM, none on the GPU.
    plan = plan_of(gg, {"context_tokens": 8192, "gpu_layers": 999, "cpu_moe": True})
    assert plan["components"]["weights_expert_ram_mib"] == pytest.approx(6000, rel=0.02)
    assert plan["components"]["weights_expert_vram_mib"] == 0
    # Experts on the GPU: the split flips and the host share disappears.
    plan_gpu = plan_of(gg, {"context_tokens": 8192, "gpu_layers": 999})
    assert plan_gpu["components"]["weights_expert_vram_mib"] > 0
    assert plan_gpu["components"]["weights_expert_ram_mib"] == 0


def test_looped_layer_accounting_distinguishes_physical_blocks_from_execution_slots():
    gg = inkling_like_model()
    layers = expert_layer_bytes(gg)
    assert layers["n_blocks"] == 24 and layers["looped"] is True
    assert layers["execution_slots"] == 48          # 24 physical blocks, 3 passes over [6, 18)
    plan = plan_of(gg, {"context_tokens": 4096, "gpu_layers": "max"})
    assert plan["inkling_weight_policy"]["state_slots"] == 48


def test_shared_weights_stay_on_the_gpu_regardless_of_expert_cache_size():
    """A6: the expert cache must never be bought with shared-weight residency."""
    gg = moe_model()
    cfg_small = {"context_tokens": 8192, "gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 0}
    cfg_large = {"context_tokens": 8192, "gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 2048}
    chunk_bytes = 900 * MIB                    # one routed-expert layer chunk
    small = moe_budgets(plan_of(gg, cfg_small), cfg_small, chunk_bytes)
    large = moe_budgets(plan_of(gg, cfg_large), cfg_large, chunk_bytes)
    assert small["budgets"]["shared_gpu_mib"] == large["budgets"]["shared_gpu_mib"] > 0
    assert large["budgets"]["expert_cache_mib"] == 2048
    # Every budget key exists, and the transfer buffer is only charged for pure streaming.
    assert set(small["budgets"]) == set(BUDGET_KEYS)
    assert small["budgets"]["transfer_buffer_mib"] is not None      # streaming: a chunk is charged
    assert large["budgets"]["transfer_buffer_mib"] is None          # cached: no upload buffer assumed


# ---------------------------------------------------------------- Part A2/A3
def test_strategies_are_distinct_and_cover_host_cache_and_calibrated_modes():
    """Task 2: every strategy is a different effective command. There is no separate
    'cache disabled' strategy: the engine's cache default IS disabled (verified in the
    build's --help), so it would duplicate --cpu-moe under another name."""
    gg = moe_model()
    facts = moe_facts(gg)
    strat = {s["key"]: s for s in moe_strategies(
        gg, facts, {"context_tokens": 8192}, HW_8G, DIM_FULL,
        vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)}
    assert "C" not in strat, "the cache-disabled duplicate must stay removed"
    assert {"A", "B", "D", "E"} <= set(strat)
    assert strat["A"]["config"].get("cpu_moe") in (False, None)     # experts stay on the GPU
    assert strat["B"]["config"]["cpu_moe"] is True and strat["B"]["config"].get("moe_cache_mib") in (0, None)
    assert strat["D"]["config"]["moe_cache_mib"] > 0                # cache + miss scheduling
    # E is a procedure, not a configuration: it must never emit a concrete duplicate of D.
    assert strat["E"]["config"] is None
    # Every kept strategy carries a real plan and the eight budgets.
    for s in strat.values():
        if s.get("plan"):
            assert "feasibility" in s["plan"] and set(s["budgets"]) == set(BUDGET_KEYS)


def test_equivalent_configurations_are_deduplicated_before_any_load():
    """Task 2: configurations that would produce the same engine command are measured once."""
    from services.optimizer.tuner import engine_command_key
    assert engine_command_key({"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 0}) == \
           engine_command_key({"gpu_layers": 999, "cpu_moe": True})
    assert engine_command_key({"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 1024,
                               "moe_cache_cpu_share": 0.5}) != \
           engine_command_key({"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 1024})
    # And after the search's own delta-on-best-placement merging, no two candidates in a
    # realistic MoE search share an effective command (share deltas only exist on a cache).
    from tests.unit.synthetic import moe_model as _moe
    plan = build_plan("llama.cpp", True, DIM_FULL, _moe(), context_tokens=8192,
                      vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    complete = ("placement", "residency", "fallback", "budgets", "predicted", "incumbent")
    placement = None
    keys: list[tuple] = []
    for g in plan["groups"]:
        if g["stage"] in complete:
            placement = None
        elif placement is None:
            continue        # the tuner skips refinement groups until a placement is measured
        for c in g["configs"]:
            full = {**placement, **c} if placement else dict(c)
            keys.append(engine_command_key(full))
        if g["stage"] in complete and placement is None and g["configs"]:
            placement = dict(g["configs"][0])       # best-tracking stand-in: first explicit placement
    assert len(keys) == len(set(keys)), "two candidate configs share one effective command"


def test_unsupported_moe_execution_modes_are_never_simulated():
    """A build without the MoE flags gets no expert strategies: nothing is invented."""
    gg = moe_model()
    facts = moe_facts(gg)
    strat = {s["key"]: s for s in moe_strategies(
        gg, facts, {"context_tokens": 8192}, HW_8G, {"gpu_layers", "threads"},
        vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)}
    assert strat["A"]["supported"] is True
    for key in ("B", "D", "E"):
        assert strat[key]["supported"] is False and strat[key]["rejected"]
        assert "plan" not in strat[key]


def test_expert_cache_ladder_is_screened_by_real_memory_budgets():
    gg = moe_model()
    facts = moe_facts(gg)
    ladder = cache_ladder(gg, facts, {"context_tokens": 8192}, HW_8G, DIM_FULL,
                          vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    assert ladder, "a 6 GB-expert model on an 8 GB card must have some feasible cache"
    assert [r["moe_cache_mib"] for r in ladder] == sorted((r["moe_cache_mib"] for r in ladder), reverse=True)
    for row in ladder:
        if row["fits"]:
            assert row["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK")
        else:
            assert row["reason"]
    # A tiny card rejects the big caches outright instead of benchmarking a paging load.
    tiny = cache_ladder(gg, facts, {"context_tokens": 8192}, HW_8G, DIM_FULL,
                        vram_total_mib=2048, vram_free_mib=2048, ram_available_mib=28000)
    assert all(r["moe_cache_mib"] <= 4096 for r in tiny if r["fits"])


def test_zero_cpu_share_is_a_real_searched_strategy_not_a_default():
    gg = moe_model()
    plan = build_plan("llama.cpp", True, DIM_FULL, gg, context_tokens=8192,
                      vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    share_group = next(g for g in plan["groups"] if g["stage"] == "share")
    shares = {c["moe_cache_cpu_share"] for c in share_group["configs"]}
    assert shares == {0.0, 1.0}          # upload-everything and compute-everything both measured


def test_cache_ladder_in_build_plan_is_memory_screened_not_fixed():
    gg = moe_model()
    plan = build_plan("llama.cpp", True, DIM_FULL, gg, context_tokens=8192,
                      vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    cache_group = next(g for g in plan["groups"] if g["stage"] == "cache")
    sizes = [c["moe_cache_mib"] for c in cache_group["configs"]]
    assert sizes and all(isinstance(s, int) and s > 0 for s in sizes)
    # Every offered size fits at this context with the same planner that screens trials.
    for s in sizes:
        p = plan_of(gg, {"context_tokens": 8192, "gpu_layers": 999, "cpu_moe": True,
                         "moe_cache_mib": s, "flash_attn": "on", "moe_cache_cpu_share": 0.5})
        assert p["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK"), f"cache {s} should not have been offered"


# ---------------------------------------------------------------- Part A4
def test_calibrated_cache_search_interpolates_real_points_only():
    prior = [{"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 512, "moe_cache_cpu_share": 0.5},
              "decode_tps": 9.0},
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 2048, "moe_cache_cpu_share": 0.5},
              "decode_tps": 12.0},
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 8192, "moe_cache_cpu_share": 0.5},
              "decode_tps": 11.0},
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 512, "moe_cache_cpu_share": 0.5},
              "decode_tps": 8.0},                       # duplicate point: median, not max
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 4096},
              "decode_tps": 99.0}]                      # error-free but unusable shape: no share
    points = measured_cache_points(prior)
    by_size = {p["moe_cache_mib"]: p["decode_tps"] for p in points if p["moe_cache_cpu_share"] == 0.5}
    assert by_size[512] == pytest.approx(8.5)           # median of the repeats
    cands = calibrated_cache_candidates(points, DIM_FULL, {(512, 0.5), (2048, 0.5), (8192, 0.5)},
                                        [1024, 4096])
    interior = next(c for c in cands if c["moe_cache_mib"] == 4096)
    assert interior["basis"].startswith("INTERPOLATED")
    assert interior["expected_decode_tps"] == pytest.approx(11.5, abs=0.3)   # between 12 and 11
    # No measured points -> no calibrated candidates. Nothing is extrapolated from nothing.
    assert calibrated_cache_candidates([], DIM_FULL, set(), [1024]) == []


def test_calibrated_group_only_appears_with_prior_measurements():
    gg = moe_model()
    plain = build_plan("llama.cpp", True, DIM_FULL, gg, context_tokens=8192,
                       vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    assert all(g["stage"] != "cache-calibrated" for g in plain["groups"])
    # Priors with an interior peak at CPU-share 0.0 (not the ladder's 0.5 grid): the
    # calibrated search proposes the untested combination on the curve's shoulder.
    prior = [{"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 512, "moe_cache_cpu_share": 0.0},
              "decode_tps": 5.0},
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 2048, "moe_cache_cpu_share": 0.0},
              "decode_tps": 12.0},
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 8192, "moe_cache_cpu_share": 0.0},
              "decode_tps": 9.0}]
    with_prior = build_plan("llama.cpp", True, DIM_FULL, gg, context_tokens=8192,
                            vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000, prior=prior)
    cal = [g for g in with_prior["groups"] if g["stage"] == "cache-calibrated"]
    assert cal and cal[0]["configs"]
    assert all(c.get("moe_cache_cpu_share") == 0.0 for c in cal[0]["configs"])
    assert all(c["moe_cache_mib"] not in (512, 2048, 8192) for c in cal[0]["configs"])
    assert "ESTIMATED" in cal[0]["name"]


def test_upstream_moe_flag_names_are_accepted_as_capability_evidence():
    """The adapter's flag dialect and the tuner's logical dialect mean the same thing."""
    gg = moe_model()
    facts = moe_facts(gg)
    by_flags = moe_strategies(gg, facts, {"context_tokens": 8192}, HW_8G, DIM_FLAGS,
                              vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    by_logical = moe_strategies(gg, facts, {"context_tokens": 8192}, HW_8G, DIM_FULL,
                                vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    assert {s["key"]: s["supported"] for s in by_flags} == {s["key"]: s["supported"] for s in by_logical}


# ---------------------------------------------------------------- Part A5
def test_workload_presets_cover_the_documented_shapes():
    assert set(WORKLOAD_PRESETS) >= {"short", "balanced", "long_prompt", "long_response", "chat", "throughput"}
    assert workload_of("long_prompt")["prompt_tokens"] > workload_of("chat")["prompt_tokens"]
    assert workload_of("long_response")["output_tokens"] > workload_of("short")["output_tokens"]
    assert workload_of("nonsense") == WORKLOAD_PRESETS["balanced"]
    assert workload_of({"prompt_tokens": 31337, "output_tokens": 7}) == {"prompt_tokens": 31337, "output_tokens": 7}


# ---------------------------------------------------------------- Part A6 / P0
def test_n_cpu_moe_selects_the_first_layers_and_is_not_loop_aware():
    """P0 ground truth: --n-cpu-moe N keeps the FIRST N layers' experts in host memory
    (the build's own --help says so). For Inkling's loop ([6, 18) visited 3 times over 24
    blocks), N=13 parks blocks 0..12 — overlapping only PART of the repeated region and
    also capturing the once-run blocks 0..5. It must never be labeled loop-aware."""
    gg = inkling_like_model()
    plan = plan_of(gg, {"context_tokens": 4096, "gpu_layers": 999, "n_cpu_moe": 13})
    layers = expert_layer_bytes(gg)
    per_block = layers["expert_bytes_per_layer"]
    first_13 = sum(per_block[b] for b in range(13))
    repeated_only = sum(per_block[b] for b in range(6, 18))
    assert first_13 != repeated_only                     # different placements, different bytes
    assert plan["components"]["weights_expert_ram_mib"] == pytest.approx(first_13 / MIB, rel=0.01)
    # And blocks 13..17 — revisited by the loop — stayed on the GPU under n_cpu_moe=13.
    gpu_after = sum(per_block[b] for b in range(13, 24))
    assert plan["components"]["weights_expert_vram_mib"] == pytest.approx(gpu_after / MIB, rel=0.01)


def test_loop_expert_override_targets_exactly_the_revisited_region():
    """P0: the true loop-aware placement is a tensor override derived from the file's own
    loop metadata and its ACTUAL expert tensor names."""
    gg = inkling_like_model()
    from services.performance.moe_plan import loop_expert_override
    spec = loop_expert_override(gg)
    assert spec and spec["blocks"] == list(range(6, 18))
    assert spec["flags"][0] == "-ot" and spec["flags"][1].endswith("=CPU")
    import re as _re
    pattern = spec["regex"]
    names = [t.name for t in gg.tensors.values()]
    # Every expert tensor of the revisited blocks matches.
    for b in range(6, 18):
        for suffix in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight"):
            assert _re.search(pattern, f"blk.{b}.{suffix}"), f"span tensor blk.{b}.{suffix} must match"
    # Tensors outside the span, non-expert tensors inside it, and same-digit longer indices do not.
    for name in ("blk.5.ffn_gate_up_exps.weight", "blk.18.ffn_down_exps.weight",
                 "blk.20.ffn_gate_up_exps.weight", "blk.6.attn_q.weight", "blk.116.ffn_down_exps.weight"):
        assert not _re.search(pattern, name), f"{name} must NOT match"
    # The planner predicts exactly the placement the engine will build.
    plan = plan_of(gg, {"context_tokens": 4096, "gpu_layers": 999,
                        "cpu_expert_blocks": spec["cpu_expert_blocks"]})
    per_block = expert_layer_bytes(gg)["expert_bytes_per_layer"]
    host = sum(per_block[b] for b in range(6, 18))
    gpu = sum(v for b, v in per_block.items() if b not in range(6, 18))
    assert plan["components"]["weights_expert_ram_mib"] == pytest.approx(host / MIB, rel=0.01)
    assert plan["components"]["weights_expert_vram_mib"] == pytest.approx(gpu / MIB, rel=0.01)
    # Residency is conserved: nothing is double-counted between device and host.
    assert plan["components"]["weights_expert_ram_mib"] + plan["components"]["weights_expert_vram_mib"] \
        == pytest.approx((host + gpu) / MIB, rel=0.01)


def test_loop_aware_strategy_requires_tensor_override_capability():
    """P0/Task 1: without --override-tensor the backend cannot express the exact placement,
    so the strategy is declared unsupported with the precise reason — never faked with
    first-N. With it, BOTH directions exist as distinct candidates."""
    gg = inkling_like_model()
    facts = moe_facts(gg)
    with_ot = {s["key"]: s for s in moe_strategies(
        gg, facts, {"context_tokens": 4096}, HW_8G, DIM_FULL | {"override_tensor"},
        vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)}
    assert with_ot["F_forward"]["supported"] is True
    assert with_ot["F_forward"]["config"]["gpu_layers"] == 999      # never combined with auto-fit
    assert with_ot["F_forward"]["config"]["extra_args"][0] == "-ot"
    assert with_ot["F_forward"]["config"]["cpu_expert_blocks"] == list(range(6, 18))
    assert "EXPERIMENTAL" in with_ot["F_forward"]["name"]
    # The reverse direction exists too — and is a genuinely different command.
    assert with_ot["F_reverse"]["supported"] is True
    assert with_ot["F_reverse"]["config"]["cpu_expert_blocks"] == [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23]
    assert with_ot["F_reverse"]["config"]["extra_args"][1] != with_ot["F_forward"]["config"]["extra_args"][1]
    without_ot = {s["key"]: s for s in moe_strategies(
        gg, facts, {"context_tokens": 4096}, HW_8G, DIM_FULL,
        vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)}
    assert without_ot["F"]["supported"] is False
    assert "FIRST N layers" in without_ot["F"]["rejected"]


def test_loop_override_reverse_targets_exactly_the_outer_expert_blocks():
    """Task 1: the reverse placement moves the once-run outer blocks' experts to host and
    leaves the repeated experts on the GPU — verified against actual tensor names."""
    gg = inkling_like_model()
    from services.performance.moe_plan import loop_expert_override
    import re as _re
    rev = loop_expert_override(gg, {}, direction="reverse")
    assert rev["direction"] == "reverse"
    assert rev["blocks"] == [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23]
    pattern = rev["regex"]
    for b in (0, 4, 5, 18, 23):
        assert _re.search(pattern, f"blk.{b}.ffn_gate_up_exps.weight")
        assert _re.search(pattern, f"blk.{b}.ffn_down_exps.weight")
    for name in ("blk.6.ffn_gate_up_exps.weight", "blk.17.ffn_down_exps.weight",
                 "blk.20.attn_q.weight", "blk.118.ffn_down_exps.weight"):
        assert not _re.search(pattern, name), f"{name} must NOT match the reverse override"
    # And the planner describes exactly that residency: repeated experts on GPU.
    plan = plan_of(gg, {"context_tokens": 4096, "gpu_layers": 999,
                        "cpu_expert_blocks": rev["cpu_expert_blocks"]})
    per_block = expert_layer_bytes(gg)["expert_bytes_per_layer"]
    host = sum(per_block[b] for b in rev["blocks"])
    gpu = sum(v for b, v in per_block.items() if b not in rev["blocks"])
    assert plan["components"]["weights_expert_ram_mib"] == pytest.approx(host / MIB, rel=0.01)
    assert plan["components"]["weights_expert_vram_mib"] == pytest.approx(gpu / MIB, rel=0.01)


def test_unknown_loop_direction_is_rejected_not_guessed():
    from services.performance.moe_plan import loop_expert_override
    with pytest.raises(ValueError):
        loop_expert_override(inkling_like_model(), {}, direction="diagonal")


def test_neither_loop_direction_fits_an_8gb_card_with_this_build():
    """Task 1, decided by budgets — not assumed: the real Inkling header audit documents
    15.08 GiB routed + 1.73 GiB non-expert (docs/research/inkling-header-audit.json), and
    this build charges the measured ~7.6 GiB attention workspace on every GPU placement.
    The synthetic fixture has the same shape, so both directions must be planner-excluded
    from automatic benchmarking on the RTX 3070 8 GB — with the reason recorded."""
    gg = inkling_like_model()
    from services.performance.moe_plan import loop_expert_override
    budgets = {}
    for d in ("forward", "reverse"):
        spec = loop_expert_override(gg, {}, direction=d)
        plan = plan_of(gg, {"context_tokens": 4096, "gpu_layers": 999,
                            "cpu_expert_blocks": spec["cpu_expert_blocks"]})
        budgets[d] = plan
        assert plan["feasibility"] == "NEEDS_MORE_MEMORY"
        assert plan["components"]["compute_buffers_mib_heuristic"] >= 7100   # the measured workspace floor
        assert plan["components"]["weights_non_expert_vram_mib"] > 0         # shared weights still on GPU
        assert plan["components"]["weights_expert_vram_mib"] > 0             # 12 routed blocks ≈ half of ~14 GiB
        assert any("VRAM" in w or "vram" in w for w in plan["warnings"])
    # The two directions keep DIFFERENT expert byte counts in VRAM on a real-shaped model
    # (the fixture's late blocks are heavier): forward leaves blocks 0-5+18-23 on the GPU
    # (7.5 GiB here), reverse leaves only the repeated 6-17 (5.6 GiB) — the reverse asks
    # for ~2 GiB less VRAM, but both exceed what an 8 GB card holds after the shared
    # weights and the measured attention workspace. Which direction is *faster* is a
    # question for hardware that can hold either; on 8 GB both are excluded by the planner.
    assert budgets["forward"]["components"]["weights_expert_vram_mib"] > \
        budgets["reverse"]["components"]["weights_expert_vram_mib"]


def test_placement_gate_blocks_promotion_when_the_engine_ignored_the_placement():
    """Task 5: a trial whose load report shows the placement was NOT granted (or the
    context was NOT granted) can never win, whatever its measured speed or what any
    planner predicted."""
    from services.optimizer.tuner import placement_gate
    assert placement_gate({}) is True                       # nothing to check (dense runs)
    assert placement_gate({"placement_verification": {"checks": {
        "experts_on_host": {"applied": True}}}}) is True
    assert placement_gate({"placement_verification": {"checks": {
        "experts_on_host": {"applied": True, "host_weight_mib": 5900.0},
        "context": {"match": True, "requested": 4096, "reported_total": 4096}}}}) is True
    assert placement_gate({"placement_verification": {"checks": {
        "experts_on_host": {"applied": False}}}}) is False
    assert placement_gate({"placement_verification": {"checks": {
        "context": {"match": False}}}}) is False
    # Unknown cache evidence does NOT fail the gate — only a check that says NO does.
    assert placement_gate({"placement_verification": {"checks": {
        "expert_cache": {"requested_mib": 1024, "load_report_evidence": None}}}}) is True


def test_loop_candidate_configs_strip_cleanly_to_a_real_command():
    """Task 1/5: the loop candidates carry planner bookkeeping (direction, block set) and
    engine flags (-ot); only the flags may reach RuntimeConfig."""
    from services.optimizer.tuner import PLANNER_ONLY_KEYS
    from services.backends.base import RuntimeConfig
    config = {"gpu_layers": 999, "extra_args": ["-ot", "r=CPU"], "cpu_expert_blocks": [6, 7],
              "loop_direction": "reverse", "kv_k": "auto", "kv_v": "auto", "flash_attn": "auto"}
    stripped = {k: v for k, v in config.items() if k not in PLANNER_ONLY_KEYS}
    cfg = RuntimeConfig(model_path="m.gguf", context_tokens=4096, **stripped)
    assert cfg.extra_args == ["-ot", "r=CPU"] and cfg.gpu_layers == 999


def test_build_plan_loop_candidates_cover_both_directions_and_label_first_n_honestly():
    gg = inkling_like_model()
    plan = build_plan("llama.cpp", True, DIM_FULL | {"override_tensor"}, gg, context_tokens=4096,
                      vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000)
    loop = [g for g in plan["groups"] if g["stage"] == "placement" and "loop" in g["name"]]
    assert loop and "EXPERIMENTAL" in loop[0]["name"]
    directions = {c["loop_direction"]: c for c in loop[0]["configs"]}
    assert set(directions) == {"forward", "reverse"}
    assert directions["forward"]["cpu_expert_blocks"] == list(range(6, 18))
    assert directions["reverse"]["cpu_expert_blocks"] == [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23]
    assert directions["forward"]["extra_args"][1] != directions["reverse"]["extra_args"][1]
    partial = [g for g in plan["groups"] if "partial CPU" in g["name"]]
    assert partial and "first N layers" in partial[0]["name"]      # honest, not "loop-aware"


def test_planner_only_keys_never_reach_the_backend_command():
    """cpu_expert_blocks is planner bookkeeping; RuntimeConfig (the command builder) must
    never see it — only the -ot flags in extra_args go to the engine."""
    from services.optimizer.tuner import PLANNER_ONLY_KEYS
    config = {"gpu_layers": 999, "extra_args": ["-ot", "blk\\.(?:6|7)\\..*exps=CPU"],
              "cpu_expert_blocks": [6, 7]}
    stripped = {k: v for k, v in config.items() if k not in PLANNER_ONLY_KEYS}
    from services.backends.base import RuntimeConfig
    cfg = RuntimeConfig(model_path="m.gguf", context_tokens=4096, **stripped)
    assert cfg.extra_args == ["-ot", "blk\\.(?:6|7)\\..*exps=CPU"]
    assert not hasattr(cfg, "cpu_expert_blocks")


# ---------------------------------------------------------------- P1: comparable calibration + runtime verification
def test_calibration_ignores_measurements_from_another_context():
    prior = [{"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 512,
                         "moe_cache_cpu_share": 0.5, "context_tokens": 4096}, "decode_tps": 20.0},
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 512,
                         "moe_cache_cpu_share": 0.5, "context_tokens": 32768}, "decode_tps": 9.0},
             {"config": {"cpu_moe": True, "gpu_layers": 999, "moe_cache_mib": 2048,
                         "moe_cache_cpu_share": 0.5, "context_tokens": 32768}, "decode_tps": 12.0}]
    pts32 = measured_cache_points(prior, 32768)
    assert {p["moe_cache_mib"]: p["decode_tps"] for p in pts32} == {512: 9.0, 2048: 12.0}
    assert pts32[0]["rows_dropped_other_context"] == 1
    # Without a context filter, the 4K row would have corrupted the 512-MiB point.
    pts_any = measured_cache_points(prior, None)
    assert {p["moe_cache_mib"]: p["decode_tps"] for p in pts_any} == {512: 14.5, 2048: 12.0}


def test_runtime_verification_flags_a_build_that_ignored_the_expert_placement():
    from services.backends.placement import verify_placement_vs_config
    cfg = {"cpu_moe": True, "moe_cache_mib": 1024, "context_tokens": 8192}
    applied = {"complete": True, "weights_host_mib": 5900.0, "weights_device_mib": 900.0,
               "scalars": {"n_ctx": 8192, "n_ctx_slot": 8192}, "cache_notes": ["moe cache 1024 MiB"]}
    ok = verify_placement_vs_config(cfg, applied)
    assert ok["checks"]["experts_on_host"]["applied"] is True
    assert ok["checks"]["expert_cache"]["load_report_evidence"]
    assert ok["checks"]["context"]["match"] is True
    # A build that kept every weight on the device: the check must say NOT applied.
    ignored = {**applied, "weights_host_mib": 0.0}
    out = verify_placement_vs_config(cfg, ignored)["checks"]["experts_on_host"]
    assert out["applied"] is False and "did not apply" in out["note"]
    # A granted-shorter context is reported as a mismatch, never as the selected value.
    short = {**applied, "scalars": {"n_ctx": 4096, "n_ctx_slot": 4096}}
    ctx = verify_placement_vs_config(cfg, short)["checks"]["context"]
    assert ctx["match"] is False and "NOT fully granted" in ctx["note"]
    # No evidence of the cache is uncertainty, not a failure verdict.
    quiet = {**applied, "cache_notes": []}
    assert verify_placement_vs_config(cfg, quiet)["checks"]["expert_cache"]["load_report_evidence"] is None


# ---------------------------------------------------------------- P3: the whole chain
def test_selected_context_survives_download_to_profile_to_restore(tmp_path, monkeypatch):
    """P3 — one number, the user's chosen context, at every station of the workflow:
    pre-download plan → optimizer seed/hand-off → saved profile → Restore Best → RuntimeConfig."""
    import importlib
    monkeypatch.setenv("NIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("NIS_MODELS_DIR", str(tmp_path / "models"))
    control = importlib.import_module("services.control.main")
    from services.control.db import DB
    db = DB(tmp_path / "chain.sqlite")
    monkeypatch.setattr(control, "db", db)
    model = tmp_path / "m.gguf"
    model.touch()
    db.exec("INSERT INTO model_artifacts(id,file_name,local_path,added_at) VALUES(?,?,?,?)",
            ("m", "m.gguf", str(model), "now"))
    chosen = 131072
    # Station 1 — Stage A stores the prediction at the requested context (never shrunk).
    db.set_json("preflight_plan:repo:m.gguf", {"file_name": "m.gguf", "config": {"gpu_layers": 999},
                                               "context_tokens": chosen, "hardware_fingerprint": "fp"})
    # A service bound to THIS test database (the module-level one holds the app's real DB).
    from services.hub.preflight import PreflightService
    svc = PreflightService(db, inspector=None, hardware=lambda: (None, None), adapter=lambda: None)
    plan = svc.plan_for_download("repo", "m.gguf", "fp")
    assert plan and plan["context_tokens"] == chosen
    assert svc.plan_for_download("repo", "m.gguf", "other-hardware") is None   # fingerprint gate
    # Station 2 — the profile records the configured context it was verified at.
    db.recommend(dict(id="p1", name="opt-speed", artifact_id="m", backend_id="llama.cpp",
                      config_json='{"gpu_layers": 999}', fingerprint="fp", benchmark_id=None,
                      objective="speed", created_at="now", updated_at="now",
                      validation_state="validated", recommended=1, decode_tps=12.0,
                      prefill_tps=20.0, ttft_ms=100.0, tested_ctx=chosen, quant=None,
                      artifact_sha256=None, workload='{"prompt_tokens": 8192, "output_tokens": 256}',
                      hardware_fingerprint="fp", conclusion=None, uncertainty=None, evidence=None))
    row = db.query("SELECT * FROM profiles WHERE id='p1'")[0]
    assert row["tested_ctx"] == chosen
    # Station 3 — Restore Best reconstructs the runtime settings exactly as apply_profile
    # does: the profile's tested context is the selected context, not a default.
    cfgj = json.loads(row["config_json"])
    settings = {k: v for k, v in cfgj.items() if k != "context_tokens"}
    settings["context_tokens"] = cfgj.get("context_tokens", row.get("tested_ctx") or 4096)
    assert settings["context_tokens"] == chosen
    # Station 4 — the backend receives exactly that value, nothing clamped to a preset.
    cfg = control.runtime_config_from({"local_path": str(model)}, settings)
    assert cfg.context_tokens == chosen


def test_context_changes_never_start_benchmarks_by_themselves():
    """P3 — the heavy paths are all behind explicit user actions; a context change may only
    re-plan (CPU-only header math) and re-estimate. Asserted structurally: the preflight
    endpoint reads headers only, and the estimate endpoint plans only."""
    import inspect
    from services.control import main as control
    preflight_src = inspect.getsource(control.catalog_preflight)
    estimate_src = inspect.getsource(control.estimate)
    for forbidden in ("runtime.start", "start_benchmark", "start_optimize", "AutoTuner"):
        assert forbidden not in preflight_src, f"preflight must never {forbidden}"
        assert forbidden not in estimate_src, f"estimate must never {forbidden}"


def test_the_1m_ceiling_is_labeled_as_nis_own_limit():
    """P3 — the 1,048,576 (= 2^20, not 1,000,000) ceiling is NIS's offer limit; where it
    silently clamps a bigger request, the response says what the number is."""
    r = pf_analyze(dense_model(), ctx=2_000_000)
    assert r["context_tokens"] == 1_048_576
    assert "NIS" in (r.get("context_cap_note") or "") and "API limit" in (r.get("context_cap_note") or "")
    # And the value itself is 2^20 everywhere it is bounded.
    from services.performance.preflight import MAX_CONTEXT, CONTEXT_CHOICES
    assert MAX_CONTEXT == 1_048_576 and max(CONTEXT_CHOICES) == 1_048_576



def _moe_plan_loop_override(gg):
    from services.performance.moe_plan import loop_expert_override
    return loop_expert_override(gg)


# ---------------------------------------------------------------- P1: the actual commands
LLAMA_SERVER = "backend_store/llama.cpp/b12631/bin/llama-server.exe"


@pytest.mark.skipif(not __import__("os").path.exists(LLAMA_SERVER), reason="installed b12631 engine not present")
def test_b12631_builds_the_exact_documented_moe_commands():
    """P1 — validate the generated command lines against the installed build's own flag
    probe (CPU-only: --version/--help; no model is loaded, no GPU is touched)."""
    import asyncio
    from services.backends.llamacpp import LlamaCppAdapter
    from services.backends.base import RuntimeConfig
    adapter = LlamaCppAdapter(LLAMA_SERVER)
    asyncio.new_event_loop().run_until_complete(adapter.probe())
    caps = adapter.moe_capabilities()
    # Version-aware: the capability report names the build it was verified on, and the
    # real b12631 documents every MoE knob the planner may use — including tensor overrides.
    assert caps["build"] == adapter.manifest.build and caps["build"]
    assert caps["flags"]["--cpu-moe"] and caps["flags"]["--moe-cache-mib"]
    assert caps["flags"]["--moe-cache-cpu-share"] and caps["flags"]["--override-tensor"]
    assert caps["strategies"]["F_model_specific_looped"] is True
    # The loop-aware candidate becomes exactly the flags the engine documents.
    loop_argv = adapter.build_launch_argv(RuntimeConfig(
        model_path="m.gguf", context_tokens=4096, gpu_layers=999,
        extra_args=["-ot", "blk\\.(?:6|7|8)\\..*exps=CPU"]))
    i = loop_argv.index("-ot")
    assert loop_argv[i + 1] == "blk\\.(?:6|7|8)\\..*exps=CPU"
    assert loop_argv[loop_argv.index("-ngl") + 1] == "999"       # explicit: auto-fit + overrides abort
    assert "--cpu-moe" not in loop_argv
    # The cache + CPU-share candidate passes every knob verbatim, share 0.5 included.
    cache_argv = adapter.build_launch_argv(RuntimeConfig(
        model_path="m.gguf", context_tokens=8192, gpu_layers=999, cpu_moe=True,
        moe_cache_mib=1024, moe_cache_cpu_share=0.5))
    assert cache_argv[cache_argv.index("--cpu-moe")] == "--cpu-moe"
    assert cache_argv[cache_argv.index("--moe-cache-mib") + 1] == "1024"
    assert cache_argv[cache_argv.index("--moe-cache-cpu-share") + 1] == "0.5"
    # And the share the engine never sends is the one with no cache to miss.
    no_cache = adapter.build_launch_argv(RuntimeConfig(
        model_path="m.gguf", context_tokens=8192, gpu_layers=999, cpu_moe=True))
    assert "--moe-cache-cpu-share" not in no_cache and "--moe-cache-mib" not in no_cache




# ---------------------------------------------------------------- Part A7
def test_predownload_moe_intelligence_names_strategy_and_budgets():
    r = pf_analyze(moe_model(), ctx=8192)
    assert r["moe"]["n_experts"] == 32 and r["moe"]["routed_layers"] == 6
    assert r["moe"]["predicted_strategy"]
    assert set(r["moe"]["budgets"]) == set(BUDGET_KEYS)
    assert "does not run like a dense model" in r["moe"]["expectation_note"]
    best = r["best"]
    if best["config"].get("cpu_moe"):
        assert any("experts run from system memory" in x for x in r["verdict"]["reasons"])


def test_predownload_marks_predicted_never_verified():
    r = pf_analyze(moe_model())
    assert r["stage"] == "PREDICTED" and r["speed"]["kind"] == "PREDICTED"
    assert all(o.get("verified") is False for o in pf.context_options(32768, r.get("max_context_tokens"), 8192))


# ---------------------------------------------------------------- Part B
def test_requested_context_is_analyzed_as_requested_not_silently_shrunk():
    """B4: a 128K request whose KV cache nothing on this computer can hold stays at 128K
    in the analysis; the largest workable context is carried as a *recommendation*, and
    the verdict says so instead of quietly switching the number."""
    # Wide KV (32 KV heads x 128): 128K tokens of f16 cache need ~16 GiB — more than the
    # card + its Windows shared memory, and more than the constrained RAM budget.
    gg = dense_model(layers=8, block_mib=400, kv_heads=32, head_dim=128, ctx=131072)
    hw = {**HW_8G, "ram_available_mib": 12000}
    r = pf_analyze(gg, ctx=131072, hw=hw)
    assert r["requested_context_tokens"] == 131072
    assert r["context_tokens"] == 131072                       # NOT silently reduced
    assert r.get("requested_context_feasible") is False
    assert r.get("recommended_context_tokens") and r["recommended_context_tokens"] < 131072
    # The outcome says why the requested size is a bad idea, on one of two honest paths:
    # paging placements with a risk note, or a not-supported verdict naming the largest fit.
    assert ("page" in (r.get("context_paging_risk") or "")
            or r["verdict"]["code"] == "INSUFFICIENT_MEMORY"
            or any("page" in x.lower() for x in r["verdict"]["reasons"]))


def test_large_but_supported_contexts_are_selectable_with_warnings():
    opts = pf.context_options(131072, 65536, 65536)
    tokens = {o["tokens"]: o for o in opts}
    assert tokens[131072]["offered"] is True and tokens[131072]["recommended"] is False
    assert "not to fit" in tokens[131072]["reason"]
    assert tokens[65536]["recommended"] is True and tokens[65536]["feasible"] is True
    # The full ladder up to 1M exists where the model supports it.
    big = pf.context_options(1_048_576, 262144, 8192)
    assert max(o["tokens"] for o in big) == 1_048_576
    assert all(o["offered"] for o in big)


def test_genuinely_unsupported_context_is_bounded_by_the_backend_only():
    """The only hard cap is the backend's 1M allocation limit; metadata caps recommend."""
    gg = dense_model()
    r = pf_analyze(gg, ctx=2_000_000)
    assert r["context_tokens"] == 1_048_576
    assert r["context_exceeds_trained"] is True                # flagged, not blocked


def test_context_beyond_training_is_an_explicit_experimental_override():
    gg = dense_model(layers=8, block_mib=3, ctx=4096)
    r = pf_analyze(gg, ctx=8192)
    assert r["context_tokens"] == 8192 and r["context_exceeds_trained"] is True
    assert r["trained_context_tokens"] == 4096
    opts = pf.context_options(4096, None, 8192)
    beyond = next(o for o in opts if o["tokens"] == 8192)
    assert beyond["offered"] and beyond.get("experimental") and "RoPE" not in json.dumps(opts)


def test_paging_placements_carry_their_risk_and_never_read_as_clean_fits():
    """A model that only fits by spilling into Windows shared GPU memory gets candidates
    whose feasibility says SHARED_VRAM (with the spill size), never a clean fit."""
    # ~33 GiB of weights: no placement of an 8 GiB card holds them, CPU placement busts the
    # RAM budget, but card + Windows shared GPU memory (and the RAM to page through) can.
    gg = dense_model(layers=8, block_mib=1050)
    facts = classify_gguf(gg)
    hw = {**HW_8G, "ram_available_mib": 24000}
    cands = pf.search(gg, facts, 4096, hw, LIM, has_gpu=True)
    assert cands and all(c["feasibility"] == "SHARED_VRAM" for c in cands)
    assert all(c.get("shared_spill_mib", 0) > 0 for c in cands)
    verdict = pf.verdict_of(cands[0], facts, arch_support={"level": "builtin"}, backend_available=True,
                            lim=LIM, decode=None)
    assert verdict["code"] == "RUNNABLE_WITH_MEMORY_RISK" and verdict["verdict"] == "PAGING EXPECTED"
    # And a plan that cannot even page says so, with the spill named in the warning.
    plan = memory_plan(gg, {"context_tokens": 32768, "gpu_layers": 999}, 2048, 2048, 28000, gpu_layers=999)
    assert plan["feasibility"] == "NEEDS_MORE_MEMORY"
    assert any("shared" in w.lower() and "slow" in w.lower() for w in plan["warnings"])


def test_memory_estimates_rescale_with_the_selected_context():
    gg = moe_model()
    k4 = plan_of(gg, {"context_tokens": 4096, "gpu_layers": 999, "cpu_moe": True})
    k32 = plan_of(gg, {"context_tokens": 32768, "gpu_layers": 999, "cpu_moe": True})
    assert k32["components"]["kv_total_mib_at_capacity"] == pytest.approx(
        8 * k4["components"]["kv_total_mib_at_capacity"], rel=0.01)
    assert k32["components"]["vram_total_mib"] > k4["components"]["vram_total_mib"]
    assert k32["trained_context_tokens"] == 32768


# ---------------------------------------------------------------- Part B6/C: propagation
def trial_summary(seconds, repeats):
    trials = [dict(total_wall_s=seconds, quality_ok=True, prompt_sha256=f"p{i}", output_sha256="o",
                   prompt_tokens=100, output_tokens=12, stream_complete=True, cache_n=0,
                   decode_tps=10, prefill_tps=20, ttft_ms=100) for i in range(repeats)]
    return {**trials[0], "requested": {"prompt_tokens": 1024, "output_tokens": 256}, "trials": trials,
            "correctness": {"passed": True}, "repeats_ok": repeats, "repeats_total": repeats}


def test_seed_config_round_trips_context_and_expert_settings():
    seed = {"context_tokens": 32768, "gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 1024,
            "moe_cache_cpu_share": 0.5, "kv_k": "auto", "flash_attn": "auto", "ubatch": 256}
    out = seed_config(seed, DIM_FULL, True)
    assert out["moe_cache_mib"] == 1024 and out["cpu_moe"] is True and out.get("ubatch") == 256
    assert "context_tokens" not in out            # the tuner's own context argument carries it
    # Expert knobs are dropped for dense models even when the seed carries them.
    assert seed_config(seed, DIM_FULL, False).get("cpu_moe") is None


@pytest.mark.asyncio
async def test_optimizer_run_at_selected_context_and_workload(monkeypatch):
    """The user's context and workload shape drive the search, and the winner profile
    records the configured context it was verified at (B6 propagation)."""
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
    seen_workloads = []

    class Runner:
        telemetry = None
        async def run_suite(self, port, workloads, repeats):
            seen_workloads.append(dict(workloads[0]))
            # Host experts are the faster placement in this synthetic world (1s vs 2s),
            # so the challenger must beat the reference beyond the noise gate to win.
            return [trial_summary(1 if runtime.cfg.cpu_moe else 2, repeats)]
    monkeypatch.setattr("services.hardware.profiler.probe_gpus", lambda: ([], None, None, []))
    tuner = AutoTuner(Runner(), runtime, adapter, None, "model", "id", True)
    result = await tuner.run("balanced", context_tokens=131072, workload="long_prompt",
                             verify_repeats=2, trial_repeats=1)
    assert result["ok"] and result["context_tokens"] == 131072
    assert result["winner"]["verified"]
    assert result["winner"]["config"].get("cpu_moe") is True
    # Screening used the short workload; the refine/verify stages measured the full
    # "long_prompt" shape the user asked for.
    assert any(w["prompt_tokens"] == WORKLOAD_PRESETS["long_prompt"]["prompt_tokens"]
               and w["output_tokens"] == WORKLOAD_PRESETS["long_prompt"]["output_tokens"]
               for w in seen_workloads)
    assert all(w["prompt_tokens"] <= 256 for w in seen_workloads[:2])
    # The load actually requested the user's context from the backend.
    assert runtime.cfg.context_tokens == 131072


# ---------------------------------------------------------------- Part D: persistence & recovery
def test_trial_rows_are_tagged_with_their_job_and_survive_a_failure():
    """D21/D22: every measurement is persisted under its optimization-run id at once, so a
    later crash or cancellation keeps the evidence."""
    import uuid
    stored = []

    class FakeDb:
        job_id = "job123"
        def exec(self, sql, params=()):
            stored.append(params)

    adapter = SimpleNamespace(backend_id="llama.cpp", manifest=SimpleNamespace(build="b1"))
    t = AutoTuner(None, SimpleNamespace(), adapter, FakeDb(), "m.gguf", "art1", True)
    t.job_id = "job123"
    t.fingerprint = "fp1"
    row = {"config": {"moe_cache_mib": 1024}, "stage": "trial", "decode_tps": 12.0,
           "prompt_tokens": 100, "output_tokens": 12}
    t._persist_trial(row, "trial", "speed", 8192, {"prompt_tokens": 256, "output_tokens": 64})
    assert stored and stored[0][16] == "job123" and stored[0][2] == "llama.cpp"
    assert json.loads(stored[0][4])["context_tokens"] == 8192
    # A row without a job id writes nothing: unowned measurements never masquerade as run evidence.
    t2 = AutoTuner(None, SimpleNamespace(), adapter, FakeDb(), "m.gguf", "art1", True)
    t2._persist_trial(row, "trial", "speed", 8192, {})
    assert len(stored) == 1


def test_verified_request_rejects_configured_context_that_the_backend_did_not_have():
    """Configured vs verified (B2): a trial only counts when its work fits the runtime
    capacity the backend actually reported."""
    good = dict(quality_ok=True, stream_complete=True, prompt_tokens=1000, output_tokens=100,
                prompt_sha256="p", output_sha256="o", output_target_met=True)
    assert verified_request(good, 4096)
    assert not verified_request({**good, "prompt_tokens": 5000}, 4096)     # beyond capacity
    assert verified_request({**good, "prompt_tokens": 5000}, 8192)         # same work, bigger capacity
    assert not verified_request({**good, "output_target_met": False, "finish_reason": "length"}, 4096)


@pytest.mark.asyncio
async def test_cancelled_optimizer_returns_its_measurements(monkeypatch):
    adapter = SimpleNamespace(backend_id="ninfer", tuning_dimensions=lambda: [SimpleNamespace(key="cpu_moe")])

    class Runtime:
        port = 1
        async def start(self, cfg, **kw):
            return {"ok": True}
        async def stop(self):
            pass

    class Runner:
        telemetry = None
        async def run_suite(self, port, workloads, repeats):
            return [trial_summary(1, repeats)]
    monkeypatch.setattr("services.hardware.profiler.probe_gpus", lambda: ([], None, None, []))
    tuner = AutoTuner(Runner(), Runtime(), adapter, None, "model", "id", False)
    tuner.request_cancel()
    result = await tuner.run("speed", context_tokens=8192, verify_repeats=2, trial_repeats=1)
    assert result["reason"] == "canceled" and not result.get("winner")


def test_candidate_ranking_order_is_references_first_then_placements_then_refinements():
    gg = moe_model()
    plan = build_plan("llama.cpp", True, DIM_FULL, gg, context_tokens=8192,
                      vram_total_mib=8192, vram_free_mib=8192, ram_available_mib=28000,
                      incumbent={"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": 256})
    stages = [g["stage"] for g in plan["groups"]]
    assert stages[0] == "incumbent"
    assert "placement" in stages and stages.index("placement") < stages.index("cache")
    assert stages[-1] in ("ubatch", "fallback", "placement", "batch")
    # The CPU fallback (a valid, if slow, execution) is always present for llama.cpp.
    assert "fallback" in stages


def test_cpu_only_and_hybrid_fallbacks_exist_without_a_gpu():
    gg = moe_model()
    plan = build_plan("llama.cpp", True, DIM_FULL, gg, context_tokens=4096,
                      vram_total_mib=None, vram_free_mib=None, ram_available_mib=28000)
    assert plan["groups"][0]["configs"][0]["gpu_layers"] == 0
    # And the planner still finds a CPU-only plan feasible for a small model.
    small = dense_model(layers=4, block_mib=8)
    p = memory_plan(small, {"context_tokens": 4096, "gpu_layers": 0}, None, None, 28000, gpu_layers=0)
    assert p["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK")


def test_estimate_of_a_risky_configuration_warns_instead_of_blocking():
    """B4: NEEDS_MORE_MEMORY stays a *warning* with the paging sentence; can_run may be
    False but the configuration is still returned for the user to apply."""
    from services.performance.memory_plan import memory_plan
    gg = dense_model(layers=8, block_mib=200)
    p = memory_plan(gg, {"context_tokens": 32768, "gpu_layers": 999}, 2048, 2048, 28000, gpu_layers=999)
    assert p["feasibility"] == "NEEDS_MORE_MEMORY"
    assert any("shared" in w.lower() and "slow" in w.lower() for w in p["warnings"])
