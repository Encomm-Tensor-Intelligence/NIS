"""Pre-download planning: architecture facts, hardware limits, candidate ranking, verdicts,
speed provenance and the quantization recommendation.

All models here are synthetic (tests/unit/synthetic.py) and every performance number is
therefore synthetic too: these tests check rules and labels, not real speeds.
"""
import json
import sys

import pytest

sys.path.insert(0, ".")

from services.hardware import profiler
from services.models.architecture import classify_gguf, human_params
from services.performance import costmodel as cm
from services.performance import preflight as pf
from services.performance.documented import DOCUMENTED_OBSERVATIONS, hardware_matches, model_matches
from services.performance.memory_plan import (architecture_compute_buffers, inkling_attention_fix_present,
                                              memory_plan)
from tests.unit.synthetic import dense_model, inkling_like_model, moe_model

# This computer's reference shape (RTX 3070 8 GB, 8 physical cores, 32 GB) as a scanned report.
GPU_3070 = {"name": "NVIDIA GeForce RTX 3070", "vram_total_mib": 8192, "vram_free_mib": 8192,
            "pcie_gen": 3, "pcie_link_width": 16}
REPORT_3070 = {"gpus": [GPU_3070], "cpu_physical_cores": 8, "cpu_logical_cores": 16, "cpu_model": "AMD Ryzen 7 3700X",
               "ram_total_mib": 32679, "ram_available_mib": 12000,
               "ram_modules": [{"capacity_mib": 16384, "clock_mhz": 3200}] * 2,
               "ram_bus_peak_gbps": 51.2, "ram_bus_peak_provenance": "ESTIMATED(SMBIOS)"}
HW_8G = {"vram_total_mib": 8192, "vram_free_mib": 8192, "ram_total_mib": 32679, "ram_available_mib": 30631}
HW_24G = {"vram_total_mib": 24576, "vram_free_mib": 24576, "ram_total_mib": 32679, "ram_available_mib": 30631}
HW_CPU = {"vram_total_mib": None, "vram_free_mib": None, "ram_total_mib": 32679, "ram_available_mib": 30631}
LIM_3070 = cm.limits(REPORT_3070)
BUILTIN = {"level": "builtin", "builtin_source": "test"}


def plan(gg=None, facts=None, ctx=8192, hw=HW_8G, lim=LIM_3070, **kw):
    gg = gg if gg is not None else dense_model()
    facts = facts if facts is not None else classify_gguf(gg)
    kw.setdefault("arch_support", BUILTIN)
    kw.setdefault("backend_available", True)
    return pf.analyze(gg, facts, ctx, hw, lim, **kw)


# ------------------------------------------------------------------ architecture
def test_dense_moe_and_looped_models_are_told_apart():
    assert classify_gguf(dense_model())["model_type"] == "dense"
    assert classify_gguf(moe_model())["model_type"] == "moe"
    loop = classify_gguf(inkling_like_model())
    assert loop["model_type"] == "looped-moe" and loop["looped"] is True
    assert loop["n_layers_physical"] == 24 and loop["n_execution_slots"] == 48     # 24 blocks, 3 passes over [6,18)
    assert loop["context_length_train"] == 131072 and loop["sliding_window"] == 1024
    assert "GQA" in loop["attention"] and loop["head_count"] == 24 and loop["head_count_kv"] == 8


def test_total_and_active_parameters_for_moe():
    f = classify_gguf(moe_model(experts=32, used=4))
    assert f["n_params_total"] > f["n_params_active"]
    expected = f["n_params_non_expert"] + f["n_params_expert"] * 4 / 32
    assert f["n_params_active"] == pytest.approx(expected, rel=1e-6)
    assert f["n_experts"] == 32 and f["n_experts_active"] == 4
    assert human_params(f["n_params_total"])


def test_declared_parameter_count_is_used_when_present():
    from tests.unit.synthetic import model
    kv = {"general.architecture": "llama", "general.parameter_count": ("u64", 7_000_000_000), "llama.block_count": 1}
    gg = model(kv, [("token_embd.weight", [10, 10], 0, 1000), ("output.weight", [10, 10], 0, 1000)])
    f = classify_gguf(gg)
    assert f["n_params_total"] == 7_000_000_000 and f["params_source"].startswith("DECLARED")
    assert f["n_params_active"] == 7_000_000_000                    # dense: every parameter is used per token


def test_missing_metadata_is_unknown_never_guessed():
    from tests.unit.synthetic import model
    gg = model({"general.architecture": "mystery"}, [("blk.0.attn_q.weight", [8, 8], 0, 4096)])
    f = classify_gguf(gg)
    assert f["arch"] == "mystery"
    for key in ("n_layers_physical", "context_length_train", "head_count", "hidden_size", "attention",
                "n_experts"):                                      # parameter count comes from the tensor shapes
        assert f[key] is None, key
    p = memory_plan(gg, {"context_tokens": 4096}, 8192, None, None)
    assert p["components"]["kv_vram_mib_at_capacity"] is None and p["feasibility"] == "UNKNOWN"
    assert "insufficient-metadata" in p["kv_provenance"]


def test_bits_per_weight_comes_from_stored_bytes():
    f = classify_gguf(dense_model())
    assert f["bits_per_weight"] == pytest.approx(4.0, abs=0.05)           # fixture: 4 bits per weight, padding excluded
    assert f["n_params_total"] == f["n_params_active"]                    # dense: all parameters are read per token


# ------------------------------------------------------------------ hardware
def test_installed_and_available_memory_are_separate_fields():
    rep = profiler.HardwareReport()
    rep.ram_total_mib, rep.ram_available_mib, rep.ram_used_pct = 32679, 12000, 63.3
    rep.commit_total_mib, rep.commit_used_mib, rep.commit_available_mib = 46968, 22114, 24854
    d = profiler.to_dict(rep)
    assert d["ram_total_mib"] == 32679 and d["ram_available_mib"] == 12000     # never conflated
    assert d["ram_used_pct"] == 63.3 and d["commit_available_mib"] == 24854


def test_hardware_fingerprint_ignores_free_memory_but_not_capacity():
    a = {"os_name": "Windows 11 Pro", "os_build": "26300", "cpu_model": "AMD Ryzen 7 3700X",
         "cpu_physical_cores": 8, "cpu_logical_cores": 16, "cpu_instructions": ["avx2"],
         "ram_total_mib": 32679, "gpus": [{**GPU_3070, "vram_free_mib": 7000, "pcie_link_gen_current": 1}]}
    b = json.loads(json.dumps(a))
    b["gpus"][0]["vram_free_mib"] = 200                                   # another program is using the GPU
    b["gpus"][0]["pcie_link_gen_current"] = 3
    assert profiler.hardware_fingerprint(a) == profiler.hardware_fingerprint(b)
    c = json.loads(json.dumps(a)); c["ram_total_mib"] = 65358             # more RAM installed
    d = json.loads(json.dumps(a)); d["gpus"][0]["vram_total_mib"] = 12288  # a different card
    e = json.loads(json.dumps(a)); e["gpus"].append({**GPU_3070})          # a second card
    fp = profiler.hardware_fingerprint(a)
    assert len({fp, profiler.hardware_fingerprint(c), profiler.hardware_fingerprint(d),
                profiler.hardware_fingerprint(e)}) == 4


@pytest.mark.parametrize("modules,cpu,gbps,channels", [
    ([{"capacity_mib": 16384, "clock_mhz": 3200}] * 2, "AMD Ryzen 7 3700X", 51.2, 2),
    ([{"capacity_mib": 8192, "clock_mhz": 6000}] * 2, "Intel Core Ultra 7", 96.0, 2),
    ([{"capacity_mib": 8192, "clock_mhz": 3200}] * 4, "AMD Ryzen 7 3700X", 51.2, 2),       # 4 DIMMs, 2 channels
    ([{"capacity_mib": 8192, "clock_mhz": 3200}] * 4, "AMD Threadripper 3970X", 102.4, 4),
    ([{"capacity_mib": 8192, "clock_mhz": None}], "AMD Ryzen 7", None, 0),
    ([], "AMD Ryzen 7", None, 0),
])
def test_memory_bandwidth_is_estimated_from_modules_and_labelled(modules, cpu, gbps, channels):
    got, provenance = profiler.ram_bus_peak(modules, cpu)
    assert got == pytest.approx(gbps) if gbps else got is None
    assert provenance.startswith("ESTIMATED(SMBIOS") and "not measured" in provenance if gbps \
        else provenance.startswith("UNAVAILABLE")
    if gbps:
        assert f"{channels} channel(s) assumed" in provenance


def test_limits_use_detected_memory_modules_or_state_the_assumption():
    detected = cm.limits(REPORT_3070)
    assumed = cm.limits({k: v for k, v in REPORT_3070.items() if k != "ram_bus_peak_gbps"})
    assert detected["ram_peak_gbps"] == 51.2 and detected["ram_source"] == "ESTIMATED(SMBIOS)"
    assert assumed["ram_peak_gbps"] == cm.RAM_ASSUMED_PEAK_GBPS and assumed["ram_source"].startswith("ASSUMED")
    assert detected["pcie_gbps"] == pytest.approx(15.75, abs=0.05) and "not measured" in detected["pcie_source"]
    assert detected["coefficients"]["source"].startswith("ASSUMPTIONS")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows performance counters")
def test_commit_charge_is_read_from_the_os():
    used, total = profiler.commit_mib()
    assert used and total and 0 < used < total * 2


def test_cost_model_never_invents_a_rate_for_an_unknown_gpu():
    unknown = cm.limits({"gpus": [{"name": "Fixture GPU", "vram_total_mib": 8192}], "cpu_physical_cores": 8})
    laptop = cm.gpu_spec("NVIDIA GeForce RTX 4090 Laptop GPU")
    assert unknown["has_gpu"] is False and unknown["gpu_mem_bw_gbps"] is None
    assert laptop["mem_bw_gbps"] is None and laptop["source"].startswith("UNAVAILABLE")
    assert cm.gpu_spec("NVIDIA GeForce RTX 3070")["mem_bw_gbps"] == 448
    assert cm.gpu_spec("NVIDIA GeForce RTX 3070 Ti")["mem_bw_gbps"] == 448      # the longer name wins
    assert cm.gpu_spec("NVIDIA GeForce RTX 3060")["mem_bw_gbps"] != cm.gpu_spec("NVIDIA GeForce RTX 3060 Ti")["mem_bw_gbps"]


# ------------------------------------------------------------------ cost model
def _placement(**kw):
    base = {"non_expert_gpu_mib": 2000.0, "non_expert_host_mib": 0.0, "expert_gpu_mib": 0.0,
            "expert_host_mib": 0.0, "kv_bytes_per_token": 114688.0}
    base.update(kw)
    return base


FACTS_DENSE = {"n_params_active": 2.7e9, "expert_fraction_per_token": None, "layers_for_cache": 8}
FACTS_MOE = {"n_params_active": 5e9, "n_experts": 32, "n_experts_active": 4, "n_params_expert": 9e9,
             "expert_fraction_per_token": 0.125, "layers_for_cache": 6}


def test_decode_time_grows_with_filled_context_and_with_host_resident_weights():
    on_gpu = cm.decode_seconds(FACTS_DENSE, _placement(), 1024, LIM_3070)
    fuller = cm.decode_seconds(FACTS_DENSE, _placement(), 16384, LIM_3070)
    assert on_gpu["seconds"][1] < fuller["seconds"][1]                            # more KV to read per token
    on_host = cm.decode_seconds(FACTS_DENSE, _placement(non_expert_gpu_mib=1000.0, non_expert_host_mib=1000.0),
                                1024, LIM_3070)
    assert on_host["seconds"][1] > on_gpu["seconds"][1]
    assert on_host["host_share"] == pytest.approx(0.5)                   # half of the weight bytes are in RAM
    assert on_gpu["seconds"][0] <= on_gpu["seconds"][1] <= on_gpu["seconds"][2]    # optimistic, nominal, pessimistic
    assert on_gpu["provenance"].startswith("ANALYTICAL ESTIMATE")


def test_prefill_scales_with_prompt_length_and_is_compute_bound_on_the_gpu():
    short = cm.prefill_seconds(FACTS_DENSE, _placement(), 1024, LIM_3070)["seconds"][1]
    long = cm.prefill_seconds(FACTS_DENSE, _placement(), 8192, LIM_3070)["seconds"][1]
    assert long == pytest.approx(8 * short, rel=1e-6)
    assert cm.band_from_seconds([s / 8192 for s in cm.prefill_seconds(FACTS_DENSE, _placement(), 8192, LIM_3070)["seconds"]])["value"] > 1000


def test_unknown_hardware_rates_give_no_speed_number():
    lim = cm.limits({"gpus": [{"name": "Fixture GPU", "vram_total_mib": 8192}], "cpu_physical_cores": 8})
    on_gpu = cm.decode_seconds(FACTS_DENSE, _placement(), 1024, lim, use_gpu=True)
    assert on_gpu["seconds"] == [None, None, None]
    assert cm.band_from_seconds(on_gpu["seconds"]) == {"low": None, "value": None, "high": None}
    cpu = cm.decode_seconds(FACTS_DENSE, _placement(non_expert_gpu_mib=0.0, non_expert_host_mib=2000.0), 1024, lim,
                            use_gpu=False)
    assert cpu["seconds"][1] > 0                                            # CPU rates are assumptions, stated as such


def test_expert_cache_helps_when_it_covers_the_experts_and_the_link_is_fast_enough():
    # Six layers holding 1200 MiB of experts: 200 MiB per layer, so a 2 GiB cache covers them.
    host = _placement(non_expert_gpu_mib=500.0, expert_host_mib=1200.0)
    no_cache = cm.decode_seconds(FACTS_MOE, host, 4096, LIM_3070, cache_mib=0)
    small = cm.decode_seconds(FACTS_MOE, host, 4096, LIM_3070, cache_mib=64)
    big = cm.decode_seconds(FACTS_MOE, host, 4096, LIM_3070, cache_mib=2048)
    assert big["cache_coverage"] > small["cache_coverage"] > 0
    # On this computer (fast system memory, PCIe 3.0) a cache that hits 60 % of the time is
    # roughly break-even: the model must not promise a gain it cannot justify.
    assert big["seconds"][1] <= no_cache["seconds"][1] * 1.10
    # On a PCIe 4.0 card the same cache clearly wins.
    fast = cm.limits({"gpus": [{"name": "NVIDIA GeForce RTX 3070", "pcie_gen": 4, "pcie_link_width": 16}],
                      "cpu_physical_cores": 8, "ram_bus_peak_gbps": 51.2})
    assert fast["pcie_gbps"] > LIM_3070["pcie_gbps"] * 1.9
    cached = cm.decode_seconds(FACTS_MOE, host, 4096, fast, cache_mib=2048)
    assert cached["seconds"][1] < cm.decode_seconds(FACTS_MOE, host, 4096, fast, cache_mib=0)["seconds"][1] * 0.8


def test_moe_with_experts_in_ram_is_predicted_at_the_measured_speed():
    """Anchored on a real run on the reference computer: Qwen3.6-35B-A3B (256 experts, 8 active,
    experts in system memory) decoded at about 30-40 tokens/s. The model's optimistic-to-
    pessimistic band must contain that, and its middle must be near it."""
    facts = {"n_experts": 256, "n_experts_active": 8, "n_params_expert": 32.2e9, "n_params_active": 3.45e9,
             "expert_fraction_per_token": 8 / 256, "layers_for_cache": 40}
    placement = _placement(non_expert_gpu_mib=3984.0, expert_host_mib=19792.0, kv_bytes_per_token=81920.0)
    dec = cm.decode_seconds(facts, placement, 8192, LIM_3070)
    band = cm.band_from_seconds(dec["seconds"])
    assert band["low"] <= 30 and band["high"] >= 40                 # the measured range is inside the band
    assert 25 <= band["value"] <= 45                                 # and the middle estimate is close to it
    pre = cm.band_from_seconds([s / 4096 if s is not None else None
                                for s in cm.prefill_seconds(facts, placement, 4096, LIM_3070)["seconds"]])
    assert pre["low"] <= 800 <= pre["high"]                          # measured: about 800 tokens/s prefill


# ------------------------------------------------------------------ feasibility and ranking
def test_model_that_fits_entirely_in_the_gpu_is_good_fit_and_runs_there():
    r = plan(dense_model(layers=8, block_mib=30), ctx=8192)
    assert r["verdict"]["verdict"] == "GOOD FIT" and r["best"]["mode"] == "gpu"
    assert r["best"]["config"]["gpu_layers"] == 9                       # 8 blocks + the output layer
    assert r["best"]["in_ram_mib"] == 0 and r["memory"]["vram_mib"] < 8192
    assert r["memory"]["kv_mib"] > 0 and r["stage"] == "PREDICTED"


def test_model_larger_than_vram_runs_hybrid_not_rejected():
    big = dense_model(layers=8, block_mib=450)                          # ~14.5 GiB of weights
    r = plan(big, ctx=8192)
    assert r["verdict"]["verdict"] in ("HYBRID", "SLOW EXPECTED")
    assert 1 <= r["best"]["config"]["gpu_layers"] < 9 and r["best"]["in_ram_mib"] > 0
    assert r["memory"]["vram_mib"] <= 8192 * 0.97
    assert r["verdict"]["reasons"] and r["best"]["label"] in pf.MODE_LABELS.values()


def test_more_vram_moves_more_of_the_same_model_onto_the_gpu():
    big = dense_model(layers=8, block_mib=450)
    assert plan(big, hw=HW_24G)["best"]["mode"] == "gpu"
    assert plan(big, hw=HW_24G)["verdict"]["verdict"] == "GOOD FIT"


def test_cpu_only_machine_plans_a_cpu_placement():
    small = dense_model(layers=8, block_mib=1)
    r = plan(small, hw=HW_CPU, lim=cm.limits({"cpu_physical_cores": 8, "ram_total_mib": 32679}))
    assert r["best"]["mode"] == "cpu" and r["best"]["config"]["gpu_layers"] == 0
    assert {c["mode"] for c in r["candidates"]} == {"cpu"}
    assert r["verdict"]["verdict"] in ("GOOD FIT", "HYBRID", "SLOW EXPECTED")
    huge = dense_model(layers=8, block_mib=2500)                         # ~80 GiB: more than any memory here
    r = plan(huge, hw=HW_CPU, lim=cm.limits({"cpu_physical_cores": 8}))
    assert r["verdict"]["verdict"] == "NOT SUPPORTED" and r["best"] is None
    assert any("memory" in reason for reason in r["verdict"]["reasons"])


def documented_ref():
    """The documented Inkling run on the reference computer, as a calibration reference."""
    obs = DOCUMENTED_OBSERVATIONS[0]
    return pf.Ref(obs["facts"], {**obs["placement_mib"], "kv_bytes_per_token": obs["facts"]["kv_bytes_per_token"]},
                 use_gpu=True, cache_mib=obs["config"]["moe_cache_mib"], decode_tps=obs["decode_tps"],
                 prefill_tps=None, prompt_tokens=obs["prompt_tokens"], label=obs["label"], source=obs["source"],
                 decode_low=obs["decode_low"], decode_high=obs["decode_high"])


def test_hard_incompatibility_is_distinct_from_slow():
    """Too big for every memory = NOT SUPPORTED; fits but slow = SLOW EXPECTED."""
    # Inkling on an 8 GB card: it fits, and the documented run of this architecture here
    # was measured at 0.6-1.5 tokens/s, so no optimistic bound reaches reading speed.
    slow = plan(inkling_like_model(experts=128, used=8), ctx=4096, refs=[documented_ref()])
    assert slow["speed"]["provenance"] == "CALIBRATED ESTIMATE"
    assert slow["verdict"]["verdict"] == "SLOW EXPECTED" and slow["best"] is not None
    assert slow["speed"]["decode"]["high"] < 5
    impossible = plan(dense_model(layers=8, block_mib=2500), ctx=8192)
    assert impossible["verdict"]["verdict"] == "NOT SUPPORTED" and impossible["best"] is None
    assert impossible["memory_floor"]["ram_mib"] > 32679


@pytest.mark.parametrize("kw,expected", [
    ({"arch_support": {"level": "unlisted"}}, "UNKNOWN"),
    ({"backend_available": False}, "UNKNOWN"),
    ({"is_projector": True}, "NOT SUPPORTED"),
])
def test_unknown_is_not_the_same_as_unsupported(kw, expected):
    r = plan(**kw)
    assert r["verdict"]["verdict"] == expected and r["best"] is None and r["speed"] is None
    assert r["verdict"]["reasons"]


def test_kv_precision_and_microbatch_are_only_reduced_when_memory_demands_it():
    comfortable = plan(dense_model(layers=8, block_mib=30))
    assert comfortable["best"]["config"]["kv_k"] == "auto" and comfortable["best"]["config"]["ubatch"] == 512
    tight = plan(inkling_like_model(), ctx=4096)                        # the attention workspace dominates the card
    assert tight["best"]["config"]["ubatch"] < 512
    assert tight["best"]["config"]["kv_k"] == "q8_0" or tight["best"]["config"]["ubatch"] < 512


def test_ranking_without_speed_rates_prefers_the_placement_with_least_host_memory():
    lim = cm.limits({"gpus": [{"name": "Fixture GPU", "vram_total_mib": 8192}], "cpu_physical_cores": 8})
    r = plan(dense_model(layers=8, block_mib=30), lim=lim)
    assert r["best"]["mode"] == "gpu" and r["best"]["in_ram_mib"] == 0
    assert r["speed"]["provenance"] == "UNAVAILABLE"
    assert r["speed"]["decode"] == {"low": None, "value": None, "high": None}    # nothing invented


def test_context_that_fits_nowhere_keeps_the_request_and_recommends_instead():
    # Phase 15 B4: when nothing fits the requested context, the analysis stays at the
    # request; the largest workable context becomes a recommendation and the verdict
    # names it. (It used to silently shrink the request — that is what "falls back" meant.)
    wide = dense_model(layers=32, block_mib=30, kv_heads=32, head_dim=128, ctx=262144)
    r = plan(wide, ctx=262144)
    assert r["requested_context_tokens"] == 262144
    assert r["context_tokens"] == 262144 and r.get("requested_context_feasible") is False
    assert r["best"] is None
    assert r.get("recommended_context_tokens") and r["recommended_context_tokens"] < 262144
    assert any(str(r["recommended_context_tokens"]) in x for x in r["verdict"]["reasons"])
    assert r["verdict"]["fit_evidence"]["weights_and_minimum_context_mib"]


def test_context_only_the_cpu_can_hold_shows_what_the_gpu_could_hold():
    # Wide KV (32 KV heads x 128): 256K tokens of cache need ~16 GiB even at 8 bit.
    small = dense_model(layers=8, block_mib=3, kv_heads=32, head_dim=128, ctx=262144)
    assert plan(small, ctx=262144)["best"]["mode"] == "hybrid"
    r = plan(small, ctx=262144, hw={**HW_8G, "vram_total_mib": 2048, "vram_free_mib": 2048,
                                    "ram_total_mib": 160000, "ram_available_mib": 150000})
    assert r["best"]["mode"] == "cpu"                            # 256K of cache does not fit the card
    alt = r["gpu_context_alternative"]
    assert alt["mode"] == "hybrid" and 0 < alt["context_tokens"] < 262144
    assert alt["context_tokens"] == 65536


def test_capacity_is_separated_from_occupancy():
    r = plan(dense_model(layers=8, block_mib=30, ctx=131072), ctx=32768)
    assert "actually filled" in r["occupancy_note"]
    curve = r["context_curve"]
    assert [c["occupancy_tokens"] for c in curve] == sorted(c["occupancy_tokens"] for c in curve)
    assert curve[-1]["occupancy_tokens"] == 32768                                  # configured capacity, not a 32K prompt
    assert curve[-1]["analytic_decode"]["value"] < curve[0]["analytic_decode"]["value"]   # fuller context = slower
    assert all(c["analytic_decode"]["value"] is not None for c in curve)


def test_context_choices_are_all_selectable_with_recommendations_marked_and_never_claimed_verified():
    # Phase 15 B3/B4: a slow context is information, not a prohibition. Everything within
    # the model's trained range stays selectable; what fits memory is marked recommended;
    # beyond the trained range is an explicitly experimental override. Nothing is ever
    # advertised as verified before download.
    gg = dense_model(layers=8, block_mib=30, ctx=40960)
    r = plan(gg, ctx=8192)
    options = pf.context_options(40960, r.get("max_context_tokens"), 8192)
    assert [o["tokens"] for o in options if o["offered"]] == [4096, 8192, 16384, 32768, 65536, 131072,
                                                              262144, 524288, 1048576]
    assert [o["tokens"] for o in options if o.get("recommended")] == [4096, 8192, 16384, 32768]
    beyond = next(o for o in options if o["tokens"] == 65536)
    assert beyond["offered"] is True and beyond.get("experimental") is True
    assert "trained context" in beyond["reason"] and "experimental" in beyond["reason"]
    assert all(o.get("verified") is False for o in options)
    tight = pf.context_options(131072, 16384, 8192)
    assert [o["tokens"] for o in tight if o["offered"]] == [4096, 8192, 16384, 32768, 65536, 131072,
                                                            262144, 524288, 1048576]
    assert [o["tokens"] for o in tight if o.get("recommended")] == [4096, 8192, 16384]
    assert [o["tokens"] for o in tight if o.get("experimental")] == [262144, 524288, 1048576]
    assert all("not to fit" in o["reason"] for o in tight
               if not o.get("recommended") and not o.get("experimental") and o["tokens"] <= 131072)


def test_estimates_carry_provenance_and_uncertainty_and_are_never_measured():
    for gg, hw in ((dense_model(layers=8, block_mib=30), HW_8G), (inkling_like_model(), HW_8G),
                   (moe_model(), HW_24G)):
        r = plan(gg, hw=hw)
        s = r["speed"]
        assert r["stage"] == "PREDICTED" and s["kind"] == "PREDICTED"
        assert s["provenance"] in ("ANALYTICAL ESTIMATE", "CALIBRATED ESTIMATE", "UNAVAILABLE")
        assert "MEASURED" not in s["provenance"] and s["low_confidence"] is True
        assert s["basis"] and s["usable_references"] == 0
        if s["decode"]["value"] is not None:
            assert 0 < s["decode"]["low"] <= s["decode"]["value"] <= s["decode"]["high"]
            assert s["prefill"]["low"] <= s["prefill"]["value"] <= s["prefill"]["high"]
            assert s["ttft_seconds"]["low"] <= s["ttft_seconds"]["high"]


# ------------------------------------------------------------------ calibration
def _ref(facts, decode_tps, label="ref", source="benchmark row (verified on this computer)", gpu_mib=600.0, **kw):
    placement = {"non_expert_gpu_mib": gpu_mib, "non_expert_host_mib": 0.0, "expert_gpu_mib": 0.0,
                 "expert_host_mib": 0.0, "kv_bytes_per_token": 114688.0}
    return pf.Ref(facts, placement, use_gpu=True, cache_mib=0.0, decode_tps=decode_tps, prefill_tps=8000.0,
                  prompt_tokens=1024, label=label, source=source, **kw)


def test_prediction_is_calibrated_from_a_measured_model_of_the_same_architecture():
    target_facts = classify_gguf(dense_model(layers=8, block_mib=30))
    target_facts["bits_per_weight"] = 4.5
    ref_facts = {**target_facts, "n_params_active": 1.0e9}
    r = plan(facts=target_facts, refs=[_ref(ref_facts, 120.0)])
    s = r["speed"]
    assert s["provenance"] == "CALIBRATED ESTIMATE" and s["usable_references"] == 1
    assert s["references"][0]["label"] == "ref" and "MEASURED" not in s["provenance"]
    # the reference is smaller (less to read per token), so the target is predicted slower than it
    assert s["decode"]["value"] < 120.0 and s["decode"]["low"] < s["decode"]["value"] < s["decode"]["high"]
    assert s["prefill"] is not None


def test_measurement_of_an_unrelated_model_does_not_calibrate():
    target_facts = classify_gguf(dense_model(layers=8, block_mib=30))
    unrelated = {**target_facts, "arch": "gemma", "model_type": "moe"}
    r = plan(facts=target_facts, refs=[_ref(unrelated, 120.0)])
    assert r["speed"]["provenance"] == "ANALYTICAL ESTIMATE" and r["speed"]["usable_references"] == 0


def test_calibrated_curve_follows_the_measured_to_analytical_ratio():
    target_facts = classify_gguf(dense_model(layers=8, block_mib=30))
    r = plan(facts=target_facts, refs=[_ref(target_facts, 100.0)], ctx=16384)
    assert r["speed"]["provenance"] == "CALIBRATED ESTIMATE"
    values = [c["decode"]["value"] for c in r["context_curve"]]
    assert values == sorted(values, reverse=True)                       # a fuller context is slower


def test_documented_run_is_used_with_low_confidence_and_its_measured_band():
    obs = DOCUMENTED_OBSERVATIONS[0]
    gg = inkling_like_model(experts=128, used=8)                      # same routing as the documented model
    facts = classify_gguf(gg)
    facts["bits_per_weight"] = 4.25
    ref = pf.Ref(obs["facts"], {**obs["placement_mib"], "kv_bytes_per_token": obs["facts"]["kv_bytes_per_token"]},
                 use_gpu=True, cache_mib=obs["config"]["moe_cache_mib"], decode_tps=obs["decode_tps"],
                 prefill_tps=None, prompt_tokens=obs["prompt_tokens"], label=obs["label"], source=obs["source"],
                 decode_low=obs["decode_low"], decode_high=obs["decode_high"])
    # Same placement as the documented run -> the prediction is the documented range itself.
    out = pf.calibrate(facts, {**obs["placement_mib"], "kv_bytes_per_token": obs["facts"]["kv_bytes_per_token"]},
                       True, obs["config"]["moe_cache_mib"], 4096, [ref], LIM_3070)
    assert out["low_confidence"] is True and "documented" in out["basis"]
    assert out["decode"]["low"] == pytest.approx(0.6, abs=0.06)
    assert out["decode"]["high"] == pytest.approx(1.5, abs=0.2)
    assert model_matches(facts, obs["matches_model"])


def test_documented_observations_apply_only_to_their_own_hardware():
    obs = DOCUMENTED_OBSERVATIONS[0]["matches_hardware"]
    assert hardware_matches(REPORT_3070, obs)
    other_gpu = {**REPORT_3070, "gpus": [{**GPU_3070, "name": "NVIDIA GeForce RTX 4090", "vram_total_mib": 24576}]}
    other_cpu = {**REPORT_3070, "cpu_model": "Intel Core i9-13900K"}
    assert not hardware_matches(other_gpu, obs) and not hardware_matches(other_cpu, obs)
    assert not hardware_matches(None, obs)
    for o in DOCUMENTED_OBSERVATIONS:
        assert "DOCUMENTED" in o["source"] and "not a benchmark" in o["source"]


# ------------------------------------------------------------------ quantization choice
def _variant(name, size, bpw, verdict):
    return {"name": name, "size": size, "bpw": bpw, "verdict": verdict}


def test_recommended_quant_is_the_best_quality_that_runs_well_not_the_fastest():
    variants = [_variant("m-Q2_K.gguf", 2, 3.0, "GOOD FIT"), _variant("m-Q4_K_M.gguf", 4, 4.8, "GOOD FIT"),
                _variant("m-Q8_0.gguf", 7, 8.5, "GOOD FIT"), _variant("m-F16.gguf", 14, 16.0, "HYBRID")]
    rec = pf.recommend_variant(variants)
    assert rec["variant"]["name"] == "m-Q8_0.gguf" and rec["confidence"] == "MEDIUM"
    assert "highest-quality" in rec["reason"]


def test_when_nothing_fits_the_gpu_a_standard_quality_version_is_chosen_over_larger_ones():
    variants = [_variant("m-Q4_K_M.gguf", 4, 4.8, "HYBRID"), _variant("m-Q6_K.gguf", 5.5, 6.6, "HYBRID"),
                _variant("m-Q8_0.gguf", 7, 8.5, "HYBRID"), _variant("m-Q2_K.gguf", 2, 3.0, "GOOD FIT")]
    assert pf.recommend_variant(variants)["variant"]["name"] == "m-Q2_K.gguf"       # a clean fit still wins
    without = [v for v in variants if v["verdict"] != "GOOD FIT"]
    rec = pf.recommend_variant(without)
    assert rec["variant"]["name"] == "m-Q4_K_M.gguf" and rec["confidence"] == "LOW"
    slow = [_variant("m-Q4_K_M.gguf", 4, 4.8, "SLOW EXPECTED"), _variant("m-Q8_0.gguf", 7, 8.5, "SLOW EXPECTED")]
    assert pf.recommend_variant(slow)["variant"]["name"] == "m-Q4_K_M.gguf"
    assert pf.recommend_variant([_variant("m-Q8_0.gguf", 7, 8.5, "NOT SUPPORTED")])["variant"] is None
    assert pf.recommend_variant([])["variant"] is None


def test_quant_labels_from_names_and_their_quality_rank():
    assert pf.quant_from_name("Qwen3-8B-Q4_K_M.gguf") == "Q4_K_M"
    assert pf.quant_from_name("model-IQ4_XS-00001-of-00002.gguf") == "IQ4_XS"
    assert pf.quant_from_name("model.gguf") is None
    assert pf.quant_bits_label("Q8_0") > pf.quant_bits_label("Q4_K_M") > pf.quant_bits_label("IQ2_XS")


# ------------------------------------------------------------------ Inkling attention workspace
def test_attention_workspace_is_charged_for_the_looped_architecture_only():
    assert architecture_compute_buffers("llama", 4096, 512) is None
    charged = architecture_compute_buffers("inkling2_loop", 4096, 512)
    assert charged["applies"] is True and charged["mib"] >= 7100
    # Follow-up: the composition IS established now — the dominant term is the scheduler's
    # device-side weight-copy lifetime across loop passes (issue #32910), not a mystery.
    assert charged["provenance"].startswith("MEASURED FLOOR")
    assert "scheduler weight-copy lifetime" in charged["provenance"]


@pytest.mark.parametrize("build", [None, "", "unknown", "12631", "12672"])
def test_workspace_is_charged_on_every_engine_build_known_to_lack_the_fix(build):
    assert inkling_attention_fix_present(build) is False
    assert architecture_compute_buffers("inkling2_loop", 4096, 512, build)["applies"] is True


def test_workspace_would_not_be_charged_once_a_fixed_build_exists(monkeypatch):
    monkeypatch.setattr("services.performance.memory_plan.INKLING_BIAS_FIX_MIN_BUILD", 13000)
    assert inkling_attention_fix_present("b13000") is True and inkling_attention_fix_present("12999") is False
    assert inkling_attention_fix_present(None) is False
    assert architecture_compute_buffers("inkling2_loop", 4096, 512, 13000)["applies"] is False


def test_workspace_grows_with_context_and_shrinks_a_little_with_the_microbatch():
    base = architecture_compute_buffers("inkling2_loop", 4096, 512)["mib"]
    assert architecture_compute_buffers("inkling2_loop", 16384, 512)["mib"] > base
    small = architecture_compute_buffers("inkling2_loop", 4096, 128)["mib"]
    assert base - 0.35 * base < small < base                      # upstream: about 300 MiB saved, not a fraction of it


def test_planner_reports_the_workspace_instead_of_the_old_small_heuristic():
    gg = inkling_like_model()
    cfg = {"context_tokens": 4096, "gpu_layers": 49, "cpu_moe": True, "backend_build": "12631"}
    p = memory_plan(gg, cfg, 8192, 8192, 30000, gpu_layers=49)
    assert p["components"]["compute_buffers_mib_heuristic"] >= 7000        # was ~420 before
    assert p["feasibility"] == "NEEDS_MORE_MEMORY"                         # does not fit an 8 GB card
    assert any("workspace" in t for t in p["components"]["compute_buffer_terms"])
    assert any("no released llama.cpp build" in limit for limit in p["backend_limits"])
    assert memory_plan(gg, {**cfg, "gpu_layers": 49}, 24576, 24576, 30000, gpu_layers=49)["feasibility"] == "FITS_PREDICTED"
    dense = memory_plan(dense_model(), {"context_tokens": 4096, "backend_build": "12631"}, 8192, None, None)
    assert "architecture_compute_buffers" not in dense and dense["components"]["compute_buffers_mib_heuristic"] < 1000


def test_candidate_configuration_includes_the_microbatch_as_a_tunable():
    configs = [c["config"] for c in plan(dense_model(layers=8, block_mib=30))["candidates"]]
    assert configs and all("ubatch" in c for c in configs)
    assert all(c["ubatch"] in (512, 256, 128) for c in configs)


def test_split_file_whose_read_shard_holds_only_part_of_the_model():
    """Real layout: the shards hold different blocks, and embeddings/output live in one of them."""
    from tests.unit.synthetic import model
    kv = {"general.architecture": "llama", "llama.block_count": 4, "llama.embedding_length": 64,
          "llama.attention.head_count": 4, "llama.attention.head_count_kv": 2, "llama.attention.key_length": 64,
          "llama.attention.value_length": 64, "general.parameter_count": ("u64", 1_000_000)}
    # The shard that was read holds blocks 2 and 3 and nothing else.
    shard = model(kv, [(f"blk.{b}.attn_q.weight", [1000], 2, 1_000_000) for b in (2, 3)])
    total = shard.bytes_read + 4 * 1_000_000 + 5_000_000              # four blocks and five MB of other weights
    gg = pf.expand_split(shard, total)
    assert sorted(gg.tensors) == ["blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.2.attn_q.weight",
                                  "blk.3.attn_q.weight", "token_embd.weight"]
    assert all(t.stored_bytes == 1_000_000 for n, t in gg.tensors.items() if n.startswith("blk."))
    assert gg.tensors["token_embd.weight"].stored_bytes == 5_000_000
    assert sum(t.stored_bytes for t in gg.tensors.values()) == total - shard.bytes_read
    assert gg.shard_count_declared is None                       # complete: sizes came from the manifest
    facts = classify_gguf(gg)
    assert facts["n_layers_physical"] == 4 and facts["is_moe"] is False
    assert pf.expand_split(dense_model(layers=2), 0) is None      # no published size: nothing to spread


def test_a_first_shard_that_is_only_a_header_is_combined_with_the_largest_shard():
    """Found live: 'model-00001-of-00003.gguf' was 11 MB of metadata and not one tensor, and
    the other shards held the tensors without declaring an architecture."""
    from services.hub.remote import inspect_gguf_file, shard_groups
    from tests.unit.test_remote_meta import FakeInspector, _file
    from tests.unit.synthetic import model
    header_only = model({"general.architecture": "llama", "llama.block_count": 2, "split.count": 3}, [])
    with_weights = dense_model(layers=2, block_mib=0.002, embd_mib=0.001, out_mib=0.001)
    insp = FakeInspector({"m-00001-of-00003.gguf": header_only, "m-00002-of-00003.gguf": with_weights,
                          "m-00003-of-00003.gguf": with_weights})
    group = shard_groups([_file("m-00001-of-00003.gguf", 10_946_618), _file("m-00002-of-00003.gguf", 30_000_000_000),
                          _file("m-00003-of-00003.gguf", 20_000_000_000)])[0]
    gg = inspect_gguf_file(insp, "o/m", group, "rev")
    assert [n for n, _ in insp.calls] == ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf"]
    assert len(gg.tensors) == 21 and gg.split_other_shard is True
    assert gg.kv["general.architecture"] == "llama"                 # metadata from the first shard
    assert gg.header_bytes == len(pathlib_name(header_only)) + len(pathlib_name(with_weights))


def pathlib_name(gg):
    return header_bytes_of(gg)


def header_bytes_of(gg):
    from tests.unit.synthetic import header_bytes
    return header_bytes(gg.kv, [(t.name, t.dims, t.type, t.stored_bytes) for t in gg.tensors.values()])
