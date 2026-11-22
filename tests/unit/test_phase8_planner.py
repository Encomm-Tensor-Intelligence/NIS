"""Phase 8 tests: placement recommendation (D), competition gates (C), telemetry signals (F)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from services.models.gguf import read_metadata
from services.performance.memory_plan import memory_plan, recommend_placement, ninfer_memory_plan

QWEN = "models/Qwen3-0.6B-Q8_0.gguf"
INKLING = "models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf"


@pytest.mark.skipif(not os.path.exists(INKLING), reason="Inkling not downloaded")
def test_recommend_placement_finds_hybrid_when_full_gpu_fails():
    """Phase D core regression: full-GPU plan says NEEDS_MORE_MEMORY for Inkling,
    but a hybrid placement must be found instead of treating 17.6 GB as VRAM-bound."""
    gg = read_metadata(INKLING)
    rec = recommend_placement(gg, {"context_tokens": 4096, "kv_k": "q8_0", "kv_v": "q8_0",
                                   "gpu_layers": 999},
                              gpu_vram_total_mib=8192, gpu_vram_free_mib=7000,
                              ram_available_mib=6000)
    assert rec["requested_feasibility"] == "NEEDS_MORE_MEMORY"
    assert rec["recommendation"] is not None
    rec_cfg = rec["recommendation"]["config"]
    assert rec_cfg.get("cpu_moe") is True or rec_cfg.get("gpu_layers", 999) < 25
    assert rec["recommendation"]["plan"]["feasibility"] == "FITS_PREDICTED"
    assert "NOT required in VRAM" in rec["recommendation"]["note"]


@pytest.mark.skipif(not os.path.exists(QWEN), reason="Qwen not downloaded")
def test_recommend_placement_short_circuits_when_already_fits():
    gg = read_metadata(QWEN)
    rec = recommend_placement(gg, {"context_tokens": 4096, "gpu_layers": 999},
                              8192, 7000, 6000)
    assert rec["requested_feasibility"] == "FITS_PREDICTED"
    assert rec["recommendation"] is None


def test_ninfer_plan_hybrid_is_not_total_size_in_vram():
    """ninfer with host-resident experts: VRAM must NOT include the expert bytes."""
    plan = ninfer_memory_plan(
        artifact_size_bytes=16_494_910_976,
        config={"context_tokens": 32768, "moe_cache_mib": 1024},
        gpu_vram_total_mib=8192, gpu_vram_free_mib=7000, ram_available_mib=14_000,
        documented_expert_bytes=13 * 1024 * 1024 * 1024)
    c = plan["components"]
    assert c["experts_host_ram_mib"] == pytest.approx(13 * 1024, rel=0.01)
    assert c["vram_total_mib"] < 8192  # dense + kv + cache only
    assert plan["feasibility"] == "FITS_PREDICTED"
    # provenance must not claim exactness
    assert plan["provenance"]["experts"].startswith("ESTIMATED")


def test_ninfer_plan_flags_ram_pressure():
    plan = ninfer_memory_plan(
        artifact_size_bytes=16_494_910_976,
        config={"context_tokens": 4096},
        gpu_vram_total_mib=8192, gpu_vram_free_mib=7000, ram_available_mib=2000,
        documented_expert_bytes=13 * 1024 * 1024 * 1024)
    assert plan["feasibility"] == "NEEDS_MORE_MEMORY"
    assert any("pinned host experts" in w for w in plan["warnings"])


def test_competition_extended_context_requires_proven_fit():
    from services.performance.competition import CompetitionRunner
    r = CompetitionRunner({}, None, None, None, None, {})
    ok, why = r.memory_feasible("ninfer", {"feasibility": "UNKNOWN"}, 65536)
    assert not ok and "proven fit" in why
    ok2, _ = r.memory_feasible("ninfer", {"feasibility": "FITS_PREDICTED"}, 65536)
    assert ok2


def test_competition_small_ctx_trial_allowed_with_reserve():
    from services.performance.competition import CompetitionRunner
    r = CompetitionRunner({}, None, None, None, None, {})
    ok, why = r.memory_feasible("llama.cpp", {"feasibility": "NEEDS_MORE_MEMORY"}, 4096)
    assert ok and "reserve" in why
    ok2, _ = r.memory_feasible("llama.cpp", {"feasibility": "NEEDS_MORE_MEMORY"}, 16384)
    assert not ok2


def test_planner_provenance_taxonomy():
    """Phase F taxonomy: no provenance string may claim 'exact' for an unmeasured allocation."""
    if not os.path.exists(QWEN):
        pytest.skip("Qwen not downloaded")
    gg = read_metadata(QWEN)
    plan = memory_plan(gg, {"context_tokens": 8192}, 8192, 7000, 6000)
    kv_prov = plan["kv_provenance"]
    # KV is a calculation from metadata — must be labeled as calculated/formula, not raw "exact"
    assert ("CALCULATED" in kv_prov.upper()) or ("formula" in kv_prov or "metadata" in kv_prov)
