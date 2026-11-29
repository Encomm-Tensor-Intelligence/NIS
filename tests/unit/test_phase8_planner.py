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
    but a hybrid placement must be found instead of treating 17.6 GB as VRAM-bound.

    Corrected 2026-11-25 for the measured attention workspace: this architecture allocates
    a ~7.6 GiB compute buffer in llama.cpp b12631 (7,607.91 MiB measured here; upstream
    issue #32910). The planner used to predict ~420 MiB for it, which made a hybrid
    placement look possible on an 8 GB card; the real run spilled into shared memory.
    The hybrid placement is therefore asserted on a 12 GB card, and the 8 GB case is
    asserted to say plainly that nothing fits.
    """
    gg = read_metadata(INKLING)
    requested = {"context_tokens": 4096, "kv_k": "q8_0", "kv_v": "q8_0", "gpu_layers": 999}
    rec = recommend_placement(gg, requested, gpu_vram_total_mib=12288, gpu_vram_free_mib=11000,
                              ram_available_mib=20000)
    assert rec["requested_feasibility"] == "NEEDS_MORE_MEMORY"
    assert rec["recommendation"] is not None
    rec_cfg = rec["recommendation"]["config"]
    assert rec_cfg.get("cpu_moe") is True or rec_cfg.get("gpu_layers", 999) < 25
    assert rec["recommendation"]["plan"]["feasibility"] == "FITS_PREDICTED"
    assert "NOT required in VRAM" in rec["recommendation"]["note"]
    # The workspace is part of that plan, not assumed away.
    assert rec["recommendation"]["plan"]["components"]["compute_buffers_mib_heuristic"] >= 7100


@pytest.mark.skipif(not os.path.exists(INKLING), reason="Inkling not downloaded")
def test_recommend_placement_admits_nothing_fits_on_an_8gb_card():
    """With the measured workspace charged, an 8 GB card cannot hold any GPU placement of
    Inkling at 4K context: the answer must be "does not fit", never an optimistic plan."""
    gg = read_metadata(INKLING)
    rec = recommend_placement(gg, {"context_tokens": 4096, "kv_k": "q8_0", "kv_v": "q8_0", "gpu_layers": 999},
                              gpu_vram_total_mib=8192, gpu_vram_free_mib=8192, ram_available_mib=20000)
    assert rec["recommendation"] is None
    assert "no bounded candidate fits" in rec["recommendation_reason"]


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
        config={"context_tokens": 32768, "moe_cache_mib": 1024,
                "expert_host_mib": 13 * 1024, "host_kv_mib": 1024},
        gpu_vram_total_mib=8192, gpu_vram_free_mib=7000, ram_available_mib=16_000,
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


# Verbatim lines from archived startup logs of ninfer 2026-11-22.5 on the reference machine
# (8 GiB RTX 3070, 32 GiB RAM). They are the ground truth the planner is checked against.
ARCHIVED_SERVED = [
    "2026-11-22 20:17:59.107  INFO  engine | Inkling 2: 1 sequence(s), prompt chunks of 2048 tokens, mxfp8 KV "
    "524 MiB at most, growing with the sequences beside an elastic expert cache, workspace 1338 MiB",
    "2026-11-22 20:17:59.107  INFO  engine | Inkling 2: experts in pinned host memory and artifact files, cache "
    "0 MiB (0 slots), 2 layer bank(s) 1337 MiB, metadata 0.4 MiB, pinned delivery 136.6 MiB, pinned expert "
    "sources 6014 MiB, expert sources in the files 7371 MiB",
    "2026-11-22 20:18:00.086  INFO  engine ready | Inkling-2-Mini-UD-IQ4_XS | total 1m 33.4s | weights 1.95 GiB | CUDA sync auto",
    "2026-11-22 20:18:00.101  INFO  capacity | KV 4,096 tokens, mxfp8, explicit | pages 0/0 | runtime 3.22 GiB | free 644.2 MiB",
    "2026-11-22 20:18:23.628  INFO  listening on http://127.0.0.1:51447 | model Inkling-2-Mini-UD-IQ4_XS | auth disabled",
]
# The default host-expert budget pinned 11,380 MiB and left too little for the 8,192 MiB host KV.
# 11,380 + 2,005 in files = 13,385 MiB, and 6,014 + 7,371 in the served run = 13,385 MiB: both of the
# backend's own decompositions equal the expert total read from the artifact manifest.
ARCHIVED_HOST_KV_FAILURE = [
    "2026-11-22 20:04:34.020  INFO  engine | Inkling 2: experts in pinned host memory and artifact files, cache "
    "0 MiB (0 slots), 2 layer bank(s) 1337 MiB, metadata 0.4 MiB, pinned delivery 136.6 MiB, pinned expert "
    "sources 11380 MiB, expert sources in the files 2005 MiB",
    "2026-11-22 20:04:34.021  ERROR startup failed | finalizing engine | 120 us",
    "2026-11-22 20:04:35.082  ERROR failed to pin 8192 MiB of host memory: the host has 8095 MiB available",
]
ARCHIVED_CACHE_LINES = [
    "2026-11-22 18:17:27.720  ERROR expert delivery: cache needs 1069885440 device bytes, but only 468189184 "
    "remain after keep_free_bytes=335544320",
]
ARTIFACT_BYTES = 16_494_910_976
FREE_VRAM_BEFORE_LOAD = 3940          # archived: 3.22 GiB in use by the engine + 644 MiB still free at ready
FREE_RAM = 13_000                     # archived: ~7.9-8.1 GiB left after 11,380 MiB of experts were pinned


def _ninfer_manifest_fixture() -> dict:
    """The byte classes of the published Inkling artifact, as its manifest reports them."""
    mib = 1024 * 1024
    return {"bytes": {"experts": 13385.3 * mib, "text_other": 2031.6 * mib, "drafter": 596.0 * mib,
                      "vision": 327.5 * mib, "resources": 25.0 * mib},
            "layer_count": 24, "config": {"num_key_value_heads": 8, "head_dim": 128,
                                          "loop": {"core_start": 6, "core_end": 18, "num_passes": 3}}}


def test_ninfer_planner_reproduces_the_archived_startup_outcomes():
    """Three ninfer starts were archived on the reference machine. The planner must reach the same
    verdict for each — before any load (estimates) and after (using the backend's own report)."""
    from services.backends.placement import parse_ninfer_log
    manifest = _ninfer_manifest_fixture()
    served = parse_ninfer_log(ARCHIVED_SERVED)
    assert served["complete"] and served["device_weights_gib"] == 1.95
    assert (served["workspace_mib"], served["kv_max_mib"], served["kv"]["tokens"]) == (1338.0, 524.0, 4096)
    assert served["expert"]["pinned_expert_sources_mib"] == 6014 and served["free_vram_at_ready_mib"] == 644.2
    failed = parse_ninfer_log(ARCHIVED_HOST_KV_FAILURE)
    assert not failed["complete"] and "failed to pin 8192 MiB" in failed["errors"][-1]
    assert failed["expert"]["pinned_expert_sources_mib"] == 11380

    cases = [  # configuration -> archived outcome
        ({"cpu_moe": True}, "NEEDS_MORE_MEMORY"),                                  # host KV pin failed
        ({"cpu_moe": True, "moe_cache_mib": 1024}, "NEEDS_MORE_MEMORY"),            # cache did not fit
        ({"cpu_moe": True, "expert_host_mib": 6144, "host_kv_mib": 1024}, "FITS_PREDICTED"),   # served
    ]
    for config, outcome in cases:
        for label, measured in (("estimates", None), ("after a load", served)):
            plan = ninfer_memory_plan(ARTIFACT_BYTES, {"context_tokens": 4096, **config}, 8192,
                                      FREE_VRAM_BEFORE_LOAD, FREE_RAM, manifest=manifest, measured=measured)
            assert plan["feasibility"] == outcome, (config, label, plan["warnings"])
    # What the archived failure was: the default host KV (8192 MiB, pinned) on top of pinned experts.
    default = ninfer_memory_plan(ARTIFACT_BYTES, {"context_tokens": 4096, "cpu_moe": True}, 8192,
                                 FREE_VRAM_BEFORE_LOAD, FREE_RAM, manifest=manifest)
    assert default["components"]["host_kv_ram_mib"] == 8192 and default["backend_limits"]
    assert any("host KV" in w for w in default["warnings"])
    # The estimate without a load is within 3% of the weights the backend really loaded (text only).
    estimate = ninfer_memory_plan(ARTIFACT_BYTES, {"context_tokens": 4096, "cpu_moe": True}, 8192,
                                  FREE_VRAM_BEFORE_LOAD, FREE_RAM, manifest=manifest)
    assert estimate["components"]["weights_device_vram_mib"] == pytest.approx(1.95 * 1024, rel=0.03)
    with_drafter = ninfer_memory_plan(ARTIFACT_BYTES, {"context_tokens": 4096, "cpu_moe": True, "components": ["text", "dspark"]},
                                       8192, FREE_VRAM_BEFORE_LOAD, FREE_RAM, manifest=manifest)
    assert with_drafter["components"]["weights_device_vram_mib"] > estimate["components"]["weights_device_vram_mib"] + 500


def test_competition_extended_context_requires_proven_fit():
    from services.performance.competition import CompetitionRunner
    r = CompetitionRunner({}, None, None, None, None, {})
    ok, why = r.memory_feasible("ninfer", {"feasibility": "UNKNOWN"}, 65536)
    assert not ok and "proven fit" in why
    ok2, _ = r.memory_feasible("ninfer", {"feasibility": "FITS_PREDICTED"}, 65536)
    assert ok2


def test_competition_skips_what_the_planner_says_does_not_fit():
    """A predicted-infeasible placement is not loaded: an over-subscribed GPU on Windows pages
    instead of failing and then crawls, which would yield a meaningless slow number."""
    from services.performance.competition import CompetitionRunner
    r = CompetitionRunner({}, None, None, None, None, {})
    ok, why = r.memory_feasible("llama.cpp", {"feasibility": "NEEDS_MORE_MEMORY", "warnings": ["exceeds VRAM"]}, 4096)
    assert not ok and "exceeds VRAM" in why and "4096" in why
    assert not r.memory_feasible("llama.cpp", {"feasibility": "NEEDS_MORE_MEMORY"}, 16384)[0]
    # It fits the GPU but host RAM is short: it does run, so it is measured and the reason is stated.
    ok, why = r.memory_feasible("ninfer", {"feasibility": "FITS_WITH_RISK"}, 4096)
    assert ok and "host memory is short" in why
    assert r.memory_feasible("ninfer", {"feasibility": "UNKNOWN"}, 4096)[0]
    assert not r.memory_feasible("ninfer", {"feasibility": "UNKNOWN"}, 65536)[0]
    assert r.memory_feasible("ninfer", None, 8192)[0] and not r.memory_feasible("ninfer", None, 65536)[0]


def test_planner_provenance_taxonomy():
    """Phase F taxonomy: no provenance string may claim 'exact' for an unmeasured allocation."""
    if not os.path.exists(QWEN):
        pytest.skip("Qwen not downloaded")
    gg = read_metadata(QWEN)
    plan = memory_plan(gg, {"context_tokens": 8192}, 8192, 7000, 6000)
    kv_prov = plan["kv_provenance"]
    # KV is a calculation from metadata — must be labeled as calculated/formula, not raw "exact"
    assert ("CALCULATED" in kv_prov.upper()) or ("formula" in kv_prov or "metadata" in kv_prov)
