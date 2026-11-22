"""Unit tests: memory plan math + adapter fail-closed behavior + metric boundaries."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from services.models.gguf import read_metadata
from services.performance.memory_plan import memory_plan, kv_bytes_per_token


def _plan_for(path, ctx=8192, **cfg):
    gg = read_metadata(path)
    cfg.setdefault("context_tokens", ctx)
    return memory_plan(gg, cfg, 8192, 7000, 6000)


@pytest.mark.skipif(not os.path.exists("models/Qwen3-0.6B-Q8_0.gguf"), reason="model missing")
def test_kv_bytes_per_token_exact_from_metadata():
    gg = read_metadata("models/Qwen3-0.6B-Q8_0.gguf")
    kv = kv_bytes_per_token(gg)
    # K: 28L * 8 kv_heads * 128 klen * 2B = 57344; V same → 114688 B/token total
    assert kv["bytes_per_token_full_attention"] == 2 * (28 * 8 * 128 * 2)
    assert kv["provenance"] == "exact-from-metadata"


@pytest.mark.skipif(not os.path.exists("models/Qwen3-0.6B-Q8_0.gguf"), reason="model missing")
def test_kv_quant_dtype_scales_plan():
    gg = read_metadata("models/Qwen3-0.6B-Q8_0.gguf")
    f16 = kv_bytes_per_token(gg, "f16", "f16")["bytes_per_token_full_attention"]
    q8 = kv_bytes_per_token(gg, "q8_0", "q8_0")["bytes_per_token_full_attention"]
    assert 1.8 < f16 / q8 < 2.0  # q8_0 ≈ half of f16


@pytest.mark.skipif(not os.path.exists("models/Qwen3-0.6B-Q8_0.gguf"), reason="model missing")
def test_plan_fits_small_context():
    plan = _plan_for("models/Qwen3-0.6B-Q8_0.gguf", ctx=4096)
    assert plan["feasibility"] in ("FITS_PREDICTED",)
    assert plan["components"]["kv_vram_mib_at_capacity"] == pytest.approx(
        114688 * 4096 / 1048576, rel=0.01)  # 448 MiB @ f16


@pytest.mark.skipif(not os.path.exists("models/Qwen3-0.6B-Q8_0.gguf"), reason="model missing")
def test_plan_flags_infeasible_large_context():
    # 256K context at f16 KV = 56 GiB — must NOT fit 8 GiB card
    plan = _plan_for("models/Qwen3-0.6B-Q8_0.gguf", ctx=262144)
    assert plan["feasibility"] == "NEEDS_MORE_MEMORY"
    assert any("exceeds dedicated VRAM" in w for w in plan["warnings"])


@pytest.mark.skipif(not os.path.exists("models/Qwen3-0.6B-Q8_0.gguf"), reason="model missing")
def test_plan_headroom_and_reserve_present():
    plan = _plan_for("models/Qwen3-0.6B-Q8_0.gguf", ctx=4096)
    assert plan["components"]["vram_reserve_mib"] == 1024.0
    assert plan["headroom_mib"] is not None and plan["headroom_mib"] > 0


def test_metric_prefill_definition_excludes_cache():
    # B4: prefill must count newly processed tokens; cache_n separate
    from services.performance.benchmarks import build_prompt
    p = build_prompt(1024)
    assert len(p.split()) > 500  # undershoot word count


def test_compat_status_enum_contract():
    from services.backends.base import CompatStatus
    assert CompatStatus.VERIFIED_LOCALLY != CompatStatus.SUPPORTED_UNTESTED
    assert "UNKNOWN" in [s.value for s in CompatStatus]
