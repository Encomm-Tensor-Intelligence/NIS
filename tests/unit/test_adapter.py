"""Unit tests: llama.cpp adapter — flag verification from --help probe (fail-closed)."""
import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

EXE = os.path.join("backend_store", "llama.cpp", "b12631", "bin", "llama-server.exe")


@pytest.mark.skipif(not os.path.exists(EXE), reason="llama-server not downloaded")
def test_probe_extracts_version_and_flags():
    from services.backends.llamacpp import LlamaCppAdapter
    a = LlamaCppAdapter(EXE)
    m = asyncio.get_event_loop().run_until_complete(a.probe())
    assert m.build == "12631"
    assert "--cpu-moe" in m.verified_flags
    assert "--moe-cache-mib" in m.verified_flags
    assert "--moe-cache-cpu-share" in m.verified_flags
    assert "-ngl" in m.verified_flags or "--gpu-layers" in m.verified_flags
    assert m.verified_flags_verified_at is not None


@pytest.mark.skipif(not os.path.exists(EXE), reason="llama-server not downloaded")
def test_argv_uses_verified_flags_only():
    from services.backends.llamacpp import LlamaCppAdapter
    from services.backends.base import RuntimeConfig
    a = LlamaCppAdapter(EXE)
    asyncio.get_event_loop().run_until_complete(a.probe())
    a._port = 1234
    cfg = RuntimeConfig(model_path="x.gguf", context_tokens=4096, cpu_moe=True,
                        moe_cache_mib=512, moe_cache_cpu_share=0.5)
    argv = a.build_launch_argv(cfg)
    assert "--cpu-moe" in argv
    assert "--moe-cache-mib" in argv and "512" in argv
    assert "--port" in argv and "1234" in argv
    cfg.moe_cache_cpu_share = 0.0
    explicit = a.build_launch_argv(cfg)
    assert float(explicit[explicit.index("--moe-cache-cpu-share") + 1]) == 0
    cfg.moe_cache_cpu_share = None
    assert "--moe-cache-cpu-share" not in a.build_launch_argv(cfg)
    # no shell interpolation: everything is one list, no '&&' or ';'
    assert not any(c in " ".join(argv) for c in ("&&", ";", "|"))


@pytest.mark.skipif(not os.path.exists(EXE), reason="llama-server not downloaded")
def test_validate_config_rejects_missing_model():
    from services.backends.llamacpp import LlamaCppAdapter
    from services.backends.base import RuntimeConfig
    a = LlamaCppAdapter(EXE)
    asyncio.get_event_loop().run_until_complete(a.probe())
    ok, problems = asyncio.get_event_loop().run_until_complete(
        a.validate_config(RuntimeConfig(model_path="does-not-exist.gguf")))
    assert not ok
    assert any("missing" in p for p in problems)


@pytest.mark.skipif(not os.path.exists(EXE), reason="llama-server not downloaded")
def test_moe_cache_requires_cpu_experts():
    from services.backends.llamacpp import LlamaCppAdapter
    from services.backends.base import RuntimeConfig
    a = LlamaCppAdapter(EXE)
    asyncio.get_event_loop().run_until_complete(a.probe())
    ok, problems = asyncio.get_event_loop().run_until_complete(
        a.validate_config(RuntimeConfig(model_path="x.gguf", moe_cache_mib=512)))
    assert not ok  # cache without cpu-resident experts is invalid


@pytest.mark.skipif(not os.path.exists(EXE), reason="llama-server not downloaded")
def test_inspect_rejects_corrupt_file(tmp_path):
    from services.backends.llamacpp import LlamaCppAdapter
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"JUNKJUNKJUNK")
    a = LlamaCppAdapter(EXE)
    res = asyncio.get_event_loop().run_until_complete(a.inspect_model(str(bad)))
    assert not res.supported
    assert res.status.value == "INCOMPATIBLE"
    assert "GGUF parse failed" in res.reason
