"""Phase 8 tests: ninfer adapter (fail-closed), registry verification, competition gates."""
import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from services.backends.ninfer import NInferAdapter, KV_DTYPE_MAP
from services.backends.base import CompatStatus, RuntimeConfig
from services.backends.registry import ReleaseInstaller, BACKEND_CATALOG


def test_ninfer_rejects_gguf_with_precise_reason(tmp_path):
    sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..")))
    from test_gguf import _make_minimal_gguf
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    gguf = _make_minimal_gguf(tmp_path / "model.gguf", {"general.architecture": "qwen3"})
    res = asyncio.get_event_loop().run_until_complete(a.inspect_model(str(gguf)))
    assert res.supported is False
    assert res.status == CompatStatus.INCOMPATIBLE
    assert ".ninfer" in res.reason and "conversion" in res.reason


def test_ninfer_accepts_ninfer_artifact_as_supported_untested():
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    res = asyncio.get_event_loop().run_until_complete(
        a.inspect_model("models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer"))
    assert res.supported is True
    assert res.status in (CompatStatus.SUPPORTED_UNTESTED, CompatStatus.VERIFIED_LOCALLY)


def test_ninfer_validate_requires_ninfer_extension(tmp_path):
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    a._verified_flags = {"--expert-residency", "--max-context"}  # simulate verified probe
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    ok, problems = asyncio.get_event_loop().run_until_complete(
        a.validate_config(RuntimeConfig(model_path=str(gguf))))
    assert not ok
    assert any(".ninfer" in p for p in problems)


def test_ninfer_argv_host_residency_and_kv_dtype():
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    a._verified_flags = {"--expert-residency", "--max-context", "--expert-cache-mib",
                         "--expert-dma-share", "--kv-dtype", "--expert-cpu-threads",
                         "--max-concurrency", "--port"}
    a._port = 9111
    cfg = RuntimeConfig(model_path="models/x.ninfer", context_tokens=32768,
                        cpu_moe=True, moe_cache_mib=1024, moe_cache_cpu_share=0.5,
                        kv_k="q8_0", threads=4, parallel_slots=2)
    argv = a.build_launch_argv(cfg)
    assert argv[1].endswith(".ninfer")  # positional-first contract
    assert "--expert-residency" in argv and "host" in argv
    assert "--expert-cache-mib" in argv and "1024" in argv
    assert "--expert-dma-share" in argv and "0.5" in argv
    assert "--kv-dtype" in argv and KV_DTYPE_MAP["q8_0"] in argv  # int8
    assert "--max-context" in argv and "32768" in argv
    assert "--max-concurrency" in argv and "2" in argv


def test_ninfer_kv_dtype_map_for_inkling_docs():
    # docs: mxfp8 exists for Inkling; our conservative map uses int8 for q8_0
    assert KV_DTYPE_MAP["q8_0"] == "int8"
    assert KV_DTYPE_MAP["auto"] == "bf16"  # ninfer default


def test_registry_catalog_has_evidence_for_maya():
    maya = BACKEND_CATALOG["maya"]
    assert "no assets" in maya["note"] or "source-only" in maya["note"]


def test_installer_sha_verification_rejects(tmp_path, monkeypatch):
    """download_verified must refuse content whose hash mismatches the manifest."""
    class FakeResp:
        def raise_for_status(self): pass
        async def aiter_bytes(self, n):
            yield b"hello-world"
        headers = {"content-length": "11"}

    class FakeStreamCtx:
        async def __aenter__(self): return FakeResp()
        async def __aexit__(self, *a): return False

    class FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        def stream(self, *a, **k): return FakeStreamCtx()

    import services.backends.registry as reg
    monkeypatch.setattr(reg.httpx, "AsyncClient", FakeClient)
    inst = ReleaseInstaller()
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        asyncio.get_event_loop().run_until_complete(
            inst.download_verified("http://example.invalid/x.bin", tmp_path / "x.bin",
                                   sha256="0" * 64))


def test_installer_extraction_requires_7zr(tmp_path, monkeypatch):
    import services.backends.registry as reg
    monkeypatch.setattr(reg, "SEVENZR", tmp_path / "missing-7zr.exe")
    inst = ReleaseInstaller()
    with pytest.raises(RuntimeError, match="7zr"):
        inst.extract_multivolume(tmp_path, "a.7z.001", tmp_path / "out")
