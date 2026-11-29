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
    res = asyncio.run(a.inspect_model(str(gguf)))
    assert res.supported is False
    assert res.status == CompatStatus.INCOMPATIBLE
    assert ".ninfer" in res.reason and "conversion" in res.reason


def _make_minimal_ninfer(path: Path, experts: bool = True) -> Path:
    """A structurally valid .ninfer v3 file: header, digest, JSON manifest, tiny payload."""
    import json
    import struct
    objects = [
        {"id": "weight/000001", "kind": "tensor", "offset": 0, "bytes": 4096, "format": "iq4_xs",
         "layout": "row", "shape": [16, 64]},
        {"id": "weight/000002", "kind": "tensor", "offset": 4096, "bytes": 1024, "format": "f32",
         "layout": "row", "shape": [64]},
        {"id": "resource/text/tokenizer.json", "kind": "resource", "offset": 5120, "bytes": 32,
         "encoding": "raw_bytes_v1"},
    ]
    bindings = {"text/layers/0/attention/query": {"object": "weight/000002"},
                "text/tokenizer": {"object": "resource/text/tokenizer.json"}}
    if experts:
        bindings["text/layers/0/moe/down"] = {"object": "weight/000001"}
    manifest = {
        "components": {"text": {"config": {"model_type": "fixture2", "num_hidden_layers": 1,
                                           "n_routed_experts": 4, "num_experts_per_tok": 2,
                                           "max_position_embeddings": 4096}}},
        "objects": objects, "bindings": bindings, "metadata": {"name": "Fixture-2-UD-IQ4_XS"},
        "provenance": {"converter": "ninfer-v3", "recipe": "inkling2_gguf"},
        "files": [{"path": None, "payload_bytes": 5152}],
    }
    blob = json.dumps(manifest).encode("utf8")
    path.write_bytes(struct.pack("<7sBQ16s", b"NINFER\x00", 3, len(blob), bytes(range(16))) + blob + bytes(5152))
    return path


def test_ninfer_inspection_is_structural_not_extension_based(tmp_path):
    """A .ninfer file is accepted because its manifest parses — never because of its suffix."""
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    good = _make_minimal_ninfer(tmp_path / "model.ninfer")
    res = asyncio.run(a.inspect_model(str(good)))
    assert res.supported is True
    assert res.status is CompatStatus.SUPPORTED_UNTESTED   # structure valid, runtime unverified
    assert res.arch == "fixture2" and res.extra["manifest"]["is_moe"] is True
    assert res.extra["manifest"]["bytes"]["experts"] == 4096
    bad = tmp_path / "corrupt.ninfer"
    bad.write_bytes(b"NOTNFER" + bytes(64))
    res = asyncio.run(a.inspect_model(str(bad)))
    assert res.supported is False and res.status == CompatStatus.INCOMPATIBLE
    assert "structural inspection" in res.reason
    res = asyncio.run(
        a.inspect_model(str(tmp_path / "missing.ninfer")))
    assert res.supported is False and res.status == CompatStatus.INCOMPATIBLE


def test_ninfer_verifies_published_artifact_when_present():
    """Read-only structural check of the real published Inkling artifact on this machine."""
    import glob
    paths = glob.glob("models/*/*.ninfer")
    if not paths:
        pytest.skip("no published .ninfer artifact on this machine")
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    res = asyncio.run(a.inspect_model(paths[0]))
    assert res.supported is True and res.status in (CompatStatus.SUPPORTED_UNTESTED, CompatStatus.VERIFIED_LOCALLY)
    m = res.extra["manifest"]
    assert m["layer_count"] == 24 and m["n_routed_experts"] == 128
    assert 12000 < m["bytes"]["experts"] / 1048576 < 15000   # measured from the manifest, not a 70% guess


def test_ninfer_validate_requires_ninfer_extension(tmp_path):
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    a._verified_flags = {"--expert-residency", "--max-context"}  # simulate verified probe
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    ok, problems = asyncio.run(
        a.validate_config(RuntimeConfig(model_path=str(gguf))))
    assert not ok
    assert any(".ninfer" in p for p in problems)


def test_ninfer_argv_host_residency_and_kv_dtype():
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    a._verified_flags = {"--expert-residency", "--max-context", "--expert-cache-mib",
                         "--expert-dma-share", "--kv-dtype", "--expert-cpu-threads",
                         "--max-concurrency", "--port", "--expert-host-mib", "--host-kv-mib"}
    a._port = 9111
    cfg = RuntimeConfig(model_path="models/x.ninfer", context_tokens=32768,
                        cpu_moe=True, moe_cache_mib=1024, expert_dma_share=0.75,
                        kv_k="q8_0", threads=4, parallel_slots=2,
                        expert_host_mib=6144, host_kv_mib=1024)
    argv = a.build_launch_argv(cfg)
    assert argv[1].endswith(".ninfer")  # positional-first contract
    assert "--expert-residency" in argv and "host" in argv
    assert "--expert-cache-mib" in argv and "1024" in argv
    assert "--expert-dma-share" in argv and "0.75" in argv
    assert "--kv-dtype" in argv and KV_DTYPE_MAP["q8_0"] in argv  # int8
    assert "--max-context" in argv and "32768" in argv
    assert "--max-concurrency" in argv and "2" in argv
    assert "--expert-host-mib" in argv and "6144" in argv
    assert "--host-kv-mib" in argv and "1024" in argv


def test_ninfer_dma_share_is_gpu_share_not_llama_cpu_share():
    """docs/cli.md: --expert-dma-share is the GPU's share of cache misses; the CPU does the rest.
    llama.cpp's --moe-cache-cpu-share is the CPU's share. Passing one as the other inverts it."""
    a = NInferAdapter("nonexistent/ninfer-serve.exe")
    a._verified_flags = {"--expert-residency", "--max-context", "--expert-cache-mib", "--expert-dma-share"}
    a._port = 9111
    base = dict(model_path="models/x.ninfer", context_tokens=4096, cpu_moe=True, moe_cache_mib=512)
    legacy = a.build_launch_argv(RuntimeConfig(moe_cache_cpu_share=0.25, **base))   # 25% CPU
    assert legacy[legacy.index("--expert-dma-share") + 1] == "0.75"                  # 75% GPU
    explicit = a.build_launch_argv(RuntimeConfig(expert_dma_share=0.2, moe_cache_cpu_share=0.25, **base))
    assert explicit[explicit.index("--expert-dma-share") + 1] == "0.2"               # explicit field wins
    assert "--expert-dma-share" not in a.build_launch_argv(RuntimeConfig(**base))    # backend default (auto)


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
        asyncio.run(
            inst.download_verified("http://example.invalid/x.bin", tmp_path / "x.bin",
                                   sha256="0" * 64))


def test_installer_extraction_requires_7zr(tmp_path, monkeypatch):
    import services.backends.registry as reg
    monkeypatch.setattr(reg, "SEVENZR", tmp_path / "missing-7zr.exe")
    inst = ReleaseInstaller()
    with pytest.raises(RuntimeError, match="7zr"):
        inst.extract_multivolume(tmp_path, "a.7z.001", tmp_path / "out")
