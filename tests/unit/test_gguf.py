"""Unit tests: GGUF metadata parsing (real file when present, synthetic always)."""
import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from services.models.gguf import (
    GgufError, read_metadata, arch_of, architecture_summary, expert_memory_split,
    T_STRING, T_U32, T_F32, T_ARRAY,
)


def _make_minimal_gguf(path, kv_pairs: dict, n_tensors: int = 0, tensors=None, alignment: int = 32):
    """Synthetic GGUF v3 file for parser tests.

    ``tensors`` is a list of ``(name, dims, type_id, payload_bytes)``; each payload is
    padded to the tensor alignment exactly as a real writer would lay it out.
    """
    entries = list(tensors or [])
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<I", 3)
    buf += struct.pack("<Q", len(entries) if entries else n_tensors)
    buf += struct.pack("<Q", len(kv_pairs))
    for k, v in kv_pairs.items():
        kb = k.encode()
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode()
            buf += struct.pack("<I", T_STRING) + struct.pack("<Q", len(vb)) + vb
        elif isinstance(v, bool):
            buf += struct.pack("<I", 7) + struct.pack("<B", 1 if v else 0)
        elif isinstance(v, int):
            buf += struct.pack("<I", T_U32) + struct.pack("<I", v)
        elif isinstance(v, float):
            buf += struct.pack("<I", T_F32) + struct.pack("<f", v)
        elif isinstance(v, list):
            buf += struct.pack("<I", T_ARRAY) + struct.pack("<I", T_U32) + struct.pack("<Q", len(v))
            for x in v:
                buf += struct.pack("<I", x)
    if entries:
        padded = [(n, d, t, b + (-b % alignment)) for n, d, t, b in entries]
        offset = 0
        for name, dims, type_id, _ in padded:
            nb = name.encode()
            buf += struct.pack("<Q", len(nb)) + nb
            buf += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", dim) for dim in dims)
            buf += struct.pack("<I", type_id) + struct.pack("<Q", offset)
            offset += next(p[3] for p in padded if p[0] == name)
        buf += bytes(-len(buf) % alignment)
        for *_, payload in padded:
            buf += bytes(payload)
    with open(path, "wb") as f:
        f.write(bytes(buf))
    return path


def test_rejects_non_gguf(tmp_path):
    p = tmp_path / "bad.gguf"
    p.write_bytes(b"NOPE" + b"\x00" * 64)
    with pytest.raises(GgufError):
        read_metadata(p)


def test_rejects_unknown_version(tmp_path):
    p = tmp_path / "v99.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<I", 99))
    with pytest.raises(GgufError):
        read_metadata(p)


def test_parses_synthetic_kv(tmp_path):
    p = _make_minimal_gguf(tmp_path / "m.gguf", {
        "general.architecture": "qwen3",
        "qwen3.block_count": 28,
        "general.name": "test",
    })
    gg = read_metadata(p)
    assert gg.version == 3
    assert arch_of(gg.kv) == "qwen3"
    s = architecture_summary(gg.kv)
    assert s["block_count"] == 28
    assert s["arch"] == "qwen3"


def test_missing_file_raises(tmp_path):
    with pytest.raises(GgufError):
        read_metadata(tmp_path / "nope.gguf")


@pytest.mark.skipif(
    not os.path.exists("models/Qwen3-0.6B-Q8_0.gguf"),
    reason="real model not downloaded",
)
def test_real_qwen3_metadata():
    gg = read_metadata("models/Qwen3-0.6B-Q8_0.gguf")
    s = architecture_summary(gg.kv)
    assert s["arch"] == "qwen3"
    assert s["block_count"] == 28
    assert s["context_length_train"] == 40960
    assert gg.tensor_count == 310
    split = expert_memory_split(gg)
    assert split["expert_bytes_est"] == 0.0
    assert 500 < split["total_bytes_est"] / 1048576 < 700  # ~570 MiB non-expert est


@pytest.mark.skipif(
    not os.path.exists("models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf"),
    reason="Inkling model not downloaded",
)
def test_real_inkling_moe_metadata():
    gg = read_metadata("models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf")
    s = architecture_summary(gg.kv)
    assert s["arch"] == "inkling2_loop"
    assert s["expert_count"] == 128
    assert s["expert_used_count"] == 8
    assert s["context_length_train"] == 1048576
    split = expert_memory_split(gg)
    assert split["expert_share"] is not None and 0.85 < split["expert_share"] < 0.95
