"""Synthetic GGUF fixtures for tests (TEST-ONLY; no real model data).

The builder writes a valid GGUF v3 header + tensor directory; tensor payloads are
never written. Parsing through ``parse_header`` with a declared total size yields
the same metadata the planner would get from a real multi-gigabyte file, so
memory planning can be tested without any real weights.

Any performance number derived from these fixtures in tests is synthetic.
"""
from __future__ import annotations

import io
import struct

from services.models.gguf import (T_ARRAY, T_BOOL, T_F32, T_I32, T_STRING, T_U32, T_U64,
                                parse_header)


def _kv_value(buf: bytearray, v) -> None:
    if isinstance(v, tuple) and v[0] == "u64":
        buf += struct.pack("<I", T_U64) + struct.pack("<Q", int(v[1]))
    elif isinstance(v, bool):
        buf += struct.pack("<I", T_BOOL) + struct.pack("<B", 1 if v else 0)
    elif isinstance(v, int) and v < 0:
        buf += struct.pack("<I", T_I32) + struct.pack("<i", v)   # corrupt files do carry negatives
    elif isinstance(v, int):
        buf += struct.pack("<I", T_U32) + struct.pack("<I", v)
    elif isinstance(v, float):
        buf += struct.pack("<I", T_F32) + struct.pack("<f", v)
    elif isinstance(v, str):
        b = v.encode()
        buf += struct.pack("<I", T_STRING) + struct.pack("<Q", len(b)) + b
    elif isinstance(v, list):
        buf += struct.pack("<I", T_ARRAY) + struct.pack("<I", T_U32) + struct.pack("<Q", len(v))
        for x in v:
            buf += struct.pack("<I", int(x))
    else:
        raise TypeError(f"unsupported kv value {v!r}")


def header_bytes(kv: dict, tensors: list[tuple[str, list[int], int, int]], alignment: int = 32) -> bytes:
    """GGUF v3 header for ``tensors`` = [(name, dims, ggml type id, stored bytes)]."""
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv))
    for k, v in kv.items():
        kb = k.encode()
        buf += struct.pack("<Q", len(kb)) + kb
        _kv_value(buf, v)
    offset = 0
    for name, dims, type_id, stored in tensors:
        nb = name.encode()
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", int(d)) for d in dims)
        buf += struct.pack("<I", type_id) + struct.pack("<Q", offset)
        offset += stored + (-stored % alignment)
    buf += bytes(-len(buf) % alignment)
    return bytes(buf)


def model(kv: dict, tensors: list[tuple[str, list[int], int, int]]):
    """A parsed model whose payload is not stored: offsets and spans come from the declared sizes."""
    head = header_bytes(kv, tensors)
    alignment = kv.get("general.alignment", 32)
    total = len(head) + sum(s + (-s % alignment) for *_, s in tensors)
    return parse_header(io.BytesIO(head), total, path=None)


def _mib(n: float) -> int:
    return int(n * 1048576)


def _finalize(kv: dict, tensors: list[tuple[str, list[int], int, int]]):
    """Give every tensor a shape consistent with its byte size (4 bits per weight).

    Shapes are single-dimensional on purpose: only names and byte sizes matter to the
    planner, and this keeps parameter counts, bits per weight and the active/total split
    internally consistent.
    """
    return model(kv, [(name, [stored * 2], type_id, stored) for name, _dims, type_id, stored in tensors])


def dense_model(*, layers: int = 8, hidden: int = 256, ffn: int = 512, kv_heads: int = 2, heads: int = 4,
                head_dim: int = 64, ctx: int = 32768, block_mib: float = 40.0, embd_mib: float = 8.0,
                out_mib: float = 8.0, arch: str = "llama", vocab: int = 32000) -> dict:
    """A dense transformer: ``layers`` equal blocks plus embedding and output tensors.

    Tensor *shapes* are a small toy; tensor *byte sizes* are set to the given MiB so
    that memory planning sees realistic weight sizes. ``general.parameter_count`` is
    derived from the bytes at 4 bits per weight (synthetic).
    """
    tensors = [("token_embd.weight", [vocab, hidden], 2, _mib(embd_mib)),
               ("output_norm.weight", [hidden], 0, hidden * 4),
               ("output.weight", [hidden, vocab], 2, _mib(out_mib))]
    for i in range(layers):
        tensors += [(f"blk.{i}.attn_norm.weight", [hidden], 0, hidden * 4),
                    (f"blk.{i}.attn_q.weight", [hidden, hidden], 2, _mib(block_mib * 0.4)),
                    (f"blk.{i}.attn_k.weight", [hidden, kv_heads * head_dim], 2, _mib(block_mib * 0.1)),
                    (f"blk.{i}.attn_v.weight", [hidden, kv_heads * head_dim], 2, _mib(block_mib * 0.1)),
                    (f"blk.{i}.attn_output.weight", [hidden, hidden], 2, _mib(block_mib * 0.4)),
                    (f"blk.{i}.ffn_norm.weight", [hidden], 0, hidden * 4),
                    (f"blk.{i}.ffn_gate.weight", [hidden, ffn], 2, _mib(block_mib * 1.0)),
                    (f"blk.{i}.ffn_up.weight", [hidden, ffn], 2, _mib(block_mib * 1.0)),
                    (f"blk.{i}.ffn_down.weight", [ffn, hidden], 2, _mib(block_mib * 1.0))]
    total_bytes = sum(s for *_, s in tensors)
    kv = {"general.architecture": arch, "general.name": f"SYNTHETIC dense {layers}x{hidden} (test fixture)",
          "general.parameter_count": ("u64", int(total_bytes * 8 / 4)),
          f"{arch}.block_count": layers, f"{arch}.context_length": ctx, f"{arch}.embedding_length": hidden,
          f"{arch}.feed_forward_length": ffn, f"{arch}.attention.head_count": heads,
          f"{arch}.attention.head_count_kv": kv_heads, f"{arch}.attention.key_length": head_dim,
          f"{arch}.attention.value_length": head_dim, f"{arch}.vocab_size": vocab}
    return _finalize(kv, tensors)


def moe_model(*, layers: int = 6, hidden: int = 256, experts: int = 32, used: int = 4, experts_mib: float = 6000.0,
              shared_mib: float = 900.0, ctx: int = 32768, arch: str = "qwen3moe") -> dict:
    """A mixture-of-experts model: routed experts (one fused tensor per layer) plus shared weights."""
    per_layer_expert = _mib(experts_mib) // layers
    per_layer_shared = (_mib(shared_mib) - _mib(16)) // layers
    tensors = [("token_embd.weight", [32000, hidden], 2, _mib(8)), ("output.weight", [hidden, 32000], 2, _mib(8)),
               ("output_norm.weight", [hidden], 0, hidden * 4)]
    for i in range(layers):
        tensors += [(f"blk.{i}.attn_norm.weight", [hidden], 0, hidden * 4),
                    (f"blk.{i}.attn_q.weight", [hidden, hidden], 2, per_layer_shared // 2),
                    (f"blk.{i}.attn_k.weight", [hidden, 128], 2, per_layer_shared // 8),
                    (f"blk.{i}.attn_v.weight", [hidden, 128], 2, per_layer_shared // 8),
                    (f"blk.{i}.attn_output.weight", [hidden, hidden], 2, per_layer_shared // 4),
                    (f"blk.{i}.ffn_gate_exps.weight", [hidden, 512, experts], 2, per_layer_expert // 2),
                    (f"blk.{i}.ffn_down_exps.weight", [512, hidden, experts], 2, per_layer_expert // 2)]
    total_bytes = sum(s for *_, s in tensors)
    kv = {"general.architecture": arch, "general.name": "SYNTHETIC MoE (test fixture)",
          "general.parameter_count": ("u64", int(total_bytes * 2)), f"{arch}.block_count": layers,
          f"{arch}.context_length": ctx, f"{arch}.embedding_length": hidden,
          f"{arch}.attention.head_count": 4, f"{arch}.attention.head_count_kv": 2,
          f"{arch}.attention.key_length": 64, f"{arch}.attention.value_length": 64,
          f"{arch}.expert_count": experts, f"{arch}.expert_used_count": used, f"{arch}.vocab_size": 32000}
    return _finalize(kv, tensors)


def inkling_like_model(*, layers: int = 24, loop_start: int = 6, loop_end: int = 18, loop_count: int = 3,
                       experts: int = 8, used: int = 2, block_mib: float = 640.0, ctx: int = 131072) -> dict:
    """The shape of the looped Inkling architecture: physical blocks revisited by a loop."""
    tensors = [("token_embd.weight", [32000, 2304], 2, _mib(130)), ("output.weight", [2304, 32000], 2, _mib(130)),
               ("token_embd_norm.weight", [2304], 0, 9216), ("output_norm.weight", [2304], 0, 9216),
               ("output_res_query.weight", [2304, 16], 2, 73728)]
    for i in range(layers):
        big = 2 if i >= 20 else 1
        tensors += [(f"blk.{i}.attn_norm.weight", [2304], 0, 9216),
                    (f"blk.{i}.attn_q.weight", [2304, 3072], 2, _mib(block_mib * 0.045 * big)),
                    (f"blk.{i}.attn_k.weight", [2304, 1024], 2, _mib(block_mib * 0.015 * big)),
                    (f"blk.{i}.attn_v.weight", [2304, 1024], 2, _mib(block_mib * 0.015 * big)),
                    (f"blk.{i}.attn_output.weight", [3072, 2304], 2, _mib(block_mib * 0.06 * big)),
                    (f"blk.{i}.attn_rel_bias.weight", [16, 1024], 0, 65536),
                    (f"blk.{i}.ffn_norm.weight", [2304], 0, 9216),
                    (f"blk.{i}.ffn_gate_up_exps.weight", [2304, 2304, experts], 2, _mib(block_mib * 0.5 * big)),
                    (f"blk.{i}.ffn_down_exps.weight", [1152, 2304, experts], 2, _mib(block_mib * 0.25 * big))]
    kv = {"general.architecture": "inkling2_loop", "general.name": "SYNTHETIC looped MoE (test fixture)",
          "inkling2_loop.block_count": layers, "inkling2_loop.context_length": ctx,
          "inkling2_loop.embedding_length": 2304, "inkling2_loop.attention.head_count": 24,
          "inkling2_loop.attention.head_count_kv": 8, "inkling2_loop.attention.key_length": 128,
          "inkling2_loop.attention.value_length": 128, "inkling2_loop.attention.sliding_window": 1024,
          "inkling2_loop.attention.swa_layer_count": 6, "inkling2_loop.expert_count": experts,
          "inkling2_loop.expert_used_count": used, "inkling2_loop.vocab_size": 201024,
          "inkling2_loop.loop.start": loop_start, "inkling2_loop.loop.end": loop_end,
          "inkling2_loop.loop.count": loop_count}
    return _finalize(kv, tensors)
