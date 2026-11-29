"""Minimal, dependency-free GGUF metadata reader.

Reads only header + KV metadata + tensor-info skeleton (never tensor data),
so it works on arbitrarily large files and multi-part shards. Format per
https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp (GGUF v2/v3).

We deliberately do not depend on the `gguf` PyPI package: the reader below is
stable against the file format itself and keeps the control plane's dependency
surface small and auditable.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# enum gguf_type
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STRING, T_ARRAY, T_U64, T_I64, T_F64 = range(13)

_FIXED_FMT = {
    T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h",
    T_U32: "<I", T_I32: "<i", T_F32: "<f", T_BOOL: "<B",
    T_U64: "<Q", T_I64: "<q", T_F64: "<d",
}
_FIXED_SIZE = {t: struct.calcsize(f) for t, f in _FIXED_FMT.items()}


class GgufError(ValueError):
    pass


@dataclass
class TensorInfo:
    name: str
    n_dims: int
    dims: list[int]
    type: int          # ggml type id (enum ggml_type); raw id, names resolved by name table
    offset: int        # offset within tensor data blob of its shard
    stored_bytes: int = 0  # includes on-disk alignment padding


@dataclass
class GgufModel:
    path: Path
    version: int
    tensor_count: int
    kv: dict[str, Any] = field(default_factory=dict)
    tensors: dict[str, TensorInfo] = field(default_factory=dict)
    bytes_read: int = 0
    shards: list[Path] = field(default_factory=list)   # every shard read (one entry for a single file)
    shard_count_declared: int | None = None            # from split.count metadata when present


def _tensor_type_name(tid: int) -> str:
    # Subset of enum ggml_type sufficient for quant recognition (stable since 2023).
    names = {
        0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
        9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
        15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
        20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I32",
        26: "I64", 27: "F64", 28: "IQ3_XXS*", 30: "BF16",
        36: "MXFP4",  # added 2025; tolerant: unknown ids fall through to numeric
    }
    return names.get(tid, f"type_{tid}")


class _Reader:
    def __init__(self, fh, limit_bytes: int | None = None):
        self.fh = fh
        self.read = 0
        self.limit = limit_bytes

    def _check(self, n: int) -> None:
        if self.limit is not None and self.read + n > self.limit:
            raise GgufError("metadata exceeds trust limit (corrupt or hostile file?)")

    def fixed(self, t: int):
        fmt = _FIXED_FMT[t]
        n = _FIXED_SIZE[t]
        self._check(n)
        b = self.fh.read(n)
        if len(b) != n:
            raise GgufError("unexpected EOF in fixed field")
        self.read += n
        return struct.unpack(fmt, b)[0]

    def string(self) -> str:
        n = self.fixed(T_U64)
        if n > 8 * 1024 * 1024:
            raise GgufError(f"unreasonable string length {n}")
        self._check(n)
        b = self.fh.read(n)
        if len(b) != n:
            raise GgufError("unexpected EOF in string")
        self.read += n
        return b.decode("utf-8", errors="replace")

    def value(self, t: int):
        if t == T_STRING:
            return self.string()
        if t == T_ARRAY:
            et = self.fixed(T_U32)
            n = self.fixed(T_U64)
            if n > 10_000_000:
                raise GgufError(f"unreasonable array length {n}")
            return [self.value(et) for _ in range(n)]
        if t in _FIXED_FMT:
            return self.fixed(t)
        raise GgufError(f"unknown kv type {t}")


def read_metadata(path: str | Path, max_meta_bytes: int = 64 * 1024 * 1024) -> GgufModel:
    """Parse header + KV metadata + tensor info. Raises GgufError on malformed files."""
    p = Path(path)
    if not p.is_file():
        raise GgufError(f"file not found: {p}")
    with p.open("rb") as fh:
        model = parse_header(fh, p.stat().st_size, max_meta_bytes, path=p)
    return model


def parse_header(fh, size: int, max_meta_bytes: int = 64 * 1024 * 1024,
                 path: Path | None = None) -> GgufModel:
    """Parse header + KV metadata + tensor info from any binary stream of ``size`` bytes.

    ``fh`` only needs ``read(n)``: a local file, or a bounded remote reader that
    serves the same bytes with HTTP range requests. It is not closed here.
    Tensor spans are derived from the declared offsets and the file's total
    size, so no tensor data is read.
    """
    r = _Reader(fh, limit_bytes=max_meta_bytes)
    magic = fh.read(4)
    if magic != GGUF_MAGIC:
        raise GgufError("not a GGUF file (bad magic)")
    r.read = 4
    version = r.fixed(T_U32)
    if version not in SUPPORTED_VERSIONS:
        raise GgufError(f"unsupported GGUF version {version}")
    tensor_count = r.fixed(T_U64)
    kv_count = r.fixed(T_U64)
    kv: dict[str, Any] = {}
    for _ in range(kv_count):
        key = r.string()
        t = r.fixed(T_U32)
        kv[key] = r.value(t)
    tensors: dict[str, TensorInfo] = {}
    for _ in range(tensor_count):
        name = r.string()
        n_dims = r.fixed(T_U32)
        dims = [r.fixed(T_U64) for _ in range(n_dims)]
        ttype = r.fixed(T_U32)
        offset = r.fixed(T_U64)
        tensors[name] = TensorInfo(name=name, n_dims=n_dims, dims=dims, type=ttype, offset=offset)
    alignment = kv.get("general.alignment", 32)
    if type(alignment) is not int or alignment < 1 or alignment & (alignment - 1):
        raise GgufError("invalid tensor alignment")
    data_start = (r.read + alignment - 1) // alignment * alignment
    end = size - data_start
    if len(tensors) != tensor_count:
        raise GgufError("duplicate tensor name")
    for tensor in sorted(tensors.values(), key=lambda t: t.offset, reverse=True):
        if tensor.offset >= end or tensor.offset % alignment:
            raise GgufError("invalid tensor data offset")
        tensor.stored_bytes = end - tensor.offset
        end = tensor.offset
    model = GgufModel(path or Path(""), version, tensor_count, kv, tensors, r.read)
    model.shards = [path or Path("")]
    declared = kv.get("split.count")
    model.shard_count_declared = int(declared) if isinstance(declared, int) else None
    return model


SHARD_NAME = re.compile(r"^(?P<base>.+?)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


def shard_group(path: str | Path) -> list[Path]:
    """All existing shards of a split GGUF, in order; ``[path]`` when it is not split."""
    p = Path(path)
    m = SHARD_NAME.match(p.name)
    if not m:
        return [p]
    shards = [s for s in sorted(p.parent.glob(f"{m['base']}-?????-of-{m['total']}.gguf"))
              if SHARD_NAME.match(s.name)]
    return shards or [p]


def merge_shards(parts: list[GgufModel]) -> GgufModel:
    """One model from the headers of several shards: metadata from the first,
    tensor directories merged (offsets and stored spans stay per shard, which
    is all the planner needs)."""
    first = parts[0]
    tensors = dict(first.tensors)
    for part in parts[1:]:
        for name, tensor in part.tensors.items():
            if name in tensors:
                raise GgufError(f"duplicate tensor {name} across shards")
            tensors[name] = tensor
    first.tensors = tensors
    first.tensor_count = len(tensors)
    first.shards = [part.path for part in parts]
    return first


def read_metadata_shards(path: str | Path, max_meta_bytes: int = 64 * 1024 * 1024) -> GgufModel:
    """Metadata for a single GGUF or for every shard of a split model.

    Each shard carries its own tensor directory, so reading only the first
    shard would under-count a split model's weights. Metadata comes from the
    first shard; tensors are merged (offsets and stored spans are per shard,
    which is all the planner needs).
    """
    shards = shard_group(path)
    if len(shards) == 1:
        return read_metadata(shards[0], max_meta_bytes)
    return merge_shards([read_metadata(s, max_meta_bytes) for s in shards])


# ---------------------------------------------------------------------------
# Domain views over raw metadata
# ---------------------------------------------------------------------------

def arch_of(kv: dict[str, Any]) -> str:
    return str(kv.get("general.architecture", "unknown"))


def _num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# A layer count beyond this is not a model but a corrupt or hostile header: consumers
# treat it as missing metadata (UNKNOWN) instead of expanding it.
MAX_MODEL_BLOCKS = 4096


def architecture_summary(kv: dict[str, Any]) -> dict[str, Any]:
    """Structured architectural facts used by the memory planner and compat matrix.

    All values are taken from the file's own metadata; missing -> None, never guessed.
    A block count outside 1..MAX_MODEL_BLOCKS is reported as missing: expanding it would
    allocate unbounded geometry, and every downstream verdict then reads UNKNOWN.
    """
    arch = arch_of(kv)
    blocks = int(_num(kv.get(f"{arch}.block_count")) or 0)
    if not 1 <= blocks <= MAX_MODEL_BLOCKS:
        blocks = 0
    out = {
        "arch": arch,
        "general_name": kv.get("general.name"),
        "general_size_label": kv.get("general.size_label"),
        "quant": kv.get("general.file_type"),
        "block_count": blocks or None,
        # MoE facts (present only for MoE models)
        "expert_count": _num(kv.get(f"{arch}.expert_count")),
        "expert_used_count": _num(kv.get(f"{arch}.expert_used_count")),
        "shared_expert_count": _num(kv.get(f"{arch}.experts_shared_count")),
        # Attention facts
        "head_count": _num(kv.get(f"{arch}.attention.head_count")),
        "head_count_kv": kv.get(f"{arch}.attention.head_count_kv"),  # scalar or per-layer array (GQA)
        "key_length": _num(kv.get(f"{arch}.attention.key_length")),
        "value_length": _num(kv.get(f"{arch}.attention.value_length")),
        "sliding_window": _num(kv.get(f"{arch}.attention.sliding_window")),
        "swa_layers": kv.get(f"{arch}.attention.swa_layer_count"),
        # Sizes
        "embedding_length": _num(kv.get(f"{arch}.embedding_length")),
        "feed_forward_length": _num(kv.get(f"{arch}.feed_forward_length")),
        "expert_feed_forward_length": _num(kv.get(f"{arch}.expert_feed_forward_length")),
        "context_length_train": _num(kv.get(f"{arch}.context_length")),
        # Looped-transformer support (e.g. Inkling-style looped blocks)
        "layer_loop_count": _num(kv.get(f"{arch}.layer_loop_count")),
        # Vocabulary (drives the logits buffer and context arithmetic)
        "vocab_size": (int(kv[f"{arch}.vocab_size"]) if isinstance(kv.get(f"{arch}.vocab_size"), int)
                       else len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) and kv["tokenizer.ggml.tokens"] else None),
        # Vision / multimodal
        "has_vision": any(k.startswith("clip.") or k.startswith(f"{arch}.vision") for k in kv) or "clip.has_vision_encoder" in kv,
        # RoPE
        "rope_dimensions": _num(kv.get(f"{arch}.rope.dimension_count")),
    }
    return out


EXPERT_TENSOR_MARKERS = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps"}

# Architectures that are accessories rather than language models. A CLIP file is a
# vision projector: llama.cpp loads it *next to* a model (--mmproj) for image input.
# It has no decoder blocks and cannot hold a conversation.
PROJECTOR_ARCHITECTURES = {"clip"}


def artifact_role(arch: str | None, file_name: str) -> str:
    """``'mmproj'`` for a vision projector, ``'model'`` for anything meant to be run.

    Publishers name these files ``mmproj-*.gguf``; when the header is unreadable the
    name alone decides, and when it is readable the declared architecture does.
    """
    if str(arch or "").lower() in PROJECTOR_ARCHITECTURES or Path(file_name).name.lower().startswith("mmproj"):
        return "mmproj"
    return "model"


def _parts(t: TensorInfo) -> list[str]:
    """A tensor name's components, computed once: the planner walks every tensor many times."""
    parts = t.__dict__.get("_parts")
    if parts is None:
        parts = t._parts = t.name.split(".")
    return parts


def expert_memory_split(gguf: GgufModel) -> dict[str, Any]:
    """Partition the stored tensor spans of this shard, including padding.

    Computed once per model object: a candidate search asks for it with every placement.
    """
    cached = gguf.__dict__.get("_expert_split")
    if cached is not None and cached["n_tensors"] == len(gguf.tensors):
        return cached
    expert_bytes = 0
    other_bytes = 0
    per_layer_experts: dict[int, int] = {}
    for t in gguf.tensors.values():
        b = t.stored_bytes
        if EXPERT_TENSOR_MARKERS.intersection(_parts(t)):
            expert_bytes += b
            try:
                blk = int(_parts(t)[1])
                per_layer_experts[blk] = per_layer_experts.get(blk, 0) + b
            except (IndexError, ValueError):
                pass
        else:
            other_bytes += b
    total = expert_bytes + other_bytes
    out = {
        "expert_bytes_est": expert_bytes,
        "non_expert_bytes_est": other_bytes,
        "total_bytes_est": total,
        "expert_share": (expert_bytes / total) if total else None,
        "per_layer_expert_bytes_est": per_layer_experts,
        "n_tensors": len(gguf.tensors),
    }
    gguf._expert_split = out
    return out


def find_shards(directory: Path, base_name: str) -> list[Path]:
    """Find GGUF shard files for a split model (e.g. model-00001-of-00003.gguf)."""
    shards = sorted(directory.glob(f"{base_name}-*-of-*.gguf"))
    if shards:
        pat = re.compile(r"-(\d+)-of-(\d+)\.gguf$")
        good = [s for s in shards if pat.search(s.name)]
        return good
    single = directory / f"{base_name}.gguf"
    return [single] if single.is_file() else []
