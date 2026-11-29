"""What a model *is*, from its own metadata: architecture, type, parameter counts.

Nothing here is inferred from a repository or file name. Every field is either
read from the header or ``None``.
"""
from __future__ import annotations

import math
from typing import Any

from .gguf import EXPERT_TENSOR_MARKERS, GgufModel, architecture_summary

LOOPED_ARCH_SUFFIX = "_loop"
DENSE, MOE, LOOPED_DENSE, LOOPED_MOE = "dense", "moe", "looped-dense", "looped-moe"


def tensor_params(t) -> int:
    n = 1
    for d in t.dims:
        n *= int(d)
    return n


def parameter_counts(gg: GgufModel) -> dict[str, Any]:
    """Total, expert and non-expert parameters.

    The declared ``general.parameter_count`` is authoritative for the total; the
    split between routed experts and everything else comes from the tensor
    directory (exact element counts, independent of quantization). When a file
    declares no parameter count the tensor directory alone is used.
    """
    declared = gg.kv.get("general.parameter_count")
    expert = sum(tensor_params(t) for t in gg.tensors.values()
                 if EXPERT_TENSOR_MARKERS.intersection(t.name.split(".")))
    other = sum(tensor_params(t) for t in gg.tensors.values()
                if not EXPERT_TENSOR_MARKERS.intersection(t.name.split(".")))
    from_tensors = expert + other
    source = "CALCULATED(tensor shapes)"
    total = from_tensors
    if isinstance(declared, int) and declared > 0 and from_tensors > 0:
        # Declared counts usually exclude nothing and tensor counts can differ slightly
        # (tied embeddings, padded vocab); scale the split to the declared total.
        scale = declared / from_tensors
        expert, other, total, source = expert * scale, other * scale, float(declared), "DECLARED(general.parameter_count)"
    return {"total": int(round(total)), "expert": int(round(expert)), "non_expert": int(round(other)),
            "source": source}


def attention_kind(summary: dict[str, Any]) -> str | None:
    if summary.get("head_count") is None:
        return None
    kv = summary.get("head_count_kv")
    heads = summary.get("head_count")
    gqa = isinstance(kv, list) or (kv is not None and heads is not None and kv != heads)
    window = summary.get("sliding_window")
    if window and summary.get("swa_layers") is not None:
        kind = "sliding-window + global"
    elif window:
        kind = "sliding-window"
    else:
        kind = "global"
    return kind + (" (GQA)" if gqa else "")


def bits_per_weight(gg: GgufModel) -> float | None:
    """Stored bits per weight, from stored tensor bytes and element counts."""
    params = sum(tensor_params(t) for t in gg.tensors.values())
    stored = sum(t.stored_bytes for t in gg.tensors.values())
    return round(8.0 * stored / params, 2) if params and stored else None


def classify_gguf(gg: GgufModel) -> dict[str, Any]:
    summary = architecture_summary(gg.kv)
    arch = summary["arch"]
    counts = parameter_counts(gg)
    looped = bool(summary.get("layer_loop_count")) or arch.endswith(LOOPED_ARCH_SUFFIX) or "loop.start" in " ".join(gg.kv)
    moe = summary["expert_count"] is not None
    slots = summary["block_count"]
    if looped and slots:
        try:
            from ..performance.memory_plan import inkling_slots
            slots = len(inkling_slots(gg))
        except (KeyError, ValueError):
            slots = None
    used, total_e = summary["expert_used_count"], summary["expert_count"]
    active = counts["total"]
    if moe and used and total_e:
        active = counts["non_expert"] + counts["expert"] * used / total_e
    return {
        "arch": arch,
        "model_type": (LOOPED_MOE if moe else LOOPED_DENSE) if looped else (MOE if moe else DENSE),
        "is_moe": moe,
        "looped": looped,
        "n_params_total": counts["total"],
        "n_params_active": int(round(active)),
        "n_params_expert": counts["expert"],
        "n_params_non_expert": counts["non_expert"],
        "params_source": counts["source"],
        "n_layers_physical": summary["block_count"],
        "n_execution_slots": slots,
        "layer_loop_count": summary.get("layer_loop_count"),
        "n_experts": summary["expert_count"],
        "n_experts_active": used,
        "n_shared_experts": summary.get("shared_expert_count"),
        "attention": attention_kind(summary),
        "head_count": summary["head_count"],
        "head_count_kv": summary["head_count_kv"],
        "key_length": summary["key_length"],
        "value_length": summary["value_length"],
        "hidden_size": summary["embedding_length"],
        "ffn_size": summary["feed_forward_length"],
        "expert_ffn_size": summary.get("expert_feed_forward_length"),
        "context_length_train": summary["context_length_train"],
        "sliding_window": summary["sliding_window"],
        "rope_dimensions": summary.get("rope_dimensions"),
        "vocab_size": summary.get("vocab_size"),
        "has_vision": summary.get("has_vision"),
        "general_name": summary.get("general_name"),
        "quant": gg.kv.get("general.file_type"),
        "bits_per_weight": bits_per_weight(gg),
        "n_tensors": len(gg.tensors),
        "tensor_bytes": sum(t.stored_bytes for t in gg.tensors.values()),
        "file_type_name": gg.kv.get("general.file_type"),
        "vocab_is_meta": True,
    }


def human_params(n: float | None) -> str | None:
    if not n:
        return None
    if n >= 1e9:
        v = n / 1e9
        return f"{v:.1f}B" if v < 10 else f"{v:.0f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    return str(int(n))


def size_class(n_params: float | None) -> str | None:
    """Coarse label used only to group calibration evidence (never to decide fit)."""
    if not n_params:
        return None
    for limit, label in ((0.5e9, "<0.5B"), (1.5e9, "1B"), (3.5e9, "3B"), (9e9, "7-8B"), (20e9, "14B"),
                         (40e9, "30B"), (90e9, "70B"), (1e12, ">100B")):
        if n_params < limit:
            return label
    return ">1T"


def similar_size(a: float | None, b: float | None, factor: float = 2.5) -> bool:
    """Whether two parameter counts are within ``factor`` of each other."""
    if not a or not b:
        return False
    return max(a, b) / min(a, b) <= factor


def log_params(n: float | None) -> float | None:
    return math.log(n) if n else None
