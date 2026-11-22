"""Memory planner: exact-from-metadata where possible, labeled heuristics otherwise.

KV math uses the file's own architecture metadata (GQA, per-layer kv heads,
key/value lengths, sliding window) — never the naive n_layers*head_dim*2 formula.
"""
from __future__ import annotations

from typing import Any

from ..models.gguf import GgufModel, architecture_summary, expert_memory_split

KV_BYTES_PER_ELEM = {"auto": 2.0, "f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625, "bf16": 2.0}


def kv_bytes_per_token(gg: GgufModel, kv_k: str = "auto", kv_v: str = "auto") -> dict[str, Any] | None:
    """Bytes/token of full KV from the model's own metadata. None if metadata lacks facts."""
    kv = gg.kv
    arch = kv.get("general.architecture")
    if not arch:
        return None
    n_blocks = kv.get(f"{arch}.block_count")
    head_count_kv = kv.get(f"{arch}.attention.head_count_kv")
    klen = kv.get(f"{arch}.attention.key_length")
    vlen = kv.get(f"{arch}.attention.value_length")
    if n_blocks is None or head_count_kv is None or klen is None or vlen is None:
        return None
    n_blocks = int(n_blocks)

    # per-layer kv heads: scalar or array (GQA per layer)
    if isinstance(head_count_kv, list):
        kv_heads = [int(x) for x in head_count_kv]
    else:
        kv_heads = [int(head_count_kv)] * n_blocks

    def elem_bytes(dtype: str) -> float:
        return KV_BYTES_PER_ELEM.get(dtype.lower(), 2.0)

    bk, bv = elem_bytes(kv_k), elem_bytes(kv_v)
    total = 0.0
    per_layer = []
    for hl in range(n_blocks):
        h = kv_heads[hl] if hl < len(kv_heads) else kv_heads[-1]
        layer_bytes = h * int(klen) * bk + h * int(vlen) * bv
        per_layer.append(layer_bytes)
        total += layer_bytes
    swa = kv.get(f"{arch}.attention.sliding_window")
    return {
        "bytes_per_token_full_attention": total,
        "bytes_per_layer": per_layer,
        "n_kv_layers": n_blocks,
        "k_len": int(klen), "v_len": int(vlen),
        "gqa": isinstance(head_count_kv, list) or True,
        "sliding_window": int(swa) if swa else None,
        "dtype_k": kv_k, "dtype_v": kv_v,
        "provenance": "exact-from-metadata",
    }


def memory_plan(gg: GgufModel, config: dict[str, Any], gpu_vram_total_mib: int | None,
                gpu_vram_free_mib: int | None, ram_available_mib: int | None,
                gpu_layers: int | str = 999) -> dict[str, Any]:
    """Structured plan with provenance per component (spec A6 fit sketch).

    config keys: context_tokens, kv_k, kv_v, moe_cache_mib, cpu_moe, n_cpu_moe, parallel_slots
    """
    cfg_ctx = int(config.get("context_tokens", 8192))
    kv_k = config.get("kv_k", "auto")
    kv_v = config.get("kv_v", "auto")
    slots = int(config.get("parallel_slots", 1))
    summary = architecture_summary(gg.kv)
    split = expert_memory_split(gg)
    kvinfo = kv_bytes_per_token(gg, kv_k, kv_v)

    MIB = 1048576
    plan: dict[str, Any] = {
        "artifact": str(gg.path),
        "arch": summary["arch"],
        "is_moe": summary["expert_count"] is not None,
        "n_experts": summary["expert_count"],
        "n_experts_active": summary["expert_used_count"],
        "components": {},
        "provenance": {},
        "warnings": [],
    }

    # --- weights (estimated from tensor info; loader's own report overrides when live)
    w_expert = split["expert_bytes_est"] / MIB
    w_other = split["non_expert_bytes_est"] / MIB
    n_layers = summary["block_count"] or 0
    ngl = n_layers if (gpu_layers == "max" or int(gpu_layers) >= 999) else int(gpu_layers)
    share = (ngl / n_layers) if n_layers else 1.0

    expert_on_cpu = 0.0
    if summary["expert_count"] is not None:
        if config.get("cpu_moe"):
            expert_on_cpu = 1.0
        elif config.get("n_cpu_moe") is not None:
            ncm = int(config["n_cpu_moe"])
            expert_on_cpu = min(ncm / n_layers, 1.0) if n_layers else 0.0
    expert_vram = w_expert * share * (1.0 - expert_on_cpu)
    expert_ram = w_expert * expert_on_cpu
    plan["components"]["weights_non_expert_vram_mib"] = round(w_other * share, 1)
    plan["components"]["weights_expert_vram_mib"] = round(expert_vram, 1)
    plan["components"]["weights_expert_ram_mib"] = round(expert_ram, 1)
    plan["components"]["weights_cpu_layers_ram_mib"] = round(w_other * (1 - share), 1)
    plan["provenance"]["weights"] = "estimated-from-tensor-info"

    # --- KV
    if kvinfo:
        kvpt = kvinfo["bytes_per_token_full_attention"]
        # capacity is allocated per parallel slot sequence in llama.cpp full-KV policy
        kv_vram = (kvpt * cfg_ctx * slots) / MIB
        plan["components"]["kv_vram_mib_at_capacity"] = round(kv_vram, 1)
        plan["components"]["kv_bytes_per_token"] = round(kvpt, 1)
        plan["kv_dtype"] = {"k": kv_k, "v": kv_v}
        plan["kv_provenance"] = "exact-from-metadata(formula)-policy-assumed-full-prealloc"
        if kvinfo["sliding_window"]:
            plan["warnings"].append(
                f"model uses sliding window ({kvinfo['sliding_window']}); full-KV overestimates for SWA layers — labeled predicted")
            plan["kv_provenance"] = "predicted(swa-uncorrected)"
    else:
        plan["components"]["kv_vram_mib_at_capacity"] = None
        plan["kv_provenance"] = "unavailable(insufficient-metadata)"

    # --- compute buffers + overhead: heuristic, conservative, labeled
    # scratch/compute buffers scale with batch*n_embd; llama.cpp reports exact at load.
    n_embd = summary["embedding_length"] or 2048
    ubatch = int(config.get("ubatch", 512) or 512)
    heuristic_compute = max(64.0, (ubatch * n_embd * 4 * 2) / MIB * 3.0)
    plan["components"]["compute_buffers_mib_heuristic"] = round(heuristic_compute, 1)
    plan["provenance"]["compute_buffers"] = "heuristic(low-confidence,loader-report-overrides)"

    expert_cache = float(config.get("moe_cache_mib", 0) or 0)
    plan["components"]["expert_cache_vram_mib"] = expert_cache
    if expert_cache:
        plan["provenance"]["expert_cache"] = "config-value"

    # --- totals + fit
    reserve = float(config.get("vram_reserve_mib") or 1024)  # WDDM desktop holdback default
    total_vram = 0.0
    for k in ("weights_non_expert_vram_mib", "weights_expert_vram_mib",
              "kv_vram_mib_at_capacity", "compute_buffers_mib_heuristic"):
        v = plan["components"].get(k)
        if v:
            total_vram += float(v)
    total_vram += expert_cache
    plan["components"]["vram_total_mib"] = round(total_vram, 1)
    plan["components"]["vram_reserve_mib"] = reserve
    plan["components"]["vram_total_with_reserve_mib"] = round(total_vram + reserve, 1)
    total_ram = expert_ram + plan["components"]["weights_cpu_layers_ram_mib"]
    plan["components"]["ram_total_mib"] = round(total_ram, 1)

    fits = None
    if gpu_vram_total_mib:
        fits = (total_vram + reserve) <= gpu_vram_total_mib * 0.97
    plan["fits_dedicated_vram"] = fits
    plan["headroom_mib"] = round(gpu_vram_total_mib - total_vram - reserve, 1) if gpu_vram_total_mib else None
    if fits is False:
        spill = total_vram + reserve - gpu_vram_total_mib
        plan["warnings"].append(
            f"exceeds dedicated VRAM by ~{spill:.0f} MiB; WDDM shared-memory spill is slow — reduce context/KV/experts or offload layers")
        plan["feasibility"] = "NEEDS_MORE_MEMORY"
    elif fits is True:
        plan["feasibility"] = "FITS_PREDICTED"
    else:
        plan["feasibility"] = "UNKNOWN"
    plan["context_capacity_tokens"] = cfg_ctx
    plan["parallel_slots"] = slots
    return plan
