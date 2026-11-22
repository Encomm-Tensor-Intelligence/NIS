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


def recommend_placement(gg: GgufModel, config: dict[str, Any], gpu_vram_total_mib: int | None,
                        gpu_vram_free_mib: int | None, ram_available_mib: int | None,
                        backend: str = "llama.cpp") -> dict[str, Any]:
    """Phase D repair: find a hybrid placement that FITS instead of only reporting
    the full-GPU verdict. Never treats total model size as required VRAM when the
    backend supports hybrid placement (llama.cpp -ngl/--cpu-moe, ninfer host residency).

    Returns {feasibility for requested config, recommendation with its own plan}.
    """
    requested = memory_plan(gg, config, gpu_vram_total_mib, gpu_vram_free_mib,
                            ram_available_mib, gpu_layers=config.get("gpu_layers", 999))
    out: dict[str, Any] = {
        "backend": backend,
        "requested_feasibility": requested["feasibility"],
        "requested_plan": requested,
        "recommendation": None,
    }
    if requested["feasibility"] == "FITS_PREDICTED" or gpu_vram_total_mib is None:
        return out

    summary = architecture_summary(gg.kv)
    n_layers = summary["block_count"] or 0
    if not n_layers:
        out["recommendation_reason"] = "UNAVAILABLE: no block_count in metadata"
        return out
    is_moe = summary["expert_count"] is not None

    # Candidate placements, coarse -> fine, bounded (no exhaustive search):
    candidates: list[dict[str, Any]] = []
    if is_moe:
        # llama.cpp-style: dense layers fully on GPU, experts host-resident + hot cache
        for cache in (512, 1024, 2048):
            candidates.append({"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": cache,
                               "kv_k": config.get("kv_k", "auto"), "kv_v": config.get("kv_v", "auto"),
                               "context_tokens": config.get("context_tokens", 8192)})
    # partial dense offload ladder, largest-first
    for ngl_frac in (0.8, 0.6, 0.5, 0.4):
        candidates.append({"gpu_layers": max(int(n_layers * ngl_frac), 1),
                           "cpu_moe": is_moe, "moe_cache_mib": 512 if is_moe else 0,
                           "kv_k": config.get("kv_k", "auto"), "kv_v": config.get("kv_v", "auto"),
                           "context_tokens": config.get("context_tokens", 8192)})
    # shrink context as last resort (KV is the other big lever)
    for ctx_scale in (0.5, 0.25):
        candidates.append({"gpu_layers": max(int(n_layers * 0.5), 1), "cpu_moe": is_moe,
                           "moe_cache_mib": 512 if is_moe else 0,
                           "kv_k": "q8_0", "kv_v": "q8_0",
                           "context_tokens": max(int(config.get("context_tokens", 8192) * ctx_scale), 2048)})

    for cand in candidates:
        plan = memory_plan(gg, cand, gpu_vram_total_mib, gpu_vram_free_mib, ram_available_mib,
                           gpu_layers=cand["gpu_layers"])
        if plan["feasibility"] == "FITS_PREDICTED":
            out["recommendation"] = {
                "config": cand,
                "plan": plan,
                "provenance": "CALCULATED-from-tensor-metadata",
                "note": ("hybrid placement found — total model size is NOT required in VRAM; "
                         "verify with a load before trusting"),
            }
            return out
    out["recommendation_reason"] = ("no bounded candidate fits — DOES_NOT_FIT for all "
                                    f"{len(candidates)} placements tried (expert/host split, "
                                    "layer ladders, context reduction)")
    return out


def ninfer_memory_plan(artifact_size_bytes: int, config: dict[str, Any],
                       gpu_vram_total_mib: int | None, gpu_vram_free_mib: int | None,
                       ram_available_mib: int | None,
                       documented_expert_bytes: int | None = None) -> dict[str, Any]:
    """ninfer placement model (Phase D, backend-aware).

    With --expert-residency host: routed experts live in pinned host memory; the
    rest of the artifact is device-resident. Expert byte split comes from the
    backend's own shipped config (documented evidence) when available — labeled
    ESTIMATED, never exact.
    """
    MIB = 1048576
    total_mib = artifact_size_bytes / MIB
    if documented_expert_bytes:
        expert_mib = documented_expert_bytes / MIB
        prov = "ESTIMATED(backend-documented-config)"
    else:
        expert_mib = total_mib * 0.7   # typical routed-expert share for Inkling-class
        prov = "ESTIMATED(typical-share-weak)"
    dense_mib = total_mib - expert_mib
    ctx = int(config.get("context_tokens", 4096))
    # KV bytes unknown for .ninfer artifacts -> ESTIMATED from bf16 KV default & model facts if any
    kv_mib: float | None = None
    kv_prov = "UNAVAILABLE(no-metadata-in-.ninfer-from-here)"
    if config.get("gguf_facts"):
        f = config["gguf_facts"]
        if f.get("bytes_per_token"):
            kv_mib = f["bytes_per_token"] * ctx / MIB
            kv_prov = "CALCULATED(gguf-metadata)"
    cache_mib = float(config.get("moe_cache_mib") or 0)
    headroom = float(config.get("kv_headroom_mib") or 1024)  # ninfer default kv-headroom 1024
    reserve = float(config.get("vram_reserve_mib") or 512)
    vram_total = dense_mib + (kv_mib or 0) + cache_mib + headroom + reserve
    ram_total = expert_mib + max(total_mib * 0.04, 256)  # staging/buffers ESTIMATED
    fits = vram_total <= gpu_vram_total_mib * 0.97 if gpu_vram_total_mib else None
    ram_ok = ram_total <= ram_available_mib if ram_available_mib else None
    plan = {
        "backend": "ninfer",
        "artifact_mib": round(total_mib, 1),
        "components": {
            "dense_device_vram_mib": round(dense_mib, 1),
            "experts_host_ram_mib": round(expert_mib, 1),
            "expert_cache_vram_mib": cache_mib,
            "kv_vram_mib_at_capacity": round(kv_mib, 1) if kv_mib else None,
            "kv_headroom_mib": headroom,
            "vram_reserve_mib": reserve,
            "vram_total_mib": round(vram_total, 1),
            "ram_total_mib": round(ram_total, 1),
        },
        "provenance": {"experts": prov, "kv": kv_prov,
                       "dense": "ESTIMATED(artifact-size-minus-experts)",
                       "ram_buffers": "ESTIMATED"},
        "feasibility": ("FITS_PREDICTED" if fits and ram_ok else
                        "NEEDS_MORE_MEMORY" if fits is False or ram_ok is False else "UNKNOWN"),
        "warnings": [],
        "context_capacity_tokens": ctx,
    }
    if fits is False:
        plan["warnings"].append("device-resident portion exceeds VRAM — reduce context/KV headroom or cache")
    if ram_ok is False:
        plan["warnings"].append("pinned host experts exceed available RAM — use disk residency or a smaller artifact")
    return plan
