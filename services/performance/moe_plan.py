"""MoE-aware execution planning: architecture facts, memory budgets, strategies.

Phase 15 Part A. Three questions, kept separate:

1. **What the model is** — ``moe_facts`` reads the file's own metadata (tensor
   directory + header keys) into a conservative fact set. Missing information is
   ``None``, never a guess. Active experts differ between tokens: the active
   parameter count describes an *expectation over routing steps*, not a fixed
   subset that can be parked permanently on the GPU, so every strategy here
   plans the whole routed-expert weight set and treats the cache as a
   performance knob, never as the storage of the model.

2. **Where the memory goes** — ``moe_budgets`` splits a placement into the eight
   budgets that matter for MoE execution (shared GPU weights, host experts,
   GPU-resident experts, the dynamic expert cache, transfer buffers, KV,
   compute buffers, runtime overhead + reserve). Every number carries the
   provenance the memory planner gave it.

3. **How it can run** — ``moe_strategies`` enumerates the execution strategies a
   backend's *verified* flags can actually express (A..F). A strategy whose flag
   is absent from the build is never generated, and a strategy the memory
   planner rejects is reported with the rejection reason instead of silently
   dropped. The cost of each cache miss is a guess until measured: the
   calibrated search (``calibrated_cache_candidates``) only interpolates real
   measurements, and labels the result accordingly.

Upstream integration note: the flag semantics follow llama.cpp's documented MoE
expert cache (``docs/moe-cache.md``, ``scripts/moe-cache-tune.py``: ``--cpu-moe``,
``--n-cpu-moe``, ``--moe-cache-mib``, ``--moe-cache-cpu-share``; calibration by a
few real runs, then modeling the rest). The approach is re-implemented here
against NIS's own measurement pipeline; no upstream code is copied. See
``docs/moe_optimization.md`` for the attribution statement.
"""
from __future__ import annotations

import statistics
from typing import Any

from ..models.gguf import EXPERT_TENSOR_MARKERS, GgufModel, _parts, architecture_summary
from .memory_plan import MIB, memory_plan

# Keys of the eight budget categories, in reporting order.
BUDGET_KEYS = (
    "shared_gpu_mib", "host_expert_mib", "gpu_expert_mib", "expert_cache_mib",
    "transfer_buffer_mib", "kv_mib", "compute_mib", "overhead_mib",
)

# Expert-cache sizes the calibrated ladder may offer (MiB). The planner screens
# each against the actual VRAM budget; nothing is generated that does not fit.
CACHE_LADDER_MIB = (256, 512, 1024, 2048, 4096, 8192, 16384)


def _cap(dims: set[str], logical: str, flag: str) -> bool:
    """Capability check in either dialect: the adapter's tuning dimension key or the
    engine flag it is verified from. Callers pass whichever they have; both mean the
    same thing — the installed build was probed and can express this knob."""
    return logical in dims or flag in dims


# --------------------------------------------------------------------------
# A1 — architecture facts, conservatively
# --------------------------------------------------------------------------
def expert_layer_bytes(gg: GgufModel) -> dict[str, Any] | None:
    """Stored expert and shared bytes per physical block, plus loop information.

    None when the file has no block structure the planner recognizes. For a
    looped architecture the physical blocks are reported as they are; execution
    frequency (how often each is revisited) comes from ``execution_slots``.
    """
    summary = architecture_summary(gg.kv)
    n_blocks = summary["block_count"] or 0
    if not n_blocks:
        return None
    per_block: dict[int, dict[str, int]] = {}
    unstructured = 0
    for tensor in gg.tensors.values():
        parts = _parts(tensor)
        m = parts[0] == "blk" and parts[1].isdigit()
        index = int(parts[1]) if m else None
        if index is None or index >= n_blocks:
            unstructured += tensor.stored_bytes
            continue
        bucket = per_block.setdefault(index, {"expert": 0, "shared": 0})
        if EXPERT_TENSOR_MARKERS.intersection(parts):
            bucket["expert"] += tensor.stored_bytes
        else:
            bucket["shared"] += tensor.stored_bytes
    if not per_block:
        return None
    routed_layers = [b for b, v in sorted(per_block.items()) if v["expert"]]
    looped = bool(summary.get("layer_loop_count")) or summary["arch"].endswith("_loop")
    slots = None
    if looped and summary["arch"] == "inkling2_loop":
        try:
            from .memory_plan import inkling_slots
            slots = len(inkling_slots(gg))
        except (KeyError, ValueError):
            slots = None
    return {
        "n_blocks": n_blocks,
        "routed_layers": routed_layers,
        "n_routed_layers": len(routed_layers),
        "expert_bytes_per_layer": {b: per_block[b]["expert"] for b in routed_layers},
        "shared_bytes_per_layer": {b: per_block[b]["shared"] for b, v in sorted(per_block.items())},
        "expert_bytes_total": sum(per_block[b]["expert"] for b in routed_layers),
        "shared_bytes_total": sum(v["shared"] for v in per_block.values()),
        "unstructured_bytes": unstructured,
        "largest_expert_layer_bytes": max((per_block[b]["expert"] for b in routed_layers), default=0),
        "looped": looped,
        "execution_slots": slots,
    }


def moe_facts(gg: GgufModel, facts: dict[str, Any] | None = None) -> dict[str, Any]:
    """The MoE fact set every later decision reads. Conservative: unknown stays None."""
    facts = facts or {}
    summary = architecture_summary(gg.kv)
    layers = expert_layer_bytes(gg)
    kvinfo = None
    try:
        from .memory_plan import kv_bytes_per_token
        kvinfo = kv_bytes_per_token(gg)
    except (KeyError, ValueError):
        kvinfo = None
    n, used = summary["expert_count"], summary["expert_used_count"]
    return {
        "is_moe": n is not None,
        "arch": summary["arch"],
        "model_type": facts.get("model_type"),
        "n_experts": n,
        "n_experts_active": used,
        "n_shared_experts": summary.get("shared_expert_count"),
        "expert_fraction_per_token": (float(used) / float(n)) if (n and used) else None,
        "n_layers_physical": summary["block_count"],
        "n_execution_slots": (layers or {}).get("execution_slots") if layers else None,
        "looped": (layers or {}).get("looped") if layers else bool(summary.get("layer_loop_count")),
        "routed_layers": (layers or {}).get("n_routed_layers") if layers else None,
        "expert_bytes_total": (layers or {}).get("expert_bytes_total") if layers else None,
        "shared_bytes_total": (layers or {}).get("shared_bytes_total") if layers else None,
        "largest_expert_layer_bytes": (layers or {}).get("largest_expert_layer_bytes") if layers else None,
        "attention": facts.get("attention"),
        "kv_bytes_per_token": (kvinfo or {}).get("bytes_per_token_full_attention") if kvinfo else None,
        "quant": facts.get("quant") or gg.kv.get("general.file_type"),
        "bits_per_weight": facts.get("bits_per_weight"),
        "provenance": "READ(model header and tensor directory)",
    }


# --------------------------------------------------------------------------
# A2 — the eight memory budgets of one placement
# --------------------------------------------------------------------------
def moe_budgets(plan: dict[str, Any], config: dict[str, Any],
                largest_expert_layer_bytes: int | None = None) -> dict[str, Any]:
    """The eight MoE memory budgets for one planned placement.

    ``plan`` is a ``memory_plan`` result; ``config`` is the configuration that
    produced it. The transfer buffer is the one term the planner cannot know
    exactly (the engine uploads one routed-expert chunk per miss): it is charged
    as that chunk's stored size when expert streaming is in play, and labeled as
    an estimate. Nothing here is invented: a component the plan does not report
    stays None.
    """
    c = plan.get("components") or {}
    cache = float(c.get("expert_cache_vram_mib") or 0)
    streaming = bool(config.get("cpu_moe")) and cache <= 0
    chunk = (largest_expert_layer_bytes or 0) / MIB
    budgets = {
        "shared_gpu_mib": c.get("weights_non_expert_vram_mib"),
        "host_expert_mib": c.get("weights_expert_ram_mib"),
        "gpu_expert_mib": c.get("weights_expert_vram_mib"),
        "expert_cache_mib": cache or None,
        "transfer_buffer_mib": (round(chunk, 1) or None) if streaming else None,
        "kv_mib": c.get("kv_vram_mib_at_capacity"),
        "compute_mib": c.get("compute_buffers_mib_heuristic"),
        "overhead_mib": c.get("vram_reserve_mib"),
    }
    provenance = {
        "shared_gpu_mib": plan.get("provenance", {}).get("weights", "CALCULATED(tensor bytes x placement rule)"),
        "host_expert_mib": plan.get("provenance", {}).get("weights", "CALCULATED"),
        "gpu_expert_mib": plan.get("provenance", {}).get("weights", "CALCULATED"),
        "expert_cache_mib": "REQUESTED(config); the allocator reports effective groups at load",
        "transfer_buffer_mib": ("ESTIMATED(one routed-expert layer chunk; the engine's real upload "
                                "buffer is reported at load)" if streaming else None),
        "kv_mib": plan.get("kv_provenance"),
        "compute_mib": plan.get("provenance", {}).get("compute_buffers"),
        "overhead_mib": "RESERVE(desktop holdback)",
    }
    total = sum(float(v) for v in budgets.values() if isinstance(v, (int, float)))
    return {"budgets": budgets, "provenance": provenance, "total_mib": round(total, 1),
            "transfer_charged": bool(streaming)}


# --------------------------------------------------------------------------
# A2/A3/A6 — execution strategies
# --------------------------------------------------------------------------
def _plan_ok(plan: dict[str, Any]) -> tuple[bool, str | None]:
    f = plan.get("feasibility")
    if f == "NEEDS_MORE_MEMORY":
        reasons = plan.get("warnings") or ["does not fit in memory"]
        return False, str(reasons[0])[:200]
    if f == "UNKNOWN":
        return False, "metadata is too incomplete to predict this placement"
    return True, None


def moe_strategies(gg: GgufModel, facts: dict[str, Any], config: dict[str, Any],
                   hw: dict[str, Any], dims: set[str], *,
                   vram_total_mib: int | None, vram_free_mib: int | None,
                   ram_available_mib: int | None, build: str | int | None = None) -> list[dict[str, Any]]:
    """Every execution strategy this backend can actually express, best-fit first.

    A strategy is generated only when the backend's verified tuning dimensions
    can express it (no simulated execution modes), and each carries its own
    memory plan so callers can see *why* it was kept or rejected. Order is by
    how much of the model the GPU holds, which is the cost model's prior — the
    benchmark decides the rest.
    """
    base = {"kv_k": config.get("kv_k", "auto"), "kv_v": config.get("kv_v", "auto"),
            "flash_attn": config.get("flash_attn", "auto"), "ubatch": config.get("ubatch", 512),
            "context_tokens": config.get("context_tokens", 8192)}
    n_layers = (facts.get("n_execution_slots") or facts.get("n_layers_physical") or 0) + 1

    def plan_for(cfg: dict[str, Any]) -> dict[str, Any]:
        return memory_plan(gg, {**cfg, "backend_build": build}, vram_total_mib, vram_free_mib,
                           ram_available_mib, gpu_layers=cfg.get("gpu_layers", 999))

    def entry(key: str, name: str, why: str, cfg: dict[str, Any], supported: bool,
              unsupported_reason: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"key": key, "name": name, "config": {**base, **cfg},
                               "supported": supported, "why": why}
        if not supported:
            out["rejected"] = unsupported_reason or "this backend build cannot express this strategy"
            return out
        plan = plan_for({**base, **cfg})
        ok, reject = _plan_ok(plan)
        budgets = moe_budgets(plan, {**base, **cfg}, facts.get("largest_expert_layer_bytes"))
        out.update(plan=plan, budgets=budgets["budgets"], budget_provenance=budgets["provenance"],
                   feasibility=plan.get("feasibility"))
        if not ok:
            out["rejected"] = reject
        return out

    has_cpu_moe = _cap(dims, "cpu_moe", "--cpu-moe")
    has_cache = _cap(dims, "moe_cache_mib", "--moe-cache-mib")
    has_share = _cap(dims, "moe_cache_cpu_share", "--moe-cache-cpu-share")
    has_n_cpu = _cap(dims, "n_cpu_moe", "--n-cpu-moe")
    has_override = _cap(dims, "override_tensor", LOOP_OVERRIDE_FLAG) or _cap(dims, "override_tensor", "-ot")
    strategies = [
        entry("A", "GPU-resident experts",
              "every expert weight stays on the GPU; no routing cost after load",
              {"gpu_layers": 999}, True),
        # B is the ONLY host-residency-without-cache strategy: the engine's cache default
        # is "0, disabled" (verified in the build's --help), so a separate "cache disabled"
        # entry would generate the identical command and was removed as a duplicate
        # (follow-up Task 2). Uploading misses instead of computing them is reachable
        # only through D with cpu_share 0.0 — a genuinely different command.
        entry("B", "CPU-resident experts (no GPU cache)",
              "expert weights live in system RAM and their math runs on the CPU; the GPU "
              "keeps all shared weights", {"gpu_layers": 999, "cpu_moe": True}, has_cpu_moe),
    ]
    # D: cache + miss scheduling. Two representative sizes; the tuner's real search uses
    # the memory-screened ladder, so these are the strategy vocabulary, not the search.
    for cache in (1024, 4096):
        share_cfg: dict[str, Any] = {"moe_cache_cpu_share": 0.5} if has_share else {}
        strategies.append(entry("D", "GPU expert cache with miss scheduling",
                                "the most-used experts are cached on the GPU; uncached experts are "
                                "uploaded or computed on the CPU",
                                {"gpu_layers": 999, "cpu_moe": True, "moe_cache_mib": cache, **share_cfg},
                                has_cache))
    # E is a PROCEDURE, not a configuration: it names the calibrated search that the
    # tuner runs over measured (cache, share) points. Emitting a concrete config here
    # would duplicate a D entry under another name (follow-up Task 2).
    strategies.append({"key": "E", "name": "Adaptive hybrid (calibrated cache)",
                       "why": "cache size and CPU share chosen from measured transfer and "
                              "execution costs, then verified by real runs",
                       "supported": has_cache,
                       "rejected": None if has_cache else "this build cannot express the expert cache",
                       "config": None})
    # F: model-specific execution for looped architectures, in BOTH directions when the
    # backend can express each (follow-up Task 1): repeated experts in RAM (forward) and
    # repeated experts on the GPU with the once-run outer experts in RAM (reverse). Each
    # is judged by the memory planner and the benchmark — never assumed faster.
    if facts.get("looped"):
        if has_override:
            specs = [spec for direction in ("forward", "reverse")
                     if (spec := loop_expert_override(gg, facts, direction=direction))]
            if specs:
                for spec in specs:
                    label = ("repeated experts in RAM, outer experts on GPU" if spec["direction"] == "forward"
                             else "repeated experts on GPU, outer experts in RAM")
                    strategies.append(entry(
                        f"F_{spec['direction']}", f"Loop-aware placement — {label} (EXPERIMENTAL)",
                        spec["note"],
                        {"gpu_layers": 999, "cpu_expert_blocks": spec["cpu_expert_blocks"],
                         "extra_args": spec["flags"]},
                        True))
            else:
                strategies.append(entry("F", "Loop-aware placement", "", {}, False,
                                        "the loop region carries no expert tensors an override could target"))
        else:
            strategies.append(entry("F", "Loop-aware placement",
                                    "the repeated blocks' experts stay in RAM while the GPU holds "
                                    "everything else — requires per-tensor overrides",
                                    {}, False,
                                    "this build has no --override-tensor, and --n-cpu-moe only selects "
                                    "the FIRST N layers, which is a different placement for a looped "
                                    "model"))
    return strategies


def cache_ladder(gg: GgufModel, facts: dict[str, Any], config: dict[str, Any],
                 hw: dict[str, Any], dims: set[str], *, vram_total_mib: int | None,
                 vram_free_mib: int | None, ram_available_mib: int | None,
                 build: str | int | None = None, limit: int = 4) -> list[dict[str, Any]]:
    """Expert-cache sizes that fit this model and card, largest first, with plans.

    The ladder never maximizes blindly: every size is screened by the memory
    planner with the same reserve rules as a real load, so a cache that would
    push the KV or compute buffers into shared GPU memory is rejected here,
    before a benchmark wastes a load on it.
    """
    if not _cap(dims, "moe_cache_mib", "--moe-cache-mib") or not facts.get("is_moe"):
        return []
    has_share = _cap(dims, "moe_cache_cpu_share", "--moe-cache-cpu-share")
    base = {"kv_k": config.get("kv_k", "auto"), "kv_v": config.get("kv_v", "auto"),
            "flash_attn": config.get("flash_attn", "on"), "ubatch": config.get("ubatch", 512),
            "context_tokens": config.get("context_tokens", 8192),
            "gpu_layers": 999, "cpu_moe": True}
    out: list[dict[str, Any]] = []
    for cache in sorted(CACHE_LADDER_MIB, reverse=True):
        cfg = {**base, "moe_cache_mib": cache}
        try:
            plan = memory_plan(gg, {**cfg, "backend_build": build}, vram_total_mib, vram_free_mib,
                               ram_available_mib, gpu_layers=999)
        except (KeyError, ValueError):
            continue
        ok, reject = _plan_ok(plan)
        out.append({"moe_cache_mib": cache, "feasibility": plan.get("feasibility"),
                    "vram_mib": (plan.get("summary") or {}).get("vram_required_mib"),
                    "fits": ok, **({"reason": reject} if reject else {})})
        if sum(1 for x in out if x["fits"]) >= limit:
            break
    return out


# --------------------------------------------------------------------------
# A4 — calibrated expert-cache search (upstream moe-cache-tune approach)
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# P0 — loop-aware expert placement, expressed exactly
# --------------------------------------------------------------------------
# llama.cpp's ``--n-cpu-moe N`` keeps the experts of the *first N layers* on the
# CPU (verified against the installed build's own --help). For a looped model
# whose revisited blocks sit in the MIDDLE of the stack, that is a different
# placement from "the repeated experts" — it also parks first-layer experts that
# execute once, and leaves part of the repeated region on the GPU. The exact
# placement is expressible with a tensor override (``-ot <regex>=CPU``), which
# the installed build documents. Everything below derives that regex from the
# file's own loop metadata and its actual expert tensor names.
LOOP_OVERRIDE_FLAG = "--override-tensor"


def loop_expert_override(gg: GgufModel, facts: dict[str, Any] | None = None,
                         direction: str = "forward") -> dict[str, Any] | None:
    """A tensor-override spec for loop-aware expert residency, in either direction.

    ``forward``: the *repeated* blocks' experts go to host memory (the loop visits them
    repeatedly; the theory is warm reuse in RAM). ``reverse``: the *outer* (once-run
    per token) blocks' experts go to host memory, leaving the repeated experts on the
    GPU (the theory is that the most-executed weights deserve the fastest memory).
    Neither direction is assumed faster — both exist so the benchmark can decide.

    Reads the file itself (loop metadata + tensor directory); ``facts`` is optional and
    only used as a fallback for the block count. Returns None when the model declares no
    usable loop, or the target blocks carry no expert tensors — never a guess from the
    block count alone. The regex matches the expert tensor names that actually exist in
    the file (from ``EXPERT_TENSOR_MARKERS``), anchored on ``blk.`` and a trailing dot so
    block 6 never matches block 16 or 106.
    """
    kv = gg.kv
    arch = kv.get("general.architecture")
    if not arch:
        return None
    start, end = kv.get(f"{arch}.loop.start"), kv.get(f"{arch}.loop.end")
    blocks = (facts or {}).get("n_layers_physical") or kv.get(f"{arch}.block_count") or 0
    if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= blocks):
        return None
    span = list(range(start, end))
    routed: set[int] = set()
    markers: set[str] = set()
    for tensor in gg.tensors.values():
        parts = _parts(tensor)
        if parts[0] != "blk" or not parts[1].isdigit():
            continue
        index = int(parts[1])
        hit = EXPERT_TENSOR_MARKERS.intersection(parts)
        if not hit:
            continue
        routed.add(index)
        markers.update(hit)
    if not markers:
        return None
    if direction == "forward":
        target = [b for b in span if b in routed]
    elif direction == "reverse":
        target = sorted(routed - set(span))
    else:
        raise ValueError(f"unknown loop override direction {direction!r}")
    if not target:
        return None
    block_alts = "|".join(str(b) for b in target)
    marker_alts = "|".join(sorted(markers, key=len, reverse=True))
    # ECMAScript-compatible (llama.cpp matches with std::regex): every special char in
    # the names/markers above is a literal, so no escaping beyond the dots is needed.
    regex = rf"blk\.(?:{block_alts})\..*(?:{marker_alts})"
    return {
        "arch": arch,
        "direction": direction,
        "blocks": target,
        "n_blocks_moved": len(target),
        "markers": sorted(markers),
        "regex": regex,
        "flags": ["-ot", f"{regex}=CPU"],
        # The planner needs the same fact set the engine will use at load, or its
        # memory prediction would describe a different placement than the command.
        "cpu_expert_blocks": target,
        "note": ("keeps only the loop-revisited blocks' expert weights in host memory; "
                 "first-run blocks and everything non-expert stay on the GPU. EXPERIMENTAL: "
                 "the pinned build documents --override-tensor, but whether the looped "
                 "graph accepts split expert residency is proven only by a real load")
        if direction == "forward" else
        ("keeps the once-executed outer blocks' experts in host memory so the GPU holds "
         "the repeated blocks' experts — the highest-reuse weights get the fastest memory. "
         "EXPERIMENTAL: proven only by a real load and a real measurement"),
    }


def measured_cache_points(prior_rows: list[dict[str, Any]], context_tokens: int | None = None) -> list[dict[str, Any]]:
    """Distinct (cache, share) points that were really measured, with median decode TPS.

    ``prior_rows`` are benchmark rows of this model on this computer (config +
    decode_tps). Rows without a decode value are ignored — an error is not a
    measurement. When ``context_tokens`` is given, rows measured at a different
    context are excluded: cache hit rates depend on how much context the routing
    sees, so a 4K measurement cannot rank cache sizes for a 32K search. The
    caller sees how many rows were dropped for being incompatible.
    """
    buckets: dict[tuple[int, float | None], list[float]] = {}
    dropped = 0
    for r in prior_rows or []:
        cfg = r.get("config") or {}
        tps = r.get("decode_tps")
        if not isinstance(tps, (int, float)) or tps <= 0:
            continue
        if not (cfg.get("cpu_moe") or cfg.get("n_cpu_moe") is not None):
            continue                      # cache only means something with host experts
        if context_tokens is not None and cfg.get("context_tokens") not in (None, context_tokens):
            dropped += 1
            continue
        key = (int(cfg.get("moe_cache_mib") or 0),
               None if cfg.get("moe_cache_cpu_share") is None else float(cfg["moe_cache_cpu_share"]))
        buckets.setdefault(key, []).append(float(tps))
    return [{"moe_cache_mib": k[0], "moe_cache_cpu_share": k[1],
             "decode_tps": round(statistics.median(v), 3), "runs": len(v),
             "context_tokens": context_tokens,
             "rows_dropped_other_context": dropped}
            for k, v in sorted(buckets.items())]


def calibrated_cache_candidates(points: list[dict[str, Any]], dims: set[str],
                                already: set[tuple[int, float | None]],
                                ladder: list[int]) -> list[dict[str, Any]]:
    """The next cache/share combinations to measure, from real points only.

    Between two measured cache sizes a straight-line interpolation of decode
    speed decides which untested size is most promising (the peak of an MoE
    cache curve is usually interior, so neighbors of the best measured point are
    tried before distant ones). The result is a *modeled* ranking: every
    candidate is labeled ESTIMATED and must still win a real benchmark before it
    can become a profile.
    """
    if not _cap(dims, "moe_cache_mib", "--moe-cache-mib") or not points:
        return []
    shares = (0.0, 0.5, 1.0) if _cap(dims, "moe_cache_cpu_share", "--moe-cache-cpu-share") else (None,)
    sizes = sorted({p["moe_cache_mib"] for p in points} | set(ladder or CACHE_LADDER_MIB))
    candidates: list[dict[str, Any]] = []
    for share in shares:
        pts = sorted((p["moe_cache_mib"], p["decode_tps"]) for p in points
                     if p["moe_cache_cpu_share"] == share)
        if not pts:
            continue
        for size in sizes:
            if (size, share) in already:
                continue
            # Interpolated (or edge-extrapolated one step) expectation at this size.
            expect = _interp_tps(size, pts)
            if expect is None:
                continue
            best_measured = max(t for _, t in pts)
            # Straight-line interpolation between a few points cannot resolve a concave
            # cache curve's interior peak, so candidates expected within 15% below the
            # best measured point are also worth one real run. Nothing here decides a
            # winner: every candidate still has to win an actual benchmark.
            candidates.append({
                "moe_cache_mib": size, "moe_cache_cpu_share": share,
                "expected_decode_tps": round(expect, 2),
                "basis": ("INTERPOLATED between measured points of this model on this computer"
                          if pts[0][0] <= size <= pts[-1][0] else
                          "EXTRAPOLATED one step from the nearest measured point"),
                "worth_testing": expect >= best_measured or expect >= best_measured * 0.85,
            })
    candidates.sort(key=lambda c: (not c["worth_testing"], -c["expected_decode_tps"]))
    return candidates


def _interp_tps(x: float, pts: list[tuple[int, float]]) -> float | None:
    """Straight-line interpolation; one step of extrapolation at the edges, else None."""
    if not pts:
        return None
    if len(pts) == 1:
        return pts[0][1] if pts[0][0] == x else None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if x < xs[0]:
        if xs[0] == 0 or x < xs[0] - (xs[1] - xs[0]):
            return None
        slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
        return max(ys[0] + slope * (x - xs[0]), 0.0)
    if x > xs[-1]:
        if x > xs[-1] + (xs[-1] - xs[-2]):
            return None
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return max(ys[-1] + slope * (x - xs[-1]), 0.0)
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            if xs[i + 1] == xs[i]:
                return ys[i]
            f = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + f * (ys[i + 1] - ys[i])
    return None
