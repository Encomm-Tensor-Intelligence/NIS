"""Pre-download analysis: best *predicted* configuration and performance for a model
that is not on this computer yet.

Stage A of the two-stage optimization system. Everything here is a prediction:

- memory comes from the same planner used after download (``memory_plan``), fed by
  the model's real header (tensor directory) instead of a local file;
- candidates are pruned by memory and backend capability, then ranked by the
  analytical cost model (``costmodel``) — never by a fabricated measurement;
- speed estimates are CALIBRATED when a measurement of a comparable model exists
  on this hardware, otherwise ANALYTICAL, and UNAVAILABLE when the hardware
  rates are not known.

Real measurements (Stage B, Auto Optimize) always take precedence over this.
"""
from __future__ import annotations

import statistics
from typing import Any

from . import costmodel as cm
from ..models.gguf import architecture_summary
from .memory_plan import memory_plan

PREFLIGHT_MODEL_VERSION = 5     # selectable vs recommended context (user-controlled context length)
CONTEXT_CHOICES = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
MIN_CONTEXT = 2048
MAX_CONTEXT = 1_048_576
DEFAULT_RESERVE_MIB = 1024      # WDDM desktop holdback
TIGHT_RESERVE_MIB = 256
# Host weights may exceed the RAM budget by this much before a placement counts as
# "does not fit" instead of "fits, will page": a little paging is slow, far more is unusable.
RAM_OVERFLOW_TOLERANCE = 1.10
FEASIBLE = ("FITS_PREDICTED", "FITS_WITH_RISK", "SHARED_VRAM")

VERDICTS = ("GOOD FIT", "HYBRID", "SLOW EXPECTED", "PAGING EXPECTED", "NOT SUPPORTED", "UNKNOWN",
            "INSUFFICIENT METADATA")

# What NIS concluded, kept apart from how it is worded. Compatibility (can it run here) and
# expected performance (how well) are different questions: a model may be runnable and slow.
V_GOOD_FIT = "SUPPORTED_GOOD_FIT"
V_HYBRID = "SUPPORTED_HYBRID"
V_SLOW = "SUPPORTED_SLOW_EXPECTED"
V_MEMORY_RISK = "RUNNABLE_WITH_MEMORY_RISK"
V_NO_MEMORY = "INSUFFICIENT_MEMORY"
V_NO_BACKEND = "UNSUPPORTED_BACKEND"
V_UNKNOWN = "UNKNOWN"
VERDICT_LABELS = {
    V_GOOD_FIT: "GOOD FIT", V_HYBRID: "HYBRID", V_SLOW: "SLOW EXPECTED", V_MEMORY_RISK: "PAGING EXPECTED",
    V_NO_MEMORY: "NOT SUPPORTED", V_NO_BACKEND: "NOT SUPPORTED", V_UNKNOWN: "UNKNOWN",
}
# A verdict may only say NOT SUPPORTED for a verified incompatibility: the file is not a
# language model this backend runs, or no placement fits the computer's memory.
SUPPORTED_CODES = (V_GOOD_FIT, V_HYBRID, V_SLOW, V_MEMORY_RISK)
NOT_SUPPORTED_CODES = (V_NO_MEMORY, V_NO_BACKEND)
# The largest share of Windows shared GPU memory a placement may rely on. Shared memory is
# system RAM the GPU may page into: it runs, but slowly, so only a modest spill is offered.
SHARED_VRAM_FRACTION = 0.5


def _verdict(code: str, label: str | None = None, reasons: list[str] | None = None) -> dict[str, Any]:
    return {"verdict": label or VERDICT_LABELS[code], "code": code, "reasons": reasons or []}

# Approximate bits per weight by quantization label (used only for files whose header
# has not been read, to describe quality; never for memory, which uses the real size).
QUANT_BITS = {
    "F32": 32.0, "F16": 16.0, "BF16": 16.0, "Q8_0": 8.5, "Q8_1": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7,
    "Q5_K_S": 5.5, "Q5_0": 5.5, "Q5_1": 5.5, "Q4_K_M": 4.8, "Q4_K_S": 4.6, "Q4_0": 4.5, "Q4_1": 4.5,
    "IQ4_XS": 4.3, "IQ4_NL": 4.1, "Q3_K_M": 3.9, "Q3_K_L": 3.9, "Q3_K_S": 3.4, "IQ3_XS": 3.3,
    "IQ3_S": 3.4, "IQ3_XXS": 3.1, "Q2_K": 3.0, "IQ2_M": 2.7, "IQ2_S": 2.5, "IQ2_XS": 2.3,
    "IQ2_XXS": 2.1, "IQ1_S": 1.6, "IQ1_M": 1.7, "MXFP4": 4.5, "NVFP4": 4.5,
}
# Above this many bits per weight a file is "higher than standard quality"; the balanced
# recommendation does not go beyond it unless nothing else is feasible.
BALANCED_MAX_BPW = 5.8
HYBRID_MAX_BPW = 5.8
SLOW_MAX_BPW = 5.0

MODE_LABELS = {
    "gpu": "Entire model on the GPU",
    "hybrid": "Most layers on the GPU, the rest in system memory",
    "experts-host": "Shared weights on the GPU, experts in system memory",
    "experts-host-hybrid": "Some layers and the experts in system memory",
    "cpu": "CPU only",
}


def quant_bits_label(label: str | None) -> float | None:
    if not label:
        return None
    return QUANT_BITS.get(str(label).upper())


def quant_from_name(name: str) -> str | None:
    up = name.upper()
    best = None
    for q in QUANT_BITS:
        if q in up and (best is None or len(q) > len(best)):
            best = q
    return best


def _n_layers(facts: dict[str, Any]) -> int:
    """Layers llama.cpp counts for -ngl: execution slots plus the output layer."""
    slots = facts.get("n_execution_slots") or facts.get("n_layers_physical") or 0
    return int(slots) + 1


def cost_facts(facts: dict[str, Any]) -> dict[str, Any]:
    n, k = facts.get("n_experts"), facts.get("n_experts_active")
    layers = facts.get("n_layers_physical") or 0
    return {
        "n_params_active": facts.get("n_params_active"),
        "n_experts": n, "n_experts_active": k, "n_params_expert": facts.get("n_params_expert"),
        "expert_fraction_per_token": (float(k) / float(n)) if (n and k) else None,
        "layers_for_cache": layers,
    }


def _cfg(ngl, cpu_moe: bool, kv: tuple[str, str], cache: int, ubatch: int, ctx: int,
         reserve: int, build) -> dict[str, Any]:
    quantized = kv[0] != "auto" or kv[1] != "auto"
    return {
        "context_tokens": int(ctx), "gpu_layers": ngl, "cpu_moe": cpu_moe,
        "moe_cache_mib": int(cache), "moe_cache_cpu_share": 0.5 if (cache and cpu_moe) else 0.0,
        "kv_k": kv[0], "kv_v": kv[1], "ubatch": int(ubatch), "vram_reserve_mib": int(reserve),
        "backend_build": build, "flash_attn": "on" if quantized else "auto",
    }


def _mode(ngl, cpu_moe: bool, facts: dict[str, Any]) -> str:
    layers = _n_layers(facts)
    if ngl == 0:
        return "cpu"
    all_on_gpu = ngl >= layers
    if cpu_moe and facts.get("is_moe"):
        return "experts-host" if all_on_gpu else "experts-host-hybrid"
    return "gpu" if all_on_gpu else "hybrid"


def _evaluate(gg, facts, cfg, hw, lim) -> dict[str, Any]:
    """One placement, planned against the computer. ``cfg["shared_vram"]`` asks for the paging
    path: the card may spill into Windows shared GPU memory (system RAM), which is offered
    only when nothing fits the card's own memory."""
    shared = int(cfg.get("shared_vram") or 0)
    total = (hw.get("vram_total_mib") or 0) + shared
    plan = memory_plan(gg, cfg, total or None, total or None, hw.get("ram_available_mib"),
                       gpu_layers=cfg["gpu_layers"])
    summary = plan.get("summary") or {}
    feasibility = plan.get("feasibility")
    budget = hw.get("ram_available_mib")
    if feasibility == "FITS_WITH_RISK" and budget and (summary.get("ram_required_mib") or 0) > budget * RAM_OVERFLOW_TOLERANCE:
        feasibility = "EXCEEDS_MEMORY"       # too much for system memory: not a usable placement
    spill_mib = 0.0
    if shared:
        # What the card cannot hold itself. It is also system RAM while it is paged in.
        spill_mib = max(0.0, (summary.get("vram_required_without_reserve_mib") or 0) - (total - shared))
        if feasibility in ("FITS_PREDICTED", "FITS_WITH_RISK"):
            if budget and (summary.get("ram_required_mib") or 0) + spill_mib > budget * RAM_OVERFLOW_TOLERANCE:
                feasibility = "EXCEEDS_MEMORY"
            else:
                feasibility = "SHARED_VRAM"
    placement = {**(summary.get("weight_placement") or {}),
                 "kv_bytes_per_token": plan["components"].get("kv_bytes_per_token")}
    use_gpu = cfg["gpu_layers"] != 0
    dec = cm.decode_seconds(cost_facts(facts), placement, 4096, lim, use_gpu=use_gpu,
                            cache_mib=cfg["moe_cache_mib"] if cfg["cpu_moe"] else 0.0)
    return {
        "mode": _mode(cfg["gpu_layers"], cfg["cpu_moe"], facts), "config": cfg, "plan": plan,
        "feasibility": feasibility, "decode": dec,
        "vram_mib": summary.get("vram_required_mib"), "ram_mib": summary.get("ram_required_mib"),
        "host_share": dec.get("host_share"),
        "on_gpu_mib": (summary.get("weight_placement") or {}).get("non_expert_gpu_mib", 0)
                      + (summary.get("weight_placement") or {}).get("expert_gpu_mib", 0),
        "shared_spill_mib": spill_mib, "tight": bool(cfg.get("tight")),
        "cpu_threads": hw.get("cpu_physical_cores") or hw.get("cpu_threads"),
    }


def _rank_key(c: dict[str, Any], by_speed: bool = True) -> tuple:
    """Best first: a clean fit over a risky one, then speed, then less host memory.

    Speeds are compared to three significant digits: the cost model cannot resolve
    smaller differences, so they are ties and go to the placement that keeps more of
    the model on the GPU. When ``by_speed`` is False (the hardware's rates are not
    known for at least one candidate) no candidate is ranked by time, because a
    placement with a speed figure would otherwise beat one without for the wrong
    reason; all are ranked by how little of the model sits in host memory.
    """
    feasible = {"FITS_PREDICTED": 0, "FITS_WITH_RISK": 1, "SHARED_VRAM": 2}.get(c["feasibility"], 3)
    ram, gpu = c["ram_mib"] or 0.0, c.get("on_gpu_mib") or 0.0
    seconds = c["decode"]["seconds"][1]
    if not by_speed or seconds is None:
        return (feasible, 1, c["host_share"] if c["host_share"] is not None else 2.0, ram, -gpu)
    return (feasible, 0, float(f"{seconds:.3g}"), ram, -gpu)


def _speed_known(cands: list[dict[str, Any]]) -> bool:
    return bool(cands) and all(c["decode"]["seconds"][1] is not None for c in cands)


def search(gg, facts: dict[str, Any], context_tokens: int, hw: dict[str, Any], lim: dict[str, Any],
           build: str | int | None = None, has_gpu: bool = True) -> list[dict[str, Any]]:
    """Feasible candidate configurations for one file at one context, best first.

    Stage 1 sweeps execution modes. At each placement the engine's own KV precision
    and the largest microbatch are used, and a reduced-precision KV cache or a smaller
    microbatch is taken only when those do not fit: both are trade-offs, not free
    speed. Stage 2 gives the best candidate of each mode the largest expert cache
    that still fits. Everything infeasible by memory is pruned. If nothing fits with
    the normal VRAM reserve, a second pass with a smaller reserve marks what it
    finds as tight; if nothing fits the card at all, a third pass admits placements
    that page through Windows shared GPU memory, each carrying ``shared_spill_mib``
    so the caller can state the risk instead of hiding it.
    """
    layers = _n_layers(facts)
    if layers < 1:
        return []
    is_moe = bool(facts.get("is_moe"))
    out: list[dict[str, Any]] = []
    shared_budget = int(min(hw.get("shared_vram_mib") or 0, SHARED_VRAM_FRACTION * (hw.get("shared_vram_mib") or 0)))
    for reserve, tight, shared in ((DEFAULT_RESERVE_MIB, False, 0), (TIGHT_RESERVE_MIB, True, 0),
                                   (TIGHT_RESERVE_MIB, True, shared_budget)):
        if out and not shared:
            break
        if shared and (out or not has_gpu or not shared_budget):
            break                       # paging is offered only when the card alone cannot do it
        base: list[tuple[Any, bool]] = [(layers, False), (0, False)] if has_gpu else [(0, False)]
        if has_gpu:
            base += [(max(1, round(layers * f)), False) for f in (0.8, 0.6, 0.4, 0.2)]
            if is_moe:
                base += [(layers, True), (max(1, round(layers * 0.6)), True), (max(1, round(layers * 0.3)), True)]
        if shared:
            base = [b for b in base if b[0] != 0]        # CPU-only does not page the card
        # Task 3 (issue #32910): for looped architectures the scheduler weight-copy term
        # collapses below the ub 28 cliff, so the sweep includes the sub-cliff microbatch —
        # a real, measurable workaround with a known prompt-processing cost, never a silent
        # substitution.
        ubatches = (512, 256, 128, 28) if bool(facts.get("looped")) or \
            str(facts.get("arch", "")).endswith("_loop") else (512, 256, 128)
        stage1 = []
        for ngl, cpu_moe in base:
            for kv in (("auto", "auto"), "q8_0") if has_gpu else (("auto", "auto"),):
                for ubatch in ubatches:
                    cand = _evaluate(gg, facts, dict(_cfg(ngl, cpu_moe, (kv, kv) if isinstance(kv, str) else kv,
                                                         0, ubatch, context_tokens, reserve, build),
                                                     shared_vram=shared, tight=tight), hw, lim)
                    if (cand["feasibility"] == "SHARED_VRAM") if shared else (cand["feasibility"] in FEASIBLE):
                        stage1.append(cand)
                        break
                else:
                    continue
                break
        if not stage1:
            continue
        by_speed = _speed_known(stage1)
        best_per_mode: dict[str, dict[str, Any]] = {}
        for cand in stage1:
            cur = best_per_mode.get(cand["mode"])
            if cur is None or _rank_key(cand, by_speed) < _rank_key(cur, by_speed):
                best_per_mode[cand["mode"]] = cand
        for cand in best_per_mode.values():
            refinements = [cand]
            c = cand["config"]
            wp = cand["plan"]["summary"]["weight_placement"] or {}
            host_experts = is_moe and c["gpu_layers"] != 0 and (c["cpu_moe"] or wp.get("expert_host_mib"))
            for cache in ((2048, 1024, 512, 256) if host_experts else ()):
                cfg = {**c, "moe_cache_mib": cache, "moe_cache_cpu_share": 0.5 if c["cpu_moe"] else 0.0}
                ref = _evaluate(gg, facts, cfg, hw, lim)
                if ref["feasibility"] in FEASIBLE:
                    refinements.append(ref)
            refinements.sort(key=lambda c: _rank_key(c, by_speed))
            for r in refinements:
                r["tight"] = tight or r["config"]["vram_reserve_mib"] < DEFAULT_RESERVE_MIB
            out.extend(refinements[:2])
        out.sort(key=lambda c: _rank_key(c, by_speed))
    return out


def expand_split(read_shard, total_bytes: int):
    """A whole split file as the planner sees it, from the header of one of its shards.

    Only one shard's header is read (every shard repeats the full tokenizer). The blocks
    it describes are exact; their average size stands for every block of the model, and
    whatever the published total leaves over is spread over the non-block weights. The
    result is an approximation for a split file, and callers label it as one.
    """
    from ..models.gguf import GgufModel, TensorInfo

    def block_index(name: str) -> int | None:
        parts = name.split(".")
        return int(parts[1]) if len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit() else None

    if not total_bytes or total_bytes <= read_shard.bytes_read:
        return None                                  # no published size to spread over the file
    block_tensors = {n: t for n, t in read_shard.tensors.items() if block_index(n) is not None}
    other_tensors = {n: t for n, t in read_shard.tensors.items() if block_index(n) is None}
    blocks = architecture_summary(read_shard.kv).get("block_count") or 0
    present = sorted({block_index(n) for n in block_tensors})
    if not block_tensors or not blocks:
        return scale_to_size(read_shard, total_bytes)      # nothing per-block to learn from

    payload = total_bytes - read_shard.bytes_read
    per_block = sum(t.stored_bytes for t in block_tensors.values()) / len(present)
    other_total = max(0.0, payload - per_block * blocks)
    other_bytes = sum(t.stored_bytes for t in other_tensors.values()) or 1.0
    template = min(present)
    template_tensors = [t for n, t in block_tensors.items() if block_index(n) == template]

    tensors: dict[str, TensorInfo] = {}
    if other_total and other_tensors:
        for name, t in other_tensors.items():
            tensors[name] = TensorInfo(name=name, n_dims=t.n_dims, dims=list(t.dims), type=t.type, offset=t.offset,
                                       stored_bytes=int(t.stored_bytes * other_total / other_bytes))
    for b in range(blocks):
        for t in template_tensors:
            name = t.name.replace(f"blk.{template}.", f"blk.{b}.", 1)
            tensors[name] = TensorInfo(name=name, n_dims=t.n_dims, dims=list(t.dims), type=t.type, offset=0,
                                       stored_bytes=int(per_block / len(template_tensors)))
    assigned = sum(t.stored_bytes for t in tensors.values())
    if payload > assigned:
        # Weights the read shard did not contain (embeddings or the output layer, usually):
        # they follow the output layer's device like any other non-block weight.
        rest = int(payload - assigned)
        name = next((n for n in ("token_embd.weight", "output.weight") if n not in tensors), "remainder.weight")
        t = tensors.get(name)
        tensors[name] = TensorInfo(name=name, n_dims=2, dims=[1, 1], type=0, offset=0,
                                   stored_bytes=(t.stored_bytes if t else 0) + rest)
    out = GgufModel(path=read_shard.path, version=read_shard.version, tensor_count=len(tensors),
                    kv=dict(read_shard.kv), tensors=tensors, bytes_read=read_shard.bytes_read)
    out.shards = list(read_shard.shards)
    out.shard_count_declared = None                    # sizes are complete: taken from the manifest
    return out


def cpu_placement_feasible(gg, facts: dict[str, Any], context_tokens: int, hw: dict[str, Any],
                           build: str | int | None = None) -> bool:
    """Whether this file can be held by the CPU and system memory alone at this context.

    False when it needs more memory than the computer has, and also when it only fits by
    paging: "CPU-compatible" must mean it runs, not merely that it loads.
    """
    if not hw.get("ram_available_mib"):
        return False
    try:
        plan = memory_plan(gg, _cfg(0, False, ("auto", "auto"), 0, 128, context_tokens, 0, build),
                           hw.get("vram_total_mib"), hw.get("vram_free_mib"), hw.get("ram_available_mib"), gpu_layers=0)
    except (KeyError, ValueError):
        return False
    if plan.get("feasibility") not in FEASIBLE:
        return False
    return (plan["summary"]["ram_required_mib"] or 0) <= hw["ram_available_mib"] * RAM_OVERFLOW_TOLERANCE


def scale_to_size(gg, target_bytes: int):
    """A copy of a header whose stored tensor bytes are scaled to ``target_bytes``.

    Used for a quantization whose own header has not been read: the architecture and
    tensor shapes come from a sibling file of the same model, the total from the
    published file size. The caller labels the result as sibling-derived.
    """
    from ..models.gguf import GgufModel, TensorInfo
    tensors = sum(t.stored_bytes for t in gg.tensors.values())
    header = gg.bytes_read or 0
    if not tensors or not target_bytes or target_bytes <= header:
        return None
    factor = (target_bytes - header) / tensors
    new = GgufModel(path=gg.path, version=gg.version, tensor_count=gg.tensor_count, kv=dict(gg.kv),
                    tensors={n: TensorInfo(name=n, n_dims=t.n_dims, dims=list(t.dims), type=t.type, offset=t.offset,
                                           stored_bytes=int(t.stored_bytes * factor)) for n, t in gg.tensors.items()},
                    bytes_read=gg.bytes_read)
    new.shards = list(gg.shards or [gg.path])
    new.shard_count_declared = gg.shard_count_declared
    return new


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
class Ref:
    """One measurement to calibrate against."""

    def __init__(self, facts: dict[str, Any], placement: dict[str, Any], *, use_gpu: bool,
                 cache_mib: float, decode_tps: float | None, prefill_tps: float | None,
                 prompt_tokens: int, label: str, source: str, backend_id: str = "llama.cpp",
                 decode_low: float | None = None, decode_high: float | None = None):
        self.facts, self.placement, self.use_gpu, self.cache_mib = facts, placement, use_gpu, cache_mib
        self.decode_tps, self.prefill_tps, self.prompt_tokens = decode_tps, prefill_tps, prompt_tokens
        self.label, self.source, self.backend_id = label, source, backend_id
        # A measured spread (documented range), when the source recorded one.
        self.decode_low, self.decode_high = decode_low, decode_high


def _ref_class(ref: Ref, facts: dict[str, Any]) -> str | None:
    """How a measurement relates to the target: 'same-architecture', 'similar', or not usable."""
    if ref.facts.get("arch") == facts.get("arch"):
        return "same-architecture"
    if ref.facts.get("model_type") != facts.get("model_type"):
        return None
    a, b = ref.facts.get("n_params_active") or 0, facts.get("n_params_active") or 0
    if not a or not b or max(a, b) / min(a, b) > 2.5:
        return None
    ra, rb = ref.facts.get("bits_per_weight"), facts.get("bits_per_weight")
    if ra is not None and rb is not None and abs(ra - rb) > 2.0:
        return None
    return "similar"


# A prediction's confidence rests on how much comparable measurement exists. Below these
# counts it is reported as LOW; HIGH is not reachable before download, because nothing has
# measured the file itself.
MIN_MEASURED_POINTS_FOR_MEDIUM = 5


def calibration_support(facts: dict[str, Any], refs: list[Ref]) -> dict[str, Any]:
    """How much measured evidence stands behind a prediction for this model: counted, not assumed."""
    same = [r for r in refs if r.facts.get("arch") == facts.get("arch")]
    comparable = [r for r in same if _ref_class(r, facts) is not None]
    return {"comparable_measurements": len(comparable),
            "distinct_models": len({r.label for r in comparable}),
            "same_architecture_measurements": len(same),
            "includes_documented_not_verified_runs": any("DOCUMENTED" in r.source for r in comparable),
            "distinct_hardware": 1}          # calibration is always from this computer only


def confidence_class(support: dict[str, Any]) -> tuple[str, str]:
    """(class, why) for a prediction given its calibration support."""
    n, models = support["comparable_measurements"], support["distinct_models"]
    if n == 0:
        return "NONE", "no measurement of a comparable model on this computer"
    if support["includes_documented_not_verified_runs"]:
        return "LOW", "rests partly on a documented run that is not a verified benchmark"
    if models < 2:
        return "LOW", "one measured model of this kind on this computer"
    if n < MIN_MEASURED_POINTS_FOR_MEDIUM:
        return "LOW", f"only {n} comparable measurements"
    return "MEDIUM", f"{n} measurements of {models} models of this kind on this computer"


RATIO_LIMIT = 25.0     # an analytical scaling outside this is not trusted


def calibrate(target_facts: dict[str, Any], placement: dict[str, Any], use_gpu: bool, cache_mib: float,
              occupancy: int, refs: list[Ref], lim: dict[str, Any]) -> dict[str, Any]:
    """Speed estimates for the target scaled from measurements of comparable models.

    Each usable reference is scaled by the ratio of the analytical cost of the target
    to the analytical cost of the reference's own measured configuration (or, when
    the hardware rates are unknown, by the ratio of per-token weight bytes).
    """
    out: dict[str, Any] = {"usable": 0, "decode": None, "prefill": None, "basis": None}
    tf = cost_facts(target_facts)
    t_dec = cm.decode_seconds(tf, placement, occupancy, lim, use_gpu=use_gpu, cache_mib=cache_mib)
    t_pre = cm.prefill_seconds(tf, placement, occupancy, lim, use_gpu=use_gpu)
    estimates: dict[str, list[tuple[float, str, str]]] = {"decode": [], "prefill": []}
    used: list[dict[str, Any]] = []
    target_bytes = sum((placement.get(k) or 0) for k in ("non_expert_gpu_mib", "non_expert_host_mib",
                                                          "expert_gpu_mib", "expert_host_mib"))
    frac = tf.get("expert_fraction_per_token") or 1.0
    target_active = (placement.get("non_expert_gpu_mib") or 0) + (placement.get("non_expert_host_mib") or 0) \
        + ((placement.get("expert_gpu_mib") or 0) + (placement.get("expert_host_mib") or 0)) * frac
    for ref in refs:
        rel = _ref_class(ref, target_facts)
        if rel is None or ref.backend_id != "llama.cpp":
            continue
        r_dec = cm.decode_seconds(cost_facts(ref.facts), ref.placement, ref.prompt_tokens or 4096, lim,
                                  use_gpu=ref.use_gpu, cache_mib=ref.cache_mib)
        r_pre = cm.prefill_seconds(cost_facts(ref.facts), ref.placement, ref.prompt_tokens or 1024, lim, use_gpu=ref.use_gpu)
        ref_bytes = sum((ref.placement.get(k) or 0) for k in ("non_expert_gpu_mib", "non_expert_host_mib",
                                                               "expert_gpu_mib", "expert_host_mib"))
        ref_active = (ref.placement.get("non_expert_gpu_mib") or 0) + (ref.placement.get("non_expert_host_mib") or 0) \
            + ((ref.placement.get("expert_gpu_mib") or 0) + (ref.placement.get("expert_host_mib") or 0)) * (cost_facts(ref.facts).get("expert_fraction_per_token") or 1.0)
        if ref.decode_tps and r_dec["seconds"][1] and t_dec["seconds"][1]:
            ratio = t_dec["seconds"][1] / r_dec["seconds"][1]
            if 1 / RATIO_LIMIT <= ratio <= RATIO_LIMIT:
                lo = ref.decode_low / ratio if ref.decode_low else None
                hi = ref.decode_high / ratio if ref.decode_high else None
                estimates["decode"].append((ref.decode_tps / ratio, rel, ref.source, lo, hi))
        elif ref.decode_tps and ref_active > 0 and target_active > 0:
            ratio = target_active / ref_active
            if 1 / RATIO_LIMIT <= ratio <= RATIO_LIMIT and rel == "same-architecture":
                estimates["decode"].append((ref.decode_tps / ratio, rel + "-by-bytes", ref.source, None, None))
        if ref.prefill_tps and ref.prefill_tps < 1e6 and r_pre["seconds"][1] and t_pre["seconds"][1] and ref.prompt_tokens:
            ratio = (t_pre["seconds"][1] / max(1, occupancy)) / (r_pre["seconds"][1] / ref.prompt_tokens)
            if 1 / RATIO_LIMIT <= ratio <= RATIO_LIMIT:
                estimates["prefill"].append((ref.prefill_tps / ratio, rel, ref.source, None, None))
        used.append({"label": ref.label, "relation": rel, "decode_tps": ref.decode_tps, "prefill_tps": ref.prefill_tps,
                     "source": ref.source})
    if not estimates["decode"]:
        return out
    same = [e for e in estimates["decode"] if e[1].startswith("same-architecture")]
    values = [e[0] for e in estimates["decode"]]
    documented = [e for e in estimates["decode"] if "documented" in e[2].lower()]
    by_bytes = any(e[1].endswith("-by-bytes") for e in estimates["decode"])
    low_conf = bool(documented) or by_bytes or not same or len(values) < 2         or (max(values) / max(min(values), 1e-9)) > 2.0
    spread = (0.5, 2.0) if low_conf else (0.75, 1.3)
    lows = [e[3] if e[3] is not None else e[0] * spread[0] for e in estimates["decode"]]
    highs = [e[4] if e[4] is not None else e[0] * spread[1] for e in estimates["decode"]]
    mid = statistics.median(values)
    out.update(
        usable=len(values), low_confidence=low_conf,
        decode={"low": round(min(lows), 2), "value": round(mid, 2), "high": round(max(highs), 2)},
        references=used[:8],
    )
    if estimates["prefill"]:
        pv = [e[0] for e in estimates["prefill"]]
        out["prefill"] = {"low": round(min(pv) * spread[0], 2), "value": round(statistics.median(pv), 2),
                          "high": round(max(pv) * spread[1], 2)}
    if documented and not same:
        out["basis"] = ("scaled from a documented run of the same architecture on this hardware that is not a "
                        "verified benchmark (it did not pass the correctness gate)")
    elif documented:
        out["basis"] = ("scaled from verified benchmarks and a documented (not benchmark-verified) run of the "
                        "same architecture on this hardware")
    elif same:
        out["basis"] = "scaled from a measured model of the same architecture on this hardware"
    else:
        out["basis"] = "scaled from a measured model of the same type and similar size on this hardware"
    return out


def verdict_of(best: dict[str, Any] | None, facts: dict[str, Any], *, arch_support: dict[str, Any],
               backend_available: bool, lim: dict[str, Any], decode: dict[str, Any] | None,
               is_projector: bool = False) -> dict[str, Any]:
    """Compatibility and expected performance, as one of the explicit verdict codes.

    NOT SUPPORTED is reserved for verified incompatibilities (not a language model; no
    placement fits the memory). Anything NIS could not establish is UNKNOWN.
    """
    if is_projector:
        return _verdict(V_NO_BACKEND, reasons=["this file is a vision projector, not a language model"])
    if not backend_available:
        return _verdict(V_UNKNOWN, reasons=[
            "the llama.cpp engine is not installed, so compatibility cannot be checked"])
    level = (arch_support or {}).get("level")
    if level == "unlisted":
        return _verdict(V_UNKNOWN, reasons=[
            f"the installed engine does not list architecture '{facts.get('arch')}' by name; "
            "it may still run — only trying it will tell"])
    if best is None:
        return _verdict(V_NO_MEMORY, reasons=[
            "no placement was found whose memory needs fit this computer's graphics memory and "
            "system memory"])
    mode = best["mode"]
    wp = best["plan"]["summary"].get("weight_placement") or {}
    host_mib = (wp.get("non_expert_host_mib") or 0) + (wp.get("expert_host_mib") or 0)
    high = (decode or {}).get("high")
    if best["feasibility"] == "SHARED_VRAM":
        spill = best.get("shared_spill_mib") or 0.0
        return _verdict(V_MEMORY_RISK, reasons=[
            f"about {spill:.0f} MiB would not fit the graphics card's own memory and would sit in "
            "Windows shared GPU memory (system RAM the GPU pages through)",
            "it runs, but paging can make it extremely slow — this is not the card running at full speed"])
    if best["feasibility"] == "FITS_WITH_RISK":
        return _verdict(V_MEMORY_RISK, reasons=[
            "it fits, but system memory is short right now — expect slow paging until other programs "
            "are closed"])
    if mode == "gpu":
        return _verdict(V_GOOD_FIT, reasons=[
            "every weight fits in the GPU's own memory, with room for the context"])
    if not lim.get("has_gpu") and mode == "cpu" and high is not None and high >= cm.MIN_TPS_FOR_GOOD:
        return _verdict(V_GOOD_FIT, reasons=[
            "no supported GPU was detected; the model runs on the CPU and is small enough to keep up"])
    if high is not None and high < cm.MIN_TPS_FOR_GOOD:
        return _verdict(V_SLOW, reasons=[
            f"even the optimistic estimate is below {cm.MIN_TPS_FOR_GOOD:g} tokens per second"])
    if high is None and (best.get("host_share") or 0) >= cm.HOST_SHARE_SLOW:
        return _verdict(V_SLOW, reasons=[
            "most of what the model reads for each token sits in system memory, which is far slower "
            "than the GPU"])
    if mode == "cpu":
        return _verdict(V_HYBRID, reasons=["no supported GPU was detected, so the model runs on the CPU"])
    return _verdict(V_HYBRID, reasons=[
        f"{MODE_LABELS.get(mode, mode)}: about {host_mib:.0f} MiB of weights stay in system memory"])


# --------------------------------------------------------------------------
# One file, fully analyzed
# --------------------------------------------------------------------------
def analyze(gg, facts: dict[str, Any], context_tokens: int, hw: dict[str, Any], lim: dict[str, Any], *,
            arch_support: dict[str, Any] | None, backend_available: bool, backend_build: str | int | None = None,
            refs: list[Ref] | None = None, is_projector: bool = False,
            max_context_search: bool = True) -> dict[str, Any]:
    """Best predicted configuration, memory needs, speed estimates and verdict for one file."""
    refs = refs or []
    has_gpu = bool(hw.get("vram_total_mib"))
    train_ctx = int(facts.get("context_length_train") or 0) or None
    # The requested context is analyzed as requested. Only the backend's own hard
    # allocation limit is a boundary here (Phase 15 B3): the trained context is a
    # quality statement, not a permission, and slow is information, not a prohibition.
    cap = MAX_CONTEXT
    ctx = max(MIN_CONTEXT, min(int(context_tokens), cap))
    out: dict[str, Any] = {
        "stage": "PREDICTED", "model_version": PREFLIGHT_MODEL_VERSION, "facts": facts,
        "requested_context_tokens": int(context_tokens), "context_tokens": ctx,
        "trained_context_tokens": train_ctx,
        "context_exceeds_trained": bool(train_ctx and ctx > train_ctx),
        "backend_id": "llama.cpp", "backend_build": backend_build,
        "arch_support": arch_support, "candidates": [], "best": None, "speed": None, "memory": None,
    }
    if int(context_tokens) > MAX_CONTEXT:
        # This ceiling is NIS's own offer limit (1,048,576 = 2^20), not a model or engine
        # maximum: say so wherever it is applied, so it never reads as a universal bound.
        out["context_cap_note"] = (
            f"NIS currently offers up to {MAX_CONTEXT:,} tokens per run (its own API limit — "
            "neither the model's trained maximum nor the engine's hard cap)")
    if is_projector or not backend_available or (arch_support or {}).get("level") == "unlisted":
        out.update(verdict=verdict_of(None, facts, arch_support=arch_support, backend_available=backend_available,
                                      lim=lim, decode=None, is_projector=is_projector))
        return out

    # Can anything be concluded about this file at all? A split model with shards missing
    # from the repository, or attention metadata the planner cannot read, is UNKNOWN —
    # which is not the same as "does not fit".
    probe = memory_plan(gg, _cfg(0, False, ("auto", "auto"), 0, 128, MIN_CONTEXT, 0, backend_build),
                        hw.get("vram_total_mib"), hw.get("vram_free_mib"), hw.get("ram_available_mib"), gpu_layers=0)
    if probe.get("feasibility") == "UNKNOWN":
        reasons = [w for w in (probe.get("warnings") or []) if "Automatic fit" not in w]
        if probe.get("limiting_factor") == "unknown_metadata":
            reasons.insert(0, "the file's metadata is incomplete, so its memory needs cannot be calculated "
                              "(for a split model, not every shard is in the repository)")
        out.update(feasibility="UNKNOWN", context_tokens=None, memory_floor=None,
                   verdict=_verdict(V_UNKNOWN, "INSUFFICIENT METADATA",
                                    reasons or ["the file's metadata is incomplete"]))
        return out

    cands = search(gg, facts, ctx, hw, lim, build=backend_build, has_gpu=has_gpu)
    requested_feasible = bool(cands)
    # The requested context does not fit any placement's memory budget. The analysis
    # STAYS at the requested context (Phase 15 B4: never silently shrink a selection);
    # the largest workable context becomes a *recommendation*, and the candidates shown
    # for the requested context are the paging-allowed placements with their risk stated.
    recommended_context_tokens: int | None = ctx if requested_feasible else None
    if not requested_feasible:
        for alt in (ctx // 2, ctx // 4, ctx // 8, MIN_CONTEXT):
            if alt < MIN_CONTEXT or alt >= ctx:
                continue
            if search(gg, facts, alt, hw, lim, build=backend_build, has_gpu=has_gpu):
                recommended_context_tokens = alt
                break
        # search()'s third pass already admits shared-memory (paging) placements when
        # nothing fits the card alone, so this call surfaces them at the requested context.
        cands = search(gg, facts, ctx, hw, lim, build=backend_build, has_gpu=has_gpu)
    if not cands:
        floor = memory_plan(gg, _cfg(0, False, ("auto", "auto"), 0, 128, MIN_CONTEXT, 0, backend_build),
                            hw.get("vram_total_mib"), hw.get("vram_free_mib"), hw.get("ram_available_mib"), gpu_layers=0)
        out["memory_floor"] = {"ram_mib": floor["summary"]["ram_required_mib"], "context_tokens": MIN_CONTEXT}
        out["recommended_context_tokens"] = recommended_context_tokens
        out["requested_context_feasible"] = False
        out.update(verdict=verdict_of(None, facts, arch_support=arch_support, backend_available=backend_available,
                                      lim=lim, decode=None))
        out["verdict"]["fit_evidence"] = {
            "graphics_memory_total_mib": hw.get("vram_total_mib"),
            "weights_and_minimum_context_mib": floor["summary"]["ram_required_mib"],
            "ram_budget_mib": hw.get("ram_available_mib"),
            "windows_shared_gpu_memory_mib": hw.get("shared_vram_mib"),
            "note": "needs more memory than the computer has; shared GPU memory cannot make up the difference"}
        out["verdict"]["reasons"].append(
            f"the weights alone need about {floor['summary']['ram_required_mib'] / 1024:.1f} GiB of memory")
        if recommended_context_tokens:
            out["verdict"]["reasons"].append(
                f"a context of about {recommended_context_tokens} tokens is the largest that fits — "
                "you can still try the requested one, but every placement will page")
        return out
    if not requested_feasible:
        out["context_paging_risk"] = (
            "no placement fits this context's memory budget; the placements below rely on Windows "
            "shared GPU memory (system RAM the GPU pages through) and will run far slower — "
            + (f"about {recommended_context_tokens} tokens is the largest context that fits without paging"
               if recommended_context_tokens else "no smaller context was found that fits"))
    out["recommended_context_tokens"] = recommended_context_tokens
    best = cands[0]
    out["context_tokens"] = ctx
    # Task 3 — when the best predicted placement avoids the scheduler weight-copy defect
    # (issue #32910) via a sub-cliff microbatch or --no-op-offload, say so and name the
    # cost: the candidate fits memory, but prompt processing pays for it.
    best_cfg = best["config"]
    if facts.get("looped") or str(facts.get("arch", "")).endswith("_loop"):
        ub = best_cfg.get("ubatch", 512)
        if isinstance(ub, int) and 0 < ub <= 28:
            out["scheduler_workaround"] = {
                "kind": "microbatch", "ubatch": ub,
                "note": (f"this placement is PREDICTED to fit memory by avoiding the scheduler's GiB-scale "
                         f"weight copies with a {ub}-token microbatch (issue #32910) — predicted, not "
                         "measured: the first real load confirms it. Prompt processing will be much "
                         "slower; decode speed is largely unaffected"),
            }
        elif "--no-op-offload" in (best_cfg.get("extra_args") or []):
            from .memory_plan import INKLING_NO_OP_OFFLOAD_PREFILL_NOTE
            out["scheduler_workaround"] = {"kind": "op-offload", "note": INKLING_NO_OP_OFFLOAD_PREFILL_NOTE}
    out["requested_context_feasible"] = requested_feasible
    if best["mode"] == "cpu" and has_gpu:
        # Only the CPU can hold this much context. Show what the GPU could hold instead.
        alt_ctx = ctx
        while alt_ctx >= MIN_CONTEXT * 2:
            alt_ctx //= 2
            alt = next((c for c in search(gg, facts, alt_ctx, hw, lim, build=backend_build, has_gpu=True)
                        if c["mode"] != "cpu"), None)
            if alt:
                out["gpu_context_alternative"] = {"context_tokens": alt_ctx, **_candidate_public(alt)}
                break
    if not max_context_search:
        out.update(best=_candidate_public(best),
                   verdict=verdict_of(best, facts, arch_support=arch_support, backend_available=backend_available,
                                      lim=lim, decode=cm.band_from_seconds(best["decode"]["seconds"])),
                   memory=_memory(best["plan"]))
        out["verdict"]["analytic_only"] = True      # brief pass: verdict from the analytical bound
        return out

    # Largest context this placement can hold: climb by doubling, then bisect. The
    # recommendation is bounded by the trained context — a *recommended* length must be
    # one the model was built for; larger ones stay selectable-and-experimental.
    def fits(c: int) -> dict[str, Any] | None:
        for cand in search(gg, facts, c, hw, lim, build=backend_build, has_gpu=has_gpu):
            if cand["mode"] == best["mode"]:
                return cand
        return None
    rec_cap = min(train_ctx or MAX_CONTEXT, MAX_CONTEXT)
    lo, best_at = ctx, best
    too_big = None
    while lo < rec_cap:
        nxt = min(rec_cap, lo * 2)
        got = fits(nxt)
        if got:
            lo, best_at = nxt, got
            continue
        too_big = nxt
        break
    if too_big is not None and too_big - lo > 1023:
        a, b = lo, too_big
        while b - a > 1023:
            mid = (a + b) // 2
            got = fits(mid)
            if got:
                a, best_at = mid, got
            else:
                b = mid
        lo = a
    out["max_context_tokens"] = lo if lo > ctx else None
    out["config_at_max_context"] = _public_config(best_at["config"]) if lo > ctx else None
    out["memory_at_max_context"] = _memory(best_at["plan"]) if lo > ctx else None

    # Speed: calibrated when a comparable measurement exists, otherwise analytical.
    cfg = best["config"]
    use_gpu = cfg["gpu_layers"] != 0
    wp = best["plan"]["summary"]["weight_placement"]
    placement = {**wp, "kv_bytes_per_token": best["plan"]["components"].get("kv_bytes_per_token")}
    cache = cfg["moe_cache_mib"] if cfg["cpu_moe"] else 0.0
    tf = cost_facts(facts)
    at_4096 = {
        "decode": cm.decode_seconds(tf, placement, 4096, lim, use_gpu=use_gpu, cache_mib=cache),
        "prefill": cm.prefill_seconds(tf, placement, 4096, lim, use_gpu=use_gpu),
    }
    if refs:
        cal = calibrate(facts, placement, use_gpu, cache, 4096, refs, lim)
    else:
        cal = {"usable": 0}
    analytic = {"decode": cm.band_from_seconds(at_4096["decode"]["seconds"]),
                "prefill": cm.band_from_seconds([s / 4096 if s is not None else None
                                                 for s in at_4096["prefill"]["seconds"]])}
    if cal.get("decode"):
        speed = {"decode": cal["decode"], "prefill": cal.get("prefill"),
                 "provenance": "CALIBRATED ESTIMATE", "low_confidence": cal["low_confidence"],
                 "basis": cal["basis"], "references": cal.get("references"), "usable_references": cal["usable"],
                 "analytic": analytic}
    elif analytic["decode"]["value"]:
        speed = {**analytic, "provenance": "ANALYTICAL ESTIMATE", "low_confidence": True,
                 "basis": "model structure and hardware limits (published GPU bandwidth, estimated memory "
                          "bandwidth); no comparable model has been measured on this computer",
                 "usable_references": 0}
    else:
        speed = {"decode": analytic["decode"], "prefill": analytic["prefill"], "provenance": "UNAVAILABLE",
                 "low_confidence": True,
                 "basis": "the hardware's memory bandwidth is not known and no comparable model has been "
                          "measured on this computer", "usable_references": 0}
    speed["kind"] = "PREDICTED"       # never measured: the file is not on this computer
    speed["interval_note"] = "the low-high band is a plausible range, not a guaranteed bound"
    speed["support"] = calibration_support(facts, refs)
    speed["confidence"], speed["confidence_reason"] = confidence_class(speed["support"])
    # Time to first token for a 4096-token prompt, from the prefill band.
    pre = speed["prefill"] or {}
    speed["ttft_seconds"] = ({"low": round(4096 / pre["high"], 2), "high": round(4096 / pre["low"], 2)}
                             if pre.get("low") and pre.get("high") else None)
    speed["prompt_tokens_basis"] = 4096

    # Configured context is not the same as filled context: show both.
    curve = []
    for occ in sorted({o for o in (1024, 4096, 16384, 65536, 262144) if o < ctx} | {ctx}):
        dec = cm.decode_seconds(tf, placement, occ, lim, use_gpu=use_gpu, cache_mib=cache)["seconds"]
        row = {"occupancy_tokens": occ, "analytic_decode": cm.band_from_seconds(dec)}
        if speed["provenance"] == "CALIBRATED ESTIMATE" and dec[1] and at_4096["decode"]["seconds"][1]:
            ratio = dec[1] / at_4096["decode"]["seconds"][1]
            row["decode"] = {k: (round(v / ratio, 2) if v is not None else None)
                             for k, v in speed["decode"].items()}
        curve.append(row)
    out.update(best=_candidate_public(best),
               verdict=verdict_of(best, facts, arch_support=arch_support, backend_available=backend_available,
                                  lim=lim, decode=speed["decode"]),
               speed=speed, memory=_memory(best["plan"]), context_curve=curve,
               occupancy_note="memory is reserved for the configured context; speed follows how much of it is "
                              "actually filled (see context_curve)")
    out["candidates"] = [_candidate_public(c) for c in cands[:8]]
    ab = best["plan"].get("architecture_compute_buffers")
    if ab:
        out["memory_evidence"] = {"class": ab.get("evidence"),
                                  "detail": ab.get("evidence_detail") or ab.get("provenance"),
                                  "compute_mib": ab.get("mib")}
    # A7 — MoE pre-download intelligence: the predicted expert-execution strategy, its
    # memory budgets and the honest caveat that active parameters are not dense parameters.
    if facts.get("is_moe"):
        try:
            from .moe_plan import moe_budgets, moe_facts
            moe = moe_facts(gg, facts)
            b = moe_budgets(best["plan"], cfg, moe.get("largest_expert_layer_bytes"))
            out["moe"] = {
                **{k: moe.get(k) for k in ("n_experts", "n_experts_active", "n_shared_experts",
                                           "routed_layers", "looped", "n_execution_slots",
                                           "expert_bytes_total", "shared_bytes_total",
                                           "expert_fraction_per_token")},
                "predicted_strategy": ("experts in system memory with a GPU cache"
                                       if cfg.get("cpu_moe") else "experts on the GPU"),
                "predicted_expert_cache_mib": cfg.get("moe_cache_mib") or 0,
                "predicted_cpu_share": cfg.get("moe_cache_cpu_share"),
                "budgets": b["budgets"], "budget_provenance": b["provenance"],
                "expectation_note": ("an MoE model trades more total parameters for fewer active ones; "
                                     "it does not run like a dense model of its active-parameter size — "
                                     "routing costs and cache misses are real"),
            }
            if cfg.get("cpu_moe") and (out["verdict"].get("reasons") or []):
                out["verdict"]["reasons"].append(
                    "experts run from system memory: expect routing and cache-miss costs, not "
                    "dense-model speed at this active size")
        except (KeyError, ValueError, TypeError):
            out["moe"] = {"available": False}
    return out


def _public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The configuration as runtime settings (Auto Optimize starts from it)."""
    out = {
        "context_tokens": cfg["context_tokens"], "gpu_layers": cfg["gpu_layers"], "cpu_moe": cfg["cpu_moe"],
        "moe_cache_mib": cfg["moe_cache_mib"], "moe_cache_cpu_share": cfg.get("moe_cache_cpu_share", 0.0),
        "kv_k": cfg["kv_k"], "kv_v": cfg["kv_v"], "flash_attn": cfg.get("flash_attn", "auto"),
        "ubatch": cfg["ubatch"], "parallel_slots": 1, "threads": cfg.get("threads"),
    }
    if cfg.get("extra_args"):
        out["extra_args"] = list(cfg["extra_args"])      # shown, never seeded into Auto Optimize
    return out


def _reserves(cfg: dict[str, Any]) -> dict[str, Any]:
    """Memory NIS keeps free on each side for the system and other programs, and what (if
    anything) the placement expects to page through Windows shared GPU memory."""
    return {"vram_reserve_mib": cfg.get("vram_reserve_mib", DEFAULT_RESERVE_MIB),
            "ram_reserve_mib": cfg.get("ram_reserve_mib", 512),
            "windows_shared_gpu_memory_mib": cfg.get("shared_vram") or 0}


def _memory(plan: dict[str, Any]) -> dict[str, Any]:
    """What the engine would ask for, split into what it is — not one "VRAM" number.

    The reservation a placement requests is not the same as what stays physically resident
    on the card: under WDDM the driver may page part of it into Windows shared GPU memory.
    """
    s, c = plan["summary"], plan["components"]
    return {
        "requested_vram_without_reserve_mib": s.get("vram_required_without_reserve_mib"),
        "gpu_resident_weights_mib": round((s.get("weight_placement") or {}).get("non_expert_gpu_mib", 0)
                                          + (s.get("weight_placement") or {}).get("expert_gpu_mib", 0), 1),
        "host_weights_mib": round((s.get("weight_placement") or {}).get("non_expert_host_mib", 0)
                                  + (s.get("weight_placement") or {}).get("expert_host_mib", 0), 1),
        "host_kv_mib": c.get("kv_host_ram_mib", 0), "host_compute_mib": c.get("compute_buffers_ram_mib", 0),
        "expert_cache_mib": c.get("expert_cache_vram_mib", 0),"vram_mib": s.get("vram_required_mib"), "vram_without_reserve_mib": s.get("vram_required_without_reserve_mib"),
            "ram_mib": s.get("ram_required_mib"), "kv_mib": s.get("kv_mib"),
            "compute_buffers_mib": c.get("compute_buffers_mib_heuristic"),
            "weight_placement": s.get("weight_placement"), "limiting_factor": plan.get("limiting_factor"),
            "feasibility": plan.get("feasibility"), "provenance": "CALCULATED(tensor directory x placement rules; compute buffers estimated)"}


def _candidate_public(c: dict[str, Any]) -> dict[str, Any]:
    wp = (c["plan"]["summary"].get("weight_placement") or {})
    if c.get("config", {}).get("threads") is None and c.get("cpu_threads"):
        c["config"] = {**c["config"], "threads": c["cpu_threads"]}
    return {"mode": c["mode"], "label": MODE_LABELS.get(c["mode"], c["mode"]), "feasibility": c["feasibility"],
            "tight": c.get("tight", False), "config": _public_config(c["config"]),
            "shared_spill_mib": round(c.get("shared_spill_mib") or 0.0, 1), "reserves": _reserves(c["config"]),
            "vram_mib": c["vram_mib"], "ram_mib": c["ram_mib"],
            "decode_tps": cm.band_from_seconds(c["decode"]["seconds"]), "host_share": c.get("host_share"),
            "on_gpu_mib": (wp.get("non_expert_gpu_mib") or 0) + (wp.get("expert_gpu_mib") or 0),
            "in_ram_mib": (wp.get("non_expert_host_mib") or 0) + (wp.get("expert_host_mib") or 0)}


# --------------------------------------------------------------------------
# Choosing among the quantizations of a model
# --------------------------------------------------------------------------
VERDICT_RANK = {"GOOD FIT": 0, "HYBRID": 1, "SLOW EXPECTED": 2, "PAGING EXPECTED": 3, "UNKNOWN": 4,
               "INSUFFICIENT METADATA": 4, "NOT SUPPORTED": 5}


def _file_size(v: dict[str, Any]) -> int:
    return int(v.get("size") or v.get("size_bytes") or 0)


def recommend_variant(variants: list[dict[str, Any]]) -> dict[str, Any]:
    """The file to download for a balanced objective: best quality among the variants
    that run well; speed is never the only reason to pick a lower-quality file.

    ``variants``: one dict per file with name, size (or size_bytes), bpw, verdict.
    """
    def rank(v: dict[str, Any]) -> tuple:
        return (VERDICT_RANK.get(v.get("verdict"), 3), -_file_size(v))

    good = sorted([v for v in variants if v.get("verdict") == "GOOD FIT"], key=rank)
    pool, why = good, "the highest-quality version that fits entirely in the GPU"
    if not good:
        hybrid = [v for v in variants if v.get("verdict") == "HYBRID"]
        pool = sorted([v for v in hybrid if (v.get("bpw") or 99) <= HYBRID_MAX_BPW], key=rank)
        why = "a standard-quality version that runs with some weights in system memory (larger files only add memory pressure)"
        if not pool and hybrid:
            pool, why = sorted(hybrid, key=rank), "the smallest version that fits; all versions need system memory"
    if not pool:
        slow = [v for v in variants if v.get("verdict") == "SLOW EXPECTED"]
        pool = sorted([v for v in slow if (v.get("bpw") or 99) <= SLOW_MAX_BPW], key=rank)
        why = "a standard-quality version; every version will be slow on this computer"
        if not pool and slow:
            pool, why = sorted(slow, key=rank), "every version will be slow on this computer"
    if not pool:
        paging = sorted([v for v in variants if v.get("verdict") == "PAGING EXPECTED"], key=rank)
        pool = sorted([v for v in paging if (v.get("bpw") or 99) <= SLOW_MAX_BPW], key=rank)
        why = "a standard-quality version that runs by paging; every version needs more memory than is free"
        if not pool and paging:
            pool, why = paging[:1], "the only version that runs at all, and only by paging"
    if not pool:
        insufficient = [v for v in variants if v.get("verdict") == "INSUFFICIENT METADATA"]
        if insufficient and len(insufficient) == len([v for v in variants if v.get("verdict")]):
            # Nothing can be said about any file: recommending one would invite a download
            # of something that may be incomplete.
            return {"variant": None, "confidence": "LOW",
                    "reason": "not enough is known about this repository's files to recommend a version"}
        unknown = sorted([v for v in variants if v.get("verdict") in ("UNKNOWN", "INSUFFICIENT METADATA")], key=rank)
        if unknown:
            return {"variant": unknown[0], "reason": "not enough information to compare versions; the largest is listed first", "confidence": "LOW"}
        return {"variant": None, "reason": "no version of this model can run on this computer", "confidence": "HIGH"}
    pick = pool[0]
    return {"variant": pick, "reason": why, "confidence": "MEDIUM" if pick.get("verdict") == "GOOD FIT" else "LOW"}


def context_options(train_ctx: int | None, max_context: int | None, requested: int) -> list[dict[str, Any]]:
    """Context lengths offered before download — every one of them selectable.

    Three different questions, never merged into one flag (spec Phase 15 B2):

    - **selectable** (``offered``): the user may choose it. Everything up to the
      backend's hard limit is offered; a slow prediction is information, not a
      prohibition.
    - **recommended** (``recommended``): NIS predicts it gives a practical
      experience here (memory-feasible with some placement).
    - **verified**: never True before download — the model is not on this
      computer yet, so nothing can have been demonstrated.

    Lengths beyond the model's trained context are offered as an explicitly
    marked experimental override: llama.cpp accepts ``-c`` beyond
    ``n_ctx_train`` (the extension mechanism), but quality beyond the trained
    range is not guaranteed. No RoPE scaling is enabled implicitly — ever.
    """
    cap = min(train_ctx or MAX_CONTEXT, MAX_CONTEXT)
    options = []
    for c in sorted(set(CONTEXT_CHOICES) | {requested}):
        if c < MIN_CONTEXT:
            continue
        if c > cap:
            if train_ctx:
                options.append({"tokens": c, "feasible": False, "offered": True, "verified": False,
                                "recommended": False, "experimental": True,
                                "reason": f"beyond the model's trained context ({train_ctx} tokens): "
                                          "experimental — quality past the trained range is not guaranteed"})
            continue
        recommended = max_context is not None and c <= max_context
        if recommended:
            options.append({"tokens": c, "feasible": True, "offered": True, "verified": False,
                            "recommended": True})
        else:
            options.append({"tokens": c, "feasible": False, "offered": True, "verified": False,
                            "recommended": False,
                            "reason": "predicted not to fit in memory with any placement tried — it "
                                      "would page and run far slower"})
    return options
