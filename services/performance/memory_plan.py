"""Memory planner: structured, provenance-labeled estimates from real metadata.

KV math uses the file's own architecture metadata (GQA, per-layer kv heads,
key/value lengths, sliding-window pattern) — never a naive
``n_layers*head_dim*2`` formula. Weight placement follows the pinned loader's
rule: ``-ngl N`` puts the last N layers on the GPU *counting the output layer
as one of them* (src/llama-model.cpp at e300919cc, "offloaded N/M layers").

Every number carries where it came from. Nothing here is a measurement: the
backend's own load report (``backends.placement``) is the measured view.
"""
from __future__ import annotations

import re
from typing import Any

from ..models.gguf import EXPERT_TENSOR_MARKERS, GgufModel, _parts, architecture_summary, expert_memory_split

MIB = 1048576
# Stored bytes per element per llama.cpp block layouts (stable since 2023).
KV_BYTES_PER_ELEM = {"auto": 2.0, "f16": 2.0, "bf16": 2.0, "f32": 4.0, "q8_0": 1.0625, "q4_0": 0.5625,
                     "q4_1": 0.625, "q5_0": 0.6875, "q5_1": 0.75, "iq4_nl": 0.5625, "f8_e4m3": 1.0}
DEFAULT_VRAM_RESERVE_MIB = 1024   # WDDM desktop holdback
DEFAULT_RAM_RESERVE_MIB = 512
_BLK = re.compile(r"^blk\.(\d+)\.")


# --------------------------------------------------------------------------
# Inkling 2 looped transformer (24 physical blocks -> 48 execution slots)
# --------------------------------------------------------------------------
def inkling_slots(gg: GgufModel) -> list[int]:
    """Physical weight index for each b12631 Inkling 2 loop state slot."""
    arch = "inkling2_loop"
    blocks = gg.kv[f"{arch}.block_count"]
    start, end, count = (gg.kv[f"{arch}.loop.{key}"] for key in ("start", "end", "count"))
    if not 0 < start < end <= blocks or not 1 <= count or blocks + (end-start)*(count-1) > 4096:
        raise ValueError("invalid Inkling loop metadata")
    return list(range(blocks)) + list(range(start, end)) * (count - 1)


def inkling_weights(gg: GgufModel, ngl: int, config: dict) -> dict:
    """Preferred weight buffers before op support, overrides, allocation and caching."""
    slots = len(inkling_slots(gg))
    first = max(0, slots + 1 - ngl)
    # Tensor-override residency (-ot regex=CPU): the physical blocks whose expert weights
    # the command places in host memory, independent of the layer rule and --n-cpu-moe.
    override_blocks = {int(b) for b in (config.get("cpu_expert_blocks") or [])}
    totals = dict(shared_gpu=0, shared_host=0, expert_gpu=0, expert_host=0)
    for tensor in gg.tensors.values():
        parts = tensor.name.split(".")
        if parts[0] == "blk":
            index = int(parts[1])
        elif parts[0] in {"output", "output_norm", "output_res_query"}:
            index = slots
        elif parts[0] == "token_embd_norm":
            index = 0
        elif parts[0] == "token_embd":
            index = -1
        else:
            raise ValueError(f"unclassified Inkling tensor {tensor.name}")
        expert = bool(EXPERT_TENSOR_MARKERS.intersection(parts))
        host_override = expert and (config.get("cpu_moe") or index < (config.get("n_cpu_moe") or 0)
                                    or index in override_blocks)
        gpu = index >= first and not host_override
        totals[("expert" if expert else "shared") + ("_gpu" if gpu else "_host")] += tensor.stored_bytes
    return {"state_slots": slots, "first_gpu_slot": first if ngl > 0 else None,
            "preferred_weight_bytes": totals}


# --------------------------------------------------------------------------
# Attention geometry and KV
# --------------------------------------------------------------------------
def _per_layer(value: Any, index: int) -> Any:
    return value[index] if isinstance(value, list) and index < len(value) else value


# Layer-count bound shared with the header format module (re-exported for tests).
from ..models.gguf import MAX_MODEL_BLOCKS  # noqa: E402

MAX_KV_DIMENSION = 65536


def _bounded_int(value, limit: int, minimum: int = 1):
    """``value`` as an int within [minimum, limit]; None for anything else (junk, out of
    range, bool). Never raises."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = int(value)
    return v if minimum <= v <= limit else None


def attention_slots(gg: GgufModel) -> list[dict[str, Any]] | None:
    """One entry per KV-holding execution slot, in execution order.

    Every declared dimension is validated before use. A header that declares an absurd
    layer count or junk dimensions yields None (metadata insufficient) instead of a huge
    expansion or an exception: the planner then reports UNKNOWN, never a fabricated fit.
    """
    kv = gg.kv
    arch = kv.get("general.architecture")
    if not arch:
        return None
    n_blocks = kv.get(f"{arch}.block_count")
    if n_blocks is None:
        return None
    n_blocks = _bounded_int(n_blocks, MAX_MODEL_BLOCKS)
    if n_blocks is None:
        return None
    if arch == "inkling2_loop":
        indices = inkling_slots(gg)
    else:
        indices = list(range(n_blocks))
    window = kv.get(f"{arch}.attention.sliding_window")
    layer_types = kv.get(f"{arch}.attention.layer_types")
    pattern = kv.get(f"{arch}.attention.sliding_window_pattern")
    known = window is not None and (isinstance(layer_types, list) or isinstance(pattern, (list, int))
                                    or kv.get(f"{arch}.attention.swa_layer_count") is not None)

    def sliding(block: int) -> bool:
        if isinstance(layer_types, list) and block < len(layer_types):
            return "sliding" in str(layer_types[block]).lower() or "local" in str(layer_types[block]).lower()
        if isinstance(pattern, list) and block < len(pattern):
            return bool(pattern[block])
        if isinstance(pattern, int) and pattern > 0:
            # gemma-style: `sliding_window_pattern = N` means N of every N+1 blocks are local
            return block % (pattern + 1) != pattern
        repeat = kv.get(f"{arch}.attention.swa_layer_count")
        if repeat:
            return (block + 1) % int(repeat) != 0   # every N-th block is full attention
        return window is not None   # a window is declared but no pattern: assume every layer

    slots = []
    for block in indices:
        heads = _bounded_int(_per_layer(kv.get(f"{arch}.attention.head_count_kv"), block), MAX_KV_DIMENSION)
        klen = _bounded_int(_per_layer(kv.get(f"{arch}.attention.key_length"), block), MAX_KV_DIMENSION)
        vlen = _bounded_int(_per_layer(kv.get(f"{arch}.attention.value_length"), block), MAX_KV_DIMENSION)
        is_sliding = window is not None and sliding(block)
        if is_sliding:
            klen = _bounded_int(kv.get(f"{arch}.attention.key_length_swa"), MAX_KV_DIMENSION, minimum=0) or klen
            vlen = _bounded_int(kv.get(f"{arch}.attention.value_length_swa"), MAX_KV_DIMENSION, minimum=0) or vlen
        if heads is None or klen is None or vlen is None:
            return None
        bounded_window = _bounded_int(window, MAX_MODEL_BLOCKS, minimum=0)
        slots.append({"block": block, "kv_heads": heads, "k_len": klen, "v_len": vlen,
                      "window": bounded_window if is_sliding else None})
    return {"slots": slots, "window_pattern_known": known}


def kv_bytes_per_token(gg: GgufModel, kv_k: str = "auto", kv_v: str = "auto") -> dict[str, Any] | None:
    """KV bytes per token from the model's own metadata. None if metadata lacks facts."""
    geom = attention_slots(gg)
    if geom is None:
        return None
    slots = geom["slots"]

    def elem_bytes(dtype: str) -> float:
        return KV_BYTES_PER_ELEM.get(str(dtype).lower(), 2.0)

    bk, bv = elem_bytes(kv_k), elem_bytes(kv_v)
    per_layer = [s["kv_heads"] * (s["k_len"] * bk + s["v_len"] * bv) for s in slots]
    arch = gg.kv.get("general.architecture")
    query_heads = gg.kv.get(f"{arch}.attention.head_count")
    is_gqa = len({s["kv_heads"] for s in slots}) > 1 or any(
        s["kv_heads"] != _per_layer(query_heads, s["block"]) for s in slots)
    return {
        "bytes_per_token_full_attention": sum(per_layer),
        "bytes_per_layer": per_layer,
        "layer_windows": [s["window"] for s in slots],
        "n_kv_layers": len(slots),
        "sliding_layers": sum(1 for s in slots if s["window"]),
        "full_attention_layers": sum(1 for s in slots if not s["window"]),
        "window_pattern_known": geom["window_pattern_known"],
        "gqa": bool(is_gqa),
        "sliding_window": next((s["window"] for s in slots if s["window"]), None),
        "k_len": slots[0]["k_len"], "v_len": slots[0]["v_len"],
        "dtype_k": kv_k, "dtype_v": kv_v,
        "provenance": "exact-from-metadata",
    }


def kv_bytes_for_context(kvinfo: dict[str, Any], context_tokens: int) -> dict[str, Any]:
    """KV bytes for a context pool of ``context_tokens``.

    Sliding-window layers only ever hold ``window`` tokens per sequence, so with
    the backend's default reduced SWA cache their share stops growing at the
    window. The full-attention bound is kept alongside for comparison; allocator
    padding is not modeled.
    """
    ctx = max(int(context_tokens), 1)
    full = kvinfo["bytes_per_token_full_attention"] * ctx
    capped_layers = [per_token * (min(ctx, window) if window else ctx)
                     for per_token, window in zip(kvinfo["bytes_per_layer"], kvinfo["layer_windows"])]
    capped = sum(capped_layers)
    use_capped = kvinfo.get("window_pattern_known", False)
    return {
        "bytes": capped if use_capped else full,
        "bytes_by_slot": capped_layers if use_capped else [n * ctx for n in kvinfo["bytes_per_layer"]],
        "full_attention_bound_bytes": full,
        "swa_capped_bytes": capped,
        "uses_swa_cap": bool(use_capped and capped < full),
        "provenance": ("CALCULATED(metadata formula; sliding-window layers capped at their window; "
                       "allocator padding not modeled)" if use_capped and capped < full else
                       "CALCULATED(metadata formula; full preallocation assumed)"),
    }


# --------------------------------------------------------------------------
# Weight placement for ordinary (non-looped) architectures
# --------------------------------------------------------------------------
def first_gpu_block(n_blocks: int, ngl: int | None) -> int:
    """Index of the first block on the GPU. ``-ngl N`` counts the output layer as one."""
    if ngl is None:
        return 0   # auto-fit: caller decides how to present it
    return max(0, n_blocks + 1 - min(int(ngl), n_blocks + 1))


def _layer_totals(gg: GgufModel) -> dict[str, Any]:
    """Per-layer weight totals of one model, computed once.

    Every tensor is put at a layer index (blocks at their own, the embedding at 0, other
    global weights after the last block) and summed per index for shared and expert
    weights separately, with running totals. A placement then needs two lookups instead
    of a walk over every tensor, which matters because a candidate search asks for
    dozens of placements of the same model.
    """
    cached = gg.__dict__.get("_layer_totals")
    if cached is not None and cached["n"] == len(gg.tensors):
        return cached
    summary = architecture_summary(gg.kv)
    n_blocks = summary["block_count"] or 0
    layers: list[int] = []
    shared = [0] * (n_blocks + 2)
    expert = [0] * (n_blocks + 2)
    unstructured = 0
    for tensor in gg.tensors.values():
        parts = _parts(tensor)
        is_expert = bool(EXPERT_TENSOR_MARKERS.intersection(parts))
        m = _BLK.match(tensor.name)
        if m:
            index = min(int(m[1]), n_blocks) if n_blocks else 0
        elif parts[0].startswith("token_embd"):
            index = 0
        else:
            index = n_blocks
            if parts[0] not in {"output", "output_norm"}:
                unstructured += 1
        if n_blocks:
            index = min(index, n_blocks)
        target = expert if is_expert else shared
        target[index] += tensor.stored_bytes
        layers.append(index)
    totals = {"n": len(gg.tensors), "n_blocks": n_blocks, "shared": shared, "expert": expert,
              "unstructured": unstructured}
    gg._layer_totals = totals
    return totals


def generic_weight_bytes(gg: GgufModel, ngl: int | None, config: dict) -> dict[str, Any]:
    """Exact stored bytes per (expert/shared x GPU/host) for a non-looped model.

    Block tensors follow their block's device; the token embedding follows
    block 0; other global tensors follow the output layer.
    """
    totals = _layer_totals(gg)
    n_blocks = totals["n_blocks"]
    first = first_gpu_block(n_blocks, ngl)
    output_on_gpu = ngl is None or int(ngl) >= 1
    shared, expert = totals["shared"], totals["expert"]

    def below(table: list[int], index: int) -> int:
        return sum(table[:index + 1]) if index >= 0 else 0

    shared_gpu = sum(shared) - below(shared, first - 1)
    # --cpu-moe keeps every expert on the host whatever the layer rule says; --n-cpu-moe N
    # keeps the experts of the first N blocks on the host. A tensor override (-ot regex=CPU)
    # is the most exact rule: exactly the named physical blocks' expert tensors go to the
    # host, whatever the layer rule and the other knobs say.
    n_cpu = int(config.get("n_cpu_moe") or 0)
    first_expert = max(first, min(n_cpu, n_blocks)) if n_cpu else first
    if config.get("cpu_moe"):
        first_expert = n_blocks + 1
    expert_gpu = sum(expert) - below(expert, first_expert - 1)
    override_blocks = {int(b) for b in (config.get("cpu_expert_blocks") or []) if 0 <= int(b) < n_blocks}
    if override_blocks:
        expert_gpu -= sum(expert[b] for b in override_blocks)
    if not output_on_gpu:                      # the output layer's own weights
        shared_gpu -= shared[n_blocks]
        expert_gpu -= expert[n_blocks]
    totals_out = dict(shared_gpu=shared_gpu, shared_host=sum(shared) - shared_gpu,
                      expert_gpu=expert_gpu, expert_host=sum(expert) - expert_gpu)
    totals_out["exact"] = totals["unstructured"] == 0
    return totals_out

def compute_buffer_heuristic(n_embd: float, ubatch: int, vocab: int | None) -> tuple[float, list[str]]:
    """Attention/MLP scratch plus the logits buffer. Low confidence by design."""
    activations = (ubatch * n_embd * 4 * 2) / MIB * 3.0
    logits = (vocab * ubatch * 4) / MIB if vocab else 0.0
    parts = [f"activation scratch ≈ ubatch×n_embd ({activations:.0f} MiB)"]
    if logits:
        parts.append(f"logits buffer ≈ vocab×ubatch×4B ({logits:.0f} MiB)")
    return max(64.0, activations + logits), parts


# --------------------------------------------------------------------------
# Architecture-specific compute buffers
# --------------------------------------------------------------------------
# Evidence classes for every allocation estimate, in descending reliability. A number's
# class travels with it everywhere the planner reports it, so a prediction can never
# read as a measurement (follow-up: audit of prediction confidence).
EVIDENCE_MEASURED_LOCAL = "MEASURED_LOCAL"        # a load report from THIS machine and THIS backend binary
EVIDENCE_MEASURED_UPSTREAM = "MEASURED_UPSTREAM"  # an independent upstream report: other machines, same architecture era
EVIDENCE_ANALYTICAL = "ANALYTICAL"                # derived from THIS file's own tensor bytes + an upstream-explained mechanism
EVIDENCE_HEURISTIC = "HEURISTIC"                  # generic estimate, or unknown on this path
# What the historical 7.6 GiB actually is (follow-up investigation, 2026-11-28):
#
# Upstream issue #32910 traced the dominant term to `ggml_backend_sched_split_graph`
# (ggml-backend.cpp): device-side copies of HOST-resident weights are cached globally
# per (tensor, backend) and live for the whole graph. A looped graph visits the same
# physical blocks once per pass, so every pass re-issues the copy and ALL device copies
# coexist: for Inkling 2, 12 loop blocks x ~587 MiB ≈ 7,046 MiB — measured here as a
# 7,607.91 MiB total compute buffer at 4K/ub 512 on b12631 (the remainder is the
# genuine graph/attention workspace). This is a scheduler implementation defect, not
# an 8 GB hardware limit, and it is configuration-dependent:
#
#   - `-ub 28` or lower avoids the copy path entirely: compute drops to ~56 MiB
#     (discussion #33148; the cliff sits between ub 28 and 29 on CUDA, 31/32 on ROCm).
#     Prompt processing pays for it (a 28-token microbatch).
#   - `--no-op-offload` avoids it too (host ops stay on the host); upstream measured
#     44 t/s prefill vs 300 t/s with the (unmerged) scheduler patch at -ub 2048.
#   - No upstream fix is merged as of 2026-11-28 (issue #32910: patch proposed, PR
#     requested by a maintainer, none opened) — so every official build to date
#     carries the defect, b12823 included.
INKLING_ATTENTION_BIAS_FLOOR_MIB = 7100.0
INKLING_ATTENTION_BIAS_SLOPE_MIB_PER_1K_CTX = 96.6
INKLING_MEASURED_COMPUTE_ANCHOR_MIB = 7607.91   # local load report, b12631, 4K, ub 512
INKLING_SCHED_UB_THRESHOLD = {"cuda": 29, "rocm": 32}
INKLING_UB28_COMPUTE_MEASURED_MIB = 56.0
INKLING_NO_OP_OFFLOAD_PREFILL_NOTE = ("--no-op-offload avoids the scheduler copies but runs the "
                                      "host operations on the CPU: upstream measured 44 tok/s prefill vs "
                                      "300 with the (unmerged) scheduler patch at -ub 2048 (issue #32910)")
# First build containing a merged, reviewed scheduler fix. None = none exists: the term
# is charged for every current official build. Set only from a reviewed upstream patch.
INKLING_SCHED_FIXED_MIN_BUILD: int | None = None
# Graph-side compact attention bias (PR #32740 GGML op merged; inkling2 graph change
# #32883/#33063/#33065 unmerged at the 2026-11-25 check). Separate from the scheduler
# defect; both must be off before the floor disappears.
INKLING_BIAS_FIX_MIN_BUILD: int | None = None


def _build_number(build: str | int | None) -> int | None:
    try:
        return int(str(build).lstrip("b"))
    except (ValueError, TypeError):
        return None


def inkling_attention_fix_present(build: str | int | None) -> bool:
    """Whether the engine build is known to contain either Inkling memory fix.

    False unless the build number is known to be at least the first fixed build for the
    scheduler copies (``INKLING_SCHED_FIXED_MIN_BUILD``) or for the graph-side attention
    bias (``INKLING_BIAS_FIX_MIN_BUILD``). An unknown build is False: the floor is
    charged rather than assumed away.
    """
    n = _build_number(build)
    if n is None:
        return False
    for gate in (INKLING_SCHED_FIXED_MIN_BUILD, INKLING_BIAS_FIX_MIN_BUILD):
        if gate is not None and n >= gate:
            return True
    return False


def inkling_scheduler_copy_state(arch: str | None, ubatch: int, build: str | int | None,
                                 op_offload: str | None = "on") -> dict[str, Any]:
    """Whether the scheduler weight-copy PATH is taken for THIS run, and why (or why not).

    Purely about the execution path: host operations offloaded to the device (the
    default) and a microbatch above the documented cliff (ub 28 CUDA / 31 ROCm) take
    the copy path. Whether the build could avoid the term via a merged fix is decided
    separately by ``inkling_attention_fix_present``. Every branch names its evidence.
    """
    if arch != "inkling2_loop":
        return {"applies": False, "reason": "not a looped architecture"}
    if op_offload == "off":
        return {"applies": False, "avoided": True,
                "reason": "--no-op-offload: host operations stay on the host, so the sched never copies "
                          "their weights to the device (size unmeasured; prefill pays, see note)"}
    threshold = INKLING_SCHED_UB_THRESHOLD["cuda"]     # b12631 is the CUDA build
    if ubatch and ubatch < threshold:
        return {"applies": False, "avoided": True,
                "reason": f"-ub {ubatch} is below the documented copy-path cliff (ub 28 CUDA / 31 ROCm): "
                          f"compute ~{INKLING_UB28_COMPUTE_MEASURED_MIB:.0f} MiB instead of GiB "
                          "(discussion #33148); prompt processing is much slower at this microbatch"}
    return {"applies": True,
            "reason": f"op-offload is on and ub {ubatch} is above the cliff: every pass over the loop "
                      "re-issues the device copy of host-resident weights and all copies coexist "
                      f"(issue #32910; build {_build_number(build) or 'unknown'} predates any merged fix)"}


def _inkling_repeated_host_mib(gg: GgufModel, config: dict[str, Any], first_gpu_slot: int | None) -> float:
    """Host-resident tensor bytes of the blocks the loop visits more than once.

    These are exactly the weights the scheduler would copy to the device once per pass
    with all copies coexisting (issue #32910) — the term the planner models from the
    file's own tensor bytes instead of assuming a constant floor.
    """
    slots = inkling_slots(gg)
    counts: dict[int, int] = {}
    for s in slots:
        counts[s] = counts.get(s, 0) + 1
    repeated = {b for b, c in counts.items() if c > 1}
    override_blocks = {int(b) for b in (config.get("cpu_expert_blocks") or [])}
    total = 0
    for tensor in gg.tensors.values():
        parts = tensor.name.split(".")
        if parts[0] != "blk" or not parts[1].isdigit() or int(parts[1]) not in repeated:
            continue
        index = int(parts[1])
        expert = bool(EXPERT_TENSOR_MARKERS.intersection(parts))
        host = (expert and (config.get("cpu_moe") or index < (config.get("n_cpu_moe") or 0)
                            or index in override_blocks))             or (first_gpu_slot is not None and index < first_gpu_slot)
        if host:
            total += tensor.stored_bytes
    return total / MIB




def _cliff_matches(mc: dict[str, Any] | None, build: str | int | None, context_tokens: int) -> bool:
    """A measured-cliff record applies only to the same build and the same context bracket.

    Evidence from another backend build or another context is a different allocation
    regime; it is never silently reused.
    """
    if not mc:
        return False
    same_build = _build_number(mc.get("backend_build")) == _build_number(build)
    same_ctx = int(mc.get("context_tokens") or 0) == int(context_tokens)
    return bool(same_build and same_ctx and mc.get("detected") is True)

def architecture_compute_buffers(arch: str | None, context_tokens: int, ubatch: int,
                                 build: str | int | None = None, op_offload: str | None = "on",
                                 host_repeated_mib: float | None = None,
                                 measured_cliff: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Compute-buffer terms that only some architectures need — build- and path-specific.

    For ``inkling2_loop`` the dominant historical term is the scheduler's device-side
    copies of host-resident weights reused across loop passes (issue #32910), not a
    fixed architecture property. It is charged only along the execution path that
    produces it; the avoided paths charge their own (much smaller, differently
    evidenced) numbers and carry the prefill-penalty warning instead.
    """
    if arch != "inkling2_loop":
        return None
    state = inkling_scheduler_copy_state(arch, ubatch, build, op_offload)
    if inkling_attention_fix_present(build):
        return {"applies": False, "mib": 0.0, "build": build, "path": state,
                "evidence": EVIDENCE_HEURISTIC,
                "provenance": "CALCULATED(engine build contains a merged fix for this term; "
                              "charged only on builds that predate it)"}
    # A load-measured cliff record from THIS machine (the allocation probe) overrides the
    # model: its numbers are this backend's own, at this context, on this build.
    mc = measured_cliff if _cliff_matches(measured_cliff, build, context_tokens) else None
    if mc:
        below = bool(ubatch) and ubatch <= int(mc["below_ubatch"])
        mib = mc.get("below_compute_mib") if below else mc.get("above_compute_mib")
        note = None
        if mib is None:
            # The high side failed to allocate (OOM): no number exists there. Charge the
            # nearest measured point and say plainly what the number is.
            pts = [p for p in (mc.get("points") or []) if p.get("compute_mib") is not None]
            if not pts:
                mc = None                      # nothing usable; fall through to the predicted model
            else:
                nearest = min(pts, key=lambda p: abs(p["ubatch"] - (ubatch or 0)))
                mib = float(nearest["compute_mib"])
                note = (f"microbatch {mc['above_ubatch']} failed to allocate on this machine, so the "
                        f"high side has no measured size; the nearest measured point "
                        f"(ub {nearest['ubatch']}: {mib:.0f} MiB) is charged until a load reports this "
                        "configuration's real reservation")
        if mc:
            if mc.get("above_compute_mib") is not None:
                numbers = (f"compute {float(mc['above_compute_mib']):.0f} MiB at ub {mc['above_ubatch']} vs "
                           f"{float(mc['below_compute_mib']):.0f} MiB at ub {mc['below_ubatch']}, ")
            else:
                numbers = f"ub {mc['below_ubatch']} loaded at {float(mc['below_compute_mib']):.0f} MiB, "
            prov = ("MEASURED LOCAL(allocation probe on this computer: " + numbers
                    + f"{mc.get('probe_loads', '?')} loads; context {mc['context_tokens']})")
            if note:
                prov += " " + note
            return {"applies": not below, "mib": mib, "build": build, "path": state,
                    "evidence": EVIDENCE_MEASURED_LOCAL, "provenance": prov,
                    "prefill_penalty": note if note else (None if below else
                        "this microbatch is on the high-allocation side of the measured cliff")}
    if not state["applies"]:
        if state.get("avoided") and op_offload == "off":
            return {"applies": False, "mib": None, "build": build, "path": state,
                    "evidence": EVIDENCE_HEURISTIC,
                    "provenance": "AVOIDED(--no-op-offload; device compute size UNKNOWN on this path — "
                                  "the generic heuristic is charged until a load reports it)",
                    "prefill_penalty": INKLING_NO_OP_OFFLOAD_PREFILL_NOTE}
        if state.get("avoided"):
            return {"applies": False, "mib": INKLING_UB28_COMPUTE_MEASURED_MIB, "build": build, "path": state,
                    "evidence": EVIDENCE_MEASURED_UPSTREAM,
                    "provenance": (f"MEASURED UPSTREAM(independent reports: -ub 28 compute ≈ "
                                   f"{INKLING_UB28_COMPUTE_MEASURED_MIB:.0f} MiB, discussion #33148, other "
                                   "machines, same architecture and build era). NOT established as universal: "
                                   "the context scaling of this remainder is unknown, model variants and "
                                   "other builds may differ — a load report on THIS machine replaces it "
                                   "(the allocation probe collects exactly that)"),
                    "prefill_penalty": (f"a {ubatch}-token microbatch processes prompts proportionally "
                                        "slower; decode (one token at a time) is largely unaffected")}

    # The copy path: charge the measured floor (it subsumes the copies and the genuine
    # workspace) and break down what is established about its composition.
    floor = INKLING_ATTENTION_BIAS_FLOOR_MIB + INKLING_ATTENTION_BIAS_SLOPE_MIB_PER_1K_CTX * (context_tokens / 1024.0)
    # Within the copy path the microbatch barely matters — upstream measured about 300 MiB
    # saved at -ub 128 against 512. The REAL cliff is the ub 28/29 path boundary above,
    # which is a different execution path with a different (measured, tiny) charge.
    ub_saving = min(300.0, 300.0 * max(0.0, 1.0 - min(ubatch, 512) / 512.0))
    mib = round(max(floor - ub_saving, 1.0), 1)
    components: dict[str, Any] = {}
    if host_repeated_mib:
        components["scheduler_copies_modeled_mib"] = round(host_repeated_mib, 1)
        components["scheduler_copies_evidence"] = EVIDENCE_ANALYTICAL
        components["composition_note"] = ("ANALYTICAL: modeled from THIS file's own host-resident tensor bytes "
                                          "in the revisited blocks (issue #32910 mechanism); the measured "
                                          f"local anchor is {INKLING_MEASURED_COMPUTE_ANCHOR_MIB:,.2f} MiB "
                                          "total at 4K/ub512 on b12631, which the modeled copies plus the "
                                          "genuine workspace must reconcile with")
    slope_class = "MEASURED LOCAL anchor at 4K" if context_tokens == 4096 else         "ANALYTICAL context slope fit to the upstream 2K-16K range"
    return {"applies": True, "mib": mib, "build": build, "path": state, "components": components,
            "evidence": EVIDENCE_MEASURED_LOCAL if context_tokens == 4096 else EVIDENCE_ANALYTICAL,
            "evidence_detail": f"{slope_class}; composition split modeled from tensor bytes",
            "provenance": ("MEASURED FLOOR(local load 7,607.91 MiB at 4K context on llama.cpp b12631; upstream "
                           "issue #32910 reports 7.1-8.4 GiB on builds up to b12672 and attributes ~7.0 GiB "
                           "of it to scheduler weight-copy lifetime). Charged along THIS execution path only"),
            "fix_status": ("no released llama.cpp build contains a merged scheduler fix (issue #32910: patch "
                           "proposed, no PR as of 2026-11-28); workarounds on this build: -ub 28 or "
                           "--no-op-offload, each at a prompt-processing cost")}


def _vocab_size(gg: GgufModel) -> int | None:
    arch = gg.kv.get("general.architecture")
    declared = gg.kv.get(f"{arch}.vocab_size") if arch else None
    if isinstance(declared, int) and declared > 0:
        return declared
    tokens = gg.kv.get("tokenizer.ggml.tokens")
    return len(tokens) if isinstance(tokens, list) and tokens else None


def memory_plan(gg: GgufModel, config: dict[str, Any], gpu_vram_total_mib: int | None,
                gpu_vram_free_mib: int | None, ram_available_mib: int | None,
                gpu_layers: int | str | None = None) -> dict[str, Any]:
    """Structured plan with provenance per component (spec A6 fit sketch).

    config keys: context_tokens, kv_k, kv_v, moe_cache_mib, cpu_moe, n_cpu_moe, parallel_slots,
    ubatch, vram_reserve_mib, ram_reserve_mib, gpu_layers
    """
    cfg_ctx = int(config.get("context_tokens", 8192))
    kv_k = config.get("kv_k", "auto")
    kv_v = config.get("kv_v", "auto")
    slots = int(config.get("parallel_slots", 1) or 1)
    summary = architecture_summary(gg.kv)
    split = expert_memory_split(gg)
    kvinfo = kv_bytes_per_token(gg, kv_k, kv_v)
    is_moe = summary["expert_count"] is not None

    plan: dict[str, Any] = {
        "artifact": str(gg.path),
        "arch": summary["arch"],
        "is_moe": is_moe,
        "n_experts": summary["expert_count"],
        "n_experts_active": summary["expert_used_count"],
        "components": {},
        "provenance": {},
        "warnings": [],
        "backend_limits": [],
    }

    # --- weights: exact stored bytes by placement rule; the loader's own report overrides when live
    placement = config.get("gpu_layers", 999) if gpu_layers is None else gpu_layers
    n_layers = summary["block_count"] or 0
    if placement is None:
        ngl = None
    elif placement == "max":
        ngl = n_layers + 1
    else:
        ngl = min(n_layers + 1, max(0, int(placement)))
    if placement is None:
        plan["warnings"].append("Automatic fit placement is decided at load. Showing the full-offload bound.")
    uncertainty: list[str] = []
    if summary["arch"] == "inkling2_loop":
        n_request = len(inkling_slots(gg)) + 1 if placement in (None, "max") else int(placement)
        preference = inkling_weights(gg, n_request, config)
        weights = preference["preferred_weight_bytes"]
        shared_vram = weights["shared_gpu"] / MIB
        expert_vram, expert_ram = weights["expert_gpu"] / MIB, weights["expert_host"] / MIB
        first_index: int | None = preference["first_gpu_slot"]
        plan["inkling_weight_policy"] = {**preference, "scope":
            "full-offload bound" if placement is None else "b12631 preferred buffers before loader fallback"}
        weight_prov = "CALCULATED(tensor bytes x loader placement rule, loop-expanded slots)"
    else:
        weights = generic_weight_bytes(gg, ngl, config)
        shared_vram = weights["shared_gpu"] / MIB
        expert_vram, expert_ram = weights["expert_gpu"] / MIB, weights["expert_host"] / MIB
        first_index = None if ngl is None else first_gpu_block(n_layers, ngl)
        weight_prov = ("CALCULATED(tensor bytes x loader placement rule)" if weights["exact"]
                       else "CALCULATED(tensor bytes x loader placement rule; some non-block tensors follow the output layer)")
        if not n_layers:
            weight_prov = "ESTIMATED(no block_count in metadata)"
    plan["components"]["weights_non_expert_vram_mib"] = round(shared_vram, 1)
    plan["components"]["weights_expert_vram_mib"] = round(expert_vram, 1)
    plan["components"]["weights_expert_ram_mib"] = round(expert_ram, 1)
    plan["components"]["weights_cpu_layers_ram_mib"] = round(split["non_expert_bytes_est"] / MIB - shared_vram, 1)
    plan["provenance"]["weights"] = weight_prov

    # --- KV
    if kvinfo:
        kv_ctx = kv_bytes_for_context(kvinfo, cfg_ctx)
        host_slots = len(kv_ctx["bytes_by_slot"]) if placement == 0 else first_index or 0
        host_bytes = sum(kv_ctx["bytes_by_slot"][:host_slots])
        kv_vram = (kv_ctx["bytes"] - host_bytes) / MIB
        plan["components"]["kv_host_ram_mib"] = round(host_bytes / MIB, 1)
        plan["components"]["kv_total_mib_at_capacity"] = round(kv_ctx["bytes"] / MIB, 1)
        plan["components"]["kv_vram_mib_at_capacity"] = round(kv_vram, 1)
        plan["components"]["kv_vram_mib_full_attention_bound"] = round(kv_ctx["full_attention_bound_bytes"] / MIB, 1)
        plan["components"]["kv_bytes_per_token"] = round(kvinfo["bytes_per_token_full_attention"], 1)
        plan["kv_geometry"] = {"kv_layers": kvinfo["n_kv_layers"], "sliding_layers": kvinfo["sliding_layers"],
                               "full_attention_layers": kvinfo["full_attention_layers"],
                               "sliding_window": kvinfo["sliding_window"]}
        plan["kv_dtype"] = {"k": kv_k, "v": kv_v}
        plan["kv_provenance"] = kv_ctx["provenance"]
        if kvinfo.get("window_pattern_known") and kvinfo.get("sliding_layers"):
            plan["backend_limits"].append(
                "KV estimate assumes the backend's default reduced sliding-window cache (--swa-full off)")
    else:
        plan["components"]["kv_vram_mib_at_capacity"] = None
        plan["kv_provenance"] = "unavailable(insufficient-metadata)"
        uncertainty.append("KV cache size: metadata does not describe attention geometry")

    # --- compute buffers: heuristic, conservative, labeled; llama.cpp reports exact at load
    n_embd = summary["embedding_length"] or 2048
    ubatch = int(config.get("ubatch", 512) or 512)
    heuristic_compute, compute_parts = compute_buffer_heuristic(n_embd, ubatch, _vocab_size(gg))
    plan["components"]["compute_buffers_mib_heuristic"] = round(heuristic_compute, 1)
    plan["components"]["compute_buffer_terms"] = compute_parts
    plan["provenance"]["compute_buffers"] = "ESTIMATED(heuristic; loader report replaces it at runtime)"
    uncertainty.append("Compute/scratch buffers and CUDA context overhead are heuristics")
    # The execution path decides whether the scheduler-copy term applies at all: host
    # operations offloaded to the device (the default) and a microbatch above the
    # documented cliff (ub 28 CUDA) reproduce it; --no-op-offload or a small -ub avoids
    # it (issue #32910). It is a backend defect with workarounds, never a hardware limit.
    op_offload = "off" if any(str(a) == "--no-op-offload" for a in (config.get("extra_args") or [])) else "on"
    host_repeated_mib = None
    if summary["arch"] == "inkling2_loop":
        try:
            host_repeated_mib = _inkling_repeated_host_mib(gg, config, first_index)
        except (KeyError, ValueError):
            host_repeated_mib = None
    arch_buffers = architecture_compute_buffers(summary["arch"], cfg_ctx, ubatch, config.get("backend_build"),
                                                op_offload=op_offload, host_repeated_mib=host_repeated_mib,
                                                measured_cliff=config.get("measured_cliff"))
    if arch_buffers:
        plan["architecture_compute_buffers"] = arch_buffers
        plan["components"]["compute_buffer_path"] = arch_buffers.get("path")
        if arch_buffers["applies"]:
            plan["components"]["compute_buffers_architecture_mib"] = arch_buffers["mib"]
            plan["components"]["compute_buffers_mib_heuristic"] = round(heuristic_compute + arch_buffers["mib"], 1)
            plan["components"]["compute_buffer_terms"].insert(
                0, f"scheduler weight copies + attention workspace for this path ≈ {arch_buffers['mib']:.0f} MiB (measured floor)")
            if arch_buffers.get("components"):
                plan["components"]["compute_buffer_components"] = arch_buffers["components"]
            plan["provenance"]["compute_buffers"] = arch_buffers["provenance"]
            uncertainty = [u for u in uncertainty if not u.startswith("Compute/scratch buffers")]
            plan["backend_limits"].append(arch_buffers["fix_status"])
        elif arch_buffers.get("mib"):
            # Avoided along this path (microbatch below the cliff) at a measured small size.
            plan["components"]["compute_buffers_mib_heuristic"] = round(arch_buffers["mib"], 1)
            plan["components"]["compute_buffer_terms"] = [arch_buffers["provenance"]]
            plan["provenance"]["compute_buffers"] = arch_buffers["provenance"]
            uncertainty = [u for u in uncertainty if not u.startswith("Compute/scratch buffers")]
            plan["backend_limits"].append(arch_buffers.get("prefill_penalty"))
            plan["warnings"].append(arch_buffers["path"].get("reason", ""))
            plan["warnings"] = [w for w in plan["warnings"] if w]
        else:
            # Avoided (--no-op-offload) at an unmeasured size: keep the generic heuristic,
            # say plainly that the first load report replaces it, and price the penalty.
            plan["provenance"]["compute_buffers"] = arch_buffers["provenance"]
            plan["components"]["compute_buffer_terms"].insert(0, arch_buffers["provenance"])
            plan["backend_limits"].append(arch_buffers.get("prefill_penalty"))

    expert_cache = float(config.get("moe_cache_mib", 0) or 0)
    plan["components"]["expert_cache_vram_mib"] = expert_cache
    if expert_cache:
        plan["provenance"]["expert_cache"] = "requested budget; allocator reports effective groups and slots"

    # --- totals + fit
    reserve = float(config.get("vram_reserve_mib") or DEFAULT_VRAM_RESERVE_MIB)
    ram_reserve = float(config.get("ram_reserve_mib") or DEFAULT_RAM_RESERVE_MIB)
    total_vram = 0.0
    for k in ("weights_non_expert_vram_mib", "weights_expert_vram_mib",
              "kv_vram_mib_at_capacity", "compute_buffers_mib_heuristic"):
        if k == "kv_vram_mib_at_capacity" and placement == 0:
            continue          # no layer on the GPU: the context cache lives in system memory
        v = plan["components"].get(k)
        if v:
            total_vram += float(v)
    total_vram += expert_cache
    plan["components"]["vram_total_mib"] = round(total_vram, 1)
    plan["components"]["vram_reserve_mib"] = reserve
    plan["components"]["vram_total_with_reserve_mib"] = round(total_vram + reserve, 1)
    total_ram = expert_ram + plan["components"]["weights_cpu_layers_ram_mib"]
    total_ram += plan["components"].get("kv_host_ram_mib", 0.0)
    if not gpu_vram_total_mib:
        # No GPU (or none detected for this plan): the scratch buffers live in system memory too.
        plan["components"]["compute_buffers_ram_mib"] = round(heuristic_compute, 1)
        total_ram += heuristic_compute
    plan["components"]["ram_total_mib"] = round(total_ram, 1)
    plan["components"]["ram_reserve_mib"] = ram_reserve

    fits = None
    shards_missing = bool(gg.shard_count_declared and gg.shard_count_declared > len(gg.shards))
    if gpu_vram_total_mib:
        fits = (total_vram + reserve) <= gpu_vram_total_mib * 0.97
    plan["fits_dedicated_vram"] = fits
    plan["headroom_mib"] = round(gpu_vram_total_mib - total_vram - reserve, 1) if gpu_vram_total_mib else None
    plan["fits_available_host_ram"] = (total_ram + ram_reserve) <= ram_available_mib if ram_available_mib is not None else None
    limiting: str | None = None
    if fits is False:
        limiting = "dedicated_vram"
        # The fit test keeps a 3% driver margin (0.97): report the shortfall against the
        # same budget so the number is never negative — "over by -178 MiB" is nonsense.
        spill = (total_vram + reserve) - gpu_vram_total_mib * 0.97
        plan["warnings"].append(
            f"exceeds the card's usable VRAM (97% of {gpu_vram_total_mib:.0f} MiB, driver/desktop margin) "
            f"by ~{max(spill, 0.0):.0f} MiB; WDDM shared-memory spill is slow — reduce context/KV/experts or offload layers")
        plan["feasibility"] = "NEEDS_MORE_MEMORY"
    elif gpu_vram_free_mib is not None and total_vram > gpu_vram_free_mib:
        limiting = "free_vram"
        plan["feasibility"] = "NEEDS_MORE_MEMORY"
        plan["warnings"].append(f"needs ~{total_vram:.0f} MiB of VRAM but only {gpu_vram_free_mib:.0f} MiB is free right now")
    elif plan["fits_available_host_ram"] is False:
        # The placement fits the GPU. Host-resident (mmap'd) weights larger than the RAM that is
        # free right now still load, but Windows will trim other processes and page: it runs, slowly.
        # That is a risk, not an impossibility, and must not read the same as "does not fit in VRAM".
        limiting = "host_ram"
        plan["feasibility"] = "FITS_WITH_RISK"
        plan["warnings"].append(
            f"host weights need ~{total_ram + ram_reserve:.0f} MiB but only {ram_available_mib:.0f} MiB of RAM is free "
            "right now: this will load but is likely to page, which costs speed — close other applications "
            "or use a placement with fewer host-resident weights")
    elif kvinfo is None or shards_missing:
        limiting = "unknown_metadata"
        plan["feasibility"] = "UNKNOWN"
        plan["warnings"].append("Incomplete KV or shard metadata for this placement")
    elif fits is True:
        plan["feasibility"] = "FITS_PREDICTED"
    elif not gpu_vram_total_mib and ram_available_mib is not None:
        # No GPU to fit into: system memory (checked above) is the only constraint.
        plan["feasibility"] = "FITS_PREDICTED"
    else:
        plan["feasibility"] = "UNKNOWN"
    plan["limiting_factor"] = limiting
    plan["context_capacity_tokens"] = cfg_ctx
    plan["trained_context_tokens"] = summary.get("context_length_train")
    plan["parallel_slots"] = slots
    if summary["arch"] == "inkling2_loop" and placement is None:
        plan.update(feasibility="UNKNOWN", fits_dedicated_vram=None, headroom_mib=None,
                    fits_available_host_ram=None, limiting_factor="automatic_fit_decides")
        plan["warnings"].append("Automatic fit selects placement at load. Component totals describe the bound only.")
        if config.get("cpu_moe") or config.get("n_cpu_moe"):
            plan["warnings"].append("User expert-buffer overrides can abort b12631 automatic fitting.")
            plan["backend_limits"].append("automatic fit is incompatible with --cpu-moe/--n-cpu-moe in this build")
    if is_moe and placement is None and not (config.get("cpu_moe") or config.get("n_cpu_moe")):
        plan["backend_limits"].append("automatic fit decides expert residency at load; not predictable beforehand")

    # --- normalized summary: what a person needs, with the uncertainty stated
    plan["summary"] = {
        "vram_required_mib": round(total_vram + reserve, 1),
        "vram_required_without_reserve_mib": round(total_vram, 1),
        "ram_required_mib": round(total_ram + ram_reserve, 1),
        "kv_mib": plan["components"].get("kv_total_mib_at_capacity"),
        "weight_placement": {
            "gpu_layers_requested": placement,
            "gpu_block_first_index": first_index,
            "non_expert_gpu_mib": round(shared_vram, 1),
            "non_expert_host_mib": round(split["non_expert_bytes_est"] / MIB - shared_vram, 1),
            "expert_gpu_mib": round(expert_vram, 1),
            "expert_host_mib": round(expert_ram, 1),
        },
        "safety_margin_mib": plan["headroom_mib"],
        "uncertainty": uncertainty,
        "backend_limits": plan["backend_limits"],
        "view": "PREDICTED",
    }
    return plan


def recommend_placement(gg: GgufModel, config: dict[str, Any], gpu_vram_total_mib: int | None,
                        gpu_vram_free_mib: int | None, ram_available_mib: int | None,
                        backend: str = "llama.cpp") -> dict[str, Any]:
    """Find a hybrid placement that FITS instead of only reporting a full-GPU verdict.

    Total model size is never treated as required VRAM when the backend supports
    hybrid placement (llama.cpp -ngl/--cpu-moe, ninfer host residency). Candidates
    go from the most GPU residency to the least and stop at the first fit.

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
    if requested["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK") or gpu_vram_total_mib is None:
        return out

    summary = architecture_summary(gg.kv)
    n_layers = summary["block_count"] or 0
    if summary["arch"] == "inkling2_loop":
        n_layers = len(inkling_slots(gg)) + 1
    if not n_layers:
        out["recommendation_reason"] = "UNAVAILABLE: no block_count in metadata"
        return out
    is_moe = summary["expert_count"] is not None
    ctx = config.get("context_tokens", 8192)
    kv = {"kv_k": config.get("kv_k", "auto"), "kv_v": config.get("kv_v", "auto")}
    note = ("hybrid placement found — total model size is NOT required in VRAM; "
            "verify with a load before trusting")
    tried = 0
    # Pass 1 wants a clean fit. Pass 2 (only if none exists) also accepts a placement that fits the
    # GPU but will page host memory, and says so.
    for acceptable, risk_note in ((("FITS_PREDICTED",), None),
                                  (("FITS_PREDICTED", "FITS_WITH_RISK"), "fits the GPU, but host memory is short right now: expect paging")):
        tried = 0
        # More shared weights on the GPU first; at each placement the largest cache that fits wins.
        for ngl in sorted({n_layers, max(1, round(n_layers * 0.8)), max(1, round(n_layers * 0.6)),
                           max(1, round(n_layers * 0.5)), max(1, round(n_layers * 0.4))}, reverse=True):
            for cache in ((2048, 1024, 512, 256, 0) if is_moe else (0,)):
                cand = {"gpu_layers": ngl, "cpu_moe": is_moe, "moe_cache_mib": cache, **kv, "context_tokens": ctx}
                tried += 1
                plan = memory_plan(gg, cand, gpu_vram_total_mib, gpu_vram_free_mib, ram_available_mib,
                                   gpu_layers=cand["gpu_layers"])
                if plan["feasibility"] in acceptable:
                    out["recommendation"] = {
                        "config": cand, "plan": plan, "provenance": "CALCULATED-from-tensor-metadata",
                        "feasibility": plan["feasibility"],
                        "note": note + (f" — {risk_note}" if plan["feasibility"] == "FITS_WITH_RISK" else ""),
                    }
                    return out
        # shrink context as last resort (KV is the other big lever)
        for ctx_scale in (0.5, 0.25):
            cand = {"gpu_layers": max(1, round(n_layers * 0.5)), "cpu_moe": is_moe, "moe_cache_mib": 512 if is_moe else 0,
                    "kv_k": "q8_0", "kv_v": "q8_0", "context_tokens": max(int(ctx * ctx_scale), 2048)}
            tried += 1
            plan = memory_plan(gg, cand, gpu_vram_total_mib, gpu_vram_free_mib, ram_available_mib,
                               gpu_layers=cand["gpu_layers"])
            if plan["feasibility"] in acceptable:
                out["recommendation"] = {"config": cand, "plan": plan, "provenance": "CALCULATED-from-tensor-metadata",
                                         "feasibility": plan["feasibility"],
                                         "note": note + (f" — {risk_note}" if plan["feasibility"] == "FITS_WITH_RISK" else "")}
                return out
    out["recommendation_reason"] = ("no bounded candidate fits — DOES_NOT_FIT for all "
                                    f"{tried} placements tried (expert/host split, "
                                    "layer ladders, cache sizes, context reduction)")
    return out


# --------------------------------------------------------------------------
# ninfer (.ninfer v3 artifacts)
# --------------------------------------------------------------------------
def ninfer_memory_plan(artifact_size_bytes: int, config: dict[str, Any],
                       gpu_vram_total_mib: int | None, gpu_vram_free_mib: int | None,
                       ram_available_mib: int | None,
                       documented_expert_bytes: int | None = None,
                       manifest: dict[str, Any] | None = None,
                       measured: dict[str, Any] | None = None) -> dict[str, Any]:
    """ninfer placement model (backend-aware).

    With host expert residency ninfer pins two things in host memory, and both
    count against commit: the expert sources it pins (``--expert-host-mib``, or
    "as many as fit") and its host KV cache (``--host-kv-mib``, 8192 MiB unless
    set). Archived startup logs of release 2026-11-22.5 on the reference machine
    show the default combination failing — 11,380 MiB of experts pinned, then
    ``failed to pin 8192 MiB of host memory: the host has 7870 MiB available`` —
    while an explicit 6144 MiB expert budget with a 1024 MiB host KV served.

    On the device it allocates the non-expert weights, a CUDA-graph workspace
    (1338 MiB in those logs for Inkling 2 Mini), the KV pool and the expert
    cache. ``measured`` is the parsed startup report of an earlier load of the
    same artifact; it replaces estimates where it has a value.
    """
    total_mib = artifact_size_bytes / MIB
    uncertainty: list[str] = []
    limits: list[str] = []
    measured = measured or {}

    # ---- what is expert and what is not -----------------------------------------
    if manifest and manifest.get("bytes"):
        b = manifest["bytes"]
        expert_mib = b.get("experts", 0) / MIB
        other_mib = (b.get("text_other", 0) + b.get("resources", 0)) / MIB
        optional_mib = (b.get("drafter", 0) + b.get("vision", 0)) / MIB   # loaded with their components
        size_prov = "EXACT(artifact manifest object sizes)"
    elif documented_expert_bytes:
        expert_mib = documented_expert_bytes / MIB
        other_mib = max(total_mib - expert_mib, 0.0)
        optional_mib = 0.0
        size_prov = "ESTIMATED(backend-documented-config)"
    else:
        expert_mib = total_mib * 0.7   # typical routed-expert share for Inkling-class
        other_mib = total_mib - expert_mib
        optional_mib = 0.0
        size_prov = "ESTIMATED(typical-share-weak)"
        uncertainty.append("expert/non-expert split is a typical-share guess: read the artifact manifest for exact bytes")
    expert_mib = min(total_mib, expert_mib)
    host_residency = config.get("cpu_moe") is not False
    # Only the components asked for are loaded: the archived startup reported 1.95 GiB of device
    # weights, which is the text component alone — the drafter and vision tower add ~0.9 GiB when enabled.
    enabled = set(config.get("components") or ("text",))
    optional_mib = sum((manifest or {}).get("bytes", {}).get(k, 0) / MIB
                       for k in (("drafter",) if "dspark" in enabled or "drafter" in enabled else ())
                       + (("vision",) if "vision" in enabled else ())) if manifest else optional_mib
    if not host_residency:
        other_mib += expert_mib
        expert_mib = 0.0
    ctx = int(config.get("context_tokens", 4096))
    same_context = measured.get("kv") and int(measured["kv"].get("tokens") or 0) == ctx
    measured_same_mode = bool(measured) and (
        (measured.get("expert") or {}).get("pinned_expert_sources_mib", 0) > 0) == host_residency

    # ---- device side -------------------------------------------------------------
    # Device weights from an earlier load replace the estimate only for the same residency mode.
    measured_weights = measured.get("device_weights_gib") if measured_same_mode else None
    weights_mib = float(measured_weights) * 1024 if measured_weights else other_mib + optional_mib
    weights_prov = ("MEASURED(previous load of this artifact, backend startup report)" if measured_weights
                    else size_prov + ("" if enabled == {"text"} else "; optional components counted as requested"))
    workspace_mib = float(measured["workspace_mib"]) if measured.get("workspace_mib") else 0.0
    if not measured.get("workspace_mib"):
        uncertainty.append("CUDA-graph workspace is not modeled without a previous load (Inkling 2 Mini used 1338 MiB)")
    kv_mib: float | None = None
    kv_prov = "UNAVAILABLE(no metadata)"
    if same_context:
        kv_mib = float(measured.get("kv_max_mib") or 0) or None
        kv_prov = "MEASURED(previous load at this context, backend startup report)"
    elif measured.get("kv_max_mib") and measured["kv"].get("tokens"):
        kv_mib = float(measured["kv_max_mib"]) * ctx / int(measured["kv"]["tokens"])
        kv_prov = "ESTIMATED(scaled from a measured load at another context)"
    else:
        cfg = (manifest or {}).get("config") or {}
        heads, head_dim, layers = cfg.get("num_key_value_heads"), cfg.get("head_dim"), (manifest or {}).get("layer_count")
        if heads and head_dim and layers:
            loop = cfg.get("loop") or {}
            slots = int(layers)
            if loop.get("core_start") is not None and loop.get("core_end") is not None and loop.get("num_passes"):
                # The looped blocks are visited num_passes times; each visit keeps its own KV.
                slots += (int(loop["core_end"]) - int(loop["core_start"])) * (int(loop["num_passes"]) - 1)
            per_token = int(heads) * int(head_dim) * 2 * 1.0625          # 8-bit KV assumed (mxfp8)
            kv_mib = per_token * slots * ctx / MIB
            kv_prov = "ESTIMATED(source-model geometry, loop expanded; 8-bit KV assumed)"
            uncertainty.append("KV size: scaled from the model geometry; a measured load replaces it")
    cache_mib = float(config.get("moe_cache_mib") or 0)
    # The KV headroom is memory `--kv-capacity auto` leaves free; with an explicit context nothing
    # reserves it. The archived successful load confirms it: runtime = weights + workspace.
    headroom = float(config.get("kv_headroom_mib") or 1024) if config.get("kv_capacity_auto") else 0.0
    reserve = float(config.get("vram_reserve_mib") or 512)
    vram_total = weights_mib + workspace_mib + (kv_mib or 0) + cache_mib + headroom + reserve

    # ---- host side: pinned commit ------------------------------------------------
    staging_mib = max(total_mib * 0.04, 256)                # ESTIMATED
    budget = config.get("expert_host_mib")
    host_kv = config.get("host_kv_mib")
    pinned_mib = float(budget) if budget is not None else expert_mib   # unset: the backend pins what fits
    host_kv_mib = float(host_kv) if host_kv is not None else 8192.0     # backend default; pinned
    ram_total = (pinned_mib + host_kv_mib + staging_mib) if host_residency else staging_mib
    if host_residency and budget is None:
        limits.append("no explicit host expert budget: the backend pins as many experts as fit and leaves "
                      "about 4 GiB for later allocations")
        if host_kv is None:
            limits.append("the default 8192 MiB host KV is larger than that reserve; on the reference machine "
                          "this exact combination failed to pin (archived logs) — set an explicit budget")
    if not host_residency and expert_mib:
        limits.append("device expert residency needs the whole artifact in VRAM")

    fits = vram_total <= gpu_vram_total_mib * 0.97 if gpu_vram_total_mib else None
    if gpu_vram_free_mib is not None and vram_total - reserve > gpu_vram_free_mib:
        fits = False
    ram_ok = ram_total <= ram_available_mib if ram_available_mib is not None else None
    # Without an expert budget the host side is the backend's decision, not a prediction.
    host_predictable = (not host_residency) or budget is not None
    feasibility = ("NEEDS_MORE_MEMORY" if fits is False or ram_ok is False else
                   "FITS_PREDICTED" if fits and ram_ok and host_predictable else
                   "FIT_WITH_RISK" if fits and ram_ok else "UNKNOWN")
    if feasibility == "FIT_WITH_RISK":
        feasibility = "UNKNOWN"      # host side cannot be predicted: say so rather than guess
    plan = {
        "backend": "ninfer",
        "artifact_mib": round(total_mib, 1),
        "components": {
            "dense_device_vram_mib": round(weights_mib + workspace_mib, 1),
            "weights_device_vram_mib": round(weights_mib, 1),
            "workspace_vram_mib": round(workspace_mib, 1),
            "experts_host_ram_mib": round(pinned_mib, 1),
            "host_kv_ram_mib": round(host_kv_mib, 1) if host_residency else 0.0,
            "staging_ram_mib": round(staging_mib, 1),
            "expert_cache_vram_mib": cache_mib,
            "kv_vram_mib_at_capacity": round(kv_mib, 1) if kv_mib else None,
            "kv_headroom_mib": headroom,
            "vram_reserve_mib": reserve,
            "vram_total_mib": round(vram_total, 1),
            "ram_total_mib": round(ram_total, 1),
        },
        "provenance": {"experts": size_prov, "weights": weights_prov, "kv": kv_prov,
                       "workspace": "MEASURED(previous load)" if measured.get("workspace_mib") else "UNAVAILABLE",
                       "host_kv": "backend default 8192 MiB" if host_kv is None else "requested",
                       "ram_buffers": "ESTIMATED"},
        "feasibility": feasibility,
        "warnings": [],
        "uncertainty": uncertainty,
        "backend_limits": limits,
        "context_capacity_tokens": ctx,
        "summary": {"vram_required_mib": round(vram_total, 1), "ram_required_mib": round(ram_total, 1),
                    "kv_mib": round(kv_mib, 1) if kv_mib else None, "uncertainty": uncertainty,
                    "backend_limits": limits, "view": "PREDICTED"},
    }
    if fits is False:
        plan["warnings"].append(
            f"device-resident portion ({vram_total - reserve:.0f} MiB with cache) exceeds "
            f"{'free VRAM' if gpu_vram_free_mib is not None and vram_total - reserve > gpu_vram_free_mib else 'VRAM'} "
            "— reduce the expert cache, context or KV headroom")
    if ram_ok is False:
        plan["warnings"].append(
            f"pinned host experts + host KV need ~{ram_total:.0f} MiB but only {ram_available_mib:.0f} MiB of RAM is "
            "available — lower the host expert budget or host KV, or use disk residency")
    return plan


def summarize_gap(predicted_mib: float | None, measured_mib: float | None) -> dict[str, Any] | None:
    """Planner-vs-loader difference for one component. None unless both views exist."""
    if predicted_mib is None or measured_mib is None:
        return None
    delta = measured_mib - predicted_mib
    return {"predicted_mib": round(predicted_mib, 1), "measured_mib": round(measured_mib, 1),
            "delta_mib": round(delta, 1),
            "delta_pct": round(100.0 * delta / predicted_mib, 1) if predicted_mib else None,
            "accuracy": ("within 10%" if predicted_mib and abs(delta) <= 0.10 * predicted_mib else
                         "planner under-estimated" if delta > 0 else "planner over-estimated")}
