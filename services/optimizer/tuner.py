"""One-click optimizer: staged, planner-filtered search with repeated verification.

Pipeline (each stage is emitted as an event the UI can show):

  inspect   hardware, artifact, backend capabilities
  prepare   artifact readiness for the backend
  plan      candidate configurations, filtered by the memory planner
  trial     cheap screening workload, one repeat per candidate
  refine    the full workload on the best few survivors
  verify_*  repeated runs of the reference and the challengers on identical prompts
  select    winner by objective, with a noise gate
  done

Rules that keep the result honest:

- A configuration only wins if it passes the correctness gate, produced the
  same amount of work as the reference (same prompt, same token counts), and
  beat the verified reference beyond noise. Otherwise the reference is kept
  and the conclusion says so.
- Two configurations rarely produce bit-identical text (CPU and GPU kernels
  differ numerically), so identical output is *reported*, never required.
- The result is the best configuration found within this search budget, not a
  proven global optimum.
"""
from __future__ import annotations

import asyncio
import json
import uuid
import logging
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from ..hardware import profiler

log = logging.getLogger("nis.optimizer")
_now = lambda: time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"   # same format as db.now_iso

MIN_GAIN = 0.10           # a challenger must beat the verified reference by this fraction
REFINE_TOP_K = 2          # survivors of screening that get the full workload
VERIFY_CHALLENGERS = 2    # at most this many challengers are re-measured
# Planner-only keys: meaningful to the memory planner (and recorded in every row for
# reproducibility), but not RuntimeConfig fields the backend can be given.
PLANNER_ONLY_KEYS = frozenset({"cpu_expert_blocks", "loop_direction", "shared_vram", "tight",
                               "vram_reserve_mib", "ram_reserve_mib", "backend_build"})


def engine_command_key(cfg: dict[str, Any]) -> tuple:
    """What the ENGINE would actually receive, reduced to a comparable key.

    Two configurations with the same key produce the same effective command (follow-up
    Task 2): an expert cache of 0 MiB is the engine's disabled default, so
    ``{cpu_moe, moe_cache_mib: 0}`` and ``{cpu_moe}`` are the same run under two names
    and must not both be measured. Everything that reaches ``build_launch_argv`` is in
    the key; planner-only bookkeeping is excluded.
    """
    cache = int(cfg.get("moe_cache_mib") or 0)
    share = cfg.get("moe_cache_cpu_share")
    return (
        cfg.get("gpu_layers"), bool(cfg.get("cpu_moe")), cfg.get("n_cpu_moe"),
        cache if cache > 0 else 0,
        round(float(share), 4) if (cache > 0 and share is not None) else None,
        cfg.get("load_mode"), cfg.get("kv_k"), cfg.get("kv_v"), cfg.get("flash_attn"),
        cfg.get("ubatch"), cfg.get("threads"), cfg.get("batch"), cfg.get("parallel_slots"),
        tuple(sorted(str(a) for a in (cfg.get("extra_args") or []))),
    )


# Task 2 — automatic memory-cliff detection. A BOUNDED allocation probe (at most four
# model loads, no inference benchmarked) measures where the backend's compute reservation
# actually drops sharply, instead of trusting a predicted universal threshold. The ladder
# brackets the planner's PREDICTED cliff from the file's own architecture facts; the
# measured location — whatever it turns out to be — is recorded as this machine's own
# evidence and handed back to the planner. A smaller allocation never wins anything by
# itself: ranking stays purely on measured end-to-end latency.
CLIFF_PROBE_MAX_LOADS = 4
CLIFF_GIB_SCALE_MIB = 2048    # at or above this, a reservation is the GiB-scale copy path
CLIFF_DROP_RATIO = 4.0     # a sharp change: adjacent probes differ by more than this factor


def cliff_probe_ladder(gg: Any, build: str | int | None) -> list[dict[str, Any]]:
    """The microbatch ladder to probe, derived from THIS model's architecture facts.

    Bracketed around the planner's predicted cliff for this backend kind — the probe
    measures where the real cliff is; the prediction only chooses where to look.
    """
    from ..performance.memory_plan import INKLING_SCHED_UB_THRESHOLD
    threshold = INKLING_SCHED_UB_THRESHOLD["cuda"]     # the pinned build kind; ROCm noted in provenance
    above = min(512, threshold * 2)
    at = max(8, threshold - 1)
    below = max(8, threshold // 2)
    ubs = sorted({ub for ub in (512, above, at, below) if ub >= 8}, reverse=True)[:CLIFF_PROBE_MAX_LOADS]
    return [{"ubatch": ub, "context_tokens": None} for ub in ubs]


def cliff_in_probes(probes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The sharp allocation drop between two adjacent probes, if the ladder found one."""
    ok = [p for p in probes if p.get("ok") and isinstance(p.get("compute_device_mib"), (int, float))]
    for a, b in zip(ok, ok[1:]):
        ca, cb = float(a["compute_device_mib"]), float(b["compute_device_mib"])
        if ca > 0 and cb < ca / CLIFF_DROP_RATIO:
            return {"above_ubatch": a["ubatch"], "above_compute_mib": round(ca, 1),
                    "below_ubatch": b["ubatch"], "below_compute_mib": round(cb, 1)}
    return None


def placement_gate(row: dict[str, Any]) -> bool:
    """Whether the load report proves the requested placement was granted (Task 5).

    A configuration only competes when the engine's own report shows the requested
    host-expert residency was applied and the full requested context was granted. A
    check that cannot say (unknown cache evidence) does not fail the gate — only a
    check that says NO does. Predicted-good placements never bypass this: loading,
    verification and repeats are all required for promotion.
    """
    checks = (row.get("placement_verification") or {}).get("checks") or {}
    for check in checks.values():
        if not isinstance(check, dict):
            continue
        for key in ("applied", "match"):
            if key in check and check[key] is False:
                return False
    return True


STAGE_LABELS = {
    "inspect": "Inspecting", "prepare": "Preparing", "plan": "Planning",
    "trial": "Benchmarking", "refine": "Benchmarking", "trial_done": "Benchmarking",
    "refine_done": "Benchmarking", "verify_reference": "Validating", "verify_challenger": "Validating",
    "verify_context": "Validating", "verify_reference_done": "Validating", "verify_challenger_done": "Validating",
    "select": "Selecting", "done": "Saving",
}


def score(r: dict[str, Any], objective: str) -> float | None:
    """Higher scores are better. Latency objectives use inverse seconds."""
    if r.get("error") or r.get("quality_ok") is not True:
        return None
    metric = {"balanced": "total_wall_s", "speed": "decode_tps",
              "prefill": "prefill_tps", "ttft": "ttft_ms", "server": "server_tps",
              "max_context": "decode_tps"}.get(objective)
    value = r.get(metric)
    if not isinstance(value, (float, int)) or value <= 0 or value != value:
        return None
    return 1 / value if objective in ("balanced", "ttft") else float(value)


def verified_request(trial: dict, capacity: int) -> bool:
    prompt, output = trial.get("prompt_tokens"), trial.get("output_tokens")
    return bool(trial.get("quality_ok") and trial.get("stream_complete")
                and isinstance(prompt, int) and prompt > 0 and isinstance(output, int) and output > 0
                and prompt + output <= capacity and trial.get("prompt_sha256") and trial.get("output_sha256")
                and (trial.get("output_target_met", True) or trial.get("finish_reason") == "stop"))


def trials_equivalent(a: dict, b: dict) -> bool:
    """Same REQUESTED work: identical prompt, prompt size and reply budget, and the same
    prompt-cache reuse.

    The generated COUNT is an outcome, not part of the workload: a thinking model
    reasons a variable amount before answering (measured on Inkling, Phase 21), so two
    honest repeats of the same request legitimately produce different completion counts.
    What must match is the request — same prompt text, same prompt size, same reply
    budget (``output_target``; ``output_tokens`` is the fallback for rows recorded
    before the budget was separate) — and the same cache state.
    """
    def budget(row: dict) -> Any:
        return row.get("output_target") if row.get("output_target") is not None else row.get("output_tokens")
    keys = ("prompt_sha256", "prompt_tokens")
    return (all(a.get(k) is not None and a[k] == b.get(k) for k in keys)
            and a.get("prompt_tokens") == b.get("prompt_tokens")
            and budget(a) == budget(b)
            and a.get("cache_n") == b.get("cache_n"))


def output_identical(reference: dict, candidate: dict) -> bool | None:
    """Whether every repeat produced the same text; None when nothing is comparable.

    Reported as evidence only. Handles plain trials and concurrent bursts
    (whose trials are groups of per-client requests).
    """
    a, b = reference.get("trials", []), candidate.get("trials", [])
    if not a or len(a) != len(b):
        return None
    same, compared = True, False
    for x, y in zip(a, b):
        if "requests" in x or "requests" in y:
            left, right = x.get("requests", []), y.get("requests", [])
            if len(left) != len(right):
                return None
            pairs = zip(left, right)
        else:
            pairs = [(x, y)]
        for p, q in pairs:
            if p.get("output_sha256") is None or q.get("output_sha256") is None:
                continue
            compared = True
            same = same and p["output_sha256"] == q["output_sha256"]
    return same if compared else None


def matched_trials(reference: dict, candidate: dict) -> bool:
    """Every repeat did equivalent work (prompt, token counts, cache reuse)."""
    a, b = reference.get("trials", []), candidate.get("trials", [])
    if a and all("requests" in t for t in a):
        return len(a) == len(b) and all(matched_trials({"trials": x["requests"]},
            {"trials": y.get("requests", [])}) for x, y in zip(a, b))
    return bool(a) and len(a) == len(b) and all(trials_equivalent(x, y) for x, y in zip(a, b))


def why_nothing_qualified(results: list[dict]) -> str:
    """One plain sentence on why no configuration could be scored, for the result screen."""
    rows = [r for r in results if isinstance(r, dict)]
    wrong = [r for r in rows if (r.get("correctness") or {}).get("passed") is False]
    thinking = [r for r in rows if any(t.get("reasoning_only") for t in r.get("trials") or [])]
    no_code = [r for r in rows if any(t.get("retrieval_passed") is False for t in r.get("trials") or [])]
    unfinished = [r for r in rows if any(t.get("stream_complete") is False or not (
        t.get("output_target_met", True) or t.get("finish_reason") == "stop") for t in r.get("trials") or [])]
    unmeasured = [r for r in rows if r.get("error") and not r.get("trials") and r not in wrong]
    parts = []
    if wrong:
        parts.append(f"{len(wrong)} of {len(rows)} answered the check question wrongly")
    if thinking:
        parts.append(f"{len(thinking)} of {len(rows)} spent the whole reply on hidden reasoning")
    elif no_code:
        parts.append(f"{len(no_code)} of {len(rows)} did not repeat the verification code from the prompt")
    if unfinished:
        parts.append(f"{len(unfinished)} of {len(rows)} stopped before finishing the reply")
    if unmeasured:
        parts.append(f"{len(unmeasured)} of {len(rows)} could not be loaded or measured")
    return "; ".join(parts) + "." if parts else "No configuration produced a measurable reply."


def build_plan(backend_id: str, is_moe: bool, dims: set[str], gg: Any = None,
               context_tokens: int = 4096, vram_total_mib: int | None = None,
               vram_free_mib: int | None = None, ram_available_mib: int | None = None,
               incumbent: dict | None = None, objective: str = "balanced",
               concurrency: int = 2, planner: Callable[[dict], dict] | None = None,
               seed: dict | None = None, prior: list[dict] | None = None,
               measured_cliff: dict | None = None,
               focused: bool = False) -> dict[str, Any]:
    """Ordered candidate groups for a staged search.

    Group 0 holds the references a user would get without optimizing (the
    backend's automatic placement first). Later groups refine one dimension at
    a time around the best placement found so far, so the search is wide where
    it matters and never a blind Cartesian product.

    ``focused`` narrows the search to the essential candidates for each engine.
    It is used when several engines are compared in one Auto Optimize run, so
    the whole comparison stays bounded: each engine gets its reference and its
    known distinct strategies, measured with the same verification pipeline.

    ``seed`` is the configuration predicted before the model was downloaded
    (Stage A). It is measured first, so the verified optimum is found from a
    informed starting point; it is still only a candidate and never a result.

    ``prior`` holds earlier benchmark rows of this model on this computer. For
    an MoE model they feed the calibrated expert-cache search: measured
    (cache, share) points decide which untested combinations are worth a real
    run, so the cache curve is interpolated instead of swept (Phase 15 A4).
    """
    groups: list[dict[str, Any]] = []
    llama = backend_id in ("llama.cpp", "llamacpp")
    if focused:
        # Bounded per-engine candidate set for a cross-engine comparison. Every
        # entry here is a complete configuration of that engine's own strategy
        # space; the staged verification pipeline (correctness gate, matched
        # trials, repeated verification) is unchanged.
        if llama:
            base = {"kv_k": "auto", "kv_v": "auto", "flash_attn": "auto"}
            configs = [{"gpu_layers": None, **base}]          # the engine's own automatic fit
            if is_moe and {"cpu_moe", "ubatch"} <= dims:
                # The two host-expert microbatch strategies measured on this machine
                # (reports/phase20-comparison-*.json): big microbatch trades compute
                # buffer size for prefill rate, small microbatch is the safe path.
                configs += [{"gpu_layers": 999, "cpu_moe": True, "ubatch": 512, **base},
                            {"gpu_layers": 999, "cpu_moe": True, "ubatch": 28, **base}]
            groups.append({"name": "focused placements", "stage": "placement", "configs": configs})
        elif backend_id == "strata":
            # Strata manages its own placement; drafting is its real tuning axis.
            # "off" is the verified evidence configuration (--draft off, Phase 19/20).
            draft_configs = [{"gpu_layers": None, "extra_args": ["--draft", "off"]}]
            if "draft" in dims:
                draft_configs.append({"gpu_layers": None, "extra_args": ["--draft", "on"]})
            groups.append({"name": "Strata managed execution (drafting)", "stage": "residency",
                           "configs": draft_configs})
        else:
            groups.append({"name": "expert residency", "stage": "residency",
                           "configs": ([{"cpu_moe": False}] +
                                       ([{"cpu_moe": True}] if is_moe and "cpu_moe" in dims else []))})
    elif llama:
        if seed:
            seeded = seed_config(seed, dims, is_moe)
            if seeded:
                groups.append({"name": "predicted configuration", "stage": "predicted",
                               "configs": [seeded]})
        moe_flags = {"cpu_moe", "moe_cache_mib"} <= dims
        base = {"kv_k": "auto", "kv_v": "auto", "flash_attn": "auto"}
        if not vram_total_mib:
            groups.append({"name": "cpu-only", "stage": "placement",
                           "configs": [{"gpu_layers": 0, **base}]})
        elif is_moe and moe_flags:
            # Automatic fit must stay free of expert-buffer overrides: the pinned fitter
            # aborts when -ngl or tensor-buffer overrides are already set (common/fit.cpp).
            groups.append({"name": "automatic placement", "stage": "placement",
                           "configs": [{"gpu_layers": None, **base}]})
            host = {"cpu_moe": True, "moe_cache_mib": 512, "moe_cache_cpu_share": 0.5, "flash_attn": "on"}
            host = {k: v for k, v in host.items() if k in dims or k == "cpu_moe"}
            ladder = [999, 26, 14]
            groups.append({"name": "host-expert placements", "stage": "placement",
                           "configs": [{"gpu_layers": n, **base, **host} for n in ladder]})
            # Phase 15 A3: the expert cache is a searched parameter, and its ladder is
            # derived from what this model + card can actually hold (memory-screened),
            # never a fixed list and never "as big as possible". Deltas, so each merges
            # onto the best explicit placement found so far.
            cache_sizes = _cache_ladder(gg, context_tokens, vram_total_mib, vram_free_mib, ram_available_mib, dims)
            if cache_sizes:
                configs = []
                for c in cache_sizes:
                    cfg = {"moe_cache_mib": c, "cpu_moe": True, "flash_attn": "on"}
                    if "moe_cache_cpu_share" in dims:
                        cfg["moe_cache_cpu_share"] = 0.5
                    configs.append(cfg)
                groups.append({"name": "expert cache size", "stage": "cache", "configs": configs})
            if "moe_cache_cpu_share" in dims:
                # Zero CPU share (upload every miss) is a real strategy, not a default:
                # pinned host experts upload at link speed and often beat CPU math.
                groups.append({"name": "CPU share of cache misses", "stage": "share",
                               "configs": [{"moe_cache_cpu_share": 0.0}, {"moe_cache_cpu_share": 1.0}]})
            if "load_mode" in dims:
                # Pinned host experts upload at full link speed; mmap'd ones do not (docs/moe-cache.md).
                groups.append({"name": "host expert pinning", "stage": "load-mode",
                               "configs": [{"load_mode": "none"}, {"load_mode": "dio"}]})
            calibrated = _calibrated_cache_groups(prior, dims, cache_sizes, context_tokens)
            groups.extend(calibrated)
        else:
            groups.append({"name": "dense placements", "stage": "placement", "configs": [
                {"gpu_layers": None, **base},                       # automatic fit
                {"gpu_layers": 999, **base},                        # everything on the GPU
            ]})
            groups.append({"name": "attention and KV", "stage": "attention", "configs": [
                {"flash_attn": "on"},
                {"flash_attn": "off"},
                {"flash_attn": "on", "kv_k": "q8_0", "kv_v": "q8_0"},
            ]})
        groups.append({"name": "CPU fallback", "stage": "fallback",
                       "configs": [{"gpu_layers": 0, **base}]})
    elif backend_id == "strata":
        # Strata manages its own placement (its launcher plans expert residency,
        # KV split and microbatch itself); drafting is the real tuning axis.
        groups.append({"name": "Strata managed execution (drafting)", "stage": "residency",
                       "configs": [{"gpu_layers": None, "extra_args": ["--draft", "off"]}] +
                                  ([{"gpu_layers": None, "extra_args": ["--draft", "on"]}]
                                   if "draft" in dims else [])})
    else:
        groups.append({"name": "expert residency", "stage": "residency",
                       "configs": [{"cpu_moe": False}] + ([{"cpu_moe": True}] if is_moe and "cpu_moe" in dims else [])})
        if is_moe and "cpu_moe" in dims:
            host = {"cpu_moe": True}
            # Explicit host budgets. With the backend's defaults, archived startups on the reference
            # machine pinned 11,380 MiB of experts and then failed to pin the 8 GiB host KV; this
            # pair is the one that served (docs/compatibility.md, logs/ninfer-20261122-201621.log).
            budgets = {}
            if "expert_host_mib" in dims:
                budgets["expert_host_mib"] = 6144
            if "host_kv_mib" in dims:
                budgets["host_kv_mib"] = 1024
            extra = [{**host, **budgets}] if budgets else []
            if "moe_cache_mib" in dims:
                extra += [{**host, **budgets, "moe_cache_mib": c} for c in (256, 1024)]
            if "expert_dma_share" in dims:
                extra += [{**host, **budgets, "expert_dma_share": s} for s in (0.0, 1.0)]
            if extra:
                groups.append({"name": "host expert budgets, cache and GPU share", "stage": "budgets",
                               "configs": extra})
    if llama and not focused and "batch" in dims:
        groups.append({"name": "prompt batching", "stage": "batch", "configs": [{"batch": 256}, {"batch": 512}]})
    if llama and not focused and is_moe and "n_cpu_moe" in dims and gg is not None:
        kv = getattr(gg, "kv", {})
        arch = kv.get("general.architecture")
        count = kv.get(f"{arch}.block_count")
        if isinstance(count, int) and count > 1:
            # --n-cpu-moe N keeps the experts of the FIRST N layers on the CPU (the build's
            # own --help): an honest label, deliberately not "loop-aware".
            groups.append({"name": "partial CPU expert placement (first N layers)", "stage": "placement",
                           "configs": [{"gpu_layers": 999, "n_cpu_moe": count // 2, **base}]})
        # P0 / Task 1 — model-specific execution for looped architectures, in BOTH
        # directions, expressed exactly via tensor overrides derived from the file's loop
        # metadata and its real expert tensor names: repeated experts in RAM (forward) and
        # repeated experts on GPU with the once-run outer experts in RAM (reverse). Neither
        # is assumed faster; the memory planner screens each (on small cards both are
        # excluded with the reason shown), and only a measured, verified win promotes one.
        # --n-cpu-moe can NOT express either (first-N is not the revisited region).
        # Requires --override-tensor in the build and explicit -ngl (the auto-fitter
        # aborts when overrides are set).
        if str(arch).endswith("_loop") and isinstance(count, int) and count > 1 and \
                ("override_tensor" in dims or "--override-tensor" in dims or "-ot" in dims):
            try:
                from ..performance.moe_plan import loop_expert_override
                specs = [s for d in ("forward", "reverse")
                         if (s := loop_expert_override(gg, {}, direction=d))]
            except (AttributeError, KeyError, ValueError, TypeError):
                specs = []
            if specs:
                groups.append({"name": "loop-aware expert placement (EXPERIMENTAL: tensor override)",
                               "stage": "placement",
                               "configs": [{"gpu_layers": 999, "extra_args": s["flags"],
                                            "cpu_expert_blocks": s["cpu_expert_blocks"],
                                            "loop_direction": s["direction"], **base} for s in specs]})
    if llama and not focused and "ubatch" in dims and objective != "server":
        # The microbatch sizes the attention/compute scratch buffers: for architectures
        # with a large attention workspace it decides whether a context fits at all.
        kv = getattr(gg, "kv", {}) if gg is not None else {}
        looped = str(kv.get("general.architecture", "")).endswith("_loop")
        ub_configs = [{"ubatch": 256}, {"ubatch": 128}]
        if looped:
            # Task 3 (issue #32910): below the scheduler weight-copy cliff (ub 28 CUDA),
            # the ~GiB compute term collapses to ~56 MiB. A diagnostic candidate with a
            # real, known cost — prompts process proportionally slower at 28 tokens per
            # microbatch — measured, never promoted on memory savings alone.
            ub_configs = [{"ubatch": 28}] + ub_configs
        groups.append({"name": "microbatch size", "stage": "ubatch", "configs": ub_configs})
        if looped and "op_offload" in dims:
            # The other documented workaround: keep host operations on the host so the
            # scheduler never copies their weights. Also measured with its own cost.
            groups.append({"name": "host op execution (avoids scheduler copies, slower prompt processing)",
                           "stage": "op-offload",
                           "configs": [{"extra_args": ["--no-op-offload"]}]})
    if llama and not focused and vram_total_mib and (gg is not None or planner):
        request = {"context_tokens": context_tokens, **base}
        if measured_cliff:
            request["measured_cliff"] = measured_cliff   # load-measured numbers beat the model
        if planner is None:
            from ..performance.memory_plan import recommend_placement
        try:
            plan = (planner(request) if planner else recommend_placement(
                gg, request, vram_total_mib, vram_free_mib, ram_available_mib))
            candidate = dict((plan.get("recommendation") or {}).get("config") or {})
            if candidate and candidate.pop("context_tokens", context_tokens) == context_tokens:
                if not is_moe:
                    candidate.pop("cpu_moe", None)
                    candidate.pop("moe_cache_mib", None)
                position = next(i for i, g in enumerate(groups) if g["stage"] == "placement") + 1
                groups.insert(position, {"name": "planner placement", "stage": "placement", "configs": [candidate]})
        except (AttributeError, KeyError, ValueError, TypeError, OSError):
            log.debug("Placement recommendation unavailable", exc_info=True)
    if backend_id == "strata" and gg and gg.kv.get("general.architecture") == "qwen4exp":
        for group in groups:
            group["name"] = "Qwen4 multi-token prediction"
            group["configs"] = [{"gpu_layers": None, "extra_args": ["--mtp", mode]} for mode in ("on", "off")]
    if objective == "server":
        for group in groups:
            group["configs"] = [{**c, "parallel_slots": concurrency} for c in group["configs"]]
    if incumbent is not None:
        groups.insert(0, {"name": "saved incumbent", "stage": "incumbent", "configs": [dict(incumbent)]})
    return {"groups": groups, "backend_id": backend_id}


def _cache_ladder(gg: Any, context_tokens: int, vram_total: int | None, vram_free: int | None,
                  ram_avail: int | None, dims: set[str]) -> list[int]:
    """Expert-cache sizes worth measuring: memory-screened, largest first.

    Sizes the planner rejects (they would push KV or compute buffers into shared
    GPU memory) are not measured — a load that pages proves nothing about cache
    sizing. Falls back to the previous fixed ladder when the planner cannot run.
    """
    if gg is None:
        return [2048, 1024, 256]
    try:
        from ..performance.moe_plan import cache_ladder, moe_facts
        rows = cache_ladder(gg, moe_facts(gg), {"context_tokens": context_tokens}, {}, dims,
                            vram_total_mib=vram_total, vram_free_mib=vram_free,
                            ram_available_mib=ram_avail,
                            build=None)
        fits = [r["moe_cache_mib"] for r in rows if r["fits"]]
        if fits:
            return fits
    except (AttributeError, KeyError, ValueError, TypeError):
        pass
    return [2048, 1024, 256]


def _calibrated_cache_groups(prior: list[dict] | None, dims: set[str],
                             tested_ladder: list[int], context_tokens: int) -> list[dict[str, Any]]:
    """Phase 15 A4 — calibrated expert-cache search groups from prior measurements.

    Real measured (cache, share) points of this model on this computer decide
    which untested combination to try next (interpolated between measured sizes,
    one extrapolation step at most). Only measurements taken at THIS context are
    used: cache hit rates depend on context fill, so a 4K measurement must never
    rank cache sizes for a 32K search. Candidates are labeled ESTIMATED in the
    group name: they still have to win a real benchmark.
    """
    if not prior or "moe_cache_mib" not in dims:
        return []
    try:
        from ..performance.moe_plan import calibrated_cache_candidates, measured_cache_points
        points = measured_cache_points(prior, context_tokens)
        already = {(p["moe_cache_mib"], p["moe_cache_cpu_share"]) for p in points}
        already |= {(c, None) for c in tested_ladder} | {(c, 0.5) for c in tested_ladder}
        cands = [c for c in calibrated_cache_candidates(points, dims, already, tested_ladder)
                 if c.get("worth_testing")][:2]
        if not cands:
            return []
        configs = []
        for c in cands:
            cfg = {"moe_cache_mib": c["moe_cache_mib"], "cpu_moe": True, "flash_attn": "on"}
            if c["moe_cache_cpu_share"] is not None and "moe_cache_cpu_share" in dims:
                cfg["moe_cache_cpu_share"] = c["moe_cache_cpu_share"]
            configs.append(cfg)
        return [{"name": "calibrated expert cache (ESTIMATED candidates, verified by measurement)",
                 "stage": "cache-calibrated", "configs": configs}]
    except (AttributeError, KeyError, ValueError, TypeError):
        return []


SEED_FIELDS = ("gpu_layers", "flash_attn", "kv_k", "kv_v", "ubatch", "cpu_moe", "moe_cache_mib",
               "moe_cache_cpu_share", "threads")
SEED_EXPERT_FIELDS = ("cpu_moe", "moe_cache_mib", "moe_cache_cpu_share")


def seed_config(seed: dict, dims: set[str], is_moe: bool) -> dict | None:
    """The predicted configuration reduced to settings this backend can be given.

    Expert settings are dropped for models without experts (or when experts stay on
    the GPU), and anything outside the backend's tuning dimensions is dropped too.
    A prediction without a GPU layer count has nothing to add beyond the standard
    references, and "auto" is the engine default rather than a predicted setting.
    """
    out = {k: seed[k] for k in SEED_FIELDS if k in seed and k in dims}
    if not is_moe or out.get("cpu_moe") is not True:
        for k in SEED_EXPERT_FIELDS:
            out.pop(k, None)
    if out.get("gpu_layers") is None:
        return None
    for k in ("kv_k", "kv_v", "flash_attn"):
        if out.get(k) == "auto":
            out.pop(k, None)
    return out or None


# Phase 15 A5 — workload presets: the context that is optimal for one shape of use is
# not optimal for another, so the search measures the shape the user actually runs.
# "max_context" and "server" objectives derive their own workloads.
WORKLOAD_PRESETS: dict[str, dict[str, int]] = {
    "short": {"prompt_tokens": 512, "output_tokens": 128},        # short prompt, short reply
    "balanced": {"prompt_tokens": 1024, "output_tokens": 256},    # the general case
    "long_prompt": {"prompt_tokens": 8192, "output_tokens": 256},  # long document in, short reply out
    "long_response": {"prompt_tokens": 512, "output_tokens": 1024},  # short prompt, long reply out
    "chat": {"prompt_tokens": 2048, "output_tokens": 512},        # interactive back-and-forth
    "throughput": {"prompt_tokens": 4096, "output_tokens": 512},  # throughput-oriented batch work
}


def workload_of(preset: str | dict | None) -> dict[str, int]:
    """Resolve a workload preset name to its token counts (balanced default; dict passthrough)."""
    if isinstance(preset, dict) and preset.get("prompt_tokens"):
        return {"prompt_tokens": int(preset["prompt_tokens"]), "output_tokens": int(preset.get("output_tokens", 256))}
    return dict(WORKLOAD_PRESETS.get(str(preset or "balanced"), WORKLOAD_PRESETS["balanced"]))


class AutoTuner:
    def __init__(self, runner, runtime: Any, adapter: Any, db, artifact_path: str,
                 artifact_id: str, is_moe: bool):
        self.runner = runner
        self.runtime = runtime
        self.adapter = adapter
        self.db = db
        self.artifact_path = artifact_path
        self.artifact_id = artifact_id
        self.is_moe = is_moe
        self.cancel = False
        self._request_task: asyncio.Task | None = None
        self.events: list[dict[str, Any]] = []
        self.owner: str | None = None            # exclusive job id that holds the runtime
        self.on_verified: Callable[[], None] | None = None
        self.prior: list[dict[str, Any]] = []    # earlier benchmark rows under the same identity
        self.seed: dict[str, Any] | None = None  # Stage A prediction to measure first
        self.measured_cliff: dict[str, Any] | None = None  # load-measured allocation cliff (Task 2)
        self.job_id: str | None = None           # optimization-run record this run belongs to
        self.current_identity: Callable[[], str | None] | None = None
        self.fingerprint: str | None = None      # evidence identity of what is being measured
        self.engine_tag: str | None = None       # set for cross-engine runs: tags every event

    def _repeat_recorder(self, config, stage, objective, capacity, workload, identity):
        if self.job_id is None or self.db is None:
            return None
        measurement = uuid.uuid4().hex
        def record(repeat, client, result):
            evidence = {"artifact_id": self.artifact_id, "fingerprint": self.fingerprint,
                        "backend": self.adapter.backend_id, "launch": identity, "stage": stage,
                        "objective": objective, "config": config, "context_tokens": capacity,
                        "requested": workload, "result": result}
            self.db.record_repeat(self.job_id, measurement, repeat, client, evidence)
        return record

    def _verify_launch(self):
        if not self.job_id:
            return None
        if not self.fingerprint or (self.current_identity and self.current_identity() != self.fingerprint):
            raise ValueError("model or backend identity changed before trial")
        pid, argv = self.adapter.running_command()
        if self.adapter.backend_id == "llama.cpp" and "-m" in argv:
            model = argv[argv.index("-m") + 1]
        elif self.adapter.backend_id == "strata" and "--family" in argv and "--model" in argv:
            from ..backends.strata import qwen_profile
            profile = qwen_profile(self.artifact_path)
            if not profile or profile["family"] != argv[argv.index("--family")+1] or profile["variant"] != argv[argv.index("--model")+1]:
                raise ValueError("running Strata build differs from selected artifact")
            model = self.artifact_path
        elif "--model-path" in argv:
            # e.g. Strata: the launcher argv records the model it was given.
            model = argv[argv.index("--model-path") + 1]
        else:
            suffix = Path(self.artifact_path).suffix.lower()
            matches = [a for a in argv if isinstance(a, str) and a.lower().endswith(suffix)
                       and Path(a).is_file()]
            model = matches[0] if matches else None
            if model is None:
                raise ValueError("running backend command line does not name the model file")
        if Path(model).resolve() != Path(self.artifact_path).resolve() or self.runtime.artifact_id != self.artifact_id:
            raise ValueError("running backend model argument differs from selected artifact")
        return {"pid": pid, "model_path": model, "source": "ready backend process command line"}

    def request_cancel(self) -> None:
        self.cancel = True
        if self._request_task:
            self._request_task.cancel()

    async def _requests(self, awaitable):
        self._request_task = asyncio.create_task(awaitable)
        try:
            if self.cancel:
                self._request_task.cancel()
            return await self._request_task
        finally:
            self._request_task = None

    def _emit(self, e: dict[str, Any]) -> None:
        e["ts"] = time.time()
        e.setdefault("label", STAGE_LABELS.get(e.get("stage"), e.get("stage", "")))
        if self.engine_tag:
            e.setdefault("engine", self.engine_tag)
        self.events.append(e)

    # ------------------------------------------------------------ planning
    def _load_metadata(self) -> Any:
        """Model facts for the planner: GGUF metadata, or the manifest dict for a .ninfer artifact.

        None when unreadable: the load attempt then reports the precise reason.
        """
        try:
            if self.adapter.backend_id in ("llama.cpp", "llamacpp", "strata"):
                from ..models.gguf import read_metadata_shards
                return read_metadata_shards(self.artifact_path)
            from ..models.ninfer import read_ninfer_manifest
            return read_ninfer_manifest(self.artifact_path)
        except Exception:
            return None

    def _screen(self, config: dict[str, Any], context_tokens: int,
                gg: Any, vram_total: int | None, vram_free: int | None, ram_avail: int | None) -> tuple[str, str]:
        """Planner verdict for a candidate: 'run' or 'skip' with the reason."""
        if self.adapter.backend_id == "llama.cpp" and config.get("gpu_layers", 999) is None:
            return "run", "automatic placement is resolved by the backend"
        if self.adapter.backend_id == "strata":
            # The launcher plans expert residency, KV split and microbatch itself;
            # a llama.cpp memory model of that placement would be fiction, not a screen.
            return "run", "Strata manages its own placement"
        if gg is None or vram_total is None:
            return "run", ""
        try:
            import psutil
            from ..performance.memory_plan import memory_plan, ninfer_memory_plan
            if ram_avail is None:
                ram_avail = int(psutil.virtual_memory().available / 1048576)
            if isinstance(gg, dict):   # .ninfer manifest
                size = Path(self.artifact_path).stat().st_size
                measured = None
                if self.db is not None and hasattr(self.db, "get_json"):
                    measured = self.db.get_json(f"measured_placement:ninfer:{self.artifact_id}")
                plan = ninfer_memory_plan(size, {**config, "context_tokens": context_tokens}, vram_total,
                                          vram_free, ram_avail, manifest=gg, measured=measured)
            else:
                cfg = {**config, "context_tokens": context_tokens}
                if self.measured_cliff:
                    cfg["measured_cliff"] = self.measured_cliff
                plan = memory_plan(gg, cfg, vram_total, vram_free, ram_avail)
        except Exception as e:  # advisory only
            return "run", f"planner unavailable ({type(e).__name__})"
        if plan.get("feasibility") == "NEEDS_MORE_MEMORY":
            reasons = plan.get("warnings") or ["planner predicts it does not fit"]
            return "skip", str(reasons[0])[:160]
        return "run", plan.get("feasibility", "")

    # ------------------------- allocation cliff probe (reliability pass: concerns 1-2)
    def _probe_identity(self, gg: Any, context_tokens: int, family_cfg: dict[str, Any]) -> dict[str, Any] | None:
        """The full family identity of a probe load (reliability concern 1).

        Every dimension that can change graph allocation: exact model hash and quant,
        hardware fingerprint and GPUs, backend executable hash and build, context and
        slots, placement, attention and op-offload modes, batch and KV types.
        """
        manifest = getattr(self.adapter, "manifest", None)
        artifact = None
        if self.db is not None and hasattr(self.db, "query"):
            try:
                rows = self.db.query("SELECT sha256, quant FROM model_artifacts WHERE id=?",
                                     (self.artifact_id,))
                artifact = rows[0] if rows else None
            except Exception:
                artifact = None
        hw = None
        if self.db is not None and hasattr(self.db, "get_json"):
            try:
                hw = self.db.get_json("hardware_last_scan") or {}
            except Exception:
                hw = None
        from ..performance.alloc_evidence import family_dimensions
        cfg = {**family_cfg, "context_tokens": context_tokens}
        return family_dimensions(
            backend_id=self.adapter.backend_id,
            backend_build=getattr(manifest, "build", None),
            backend_sha256=getattr(manifest, "executable_sha256", None),
            hardware_fingerprint=(hw or {}).get("fingerprint"),
            gpu_names=[g.get("name") for g in ((hw or {}).get("hardware", {}).get("gpus") or [])
                       if isinstance(g, dict)],
            artifact_sha256=(artifact or {}).get("sha256"),
            quant=(artifact or {}).get("quant"),
            arch=(getattr(gg, "kv", {}) or {}).get("general.architecture"),
            config=cfg)

    def _probe_family(self, dims: set[str]) -> dict[str, Any]:
        """The placement family the probe measures: the one the search cares about.

        Host-resident experts (when this backend can express them) with every shared
        weight on the GPU — the family whose candidates live or die by the cliff.
        """
        return {"gpu_layers": 999, "cpu_moe": bool(self.is_moe) and "cpu_moe" in dims,
                "flash_attn": "auto"}

    async def _probe_one(self, spec: dict[str, Any], context_tokens: int,
                         family_cfg: dict[str, Any]) -> dict[str, Any]:
        """One load: record the engine's own compute reservation and the load duration.

        Load duration is tracked separately from inference timing — a probe runs no
        inference at all.
        """
        from ..backends.base import RuntimeConfig
        row: dict[str, Any] = {"ubatch": spec["ubatch"], "ok": False}
        try:
            cfg = RuntimeConfig(model_path=self.artifact_path, context_tokens=context_tokens,
                                ubatch=spec["ubatch"],
                                **{k: v for k, v in family_cfg.items() if k != "extra_args"},
                                extra_args=list(family_cfg.get("extra_args") or []))
            t0 = time.time()
            start = await self.runtime.start(cfg, artifact_id=self.artifact_id, timeout_s=600,
                                             adapter=self.adapter, owner=self.owner)
            if start.get("ok"):
                row["load_s"] = round(time.time() - t0, 1)
                placement_fn = getattr(self.adapter, "measured_placement", None)
                measured = (await placement_fn() or {}) if callable(placement_fn) else {}
                row["compute_device_mib"] = measured.get("compute_device_mib")
                row["kv_device_mib"] = measured.get("kv_device_mib")
                row["weights_host_mib"] = measured.get("weights_host_mib")
                row["ok"] = bool(measured.get("complete")) and row["compute_device_mib"] is not None
            else:
                row["error"] = str(start.get("problems"))[:200]
                row["load_failed"] = True
        except Exception as e:
            row["error"], row["load_failed"] = f"{type(e).__name__}: {e}"[:200], True
        finally:
            await self.runtime.stop()
        return row

    def _next_probe_ubatch(self, points: list[dict[str, Any]], hint: dict[str, Any] | None) -> int | None:
        """The most informative next microbatch, or None when evidence suffices.

        Adaptive rule (reliability concern 2): start just below the predicted (or hinted)
        cliff; probe another size ONLY while the result can clarify feasibility or
        bracket the suspected cliff. ``CLIFF_PROBE_MAX_LOADS`` bounds every decision —
        a maximum, never a quota.
        """
        from ..performance.memory_plan import INKLING_SCHED_UB_THRESHOLD
        predicted_below = max(8, INKLING_SCHED_UB_THRESHOLD["cuda"] - 1)
        predicted_above = min(512, INKLING_SCHED_UB_THRESHOLD["cuda"] * 2)
        asked = sorted((p["ubatch"] for p in points), reverse=True)
        tried = {p["ubatch"]: p for p in points}

        def pick(ub: int | None) -> int | None:
            return ub if ub and 8 <= ub <= 512 and ub not in tried else None

        if not asked:
            hinted = (hint or {}).get("below_ubatch")
            return pick(min(hinted, predicted_below) if hinted else predicted_below)
        lowest, highest = asked[-1], asked[0]
        low, high = tried[lowest], tried[highest]
        low_small = low.get("ok") and (low.get("compute_device_mib") or 0) < CLIFF_GIB_SCALE_MIB
        if not low.get("ok"):
            # Even the smallest tried size fails: step UP toward feasibility.
            return pick(min(512, max(predicted_above, lowest * 2)))
        if not low_small:
            # Big at the smallest tried size: descend toward the cliff.
            return pick(max(8, lowest // 2))
        if any(not tried[u].get("ok") for u in asked if u > lowest):
            return None          # a failed size above the working one brackets the cliff: done
        if highest >= 512:
            return None          # small everywhere tried: no cliff within the budget range
        # Small at the bottom; check the predicted high side (then doubling) to locate the
        # boundary between the small and GiB-scale paths.
        return pick(predicted_above) or pick(min(512, highest * 2))

    def _cliff_from_points(self, points: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The allocation boundary: a sharp drop between adjacent measured points, or the
        transition from failed loads (above) to a loading size (below)."""
        ok = sorted((p for p in points if p.get("ok") and p.get("compute_device_mib") is not None),
                    key=lambda p: -p["ubatch"])
        for a, b in zip(ok, ok[1:]):
            ca, cb = float(a["compute_device_mib"]), float(b["compute_device_mib"])
            if ca > 0 and cb < ca / CLIFF_DROP_RATIO:
                return {"above_ubatch": a["ubatch"], "above_compute_mib": round(ca, 1),
                        "below_ubatch": b["ubatch"], "below_compute_mib": round(cb, 1)}
        failed = sorted((p for p in points if p.get("load_failed")), key=lambda p: -p["ubatch"])
        if failed and ok:
            highest_fail = failed[0]
            lowest_ok = min(ok, key=lambda p: p["ubatch"])
            if highest_fail["ubatch"] > lowest_ok["ubatch"]:
                return {"above_ubatch": highest_fail["ubatch"], "above_compute_mib": None,
                        "above_failed": True, "below_ubatch": lowest_ok["ubatch"],
                        "below_compute_mib": round(float(lowest_ok["compute_device_mib"]), 1)}
        return None

    async def _allocation_probe(self, gg: Any, context_tokens: int) -> dict[str, Any] | None:
        """Adaptive, family-scoped allocation probe (reliability concerns 1-2).

        - Consult valid previous evidence first: an EXACT family match performs ZERO
          loads; a RELATED family (same binary/machine/file/context/modes, different
          placement) only supplies a boundary hint for where this family's probe starts.
        - Probe the most informative size first; probe again only while the result can
          clarify feasibility or bracket the suspected cliff; stop at sufficient evidence.
        - ``CLIFF_PROBE_MAX_LOADS`` is a hard maximum, never a quota. Every probe is
          cancellable; partial evidence is persisted with what was measured so far.
        - Probes record allocations only. Performance is decided exclusively by benchmarks.
        """
        if self.db is None or not hasattr(self.db, "get_json"):
            return None
        from ..performance import alloc_evidence as ae
        try:
            dims_set = {d.key for d in self.adapter.tuning_dimensions()}
        except Exception:
            dims_set = set()
        family_cfg = self._probe_family(dims_set)
        dims = self._probe_identity(gg, context_tokens, family_cfg)
        if not dims or not dims.get("artifact_sha256"):
            return None                       # an unattributed probe would not be reusable evidence
        key = ae.exact_key(dims)
        stored = self.db.get_json(key)
        if ae.exact_match(stored, dims):
            self._emit({"stage": "probe_done", "reused": True,
                        "note": "allocation evidence for this exact configuration family was already "
                                "measured here; reusing it without new loads"})
            # A recorded no-cliff result is evidence too: reused without loads, and it
            # yields no planner override (the predicted model keeps applying).
            return ae.measured_cliff_for_planner(stored) if stored.get("detected") else None
        hint = None
        try:
            for r in (self.db.query("SELECT key FROM kv WHERE key LIKE 'alloc_cliff:%'") or []):
                rec = self.db.get_json(r["key"])
                if rec is not None and rec is not stored and ae.related_match(rec, dims):
                    hint = ae.boundary_hint(rec)
                    break
        except Exception:
            hint = None

        points: list[dict[str, Any]] = []
        total_load_s = 0.0
        while len(points) < CLIFF_PROBE_MAX_LOADS:
            if self.cancel:
                break                         # cancellable at every step; partial evidence kept
            ub = self._next_probe_ubatch(points, hint)
            if ub is None:
                break                         # sufficient evidence, or nothing useful left in budget
            self._emit({"stage": "probe", "ubatch": ub, "loads_done": len(points),
                        "loads_max": CLIFF_PROBE_MAX_LOADS,
                        "note": (f"probe {len(points) + 1}/{CLIFF_PROBE_MAX_LOADS}: one load at microbatch "
                                 f"{ub} to read the engine's own compute reservation"
                                 + (f" (related-family hint: boundary near ub {hint['below_ubatch']})"
                                    if hint else ""))})
            row = await self._probe_one({"ubatch": ub}, context_tokens, family_cfg)
            if row.get("load_s"):
                total_load_s += row["load_s"]
            points.append(row)
            self._emit({"stage": "probe_result", "ubatch": ub, "ok": row.get("ok"),
                        "compute_mib": row.get("compute_device_mib"), "load_s": row.get("load_s"),
                        "error": row.get("error")})
        cliff = self._cliff_from_points(points)
        record = {
            "family": dims, "points": points, "cliff": cliff,
            "detected": cliff is not None, "ts": _now(),
            "load_seconds_total": round(total_load_s, 1),
            "evidence": "MEASURED_LOCAL",
            "note": ("allocation probe: measured compute reservations on this machine, this exact "
                     "configuration family; allocations only — performance is decided exclusively "
                     "by benchmarks"),
        }
        if self.cancel and not points:
            return None
        try:
            self.db.set_json(key, record)     # partial evidence survives cancellation
        except Exception:
            pass
        self._emit({"stage": "probe_done", "detected": record["detected"], "loads": len(points),
                    "load_seconds_total": record["load_seconds_total"],
                    **({"cliff": cliff} if cliff else {})})
        if not record["detected"]:
            return None
        return ae.measured_cliff_for_planner(record)

    # -------------------------------------------------------------- search
    async def run(self, objective: str = "balanced", trial_repeats: int = 1,
                  verify_repeats: int = 3, progress_cb=None, context_tokens: int = 4096,
                  incumbent: dict | None = None, workload: dict | None = None,
                  concurrency: int = 2, prepare_note: str | None = None,
                  focused: bool = False) -> dict[str, Any]:
        from ..backends.base import RuntimeConfig

        if verify_repeats < 2 or not 1 <= trial_repeats <= verify_repeats:
            raise ValueError("verification requires at least as many repeats as screening")
        started = self._started = time.time()
        self._emit({"stage": "inspect", "objective": objective, "context_tokens": context_tokens,
                    "backend_id": self.adapter.backend_id, "is_moe": self.is_moe})
        self._emit({"stage": "prepare", "status": "ready", "note": prepare_note or "native artifact for this backend"})

        if objective == "max_context":
            # Find the best placement at the base context once, then climb fills with it.
            base = await self.run("speed", trial_repeats, verify_repeats, progress_cb, min(4096, context_tokens),
                                  incumbent, workload, concurrency, prepare_note, focused)
            if not base.get("ok"):
                return {**base, "objective": objective}
            candidate = await self._max_context(base, verify_repeats, context_tokens, progress_cb)
            if incumbent is None or not candidate.get("ok") or self.cancel:
                return candidate
            baseline = candidate
            if candidate["winner"]["config"] != incumbent:
                baseline = await self._max_context({"winner": {"config": incumbent}}, verify_repeats,
                                                   context_tokens, progress_cb)
                if not baseline.get("ok"):
                    return {**baseline, "reason": "saved incumbent fill could not be verified"}
                candidate["incumbent_attempts"] = baseline["attempts"]
                if candidate["winner"]["minimum_tested_fill"] > max(
                        r["prompt_tokens"] for r in baseline["winner"]["trials"]):
                    return candidate
            return {**baseline, "challenger_attempts": candidate.get("attempts", []), "reference_source": "saved incumbent",
                    "conclusion": "baseline-retained-no-significant-win"}

        workload = workload_of(workload)
        # Screening keeps the prompt short but keeps a REAL reply budget: a thinking
        # model spends its first ~100-200 tokens reasoning before it answers, so a
        # 64-token screen measures its deliberation and never sees the verification
        # code (found physically on Inkling in the Phase 21 acceptance run).
        screen_workload = {"prompt_tokens": min(256, workload["prompt_tokens"]),
                           "output_tokens": min(256, workload["output_tokens"])}
        dims = {d.key for d in self.adapter.tuning_dimensions()}
        gpus, _, _, _ = profiler.probe_gpus()
        vram_total = gpus[0].vram_total_mib if gpus else None
        vram_free = gpus[0].vram_free_mib if gpus else None
        gg = await _to_thread(self._load_metadata)
        ram_avail = None
        try:
            import psutil
            ram_avail = int(psutil.virtual_memory().available / 1048576)
        except Exception:
            ram_avail = None
        # Task 2 — bounded allocation probe: measure where THIS backend's compute
        # reservation actually drops (a load-measured cliff beats a predicted threshold).
        # Reused from evidence when this build/arch/context was already probed here.
        # The probe is llama.cpp-specific: its ladder and thresholds come from that
        # engine's CUDA scheduler; other engines manage their own allocation.
        self.measured_cliff = None
        if gg is not None and self.adapter.backend_id in ("llama.cpp", "llamacpp") and not self.cancel:
            try:
                self.measured_cliff = await self._allocation_probe(gg, context_tokens)
            except Exception as e:                       # probing is advisory; never block the search
                log.info("allocation probe skipped: %s", e)
                self.measured_cliff = None
        plan = build_plan(self.adapter.backend_id, self.is_moe, dims, gg, context_tokens,
                          vram_total, vram_free, ram_avail, incumbent, objective, concurrency,
                          seed=self.seed, prior=self.prior, measured_cliff=self.measured_cliff,
                          focused=focused)
        self._emit({"stage": "plan", "groups": [(g["name"], len(g["configs"])) for g in plan["groups"]],
                    "workload": workload, "screen_workload": screen_workload,
                    "note": "candidates are screened by the memory planner before any model load"})

        results: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        total_planned = sum(len(g["configs"]) for g in plan["groups"])

        async def measure(config: dict, repeats: int, stage: str, work: dict,
                          ctx: int = context_tokens) -> dict[str, Any]:
            row: dict[str, Any] = {"config": config, "stage": stage, "context_tokens": ctx}
            self._emit({"stage": stage, "config": config, "workload": work, "done": len(results) + 1,
                        "total": total_planned})
            t0 = time.time()
            runner = self.runner
            previous_recorder = getattr(runner, "record_repeat", None)
            saved = (getattr(runner, "auth_headers", None), getattr(runner, "cache_prompt_default", None),
                     getattr(runner, "context_capacity", None))
            try:
                cfg = RuntimeConfig(model_path=self.artifact_path, context_tokens=ctx,
                                    **{k: v for k, v in config.items() if k not in PLANNER_ONLY_KEYS})
                runner.cache_prompt_default = False if self.adapter.backend_id == "llama.cpp" else None
                runner.context_capacity = ctx          # bounds the reasoning headroom
                start = await self.runtime.start(cfg, artifact_id=self.artifact_id, timeout_s=420,
                                                 adapter=self.adapter, owner=self.owner)
                if start.get("ok"):
                    row["launch_identity"] = self._verify_launch()
                    runner.record_repeat = self._repeat_recorder(config, stage, objective, ctx, work, row["launch_identity"])
                    # The engine gets a new key on every start. Read it only now that it is
                    # running: taken before the start, this is the previous instance's key.
                    runner.auth_headers = (self.adapter.auth_headers()
                                           if callable(getattr(self.adapter, "auth_headers", None)) else {})
                    if getattr(runner, "telemetry", None):
                        health = await self.adapter.health()
                        runner.telemetry.set_backend_pid(health.get("pid"))
                    if objective == "server":
                        row.update(await self._requests(runner.concurrent_suite(self.runtime.port, work, repeats, concurrency)))
                    else:
                        suite = await self._requests(runner.run_suite(self.runtime.port, [work], repeats=repeats))
                        if suite:
                            row.update(suite[0])
                    row["load_s"] = start.get("load_s")
                    if getattr(runner, "telemetry", None):
                        row.update(_resource_peaks(runner.telemetry, t0))
                    # Phase 15 A5 — expert-cache telemetry, only when the backend actually
                    # exports counters. A build without them says so; nothing is fabricated.
                    metrics_fn = getattr(self.adapter, "parse_metrics", None)
                    if callable(metrics_fn):
                        try:
                            row["moe_telemetry"] = _moe_telemetry(await metrics_fn())
                        except Exception:
                            row["moe_telemetry"] = {"available": False, "counters": {},
                                                    "note": "expert-cache telemetry could not be read"}

                    # What the backend really allocated for this configuration, from its own load log.
                    placement_fn = getattr(self.adapter, "measured_placement", None)
                    if callable(placement_fn):
                        measured = await placement_fn()
                        if measured and measured.get("complete"):
                            row["measured_placement"] = measured
                            if hasattr(self.runtime, "measured"):
                                self.runtime.measured = measured
                            # P1 — did this build actually apply the requested expert
                            # placement and grant the full context? Recorded per trial.
                            from ..backends.placement import verify_placement_vs_config
                            row["placement_verification"] = verify_placement_vs_config(
                                {**{k: v for k, v in config.items() if k not in PLANNER_ONLY_KEYS},
                                 "context_tokens": ctx}, measured)
                    if (row.get("correctness") or {}).get("passed") and self.on_verified:
                        self.on_verified()
                else:
                    row["error"] = start.get("problems") or "load failed"
                    row["logs"] = (start.get("logs") or [])[-5:]
            except Exception as e:
                row["error"] = str(e)[:300] or type(e).__name__
            finally:
                runner.record_repeat = previous_recorder
                runner.auth_headers, runner.cache_prompt_default = saved[:2]
                runner.context_capacity = saved[2]
                await self.runtime.stop()
            trials = row.get("trials", [])
            scores = [score(t, objective) for t in trials]
            # A reply is complete when it used the whole token allowance OR ended because the
            # model finished ("stop"). Real models usually finish before the allowance: treating
            # that as a failure rejects every concise model. A reply that stopped for any other
            # reason before the allowance did not finish its work. Configurations are still only
            # compared when they did identical work (matched_trials: same prompt, same counts).
            eligible = (row.get("quality_ok") is True and (row.get("correctness") or {}).get("passed") is True
                        and len(scores) == repeats and all(v is not None for v in scores)
                        and placement_gate(row))
            if objective == "server":
                eligible = eligible and all(len(t.get("requests", [])) == concurrency and
                    all(verified_request(r, ctx) for r in t["requests"]) for t in trials)
            else:
                eligible = eligible and all(verified_request(t, ctx) for t in trials)
            if objective == "prefill":
                eligible = eligible and all(t.get("cache_n") == 0 for t in trials)
            row["score"] = statistics.median(scores) if eligible else None
            row["trial_scores"] = scores
            self._persist_trial(row, stage, objective, ctx, work)
            self._emit({"stage": stage + "_done", "config": config, "score": row["score"],
                        "decode_tps": row.get("decode_tps"), "prefill_tps": row.get("prefill_tps"),
                        "ttft_ms": row.get("ttft_ms"), "context_tokens": ctx,
                        "error": row.get("error"), "elapsed_s": round(time.time() - t0, 1)})
            if progress_cb:
                await progress_cb(self.events[-1])
            return row

        # ---- stage: plan filtering -------------------------------------------------
        best: dict[str, Any] | None = None
        seen: set[str] = set()

        def refinement_base(stage: str) -> dict[str, Any] | None:
            """Best eligible configuration to vary one dimension around.

            Groups that are complete configurations (placements, residency) have
            no base. Refinement groups build on the best *explicit* placement:
            merging expert-cache knobs onto the automatic placement would yield
            "auto-fit plus overrides", which this backend's fitter rejects.
            """
            if stage in ("placement", "residency", "fallback", "budgets", "predicted", "incumbent"):
                return None
            pool = [r for r in results if r["score"] is not None]
            if self.adapter.backend_id == "llama.cpp" and self.is_moe:
                pool = [r for r in pool if r["config"].get("gpu_layers") is not None]
            elif self.adapter.backend_id == "ninfer" and self.is_moe:
                # ninfer's cache and DMA knobs are only valid with host-resident experts.
                pool = [r for r in pool if r["config"].get("cpu_moe")]
            return dict(max(pool, key=lambda r: r["score"])["config"]) if pool else None

        for group in plan["groups"]:
            if self.cancel:
                break
            base_config = refinement_base(group["stage"])
            # Complete configurations on their own (the predicted one included) need no base.
            if group["stage"] not in ("placement", "residency", "fallback", "budgets", "predicted", "incumbent") and base_config is None:
                skipped.append({"stage": group["stage"], "group": group["name"],
                                "reason": "no eligible explicit placement to refine around"})
                continue
            for delta in group["configs"]:
                if self.cancel:
                    break
                config = {**base_config, **delta} if base_config else dict(delta)
                # Deduplicate twice (Task 2): identical dicts, and different dicts that
                # produce the same effective engine command (e.g. cache 0 vs unset).
                key = json.dumps(config, sort_keys=True, default=str)
                cmd_key = repr(engine_command_key(config))
                if key in seen or cmd_key in seen:
                    continue
                seen.add(key)
                seen.add(cmd_key)
                verdict, why = self._screen(config, context_tokens, gg, vram_total, vram_free, ram_avail)
                if verdict == "skip" and group["stage"] != "incumbent":
                    if focused and group["stage"] in ("placement", "residency"):
                        # A focused candidate is one of this engine's evidence-backed
                        # strategies (measured on this machine in earlier runs). The
                        # planner has no measurement for a new engine build yet, and a
                        # prediction must not delete the very comparison the user asked
                        # for: the load attempt decides, and the prediction stays
                        # attached to the row as a warning.
                        pass
                    else:
                        skipped.append({"config": config, "stage": group["stage"], "reason": f"planner: {why}"})
                        self._emit({"stage": "skip", "config": config, "reason": f"planner: {why}"})
                        continue
                row = await measure(config, trial_repeats, "trial", screen_workload)
                row["group"] = group["name"]
                if verdict == "skip":
                    row["planner_screen"] = {"verdict": "skip", "warning": why,
                                             "measured_anyway": True,
                                             "why": "focused cross-engine candidate: the load decides"}
                results.append(row)
                if row["score"] is not None and (best is None or row["score"] > best["score"]):
                    best = row
        out: dict[str, Any] = {"ok": False, "results": results, "skipped": skipped, "events": self.events,
                               "objective": objective, "context_tokens": context_tokens,
                               "backend_id": self.adapter.backend_id,
                               "screen_workload": screen_workload, "workload": workload,
                               "elapsed_s": round(time.time() - started, 1)}
        if self.cancel:
            return {**out, "reason": "canceled"}
        valid = [r for r in results if r["score"] is not None]
        if not valid:
            out["reason"] = "no eligible trial"
            out["detail"] = why_nothing_qualified(results)
            out["failed"] = [{"config": r["config"], "error": r.get("error")} for r in results]
            return out
        # The reference is what a user gets without optimizing: the first eligible
        # configuration of the first group (the backend's automatic placement). If
        # that could not run, the first eligible configuration is the disclosed reference.
        nominal = next(g["configs"][0] for g in plan["groups"] if g["stage"] in ("placement", "residency"))
        reference = next((r for r in valid if r["config"] == nominal), valid[0])
        out["reference_source"] = ("nominal default placement" if reference["config"] == nominal
                                   else "first eligible configuration (the nominal default could not run)")
        if incumbent is not None:
            reference = next((r for r in valid if r["config"] == incumbent), None)
            out["reference_source"] = "saved incumbent"
            if reference is None:
                return {**out, "reason": "saved incumbent could not be verified"}


        # ---- stage: refine on the full workload ------------------------------------
        # The reference is re-measured on the same full workload the challengers get;
        # screening used a shorter prompt, so its trials are not comparable with these.
        reference_full = await measure(reference["config"], trial_repeats, "refine", workload)
        reference_full["group"] = reference.get("group")
        out["reference_full"] = reference_full
        ranked = sorted((r for r in valid if r is not reference), key=lambda r: r["score"], reverse=True)
        refined: list[dict[str, Any]] = []
        for cand in ranked[:REFINE_TOP_K]:
            if self.cancel:
                break
            row = await measure(cand["config"], trial_repeats, "refine", workload)
            row["group"] = cand.get("group")
            refined.append(row)
        out["refined"] = refined
        if self.cancel:
            return {**out, "reason": "canceled"}
        if reference_full["score"] is None:
            return {**out, "reason": "reference failed on the full workload"}

        # ---- stage: verify reference and challengers on identical prompts -----------
        baseline = await measure(reference["config"], verify_repeats, "verify_reference", workload)
        out["baseline"] = baseline
        if self.cancel:
            return {**out, "reason": "canceled"}
        if baseline["score"] is None or not matched_trials(
                reference_full, {**baseline, "trials": baseline.get("trials", [])[:trial_repeats]}):
            return {**out, "reason": "reference verification failed"}
        # Challengers: better than the reference on the full workload at the same repeat count...
        pool = [r for r in refined if r["score"] is not None and r["score"] > reference_full["score"]
                and matched_trials(reference_full, r)]
        pool.sort(key=lambda r: r["score"], reverse=True)
        best_row, conclusion = baseline, "baseline-retained-no-significant-win"
        verification: list[dict[str, Any]] = []
        for cand in pool[:VERIFY_CHALLENGERS]:
            if self.cancel:
                break
            challenger = await measure(cand["config"], verify_repeats, "verify_challenger", workload)
            verification.append(challenger)
            if (challenger["score"] is not None and matched_trials(baseline, challenger)
                    and min(challenger["trial_scores"]) > max(baseline["trial_scores"])
                    and challenger["score"] > (1 + MIN_GAIN) * baseline["score"]
                    and challenger["score"] > best_row["score"]):
                best_row, conclusion = challenger, "candidate-wins"
        out["verification"] = verification
        if self.cancel:
            return {**out, "reason": "canceled"}

        # ---- stage: select ----------------------------------------------------------
        self._emit({"stage": "select", "conclusion": conclusion, "winner": best_row["config"]})
        out["uncertainty"] = _uncertainty(baseline, verification, conclusion)
        out["coverage"] = {
            "candidates_planned": total_planned, "candidates_run": len(results),
            "candidates_skipped_by_planner": len([s for s in skipped if s["reason"].startswith("planner")]),
            "backends_tested": [self.adapter.backend_id],
            "verified_repeats": verify_repeats, "min_gain": MIN_GAIN,
        }
        self._emit({"stage": "done", "conclusion": conclusion, "winner": best_row["config"]})
        out["elapsed_s"] = round(time.time() - started, 1)
        return {**out, "ok": True, "winner": {**best_row, "verified": True}, "conclusion": conclusion}

    def _persist_trial(self, row: dict[str, Any], stage: str, objective: str, ctx: int, work: dict[str, Any]) -> None:
        """Write one completed measurement to the benchmarks table at once.

        The row is tagged with the optimization job id, so every trial belongs to exactly
        one run and survives everything that can happen afterwards: cancellation, a failed
        verification, an exception while saving the profile, or the process dying. Rows from
        screening are marked quality_ok=0 (correctness was not verified for them); rows from
        the verification stages keep their measured quality flag.
        """
        if self.db is None or not self.job_id:
            return
        bid = uuid.uuid4().hex[:12]
        self.db.exec(
                "INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,"
                "fingerprint,decode_tps,prefill_tps,ttft_ms,prompt_tokens,output_tokens,peak_vram_mib,peak_ram_mib,"
                "quality_ok,error,job_id,source,provenance,started_at,finished_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (bid, self.artifact_id, self.adapter.backend_id,
                 getattr(getattr(self.adapter, "manifest", None), "build", None),
                 json.dumps({**(row.get("config") or {}), "context_tokens": ctx}),
                 json.dumps({**row, "requested": work, "stage": stage, "objective": objective}, default=str),
                 self.fingerprint or "unavailable", row.get("decode_tps"), row.get("prefill_tps"), row.get("ttft_ms"),
                 row.get("prompt_tokens"), row.get("output_tokens"), row.get("peak_vram_mib"),
                 row.get("peak_ram_mib"),
                 int(bool(self.fingerprint and stage.startswith("verify") and row.get("score") is not None)),
                 (str(row.get("error"))[:300] if row.get("error") else None),
                 self.job_id, "optimizer", stage, _now(), _now()))

    async def _max_context(self, base: dict[str, Any], verify_repeats: int, max_capacity: int,
                           progress_cb=None) -> dict[str, Any]:
        """Climb context fills with the placement that won at the base context."""
        config = dict(base["winner"]["config"])
        attempts: list[dict[str, Any]] = []
        winner: dict[str, Any] | None = None

        async def measure(capacity: int) -> dict[str, Any]:
            target = {"prompt_tokens": max(1, int((capacity - 64) * 0.85)), "output_tokens": 64}
            row: dict[str, Any] = {"config": config, "requested": target, "context_tokens": capacity}
            self._emit({"stage": "verify_context", "context_tokens": capacity, "fill_tokens": target["prompt_tokens"]})
            from ..backends.base import RuntimeConfig
            runner = self.runner
            previous_recorder = getattr(runner, "record_repeat", None)
            saved = (getattr(runner, "auth_headers", None), getattr(runner, "cache_prompt_default", None))
            try:
                runner.cache_prompt_default = False if self.adapter.backend_id == "llama.cpp" else None
                runner.context_capacity = capacity
                start = await self.runtime.start(
                    RuntimeConfig(model_path=self.artifact_path, context_tokens=capacity,
                                  **{k: v for k, v in config.items() if k not in PLANNER_ONLY_KEYS}),
                    artifact_id=self.artifact_id, timeout_s=900, adapter=self.adapter,
                    owner=self.owner)
                if start.get("ok"):
                    row["launch_identity"] = self._verify_launch()
                    runner.record_repeat = self._repeat_recorder(config, "verify_context", "max_context", capacity, target, row["launch_identity"])
                    runner.auth_headers = (self.adapter.auth_headers()      # only valid once this engine is running
                                           if callable(getattr(self.adapter, "auth_headers", None)) else {})
                    suite = await self._requests(runner.run_suite(self.runtime.port, [target], repeats=verify_repeats))
                    if suite:
                        row.update(suite[0])
                    placement = getattr(self.adapter, "measured_placement", None)
                    if callable(placement):
                        measured = await placement() or {}
                        row["backend_slot_tokens"] = measured.get("scalars", {}).get("n_ctx_slot")
                    if (row.get("correctness") or {}).get("passed") and self.on_verified:
                        self.on_verified()
                else:
                    row["error"] = start.get("problems") or "load failed"
            except Exception as e:
                row["error"] = str(e)[:300]
            finally:
                runner.record_repeat = previous_recorder
                runner.auth_headers, runner.cache_prompt_default = saved
                await self.runtime.stop()
            trials = row.get("trials", [])
            scores = [score(t, "speed") for t in trials]
            limit = min(capacity, row.get("backend_slot_tokens") or capacity)
            eligible = (len(trials) == verify_repeats and row.get("quality_ok") is True
                        and (row.get("correctness") or {}).get("passed") is True
                        and all(verified_request(t, limit) for t in trials)
                        and all(v is not None for v in scores))
            row["score"] = statistics.median(scores) if eligible else None
            self._persist_trial(row, "verify_context", "max_context", capacity, target)
            self._emit({"stage": "verify_context_done", "config": config, "context_tokens": capacity,
                        **{k: row.get(k) for k in ("score", "decode_tps", "prefill_tps", "ttft_ms", "error")}})
            if progress_cb:
                await progress_cb(self.events[-1])
            return row

        # The climb is bounded by the user's request and the backend's own context limit
        # (1M) — not by an arbitrary cap (Phase 15 B3). A capacity that will not load ends
        # the climb with its planner reason; a slow but loading capacity is a valid result.
        ceiling = min(max_capacity, 1_048_576)
        ladder = [c for c in (8192, 16384, 32768, 65536, 131072, 262144, 524288) if c < ceiling] + [ceiling]
        for capacity in ladder:
            if self.cancel:
                break
            attempt = await measure(capacity)
            attempts.append(attempt)
            fills = [t.get("prompt_tokens") for t in attempt.get("trials", [])]
            if attempt["score"] is None:
                break   # the first capacity that fails ends the climb
            if winner is None or min(fills) > winner["minimum_tested_fill"]:
                winner = {**attempt, "minimum_tested_fill": min(fills), "requested": attempt["requested"],
                          "context_tokens": capacity, "config": config}
        # The same top-level shape as every other objective: `ok` and `winner` are what the
        # profile saver and the UI key on. (A successful climb used to return the bare
        # measurement row, which read as a failure and saved nothing.)
        if self.cancel:
            return {"ok": False, "reason": "canceled", "attempts": attempts, "events": self.events,
                    "objective": "max_context", "workload": base.get("workload"),
                    "screen_workload": base.get("screen_workload")}
        if winner is None:
            return {"ok": False, "reason": "no verified fill", "attempts": attempts, "events": self.events,
                    "objective": "max_context", "results": base.get("results"), "skipped": base.get("skipped"),
                    "workload": base.get("workload"), "screen_workload": base.get("screen_workload")}
        return {"ok": True, "winner": {**winner, "verified": True}, "conclusion": "longest-verified-fill",
                "objective": "max_context", "context_tokens": winner.get("context_tokens"),
                "attempts": attempts, "verified": True, "events": self.events,
                "baseline": base.get("baseline"), "results": base.get("results"),
                "backend_id": self.adapter.backend_id,
                "workload": base.get("workload"), "screen_workload": base.get("screen_workload"),
                "elapsed_s": round(time.time() - started, 1) if (started := getattr(self, "_started", None)) else None}


async def _to_thread(fn, *args):
    import asyncio
    return await asyncio.to_thread(fn, *args)


def _resource_peaks(telemetry: Any, t0: float) -> dict[str, Any]:
    window = telemetry.window(t0, time.time())
    get = lambda name, key: (window.get(name) or {}).get(key)  # noqa: E731
    return {
        "peak_vram_mib": get("gpu_vram_used_mib", "peak"),
        "min_free_vram_mib": get("gpu_vram_free_mib", "min"),
        "peak_ram_mib": get("backend_ram_mib", "peak"),
        "min_free_ram_mib": get("ram_available_mib", "min"),
        "peak_gpu_temp_c": get("gpu_temp_c", "peak"),
        "mean_gpu_util": get("gpu_util", "mean"),
        "mean_cpu_util": get("cpu_util", "mean"),
        "memory_provenance": "MEASURED(telemetry samples during the run; device-wide VRAM includes the desktop)",
    }


def _moe_telemetry(metrics: dict[str, Any]) -> dict[str, Any]:
    """Expert-cache counters the backend exports, summed; honest when absent.

    llama.cpp builds without MoE instrumentation simply have no ``moe_*`` series,
    so ``available`` is False and the note says what is missing instead of a
    fabricated hit rate.
    """
    counters: dict[str, float] = {}
    for key, entries in (metrics or {}).items():
        if not str(key).startswith("moe_") or not isinstance(entries, list):
            continue
        values = [e.get("value") for e in entries if isinstance(e, dict)]
        nums = [v for v in values if isinstance(v, (int, float))]
        if nums:
            counters[key] = float(sum(nums))
    return {"available": bool(counters), "counters": counters,
            "note": "" if counters else "this backend build exposes no expert-cache counters "
                                        "(hit rate and transfer volume unavailable)"}


def _uncertainty(baseline: dict, verification: list[dict], conclusion: str) -> dict[str, Any]:
    def spread(row: dict) -> dict[str, Any]:
        scores = [s for s in row.get("trial_scores", []) if s is not None]
        return {"repeats": len(scores), "min": min(scores) if scores else None,
                "max": max(scores) if scores else None,
                "spread_pct": (round(100.0 * (max(scores) - min(scores)) / statistics.median(scores), 1)
                               if len(scores) > 1 and scores and statistics.median(scores) else None)}
    challengers = []
    for row in verification:
        b_scores = [s for s in baseline.get("trial_scores", []) if s is not None]
        c_scores = [s for s in row.get("trial_scores", []) if s is not None]
        median_gain = (row["score"] / baseline["score"] - 1) if baseline.get("score") and row.get("score") else None
        separated = bool(b_scores and c_scores and min(c_scores) > max(b_scores))
        challengers.append({"config": row["config"], "median_gain_pct": round(100 * median_gain, 1) if median_gain is not None else None,
                            "trials_separated": separated, "required_gain_pct": round(100 * MIN_GAIN, 1),
                            "output_identical_to_reference": output_identical(baseline, row),
                            "decode_spread_pct": row.get("decode_spread_pct"),
                            "output_stability": row.get("output_stability")})
    return {"reference": spread(baseline), "challengers": challengers,
            "note": ("trials separated: every challenger repeat was faster than every reference repeat"
                     if conclusion == "candidate-wins" else
                     "no challenger separated from the reference's repeat spread beyond the required gain")}
