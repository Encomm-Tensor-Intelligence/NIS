"""Decode the research observer's records; also retain stock backend evidence."""
import re
from collections import Counter


def load_evidence(log, expected):
    weights = {}
    errors = []
    for name, size, host, buffer in re.findall(r"^NIS_WEIGHT (\S+) (\d+) (-?\d+) (.+)$", log, re.M):
        buffer = buffer.strip()
        if name in weights or host not in {"0", "1"} or (host == "0" and not buffer.startswith("CUDA")):
            errors.append(f"ambiguous buffer for {name}")
        weights[name] = {"bytes": int(size), "host": host == "1", "buffer": buffer}
    ends = re.findall(r"^NIS_WEIGHTS_END (\d+)\s*$", log, re.M)
    if ends != [str(len(expected))] or {n: v["bytes"] for n, v in weights.items()} != expected:
        errors.append("final weight buffers do not reconcile with GGUF directory")
    cache = re.findall(r"^NIS_CACHE_BEGIN (\d+) ([\d.]+)\s*$([\s\S]*?)^NIS_CACHE_END\s*$", log, re.M)
    active = None
    if len(cache) == 1:
        budget, fraction, lines = cache[0]
        devices = re.findall(r"^NIS_CACHE_DEVICE (\S+) (\d+)", lines, re.M)
        groups = re.findall(r"^NIS_CACHE_GROUP (\d+) (\d+) (\S+)", lines, re.M)
        active = {"context_budget_bytes": int(budget), "context_cpu_share": float(fraction),
                  "allocated_bytes": sum(int(n) for _, n in devices),
                  "devices": {d: int(n) for d, n in devices},
                  "groups": [{"layers": int(layers), "slots": int(slots), "type": kind}
                             for layers, slots, kind in groups]}
    else:
        errors.append("missing or ambiguous final context cache record")
    slots = re.findall(r"initializing, n_slots = (\d+), n_ctx_slot = (\d+)", log)
    if not slots:
        errors.append("missing server context geometry")
    contexts = re.findall(r"^NIS_CONTEXT (\d+) (\d+) (\d+) ([01]) ([01]) (\w+) (\w+)", log, re.M)
    kv = re.findall(r"^NIS_KV (\S+) (\d+)", log, re.M)
    if len(contexts) != 1 or not kv:
        errors.append("missing or ambiguous final KV configuration")
    totals = Counter()
    for name, data in weights.items():
        kind = "expert" if "_exps." in name else "shared"
        totals[kind + ("_host" if data["host"] else "_gpu")] += data["bytes"]
    fit = re.findall(r"^NIS_FIT (\w+)", log, re.M)
    return {"weights": weights, "weight_bytes": dict(totals), "cache": active, "errors": errors,
            "fit": fit[-1] if fit else None, "cuda_profile": "NIS_CUDA_PROFILE" in log,
            "context": contexts[0] if len(contexts) == 1 else None,
            "kv_buffers": [{"buffer": b, "bytes": int(n)} for b, n in kv],
            "slots_and_context": list(map(int, slots[-1])) if slots else None,
            "fit_diagnostics": [s for s in log.splitlines() if "fit params to free device memory" in s]}


def native_host_evidence(log):
    lines = [line for line in log.splitlines() if any(term in line for term in (
        "expert sources", "missing experts", "mxfp8 KV", "expert cache", "context cache |"))]
    return {"observed": lines, "host_mode_seen": any("experts in pinned host memory" in s for s in lines),
            "tensor_placement": None, "attribution": None}


def profile_window(log, cuda_enabled):
    """Batch-size split. Preserve interval endpoints in the original server log."""
    totals = {}
    graph = None
    cpu_hook = False
    for line in log.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "NIS_GRAPH":
            phase = "multi_token" if int(fields[1]) else "single_token"
            graph = totals.setdefault(phase, Counter())
            graph["graphs"] += 1
        elif graph is not None:
            if fields[0] == "NIS_CPU_GRAPH":
                cpu_hook = True
                graph["cpu_graphs"] += 1
            elif fields[0] in {"NIS_CPU_EXPERT", "NIS_SYNC"}:
                start, end = map(int, fields[1:])
                if end < start:
                    raise ValueError("negative observer interval")
                metric = "cpu_mul_mat_id_us" if fields[0] == "NIS_CPU_EXPERT" else "cuda_backend_sync_us"
                graph[metric] += end - start
                graph[metric + "_calls"] += 1
            elif fields[0] == "NIS_H2D":
                graph["tensor_set_h2d_bytes"] += int(fields[1])
            elif fields[0] == "NIS_LOOKUP":
                _, hits, uploads, cpu, size = map(int, fields[1:])
                graph.update(dict(cache_hits=hits, uploaded_misses=uploads, cpu_misses=cpu, cache_upload_bytes=size))
    for graph in totals.values():
        for key, available in (("tensor_set_h2d_bytes", cuda_enabled), ("cuda_backend_sync_us", cuda_enabled),
                               ("cpu_mul_mat_id_us", cpu_hook)):
            graph.setdefault(key, 0 if available else None)
    return dict(by_graph_size=totals, cpu_hook_seen=cpu_hook, cuda_hook_seen=cuda_enabled)


def trial_issues(result, target):
    failed = []
    if not (result.get("quality_ok") and result.get("retrieval_passed") and result.get("sse_done_seen")):
        failed.append("correctness or stream completion")
    prompt = result.get("filled_context_start")
    if not prompt or result.get("cache_n") != 0 or result.get("processed_prompt_tokens") != prompt:
        failed.append("uncached processed prompt count")
    if result.get("output_tokens") != target or (result.get("backend_timings") or {}).get("predicted_n") != target:
        failed.append("output token count")
    if any(not result.get(k) for k in ("ttft_ms", "prefill_tps", "decode_tps")):
        failed.append("timing")
    signals = result.get("telemetry", {})
    if not all(signals.get(k, {}).get("samples", 0) for k in
               ("gpu_vram_used_mib", "ram_available_mib", "backend_ram_mib", "commit_used_mib")):
        failed.append("memory pressure samples")
    return failed
