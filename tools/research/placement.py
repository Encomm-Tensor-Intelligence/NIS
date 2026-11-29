"""Offline analysis of GGUF storage and measured phase-specific expert costs."""
import argparse
import json
import math
from pathlib import Path

from services.models.gguf import expert_memory_split, read_metadata


def footprint(model):
    gg = read_metadata(model)
    arch = gg.kv["general.architecture"]
    layers = gg.kv.get(f"{arch}.block_count")
    experts = gg.kv.get(f"{arch}.expert_count")
    top_k = gg.kv.get(f"{arch}.expert_used_count")
    split = expert_memory_split(gg)
    layer_bytes = split["per_layer_expert_bytes_est"]
    visits = [1] * (layers or 0)
    if arch == "inkling2_loop":
        start, end, count = (gg.kv[f"{arch}.loop.{key}"] for key in ("start", "end", "count"))
        if not (0 <= start < end <= len(visits) and count >= 1):
            raise ValueError("invalid loop bounds")
        visits[start:end] = [count] * (end - start)
    return {"artifact": str(model), "scope": "stored spans of one shard, including alignment",
            "metadata_bytes": gg.bytes_read, "file_bytes": gg.path.stat().st_size,
            "expert_bytes": int(split["expert_bytes_est"]), "other_bytes": int(split["non_expert_bytes_est"]),
            "visits": visits, "layer_expert_bytes": layer_bytes,
            "selected_expert_bytes_per_decode": (
                sum(visits[i] * size * top_k / experts for i, size in layer_bytes.items())
                if experts and top_k and layer_bytes else None)}


def schedule(groups):
    """Enumerate splits of like-sized misses. All times are calibration inputs in us.

    cpu_us, upload_us, gpu_us are exclusive per-expert service times for this
    phase and token multiplicity. Contention multipliers apply only to mixed
    execution. The GPU lane serializes upload + execution, CPU can overlap it.
    """
    results = []
    for group in groups:
        misses = group["misses"]
        if type(misses) is not int or misses < 0:
            raise ValueError("misses must be a nonnegative count")
        for key in ("cpu_us", "upload_us", "gpu_us", "hit_gpu_us", "sync_us",
                    "cpu_slowdown", "copy_slowdown"):
            value = group[key]
            if not math.isfinite(value) or value < (1 if key.endswith("slowdown") else 0):
                raise ValueError(f"invalid calibration for {key}")
        costs = []
        for cpu in range(misses + 1):
            dma = misses - cpu
            mixed = cpu > 0 and dma > 0
            host = cpu * group["cpu_us"] * (group["cpu_slowdown"] if mixed else 1)
            upload = dma * group["upload_us"] * (group["copy_slowdown"] if mixed else 1)
            device = group["hit_gpu_us"] + upload + dma * group["gpu_us"]
            join = group["sync_us"] if cpu and device else 0
            costs.append(max(host, device) + join)
        best = min(range(len(costs)), key=costs.__getitem__)
        results.append({"cpu_misses": best, "upload_misses": misses - best,
                        "estimated_group_us": costs[best], "all_upload_us": costs[0],
                        "all_cpu_misses_us": costs[-1]})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--gguf", type=Path)
    choice.add_argument("--groups", type=Path, help="JSON array of calibrated groups")
    args = parser.parse_args()
    result = footprint(args.gguf) if args.gguf else schedule(json.loads(args.groups.read_text()))
    print(json.dumps(result, indent=2))
