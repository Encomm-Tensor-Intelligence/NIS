"""Identity of a local measurement and the environment in which it was made."""
import hashlib
import json
import platform
import re
import time
from pathlib import Path

import psutil

from ..hardware.profiler import probe_gpus

# Free-memory tolerance for reusing earlier evidence: the measurements were taken under a
# certain amount of free RAM/VRAM. A browser tab or two must not invalidate them; a second
# model loaded into VRAM must.
RAM_TOLERANCE_GIB = 1
VRAM_TOLERANCE_BUCKETS = 2   # buckets are 256 MiB (see resource_band)
_cache: dict[tuple, tuple[float, str]] = {}


def evidence_identity(artifact, adapter):
    """File stamps also cover unhashed imports, split GGUF and backend libraries.

    Changes to the model file, the backend executable or any of its libraries,
    the GPU/driver, CPU or RAM total produce a different identity, which marks
    earlier profiles and calibration as not applicable (they are kept, never
    deleted). Results are memoized briefly because the model list is polled.
    """
    key = (artifact.get("id"), artifact.get("local_path"), artifact.get("size_bytes"),
           getattr(adapter, "exe", None), getattr(getattr(adapter, "manifest", None), "executable_sha256", None))
    model = Path(artifact["local_path"])
    exe = Path(adapter.exe)
    if not model.is_file() or not exe.is_file():
        return None
    shard = re.fullmatch(r"(.*)-[0-9]{5}-of-([0-9]{5})\.gguf", model.name, re.I)
    weights = sorted(model.parent.glob(f"{shard[1]}-?????-of-{shard[2]}.gguf")) if shard else [model]
    if shard and len(weights) != int(shard[2]):
        return None
    if adapter.backend_id == "strata":
        from ..backends.strata import prepared_qwen, qwen_profile, component_for_arch
        if prepared_qwen(model):
            profile = qwen_profile(model)
            if not profile:
                return None
            weights = profile["files"]
        component = component_for_arch(artifact.get("arch"))
        if component:
            exe = Path(component["exe"])
    libs = sorted(p for p in exe.parent.iterdir() if p.suffix.lower() in (".dll", ".so", ".dylib"))
    def stamp(path):
        stat = path.stat()
        return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    key += (artifact.get("sha256"), adapter.backend_id, tuple(map(stamp, [*weights, exe, *libs])))
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < 30:
        return hit[1]
    gpus, _, cuda, _ = probe_gpus()
    info = {
        "protocol": "handoff-visible-answer-v3", "model": [stamp(p) for p in weights],
        "model_sha": artifact.get("sha256"), "engine": [stamp(exe), *map(stamp, libs)],
        "engine_sha": adapter.manifest.executable_sha256, "backend": adapter.backend_id,
        "os": platform.platform(), "cpu": platform.processor(), "cores": psutil.cpu_count(),
        "ram": psutil.virtual_memory().total, "cuda": cuda,
        "gpus": [(g.name, g.driver_version, g.vram_total_mib, g.pcie_gen, g.pcie_link_width)
                 for g in gpus],
    }
    identity = "research-v1-" + hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    if len(_cache) > 256:
        _cache.clear()
    _cache[key] = (time.time(), identity)
    return identity


def resource_band():
    """Coarse free-memory buckets describing the allocation pressure right now."""
    gpus, _, _, _ = probe_gpus()
    return [psutil.virtual_memory().available // (1 << 30),
            *[(g.vram_free_mib or 0) // 256 for g in gpus]]


def bands_close(measured: list | None, now: list | None,
                ram_tolerance_gib: int = RAM_TOLERANCE_GIB,
                vram_tolerance_buckets: int = VRAM_TOLERANCE_BUCKETS) -> bool:
    if not measured or not now or len(measured) != len(now):
        return False
    if abs(int(measured[0]) - int(now[0])) > ram_tolerance_gib:
        return False
    return all(abs(int(a) - int(b)) <= vram_tolerance_buckets for a, b in zip(measured[1:], now[1:]))


def evidence_reusable(saved: dict | None, band_now: list | None, ttl_hours: float,
                      now: float | None = None) -> tuple[bool, str]:
    """Whether a stored optimization result may be reused instead of re-measured."""
    if not saved or "ts" not in saved or "band" not in saved:
        return False, "no stored evidence"
    age_h = ((now if now is not None else time.time()) - saved["ts"]) / 3600.0
    if age_h > ttl_hours:
        return False, f"evidence is {age_h:.0f} h old (re-measured after {ttl_hours:.0f} h)"
    if not bands_close(saved.get("band"), band_now):
        return False, "free memory differs materially from when it was measured"
    return True, f"reused: measured {age_h * 60:.0f} min ago on the same model, backend and hardware"
