"""Allocation-evidence identity: what makes one load's memory measurement apply to another.

A compute-reservation measurement describes ONE configuration family: this model file, on
this hardware, on this backend binary, at this context, with this placement and these
execution modes. The follow-up's first reliability concern is that the original key
(backend build + architecture + context) silently applied one model's measurement to
another. The family below carries every dimension that can change graph allocation.

Tiers (deliberately asymmetric):

- **exact** — every relevant dimension equal. The measured microbatch points are reused
  directly as allocation numbers (``MEASURED LOCAL``) and no probing is needed.
- **related** — same backend binary + build, same hardware, same model file, same
  context, same op-offload and attention mode, but a DIFFERENT placement family. These
  measurements are never applied as allocation numbers; they provide a *hint* — the
  microbatch boundary discovered on the related family — which only decides where a new
  probe starts looking. That is their entire, justified, lower-confidence use.
- anything else — no reuse at all.

An upstream estimate or a related-family measurement is never labeled ``MEASURED_LOCAL``
and never becomes an exact memory requirement.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

# Dimensions that define the exact evidence family: every one of these can change what
# the engine reserves (weights copies, buffers, or whether a load fits at all).
FAMILY_DIMENSIONS = (
    "backend_id", "backend_build", "backend_sha256", "hardware_fingerprint", "gpu_names",
    "artifact_sha256", "quant", "arch", "context_tokens", "parallel_slots",
    "gpu_layers", "cpu_moe", "n_cpu_moe", "cpu_expert_blocks", "moe_cache_mib",
    "flash_attn", "op_offload", "batch", "kv_k", "kv_v",
)

# Dimensions shared by *related* records: same binary, machine, file, context and modes.
# A difference in the remaining (placement) dimensions makes records related, not exact.
RELATED_DIMENSIONS = ("backend_id", "backend_build", "backend_sha256", "hardware_fingerprint",
                      "artifact_sha256", "arch", "context_tokens", "op_offload", "flash_attn")


def family_dimensions(*, backend_id: str, backend_build: str | int | None,
                      backend_sha256: str | None, hardware_fingerprint: str | None,
                      gpu_names: list[str] | None, artifact_sha256: str | None,
                      quant: str | None, arch: str | None, config: dict[str, Any]) -> dict[str, Any]:
    """The full identity of an allocation measurement, from the configuration it loaded."""
    return {
        "backend_id": backend_id,
        "backend_build": str(backend_build) if backend_build is not None else None,
        "backend_sha256": backend_sha256,
        "hardware_fingerprint": hardware_fingerprint,
        "gpu_names": sorted(gpu_names or []),
        "artifact_sha256": artifact_sha256,
        "quant": quant,
        "arch": arch,
        "context_tokens": int(config.get("context_tokens") or 0),
        "parallel_slots": int(config.get("parallel_slots") or 1),
        "gpu_layers": config.get("gpu_layers"),
        "cpu_moe": bool(config.get("cpu_moe")),
        "n_cpu_moe": config.get("n_cpu_moe"),
        "cpu_expert_blocks": sorted(int(b) for b in (config.get("cpu_expert_blocks") or [])) or None,
        "moe_cache_mib": int(config.get("moe_cache_mib") or 0),
        "flash_attn": config.get("flash_attn", "auto"),
        "op_offload": "off" if any(str(a) == "--no-op-offload" for a in (config.get("extra_args") or [])) else "on",
        "batch": config.get("batch"),
        "kv_k": config.get("kv_k", "auto"), "kv_v": config.get("kv_v", "auto"),
    }


def _canonical(dims: dict[str, Any], keys: tuple[str, ...]) -> str:
    return json.dumps({k: dims.get(k) for k in keys}, sort_keys=True, default=str)


def family_hash(dims: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(dims, FAMILY_DIMENSIONS).encode()).hexdigest()[:16]


def exact_key(dims: dict[str, Any]) -> str:
    """Storage key: readable prefix + family hash, so the DB stays browsable."""
    return (f"alloc_cliff:{dims.get('backend_id')}:{dims.get('backend_build')}:"
            f"{dims.get('artifact_sha256') or 'unhashed'}:{dims.get('context_tokens')}:"
            f"{family_hash(dims)}")


def exact_match(record: dict[str, Any] | None, dims: dict[str, Any]) -> bool:
    """True only when a stored record's family equals the requested one, dimension by
    dimension. A record without its stored family never matches — an unattributed
    measurement is not evidence."""
    if not record or not isinstance(record, dict):
        return False
    stored = record.get("family")
    if not isinstance(stored, dict):
        return False
    return all(stored.get(k) == dims.get(k) for k in FAMILY_DIMENSIONS) and bool(record.get("points"))


def related_match(record: dict[str, Any] | None, dims: dict[str, Any]) -> bool:
    """Related evidence: same binary/machine/file/context/modes, different placement.

    Related records inform WHERE to probe next — never what the allocation IS.
    """
    if not exact_match(record, dims) and record and isinstance(record.get("family"), dict) and record.get("points"):
        stored = record["family"]
        return all(stored.get(k) == dims.get(k) for k in RELATED_DIMENSIONS)
    return False


def boundary_hint(record: dict[str, Any]) -> dict[str, Any] | None:
    """From a related record: the discovered microbatch boundary (ok→fail, or the sharp
    drop). Used only to bracket a new probe's ladder."""
    cliff = record.get("cliff") or {}
    below, above = cliff.get("below_ubatch"), cliff.get("above_ubatch")
    if below:
        return {"below_ubatch": below, "above_ubatch": above}
    return None


def measured_cliff_for_planner(record: dict[str, Any]) -> dict[str, Any] | None:
    """The planner-facing override for an EXACT family: regime numbers when a cliff was
    located, otherwise the individual measured points for nearest-point charging.

    Regime lookup (below/above the discovered boundary) never interpolates across the
    boundary: the scheduler's allocation path is a step, not a ramp.
    """
    points = [p for p in (record.get("points") or []) if p.get("ok") and p.get("compute_device_mib") is not None]
    if not points:
        return None
    cliff = record.get("cliff") or {}
    out: dict[str, Any] = {
        "backend_build": record.get("family", {}).get("backend_build"),
        "context_tokens": record.get("family", {}).get("context_tokens"),
        "detected": bool(record.get("detected")),
        "points": [{"ubatch": p["ubatch"], "compute_mib": p["compute_device_mib"]} for p in points],
        "evidence": "MEASURED_LOCAL",
    }
    if cliff.get("below_ubatch") is not None:
        out.update(below_ubatch=cliff["below_ubatch"],
                   below_compute_mib=cliff.get("below_compute_mib"),
                   above_ubatch=cliff.get("above_ubatch"),
                   above_compute_mib=cliff.get("above_compute_mib"))
    return out


def db_key(dims: dict[str, Any]) -> str:
    """Backward-compatible alias."""
    return exact_key(dims)
