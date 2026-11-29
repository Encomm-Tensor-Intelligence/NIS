"""Read-only reader for ``.ninfer`` v3 artifact manifests.

Layout, as observed on a published artifact and consistent with the upstream
converter (``tools.convert`` at commit 719119a271ed):

========  =======================  ==========================================
offset    size                     content
========  =======================  ==========================================
0         7                        magic ``NINFER\\0``
7         1                        format version (3)
8         8                        manifest length (little-endian u64)
16        16                       artifact digest
32        manifest length          JSON manifest, space padded
..        ..                       payload (weights, resources)
========  =======================  ==========================================

The manifest lists every object with its byte size and every logical binding,
so expert and non-expert weights can be separated exactly instead of guessed.
Only the header and manifest are read; payload bytes are never touched.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

MAGIC = b"NINFER\x00"
SUPPORTED_VERSIONS = (3,)
_HEADER = struct.Struct("<7sBQ16s")
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MIB = 1048576


class NinferManifestError(ValueError):
    pass


def read_ninfer_manifest(path: str | Path, max_manifest_bytes: int = MAX_MANIFEST_BYTES) -> dict[str, Any]:
    p = Path(path)
    try:
        size = p.stat().st_size
        with p.open("rb") as fh:
            head = fh.read(_HEADER.size)
            if len(head) != _HEADER.size:
                raise NinferManifestError("file too short for a .ninfer header")
            magic, version, length, digest = _HEADER.unpack(head)
            if magic != MAGIC:
                raise NinferManifestError("not a .ninfer artifact (bad magic)")
            if version not in SUPPORTED_VERSIONS:
                raise NinferManifestError(f"unsupported .ninfer version {version}")
            if not 0 < length <= max_manifest_bytes:
                raise NinferManifestError(f"implausible manifest length {length}")
            if 32 + length > size:
                raise NinferManifestError("truncated artifact: manifest extends past end of file")
            manifest = json.loads(fh.read(length).decode("utf8"))
    except NinferManifestError:
        raise
    except (OSError, ValueError, struct.error) as exc:
        raise NinferManifestError(f"{type(exc).__name__}: {exc}") from exc

    objects = {o.get("id"): o for o in manifest.get("objects") or []}
    groups: dict[str, int] = {}
    components: dict[str, int] = {}
    for name, binding in (manifest.get("bindings") or {}).items():
        ids = []
        if isinstance(binding, dict):
            if binding.get("object"):
                ids.append(binding["object"])
            for part in binding.get("parts") or []:
                ids.append(part["object"] if isinstance(part, dict) else part)
        nbytes = sum(int(objects.get(i, {}).get("bytes") or 0) for i in ids)
        parts = name.split("/")
        component = parts[0] if len(parts) > 1 else "text"
        components[component] = components.get(component, 0) + nbytes
        is_expert = "moe" in parts and any(x.startswith(("gate_up", "down")) for x in parts)
        role = "experts" if is_expert else "weights"
        groups[f"{component}_{role}"] = groups.get(f"{component}_{role}", 0) + nbytes
    resources = sum(int(o.get("bytes") or 0) for o in objects.values() if o.get("kind") == "resource")
    payload = sum(int((f or {}).get("payload_bytes") or 0) for f in manifest.get("files") or [])
    text = ((manifest.get("components") or {}).get("text") or {}).get("config") or {}
    name = str(((manifest.get("metadata") or {}).get("name"))
               or (manifest.get("provenance") or {}).get("recipe") or p.stem)
    return {
        "artifact_kind": "ninfer-v3",
        "version": int(version),
        "digest": digest.hex(),
        "name": name,
        "model_type": text.get("model_type"),
        "architectures": text.get("architectures"),
        "config": text,
        "provenance": manifest.get("provenance") or {},
        "component_bytes": components,
        "bytes": {
            "experts": groups.get("text_experts", 0),
            "text_other": groups.get("text_weights", 0),
            "drafter": sum(v for k, v in components.items() if k not in ("text", "vision")),
            "vision": components.get("vision", 0),
            "resources": resources,
            "payload": payload,
        },
        "layer_count": text.get("num_hidden_layers"),
        "n_routed_experts": text.get("n_routed_experts"),
        "experts_per_token": text.get("num_experts_per_tok"),
        "hidden_size": text.get("hidden_size"),
        "vocab_size": text.get("vocab_size"),
        "context_train": text.get("max_position_embeddings"),
        "is_moe": text.get("n_routed_experts") is not None,
        "components_present": sorted((manifest.get("components") or {}).keys()),
        "file_size": size,
        "expert_bytes_per_layer_mib": (round(groups.get("text_experts", 0) / MIB / text["num_hidden_layers"], 2)
                                       if text.get("num_hidden_layers") and groups.get("text_experts") else None),
        "provenance_class": "exact-from-artifact-manifest",
    }


def quant_label(manifest: dict[str, Any]) -> str | None:
    """Best quantization label available without guessing: the artifact's own name."""
    name = manifest.get("name") or ""
    import re
    m = re.search(r"(IQ\d_[A-Z]+|Q[2-8]_[0-9KM]+|MXFP4|NVFP4|BF16|FP8|F16|F32)", name.upper())
    return m[1] if m else None
