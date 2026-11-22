"""Automatic model preparation (Phase: backend-aware artifact readiness).

For a selected GGUF and the ninfer backend:
  1. If a .ninfer artifact is already registered — use it directly.
  2. Else search Hugging Face for the publisher's .ninfer conversion of the same
     model (publishers pre-convert; that is the supported path on Windows — the
     ninfer Windows package ships NO local converter executable, verified
     2026-11-22: package contains no tools.convert binary and its help files
     have no conversion section).
  3. Local conversion is reported UNAVAILABLE with that evidence — never faked.

llama.cpp needs no preparation for GGUF. Converted-artifact reuse is recorded
in the `prep_cache` kv namespace so subsequent runs skip the search.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from ..control.db import DB, now_iso
from .ninfer import NInferAdapter
from ..models.gguf import architecture_summary, read_metadata, GgufError

log = logging.getLogger("nis.prepare")


class PreparationResult(dict):
    pass


def prepare_for_backend(gguf_path: str, backend_id: str, adapter: Any,
                        library: Any, catalog: Any, db: DB) -> PreparationResult:
    """Resolve a runnable artifact for (model, backend). CPU-only; no weights load."""
    if backend_id in ("llama.cpp", "llamacpp"):
        return PreparationResult({
            "backend": "llama.cpp", "status": "READY", "artifact_path": gguf_path,
            "provenance": "MEASURED-capability(native GGUF)", "conversion": "none-required",
        })
    if backend_id != "ninfer":
        return PreparationResult({"backend": backend_id, "status": "UNKNOWN",
                                  "reason": f"no preparation path defined for {backend_id}"})

    p = Path(gguf_path)
    stem = _clean_model_stem(p.name)

    # 1. already-registered .ninfer for the same model stem
    same = library.db.query(
        "SELECT * FROM model_artifacts WHERE artifact_kind='ninfer' AND availability='available'")
    for row in same:
        if stem.lower() in row["file_name"].lower().replace("_", "-"):
            return PreparationResult({
                "backend": "ninfer", "status": "READY", "artifact_path": row["local_path"],
                "artifact_id": row["id"],
                "provenance": "MEASURED-capability(published .ninfer artifact registered)",
                "conversion": "not-required",
            })

    # 2. cached negative/positive search result
    cache_key = f"prep_cache:{backend_id}:{stem}"
    cached = db.get_json(cache_key)
    if cached:
        return PreparationResult(cached)

    # 3. search HF for a published conversion of this model
    candidates = catalog.search_models(query=f"{stem} ninfer", limit=8)
    good = [r for r in candidates if "repo_id" in r and "NInfer" in r["repo_id"]]
    if good:
        res = PreparationResult({
            "backend": "ninfer", "status": "NEEDS_DOWNLOAD",
            "candidates": [r["repo_id"] for r in good],
            "recommended_repo": good[0]["repo_id"],
            "note": "publisher-provided .ninfer conversion found on Hugging Face — download it "
                    "(zero local conversion; the original GGUF stays untouched)",
            "provenance": "CALCULATED(hub-metadata)",
            "conversion": "published-artifact-download",
        })
    else:
        res = PreparationResult({
            "backend": "ninfer", "status": "UNAVAILABLE",
            "reason": "no published .ninfer artifact found on Hugging Face for this model, and the "
                      "ninfer Windows package (2026-11-22.5) ships no local GGUF→ninfer converter "
                      "(verified: no converter executable or conversion docs in the package)",
            "provenance": "UNAVAILABLE(verified-package-contents)",
            "conversion": "unavailable-with-evidence",
        })
    db.set_json(cache_key, dict(res))
    return res


def _clean_model_stem(filename: str) -> str:
    """'Inkling-2-Mini-IQ4_NL.gguf' -> 'Inkling-2-Mini' (strip quant + shard marks)."""
    s = re.sub(r"(-\d{5})-of-\d{5}\.gguf$", "", filename, flags=re.I)
    s = re.sub(r"\.gguf$", "", s, flags=re.I)
    for q in ("IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S",
              "IQ1_S", "UD-", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S",
              "Q3_K_M", "Q3_K_S", "Q2_K", "BF16", "F16", "F32", "MXFP4", "NVFP4"):
        s = re.sub(rf"[-._]{re.escape(q)}(?=[-._]|$)", "", s, flags=re.I)
    s = re.sub(r"[-._]UD$", "", s, flags=re.I)  # trailing UD- marker (e.g. Model-UD)
    return s.strip("-._")
