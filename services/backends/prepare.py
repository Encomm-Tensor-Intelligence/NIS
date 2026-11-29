"""Backend-aware artifact preparation (what must exist before a backend can run a model).

For a selected GGUF and the ninfer backend:
  1. If a .ninfer artifact is already registered for the same model — use it
     directly, and say so when its quantization differs from the source.
  2. Else search Hugging Face for the publisher's .ninfer conversion.
  3. Else, when the architecture has a documented conversion recipe, offer the
     local conversion (explicit user action; CPU; long).
  4. Else report UNAVAILABLE with that evidence — never faked.

llama.cpp needs no preparation for GGUF. Search results are cached briefly so
re-opening a screen does not hit the hub every time.
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from ..control.db import DB, now_iso
from .ninfer import NInferAdapter
from ..models.gguf import architecture_summary, read_metadata, GgufError

log = logging.getLogger("nis.prepare")

SEARCH_CACHE_TTL_S = 24 * 3600


class PreparationResult(dict):
    pass


def quant_from_name(name: str) -> str | None:
    up = name.upper()
    for q in ("IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S",
              "IQ1_S", "IQ1_M", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S",
              "Q3_K_M", "Q3_K_S", "Q2_K", "Q4_0", "Q5_0", "Q2_0", "BF16", "F16", "F32",
              "MXFP4", "NVFP4"):
        if re.search(rf"(?:^|[-._]){re.escape(q)}(?:[-._]|$)", up):
            return q
    return None


def prepare_for_backend(gguf_path: str, backend_id: str, adapter: Any,
                        library: Any, catalog: Any, db: DB, recipe: dict[str, Any] | None = None,
                        convert_available: bool = False) -> PreparationResult:
    """Resolve a runnable artifact for (model, backend). CPU-only; no weights load.

    ``recipe`` is the documented conversion recipe for this architecture, when the
    caller knows one exists; ``convert_available`` says whether this machine can
    run it (Python 3.11 present).
    """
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
    source_quant = quant_from_name(p.name)

    # 1. already-registered .ninfer for the same model stem
    same = library.db.query(
        "SELECT * FROM model_artifacts WHERE artifact_kind='ninfer' AND availability='available'")
    for row in same:
        if stem.lower() in row["file_name"].lower().replace("_", "-"):
            artifact_quant = quant_from_name(row["file_name"])
            differs = bool(source_quant and artifact_quant and source_quant != artifact_quant)
            return PreparationResult({
                "backend": "ninfer", "status": "READY", "artifact_path": row["local_path"],
                "artifact_id": row["id"],
                "provenance": "MEASURED-capability(registered .ninfer artifact)",
                "conversion": "not-required",
                "source_quant": source_quant, "artifact_quant": artifact_quant,
                "quantization_differs": differs,
                "note": (f"the .ninfer artifact is {artifact_quant} while this GGUF is {source_quant}: "
                         "a different quantization of the same model, benchmarked as its own cohort"
                         if differs else None),
            })

    # 2. cached search result (short-lived: publishers add conversions)
    cache_key = f"prep_cache:{backend_id}:{stem}"
    cached = db.get_json(cache_key)
    if cached and time.time() - (cached.get("_ts") or 0) < SEARCH_CACHE_TTL_S:
        return PreparationResult({k: v for k, v in cached.items() if k != "_ts"})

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
    elif recipe:
        res = PreparationResult({
            "backend": "ninfer", "status": "NEEDS_CONVERSION",
            "recipe": recipe["recipe"], "source_quant": source_quant,
            "reason": (f"no published .ninfer artifact was found for this model, but its architecture has a "
                       f"documented conversion recipe ('{recipe['recipe']}'). The conversion runs on the CPU, "
                       f"keeps the same quantization and leaves the GGUF untouched; it can take a long time."),
            "provenance": "CALCULATED(hub-search + documented recipe)",
            "conversion": "local-cpu-conversion",
            "convert_available": convert_available,
        })
    else:
        res = PreparationResult({
            "backend": "ninfer", "status": "UNAVAILABLE",
            "source_quant": source_quant,
            "reason": "no published .ninfer artifact found on Hugging Face for this model, and no "
                      "documented local converter recipe covers its architecture",
            "provenance": "UNAVAILABLE(verified-package-contents)",
            "conversion": "unavailable-with-evidence",
        })
    db.set_json(cache_key, {**res, "_ts": time.time()})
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
