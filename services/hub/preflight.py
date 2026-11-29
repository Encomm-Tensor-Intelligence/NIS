"""Pre-download analysis of a Hugging Face repository on this computer.

Ties together: bounded remote header reads (``remote``), architecture facts
(``models.architecture``), the memory planner, the candidate search and the cost
model (``performance.preflight``), calibration from local measurements, and a
cache keyed by everything a prediction depends on. Nothing here loads a model,
starts a backend or downloads weights.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import psutil

from ..models.architecture import classify_gguf
from ..models.gguf import GgufError, read_metadata_shards
from ..performance import costmodel
from ..performance.documented import DOCUMENTED_OBSERVATIONS, hardware_matches, model_matches
from ..performance.evidence import evidence_identity
from ..performance.memory_plan import memory_plan
from ..performance.preflight import (PREFLIGHT_MODEL_VERSION, Ref, V_UNKNOWN, analyze, _verdict,
                                     context_options, cpu_placement_feasible, expand_split, quant_bits_label, quant_from_name,
                                     recommend_variant, scale_to_size)
from ..hardware.profiler import probe_gpus
from .remote import (HEADER_BUDGET, MetadataBudgetExceeded, RangeNotHonored, RETRIEVABLE, compact_gguf, gguf_from_compact, inspect_gguf_file,
                     check_shard_set, is_model_header, looks_like_aux_file, shard_groups, split_families)

log = logging.getLogger("nis.hub")

REMOTE_HEADER_TTL_S = 7 * 86400
PREFLIGHT_TTL_S = 7 * 86400
PREFLIGHT_CACHE_MAX = 600
# Feasibility is judged against installed memory less this allowance for the OS and ordinary programs.
OS_RAM_RESERVE_MIB = 2048
MAX_CALIBRATION_ROWS = 48
MAX_GROUPS_ANALYZED = 40
MAX_PROBE_READS = 3                 # header reads tried to find a model file in a repository
HEADER_ATTEMPTS = 2                 # a transport fault (drop, timeout) is retried once
RETRY_DELAY_S = 0.5


class PreflightService:
    def __init__(self, db, inspector, hardware: Callable[[], tuple[dict[str, Any] | None, str | None]],
                 adapter: Callable[[], Any]):
        self.db, self.inspector = db, inspector
        self._hardware, self._adapter = hardware, adapter
        self._lock = threading.Lock()
        self._refs_cache: tuple[float, str, list[Ref], Any] | None = None

    # -- environment ---------------------------------------------------------
    def _hardware_view(self) -> dict[str, Any]:
        """What feasibility is judged against: the computer's capacity, not what happens to be
        free this minute (reported separately as a warning)."""
        report, fingerprint = self._hardware()
        gpus = [g for g in ((report or {}).get("gpus") or []) if isinstance(g, dict)]
        gpu = gpus[0] if gpus else {}
        vram = gpu.get("vram_total_mib")
        ram_total = (report or {}).get("ram_total_mib")
        return {"vram_total_mib": vram, "vram_free_mib": vram, "gpu": gpu, "gpu_count": len(gpus),
                "ram_total_mib": ram_total,
                "ram_available_mib": int(ram_total - OS_RAM_RESERVE_MIB) if ram_total else None,
                # Windows shared GPU memory: system RAM the graphics driver may page video memory
                # into. Not measured here; Windows' default limit is half of installed RAM.
                "shared_vram_mib": (int(ram_total // 2) if (ram_total and gpus) else 0),
                "shared_vram_provenance": ("ASSUMED(Windows default: half of installed RAM; not measured)"
                                           if (ram_total and gpus) else None),
                "cpu_physical_cores": report.get("cpu_physical_cores") if report else None,
                "report": report or {}, "fingerprint": fingerprint}

    def _live_memory(self) -> dict[str, Any]:
        """What is free right now — kept apart from installed capacity and from the budget."""
        out: dict[str, Any] = {"ram_free_mib": None, "commit_available_mib": None}
        try:
            vm = psutil.virtual_memory()
            out["ram_free_mib"] = vm.available // 1048576
            out["ram_used_pct"] = round(100.0 * (vm.total - vm.available) / vm.total, 1)
        except Exception:
            pass
        try:
            from ..hardware.profiler import commit_mib
            used, total = commit_mib()
            if used is not None and total is not None:
                out["commit_available_mib"] = round(total - used, 1)
        except Exception:
            pass
        return out

    def _live_warnings(self, vram_needed_mib: float | None, ram_needed_mib: float | None) -> list[str]:
        out = []
        try:
            ram_free = psutil.virtual_memory().available // 1048576
            if ram_needed_mib and ram_needed_mib > ram_free:
                out.append(f"{ram_free / 1024:.1f} GiB of system memory is free right now, less than the "
                           f"~{ram_needed_mib / 1024:.1f} GiB this configuration keeps there: close other "
                           "programs first or it will be slow while it pages")
        except Exception:
            pass
        try:
            gpus, _, _, _ = probe_gpus()
            free = gpus[0].vram_free_mib if gpus else None
            total = gpus[0].vram_total_mib if gpus else None
            if free is not None and total and vram_needed_mib and vram_needed_mib > free:
                out.append(f"another program is using {(total - free) / 1024:.1f} GiB of the GPU's memory right now; "
                           "this estimate assumes the whole card is available")
        except Exception:
            pass
        return out

    # -- remote headers, cached per revision ----------------------------------
    def header(self, repo_id: str, sha: str, group: dict[str, Any], refresh: bool = False):
        key = f"remote_gguf:{repo_id}:{sha}:{group['name']}"
        if not refresh:
            hit = self.db.get_json(key)
            if hit and time.time() - (hit.get("ts") or 0) < REMOTE_HEADER_TTL_S:
                try:
                    return gguf_from_compact(hit["data"])
                except (KeyError, TypeError, ValueError):
                    pass
        gg = self._read_header(repo_id, group, sha)
        self.db.set_json(key, {"ts": time.time(), "data": compact_gguf(gg)})
        return gg

    def _read_header(self, repo_id: str, group: dict[str, Any], sha: str | None, attempts: int = HEADER_ATTEMPTS):
        """Read a header, retrying once after a transport fault (a dropped connection, a timeout).

        A refusal is not retried: a server that ignores ranges, a file that is gone or
        private, and a header over budget come back the same way every time.
        """
        for attempt in range(attempts):
            try:
                return inspect_gguf_file(self.inspector, repo_id, group, sha, budget=HEADER_BUDGET)
            except (RangeNotHonored, MetadataBudgetExceeded):
                raise
            except RETRIEVABLE as e:
                if attempt + 1 >= attempts:
                    raise
                log.info("header read for %s/%s failed once (%s: %s); retrying", repo_id, group["name"],
                         type(e).__name__, e)
                time.sleep(RETRY_DELAY_S * (attempt + 1))
        raise AssertionError("unreachable")

    # -- calibration -----------------------------------------------------------
    def references(self) -> list[Ref]:
        """Measurements on this computer that a prediction can be scaled from.

        A benchmark row qualifies when it was taken on this hardware: recorded with the
        current hardware fingerprint, or — for older rows without one — when the model's
        evidence identity (which embeds the hardware) still matches.
        """
        report, fingerprint = self._hardware()
        adapter = self._adapter()
        stamp = self.calibration_stamp()
        # Reused only while the measured evidence is unchanged: a benchmark that has just
        # finished must be used by the very next prediction, not a minute later.
        if (self._refs_cache and self._refs_cache[1] == fingerprint and self._refs_cache[3] == stamp
                and time.time() - self._refs_cache[0] < 60):
            return self._refs_cache[2]
        refs: list[Ref] = []
        header_cache: dict[str, Any] = {}      # one header read per model file, not per row
        rows = self.db.query(
            "SELECT b.*, a.local_path, a.file_name, a.size_bytes, a.sha256 FROM benchmarks b "
            "JOIN model_artifacts a ON a.id=b.artifact_id "
            "WHERE b.quality_ok=1 AND b.error IS NULL AND b.decode_tps IS NOT NULL AND b.backend_id='llama.cpp' "
            "ORDER BY b.finished_at DESC LIMIT ?", (MAX_CALIBRATION_ROWS,))
        for r in rows:
            try:
                if r.get("hardware_fingerprint"):
                    if r["hardware_fingerprint"] != fingerprint:
                        continue
                elif adapter is not None:
                    art = {k: r[k] for k in ("artifact_id", "local_path", "size_bytes", "sha256") if k in r}
                    art["id"] = r["artifact_id"]
                    if evidence_identity(art, adapter) != r["fingerprint"]:
                        continue
                else:
                    continue
                path = Path(r["local_path"])
                if not path.is_file():
                    continue
                key = str(path).lower()
                if key not in header_cache:
                    header_cache[key] = read_metadata_shards(path)
                gg = header_cache[key]
                facts = classify_gguf(gg)
                config = json.loads(r["config_json"] or "{}")
                gpu_layers = config.get("gpu_layers", 999)
                plan = memory_plan(gg, {**config, "gpu_layers": gpu_layers}, None, None, None, gpu_layers=gpu_layers)
                wp = plan["summary"]["weight_placement"]
                refs.append(Ref(
                    facts, {**wp, "kv_bytes_per_token": plan["components"].get("kv_bytes_per_token")},
                    use_gpu=(gpu_layers != 0), cache_mib=(config.get("moe_cache_mib") or 0) if config.get("cpu_moe") else 0.0,
                    decode_tps=r["decode_tps"], prefill_tps=r["prefill_tps"], prompt_tokens=r["prompt_tokens"] or 1024,
                    label=r["file_name"], source="benchmark row (verified on this computer)"))
            except (GgufError, OSError, ValueError, TypeError, KeyError) as e:
                log.info("calibration row skipped: %s", e)
        for obs in DOCUMENTED_OBSERVATIONS:
            if hardware_matches(report, obs["matches_hardware"]):
                cfg = obs["config"]
                refs.append(Ref(obs["facts"], {**obs["placement_mib"], "kv_bytes_per_token": obs["facts"]["kv_bytes_per_token"]},
                                  use_gpu=cfg["gpu_layers"] != 0, cache_mib=cfg.get("moe_cache_mib") or 0.0,
                                  decode_tps=obs["decode_tps"], prefill_tps=obs["prefill_tps"],
                                  prompt_tokens=obs["prompt_tokens"], label=obs["label"], source=obs["source"],
                                  decode_low=obs.get("decode_low"), decode_high=obs.get("decode_high")))
        self._refs_cache = (time.time(), fingerprint, refs, stamp)
        return refs

    # -- the analysis ------------------------------------------------------------
    def analyze_repo(self, repo_id: str, detail: dict[str, Any], context_tokens: int,
                     exact_file: str | None = None, use_cache: bool = True, brief_only: bool = False,
                     confirm_recommended: bool = True) -> dict[str, Any]:
        """``brief_only``: verdicts and a recommendation only, for a results list — one header
        read, no speed preview. ``confirm_recommended``: in a full analysis, also read the
        recommended file's own header (a second read) instead of relying on its sibling's.
        """
        confirm_recommended = confirm_recommended and not brief_only     # a list row reads one header
        started = time.time()
        sha = detail.get("sha")
        adapter = self._adapter()
        build = getattr(getattr(adapter, "manifest", None), "build", None) if adapter else None
        backend_available = adapter is not None and Path(adapter.exe).is_file()
        hw = self._hardware_view()
        lim = costmodel.limits(hw["report"])
        before = self.inspector.transferred
        families = split_families(detail.get("gguf_files") or [])
        every_family = [{"family": families["main"], "groups": families["main_groups"]}] + [
            {"family": o["family"], "groups": shard_groups(o["files"])} for o in families["others"]]
        # A file the user asked for may belong to another model kept in the same repository.
        wanted = next((f for f in every_family
                       if any(s["name"] == exact_file for g in f["groups"] for s in g["shards"])), None) \
            if exact_file else None
        target = wanted or every_family[0]
        groups = target["groups"][:MAX_GROUPS_ANALYZED]
        key = hashlib.sha256(json.dumps(
            [PREFLIGHT_MODEL_VERSION, repo_id, sha, int(context_tokens), exact_file, hw["fingerprint"], build,
             backend_available, hw["vram_total_mib"], hw["ram_total_mib"], len(hw["report"].get("gpus") or []),
             brief_only, confirm_recommended, self.calibration_stamp()],
            sort_keys=True).encode()).hexdigest()[:24]
        cache_key = f"preflight:{repo_id}:{key}"
        if use_cache and not exact_file:
            hit = self.db.get_json(cache_key)
            if hit and time.time() - (hit.get("ts") or 0) < PREFLIGHT_TTL_S:
                result = {**hit["result"], "cached": True}
                result["elapsed_ms"] = round((time.time() - started) * 1000)
                return result

        live = self._live_memory()
        pinned = bool(sha) and len(str(sha)) == 40 and all(c in "0123456789abcdef" for c in str(sha).lower())
        base = {
            "repo_id": repo_id, "revision": sha, "requested_context_tokens": int(context_tokens),
            "stage": "PREDICTED", "model_version": PREFLIGHT_MODEL_VERSION, "backend_id": "llama.cpp",
            "backend_build": build, "backend_available": backend_available,
            "hardware": {"gpu_name": (hw["gpu"] or {}).get("name"), "gpu_count": hw["gpu_count"],
                         "vram_total_mib": hw["vram_total_mib"], "ram_total_mib": hw["ram_total_mib"],
                         "ram_budget_mib": hw["ram_available_mib"], "cpu_model": hw["report"].get("cpu_model"),
                         "cpu_physical_cores": hw["report"].get("cpu_physical_cores"),
                         "fingerprint": hw["fingerprint"],
                         "ram_free_now_mib": live["ram_free_mib"], "ram_used_pct": live.get("ram_used_pct"),
                         "ram_budget_mib": hw["ram_available_mib"],
                         "commit_available_mib": live["commit_available_mib"],
                         "shared_gpu_memory_mib": hw["shared_vram_mib"],
                         "shared_gpu_memory_provenance": hw["shared_vram_provenance"],
                         "cpu_physical_cores": hw["cpu_physical_cores"]},
            "rates": {k: lim[k] for k in ("gpu_source", "pcie_source", "ram_source")},
            "warnings": [], "variants": [], "recommended": None, "preview": None, "context_options": [],
            # A repository can hold more than one model (quantizations, a draft model, a BF16
            # split) and files that are not models at all; the others are listed, not analysed.
            "model_family": target["family"],
            "other_models": [{"family": f["family"], "files": [s["name"] for g in f["groups"] for s in g["shards"]]}
                             for f in every_family if f["groups"] and f is not target],
            "auxiliary_files": families["aux"],
        }
        if len(hw["report"].get("gpus") or []) > 1:
            base["warnings"].append(f"{hw['gpu_count']} GPUs were detected; this estimate uses the first one "
                                    f"({(hw['gpu'] or {}).get('name')})")
        if not pinned:
            base["warnings"].append("the repository revision is not pinned to a commit: its files could "
                                    "change between two analyses")
        if not groups:
            base["warning"] = "this repository has no GGUF model files"
            return self._finish(base, cache_key, started, before, use_cache)
        if not hw["ram_total_mib"]:
            for g in groups:
                base["variants"].append(self._unknown(g, "the computer's memory has not been detected"))
            base["warning"] = "hardware has not been detected on this computer yet"
            return self._finish(base, cache_key, started, before, use_cache)
        if not backend_available:
            for g in groups:
                base["variants"].append(self._unknown(g, "the llama.cpp engine is not installed"))
            base["warning"] = "the llama.cpp engine is not installed, so compatibility cannot be checked"
            return self._finish(base, cache_key, started, before, use_cache)

        refs = self.references()
        arch_support_fn = adapter.arch_support if adapter else (lambda arch: {"level": "unlisted"})
        ctx = int(context_tokens)
        fetched = [0]                  # bytes this analysis read (exact even while others run)

        def note(gg) -> None:
            fetched[0] += int(getattr(gg, "header_bytes", 0) or 0)

        def metadata(source: str | None) -> dict[str, Any]:
            return {"bytes_fetched": fetched[0], "headers_read": len(headers_seen), "architecture_source": source}
        headers_seen: list[Any] = []
        # Learn the model from the smallest file whose header really is a language model's:
        # repositories ship imatrix data, tokenizers and vision projectors as .gguf too.
        probe = probe_gg = probe_error = None
        not_models: dict[str, str] = {}
        reads = 0
        for cand in sorted(groups, key=lambda g: (g["size"] or 0, g["name"])):
            if looks_like_aux_file(cand["name"]) or reads >= MAX_PROBE_READS:
                continue
            reads += 1
            try:
                gg = self.header(repo_id, sha, cand)
            except RETRIEVABLE as e:
                probe_error = e
                log.info("pre-download header read failed for %s/%s: %s", repo_id, cand["name"], e)
                continue                      # one unreadable file is no verdict on the model
            note(gg)
            headers_seen.append(gg)
            ok, why = is_model_header(gg)
            if not ok:
                not_models[cand["name"]] = why or "not a language model"
                continue
            probe, probe_gg = cand, gg
            break
        if probe_gg is None:
            why = ("; ".join(f"{n} is {w}" for n, w in not_models.items()) if not_models
                   else f"the file's header could not be read: {probe_error}")
            for g in groups:
                if g["name"] in not_models:
                    # Its own header says what it is: that is a definite answer about this file.
                    base["variants"].append(self._not_model(g, not_models[g["name"]]))
                else:
                    base["variants"].append(self._unknown(
                        g, f"no language-model file could be identified in this repository ({why})"))
            base["warning"] = "no language-model file could be identified in this repository; nothing is guessed"
            base["metadata"] = metadata(None)
            return self._finish(base, cache_key, started, before, use_cache, reads)

        headers: dict[str, Any] = {probe["name"]: probe_gg}
        bases: dict[str, str] = {probe["name"]: "header"}
        # Versions whose own header has not been read are described from this one and
        # their own published size. (For a split probe, from its whole-file approximation.)
        template = (expand_split(probe_gg, probe["size"]) or probe_gg) if len(probe["shards"]) > 1 else probe_gg

        def basis_label(basis: str, g: dict[str, Any]) -> str:
            if basis == "header":
                return "this file's own header"
            if basis == "first-shard":
                return (f"the first of this file's {len(g['shards'])} parts read; the others sized from "
                        "the repository listing")
            return f"architecture from {basis.split(':', 1)[1]}; size from this file"

        def brief(g: dict[str, Any], full: bool) -> dict[str, Any]:
            gg = headers.get(g["name"])
            basis = bases.get(g["name"])
            if gg is None:
                gg = scale_to_size(template, g["size"])
                basis = f"sibling:{probe['name']}"
                if gg is None:
                    return self._unknown(g, "the published file size is missing")
            elif len(g["shards"]) > 1:
                gg, basis = expand_split(gg, g["size"]), "first-shard"
                if gg is None:                       # no published size to spread over the other parts
                    return self._unknown(g, "the published file size is missing")
            confirmed = basis in ("header", "first-shard")
            # The shards of a split file must be shown to form one complete artifact before
            # anything is concluded from them. If they cannot, that is missing information,
            # never "not supported".
            shard_problem = getattr(headers.get(g["name"]), "shard_check", None) if g["name"] in headers \
                else getattr(probe_gg, "shard_check", None) if (g["is_split"] and gg is template) else None
            if g["is_split"] and shard_problem is None and len(g["shards"]) > 1:
                shard_problem = check_shard_set(g)
            facts = classify_gguf(gg)
            quant = quant_from_name(g["name"])
            if not confirmed and facts.get("bits_per_weight") is not None:
                facts["bits_per_weight"] = quant_bits_label(quant)
            facts["metadata_basis"] = basis
            is_projector = facts.get("arch") in ("clip",) or "mmproj" in g["name"].lower()
            if shard_problem and not is_projector:
                res = {"verdict": _verdict(V_UNKNOWN, "INSUFFICIENT METADATA", [shard_problem])}
                speed = best = memory = {}
                return {**self._unknown(g, shard_problem), "verdict": "INSUFFICIENT METADATA",
                        "verdict_code": V_UNKNOWN, "reasons": [shard_problem], "arch": facts.get("arch"),
                        "model_type": facts.get("model_type"), "n_params_total": facts.get("n_params_total"),
                        "n_params_active": facts.get("n_params_active"), "metadata_basis": basis,
                        "metadata_confirmed": confirmed, "metadata_basis_label": basis_label(basis, g),
                        "feasibility": "UNKNOWN", "context_tokens": None, "complete": g.get("complete", True),
                        "_res": {**res, "facts": facts, "stage": "PREDICTED", "candidates": [], "best": None,
                                 "speed": None, "memory": None, "context_options": [], "context_curve": []}}
            res = analyze(gg, facts, ctx, hw, lim, arch_support=arch_support_fn(facts.get("arch")),
                          backend_available=True, backend_build=build, refs=refs, is_projector=is_projector,
                          max_context_search=full)
            speed = res.get("speed") or {}
            best = res.get("best") or {}
            memory = res.get("memory") or {}
            return {
                "name": g["name"], "shards": [s["name"] for s in g["shards"]], "is_split": g["is_split"],
                "complete": g.get("complete", True), "size_bytes": g["size"], "quant": quant,
                "bpw": facts.get("bits_per_weight"), "arch": facts.get("arch"),
                "model_type": facts.get("model_type"), "n_params_total": facts.get("n_params_total"),
                "n_params_active": facts.get("n_params_active"),
                "metadata_basis": basis, "metadata_confirmed": confirmed,
                "metadata_basis_label": basis_label(basis, g),
                "verdict": (res.get("verdict") or {}).get("verdict"), "reasons": (res.get("verdict") or {}).get("reasons"),
                "verdict_code": (res.get("verdict") or {}).get("code"),
                "mode": best.get("mode"), "execution": best.get("label"),
                "feasibility": best.get("feasibility") or res.get("feasibility"),
                "vram_mib": memory.get("vram_mib"), "ram_mib": memory.get("ram_mib"),
                "decode_tps": speed.get("decode") or best.get("decode_tps"),
                "speed_provenance": speed.get("provenance", "ANALYTICAL ESTIMATE"),
                "low_confidence": speed.get("low_confidence", True),
                "context_tokens": res.get("context_tokens"), "requested_context_feasible": res.get("requested_context_feasible"),
                "cpu_capable": cpu_placement_feasible(gg, facts, ctx, hw, build) if res.get("best") else False,
                "max_context_tokens": res.get("max_context_tokens"),
                "config": (res.get("best") or {}).get("config"),
                "_res": res,
            }

        variants = [brief(g, full=False) for g in groups]
        base["variants"] = variants

        def find(name: str) -> dict[str, Any] | None:
            return next((v for v in variants if v["name"] == name), None)

        refused: dict[str, str] = {}       # files whose own header could not be read in this analysis

        def read_own_header(pick: dict[str, Any]) -> bool:
            """Replace a sibling-derived entry with one from the file's own header."""
            g = next(gr for gr in groups if gr["name"] == pick["name"])
            if g["name"] in refused:
                # Asked for once already (as the user's choice, say, and again as the
                # recommendation): the answer will not differ, so it is not asked again.
                if not any("could not be read" in x for x in pick.get("reasons") or []):
                    pick["reasons"] = list(pick.get("reasons") or []) + [
                        f"its own header could not be read ({refused[g['name']]}); architecture taken from "
                        f"{probe['name']}"]
                return False
            try:
                headers[g["name"]] = self.header(repo_id, sha, g)
            except RETRIEVABLE as e:
                log.info("header read failed for %s: %s", g["name"], e)
                refused[g["name"]] = str(e)
                pick["reasons"] = list(pick.get("reasons") or []) + [
                    f"its own header could not be read ({e}); architecture taken from {probe['name']}"]
                return False
            note(headers[g["name"]])
            headers_seen.append(headers[g["name"]])
            ok, why = is_model_header(headers[g["name"]])
            if not ok:
                log.info("%s is not a language model (%s); described from %s instead", g["name"], why, probe["name"])
                pick["reasons"] = list(pick.get("reasons") or []) + [f"its header says it is {why}"]
                return False
            bases[g["name"]] = "header"
            variants[variants.index(pick)] = brief(g, full=False)
            return True

        # The recommendation is always made; the file shown in full is the one asked
        # for, or else the recommended one.
        recommended_pick = None
        for _ in range(2):
            rec = recommend_variant(variants)
            pick = rec.get("variant")
            if not pick:
                break
            recommended_pick = pick
            # Read the recommended file's own header instead of relying on its sibling's.
            if confirm_recommended and not pick.get("metadata_confirmed") and read_own_header(pick):
                continue          # its verdict may have changed: decide again, once
            break
        rec = recommend_variant(variants)
        base["recommended"] = ({"file": rec["variant"]["name"], "reason": rec["reason"], "confidence": rec["confidence"]}
                               if rec.get("variant") else {"file": None, "reason": rec["reason"], "confidence": "HIGH"})

        if any(v.get("verdict") == "INSUFFICIENT METADATA" for v in variants):
            why = next((x for v in variants for x in (v.get("reasons") or []) if "shard" in x), None)
            base["warnings"].append("not every file of this model can be checked: "
                                    + (why or "its file metadata is incomplete"))

        chosen = None
        if exact_file:
            chosen = find(exact_file)          # None when it is not a model file of this repository
            if chosen is not None and not chosen.get("metadata_confirmed"):
                read_own_header(chosen)        # a file the user picked is read, not inferred from its sibling
                chosen = find(exact_file) or chosen
        if chosen is None:
            chosen = recommended_pick
        if chosen is not None and not brief_only:
            # Its entry may have been replaced by its own-header result: look it up again by name.
            chosen = find(chosen["name"]) or chosen
            g = next(gr for gr in groups if gr["name"] == chosen["name"])
            full = brief(g, full=True)
            variants[variants.index(chosen)] = full
            chosen = full
            preview = {k: v for k, v in full["_res"].items() if k != "facts"}
            preview.update(
                name=full["name"], size_bytes=full["size_bytes"], quant=full["quant"], shards=full["shards"],
                is_split=full["is_split"], complete=full["complete"], metadata_basis=full["metadata_basis"],
                metadata_confirmed=full["metadata_confirmed"],
                metadata_basis_label=full["metadata_basis_label"],
                facts=full["_res"].get("facts"), download_bytes=g["size"],
                context_options=context_options((full["_res"].get("facts") or {}).get("context_length_train"),
                                                full.get("max_context_tokens"), ctx))
            base["preview"] = preview
            res_memory = full["_res"].get("memory") or {}
            base["warnings"] += self._live_warnings(res_memory.get("vram_mib"), res_memory.get("ram_mib"))
            if not full.get("complete", True):
                base["warnings"].append(f"{full['name']} is a split model whose shards are not all in the repository")
            plan = {"stage": "PREDICTED", "repo_id": repo_id, "revision": sha, "file_name": full["name"],
                    "context_tokens": full["_res"].get("context_tokens"),
                    "config": (full["_res"].get("best") or {}).get("config"),
                    "verdict": full.get("verdict"), "speed": full["_res"].get("speed"),
                    "backend_id": "llama.cpp", "backend_build": build,
                    "hardware_fingerprint": hw["fingerprint"], "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "note": "best PREDICTED configuration before download; Auto Optimize replaces it with a verified one"}
            if plan["config"]:
                self.db.set_json(f"preflight_plan:{repo_id}:{full['name']}", plan)
        for v in variants:
            v.pop("_res", None)
        base["metadata"] = metadata(probe["name"])
        return self._finish(base, cache_key, started, before, use_cache and not exact_file, len(headers_seen))

    def _not_model(self, g: dict[str, Any], why: str) -> dict[str, Any]:
        """A file whose own header says it is not a language model (projector, imatrix data)."""
        return {**self._unknown(g, why), "verdict": "NOT SUPPORTED", "reasons": [f"{why[0].upper()}{why[1:]}"],
                "metadata_basis": "header", "metadata_confirmed": True, "metadata_basis_label": "this file's own header"}

    def _unknown(self, g: dict[str, Any], reason: str) -> dict[str, Any]:
        return {"name": g["name"], "shards": [s["name"] for s in g["shards"]], "is_split": g["is_split"],
                "complete": g.get("complete", True), "size_bytes": g["size"], "quant": quant_from_name(g["name"]),
                "bpw": quant_bits_label(quant_from_name(g["name"])), "arch": None, "model_type": None,
                "metadata_basis": "unavailable", "metadata_confirmed": False, "verdict": "UNKNOWN",
                "verdict_code": V_UNKNOWN, "reasons": [reason],
                "decode_tps": None, "speed_provenance": "UNAVAILABLE", "low_confidence": True,
                "vram_mib": None, "ram_mib": None, "config": None}

    def _finish(self, base: dict[str, Any], cache_key: str, started: float, before: int, store: bool,
                headers: int | None = None) -> dict[str, Any]:
        out = {**base, "cached": False, "elapsed_ms": round((time.time() - started) * 1000)}
        out.setdefault("metadata", {"bytes_fetched": 0, "headers_read": 0})
        if headers is not None:
            out["metadata"]["headers_read"] = headers
        log.info("pre-download analysis %s: %d ms, %d bytes in %d header read(s), %d version(s)",
                 base.get("repo_id"), out["elapsed_ms"], out["metadata"]["bytes_fetched"],
                 out["metadata"]["headers_read"], len(out.get("variants") or []))
        if store:
            with self._lock:
                self.db.set_json(cache_key, {"ts": time.time(), "result": {k: v for k, v in out.items() if k != "elapsed_ms"}})
                self._prune()
        return out

    def _prune(self) -> None:
        rows = self.db.query("SELECT key FROM kv WHERE key LIKE 'preflight:%'")
        if len(rows) <= PREFLIGHT_CACHE_MAX:
            return
        stamped = []
        for r in rows:
            v = self.db.get_json(r["key"])
            stamped.append(((v or {}).get("ts") or 0, r["key"]))
        for _, key in sorted(stamped)[:len(rows) - PREFLIGHT_CACHE_MAX]:
            self.db.exec("DELETE FROM kv WHERE key=?", (key,))

    def calibration_stamp(self) -> list[Any] | None:
        """How much measured evidence exists on this computer right now.

        Part of every prediction's cache key: a new benchmark must change predictions,
        not wait for the cache to expire.
        """
        try:
            row = self.db.query("SELECT COUNT(*) AS n, MAX(COALESCE(finished_at, started_at, '')) AS last "
                                "FROM benchmarks WHERE quality_ok=1 AND decode_tps IS NOT NULL")[0]
        except Exception:                          # never let bookkeeping block a prediction
            return None
        return [row["n"], row["last"]]

    def plan_for_download(self, repo_id: str, file_name: str, fingerprint: str | None) -> dict[str, Any] | None:
        """The prediction saved for a file that has just finished downloading."""
        plan = self.db.get_json(f"preflight_plan:{repo_id}:{file_name}")
        if not plan or not plan.get("config"):
            return None
        if plan.get("hardware_fingerprint") != fingerprint:
            log.info("pre-download plan for %s was made on other hardware; not used as a starting point", file_name)
            return None
        return plan
