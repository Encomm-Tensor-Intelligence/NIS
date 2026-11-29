"""Measured placement — what the backend really allocated, read from its own log.

The memory planner predicts; the request specifies. Only the loader knows what
ended up on each device after op-support checks, tensor overrides, repacking
and allocator decisions. This parser reads those lines from a llama.cpp
server log so the UI can show all three views side by side.

Format strings are taken from the pinned source (commit e300919cc):

- ``src/llama-model.cpp``   ``%s: %12s model buffer size = %8.2f MiB``
                             ``%s: offloaded %d/%d layers to GPU``
- ``src/llama-kv-cache.cpp`` ``%s: %10s KV buffer size = %8.2f MiB``
- ``src/llama-context.cpp``  ``%s: %10s compute buffer size = %8.2f MiB``
                             ``%s: n_ctx = %u`` / ``n_ubatch`` / ``flash_attn``

Anything the log does not contain is reported as unavailable, never inferred.
A WDDM device allocation can still be paged by the driver: these are the
backend's own allocations, not a guarantee of physical residency.
Host buffers in the archived logs are ``CPU`` and ``CUDA_Host``; the regexes for
ninfer's startup summary and for both backends' per-request lines are taken from
archived logs of the installed releases (``logs/`` in the repository).
"""
from __future__ import annotations

import re
from typing import Any, Iterable

_BUFFER = re.compile(
    r"(?P<buf>\S+)\s+(?P<kind>model buffer size|KV buffer size|compute buffer size|"
    r"output buffer size|layer input buffer size|rotation buffer size)\s*=\s*(?P<mib>[\d.]+)\s*MiB")
_OFFLOADED = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU")
_REPEATING = re.compile(r"offloading\s+(\d+)\s+repeating layers to GPU")
_OUTPUT_LAYER = re.compile(r"offloading output layer to GPU")
_FIT_ABORT = re.compile(r"common_fit_params:.*failed to fit params.*?(?:abort)?")
_FIT_OK = re.compile(r"common_fit_params:.*(?:fit(?:ted)? params|n_gpu_layers\s*=|using)")
_SCALAR = {
    "n_ctx": re.compile(r"\bn_ctx\s+=\s+(\d+)"),
    "n_ctx_seq": re.compile(r"\bn_ctx_seq\s+=\s+(\d+)"),
    "n_ctx_slot": re.compile(r"n_ctx_slot\s*=\s*(\d+)"),
    "n_slots": re.compile(r"n_slots\s*=\s*(\d+)"),
    "n_seq_max": re.compile(r"\bn_seq_max\s+=\s+(\d+)"),
    "n_ubatch": re.compile(r"\bn_ubatch\s+=\s+(\d+)"),
    "n_batch": re.compile(r"\bn_batch\s+=\s+(\d+)"),
}
_FLASH = re.compile(r"flash_attn\s+=\s*(\S+)")
_KV_UNIFIED = re.compile(r"kv_unified\s*=\s*'?(\w+)'?")
_CACHE_NOTE = re.compile(r"(?i)(moe cache|moe-cache|expert cache).*")
_WARNINGS = re.compile(r"\bW\s+\S*(load|fit|impl|cache)\S*:.*")
# Loader failures as the server prints them ("E load: ...", CUDA allocation errors, a rejected flag).
_LLAMA_ERROR = re.compile(
    r"(?i)(\bE\s+\S*(load|srv|impl)\S*:|error loading model|load error|out of memory|unknown argument"
    r"|failed to (allocate|load|create)|ggml_cuda|cuda error)")

_HOST_BUFFERS = ("CPU", "CUDA_Host", "HIP_Host", "SYS")


def _location(buffer: str) -> str:
    name = buffer.upper()
    if name == "SYS" or name.endswith("_HOST") or name.startswith("CPU"):
        return "host"
    return "device"


def parse_llamacpp_log(lines: Iterable[str]) -> dict[str, Any]:
    """Summarize allocation evidence from llama.cpp server log lines."""
    out: dict[str, Any] = {
        "provenance": "MEASURED(backend-load-log)",
        "backend": "llama.cpp",
        "offloaded_layers": None, "layer_total": None, "repeating_layers_gpu": None,
        "output_layer_gpu": None, "model_buffers": [], "kv_buffers": [], "compute_buffers": [],
        "fit": None, "scalars": {}, "cache_notes": [], "warnings": [], "errors": [],
        "model_loaded": False, "listening": False,
    }
    for raw in lines:
        line = raw.rstrip("\r\n")
        m = _BUFFER.search(line)
        if m:
            entry = {"buffer": m["buf"], "mib": float(m["mib"]), "location": _location(m["buf"]),
                     "line": line.strip()[-160:]}
            kind = m["kind"]
            key = "model_buffers" if kind.startswith("model") else (
                "kv_buffers" if kind.startswith("KV") else "compute_buffers")
            out[key].append(entry)
            continue
        if (m := _OFFLOADED.search(line)):
            out["offloaded_layers"], out["layer_total"] = int(m[1]), int(m[2])
        elif (m := _REPEATING.search(line)):
            out["repeating_layers_gpu"] = int(m[1])
        elif _OUTPUT_LAYER.search(line):
            out["output_layer_gpu"] = True
        elif "common_fit_params" in line:
            if _FIT_ABORT.search(line):
                out["fit"] = {"aborted": True, "reason": line.split("abort")[0].split(": ", 1)[-1].strip()[:200]}
            elif out["fit"] is None and _FIT_OK.search(line):
                out["fit"] = {"aborted": False}
        for name, pattern in _SCALAR.items():
            if (m := pattern.search(line)) and name not in out["scalars"]:
                out["scalars"][name] = int(m[1])
        if (m := _FLASH.search(line)) and "flash_attn" not in out["scalars"]:
            out["scalars"]["flash_attn"] = m[1]
        if (m := _KV_UNIFIED.search(line)) and "kv_unified" not in out["scalars"]:
            out["scalars"]["kv_unified"] = m[1].lower() == "true"
        if (m := _CACHE_NOTE.search(line)):
            out["cache_notes"].append(m[0].strip()[-200:])
        if _WARNINGS.search(line) and len(out["warnings"]) < 40:
            out["warnings"].append(line.strip()[-200:])
        if "model loaded" in line:
            out["model_loaded"] = True
        if "listening on" in line:
            out["listening"] = True
        if _LLAMA_ERROR.search(line) and len(out["errors"]) < 12:
            out["errors"].append(line.strip()[-220:])

    def total(entries, location):
        return round(sum(e["mib"] for e in entries if e["location"] == location), 2)
    for label, key in (("weights", "model_buffers"), ("kv", "kv_buffers"), ("compute", "compute_buffers")):
        out[f"{label}_device_mib"] = total(out[key], "device")
        out[f"{label}_host_mib"] = total(out[key], "host")
    out["device_total_mib"] = round(sum(out[f"{k}_device_mib"] for k in ("weights", "kv", "compute")), 2)
    out["host_total_mib"] = round(sum(out[f"{k}_host_mib"] for k in ("weights", "kv", "compute")), 2)
    out["complete"] = bool(out["model_buffers"]) and out["model_loaded"]
    return out


def parse_ninfer_log(lines: Iterable[str]) -> dict[str, Any]:
    """ninfer-serve prints an aggregate startup summary rather than per-buffer lines.

    Formats below are taken from archived startup logs of release 2026-11-22.5
    (``logs/ninfer-20261122-*.log``), e.g.

    ``engine ready | Inkling-2-Mini-UD-IQ4_XS | total 1m 33.4s | weights 1.95 GiB | CUDA sync auto``
    ``engine | Inkling 2: experts in pinned host memory and artifact files, cache 0 MiB (0 slots),
    2 layer bank(s) 1337 MiB, metadata 0.4 MiB, pinned delivery 136.6 MiB, pinned expert sources
    6014 MiB, expert sources in the files 7371 MiB ...``
    ``capacity | KV 4,096 tokens, mxfp8, explicit | pages 0/0 | runtime 3.22 GiB | free 644.2 MiB``

    The backend's own categories overlap (files, pinned sources, banks), so
    nothing is summed into a total: each stated quantity is kept as reported.
    """
    out: dict[str, Any] = {
        "provenance": "MEASURED(backend-load-log)", "backend": "ninfer",
        "placement_lines": [], "model_loaded": False, "complete": False,
        "device_weights_gib": None, "load_time_s": None, "kv": None, "free_vram_at_ready_mib": None,
        "expert": {}, "ready_at": None, "errors": [],
        "workspace_mib": None, "kv_max_mib": None, "kv_dtype": None,
    }

    def mib(value: str, unit: str) -> float:
        return float(value) * (1024.0 if unit.lower().startswith("gib") else 1.0)

    duration = 0.0
    for raw in lines:
        line = raw.rstrip("\r\n")
        low = line.lower()
        if "mib" in low and any(word in low for word in ("expert", "cache", "kv", "bank", "pin", "layer", "residen")):
            out["placement_lines"].append(line.strip()[-220:])
        if (g := _NINFER_WEIGHTS.search(line)):
            out["device_weights_gib"] = float(g[1])
        if (g := _NINFER_LOAD.search(line)):
            text = g[1]
            duration = 0.0
            for part in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", text):
                duration += float(part[0]) * {"h": 3600, "m": 60, "s": 1}[part[1]]
            out["load_time_s"] = round(duration, 1)
        if (g := _NINFER_EXPERTS.search(line)):
            cache, slots, banks, bank_mib, pinned, files = g.groups()
            out["expert"] = {"cache_mib": float(cache), "cache_slots": int(slots), "layer_banks": int(banks),
                             "layer_bank_mib": float(bank_mib), "pinned_expert_sources_mib": float(pinned),
                             "expert_sources_in_files_mib": float(files),
                             "residency": "host(pinned)+files" if float(pinned) else "files"}
        if (g := _NINFER_CAPACITY.search(line)):
            tokens, dtype = int(g[1].replace(",", "")), g[2]
            runtime_mib = mib(g[3], g[4]) if g[3] else None
            free_mib = mib(g[5], g[6]) if g[5] else None
            out["kv"] = {"tokens": tokens, "dtype": dtype}
            out["runtime_mib"] = runtime_mib
            out["free_vram_at_ready_mib"] = free_mib
        if (g := _NINFER_ENGINE.search(line)):
            out["kv_dtype"], out["kv_max_mib"], out["workspace_mib"] = g[1], float(g[2]), float(g[3])
        if "listening on" in low or "engine ready" in low:
            out["model_loaded"] = True
            out["ready_at"] = line.strip()[:23] if line[:4].isdigit() else None
        if " ERROR " in line and len(out["errors"]) < 8:
            # The backend's own diagnosis of a failed start, e.g.
            # "failed to pin 8192 MiB of host memory: the host has 7870 MiB available"
            out["errors"].append(line.strip()[-220:])
    out["complete"] = out["model_loaded"] and bool(out["expert"])
    return out


# --------------------------------------------------------------------------
# Per-request statistics the backends print in their own logs
# --------------------------------------------------------------------------
_LLAMA_PROMPT = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
_LLAMA_EVAL = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
_LLAMA_TOTAL = re.compile(r"total time =\s*([\d.]+) ms /\s*(\d+) tokens")
_NINFER_REQUEST = re.compile(
    r"req#(\d+) done \| (?:(\S+) \| )?([^|]+?) \| prompt (\d+) \| output (\d+) \| cache (\d+) \(([\d.]+)%\) "
    r"\| TTFT ([\d.]+)s \| total ([\d.]+)s \| prefill ([\d.]+) tok/s \| decode ([\d.]+) tok/s(?: \| (.*))?")
_NINFER_DRAFT = re.compile(r"dspark accepted (\d+)/(\d+) \(([\d.]+)%\)")
_NINFER_THROUGHPUT = re.compile(r"throughput \| ([\d.]+)s \| (.*)")

_NINFER_WEIGHTS = re.compile(r"engine ready \|.*?\| weights ([\d.]+) (GiB|MiB)")
_NINFER_LOAD = re.compile(r"\| total ((?:\d+(?:\.\d+)?[hms]\s*)+)")
_NINFER_EXPERTS = re.compile(r"cache (\d+) MiB \((\d+) slots\), (\d+) layer banks?\(s\)? (\d+) MiB.*?"
                            r"pinned expert sources (\d+) MiB, expert sources in the files (\d+) MiB")
_NINFER_CAPACITY = re.compile(r"capacity \| KV ([\d,]+) tokens, (\w+), \w+ \| pages \S+ \| runtime ([\d.]+) (GiB|MiB) \| free ([\d.]+) (MiB|GiB)")
# "engine | Inkling 2: 1 sequence(s), prompt chunks of 2048 tokens, mxfp8 KV 524 MiB at most, growing
#  with the sequences beside an elastic expert cache, workspace 1338 MiB"
_NINFER_ENGINE = re.compile(r"(\w+) KV (\d+) MiB at most.*?workspace (\d+) MiB")

REQUEST_PROVENANCE = {
    "llama.cpp": "MEASURED(backend log, slot timing line)",
    "ninfer": "MEASURED(backend log; decode count includes drafted-and-verified tokens)",
}


def request_stats(lines: Iterable[str], backend: str) -> dict[str, Any] | None:
    """The most recently completed request as the backend itself timed it.

    Same shape as a response ``timings`` object plus ``ttft_ms``/``total_ms``,
    so callers can use one representation whether or not the response carried
    timings. None when the log holds no completed request.
    """
    lines = [l.rstrip("\r\n") for l in lines]
    if backend in ("ninfer",):
        for line in reversed(lines):
            m = _NINFER_REQUEST.search(line)
            if not m:
                continue
            prompt_n, output_n, cache_n = int(m[4]), int(m[5]), int(m[6])
            stats = {
                "prompt_n": prompt_n - cache_n, "prompt_tokens": prompt_n, "cache_n": cache_n,
                "prompt_ms": round(1000.0 * (prompt_n - cache_n) / float(m[10]), 1),
                "prompt_per_second": float(m[10]),
                "predicted_n": output_n, "predicted_per_second": float(m[11]),
                "predicted_ms": round(1000.0 * max(output_n - 1, 0) / float(m[11]), 1),
                "ttft_ms": round(1000.0 * float(m[8]), 1), "total_ms": round(1000.0 * float(m[9]), 1),
                "finish_reason": m[3].strip(), "endpoint": m[2], "request": int(m[1]),
            }
            if m[12] and (d := _NINFER_DRAFT.search(m[12])):
                stats["draft"] = {"method": "dspark", "accepted": int(d[1]), "proposed": int(d[2]),
                                  "acceptance_pct": float(d[3])}
            stats["provenance"] = REQUEST_PROVENANCE[backend]
            return stats
        return None
    current: dict[str, Any] = {}
    last: dict[str, Any] | None = None
    for line in lines:
        if (g := _LLAMA_PROMPT.search(line)):
            current = {"prompt_ms": float(g[1]), "prompt_n": int(g[2]),
                       "prompt_per_second": 1000.0 * int(g[2]) / float(g[1]) if float(g[1]) else None}
        elif (g := _LLAMA_EVAL.search(line)):
            # The server's own figure excludes the first token, which is produced with the prompt:
            # archived line "19830.13 ms / 48 tokens (... 2.37 tokens per second)" = 47 / 19.83 s.
            n = int(g[2])
            current.update(predicted_ms=float(g[1]), predicted_n=n,
                           predicted_per_second=1000.0 * max(n - 1, 0) / float(g[1]) if float(g[1]) and n > 1 else None)
        elif (g := _LLAMA_TOTAL.search(line)) and current.get("prompt_n") is not None:
            current["total_ms"] = float(g[1])
            # First token is produced at the end of prefill; the rest during generation.
            if current.get("predicted_n"):
                current["ttft_ms"] = round(current["prompt_ms"] + current.get("predicted_ms", 0.0) / current["predicted_n"], 1)
            current["provenance"] = REQUEST_PROVENANCE["llama.cpp"]
            last, current = current, {}
    if last and "cache_n" not in last:
        last.setdefault("cache_n", None)
    return last


def live_throughput(lines: Iterable[str], backend: str = "ninfer") -> dict[str, Any] | None:
    """The backend's most recent periodic throughput report (ninfer prints one every 5 s)."""
    for raw in reversed(list(lines)):
        m = _NINFER_THROUGHPUT.search(raw)
        if not m:
            continue
        rest = m[2]
        pick = lambda pattern: (float(x[1]) if (x := re.search(pattern, rest)) else None)  # noqa: E731
        return {"window_s": float(m[1]), "decode_tps": pick(r"decode ([\d.]+) tok/s"),
                "decode_tokens": pick(r"decode [\d.]+ tok/s \((\d+) tok\)"),
                "prefill_tps": pick(r"prefill ([\d.]+) tok/s"),
                "prefill_tokens": pick(r"prefill [\d.]+ tok/s \((\d+) tok\)"),
                "running": int(pick(r"running (\d+)") or 0), "host_share_pct": pick(r"host ([\d.]+)%"),
                "provenance": "MEASURED(backend log, periodic throughput report)"}
    return None


def verify_placement_vs_config(cfg: dict[str, Any] | None, measured: dict[str, Any] | None) -> dict[str, Any] | None:
    """Did the engine really apply what was requested? From its own load report only.

    - **expert residency**: --cpu-moe / --n-cpu-moe / tensor overrides put expert weights
      in host buffers, so a completed load reporting no host weight bytes did not apply
      the request (a real, version-dependent failure mode).
    - **context**: the engine reports its actual n_ctx (and per-slot n_ctx_slot); a total
      below the requested one is flagged so it can never read as the selected context.
    - **expert cache**: a load-log mention is reported as evidence; absence of a mention
      is not proof the flag was ignored, and is never reported as a failure.
    """
    if not cfg or not measured or not measured.get("complete"):
        return None
    out: dict[str, Any] = {"provenance": "MEASURED(backend load report)", "checks": {}}
    requested_host = bool(cfg.get("cpu_moe")) or cfg.get("n_cpu_moe") is not None \
        or bool(cfg.get("cpu_expert_blocks"))
    if requested_host:
        host = measured.get("weights_host_mib") or 0.0
        out["checks"]["experts_on_host"] = {
            "requested": True, "host_weight_mib": round(host, 1),
            "applied": host > 0,
            "note": (None if host > 0 else
                     "the load completed with all weights in device buffers: this build did "
                     "not apply the requested host-expert placement"),
        }
    if cfg.get("moe_cache_mib"):
        notes = (measured.get("cache_notes") or [])[:2]
        out["checks"]["expert_cache"] = {
            "requested_mib": cfg.get("moe_cache_mib"),
            "load_report_evidence": notes or None,
            "note": (None if notes else
                     "the load report does not mention the expert cache; whether this build "
                     "applied --moe-cache-mib cannot be confirmed from its log"),
        }
    requested_ctx = cfg.get("context_tokens")
    reported = (measured.get("scalars") or {}).get("n_ctx")
    per_slot = (measured.get("scalars") or {}).get("n_ctx_slot")
    if requested_ctx and isinstance(reported, int):
        # llama-server's -c is the TOTAL context across all parallel slots (per-slot size
        # is reported separately), so the engine's n_ctx should equal the requested value
        # exactly — whatever the slot count.
        expected_total = int(requested_ctx)
        out["checks"]["context"] = {
            "requested": int(requested_ctx), "reported_total": reported,
            "reported_per_slot": per_slot, "match": reported == expected_total,
            "note": (None if reported == expected_total else
                     f"the engine is serving {reported} context tokens in total, not the "
                     f"requested {expected_total}: the selected context was NOT fully granted"),
        }
    return out if out["checks"] else None
