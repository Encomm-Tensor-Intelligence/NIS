"""Measurements that exist only as written research notes in this repository.

These are real runs, but they are not benchmark rows: the run did not pass the
correctness gate, so Auto Optimize never stored it. They are kept apart from the
benchmark database on purpose, labelled as documented, and used only to widen a
prediction's band for the exact hardware they were measured on.
"""
from __future__ import annotations

from typing import Any

# Reference development computer: RTX 3070 8 GB, Ryzen 7 3700X, 32 GB RAM.
DOCUMENTED_OBSERVATIONS: list[dict[str, Any]] = [
    {
        "id": "inkling2-mini-iq4nl-hybrid-3070-b12631",
        "matches_hardware": {"gpu_name_contains": "3070", "vram_total_mib": 8192, "cpu_contains": "3700X"},
        "matches_model": {"arch": "inkling2_loop", "bits_per_weight_max": 6.0},
        # Weight placement of the run, in MiB: 469 MiB on the GPU, 16,331 MiB in host memory.
        "placement_mib": {"non_expert_gpu_mib": 469.0, "non_expert_host_mib": 1347.0,
                          "expert_gpu_mib": 0.0, "expert_host_mib": 14984.0},
        "facts": {"arch": "inkling2_loop", "model_type": "looped-moe", "is_moe": True,
                  "n_experts": 128, "n_experts_active": 8, "n_params_active": None, "n_params_expert": None,
                  "n_layers_physical": 24, "bits_per_weight": 4.25, "kv_bytes_per_token": 49152.0},
        "config": {"context_tokens": 4096, "gpu_layers": 14, "cpu_moe": True, "moe_cache_mib": 512},
        "decode_tps": 1.0, "decode_low": 0.6, "decode_high": 1.5, "prefill_tps": None, "prompt_tokens": 4096,
        "source": ("DOCUMENTED MEASUREMENT (research notes in this repository, llama.cpp b12631; not a benchmark "
                   "row: the run did not pass the correctness gate)"),
        "label": "Inkling-2-Mini IQ4_NL, hybrid placement (documented run)",
    },
]


def hardware_matches(report: dict[str, Any] | None, want: dict[str, Any]) -> bool:
    """Whether the scanned hardware is the computer a documented observation was made on."""
    if not report or not want:
        return False
    gpus = [g for g in (report.get("gpus") or []) if isinstance(g, dict)]
    if not gpus:
        return False
    g = gpus[0]
    name = str(g.get("name") or "")
    if want.get("gpu_name_contains") and want["gpu_name_contains"].lower() not in name.lower():
        return False
    vram = g.get("vram_total_mib")
    if want.get("vram_total_mib") and (vram is None or abs(int(vram) - int(want["vram_total_mib"])) > 64):
        return False
    cpu = str(report.get("cpu_model") or "")
    if want.get("cpu_contains") and want["cpu_contains"].lower() not in cpu.lower():
        return False
    return True


def model_matches(facts: dict[str, Any], want: dict[str, Any]) -> bool:
    if want.get("arch") and facts.get("arch") != want["arch"]:
        return False
    bpw = facts.get("bits_per_weight")
    if want.get("bits_per_weight_max") and (bpw is None or float(bpw) > float(want["bits_per_weight_max"])):
        return False
    return True
