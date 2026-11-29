"""Hardware-aware execution cost model (analytical; every coefficient is labelled).

This is the resource-aware fallback used BEFORE a model is downloaded, when no
measurement of it exists. It follows `docs/research/HARDWARE_PERFORMANCE_MODEL.md`:
decode at batch one is a bandwidth-bound matvec, prefill is compute-bound on the
GPU and bandwidth-bound on the CPU. It does not model kernel launch overhead,
expert-cache behaviour beyond a coverage argument, paging, or architecture quirks,
so its output is an *ANALYTICAL ESTIMATE* with a deliberate low..high band, and a
calibrated estimate replaces it whenever a measurement exists.

Rates:
- GPU memory bandwidth / peak FP16 tensor throughput: the manufacturer's published
  specification for the detected GPU name (not measured here); unknown GPUs get
  nothing — no number is invented for them.
- PCIe: calculated from the link generation and width NVML reports (protocol ceiling).
- System RAM: estimated from the installed modules (SMBIOS capacity/clock) when the
  OS reports them, otherwise a stated assumption.
- CPU: stated assumptions (effective quantized-matvec rate and FLOP rate per physical
  core). These are the weakest inputs and are why CPU-bound predictions are LOW
  confidence until a local benchmark calibrates them.
"""
from __future__ import annotations

import re
from typing import Any

GB = 1e9
MIB = 1048576

# (model number, memory bandwidth GB/s, dense FP16 tensor TFLOP/s). More specific names first,
# so "3060 Ti" is tried before "3060". Consumer desktop parts only; laptop GPUs report
# "Laptop GPU"/"Notebook" and are deliberately left unknown. The bandwidth figures are the
# manufacturers' published numbers; the throughput figures are approximate class values.
GPU_SPECS: list[tuple[str, float, float]] = [
    (r"Titan RTX", 672, 65.0), (r"RTX 5090", 1792, 209.5), (r"RTX 5080", 960, 112.8), (r"RTX 5070 Ti", 896, 105.0),
    (r"RTX 5070", 672, 93.8), (r"RTX 4090", 1008, 165.2), (r"RTX 4080 Super", 736, 121.9), (r"RTX 4080", 717, 121.9),
    (r"RTX 4070 Ti Super", 544, 80.3), (r"RTX 4070 Ti", 504, 80.3), (r"RTX 4070 Super", 504, 58.4), (r"RTX 4070", 504, 58.4),
    (r"RTX 4060 Ti", 288, 42.6), (r"RTX 4060", 272, 30.3),
    (r"RTX 3090", 936, 71.0), (r"RTX 3080 Ti", 912, 59.5), (r"RTX 3080", 760, 59.5), (r"RTX 3070 Ti", 448, 51.3),
    (r"RTX 3070", 448, 40.6), (r"RTX 3060 Ti", 608, 40.6), (r"RTX 3060", 360, 25.3), (r"RTX 3050", 224, 12.7),
    (r"RTX 2080 Ti", 616, 53.7), (r"RTX 2080 Super", 496, 40.0), (r"RTX 2080", 448, 40.0),
    (r"RTX 2070 Super", 448, 40.0), (r"RTX 2070", 448, 40.0), (r"RTX 2060 Super", 448, 26.9), (r"RTX 2060", 336, 26.9),
]
LAPTOP = re.compile(r"laptop|notebook", re.I)
# Matching requires the whole model number: "3060" must not match "3060 Ti", which is why
# every digit is required to sit between non-digits. "RTX" is optional (NVML reports it, but
# a name given by hand may omit it).
_SPEC_PATTERNS = [(re.compile(r"(?<!\d)" + re.escape(frag.replace("RTX ", "")) + r"(?!\d)"), bw, tf)
                  for frag, bw, tf in GPU_SPECS]

# Unmeasured coefficients. (low, nominal, high) describe how far reality is believed to sit
# from the ideal rate; the prediction band is built from them.
GPU_DECODE_EFF = (0.30, 0.55, 0.75)      # achieved fraction of VRAM bandwidth, batch-1 quantized matvec
GPU_PREFILL_EFF = (0.10, 0.22, 0.40)     # achieved fraction of dense FP16 tensor peak
# Effective weight-read rate for one token (a matrix-vector product), Q4-class weights, per
# physical core. The nominal value is anchored on one real run on the reference computer
# (Zen 2, 8 cores): Qwen3.6-35B-A3B with its 256 experts in system memory decoded at about
# 30-40 tokens/s, i.e. about 620 MiB of expert weights per token in under 30 ms (~23 GB/s).
# One run on one machine: the band around it is wide, and a local benchmark replaces it.
CPU_DECODE_GBPS_PER_CORE = (2.0, 3.0, 4.5)
# Prompt processing: each weight is reused across many tokens (a matrix-matrix product), so
# a core sustains several times the one-token rate.
CPU_PREFILL_GFLOPS_PER_CORE = (60.0, 120.0, 240.0)
GEMM_TOKENS_PER_EXPERT = 64        # tokens per expert at which batched expert compute reaches full rate
# While the CPU computes experts that live in system memory, the GPU is not idle: it runs the
# attention and shared-weight work of other layers at the same time (a pipeline). The slower
# of the two bounds the step time; a residual share of the faster one does not overlap.
# Unmeasured: 0 would be a perfect pipeline, 1 no overlap at all.
CPU_GPU_OVERLAP_RESIDUAL = 0.35
RAM_EFF = (0.35, 0.60, 0.80)             # achieved fraction of the bus peak (or of the assumption below)
RAM_ASSUMED_PEAK_GBPS = 30.0             # when the OS does not report modules (dual-channel desktop memory)
PCIE_EFF = (0.60, 0.80, 0.90)
PCIE_GT_S = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0, 6: 64.0}
CACHE_HIT_FACTOR = 0.6                   # of the covered share of a layer's experts, an LRU cache is assumed to hit
MIN_TPS_FOR_GOOD = 5.0                   # below the optimistic decode bound a model is "SLOW EXPECTED"
HOST_SHARE_SLOW = 0.60                   # without a TPS estimate: most of each token's bytes come from RAM => slow


def _linspace(t: tuple[float, float, float]) -> dict[str, float]:
    return {"low": t[0], "nominal": t[1], "high": t[2]}


def gpu_spec(name: str | None) -> dict[str, Any]:
    """Published memory bandwidth and FP16 tensor peak for a detected GPU name."""
    n = str(name or "")
    unknown = {"mem_bw_gbps": None, "tflops_fp16": None,
               "source": "UNAVAILABLE(no published specification for this GPU name)"}
    if not n or LAPTOP.search(n):
        return unknown
    for pattern, bw, tf in _SPEC_PATTERNS:
        if pattern.search(n):
            return {"mem_bw_gbps": bw, "tflops_fp16": tf,
                    "source": "PUBLISHED SPECIFICATION(manufacturer; not measured here)"}
    return unknown


def pcie_gbps(gen: int | None, width: int | None) -> tuple[float | None, str]:
    """Protocol ceiling of the link, GB/s per direction."""
    if not gen or not width:
        return None, "UNAVAILABLE(NVML reported no PCIe link)"
    g = PCIE_GT_S.get(int(gen), 8.0)
    return g * int(width) * 128 / 130 / 8, f"CALCULATED(PCIe Gen{gen} x{width} protocol ceiling; not measured)"


def ram_peak_gbps(hardware: dict[str, Any]) -> tuple[float | None, str]:
    if hardware.get("ram_bus_peak_gbps"):
        return float(hardware["ram_bus_peak_gbps"]), hardware.get("ram_bus_peak_provenance") or "ESTIMATED(SMBIOS memory modules)"
    return RAM_ASSUMED_PEAK_GBPS, "ASSUMED(typical dual-channel desktop memory; the OS did not report modules)"


def limits(hardware: dict[str, Any] | None) -> dict[str, Any]:
    """Everything the cost model needs about this computer, with provenance per field."""
    hardware = hardware or {}
    gpus = [g for g in (hardware.get("gpus") or []) if isinstance(g, dict)]
    gpu = gpus[0] if gpus else None
    spec = gpu_spec((gpu or {}).get("name"))
    gen = (gpu or {}).get("pcie_link_gen_current") or (gpu or {}).get("pcie_gen")
    width = (gpu or {}).get("pcie_link_width_current") or (gpu or {}).get("pcie_link_width")
    pcie, pcie_src = pcie_gbps(gen, width)
    ram_peak, ram_src = ram_peak_gbps(hardware)
    cores = hardware.get("cpu_physical_cores") or hardware.get("cpu_logical_cores") or 1
    return {
        "has_gpu": bool(gpu) and bool(spec["mem_bw_gbps"]),
        "gpu_name": (gpu or {}).get("name"),
        "gpu_mem_bw_gbps": spec["mem_bw_gbps"],
        "gpu_tflops_fp16": spec["tflops_fp16"],
        "gpu_source": spec["source"],
        "pcie_gbps": pcie, "pcie_source": pcie_src,
        "ram_peak_gbps": ram_peak, "ram_source": ram_src,
        "cpu_physical_cores": int(cores),
        "coefficients": {
            "gpu_decode_eff": _linspace(GPU_DECODE_EFF), "gpu_prefill_eff": _linspace(GPU_PREFILL_EFF),
            "cpu_decode_gbps_per_core": _linspace(CPU_DECODE_GBPS_PER_CORE),
            "cpu_prefill_gflops_per_core": _linspace(CPU_PREFILL_GFLOPS_PER_CORE),
            "ram_eff": _linspace(RAM_EFF), "pcie_eff": _linspace(PCIE_EFF), "cache_hit_factor": CACHE_HIT_FACTOR,
            "source": "ASSUMPTIONS(unmeasured coefficients; a local benchmark replaces them)",
        },
    }


def _rate(peak, eff: dict[str, float], scale: float = 1.0):
    """(optimistic, nominal, pessimistic) rate for a peak; None when the peak is unknown.

    Higher efficiency means a higher rate, so the optimistic bound uses ``high``.
    """
    if not peak:
        return None
    return (peak * eff["high"] * scale, peak * eff["nominal"] * scale, peak * eff["low"] * scale)


def _div(bytes_, rate) -> list[float | None]:
    if rate is None:
        return [None, None, None]
    return [bytes_ / r if r else None for r in rate]


def _add(*groups) -> list[float | None]:
    return [None if any(g[i] is None for g in groups) else sum(g[i] for g in groups) for i in range(3)]


def _worst(*groups) -> list[float | None]:
    """Largest term of each scenario (stages that can overlap: the slowest bounds the time)."""
    return [None if any(g[i] is None for g in groups) else max(g[i] for g in groups) for i in range(3)]


def _finite(seconds: list[float | None]) -> bool:
    return all(s is not None and s > 0 for s in seconds)


def band_from_seconds(seconds: list[float | None]) -> dict[str, Any]:
    """{low, value, high} tokens/s from (optimistic, nominal, pessimistic) seconds."""
    if not _finite(seconds):
        return {"low": None, "value": None, "high": None}
    tps = [1.0 / s for s in seconds]            # (high, nominal, low)
    return {"low": round(tps[2], 2), "value": round(tps[1], 2), "high": round(tps[0], 2)}


def _scaled(per_core: dict[str, float], cores: int, scale: float):
    nominal = per_core["nominal"] * cores or None
    if not nominal:
        return None
    return (per_core["high"] * cores * scale, nominal * scale, per_core["low"] * cores * scale)


def decode_seconds(facts: dict[str, Any], placement: dict[str, Any], ctx_occupancy: int,
                   lim: dict[str, Any], use_gpu: bool = True, cache_mib: float = 0.0) -> dict[str, Any]:
    """Seconds per decoded token at batch 1 for one weight placement.

    ``placement`` is ``memory_plan(...)["summary"]["weight_placement"]`` plus
    ``kv_bytes_per_token``. ``facts`` carries ``expert_fraction_per_token`` and
    ``layers_for_cache``. Returns optimistic / nominal / pessimistic seconds (None where
    a rate is unknown) and the share of each token's weight bytes in host memory.
    """
    co = lim["coefficients"]
    wp = placement
    shared_gpu = (wp.get("non_expert_gpu_mib") or 0) * MIB
    shared_host = (wp.get("non_expert_host_mib") or 0) * MIB
    exp_gpu = (wp.get("expert_gpu_mib") or 0) * MIB
    exp_host = (wp.get("expert_host_mib") or 0) * MIB
    frac = facts.get("expert_fraction_per_token")
    frac = 1.0 if frac is None else float(frac)
    e_gpu, e_host = exp_gpu * frac, exp_host * frac
    kv_tok = (wp.get("kv_bytes_per_token") or 0) * max(int(ctx_occupancy), 1)

    cpu = _scaled(co["cpu_decode_gbps_per_core"], lim["cpu_physical_cores"], GB)
    ram = _rate(lim["ram_peak_gbps"] * GB if lim["ram_peak_gbps"] else None, co["ram_eff"])
    if cpu is None and ram is None:
        cpu_rate = None
    else:
        # The CPU is bounded by its own kernel throughput and by how fast RAM feeds it.
        cpu_rate = tuple((min(a, b) if a and b else (a or b)) for a, b in zip(cpu or (None,) * 3, ram or (None,) * 3))
    g = _rate(lim["gpu_mem_bw_gbps"] * GB if lim["gpu_mem_bw_gbps"] else None,
              co["gpu_decode_eff"]) if use_gpu else None
    p = _rate(lim["pcie_gbps"] * GB if lim["pcie_gbps"] else None, co["pcie_eff"])

    per_token = shared_gpu + shared_host + e_gpu + e_host
    host_share = (shared_host + e_host) / per_token if per_token else None
    layers = facts.get("layers_for_cache") or 0
    cover = min(1.0, cache_mib * MIB / (exp_host / frac / layers)) if (cache_mib > 0 and exp_host > 0 and layers) else 0.0
    terms: dict[str, list[float | None]] = {}
    if use_gpu and g:
        terms["weights_on_gpu_s"] = _div(shared_gpu + e_gpu, g)
        terms["kv_read_s"] = _div(kv_tok, g)
        if cache_mib > 0 and e_host > 0:
            # A cache hit is a GPU read of an uploaded expert; a miss pays the PCIe upload first.
            hit = CACHE_HIT_FACTOR * cover
            terms["experts_host_s"] = _add(_div(e_host * hit, g), _div(e_host * (1 - hit), g),
                                           _div(e_host * (1 - hit), p))
        else:
            # No cache: host-resident experts execute on the CPU, in parallel with the GPU's
            # own work (see CPU_GPU_OVERLAP_RESIDUAL), not after it.
            on_cpu = _div(e_host, cpu_rate)
            on_gpu = terms["weights_on_gpu_s"]
            terms["weights_on_gpu_s"] = [
                None if (a is None or b is None) else max(a, b) + CPU_GPU_OVERLAP_RESIDUAL * min(a, b)
                for a, b in zip(on_gpu, on_cpu)]
        # Layers that stayed on the host execute on the CPU.
        terms["weights_on_host_s"] = _div(shared_host, cpu_rate)
    elif use_gpu:
        # A GPU is present but its bandwidth is not known: no number is invented for it.
        terms["unavailable_s"] = [None, None, None]
    else:
        terms["weights_s"] = _div(shared_host + shared_gpu + e_gpu, cpu_rate)
        terms["experts_host_s"] = _div(e_host, cpu_rate)
        terms["kv_read_s"] = _div(kv_tok, ram)
    out = _add(*terms.values())
    return {
        "seconds": out,
        "host_share": host_share, "cache_coverage": round(cover, 3),
        "terms": terms,
        "provenance": "ANALYTICAL ESTIMATE(bandwidth-bound matvec model; coefficients are assumptions)",
    }


def prefill_seconds(facts: dict[str, Any], placement: dict[str, Any], tokens: int,
                    lim: dict[str, Any], use_gpu: bool = True) -> dict[str, Any]:
    """Seconds to process ``tokens`` prompt tokens: compute-bound stages take the longest
    bound of each scenario. Attention's quadratic term is not modelled."""
    co = lim["coefficients"]
    wp = placement
    flops = 2.0 * (facts.get("n_params_active") or 0) * max(int(tokens), 1)
    shared_gpu, shared_host = (wp.get("non_expert_gpu_mib") or 0), (wp.get("non_expert_host_mib") or 0)
    exp_gpu, exp_host = (wp.get("expert_gpu_mib") or 0), (wp.get("expert_host_mib") or 0)
    frac = facts.get("expert_fraction_per_token") or 1.0
    per_token = shared_gpu + shared_host + (exp_gpu + exp_host) * frac
    gpu_share = ((shared_gpu + exp_gpu * frac) / per_token) if per_token else 1.0
    if not use_gpu:
        gpu_share = 0.0
    gpu_rate = _rate(lim["gpu_tflops_fp16"], co["gpu_prefill_eff"], 1e12)
    cpu = _scaled(co["cpu_prefill_gflops_per_core"], lim["cpu_physical_cores"], 1e9)
    ram = _rate(lim["ram_peak_gbps"] * GB if lim["ram_peak_gbps"] else None, co["ram_eff"])
    zero = [0.0, 0.0, 0.0]
    terms: dict[str, list[float | None]] = {
        "gpu_compute_s": _div(flops * gpu_share, gpu_rate) if gpu_share else zero,
        "cpu_compute_s": _div(flops * (1 - gpu_share), cpu) if gpu_share < 1 else zero,
    }
    n, k, expert_params = facts.get("n_experts") or 0, facts.get("n_experts_active") or 0, facts.get("n_params_expert")
    if exp_host > 0 and n and k:
        # Experts that stay in system memory only see a few tokens each on a short prompt, so
        # they are still close to the one-token rate; the batched rate is reached gradually.
        per_expert = max(int(tokens), 1) * k / n
        reached = min(1.0, per_expert / GEMM_TOKENS_PER_EXPERT) ** 0.5
        cpu = tuple(v * reached if v is not None else None for v in (cpu or (None,) * 3)) or None
    if n and k and exp_host > 0 and expert_params:
        # Distinct experts a prompt of this length touches in each layer (uniform routing).
        touched = n * (1.0 - (1.0 - 1.0 / n) ** (max(int(tokens), 1) * k))
        terms["experts_touched_s"] = _div(touched * exp_host * MIB / n, ram)
    if shared_host:
        terms["weights_on_host_s"] = _div(shared_host * MIB, ram)
    out = _worst(*terms.values())
    return {"seconds": out, "terms": terms, "flops": flops, "gpu_share": round(gpu_share, 3),
            "provenance": "ANALYTICAL ESTIMATE(compute-bound model; coefficients are assumptions)"}
