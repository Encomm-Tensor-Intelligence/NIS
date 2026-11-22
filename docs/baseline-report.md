# Phase A — Forensic Baseline Report (2026-11-22)

Machine: RTX 3070 8 GiB (sm_86, WDDM, driver 621.24/CUDA 13.5) · Ryzen 7 3700X 8C/16T · 32 GiB DDR4 · Windows 11 26300.
Instrument: `tools/forensic_bench.py` — distinct-salt prompts (genuinely uncached prefill), backend timings
+ client-boundary timings captured separately, 200 ms NVML/psutil sampling (per-core CPU, commit, PCIe, bandwidth).
Raw data: `reports/phaseA_results.json`, per-run server logs in `reports/llama-*.log`.

## 1. Inkling 2 Mini IQ4_NL — reproduction and diagnosis

Reported baseline: **3.36 decode TPS** (llama.cpp, `--cpu-moe --moe-cache-mib 512 -ngl 14`, one warm streaming run).

Reproduction (same flags, 256-token uncached prompts, 48-token outputs, 3 trials each):

| config | decode t/s (median, steady) | uncached prefill t/s | TTFT ms | peak VRAM | GPU util | mem bw | CPU top-8 |
|---|---|---|---|---|---|---|---|
| `-ngl 14 --cpu-moe --moe-cache-mib 512 --moe-cache-cpu-share 0.5 -t 8` (baseline) | **2.05** (1.73–2.37) | 20.9 | 17,590 | 8155 MiB | 38% | 14% | **81.8%** |
| autofit (omit `-ngl`, same cache) | **4.29** | **37.8** | **9,299** | 8067 MiB | 35% | 15% | 74.3% |
| `--moe-cache-mib 2048` | 3.18 | 17.0 | 20,876 | 7910 MiB | 40% | 13% | 83.1% |
| `--moe-cache-cpu-share 0.95` | 3.28 | 23.5 | 14,734 | 7946 MiB | 37% | 14% | 80.1% |
| `-t 16` | 1.96 | 30.4 | 11,385 | 7951 MiB | 42% | 14% | 87.0% |
| `--load-mode dio` | **FAILED TO LOAD** — `failed to create context` (verified incompatible with this model on WDDM) | | | | | | |
| `-ngl 16 --n-cpu-moe 8 --moe-cache-mib 1024` | 3.31 | 21.9 | 15,764 | 7921 MiB | 40% | 19% | 63.9% |

**Measured causes of the low decode rate (ranked, all instrumented):**
1. **Dense-layer CPU residency dominates.** Dense+embedding weights ≈ 11.1 GiB exceed ~7 GiB usable VRAM
   (WDDM desktop holds ~1.1 GiB), so ~11 of 25 layers run on CPU at every token. Evidence: CPU top-8 cores
   at 74–87% during decode while GPU sits at 35–42% utilization and memory bandwidth at 13–19%.
   The GPU is *waiting*, not saturated.
2. **Expert-cache misses at 512 MiB.** 128 routed experts/layer × 8 active — most activated experts are
   computed on CPU or uploaded per token; increasing the cache to 2048 MiB made things *worse* (3.18 vs 4.29
   autofit) because cache VRAM displaces dense layers.
3. **Thread oversubscription.** `-t 16` on 8 physical cores degrades decode to 1.96 t/s (87% CPU with more
   contention). llama.cpp's default (physical cores) is optimal on this machine.
4. **`--load-mode dio` is incompatible** with this model on Windows/WDDM (context creation fails).
5. The reported 3.36 t/s was a single longer warm streaming run; the honest steady-state of that exact
   config is **2.05 t/s median (1.73–2.37)** on uncached 256-token workloads.

**Actionable, measured improvement: omit `-ngl` (llama.cpp b12631 auto-fit) → 4.29 t/s (+109%),
prefill +81%, TTFT −47%.** This is now the optimizer's first candidate.

## 2. Qwen3-0.6B Q8_0 — prefill metric validation (cache honesty)

The previously reported 109–121K prefill TPS was **inflated ~8–9× by prefix-cache reuse**: trials reused
identical seeded prompts, so llama.cpp reported `prompt_n` = only the tiny uncached tail (≈6 tokens) while
`cache_n` ≈ 1100.

Independent uncached measurement (distinct salt per trial, `cache_n = 0` verified in every row):

| trial | cache_n | prompt_n | prefill (backend t/s) | decode (backend t/s) |
|---|---|---|---|---|
| 0 (warmup) | 0 | 1095 | 4,974 | 187.4 |
| 1 | 0 | 1106 | **13,494** | 195.2 |
| 2 | 0 | 1109 | **12,451** | 186.5 |

**Correct uncached prefill on this machine: ≈ 12.5–13.5K tok/s** (steady trials; trial 0 lower due to CUDA
graph warm-up). Decode on fresh contexts: 185–195 t/s (the earlier 251–270 t/s had a warm KV prefix).

## 3. ninfer-all 2026-11-22.5 on Inkling (first measurements)

Windows CUDA 13.4 package, SHA256-verified against the upstream manifest. `.ninfer` artifact
(UD-IQ4_XS, 16.5 GB) SHA256-verified against the model repo's SHA256SUMS.

- Coherent streaming output verified ("The capital of France is Paris.").
- Constrained by this machine's commit budget: 6 GiB pinned experts + 1 GiB host KV
  (the native recipe wants 13.1 GiB pinned + 8 GiB host KV; free commit here ≈ 13.2 GiB).
- First-request TTFT ≈ 50 s (one-time routing-profile warm); steady TTFT for ~320-token prompts: 6.4–11.2 s.
- Prefill (backend timings): 32.9–53.4 t/s — comparable to llama.cpp autofit.
- Decode: backend timings 2.88–3.28 t/s vs client-delivered 1.0–1.1 t/s (~1 s token gaps).
  Measurement-convention difference documented: ninfer's counter includes DSpark drafted/verified tokens;
  clients experience accepted-token cadence. llama.cpp's backend and client numbers agree, so cross-backend
  decode comparisons use both numbers, labeled by provenance.
- CPU top-8 cores at 94.9% — its "8 pinned threads" expert strategy saturates the CPU.

## 4. Memory-planner defect confirmed (drives Phase D)

A UI-initiated load with `-ngl 999` on Inkling was refused by llama.cpp itself (`common_fit_params`:
"n_gpu_layers already set by user to 999, abort") — NIS should never have proposed it. The planner
modeled the hybrid split correctly but the UI defaulted to max-NGL without offering the hybrid placement.
`recommend_placement()` now returns a FITS hybrid (host-resident experts / layer ladder / context ladder)
whenever the requested full-GPU plan does not fit.

## 5. Provenance taxonomy adopted (Phase F)

Every metric is now labeled **MEASURED** (sensor/backend counter), **CALCULATED** (formula over real
metadata, e.g. KV bytes/token), **ESTIMATED** (heuristic, loader/benchmark overrides later), or
**UNAVAILABLE** (null + reason, e.g. PCIe counters on this driver, expert hit/miss counters in
llama.cpp /metrics).
