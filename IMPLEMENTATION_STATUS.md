# NEXUS Inference Studio — Implementation Status

> **Product direction (2026-11-22 contract):** universal model support, one-click Auto Optimize as the
> centerpiece, simple default UI (Find Models / My Models / Auto Optimize / Run-Chat / Dashboard with
> Advanced hidden), no gaming restrictions (user decides; heavy work only on explicit click; Stop kills
> only NIS-owned processes), calibrated estimates with MEASURED/ESTIMATED/CALCULATED/UNAVAILABLE taxonomy,
> Restore Best Settings + self-updating recommendation (>10% verified gain promotes a new profile, old is
> kept). GPU-heavy tests only when explicitly authorized for a session — none were run in the final
> session of this phase (CPU-only + static validation).

**Date:** 2026-11-22 · **Machine:** RTX 3070 8 GiB (Ampere sm_86, WDDM, driver 621.24, CUDA UMD 13.5),
Ryzen 7 3700X 8C/16T, 32 GiB DDR4, Windows 11 build 26300 · **All numbers below are measured on this machine.**

## What works (verified end-to-end, real hardware)

| Capability | Evidence |
|---|---|
| Pinned backend b12631 (llama.cpp CUDA 13.5 x64) | SHA256 recorded in `backend_store/llama.cpp/b12631/SHA256SUMS`; version probed from binary: `1.0.0-dev (build 12631, commit e300919cc)` |
| Hardware profiler | RTX 3070, Ampere sm_86, driver 621.24, CUDA 13.5, NVML 13.621.24, PCIe 4.0 x16, 220 W limit, free VRAM sampled live; CPU/RAM/commit/storage via psutil + CIM |
| GGUF metadata parser (own implementation) | qwen3: 28 blocks, GQA 16/8, 128 klen/vlen, 40960 ctx, 310 tensors; Inkling `inkling2_loop`: 128 experts/8 active, 1M ctx, SWA 1024, per-layer kv-head arrays |
| Model run: Qwen3-0.6B Q8_0 on GPU | Load ~8 s, coherent streaming SSE; measured: **decode 251–270 tok/s, prefill 109–121K tok/s, TTFT ~285–305 ms** (backend-timings provenance), quality checks pass |
| Model run: Inkling-2-Mini IQ4_NL (17.6 GiB MoE) on 8 GiB card | `--cpu-moe --moe-cache-mib 512 --moe-cache-cpu-share 0.5 -ngl 14 -fa on -ctk/-ctv q8_0`: loads (~28 s), VRAM 7.27 GiB, coherent streaming; measured: **decode 3.36 tok/s, TTFT 3.56 s** — honest number: CPU-resident dense layers dominate |
| Hugging Face discovery | Live HfApi search (inkling query returned 8 real repos), model detail with per-file sizes + LFS sha256, gated/private handled |
| Downloads | Resumable (Range), pause/resume/cancel; 17.63 GB Inkling IQ4_NL downloaded and **sha256-verified byte-perfect** (`cbdf3fa9…` matches HF LFS hash) |
| OpenAI-compatible API | `/v1/models`, `/v1/chat/completions`, `/v1/completions` with SSE pass-through, usage metadata; loopback-only binding |
| What-if estimator | `/api/estimate` recalculates on every setting change (<250 ms class); returns **null + warnings when uncalibrated**; measured/interpolated/extrapolated provenance labels; context-capacity and prompt-to-prefill are separate controls |
| Memory planner | KV from file's own metadata (GQA arrays, klen/vlen, SWA flag) — e.g. qwen3 KV = 114,688 B/token exact; 256K ctx correctly rejected `NEEDS_MORE_MEMORY` on 8 GiB |
| Benchmarks | Controlled prefill/decode trials, warmup, repeats, P10–P90, `cache_n` surfaced (prefix-cache honesty), crash/wrong-output ⇒ error, never a winner |
| Auto-optimizer | Real bounded trial run: candidate q8_0 KV measured **slower** (215.7 vs 270.6 tok/s) ⇒ verdict `baseline-retained-no-significant-win` (truthful; no fabricated win) |
| Live telemetry | NVML + psutil at 500 ms, WS `/api/events`, per-signal provenance/freshness; unavailable sensors are null+labeled |
| Desktop UI | 8 screens (Home/Discover/ModelDetails/ConfigLab/Telemetry/Optimize/Chat/Diagnostics), built bundle served by control plane at http://127.0.0.1:7331 |
| Tests | 26 unit tests pass (GGUF parse/robustness, predictor boundaries incl. extrapolation domain rules, memory plan math incl. KV quant ratios + infeasibility, adapter fail-closed flag verification, argv purity) |

## Honest limitations / disabled features (fail-closed)

- **ninfer-all adapter: NOT implemented as runnable** — upstream has Windows packages but no default-branch release assets at build time; per spec B1, nothing is claimed until a real Windows build is downloaded, probed and validated. Backend store has no ninfer directory.
- **Vision / multimodal: UNVERIFIED.** Inkling ships mmproj files; llama-server accepts `--mmproj`, but no end-to-end image test has run. UI/API never claim vision.
- **Tool/function calling: UNVERIFIED** (no end-to-end test). Forwarding only happens for demonstrated capabilities.
- **Project Maya: not started** (optional milestone; requires demonstrated Windows model path).
- **Packaging: PyInstaller one-file `nis-control.exe` not yet produced** — dev path (venv python) is the verified runtime. **Tauri 2 desktop shell COMPILES** (`apps/desktop/src-tauri/target/debug/nis-desktop.exe`, ~12 min first build): spawns the control plane if absent, waits for /api/health, opens a native window at http://127.0.0.1:7331. NSIS bundling (release installer) is configured but not produced in this session.
- **MoE expert-cache telemetry**: llama.cpp b12631 does not export per-layer expert hit/miss counters via `/metrics`; UI shows *unavailable* rather than inferring from GPU utilization (per spec A4).
- **Credentials**: HF token support works via env/hub default locations; Windows Credential Manager/DPAPI storage is stubbed for a follow-up milestone (no plaintext storage added by NIS itself).
- **CPU instruction-set detection**: conservative (CIM/coreinfo-based), may under-report on some boards; marked low-confidence in the scan.
- **Estimator peak-VRAM/RAM predictions**: currently null until the first benchmark records process peaks; the memory *plan* (tensor-metadata-based) is the live surface. Labeled accordingly.

## Measured findings worth knowing (RTX 3070 + 3700X)

1. **KV q8_0 was SLOWER than f16 on the dense 0.6B model at 4K ctx** (215.7 vs 270.6 tok/s decode): dequant overhead beats bandwidth savings at small context. The optimizer found and reported this — do not assume "quantized KV is faster."
2. **Inkling on 8 GiB is usable but slow in the tested split** (3.36 tok/s decode): non-expert weights alone ≈ 11.1 GiB ⇒ ≥ ~10 layers must stay on CPU regardless of expert placement. Prefill on CPU ran at ~2.6 tok/s. The expert hot-cache demonstrably allocated (VRAM accounting shows it); a full optimizer sweep over `n-cpu-moe`/`moe-cache-mib`/`cpu-share` is the right next step, not a bigger cache guess.
3. llama.cpp b12631 has an **auto-fit mode**: omitting `-ngl` lets it fit layers to free VRAM (`common_fit_params`); NIS still defaults to explicit control so plans stay explainable.
4. WDDM shared-memory: the fit-checker reserves ~1 GiB by default (configurable) and never plans into shared memory — observed desktop holdback on this machine is ~1.0–1.2 GiB.

## Spec compliance map

- A1 first-run → hardware scan + backend pinning ✓ (installer = Phase 7 partial)
- A2 browser/downloads → ✓ (gated/private handling implemented via hub errors)
- A3 inference/chat/API → ✓; NInfer adapter disabled (B1 fail-closed) ✓
- A4 MoE orchestration → llama.cpp native knobs wired + validated on Inkling ✓; instrumentation only when exported ✓
- A5 telemetry → ✓ (expert counters correctly *unavailable*)
- A6 what-if → ✓ with provenance/null discipline; Preview vs Applied enforced in UI+API
- A7 optimizer → ✓ bounded trials, quant preservation, truthful retention, profile save/apply
- A8 screens → 8/8 built
- C safety → loopback binding, no shell interpolation, hash-pinned executables, managed-file-only deletion, imported files read-only, crash ⇒ benchmark rejection
- D gates → Phase 0 ✓ 1 ✓ 2 ✓ 3 ✓ 4 ✓ 5 ✓ 6 (llama.cpp side) ✓ · Phase 7 partial (packaging)

## Known failures encountered and fixed during the build (kept as evidence)

- NVML 13.x renamed APIs (`nvmlSystemGetNVMLVersion`, no per-device driver getter) — fixed to system-level probe.
- huggingface_hub 0.28.1 removed `ModelFilter`/`HfApi.hf_hub_url` — replaced with stable resolve-URL scheme.
- 17.6 GB download "incomplete transfer" was caused by a caller-rounded `expected_size` overriding the server content-length — fixed precedence (server authoritative) and verified sha256 instead.
- 4K-prompt workload correctly exceeded 4096 ctx on the first calibration run and was reported as an error, not silently truncated — workload builder now undershoots (~1.45 tok/word).
