# NIS Compatibility — verified on day of implementation (2026-11-22)

## Upstream state (verified live)

### llama.cpp — PRIMARY BACKEND (pinned)
- Build: **b12631**, commit `e300919cc`, `version: 1.0.0-dev (build 12631)`
- Binary: `llama-b12631-bin-win-cuda-13.5-x64.zip` + `cudart-llama-bin-win-cuda-13.5-x64.zip`
- SHA256 (see `backend_store/llama.cpp/b12631/SHA256SUMS`):
  - `3880f2092689cb0085f85b1ac569caad693aabd825556ab953f238673e6e71c0` (llama bin)
  - `c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba` (cudart)
- Built with Clang 22.1.8 for Windows x86_64. CUDA 13.5 UMD matches installed driver 621.24.
- **Flags verified from `llama-server --help` of THIS build** (not from docs):
  - `-cmoe, --cpu-moe` — keep all MoE weights on CPU
  - `-ncmoe, --n-cpu-moe N` — first N layers' MoE weights on CPU
  - `--moe-cache-mib N` — GPU hot cache (MiB) for CPU-resident experts (default 0 = disabled)
  - `--moe-cache-cpu-share F` — fraction of cache misses computed on CPU (default 0)
  - `-fa, --flash-attn [on|off|auto]` (default auto)
  - `-ngl, --gpu-layers N` (also env LLAMA_ARG_N_GPU_LAYERS)
  - `-ctk/--cache-type-k TYPE`, `-ctv/--cache-type-v TYPE`
  - `-lm, --load-mode auto|mlock|mmap+mlock|dio...` (help text enumerated)
  - `-cram, --cache-ram N` (server-side KV host cache, default 8192 MiB)
  - `-c/--ctx-size`, `-t/--threads`, `-b/--batch`, `-ub/--ubatch`, `-np/--parallel`
  - Speculative: `--spec-draft-*`, `-cmoed/--cpu-moe-draft`, `--spec-draft-ngl`
- `llama-bench.exe` also ships in the same package (usable for calibration evidence).

### ninfer-all — SECONDARY BACKEND (installed + probed 2026-11-22, Phase 8)
- Release **2026-11-22.5** (commit `719119a271ed`), Windows x64 CUDA 13.4 sm75-89 package, 2-part 7z.
- SHA256 verified against upstream `SHA256SUMS` manifest before extraction; extraction via standalone 7zr 26.04.
- `ninfer-serve --version` → `2026-11-22.5+719119a`; 18 flags verified from live `--help`.
- **Artifact format: `.ninfer` v3 ONLY** — GGUF is never executed directly (explicit conversion recipes only).
  Inkling artifact: `WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3` (16,494,910,976 bytes), sha256
  `a4a1bbfb…` verified through the NIS download manager.
- Positional contract: `ninfer-serve <model.ninfer> [options]` — artifact FIRST (adapter fixed after
  observed "unknown argument" rejection).
- Verified live launch on RTX 3070: `--expert-residency host --expert-host-mib 6144 --host-kv-mib 1024
  --max-context 4096` → serving, coherent output, KV mxfp8 (artifact-specified).
- Measured constraints: `--expert-cache-mib 1024` FAILS on 8 GiB after 9.78 GiB device weights (precise
  backend diagnostic: "cache needs 1069885440 device bytes, but only 468189184 remain") → use `auto`.
  Default host KV 8192 MiB + full 13.1 GiB pinning = host OOM (`bad allocation`) on this machine's
  ~13.2 GiB free commit → commit-safe budgets required.
- Measurement convention: backend decode counters include DSpark drafted/verified tokens; client-delivered
  cadence is lower (~1 s/token observed). Both reported with provenance.

### Project Maya — integration path investigated (contract: "missing binary ≠ impossible")
- v1.1.74 ships zero binary assets (verified via GitHub API `assets: []`).
- **Source build IS documented and concrete** (docs/WINDOWS.md, fetched 2026-11-22):
  CUDA Toolkit 12.8+ (CUDA 13 works on RTX 20+), VS2022 Build Tools (MSVC v143 + Win11 SDK),
  64-bit Python 3.10+, then `START-MAYA.bat --check` (validates prerequisites WITHOUT building),
  then `--setup` (builds engine into its own .venv; CMake+Ninja auto-installed). Not WSL2.
- **This machine**: no CUDA toolkit, no MSVC (`nvcc`/`cl.exe` probed absent) — a multi-GB toolchain
  install is required before `--check`/build can run. NIS does not install system toolchains silently.
- **Integration verdict**: POSSIBLE with toolchain install + successful `--check` + build; the
  MayaAdapter slot accepts a built engine path. Until then NIS reports "BLOCKED with documented path",
  never "impossible" and never "supported".


### Inkling 2 Mini (Phase 6 target model)
- Real HF blog post exists (Thinking Machines Lab). MoE looped transformer: ~26B total / ~3B active,
  24 physical layers with 12 middle layers ×3 loop, 128 experts/layer, 8 active, hidden 2304,
  1M context claim (SGLang examples use 131,072). GGUF: `IQ4_NL`, `Q8_0` from `ggml-org`.
- llama.cpp day-zero support claimed. Must validate the actual GGUF arch metadata against build b12631
  before any "SUPPORTED" claim. IQ4_NL total ≈ 26B × 4bit ≈ ~14.5 GB > 8 GiB VRAM ⇒ MoE split
  (CPU-resident experts + `--moe-cache-mib`) is mandatory on the RTX 3070 target.

### Project Maya — OPTIONAL (deferred)
- Adapter deferred until its Windows model path is demonstrated. Not downloaded.

## Target machine (probed, not assumed)
- Windows 11 Home build 26300 (25H2-era), HP OMEN 25L GT12
- NVIDIA GeForce RTX 3070 8 GiB (Ampere sm_86), WDDM, driver 621.24, CUDA UMD 13.5
- AMD Ryzen Zen2 8C/16T (~3.6 GHz), 32 GiB DDR4, commit limit ~40 GiB
- Storage: D: has ~166 GiB free at build start
- Note: desktop compositor + browsers typically hold ~1 GB VRAM at idle on this machine.

## Capability matrix (backend × model — maintained by code, this table is the seed)
| Capability | llama.cpp b12631 CUDA 13.5 | ninfer-all |
|---|---|---|
| GGUF dense models | VERIFIED LOCALLY (pending gate test) | UNTESTED |
| GGUF MoE models (Inkling-style) | SUPPORTED BY BUILD, NOT TESTED LOCALLY | SUPPORTED BY BACKEND per README |
| CUDA on sm_86 | VERIFIED (binary targets cu13.5; runtime test pending) | UNTESTED (cu12.9/13.4 backends) |
| Vision / mmproj | flag `--mmproj` exists in help — UNTESTED LOCALLY | unknown |
| Tools / function calling | UNTESTED LOCALLY | unknown |
| MoE expert cache knobs | VERIFIED flags exist (runtime behavior test pending) | claims `--expert-residency`, unverified |
| KV dtype k/v | VERIFIED flags exist | unknown |

## Windows packaging decisions
- Dev path: control plane runs from `.venv` (Python 3.12); UI served by FastAPI at 127.0.0.1:7331.
- Desktop shell: Tauri 2 window that spawns the control plane; WebView2 renders the UI.
- End-user packaging: PyInstaller one-file `nis-control.exe` (pinned, hash-recorded) + Tauri NSIS installer.
- Backend store: `backend_store/<backend>/<build>/` with SHA256SUMS; upgrades = new versioned dir + re-pin.
- Minimum OS: Windows 10 1909+ x64; NVIDIA driver ≥ CUDA 13.5 UMD for the pinned CUDA build (621.24+);
  Vulkan/CPU builds are the fallback path for older drivers.

## Addendum, 2026-11-25 (verified against the installed binaries on the real models)

- **Load report verbosity.** b12631 prints its load report (layers offloaded, every buffer size,
  cache size) only at `-lv 4`. The default is 3 (no report); 5 and above floods the log and repeats
  the report with zero sizes for a sizing pass. NIS launches the engine with `-lv 4` unless the
  user's own extra arguments set a verbosity. Report lines in this build use the buffer names
  `CPU_Mapped`, `CUDA0`, `CPU`, `CUDA_Host` and the prefixes `load_tensors`, `llama_kv_cache`,
  `sched_reserve`, `init_rotation`, `llama_memory_recurrent`.
- **Request statistics.** Per request the engine logs `slot print_timing` lines with
  `prompt eval time`, `eval time` and `total time`. A record is complete only once `total time`
  has appeared; NIS reports a request only then.
- **`--swa-full`** (use full-size SWA cache) is **off by default** in this build: windowed
  attention layers get a window-sized cache. Inkling at 4096 context, q8_0 K/V, 14 layers on GPU:
  two caches totalling 195.5 MiB (57.4 MiB on the card, 138.1 MiB in RAM).
- **Thinking models.** The server accepts `chat_template_kwargs` on chat requests. With
  `{"enable_thinking": false}` Qwen3-0.6B answers visibly ("17 + 26 = 43"); without it the same
  question used 400 tokens of hidden reasoning without a visible answer.
- **Experts-in-RAM mode reserves card memory.** With `--cpu-moe` and `-ngl 14`, the engine reported
  a `CUDA0 compute buffer` of 7,607.91 MiB on the 8 GB card, both with a 508 MiB expert cache and
  with the cache disabled. NIS shows this figure as actual working memory after a load; its own
  estimate for this mode (420 MiB) is known to be far too low.
- **NInfer 2026-11-22.5** ran the local Inkling IQ4_XS artifact with host experts 6144 MiB and host
  cache 1024 MiB: weights 1.95 GiB on the card, workspace 1,338 MiB, 143.5 MiB card memory free at
  ready, 37 tokens generated at 1.23 tok/s with the draft method active, correct answer to the check
  question. These settings go under `extra` in `POST /api/runtime/start`
  (`expert_host_mib`, `host_kv_mib`), not at the top level.
