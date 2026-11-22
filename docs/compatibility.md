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

### ninfer-all — SECONDARY BACKEND (evaluation required before enablement)
- Repo exists (fork of Don-Chad/ninfer-3090), Apache-2.0, Windows portable packages with CUDA 12.9/13.4 backends.
- Supports Inkling 2 Mini, exposes OpenAI/Anthropic/llama.cpp-compatible APIs.
- **No release assets were listed in the default page snapshot** — adapter stays DISABLED until a real Windows build is downloaded, probed (`ninfer-serve --version/--help`) and validated end-to-end. Fail-closed per spec B1.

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
