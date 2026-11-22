# NEXUS Inference Studio (NIS)

Windows-native, LM Studio-style AI model browser and inference platform:
discover Hugging Face models → download verified quantized GGUFs → run on a
verified llama.cpp CUDA backend → measure real hardware/inference telemetry →
calibrated what-if estimates → bounded auto-tuning → OpenAI-compatible
localhost API.

**Design rule: a number is MEASURED, INTERPOLATED, EXTRAPOLATED, or NULL.
Unknown is rendered as unknown — never as zero.**

## Quick start (Windows 10/11 x64, NVIDIA GPU)

Prereqs (dev path): Python 3.12 (any recent 3.11+ works), and for GPU inference
an NVIDIA driver ≥ CUDA 13.5 UMD (e.g. 621.24+). No Python/Node needed for the
pinned backend — llama.cpp ships prebuilt.

```powershell
# 1. Clone / cd into the repo
cd D:\ENCOMM\NIS

# 2. One command: creates venv, installs pinned deps, downloads+hash-records
#    llama.cpp b12631 CUDA 13.5 x64, starts the control plane, opens the UI
packaging\windows\run-dev.cmd
```

UI: http://127.0.0.1:7331 — API: http://127.0.0.1:7331/v1

First run: click **Scan hardware** (Home) → **Discover Models** → download a
GGUF (e.g. `Qwen/Qwen3-0.6B-GGUF` Q8_0 ≈ 640 MB) → **Configuration Lab** →
Apply & Restart → **Chat & API**.

## Sample API invocation

```bash
curl http://127.0.0.1:7331/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}],"stream":true}'
```

## What-if estimator

`POST /api/estimate` recomputes fit + predicted throughput without loading the
model. Uncalibrated ⇒ nulls + warnings (spec example honored verbatim):

```bash
curl http://127.0.0.1:7331/api/estimate -H "Content-Type: application/json" -d '{
  "artifact_id": "<from /api/models/local>",
  "context_capacity_tokens": 32768,
  "planned_prompt_tokens": 12000,
  "planned_output_tokens": 512,
  "settings": {"kv_k":"q8_0","kv_v":"q8_0","expert_cache_mib":512,"cpu_miss_share":0.5}}'
```

## MoE on an 8 GiB card (verified on Inkling-2-Mini IQ4_NL)

The Configuration Lab exposes llama.cpp b12631's verified flags: `--cpu-moe`,
`--moe-cache-mib`, `--moe-cache-cpu-share`, `-ngl`, `-ctk/-ctv`, `-fa`.
Measured starting point on RTX 3070 + 3700X: `-ngl 14 --cpu-moe
--moe-cache-mib 512 --moe-cache-cpu-share 0.5 -fa on -ctk q8_0 -ctv q8_0`,
ctx 4096 ⇒ loads in ~28 s, decode ≈ 3.4 tok/s (this model's dense layers
dominate; run Auto Optimize to search placements on your machine).

## Layout

See `IMPLEMENTATION_STATUS.md` for the honest build state, measured benchmark
data on the RTX 3070, disabled features (fail-closed), and the spec
compliance map. Upstream pins + verified flags: `docs/compatibility.md`.

```
nis/
  apps/desktop/          # React UI (built dist served by control plane) + Tauri shell
  services/control/      # FastAPI control plane, SQLite state, runtime supervisor
  services/hub/          # HF catalog + resumable verified downloads
  services/hardware/     # NVML/psutil/CIM profiler + fingerprints
  services/backends/     # adapter contract + llama.cpp b12631 adapter
  services/models/       # GGUF metadata parser (own, dependency-free)
  services/telemetry/    # 500 ms collector, WS events, provenance
  services/performance/  # memory planner, calibrated predictor, benchmark runner
  services/optimizer/    # bounded trials, truthful Pareto retention, rollback
  backend_store/         # pinned llama.cpp builds + SHA256SUMS (versioned)
  tests/unit/            # 26 tests (parser, predictor, planner, adapter, safety)
  packaging/windows/     # dev launcher + packaging notes
```

## Tests

```powershell
.venv\Scripts\python -m pytest tests/unit -q
```
