# NIS inference research report

The follow-up audit verified the corrected tensor totals independently and traced the 14-layer request through Inkling’s expanded 48-slot loader. The benchmark plan, observer build and current validation status are in the [MoE milestone](INKLING_MOE_MILESTONE.md).

**Decision.** Re-establish the Inkling baseline with byte-correct placement and matched prompts before choosing a kernel or cache rewrite. The prior dense-weight diagnosis relied on a parser that counted the fused gate/up expert matrices as ordinary weights. The published 4.29 decode tokens/s auto-fit observation has one post-warm-up sample, and its loader log records an aborted fit pass. These two facts change which experiment deserves GPU time.

## Verified source-code findings

At entry, HEAD was `cb89420`. The checkout contained Tauri/React, FastAPI, local OpenAI-compatible routes, Hugging Face catalog/download paths, folder registration, native GGUF loading by path, benchmark/search/profile code, NInfer preparation, telemetry and an NSIS installer artifact. Maya has a catalog record and no runtime adapter. The packaged executable is an earlier build. An installed file or an adapter whose help probe succeeds establishes neither correctness nor performance for a given model. The audit gives source symbols, severity, disposition and outstanding release issues for all 16 requested areas. [Architecture audit](ARCHITECTURE_AUDIT.md)

The reviewed b12631 backend already includes CPU/GPU miss sharing, a frequency-and-recency cache and a trace-replay tuner. The research prototype therefore tests a narrower question about effective byte cost and concurrent service time. [Pinned llama.cpp cache](https://github.com/ggml-org/llama.cpp/blob/e300919cc/docs/moe-cache.md) · [Prior art and opportunity register](PRIOR_ART_AND_OPPORTUNITIES.md)

## Implemented and checked

| Original failure or limitation | Source changes and expected benefit | Verification and rollback unit |
|---|---|---|
| GGUF parser missing in source distribution and incorrect weight classes | `.gitignore`, `services/models/{__init__,gguf}.py`, `services/performance/memory_plan.py`, `services/control/main.py:estimate`. Use sorted tensor offsets, include fused expert matrices, bound layer shares and account for host/discrete budgets. | Synthetic offset/unknown-quant fixture, real headers and insufficient-host-RAM case. Roll back planner behavior as a unit while retaining the source package needed by a clean checkout. |
| Prompt cache, token caps, TTFT and output sanity could exaggerate results | `services/performance/benchmarks.py` records usage, processed tokens, cache count, timing sources, raw warm-ups/repeats and clock windows. The seeded handoff summary requires a visible code. A separate arithmetic fixture and reference-output checks gate promotion. Concurrent bursts keep per-client evidence. | Mocked SSE including zero/missing processed tokens, one-packet stream, hidden reasoning and independent concurrent responses. Revert the runner, tuner and protocol identity together. Preserve future evidence under its original protocol. |
| The verification phase could promote a failure or score interactive work using unrelated phase rates | `services/optimizer/tuner.py` screens compatible artifact-format configs, adds an explicit zero-layer candidate, verifies the reference and qualifying challengers, and scores response latency by default. Advanced objectives cover decode, uncached prefill, TTFT, tested fill and concurrent burst throughput. | Fake runtime exercises both a failed verification and a faster valid challenger. Run the same integration tests on rollback. No GPU timing improvement was measured. |
| GET polling wrote profiles and could clear an existing recommendation | `services/control/{main,db}.py`, `services/performance/{evidence,predictor}.py`. Persist on job completion, publish recommendation and calibration atomically, reuse verified evidence in a matching environment, and match prediction inputs. Save prior configs as candidates on recalibration. | Isolated SQLite job/status/reuse/apply regression. Change the identity and observe stale-profile rejection. Roll back readers and writers together. Existing profile rows require no destructive migration. |
| Global adapter switching and stale telemetry mixed results | `services/control/runtime.py`, `services/backends/{llamacpp,ninfer}.py`, `services/performance/competition.py`, `services/hardware/profiler.py`, `services/telemetry/collector.py`. Switch adapters under lifecycle lock, check requested knobs, pass slot count, scope observations to run timestamps, use backend RSS and OS commit. Backend log names are unique. | Help/argv tests, local OS query, sampled-window fixture and fake restore. Verify real child lifecycle in the GPU session. Roll back supervisor and callers as a group. |
| UI lost the selected artifact or did not benchmark the displayed manual knobs | `apps/desktop/ui/src/App.tsx` and `screens/{MyModels,AutoOptimize,ConfigLab}.tsx`. Carry the selected model, map prepared artifacts in competition, expose advanced objectives through disclosure, restore auto-fit and send actual settings. Show reference/winner latency and measured fill. | TypeScript check and production Vite compilation. Interactive WebView and installer acceptance are pending. Roll back these UI changes with their API contract. |
| Artifact handling could overwrite user files or run an incompletely verified binary | `services/hub/downloads.py`, `services/control/main.py:start_download`, `services/backends/{ninfer_convert,registry}.py`. Verify existing files, publish without replacement, stage source extraction privately, tie conversion reuse to source digest and inspected output, require every release part's hash. | Temporary-file collision, absent part digest and conversion provenance fixtures. No real download, checkout installation or conversion. Roll back per subsystem only after preserving the collision protections. |
| No isolated way to test placement hypotheses with the corrected footprint | `tools/research/placement.py` exposes stored bytes, loop visits and a measured-cost CPU/DMA split calculation. `tools/research/benchmark.py` creates new JSONL evidence and a separate backend child. | Real header-only footprint, synthetic contention decisions and CLI parsing. These modules can be excluded independently of the production runtime. |

All changes are in the working tree. To roll back a source group, review its diff against the entry revision and reverse just that change in version control. Keep model files, SQLite data, older benchmark evidence and user-selected folders outside rollback operations. The historical reports remain accessible with their original observations.

## Measurements obtained in this session

- The original 66 tests passed. The updated CPU/static suite passed **79 tests** with the local fixtures. A source-only copy using the same Python environment passed **64**, with **15** asset-dependent skips. The full fixture set reads GGUF headers and probes backend help/version. No inference was required. The suite reports event-loop/lifespan deprecation warnings.
- TypeScript checking and the Vite production build succeeded. Python compile checking, the research CLI help path and Git whitespace checks succeeded. The UI bundle was built into a fresh temporary directory.
- The Inkling GGUF has **15,797,846,016 bytes** of routed experts and **1,818,117,120 bytes** in other tensor spans. These are stored sizes, including alignment. Device allocations and per-token DRAM traffic require runtime measurement.
- The host reported an RTX 3070 with 8192 MiB, driver 621.24, Gen3 ×16, a Ryzen 7 3700X with 8 physical cores and 16 threads, and 16 GiB installed in each of channels A and B at DDR4-3200. A small one-thread host copy benchmark measured 11.60 GB/s median payload. The hardware report includes timings, units and scope. [Hardware performance model](HARDWARE_PERFORMANCE_MODEL.md)

## Historical observations

In `reports/phaseA_results.json`, the 14-layer configuration delivered 2.37 and 1.73 client decode tokens/s after warm-up. The omitted-layer run delivered 4.29 in its one post-warm-up sample, on a 336-token prompt with 48 reported output tokens. The earlier 3.36 is a separately reported observation. The old harness used raw completion. The current product uses chat with answer checks. These observations cannot establish a production speedup or a bottleneck. In particular, a consumer GPU at moderate average utilization can still spend its critical path on serialized transfers, synchronization or short GPU kernels.

## Predicted performance

The metadata-derived logical expert demand is about 1.847 GB per decode token under the documented loop interpretation and equal-sized routed experts within each layer. If all of those bytes crossed this PCIe link once, transfer alone would require at least 117 ms. If the CPU instead streamed all of them from DRAM once, the dual-channel theoretical bound is about 36 ms. Cache, activation transfers, dequantization, attention and synchronization determine where a real run lies. No new end-to-end TPS or speedup can be inferred from either bound.

## Ranked implementation backlog

| Priority | Next work | Evidence needed to move forward |
|---|---|---|
| 1 | Reproduce actual model placement, client timing and correctness across repeat loads | Matched prompt IDs, output checks, actual slot count, load logs and raw trials. Establish confidence intervals before promotion. |
| 2 | Instrument the existing MoE path | Per-layer hit/miss bytes, CPU time, upload time, pins, effective device budget, overlap and sync on the same timeline. |
| 3 | Calibrate CPU/DMA contention and the marginal value of each MiB of cache versus shared weights | Held-out prediction error and a statistically resolved end-to-end win over the official tuner. |
| 4 | Validate long-context KV allocation and context-sensitive profiles | True filled-length retrieval, allocation accounting, first-token tail and precision quality at each supported context. |
| 5 | Qualify exact draft methods and optional disk residency as distinct regimes | Acceptance and target distributions for drafting, cold/warm read service and interactive p95 for disk. |
| 6 | Product release and platform qualification | Clean-machine install/run, sidecar identity, dependency notices, authenticated server mode, per-device/NUMA topology and hardware-specific smoke tests. |
| 7 | Change kernels or execution graphs only where a trace identifies recoverable time | Kernel or launch share on the critical path sufficient to clear the research acceptance margin. |

## Research hypotheses and unresolved blockers

Seven hypotheses have explicit mechanisms, prior art, resource models, controls, acceptance and abandonment criteria. The first two have isolated offline implementations. There is no measured evidence here that a new eviction policy, speculative mode or CUDA kernel improves inference. [Ranked hypotheses and prototypes](NEXT_GENERATION_INFERENCE_HYPOTHESES.md)

A fresh GPU baseline, transfer and allocation microbenchmarks, backend-specific logits, trace counters, context boundary tests and public-release smoke tests remain outstanding. The reference machine did not expose nvcc, cl or nsys on the inspected PATH. Installed binaries suffice for the first comparison. Native instrumentation and Maya require separate toolchain qualification. The next user-authorized session starts with the small dense harness check, then compares two matched Inkling placements. The manual spec and commands use a fresh run directory and record all unsuccessful trials. [Benchmark methodology and GPU session runbook](BENCHMARK_METHODOLOGY.md)

## Real-engine session, 2026-11-24 to 2026-11-25

The user asked for the real engines on the real model files. Everything below was measured on
the reference machine through the product's own control plane. Each figure says where it came from.

| What | Conditions | Result | Source |
|---|---|---|---|
| Qwen3-0.6B Q8_0, Auto Optimize | llama.cpp b12631, 4096 context, 5 placements | 249.6 decode tok/s, 15,333 prefill tok/s, 87 ms first token; automatic placement kept (no alternative was significantly faster) | MEASURED, 3 repeats each, correctness passed |
| Qwen3-0.6B, cache size | 2048 context, f16 K/V | 224.00 MiB = 114,688 B/token | MEASURED (engine load report); equals the planner's formula |
| Inkling IQ4_NL, placement | 14 layers on GPU, experts in RAM | weights 469.33 MiB on the card, 16,330.56 MiB in RAM; 14/49 layers on GPU | MEASURED (engine load report); planner said 469 and 16,331 |
| Inkling IQ4_NL, cache | 4096 context, q8_0 K/V | 195.5 MiB in two caches (57.4 on the card, 138.1 in RAM) | MEASURED; planner said 153 (28% under) |
| Inkling IQ4_NL, working memory | same | 7,607.91 MiB compute buffer **on the card**, with the expert cache at 508 MiB and again with it off | MEASURED; planner heuristic said 420 |
| Inkling IQ4_NL, speed | same, 29-token prompt | 0.9–1.5 decode tok/s, 1 prefill tok/s (load 131 s); with the cache off 0.56 tok/s (load 203 s) | MEASURED (engine timings) |
| Inkling .ninfer IQ4_XS | NInfer 2026-11-22.5, host experts 6144 MiB, host cache 1024 MiB | load 111 s; 1.95 GiB weights on the card, 1,338 MiB workspace, 143.5 MiB card memory free at ready; correct answer "43" | MEASURED; matches the archived startup logs |
| Inkling .ninfer, speed | same, 29-token prompt | 37 tokens at 1.23 tok/s with the draft method active | MEASURED (engine timings), one request |

**What this changes.**

- The planner's weight placement for the looped Inkling model is exact against the engine. Its
  cache figure is 28% low for this model, and its working-memory heuristic misses a 7.6 GiB
  card reservation in the experts-in-RAM mode. That reservation, plus about 16.3 GiB of host
  weights against roughly 16 GiB free, is the measured reason Inkling is slow here. The open
  question is why the engine reserves host-expert-sized memory on the card; that needs the
  instrumented build and a device trace, not another placement guess.
- Thinking models must be handled explicitly in any benchmark: Qwen3 spent 400 tokens on hidden
  reasoning for "17 + 26" and never answered. With `chat_template_kwargs.enable_thinking=false`
  it answered in 24 tokens. Whether Inkling's template honours the switch was not tested.
- By static reading and the engine's own help: windowed layers get a window-sized cache by default
  (`--swa-full` is off). Hypothesis 4's "runtime allocation unresolved" is therefore answered for
  the default path: the saving is real, and the planner should model the two-cache split exactly.
- Hypotheses 1–7 remain without a controlled measurement. The 0.6–1.5 tok/s figures above are
  single configurations, not a comparison between placements, and establish no ranking.

**Corrections to earlier text in this folder.** The Inkling observations above were taken with
about 16 GiB of RAM free of 32 GiB installed (other programs held the rest). They supersede the
provisional 2.37 / 1.73 / 4.29 tok/s figures as the current reference for this machine, under the
settings stated; they do not reproduce the old raw-completion protocol.
