# MoE optimization in NIS

How NIS plans, searches and verifies Mixture-of-Experts execution, and where the
ideas it borrows come from.

## What NIS does

1. **Reads the model's own metadata** (`services/performance/moe_plan.py:moe_facts`):
   routed-expert layers, experts per routing step, shared experts, expert/shared
   byte split per physical block, loop structure, KV geometry. Missing metadata
   stays missing — nothing is guessed.
2. **Plans eight memory budgets** for every placement (`moe_budgets`): shared GPU
   weights, host-resident experts, GPU-resident experts, the dynamic expert cache,
   expert transfer buffers, KV cache, compute buffers, runtime overhead + reserve.
3. **Enumerates only expressible strategies** (`moe_strategies`, A–F):

   | Code | Strategy | Requires (verified flag) |
   |------|----------|--------------------------|
   | A | GPU-resident experts | always |
   | B | CPU-resident experts, no GPU cache | `--cpu-moe` |
   | D | GPU expert cache + miss scheduling | `--moe-cache-mib` (+ `--moe-cache-cpu-share`) |
   | E | Adaptive hybrid — a *procedure*, not a config | `--moe-cache-mib` |
   | F_forward | Loop-aware: repeated experts in RAM (EXPERIMENTAL) | `--override-tensor` (`-ot`) |
   | F_reverse | Loop-aware: repeated experts on GPU, outer in RAM (EXPERIMENTAL) | `--override-tensor` (`-ot`) |

   **No duplicate strategies.** The engine's cache default is "0, disabled" (its own
   `--help`), so a former "cache off" entry generated the identical command as B and
   was removed; streaming misses to the GPU exists only as D with `moe_cache_cpu_share
   0.0` — a genuinely different command. E emits no configuration (it *is* the tuner's
   calibrated search). The tuner additionally deduplicates candidates by
   `engine_command_key` — what the engine would actually receive — so equivalent
   configurations under different names are never measured twice. `--cpu-moe` vs
   `--n-cpu-moe all` is likewise never both generated.

   **Loop placement, both directions (follow-up Task 1).** llama.cpp's `--n-cpu-moe N`
   keeps the experts of the *first N layers* on the CPU — for a looped model that is
   not the repeated region. The exact placements are tensor overrides generated from
   the file's own loop metadata and its real expert tensor names
   (`loop_expert_override`): `forward` moves the revisited blocks' experts to RAM;
   `reverse` moves the once-run outer blocks' experts to RAM so the GPU holds the
   repeated (highest-reuse) experts. Neither is assumed faster; the memory planner
   screens each, and on an 8 GB card **both are excluded from automatic benchmarking**
   (see the budget note below). Promotion of either requires: successful load, the
   placement gate (the engine's load report must show the requested residency and the
   full requested context were granted), correct output, and repeated verified wins —
   a planner prediction alone can never promote an experimental placement.

   **Real-metadata status (Task 4).** The archived header audit of the actual
   `Inkling-2-Mini-IQ4_NL.gguf` (`docs/research/inkling-header-audit.json`, header
   SHA-256 pinned) documents: architecture `inkling2_loop`, 128 experts with 8 active,
   `ffn_down_exps` + `ffn_gate_up_exps` tensors on **all 24 blocks**, routed payload
   15.08 GiB, non-expert 1.73 GiB. Tensor-NAME facts are therefore documented — but
   **the tensor override is NOT runtime-verified**: the real file was not present on
   this machine during the work, and regex tests against a synthetic fixture prove
   nothing about the engine's loader. The pinned b12631 build documents `-ot`, but
   whether its looped graph accepts split expert residency is proven only by the
   one-load diagnostic below.

   **8 GB budget note — corrected (RTX 3070, documented numbers).** The historical
   "~7.6 GiB makes every GPU-bearing Inkling placement impossible on 8 GB" conclusion
   was an observation of the **b12631 scheduler defect, not a hardware limit**. Upstream
   issue #32910 traced the dominant term to `ggml_backend_sched_split_graph`: device
   copies of host-resident weights live for the whole graph, so a looped graph's
   repeated passes coexist all their copies (~7.0 GiB for 12 blocks × ~587 MiB; the
   local measured total was 7,607.91 MiB at 4K/ub 512). No fix is merged upstream (no
   PR as of 2026-11-28, b12823 included). The planner now models it as
   **execution-path-specific**:

   - default path (op-offload on, ub ≥ 29): the measured floor is charged — placements
     that page or fail say so honestly;
   - `-ub 28` (documented cliff, discussion #33148): compute ≈ 56 MiB — expert-host
     placements of the real model fit an 8 GB card with ~2 GiB headroom, at a large
     prompt-processing cost that NIS states and measures;
   - `--no-op-offload`: copies avoided, size unmeasured, prefill penalty documented
     (44 vs 300 tok/s upstream at -ub 2048);
   - a future merged fix (build-gated): the term vanishes for builds that contain it.

   The loop-aware `-ot` placements (both directions) still need ~5.6–7.5 GiB of expert
   weights in VRAM on top of shared+KV, so they remain excluded on 8 GB — but on the
   workaround paths the ordinary expert-host and hybrid placements are now feasible,
   measurable, and searched by Auto Optimize (ub 28 and --no-op-offload candidates are
   generated with their costs named; nothing is promoted on memory savings alone).

   A strategy the installed build cannot express is never generated; a strategy
   the memory planner rejects is reported with the rejection reason.
4. **Screens the expert-cache ladder by real memory budgets** (`cache_ladder`): a
   cache size that would push the KV or compute buffers into shared GPU memory is
   not benchmarked at all.
5. **Searches, then verifies** (`services/optimizer/tuner.py`): screening trials,
   refinement on the full workload, and repeated verification of the best
   challengers against the incumbent with a correctness gate and a noise gate.
   The expert cache, CPU share, GPU layers, microbatch, load mode, KV precision
   and the user's context length are all search dimensions.
6. **Calibrates instead of brute-forcing** (`measured_cache_points` +
   `calibrated_cache_candidates`): real measurements of this model on this
   computer at a few (cache size, CPU share) points are interpolated to rank the
   untested combinations; only the most promising ones get a real run. Every
   calibrated candidate is labeled ESTIMATED until it wins a benchmark.

## Upstream attribution

The flag semantics and the calibrate-then-model approach follow the upstream
llama.cpp documentation and script:

- llama.cpp `docs/moe-cache.md` (`--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib`,
  `--moe-cache-cpu-share`; expert residency prerequisites; pinned host experts
  uploading at link speed).
- llama.cpp `scripts/moe-cache-tune.py`: a small number of bounded real trials,
  fitted upload/CPU costs, replay/modeling of other cache sizes and shares, and
  testing the most promising candidates against actual inference.

NIS re-implements the approach against its own measurement pipeline
(`AutoTuner`, telemetry, planner). **No upstream code is copied or linked**; this
project depends on nothing from llama.cpp beyond the engine binary the user
installs, whose own license governs it. Both upstream files are part of the
llama.cpp repository (MIT license, copyright The ggml authors).

## Capability probing, not assumption

NIS never assumes the pinned build supports an upstream capability. Every MoE
flag is reported by the adapter's `--help` probe (`LlamaCppAdapter.moe_capabilities`,
exposed at `GET /api/backends`), and tuning dimensions exist only for flags the
probe verified. A newer llama.cpp that adds MoE knobs is adopted by NIS only when
the probe shows them; NIS can install a newer engine build in its managed backend
store when a needed capability is absent from the pinned one.

## Honest limits

- Expert-cache hit rate and transfer volume are reported **only** when the
  engine exports counters; NIS never fabricates them.
- Active parameters are an expectation over routing steps, not a fixed subset;
  NIS never claims an MoE model runs like a dense model of its active size.
- Calibration interpolates measurements of the same model on the same computer
  **at the same context**; measurements from another context never rank cache
  sizes, and nothing transfers across models or machines.
- The loop-aware tensor overrides are **experimental and not runtime-verified**:
  regex tests prove name coverage, not loader acceptance. Promotion requires a
  successful load, the placement gate, correctness and repeated verified wins.
- On hardware where a strategy cannot fit (planner `NEEDS_MORE_MEMORY`), it is
  excluded from automatic benchmarking with the budget reason recorded — never
  measured by paging "to see what happens".

## The one-load diagnostic (user-triggered, no benchmark)

Before any loop-placement benchmark is meaningful, run this single load once
(replace the model path with the real Inkling artifact):

```
backend_store\llama.cpp\b12631\bin\llama-server.exe ^
  -m <Inkling.gguf> -ngl 999 -c 4096 -lv 4 --port 7399 ^
  -ot "blk\.[0-9]+\..*exps.*=CPU"
```

It answers, from one load report: (1) does the b12631 looped graph accept
tensor overrides at all; (2) what the compute buffers really are at 4K
(confirmation of the measured workspace floor); (3) whether host-expert buffers
appear (`weights_host_mib > 0` — the same check NIS's placement gate uses).
Only if this load completes and answers a check question are the block-scoped
directions testable, and then only on hardware whose budget admits them.
