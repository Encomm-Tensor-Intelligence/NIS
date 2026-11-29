# Controlled physical validation — Inkling scheduler memory, MoE cache, low-VRAM paths

A small, user-triggered comparison to settle — with real measurements — whether the
scheduler weight-copy defect (upstream issue #32910) is what it costs, and what the
workarounds and a newer build actually deliver. **Nothing here runs automatically; every
row is one explicit user action.** Matched model, quantization, context (4096) and
workload across all rows; one variable changes per row.

## Fixed inputs for every row

- Model: `Inkling-2-Mini-IQ4_NL.gguf` (header SHA-256 pinned in
  `docs/research/inkling-header-audit.json`: `c30b5371…665`)
- Context `-c 4096`, verbosity `-lv 4` (full load report), loopback port 7399
- Recorded per row: artifact SHA-256, backend build + commit, exact flags, GPU compute
  reservation (load report), peak dedicated/shared VRAM + host RAM (telemetry), KV
  allocation, actual placement (buffer report + `placement_verification`), prefill/decode
  TPS, correctness (the check question), load time.

## Rows

| # | Candidate | Command (delta from the fixed inputs) | What it settles |
|---|-----------|----------------------------------------|-----------------|
| 1 | b12631 baseline, default path | `-ngl 999 --cpu-moe` | Reproduces the 7,607.91 MiB compute reservation on this machine today |
| 2 | b12631, sub-cliff microbatch | row 1 + `-ub 28` | The documented cliff on THIS build/model; real prefill cost of ub 28 |
| 3 | b12631, host op execution | row 1 + `--no-op-offload` | Whether copies are avoided (load report) and the real prefill cost (upstream: 44 vs 300 tok/s) |
| 4 | Newer official build (isolated) | `NIS_LLAMA_SERVER=<store>\llama.cpp\<new>\bin\llama-server.exe` + row-1 flags | FA/fusion-era build (#33060, #33063, #33133): buffer size, speed, placement-verification still passes |
| 5 | Scheduler-fix build | **only if** an upstream PR merges and NIS pins it (`INKLING_SCHED_FIXED_MIN_BUILD`) | The defect actually gone: compute ~0.4–1.2 GiB, prefill near 300 tok/s |

## Procedure per row

1. One Auto Optimize run from My Models (objective *speed*, workload *balanced*, context
   4096) — this measures, verifies and records everything above automatically; or a single
   manual load + one chat message for the lighter rows.
2. Compare rows 2/3/4 against row 1 on prefill TPS, decode TPS and peak VRAM. An
   "improvement" is claimed only from these measurements, never from the plan.

## Isolating a candidate backend (no overwrite of b12631)

- Extract a newer official release into `<user store>\llama.cpp\<build-tag>\bin\`.
- Point NIS at it for one session: set `NIS_LLAMA_SERVER` to that `llama-server.exe`.
  `GET /api/backends` then reports `catalog_pin: b12631` and `pin_matches_catalog: false`,
  every benchmark row records `backend_build`, and profiles are fingerprint-gated per
  executable hash — b12631 binaries, models, profiles and history are untouched.
- The managed installer keeps installing the pinned b12631 until the catalog is
  deliberately re-pinned. No experimental/patched binary is bundled or auto-downloaded.

## Decision rules (agreed in advance)

- Row 2 wins on usable VRAM; adopt only if its verified prefill penalty is acceptable for
  the selected objective (the tuner already weighs measured latency, not residency).
- Row 3 adopted only if it beats row 2 on measured prefill at acceptable decode.
- Row 4 adopted as the new pinned build only with row-1-matched-or-better measured results
  and a passing placement gate; otherwise it stays an isolated candidate.
- Row 5 exists only after a reviewed upstream patch lands; NIS's planner gate
  (`INKLING_SCHED_FIXED_MIN_BUILD`) is set from the merged build number, never assumed.

## The A/B/C cliff diagnostic (one script, user-triggered, no sweep)

With the model already on disk (this script never downloads):

```
.venv\Scripts\python tools\moe_cliff_probe.py --model <path-to-Inkling.gguf>
```

Three loads against the installed b12631, identical except the microbatch: **A** the
historical baseline (default path — expect the GiB-scale reservation), **B** `-ub 28`
(below the documented cliff), **C** `-ub 32` (just above it — pins where THIS build's
threshold really sits). Each row captures the complete load report (compute/KV/weight
buffers, placement scalars), load time, one correctness answer ("17 + 26" must yield
"43"), visible output, and prefill/decode TPS; everything is written to
`reports/cliff-probe-<ts>.json`. The script ends with an explicit verdict: only when all
rows load AND answer correctly does it say Auto Optimize may be run — the 15-candidate
sweep is never started on unproven feasibility.

Once run, its rows become the machine's own `alloc_cliff` evidence (an Auto Optimize
probe writes the same record), and the planner replaces the upstream-derived numbers
with `MEASURED LOCAL` ones for that build and context.

## Phase 17 — breaking the ~10 TPS ceiling: prepared comparisons

**Audit corrections to the Phase 16 baseline** (from re-reading the raw reports):
repeats 2–3 of each pilot load were served by the engine's **prompt cache** (TTFT
42 s → 0.8 s; `usage.prompt_tokens` reported 0), so the honest **cold prefill at
`-ub 28` is ≈ 20 tok/s** (repeat 1: 768 tokens / 42 s), not ~10. Decode medians are
unaffected (timed after the first token). The harness now appends a unique note per
repeat and every future benchmark asserts `usage.prompt_tokens > 0`.

**Correctness context (upstream #32710, CORRECTED)**: a looped model with
host-resident experts and op-offload can decode into NaN-driven garbage on b12600+
(passes 2–3 read expert weights never uploaded). This is a DISTINCT defect from
#32910's memory cliff and #32744's cache duplication — all three trace to repeated
Inkling execution, but they are separate issues. `-ub < 32` and `--no-op-offload` are
the documented workarounds — so the `-ub 28` family NIS measured is also the
*correctness-safe* family, and the defective default path is likely INCORRECT as well
as slow.

**The correctness fix is MERGED: PR #32807, commit `5bacb7c`, Nov 22 2026** — it
addresses the incomplete expert-weight copies in repeated Inkling execution.
(PR #32809 / commit `435f508` was CLOSED in favor of #32807 — earlier research
attributing the fix to 435f508 was wrong and is corrected here.) Verified by the
GitHub compare API: `5bacb7c` is NOT an ancestor of b12631 (11 commits ahead), and IS
an ancestor of b12833 (behind_by 0) — so b12631 carries the corruption and every
release from the merge onward carries the fix. #32910 (compute cliff) and #32744
(cache duplication) remain OPEN — no merged fix anywhere; do not mark them fixed based
on the unrelated #32807 merge.

**Candidate registry**: alternate llama.cpp builds are now a managed, first-class
concept — `POST/GET/DELETE /api/backends/llama-candidates` registers a path, probes it
in place (build/commit/sha256/MoE capabilities) and lists it under `/api/backends` —
**never activating it**; the pinned b12631 stays the active adapter, and evidence stays
fingerprint-gated per executable hash.

**The prepared benchmark** (requires authorization + the candidate build file):
1. Register the candidate: `POST /api/backends/llama-candidates {"path": "..."}`
   — record build/commit/sha and its `moe_capabilities` (what the newer build documents).
2. Correctness first, speed second, per candidate, same artifact + prompts:
   `.venv\Scripts\python tools\correctness_reference.py --port <port> --label <build>`
   against a server started with the candidate; verdict must be CORRECT.
3. Then the matched performance run:
   `.venv\Scripts\python tools\moe_cache_pilot.py --server <candidate-path> --model models\unsloth__Inkling-2-Mini-GGUF\Inkling-2-Mini-UD-IQ4_XS.gguf`
   — identical workloads to the Phase 16 baseline, so decode medians compare directly
   against the stored cache-0 reference (10.03 tok/s, 5 loads).
4. Expected discriminating outcomes: a newer build with #33186 (Inkling tau fix) +
   FA/fusion may shift prefill/decode; if the scheduler-copy fix is included, row A's
   7.2 GiB compute should collapse — watch the load report's compute line and re-run
   the correctness battery before trusting any speed.

**Alternative engines (CORRECTED)**: Project Maya and Strata are related but SEPARATE
projects — Maya started FROM Strata and vendors a Strata expert-cache header, but it is
its own engine with its own release cycle, not merely a namespace. Maya itself: still
zero release binaries (v1.1.74), source build requires a CUDA toolkit + MSVC this
machine lacks; verdict unchanged: BLOCKED with a documented path. Strata as a
standalone engine is a separate research item, not yet tracked as an NIS backend.
ninfer already has a verified correct Inkling run in history but its artifact is
missing from disk, so it cannot join this comparison without its own artifact. No
download or build happens without explicit authorization.
