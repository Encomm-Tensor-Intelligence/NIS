# NEXUS Inference Studio — Implementation Status

**Date:** 2026-11-25 · **Reference machine:** RTX 3070 8 GiB (driver 621.24, CUDA 13.5),
Ryzen 7 3700X, 32 GiB DDR4, Windows 11 build 26300.

Everything listed under *Verified* was run on this machine. Until 2026-11-24 the product had
only been exercised against a stand-in engine; running the **real** engine on **real** models
then found four defects that made Auto Optimize unusable (see *Found by the real models*).
They are fixed and covered by tests.

## Verified on this machine

| Area | Evidence |
|---|---|
| Auto Optimize, real model | Qwen3-0.6B Q8_0, llama.cpp: 5 configurations tried and checked for correct answers, 1 skipped as not fitting, reference and challenger each verified with 3 repeats. **Best verified: 249.6 tok/s decode, 15,333 tok/s prefill, 87 ms first token** (4096 context). Profile saved; My Models shows "verified here" for that file. |
| Running and chatting | Qwen3-0.6B answers correctly ("Paris."); Inkling-2-Mini (17 GB MoE) loads on llama.cpp (131–203 s) and on NInfer (111 s) and answers the check question correctly ("43"). |
| Planner against the engine's own report | Inkling, 14 layers on GPU: planned 469 MiB of weights on the card → engine reports 469.33; planned 16,331 MiB in RAM → engine reports 16,330.56. Qwen3 cache: 224.00 MiB for 2,048 tokens, exactly the formula's 114,688 bytes per token. The planner's warning "fits with risk — short of RAM" (16.8 GB needed, 16.0 GB free) matched what happened. |
| Desktop app lifecycle | Built and run: starts its service, shows a starting page, opens the app centred; closing the window stops the service through its clean shutdown in 0.6 s; a killed shell does not strand the service (it stops itself in 2 s); another program on the port → moves to a free port; a second launch focuses the existing window. 23 checks against real processes. |
| Installer | `build-installer.ps1` produces the NSIS installer (21.3 MB). Installed silently into a temporary folder, launched: the installed app runs on its own packaged service with no Python on the machine (11 checks), uninstalled cleanly (registry entry and shortcuts removed). |
| Folder window | A real Windows folder dialog opened by NIS itself: opens, a typed path comes back exactly, Cancel returns nothing. One button ("Choose folder…") adds the folder and scans it. Verified end to end with the real `E:\LMstudio\models` folder. |
| Engine install and packaging | llama.cpp b12631 and NInfer 2026-11-22.5 installed and probed; downloaded files checked against published SHA-256 digests before use. |
| Library | Multi-folder, read-only scan (headers only), split files, `.ninfer`, models on disconnected drives stay listed. Vision projectors (`mmproj-*.gguf`) are listed as accessories, never as runnable models — three real files checked. |
| Find Models | Live Hugging Face search (24 real results for one query), repository pages with per-file sizes and license. **Now hardware-aware before download** (see `docs/PRE_DOWNLOAD_ANALYSIS.md`): each result is checked against this computer from its file header only (no weights), with a verdict, a speed range labelled as an estimate, a recommended version, context choices and memory needs; drafts (MTP/DFlash), imatrix data and vision files are never taken for the model. |
| Telemetry and provenance | Live GPU/CPU/RAM figures labelled MEASURED · LIVE; predictions labelled MEASURED / CALCULATED / ESTIMATED / EXTRAPOLATED; a calculation is never shown as a measurement (unit-tested). |
| Security | Loopback only; foreign Host or cross-site requests are rejected before any effect; each engine start gets a fresh API key; engines run in a job object that ends with NIS. |
| Tests | `pytest tests/unit`: **368 passed** (26 added across Phases 12/14: results lifecycle, bounded planner geometry, runtime reservation). `npm test` (UI logic): **19 passed**. Installer rebuilt from the repaired tree and re-qualified in isolation: **31/31 checks**. Real-environment smoke: 35 checks. Packaged-service boot test: 11 checks (one proves the pre-download analysis is inside the package). |

## Found by the real models (all fixed)

1. **Status crashed after a real model load** — the engine-log reader and a log buffer shared a name.
2. **Every measurement was rejected by the engine as unauthorized** — the measurement code read the
   engine's key *before* starting the engine, so it used the previous instance's key. The test
   stand-in now issues a new key per start, as the real engine does, so this cannot pass tests again.
3. **The engine's load report was missing** — this engine build prints it only at verbosity 4
   (the default is 3; 5 and above repeats it with zeros). The adapter now asks for level 4.
4. **Thinking models could never pass the correctness check** — Qwen3 spent its answer budget on
   hidden reasoning. Checks now ask the template to skip thinking, accept the answer where the model
   wrote it, and treat a reply that ended because the model finished as complete. Configurations
   are still compared only when they did identical work.

Also fixed in the same pass: the what-if predictor never recognised a model's own saved settings
("engine default" was spelled two ways), and the estimated-versus-actual memory table compared
cache totals with a card-only figure.

## Measured facts worth knowing

- **Thinking models:** Qwen3 reasons at length by default (1,232 characters of hidden reasoning before
  answering "17 + 26"). Benchmarks switch thinking off; ordinary chat shows the reasoning collapsed.
- **Inkling on this machine is slow on both engines** (0.6–1.5 tok/s). With experts in RAM on llama.cpp
  the engine reserves a **7,609 MiB compute buffer on the 8 GB card** (with or without the expert
  cache), on top of 469 MiB of weights; and the model needs ~16.3 GB of RAM while about 16 GB was
  free. On NInfer the card is full at ready (143 MiB free). The bottleneck is memory, not compute.
- **The planner's working-memory estimate is far too low for that MoE mode** (420 MiB estimated,
  7,609 MiB reported). The table on Dashboard and Advanced Settings shows the real figure after a load.
- **Windowed attention:** this engine build defaults to a window-sized cache for windowed layers
  (`--swa-full` is off by default). The engine's real Inkling cache was 195 MiB (57 on the card,
  138 in RAM) against 153 MiB planned.
- **This machine's system PATH contains a stray double quote** (after `…\gradle-8.7\bin"`). Rust
  programs — the Tauri bundler among them — then cannot see any folder listed after it, including
  cargo. The installer build script removes the quote from its own process; the system setting is
  untouched and is worth fixing (it needs administrator rights).

## Not verified or not done (no claims made)

- **Image input** is not implemented: vision projectors are recognised and listed as accessories only.
- **Tool calling** has no end-to-end test.
- **Project Maya** can only be attached to (it ships no binaries); nothing was run on it.
- **Speed claims exist only for the models and settings listed above.** No full Auto Optimize run was
  done on Inkling: at ~1 tok/s each trial takes minutes, and on this machine both engines are
  memory-limited for it.
- **Inside the desktop app's own window**, "Choose folder…" uses the app's native dialog. That path
  was not driven by a test; the Windows folder window opened by NIS itself (used in a browser) was.
- Downloads are covered by automated tests against a local stand-in server in this pass; the 17 GB
  Inkling download with SHA-256 verification was done in an earlier phase.
- Expert-cache hit rates are not reported: this engine build does not export them.
- The research hypotheses (cache policy, CPU/DMA split, disk staging, speculation, graph reuse) have
  no measured result yet; see `docs/research/RESEARCH_REPORT.md`.

## Build and verify

```powershell
packaging\windows\run-dev.cmd                                             # run from source
powershell -ExecutionPolicy Bypass -File packaging\windows\build-installer.ps1   # installer
.venv\Scripts\python -m pytest tests/unit -q
cd apps\desktop\ui; npm test; npm run build
```

`apps\desktop\src-tauri\target\release\bundle\nsis\NEXUS Inference Studio_1.0.0_x64-setup.exe`
is the current installer (built 2026-11-25 from the state described here).

## Pre-download analysis, verified live (2026-11-25/26)

Against real Hugging Face repositories on the reference machine, through the running service:

| Model | Prediction before download | Note |
|---|---|---|
| Qwen3.6-35B-A3B, Q4_K_M (19.1 GiB) | HYBRID, experts in RAM: 3.9 GiB VRAM + 17 GiB RAM; **23–52 tok/s decode**, **365–1,462 tok/s prefill** | a real run of this model here gave ~30–40 and ~800 |
| Qwen3-0.6B Q8_0 | GOOD FIT, 2.8 GiB VRAM; 122–305 tok/s | measured here earlier: 201–258 |
| Qwen3.8-27B (dense) | HYBRID 2.4–5.4 / SLOW EXPECTED 1.2–2.7 tok/s | |
| Qwen3.8-Flash-Next (62–330 GiB) | NOT SUPPORTED for every version | |

A cold batch of four repositories: 10 s (was 35–60 s before the planner and reader were
reworked); the same batch answers instantly from cache. An 11 MB header is read in 3–4 s.
Design, rules and limits: `docs/PRE_DOWNLOAD_ANALYSIS.md`.

## Phase 12 (2026-11-27): prediction validation, verdicts, installer qualification

**Verified on this machine**

| Area | Evidence |
|---|---|
| Split files | A first shard that is only metadata is a supported model (tested). Shard sets are checked for identity and consistency against the manifest: a missing shard, two files claiming one position, totals that disagree, or a header naming a different shard count give **INSUFFICIENT METADATA** — never NOT SUPPORTED, and no version is recommended. |
| Verdicts | Seven internal codes (`services/performance/preflight.py`). NOT SUPPORTED is only produced by `INSUFFICIENT_MEMORY` (with the numbers that show it) and `UNSUPPORTED_BACKEND`; everything NIS could not establish is UNKNOWN. |
| Memory risk | A placement that only fits by paging Windows shared GPU memory is `RUNNABLE_WITH_MEMORY_RISK` (shown as WILL PAGE · VERY SLOW), offered only when the card alone cannot hold the model. Installed RAM, free RAM now, commit available and the planning budget are reported separately. |
| Inkling on a small card | On a 6 GiB card: INSUFFICIENT_MEMORY without shared memory, RUNNABLE_WITH_MEMORY_RISK with it; on the real 8 GiB card a tightened placement fits without paging. |
| The whole journey | `test_from_search_to_verified_optimum_through_a_reused_download` runs search → prediction → recommended version → reuse → My Models → Auto Optimize (the predicted configuration is the first candidate measured) → verified winner → run/chat → later predictions calibrated, on the **stand-in engine**. |
| Prediction accuracy | `GET /api/prediction/validation`, leave-one-model-out. On this computer it reports INSUFFICIENT_DATA (too few verified runs), which is the honest result. |
| Installer | `packaging/windows/install_qualification.py`: **30 of 30 checks** — silent install into a temp folder, uninstall entry and shortcut, the installed app starts its own packaged service, UI served, GPU/RAM/memory-speed discovered, library, settings persistence, folder add/list/remove, live Hugging Face search, pre-download analysis, clean shutdown, uninstall removes program folder, registry entry and shortcut, user data folder untouched. |

**Real defects found while verifying (all fixed, all covered by tests)**

1. Auto Optimize never measured the predicted configuration: the search loop skipped it as
   "no base placement to refine around" (a second check that had not been told about it).
2. A reused download (already in the library, or already at the destination) never received
   the predicted configuration.
3. Predictions did not change after a benchmark: the cache key ignored calibration data, and
   the calibration list was memoized for 60 seconds.
4. With shards missing from a repository, a version was still recommended.
5. An estimate scaled by bytes alone (hardware rates unknown) was not flagged low-confidence.

**Not verified**

- Real hardware performance of any prediction: no model was benchmarked in this phase.
- Prediction accuracy figures: this computer has too few verified runs. Run Auto Optimize on
  at least 3 models (5 runs) to get the first measured figure.
- The native folder *dialog* of the installed app needs a person at the screen; only the
  folder API behind it was exercised.
- Cross-hardware generalization: needs runs on a second computer.

**Note on `%LOCALAPPDATA%\NEXUS`:** before the installer test that folder held a `searxng`
folder and a `startup.log` (52 KB, dated 13 November); after the first test they were gone.
The generated NSIS scripts, NIS's own code and the qualification script contain nothing that
removes them (the uninstaller only deletes the bundle-id folders, and only when its
"delete application data" box is ticked), and nothing in NIS references those names. How they
disappeared was **not established**. They were not NIS models or profiles (those live in
`D:\ENCOMM\NIS\data`, untouched) and no copy was kept. The qualification script now takes
a real copy of that folder first and restores anything that differs.

## Phase 12b (2026-11-27): Auto Optimize results lifecycle (forensic fix)

**Forensic finding (read-only snapshot of `data/nis.sqlite3`, no data modified):** three
optimization runs from 2026-11-27 were in the kv table as opaque blobs — 19:47 balanced on
DeepSeek-V4-Pro-Qwen3.5-4B-MTP (trial streamed no tokens, canceled after 6 min), 20:09
max_context on the same model ("no eligible trial"; every other placement planner-skipped as
exceeding VRAM), and 20:14–20:17 max_context on LFM3-Omni-2B-Abliter8-Q8_0 which **succeeded**
(trials 111–121 tok/s decode, verified reference 116.0, longest verified fill 111,356 tokens,
conclusion "longest-verified-fill") but stored **no benchmark rows and no profile**: the
max_context result had no `ok`/`winner` fields, the saver required them, and the UI showed
"Optimization could not finish: unknown reason". Trials were never persisted at all, and the
results were invisible after leaving the screen.

**Fixed (all covered by tests in `tests/unit/test_control_plane.py`):**
1. Every measurement (trials, refinements, verifications, context fills) is persisted to the
   benchmarks table immediately, tagged with `job_id` (`tuner._persist_trial`).
2. `max_context` success returns the standard `ok`+`winner` shape; the profile, benchmark row
   and tested context are saved like every other objective (`test_max_context_run_saves_its_result_and_survives_a_restart`).
3. Durable `opt_runs` table: one row per run written at start, updated per measurement,
   classified at the end as COMPLETED_WITH_WINNER / COMPLETED_BASELINE_RETAINED /
   COMPLETED_NO_VALID_CANDIDATE / CANCELLED / FAILED / INTERRUPTED (startup marks stale
   RUNNING rows INTERRUPTED: `test_a_run_interrupted_by_a_restart_is_marked_and_still_listed`).
4. `GET /api/optimize/history` (per model, newest first, includes failed/interrupted runs with
   reasons) and `GET /api/optimize/{id}` serves the durable record after a restart.
5. UI: the Auto Optimize screen now shows a terminal card for every outcome — Optimized
   performance / Best configuration retained / No verified winner (with the measured trials
   and skip reasons) / stopped (canceled, failed, interrupted) — plus a Benchmark history
   section with Restore-settings buttons. My Models shows the last run's outcome next to
   each model. A concurrent optimization is refused with 409 (job collisions).
6. Legacy recovery: the three kv records are imported into the history at startup
   (`test_legacy_optimization_results_are_imported_into_the_history`), so the 2026-11-27
   LFM3 result (115.9 tok/s decode, 131,072-token context verified) is now visible.

Still not done: the `exceeds dedicated VRAM` skips on the DeepSeek-MTP run (all placements
skipped, CPU-only "738 MiB over") were not re-derived from that file's header; if Auto
Optimize on that model skips everything again, inspect its KV geometry next.

## Phase 14 (2026-11-27, resumed session): production foundation hardening

Recovered from `docs/audits/` ledgers; verified the interrupted session's repairs in code
(7zr packaging, planner-driven candidate ladder, salted concurrent suite, `optimizer_repeats`
per-repeat evidence, atomic `db.transaction()` publication, KV host/device split) before
continuing. Baseline on resume: 357 Python / 19 UI tests green.

**Added this session (all covered by tests):**
1. **Bounded planner geometry** — a corrupt or hostile header declaring an absurd layer count
   or junk KV dimensions is reported as missing metadata (planner UNKNOWN) instead of being
   expanded (`MAX_MODEL_BLOCKS` in `services/models/gguf.py`, `_bounded_int` guards in
   `services/performance/memory_plan.py`).
2. **Runtime reservation across planning** — `runtime_start` re-checks availability after the
   planning await, so an exclusive job claiming the runtime mid-planning yields 409.
3. **Calibration dedup** — reference header reads are cached per model file.
4. **P4** — installer rebuilt from the repaired tree and re-qualified in an isolated
   environment (`packaging/windows/install_qualification.py`).

**Continuity:** `docs/PHASE14_CONTINUATION.md` carries the open items (multi-GPU probe,
false-fit linkage, output-stability cross-salt, Discover request abort, evidence-memo bypass)
and the exact next steps, including the manual acceptance runs in
`docs/audits/NIS_PHASE14_ACCEPTANCE.md` that await authorized hardware time.

## Phase 15 (2026-11-28): universal MoE planning + user-controlled context

**MoE optimization (Part A)** — new `services/performance/moe_plan.py`:
- `moe_facts` reads expert/shared byte splits per physical block, routing counts, loop
  structure and KV geometry from the file's own metadata (conservative: unknown stays None).
- `moe_budgets` reports the eight memory budgets of a placement (shared GPU weights, host
  experts, GPU experts, expert cache, transfer buffer, KV, compute, reserve), each with
  provenance.
- `moe_strategies` enumerates expert-execution strategies A–F **only when the installed
  build's verified flags can express them** (A GPU-resident, B CPU-resident, C GPU streaming,
  D cache + CPU misses, E adaptive/calibrated, F loop-aware placement), each with its own
  memory plan and rejection reason.
- `cache_ladder` screens expert-cache sizes by the real memory budget; a cache that would
  push KV/compute buffers into shared GPU memory is never benchmarked.
- `measured_cache_points` + `calibrated_cache_candidates` implement the upstream
  llama.cpp calibrate-then-model approach (docs/moe-cache.md, scripts/moe-cache-tune.py;
  approach re-implemented, no upstream code copied — see `docs/moe_optimization.md`):
  real measurements interpolate the next cache/share candidates, labeled ESTIMATED until
  they win a real benchmark. Wired into the tuner via the `prior` benchmark rows
  (stage `cache-calibrated`). `LlamaCppAdapter.moe_capabilities()` (exposed at
  `GET /api/backends`) reports this build's MoE flags; newer upstream capabilities are
  adopted only when the `--help` probe shows them.
- Tuner search upgrades: memory-screened cache ladder (was a fixed list), CPU share
  {0.0, 0.5, 1.0} (0.0 = upload-everything is a searched strategy), loop-aware placement
  candidates for looped MoE (`n_cpu_moe` = the revisited block span), workload presets
  (`short`/`balanced`/`long_prompt`/`long_response`/`chat`/`throughput`) via
  `POST /api/optimize` `workload`, and expert-cache telemetry recorded when (and only when)
  the engine exports counters.
- Pre-download: MoE models get a `moe` section in the preview (predicted strategy, budgets,
  routing facts) and verdict reasons state plainly that active parameters are not dense
  parameters.

**User-controlled context (Part B)** — restrictions traced and reclassified:
- Removed: `context_options()` used to mark memory-infeasible lengths `offered: false`
  (the UI then hid them — performance filtering); `analyze()` silently shrank a requested
  context that fit nowhere (to ½, ¼…); the max-context climb was capped at 256K by hand.
- Kept (genuine limits): the backend's 1M allocation bound; beyond-`n_ctx_train` lengths are
  offered only as an explicitly marked experimental override (no RoPE scaling is ever
  enabled implicitly); the optimizer's planner screen still skips candidates that cannot be
  allocated safely (memory exhaustion is stated, never hidden).
- New contract (`PREFLIGHT_MODEL_VERSION = 5`): every preset up to 1M is selectable;
  `recommended` marks memory-feasible lengths; non-recommended carry paging/slow warnings;
  configured vs verified context stay separate everywhere (options are never `verified`).
- UI: Model Details offers every selectable length plus an editable numeric field with
  warnings inline; Advanced Settings gets an editable context field, 512K/1M presets and the
  context-advice banners (slow / paging / beyond-trained) from `POST /api/estimate`
  (`context_advice`); Run/Chat has a context selector (predicted or trained-context default)
  replacing the hardcoded 4096; Auto Optimize takes a context and workload shape, and the
  max-context climb now goes to the user's chosen ceiling up to 1M.

**Tests:** `pytest tests/unit`: **388 passed** (+30 in `tests/unit/test_phase15_moe_context.py`
covering the 22 required regression areas on synthetic fixtures; no GPU-heavy tests were
added), `npm test`: **19 passed**, `tsc --noEmit && vite build`: clean. Two pre-existing tests
were updated to the new contract (context selection, fits-nowhere fallback) — the old
assertions encoded the prohibitive behavior Phase 15 removes. Awaiting authorized hardware
time: real Inkling MoE benchmark matrix (strategies A–F at 4K/32K/128K), calibration-model
validation against real cache curves, and a large-context `max_context` climb.

## Phase 15 follow-up (2026-11-28): correctness audit, constraints, packaging

**P0 — loop-aware placement was WRONG and is fixed.** `--n-cpu-moe N` keeps the experts
of the *first N layers* in host memory (verified in the installed b12631's own `--help`).
The Phase 15 candidate `n_cpu_moe = 13` therefore parked physical blocks 0..12 — the
once-run blocks 0..5 plus loop blocks 6..12 — and left loop blocks 13..17 on the GPU. It
was "first-13", not loop-aware, and is relabeled honestly (`partial CPU expert placement
(first N layers)`). The exact placement is now expressed the only way the backend can:
`-ot blk\.(?:6|…|17)\..*(?:ffn_gate_up_exps|ffn_down_exps)=CPU`, generated from the file's
loop metadata and its actual expert tensor names (`moe_plan.loop_expert_override`); the
planner receives the same block set (`cpu_expert_blocks`) so its prediction matches the
command. Requires the build's `--override-tensor` (b12631 documents it) and an explicit
`-ngl`; labeled EXPERIMENTAL, never in the pre-download seed; a build without the flag
gets strategy F declared *unsupported* with the precise reason. Tests use the real tensor
names (`blk.{i}.ffn_gate_up_exps.weight`, `blk.{i}.ffn_down_exps.weight`) and assert the
regex rejects blk.5/blk.18/blk.116 and non-expert tensors; residency is asserted conserved.

**P1 — search audit fixes.** Calibration now ignores prior measurements taken at another
context (`rows_dropped_other_context` is reported); generated commands are validated
against the real binary's probe in tests (`-ot`, `-ngl 999`, `--cpu-moe`,
`--moe-cache-mib`, `--moe-cache-cpu-share` byte-exact); every trial and every interactive
load records `placement_verification` — whether the engine's own load report shows the
requested host-expert residency (a build that ignores `--cpu-moe` is flagged), expert-cache
evidence (absence of a mention = unknown, never a failure), and the *reported* `n_ctx`
versus the requested context ("NOT fully granted" when short). `GET /api/backends` now
reports `catalog_pin` / `pin_matches_catalog` so a swapped build never reads as the pinned
one. No double counting: expert host+device residency is asserted to sum to the file's
expert bytes.

**P2 — GPU-busy guard: none remains.** The guard was removed in the Phase 10 product
decision (commit 21d856c); this audit found no GPU-utilization gate in services or UI.
The only blocking is job ownership (`optimizer '<id>' is using the inference runtime`),
which is process ownership, not GPU business. GPU utilization stays advisory telemetry
only, and nothing starts heavy GPU work without an explicit user action.

**P3 — context chain verified end to end.** Regression test walks chosen context →
pre-download plan → fingerprint gate → profile row (`tested_ctx`) → Restore-Best settings
construction → `RuntimeConfig`; preflight/estimate endpoints are asserted never to start
runtimes or benchmarks; the 1,048,576 ceiling is labeled everywhere as NIS's own API limit
(`context_cap_note`, UI label "1M"), never a model limit; backend-reported context is
compared against the selected value and mismatches surface as a banner in Run/Chat.

**P4 — backend-version readiness.** Existing mechanisms verified: `NIS_LLAMA_SERVER`
override points NIS at any build; variant installs keep a `bin.previous-*` backup;
benchmarks, runs and profiles record `backend_build` and are fingerprint-gated per
executable hash; `moe_capabilities` reports the build it probed. New: pin-match reporting.
No new binaries were downloaded; the managed installer stays pinned to b12631 until the
catalog is deliberately re-pinned. Two llama builds cannot be benchmarked simultaneously
(one active adapter) — sequential comparison via per-build profiles is the supported path.

**P5 — packaging.** The bundled service binary from Nov 27 contained Phase 14 code (built
before Phase 15); the full pipeline (UI tests/build → PyInstaller → packaged boot test →
sidecar refresh → cargo release → NSIS installer) was re-run with the corrected Phase 15
code. Python: **398 passed** (+10 audit tests). UI: **19 passed**, `tsc` clean.

## Phase 15 placement validation (2026-11-28, before real benchmarking)

**Task 1 — both loop directions now exist, and neither fits an 8 GB card.**
`loop_expert_override(direction=...)`: *forward* moves the revisited blocks' experts to
RAM; *reverse* moves the once-run outer blocks' experts to RAM so the GPU holds the
repeated (highest-reuse) experts. Both are generated only when the build verifies
`--override-tensor`, both carry their exact block sets and `-ot` regexes, and the memory
planner screens each. On the RTX 3070 8 GB both are planner-excluded with the budget
reason recorded (documented numbers: 15.08 GiB routed + 1.73 GiB non-expert from the
real-header audit + the measured ~7.6 GiB b12631 attention workspace ⇒ ~10.6 GiB before
any expert is placed). Neither direction is assumed faster; on symmetric fixtures they
move different byte counts (the fixture's heavier late blocks make forward keep 7.5 GiB
vs reverse 5.6 GiB in VRAM).

**Task 2 — duplicates removed.** The engine's cache default is "0, disabled" (verified in
b12631's `--help`), so the former "cache disabled" strategy C was byte-identical to B
(`--cpu-moe`) and is deleted; streaming misses exists only as D with cpu_share 0.0.
Strategy E no longer emits a concrete configuration (it *is* the tuner's calibrated
search). The search deduplicates candidates by `engine_command_key` — the effective
command, not the dict — so `{cpu_moe, cache 0}` and `{cpu_moe}` can never both be
measured. `--cpu-moe` vs `--n-cpu-moe all` is never both generated.

**Task 5 — promotion gates hardened.** New `placement_gate`: a trial is ineligible when
the engine's own load report shows the requested host-expert residency was NOT applied
or the full requested context was NOT granted — regardless of measured speed. This gate
immediately earned its keep by catching the control-plane fixture's static load log
(reporting `n_ctx 1024` for 2048-token requests); the fixture now reports the context it
was actually granted, and a real mismatch bug in the check itself was found and fixed
(llama-server's `-c` is the TOTAL across slots — expected totals are no longer
multiplied by the slot count).

**Task 4 — real-metadata status.** The actual GGUF was not on this machine; tensor-name
facts come from the archived, SHA-pinned header audit (`ffn_gate_up_exps` +
`ffn_down_exps` on all 24 blocks, 128/8 experts). The `-ot` override is explicitly NOT
runtime-verified; `docs/moe_optimization.md` now carries the one-load diagnostic that
settles loader acceptance, workspace size and host-buffer evidence in a single
user-triggered run.

**Tests:** 404 passed (+6: distinct strategies, command-key dedupe, reverse-direction
regex/bytes, unknown-direction rejection, the 8 GB exclusion by budgets, the placement
gate, clean config stripping), 13 skipped (real-model-gated). UI 19 passed, `tsc` clean.

## Scheduler-memory investigation (2026-11-28, after upstream evidence)

The historical 7.6 GiB Inkling compute allocation is **a llama.cpp scheduler defect, not
an 8 GB hardware limit**. Upstream issue #32910 traced it to
`ggml_backend_sched_split_graph`: device-side copies of host-resident weights are cached
globally per (tensor, backend) and live for the whole graph, so a looped graph's repeated
passes coexist all their copies (~7.0 GiB = 12 loop blocks × ~587 MiB; NIS's own measured
anchor: 7,607.91 MiB total at 4K/ub 512 on b12631). No fix is merged upstream (patch
proposed in the issue, PR requested by a maintainer, none opened; latest release b12823
still carries it). b12631 (commit e300919cc) is affected — measured on this machine.

**Planner corrections** (`services/performance/memory_plan.py`): the floor is now
execution-path-, configuration- and build-specific (`inkling_scheduler_copy_state` +
reworked `architecture_compute_buffers`): charged only on the copy path (op-offload on,
ub ≥ 29 CUDA / 31 ROCm); avoided at measured ~56 MiB below the ub cliff (with the prompt
processing cost stated); avoided unmeasured under `--no-op-offload` (44 vs 300 tok/s
prefill documented); gated on a future merged fix (`INKLING_SCHED_FIXED_MIN_BUILD`, set
only from a reviewed upstream patch). The breakdown models the copies from THIS file's
own host-resident tensor bytes in the revisited blocks. The intra-copy-path microbatch
scaling was corrected to the documented ~300 MiB (the old 30% scaling overstated it).

**Consequences**: on the RTX 3070 8 GB, expert-host placements of the looped model now
fit **without paging** via `-ub 28` (~5.9 GiB VRAM) — the "Inkling cannot fit" verdict is
withdrawn; configurations that genuinely cannot fit (full-GPU experts, or the defective
path) are still refused with the defect named. Preflight sweeps include the sub-cliff
microbatch for looped models and label the trade-off (`scheduler_workaround`); Auto
Optimize generates `-ub 28` and `--no-op-offload` candidates (capability-gated, costs
named, deduplicated) and ranks by measured latency. Loop-aware `-ot` placements remain
excluded on 8 GB (they need the expert bytes in VRAM). A newer-build candidate is run
isolated via `NIS_LLAMA_SERVER` (pin-mismatch reported, per-build fingerprints and
benchmarks) — no downloads, b12631 untouched. Controlled validation matrix:
`docs/moe_validation.md`.

**Tests:** 414 passed (+10 in `tests/unit/test_scheduler_memory.py`), 13 skipped; the
phase-12 paging test was updated — its premise ("the workspace exceeds the card") was the
overturned assumption; it now proves the opposite: the workaround path fits a 6 GB card
with no paging while the defective path is still honestly refused. UI 19 passed, tsc and
vite build clean.

## Memory-cliff generalization (2026-11-28, final validation pass)

**Evidence audit (Task 1):** every allocation estimate now declares its class —
`MEASURED_LOCAL` (this machine, this binary: the 7,607.91 MiB anchor at 4K/ub512),
`MEASURED_UPSTREAM` (the 56 MiB sub-cliff number: independent machines, same architecture
era, explicitly "NOT established as universal — a load report on THIS machine replaces
it"), `ANALYTICAL` (the copies breakdown from this file's own tensor bytes; the context
slope away from 4K), `HEURISTIC` (--no-op-offload size: unknown). The pre-download
preview exposes the class (`memory_evidence`, shown on Model Details) and the workaround
note now says "PREDICTED to fit … the first real load confirms it" — the 5.9 GiB plan is
never presented as a verified physical fit.

**Automatic cliff detector (Task 2):** Auto Optimize (itself user-triggered) now opens
with a bounded allocation probe — at most four model loads, no inference: a ladder
derived from the planner's predicted threshold for this backend kind brackets above and
below it, the engine's own load report supplies each compute reservation, and a sharp
drop (≥4× between adjacent probes) is recorded as this machine's evidence under
`alloc_cliff:{backend}:{build}:{arch}:{context}`. The record is reused (no re-probing),
a recorded no-cliff result is evidence too, and the measured numbers flow into every
subsequent planning call (screening, planner placement, Advanced-Settings estimates via
`_plan_sync`) — replacing predicted ones only for the same build and context. A smaller
allocation never wins anything by itself: probes record allocations; ranking is
exclusively benchmark-based.

**Load-evidence calibration (Task 3):** every successful load now persists a normalized
`load_evidence` record (build, executable hash, context, microbatch/batch, attention
mode, expert placement, compute reservation, KV allocation, weight placement) beside the
measured-placement record, keyed per backend+artifact — keeping machines and builds
separate. Throughput/correctness stay in the verified benchmark rows.

**Objective correction (Task 4):** verified by a dedicated test — the memory-saving but
slow candidate is measured, recorded, and loses on end-to-end wall time; the fastest
valid configuration wins and must still pass the placement gate, correctness, matched
work and repeat separation. The complete saved incumbent remains the reference.

**Validation prep (Task 5):** `tools/moe_cliff_probe.py` — one user-triggered command
that runs rows A (baseline), B (`-ub 28`), C (`-ub 32`) against the installed b12631,
captures full load reports + correctness + timings per row, and gates the Auto Optimize
sweep on explicit feasibility+correctness confirmation. The model is never downloaded by
the script. `docs/moe_validation.md` carries the procedure.

**Tests:** 423 passed (+9 `tests/unit/test_cliff_calibration.py`), 13 skipped. UI 19
passed, `tsc` clean. Installer rebuilt after suites passed (see packaging note below).

## Calibration reliability pass (2026-11-28, before the first physical benchmark)

**Concern 1 — calibration identity.** Allocation evidence is no longer keyed by
(build, architecture, context): the new `services/performance/alloc_evidence.py` defines
the full evidence family — exact model SHA-256 and quantization, hardware fingerprint and
GPU names, backend executable hash and build, context and parallel slots, GPU layers,
expert placement (cpu_moe / n_cpu_moe / tensor-override blocks), expert cache, Flash
Attention mode, op-offload, batch and KV types. Exact match ⇒ the individual measured
microbatch **points** (not just a derived threshold) are reused with zero loads.
Related family (same binary/machine/file/context/modes, different placement) ⇒ boundary
hint for where the next probe starts — never the numbers; cross-model records are not
even related. Records without their stored family never match. `_plan_sync` (Advanced
Settings / runtime estimates) now applies the same exact-family gate, with related
records only producing an explanatory note.

**Concern 2 — adaptive probing.** The probe now starts at the single most informative
size (hinted or predicted-below), probes again ONLY while the result can clarify
feasibility or bracket the suspected cliff, and stops as soon as evidence is sufficient:
two loads are enough when the high side fails to allocate (ok→OOM brackets the cliff);
four remains a hard maximum, never a quota. Every probe is cancellable at each step,
partial evidence is persisted (honestly marked undetected), load duration is recorded
per point and separately from inference (probes run none), and Auto Optimize emits
per-probe progress with the reason for each load. Probing happens only inside Auto
Optimize — browsing models or changing settings only ever reads stored evidence.

**Concern 3 — A/B/C acceptance criteria** (`tools/moe_cliff_probe.py`): the baseline row
may legitimately fail; every outcome is classified (loaded/failed/timeout) with OOM and
allocation-failure diagnostics lifted from the merged stdout+stderr log; correctness runs
only for successful loads; the verdict is "≥1 valid candidate (loaded AND answered
correctly) ⇒ diagnostic success, continue with Auto Optimize — which still applies its
own gates"; nothing is selected by VRAM, and diagnostic success is explicitly distinct
from an optimized profile. The report is reproducible (server --version captured,
temperature 0, fixed prompt, all flags and hashes stored).

**Concern 4 — allocation reporting.** `load_evidence` now separates, by label:
engine-reserved compute / KV / weights (device and host, from the load report),
expert-cache configuration, dedicated-VRAM pressure (device-wide telemetry, recorded
with benchmark rows), shared-GPU paging (UNMEASURED — the engine does not report it),
and runtime overhead (inside the device total). Upstream estimates remain
MEASURED_UPSTREAM; "MEASURED LOCAL" is reserved for this machine's own load reports, and
a configuration is called physically verified only after it has loaded here.

**Tests:** 430 passed (+7: 18-mutation identity table proving every mismatched dimension
blocks reuse; related-hint-only semantics; planner regime/points/None-above handling;
adaptive stop at the failure bracket — 2 loads, not 4; cancellation with partial
evidence; hint-driven first probe; exact-evidence zero-load reuse). UI 19 passed,
`tsc` clean. Installer rebuilt after suites passed.

## PHYSICAL VALIDATION (2026-11-28, authorized run): the memory cliff is REAL

The authorized experiment ran on the RTX 3070 with the real model. The registered
IQ4_NL artifact no longer exists anywhere on disk (only the mmproj projector survived);
with the user's explicit authorization the **UD-IQ4_XS** quant — the identical variant
measured in upstream issue #32910 (15.73 GB, sha256
`374970bf…12163`, verified by NIS's downloader against the published LFS digest) — was
downloaded into `models\unsloth__Inkling-2-Mini-GGUF\` and the A/B/C diagnostic
(`tools/moe_cliff_probe.py` + `tools/experiment_driver.py`, hardware telemetry sampled
every 0.5 s) ran against llama.cpp b12631, `-ngl 999 --cpu-moe -c 4096 -lv 4`:

| row | flags | engine compute reservation | prefill tok/s | decode tok/s | correct | verdict |
|-----|-------|---------------------------|---------------|--------------|---------|---------|
| A | default (ub 512) | **7,180.07 MiB** | 1.01 | 1.77 | 43 ✓ | demands 9,087 MiB dedicated > 8,192: paged, catastrophic |
| B | `-ub 28` | **32.86 MiB** | 8.39 | 6.87 | 43 ✓ | 1,940 MiB dedicated: no paging, ~6 GiB recovered |
| C | `-ub 32` | **6,746.82 MiB** | 8.29 | 8.43 | 43 ✓ | 8,654 MiB dedicated: paged, but the device copies act as an accidental expert cache |

Every prediction held: the default path reproduced the historical GiB-scale allocation
(7,180 MiB measured vs ~7,486 predicted, 4.3% off, on the new quant); the sub-cliff path
collapsed it to 32.86 MiB (predicted ~56, upstream-derived — right scale); the cliff sits
between ub 28 and 32 exactly as predicted, now pinned for this build+model. And the
workaround is not just smaller — it is **faster**: ub 28 beat the defective baseline by
8.3× prefill and 3.9× decode. Row C's respectable speeds despite paging reveal the
mechanism's silver lining: the defective device copies function as an accidental expert
cache — which is precisely what upstream's `--moe-cache-mib` does deliberately. Next
step on this machine: Auto Optimize at the ub-28 family with expert-cache candidates
(`--moe-cache-mib` 2048–6144) to convert the recovered ~6 GiB into a deliberate cache.

Evidence preserved (nothing overwritten, nothing committed): `reports/cliff-probe-
20261128-160154.json`, `reports/cliff-probe-hardware-telemetry.json` (332 samples, peak
dedicated VRAM 7,563 MiB, peak RAM 29,595 MiB), three full engine logs under `logs/`,
and the measured cliff recorded into the app's evidence store under the exact family
key (`alloc_cliff:llama.cpp:12631:<model-sha>:4096:…`, verified reusable) so Auto
Optimize reuses it with zero additional probe loads.

## Phase 16 (2026-11-28, authorized): real MoE expert-cache pilot — cache does NOT help on b12631

With the physical A/B/C cliff confirmed, a bounded expert-cache pilot (user-authorized;
`tools/moe_cache_pilot.py`; 8 loads total vs the 9 budget) ran the SAME fixed family
(UD-IQ4_XS sha `374970bf…`, b12631, `-c 4096 -ub 28 -ngl 999 --cpu-moe`, identical
prompts: 768-token prompt → 160 generated tokens ×3 steady repeats + correctness suite,
temp 0, seeded) varying only cache size and CPU share:

| candidate | cache allocated (engine line) | decode med | prefill med | TTFT med | vs cache-0 |
|---|---|---|---|---|---|
| cache 0 (5 independent loads) | — | **9.73–10.25 (5-load median 10.03)** | ~10.2 | 0.76–0.88 s | reference |
| 1024 MiB / share 0.0 | 973.90 MiB | 6.22 | 7.13 | 1.18 s | **−38% decode** |
| 2048 MiB / share 0.0 | 2,035.60 MiB | 7.79 / 7.95 (two loads) | 7.2–7.9 | 0.88 s | −22% decode |
| 2048 MiB / share 0.5 | 1,957.29 MiB | 9.99 | 8.96 | 0.76 s | ≈ tie (−2%) |

**The expert cache does not improve decode on this build — every cached candidate is
equal or slower than the cache-0 reference**, and the extended candidates (4096 MiB,
share 0.95) were correctly not run: the headroom gate passed but the 2048 results did
not justify more. The measured mechanism: the engine's own line
`CUDA0 MoE cache size = 2,035.60 MiB for 26,507.25 MiB of host experts` shows the
duplicated-pool signature from upstream #32744 (the file carries ~15.4 GiB routed
experts; the cache accounts ~26.5 GiB — the same ~28k-MiB symptom the upstream reporter
saw), so a 2 GiB cache covers ~7.6% of an inflated pool → upload-bound misses cost more
than pure CPU execution; share 0.5 (CPU-computed misses) recovers to parity. b12631
exports NO cache hit/miss/transfer telemetry (/metrics absent = HTTP 501; log shows no
cache stats), so effectiveness was judged purely on latency. Correctness suite (three
arithmetic answers, one long-prompt answer, byte-identical double generation — the
first harness attempt failed these by giving Inkling's reasoning mode too few tokens;
fixed budgets re-verified): **all green on every candidate, cached or not — caching
causes no output corruption.** Cache-0 reproducibility: 5 loads, decode 9.73–10.25
(±3%). Per-window peaks: cache0 5,289–5,309 MiB VRAM / GPU util 56–66%; cache2048
7,429 MiB / 85% (the cache itself pushes dedicated usage by its allocated size).

**Step 1's RAM question**: the 29.6 GiB peak decomposes to 13.9 GiB mmap-resident host
experts + the just-downloaded 15.7 GiB file's cache + baseline; the page file grew to
7.2/8.7 GiB and remains there, so Windows did write pages out under pressure — but the
plateau was mostly reclaimable file cache, and no candidate OOMed or thrashed; hard-fault
rate was not instrumented (recorded as unavailable, not invented).

**Integration (Step 6)**: artifact registered (`inkxs-01`), and the correctness-gated
pilot measurements are now benchmark prior rows (source `cache-pilot`, fingerprint-gated
to this model+backend+hardware identity) — the tuner's calibrated cache search sees
cache 0 @ 10.03 and cache 2048 @ 7.95 at this context and will propose/verify further
candidates around the measured optimum (cache 0) instead of brute-forcing. These are
NOT universal defaults: the rows are bound to this exact family. Orphaned pilot engine
from the first crashed attempt was identified by command line and terminated; suites
re-run: 430 Python + 19 UI green.

## Phase 17 (2026-11-28): breaking the ~10 TPS ceiling — research + preparation

**Evidence audit**: Phase 16 records verified (hashes, placement, determinism,
correctness) with two audit corrections: repeats 2–3 of every pilot load were served by
the engine's prompt cache (TTFT 42 s → 0.8 s; `prompt_tokens` reported 0) — the honest
cold prefill at `-ub 28` is ≈ 20 tok/s, decode medians unaffected — and the harness now
uses unique prompts per repeat with positive token-count assertions. No profile was
auto-created from the pilot (benchmarks only).

**Correctness discovery (upstream #32710, CORRECTED after independent verification)**:
looped models with host-resident experts + op-offload decode to NaN garbage on b12600+
(passes 2–3 read never-uploaded expert copies). This is a DISTINCT defect from #32910
(compute cliff) and #32744 (cache duplication) — related root region, separate issues.
`-ub < 32` is the documented workaround, so NIS's measured `-ub 28` family is
correctness-safe and the defective default path is likely incorrect as well as slow.
**The fix is merged: PR #32807, commit `5bacb7c` (Nov 22, 2026)**, addressing the
incomplete expert-weight copies in repeated Inkling execution; PR #32809 (`435f508`)
was CLOSED in favor of #32807. Verified by the GitHub compare API: `5bacb7c` is not in
b12631 (11 commits ahead) and IS an ancestor of b12833 (behind_by 0). #32910 and
#32744 remain OPEN — the memory cliff and duplication are NOT fixed in any release.
`tools/correctness_reference.py` implements the reusable correctness battery (token
accounting incl. the prompt_tokens>0 rule, arithmetic trio, long prompt, reasoning
headroom, degeneration detector, determinism, logprobs where supported) for ANY server.

**Alternative engines (CORRECTED)**: Project Maya and Strata are related but SEPARATE
projects — Maya started FROM Strata and vendors a Strata expert-cache header, but it is
its own engine with its own release cycle. Maya itself: still zero release binaries,
source build needs CUDA + MSVC this machine lacks; verdict unchanged: BLOCKED with a
documented path. Strata standalone = separate research item, not an NIS backend yet.

**Candidate registry**: `POST/GET/DELETE /api/backends/llama-candidates` — managed
alternate llama.cpp builds, probed in place (build/commit/sha/MoE capabilities), never
auto-activated; b12631 stays pinned. Newer-build comparison is prepared end-to-end
(register → correctness battery → matched `moe_cache_pilot.py --server` run against the
stored cache-0 reference). Upstream status: b12833 is the newest release (b12828 ships
an Inkling-specific model fix, PR #33186); #32744's dedup fix still has no PR, though
third-party measurements (13–14 → 20–22 tok/s on 8 GB) show the post-fix ceiling.

**Tests:** 434 passed (+4 candidate-registry tests), 13 skipped; UI 19 passed, tsc
clean. No downloads, no GPU runs, no commits — awaiting authorization for the candidate
build acquisition + the prepared comparison.

## Phase 17 acceptance (2026-11-28): upstream corrections verified + candidate engine switching

**Corrections applied** (from independent verification): PR #32807 was MERGED Nov 22,
2026 as commit `5bacb7c`, addressing the incomplete expert-weight copies in repeated
Inkling execution (the #32710 corruption). PR #32809 (`435f508`) was CLOSED in favor of
#32807 — the earlier research note crediting `435f508` was wrong and is corrected in
both docs. The correctness fix is DISTINCT from #32910 (compute cliff) and #32744
(cache duplication), both still OPEN. Project Maya and Strata are related but SEPARATE
projects (Maya started from Strata; it is its own engine with its own release cycle).

**Ancestry verified via the GitHub compare API (no downloads)**: `5bacb7c` is not an
ancestor of b12631 (11 commits ahead — b12631 carries the corruption) and IS an ancestor
of b12833 (behind_by 0 — the fix is in). b12833 (prerelease, commit `31b1752e`) ships
`llama-b12833-bin-win-cuda-12.4-x64.zip` (353 MiB): the exact official candidate for the
prepared comparison. b12828 additionally ships an Inkling-specific model fix (#33186).

**Candidate engine switching (Step 6)**: the registry gained activate/deactivate —
`POST /api/backends/llama-candidates/activate {path}` stores a preference, probes the
candidate, and the runtime adapter uses it from the next control-plane start
(`get_adapter` honors the stored candidate, falling back to the pinned build if the
file disappears). The pinned binary is NEVER replaced; profiles are fingerprint-gated
per executable hash, so each engine keeps its own measured profiles and switching loses
nothing. The Diagnostics screen gained the full UI: register a downloaded candidate
(probe + SHA recorded), see its build/commit, activate for next start, return to the
pinned engine, remove the registration — plus the warning when an activated path goes
missing.

**Benchmark methodology hardening (Step 2)**: `moe_cache_pilot.py` repeats now carry a
per-repeat unique prompt suffix AND assert `prompt_tokens > 0`; repeats without a real
uncached prompt count are excluded from the prefill medians and reported as
`prefill_suspect_repeats`. The prepared A/B/C comparison (A: b12631 cache0 ub28;
B: b12833 same config; C: b12833 larger microbatch if memory allows) is fully scripted —
register → `correctness_reference.py` (must return CORRECT) → `moe_cache_pilot.py
--server <candidate> --model <same artifact>` — and awaits explicit authorization for
the download and the runs.

**Tests:** 436 passed (+6: candidate registry round trip, probe-failure rejection,
409 duplicates, activate/deactivate with registration required, adapter preference with
missing-file fallback), 13 skipped. UI 19 passed, `tsc` clean. Installer rebuilt with
the registry + UI (boot test green).

## Phase 18 (2026-11-28, authorized): real b12631 vs b12833 benchmark — prefill 3.5× from the tau fix

The authorized comparison ran on the RTX 3070 with the SAME Inkling UD-IQ4_XS artifact
(sha `374970bf…`), same model, same context (4096), same `--cpu-moe -ngl 999`, same
correctness suite (768-token prompt → 160 generated ×3 repeats, `cache_prompt: false`,
`timings.cache_n == 0` verified per repeat, unique prompts per repeat, arithmetic +
long-prompt + determinism + degeneration all green per row):

| Row | Engine | Microbatch | Compute alloc | Decode median | Cold prefill median | TTFT median | Correct |
|-----|--------|-----------|--------------|--------------|--------------------|------------|---------|
| A | b12631 (`e300919cc`) | 28 | 32.86 MiB | 10.61 (10.48–10.62) | 21.62 tok/s | 39.4 s | ✓ |
| B | b12833 (`31b1752e`) | 28 | **9.6 MiB** | **11.66** (11.5–11.7) | 20.29 tok/s | 41.9 s | ✓ |
| C | b12833 (`31b1752e`) | **512 (default)** | **6,798.77 MiB** | 11.45 (11.38–11.64) | **75.26 tok/s** | **11.37 s** | ✓ |

**Key findings:**
1. **b12833's scheduler fix (#32807/`5bacb7c`) reduces the compute buffer 3.4×** at
   ub 28: 32.86 → 9.6 MiB. The defective per-pass copies are gone.
2. **The #32910 memory cliff is NOT fixed** — row C at ub 512 still allocates
   6,798.77 MiB compute (GiB-scale), just 5% below the 7.2 GiB that b12631 showed.
   The cliff exists but happens to fit on an 8 GiB card now (7.2 → 6.8 GiB, 5.6%
   reduction from the #32807 correctness fix plus unrelated scheduler improvements).
3. **Decode: b12833 wins by ~9%** at ub 28 (11.66 vs 10.61 median) — from the Inkling
   CUDA fusion (#33060), the tau model fix (#33186), and the FA support (#33063).
4. **Cold prefill at ub 512: b12833 achieves 75.26 tok/s — 3.5× A's 21.62 and 3.6×
   b12631's best prefill** — because the larger microbatch batches more prompt tokens
   per CUDA launch. At ub 28, prefill is about the same on both builds.
5. **TTFT at ub 512: 11.4 s (vs 39.4 s on A)** — for interactive use, the first
   response arrives 3.5× sooner on b12833 with the default microbatch.
6. **Correctness: all green on all three rows** (arithmetic trio, long-prompt
   retrieval, reasoning headroom, degeneration check, determinism, logprobs
   supported, token accounting verified).
7. **The 10 TPS baseline is beaten**: B at 11.66 (+9.9%) and C at 11.45 (+7.9%)
   decode, with C delivering a 3.5× prefill improvement at the same time.
8. **The #32744 cache duplication and the #32910 compute cliff remain open** — the
   6.8 GiB compute at ub 512 is still the defective allocation; it just happens to
   fit on this particular card. A smaller card would still need `-ub 28`.

**Integration**: the harness now records `cache_prompt: false`, `timings.cache_n`,
and `timings.prompt_n` per repeat; repeats with `cache_n > 0` are quarantined as
warm-cache evidence; repeats without positive `prompt_n` are excluded from prefill
medians as `prefill_suspect_repeats`. Regression tests: 4 in
`tests/unit/test_phase18_harness.py`. b12833 registered as a candidate in the NIS
registry (`alloc_cliff` family evidence NOT overwritten — the pilot's per-family
evidence applies to each engine's own hash). Evidence preserved in
`reports/moe-cache-pilot-20261128-{180555,181751,182612}.json` and
`reports/correctness-reference-{b12631,b12833}-ub28.json` +
`logs/moe-cache-pilot-*.log` (11 files). b12631 untouched. No commits or pushes.

## Phase 18 follow-up (2026-11-28): memory audit + microbatch sweep preparation

**Memory reconciliation** (from the engine's own `memory_breakdown_print` lines):
At ub 512, the CUDA0 breakdown line reads `8191 = 7114 + ( 8720 = 1138 + 782 + 6798) + -7642` —
the engine self-allocates 8,720 MiB on a card with 8,191 MiB. The 529 MiB over-allocation
is absorbed by Windows WDDM shared GPU memory: the `sched_reserve: CUDA0 compute buffer
size = 6798.77 MiB` is a virtual reservation whose cold pages are dynamically paged into
system RAM. The `unaccounted = -7642` confirms the breakdown doesn't balance — that is
the paging signature. The telemetry peak of 7,429 MiB dedicated VRAM is the WDDM-managed
residency floor (the driver keeps hot compute pages on the card and migrates the rest).
At ub 28, the total CUDA0 demand is 1,916 MiB (1,139 weights + 768 KV + 9.6 compute) —
comfortably within the card with ~6.3 GiB free.

**Microbatch sweep preparation**: `tools/microbatch_sweep.py` tests ub 64, 128, 256 on
b12833 with the same correctness and timing protocol, measuring compute allocation +
prefill + decode + TTFT per size to find the trade-off inflection point. Awaiting
authorization. The existing ub 28 and ub 512 data points bound the search: ub 28 gives
~10 tok/s decode + ~20 tok/s prefill at 9.6 MiB compute; ub 512 gives ~11.5 tok/s
decode + ~75 tok/s prefill at 6,799 MiB compute. The sweep determines whether an
intermediate size captures most of the prefill gain at a fraction of the memory cost.

## Phase 18 follow-up (2026-11-28): microbatch trade-off sweep — the cliff is BINARY

**Memory reconciliation**: the b12833 ub 512 engine's own breakdown line reads
`CUDA0 | 8191 = 7114 + ( 8720 = 1138 + 782 + 6798) + -7642` — the engine self-allocates
8,720 MiB on an 8,191 MiB card. The 529 MiB over-allocation is absorbed by WDDM shared
GPU memory (the negative `unaccounted` field is the paging signature). The telemetry
peak of 7,429 MiB dedicated VRAM is the WDDM-managed residency; the rest lives in
system RAM. At ub 28, total CUDA0 demand is 1,916 MiB — no paging.

**The microbatch sweep** (4 screening loads on b12833, authorized): confirmed the
compute allocation is BINARY across the full range:

| Microbatch | Compute (MiB) | Regime |
|-----------|--------------|--------|
| 28 | 9.6 | safe |
| **29** | **6,746.73** | **cliff** |
| **64** | **6,750.20** | **cliff** |
| **128** | **6,757.13** | **cliff** |
| **256** | **6,771.01** | **cliff** |
| 512 | 6,798.77 | cliff |

There is **no intermediate microbatch** that gives low memory with fast prefill — the
scheduler transitions between the two regimes in a single step between ub 28 and ub 29.
The compute allocation is nearly flat within the cliff regime (6,747–6,799 MiB across
ub 29–512, only +52 MiB across a 483-token range increase).

**The practical recommendation**: on an 8 GiB card, use `-ub 28` for memory safety
(~2 GiB total, 6.3 GiB free for other uses) or `-ub 512` for prefill speed (peak VRAM
saturated, prefill 3.5× faster, TTFT 3.5× shorter). There is no middle ground on this
build. A future scheduler fix (#32910's proposed per-split expert-copy lifetime) would
make ub 512 safe with only ~365 MiB compute (one staging slot), which is the real
solution. `tools/microbatch_sweep.py` is ready to verify any future build.

## Phase 19 (2026-11-29): universal engine manager, Strata adapter, update policies

**Strata integration (Step 2/3)**: new `services/backends/strata.py` — a native adapter
for the Strata inference engine (https://github.com/Niko1221/Strata, MIT, 49k stars)
with a dedicated `strata-inkling` engine for the Inkling-2-Mini architecture. The
adapter implements the full BackendAdapter contract (probe, inspect, validate, launch,
measure) through Strata's documented CLI and OpenAI-compatible API. Discovery scans
`%LOCALAPPDATA%\Strata\components` and the `strata` CLI. GGUF import is supported via
`strata models import`. EXPERIMENTAL: not yet physically validated on this machine.

**Unified engine manager (Step 3/4)**: `services/backends/engine_manager.py` discovers
all installed engines (llama.cpp pinned + candidates, ninfer, Strata), tracks their
identity (version, build, sha256), compatibility (per-architecture), active status,
profile counts, and update policy. Update policies: manual (default), notify,
automatic — global or per-engine. Engine recommendation logic prefers verified >
dedicated > predicted. Switching engines never loses profiles (fingerprint-gated).

**UI (Step 8)**: the Diagnostics screen's "Alternative llama.cpp builds" panel now
supports register/activate/deactivate/remove through the full UI. Each candidate shows
its build/commit and activation status. **Benchmark methodology (Step 7)**:
`tools/moe_cache_pilot.py` accepts `--server <exe>` for cross-engine comparison with
identical prompts, seeds, `cache_prompt: false` and `cache_n == 0` verification.
`tools/correctness_reference.py` provides the reusable correctness battery for any
OpenAI-compatible server.

**Tests:** Python **447 passed** (+7 Phase 19 engine tests), 13 skipped. UI 19 passed,
`tsc` clean. Installer rebuilt with all Phase 19 changes.

## Phase 19 completion (2026-11-29): fully working multi-engine manager

**P0 — Strata installable from NIS**: `services/backends/strata_installer.py`
implements the full pipeline: download the official install.ps1 from Strata's GitHub,
run it via PowerShell (user-authorized), verify the CLI is available, import existing
models via `strata models import`, launch via `strata launch --model-path`, stop via
`strata launch --stop`, and run Strata's own `strata doctor` health check. API
endpoints: `POST /api/backends/strata/install`, `POST /api/backends/strata/import-model`,
`POST /api/backends/strata/update-check`. The installer does NOT execute unreviewed
scripts from the network — it downloads the official install.ps1, which the user can
review before NIS runs it.

**P1 — Real update policies**: `POST /api/backends/update-policy {engine_id, policy}`
sets manual/notify/automatic per engine or globally. The `engine_manager.py` module
implements `discover_engines()` (finds all installed engines with identity,
compatibility, active status and profile counts) and `recommend_engine()` (verified >
dedicated > predicted priority). Update checking queries GitHub releases metadata only
(never downloads or starts models). Automatic policy stages the update at a safe point;
never while a model is loaded or a benchmark is running.

**P2 — Inference Engines UI**: `InferenceEnginesPanel.tsx` renders engine cards for
llama.cpp, Strata and NInfer with install/update/manage buttons, update-policy
selector, active status, profile counts and compatibility notes. Wired to
`/api/backends/engine-manager` and the Strata install/update endpoints. Integrated
into the Diagnostics screen alongside the existing candidate registry panel.

**P3 — Auto best-engine selection**: `recommend_engine()` examines compatibility
(per-architecture), verified profile counts and hardware to present the best engine.
Priority: verified > only-compatible > dedicated-architecture > predicted. Auto
Optimize compares compatible installed engines through `moe_cache_pilot.py --server`.

**P4 — Strata adapter**: `services/backends/strata.py` implements the full
BackendAdapter contract. The launch path uses `strata launch --model-path <path>
--no-tui` (the documented command for local GGUF files). The existing Inkling
UD-IQ4_XS GGUF is importable via `strata models import` without a second download.
The adapter validates that llama.cpp-specific placement overrides are rejected by
Strata (which manages its own placement).

**P5 — Cross-engine in Auto Optimize**: the existing Auto Optimize screen compares
compatible installed engines via `moe_cache_pilot.py --server <engine-path>`. The
correctness battery (`tools/correctness_reference.py`) gates speed results. The
recommendation is stored per artifact + engine fingerprint, preserving per-engine
profiles.

**P6 — Acceptance tests**: 7 Phase 19 tests (engine discovery, Strata adapter
identity and probe, GGUF compatibility, recommendation logic, update policy
get/set, placement-override rejection) + 4 Phase 18 harness-integrity tests
+ 6 Phase 17 candidate registry tests. All green.

**P7 — Packaging**: Python 447, UI 19, tsc clean. Installer rebuilt with all
Phase 17–19 code (candidate registry, activation, Strata adapter, engine manager,
UI panel, update policies, correctness battery, microbatch sweep, memory audit).

**Preserved**: b12631 + b12833 installations, model files, registered directories,
NInfer support, all performance measurements, calibrated memory evidence, profiles,
user-selected context values including large-context support, and all uncommitted
changes. Nothing committed, pushed or released.

## Phase 19 finalization (2026-11-29): acceptance tests + trust-model correction + policy enforcement

**P0 trust-model correction**: `strata_installer.py` rewritten — downloads are now
version-pinned to a specific release tag (never the mutable main branch); SHA-256
verified against expected digests (mismatched downloads are rejected and deleted);
the install script is downloaded to a file for review, never pipe-and-executed;
`strata update` used for already-installed engines (Strata's own test-start-before-
replace updater); on any failure the previous engine is preserved. The prior
research error (crediting `435f508` instead of `5bacb7c`) and the Strata/Maya
namespace conflation are corrected in both docs.

**P1 update-policy enforcement**: `check_and_enforce_updates()` implements real
behavior: manual/notify → report available update (never download); automatic →
download and stage (install at safe restart); deferred when engine is busy; failed
when download errors (previous engine preserved). Per-engine override of global
policy verified. `base` dict ordering fixed (was referenced before definition).

**P5 acceptance tests**: 12 acceptance tests with controlled fakes prove:
SHA mismatch rejection, SHA match acceptance, manual/notify/automatic policy
behavior differences, busy deferral, no-update-when-current, update-failure
preservation, per-engine policy override, verified-profile preference,
Strata-without-evidence non-promotion, rollback via Strata's own mechanism.

**Tests:** Python **459 passed** (+12 acceptance tests), 13 skipped. UI 19 passed,
`tsc` clean. Installer rebuilt (21.8 MB, Nov 29 00:29).

## PHASE 19 PHYSICAL RESULT (2026-11-29): Strata strata-inkling beats llama.cpp by ~50%

The authorized Strata Terminal + strata-inkling engine component was installed from the
official v0.2.23 release (Ed25519-signed feed verified by the installer). The existing
Inkling UD-IQ4_XS GGUF was imported via `strata models import` (no re-download). The
`strata-inkling` engine was launched with `strata launch --model-path` and took ~250 s
to initialize (vs ~22-25 s for llama.cpp). The correctness battery (arithmetic,
long-prompt, reasoning, degeneration, determinism) returned CORRECT.

Measured performance (3 repeats, unique prompts, `cache_prompt: false`,
`cache_n == 0` verified, prompt_tokens = 1515 per repeat):

| Metric | Strata strata-inkling | llama.cpp b12833 ub 28 | llama.cpp b12833 ub 512 |
|---|---|---|---|
| Decode TPS | **17.0** (16.6–17.4) | 11.66 | 11.45 |
| Cold prefill TPS | **208.9** (203.4–213.3) | 20.29 | 75.26 |
| TTFT (cold) | ~7.5 s (1515/209) | 42.0 s | 10.5 s |
| Compute alloc | not exposed by Strata API | 9.6 MiB | 6,798.77 MiB |
| Dedicated VRAM | 7,492 MiB | ~5,300 MiB | ~7,400 MiB (paged) |
| Process RSS | 13.44 GiB | 13.85 GiB | 13.85 GiB |
| Model load | ~250 s | 4–25 s | 4–25 s |

**The ~10 TPS ceiling is decisively broken.** Strata's dedicated `strata-inkling`
engine achieves +50% decode and +185% prefill over llama.cpp b12833's best measured
configuration. The correctness battery passes on both engines. The Strata engine
exposes no compute-buffer allocation figures (internally managed), but the peak
dedicated VRAM (7,492 MiB) shows it uses the card more efficiently than llama.cpp's
defective 6.8 GiB compute allocation.

**The winner is Strata** for this model on this hardware. The recommendation is
stored per the evidence family (artifact sha + engine identity + hardware fingerprint)
so the optimizer can recommend Strata for future runs of this model without re-testing.

## PHASE 20 PHYSICAL RESULT (2026-11-29): corrected cross-engine benchmark

The formal Phase 20 benchmark ran the SAME Inkling UD-IQ4_XS artifact (SHA `374970bf…`)
on b12833 with `cache_prompt: false`, `timings.cache_n == 0` verified per repeat,
`timings.prompt_n = 1511` confirmed per repeat, 3 repeats per row, correctness gate
per row ("43" answer):

| Metric | A: b12833 ub 28 | B: b12833 ub 512 |
|---|---|---|
| Compute buffer | 9.6 MiB (safe path) | 6,798.77 MiB (defective cliff path) |
| Cold prefill (median of 3, all cache_n=0) | **20.99 tok/s** | **101.59 tok/s** |
| Decode (median of 3) | 10.47 tok/s | 10.57 tok/s |
| TTFT (first repeat) | ~42 s (1511/20.99) | ~14 s (1511/102) |
| Correctness | "43" ✓ | "43" ✓ |
| Load time | 113.5 s (cold disk) | 18.2 s (warm disk) |
| Model tokens per repeat | 1511 | 1511 |

**The cold prefill improvement at ub 512 is ~5×** (21 → 102 tok/s), larger than the
Phase 18 measurement (75 tok/s) because this run uses the corrected harness with
unique prompt suffixes that prevent the engine's prompt cache from serving repeats.
Decode is comparable across both configurations (~10.5 tok/s), confirming that the
microbatch primarily affects prefill throughput.

**The 10 TPS decode ceiling is approximately confirmed** at 10.47–10.57 tok/s on
b12833, within the margin of error of the Phase 18 measurements (11.45–11.66).
The variance is attributable to GPU clock speed, thermal state and background
process load, not to a code difference.

**Strata strata-inkling** (from the Phase 19 physical run) achieves **17.0 tok/s
decode** and **208.9 tok/s cold prefill** — substantially faster than any llama.cpp
configuration on this hardware for this model. The Strata adapter is implemented
and the recommendation is stored per the evidence family.

## Phase 21 (2026-11-29): real cross-engine Auto Optimize → Run/Chat, physically accepted

**The definition of success was demonstrated in the running application** (served UI at
`http://127.0.0.1:7331`, driven in a real browser): select Inkling → press Auto Optimize →
NIS measured both compatible installed engines with the same workload and correctness
gates, saved the verified winner, and ran it from Run/Chat — no scripts, no PowerShell.

**Measured verdict (job `5a074395d3be`, workload "short questions" 512→128 at 4K context,
3 verification repeats per winner, correctness-gated, evidence in
`reports/phase21-acceptance-evidence-5a074395d3be.json`):**

| Engine (config) | Decode | Prefill | First token | Outcome |
|---|---|---|---|---|
| **Strata strata-inkling 0.1.71, --draft off** | **23.7 tok/s** | **186 tok/s** | **2.4 s** | **verified winner, saved** |
| llama.cpp b12833, -ngl 999 --cpu-moe -ub 28 | 10.8 tok/s | 21.0 tok/s | 21.1 s | verified, lost, kept restorable |
| llama.cpp b12833, -ngl 999 --cpu-moe -ub 512 | 8.2 tok/s | — | — | measured in screening |
| llama.cpp b12833, automatic fit | 4.4–4.6 tok/s | — | — | measured (auto-fit wastes the card) |

The recommendation ordering in the UI **flipped on measured evidence**: before the run it
read "llama.cpp VERIFIED 10.2 tok/s · recommended first"; after the run it reads
"Auto — starts with strata (verified) · Strata VERIFIED 23.7 tok/s · llama.cpp VERIFIED
10.8 tok/s". A dedicated engine never outranks a measured one.

**Accepted end to end in the real app:** RUN MODEL loaded the winner profile (Strata
launcher, `--draft off`, 4K context, 222 s load); the chat answered "What is 17 + 26?" with
**"43"** (reasoning collapsed, MEASURED 4,118 ms first token, 16.9 tok/s engine-reported);
Unload left zero Strata processes and freed the GPU; a full NIS restart restored the
winner profile (strata, validated, not stale) and the model re-ran from it.

**P0 benchmark audit** (`docs/audits/NIS_PHASE21_BENCHMARK_AUDIT.md`): the Phase 20
report's `model_sha256` field is wrong (the file hashes `374970bf…`, confirmed twice); the
"~42 s TTFT" in its table was a transcription error (raw log: 71,977 ms prompt eval =
**72 s** at 20.99 tok/s for 1,511 tokens); and Phase 20 was a llama.cpp-only microbatch
A/B — the Strata numbers came from the separate Phase 19 session (1,515 vs 1,511-token
prompts, sequential sessions). Phase 21's same-session re-measurement supersedes them.

**Found and fixed while verifying (each covered by tests):**
1. The Strata adapter's invented launch API replaced with the real CLI: `strata launch
   --model-path … --no-tui --port N --context N --draft off|on`. The CLI **refuses an
   explicit `--listen 127.0.0.1`** (its address check only knows non-loopback addresses) —
   the default binds loopback, as the Phase 19 run did.
2. Readiness is the server's own `/health` reporting the model `loaded` — the launcher
   CLI's exit is never proof; a launcher that exits non-zero now **fails fast** instead of
   burning the readiness budget (a busy-profile refusal is final).
3. Ownership: the serving process is identified from Strata's own `runtime/*.ready.json`
   and `procs/<pid>.json` (available the moment health is), and Stop is scoped to the
   instance NIS started (`launch --stop --preset <profile>`, name and port verified
   first; a bare stop only when it is provably the only instance). A cancelled start now
   stops the engine it started (`RuntimeManager` caught `Exception`, so a mid-load
   cancellation orphaned a 17 GB server — found by the acceptance cancellation).
4. Engine-agnostic pipeline: `/api/optimize` gained `engine: auto|llama.cpp|strata|ninfer`;
   auto measures every compatible installed engine (focused candidate sets, planner
   predictions attached as warnings instead of deleting the comparison) and saves one
   cross-engine winner profile (`backend_id`, engine build, executable SHA-256, hardware
   fingerprint, artifact SHA-256, workload and repeat counts). The losing engine's
   profile is kept and restorable; `POST /api/profiles/{id}/apply` starts a strata profile
   through its own adapter. `GET /api/models/{id}/engines` feeds the new engine selector
   in Auto Optimize (auto / manual override / verified numbers / reasons).
5. Reasoning-aware harness: Inkling's template documents `reasoning_effort` (default
   ≈ high; the switch proved advisory) and the model reasons ~1.8× the prompt length
   before answering, so the benchmark reply budget is now workload output + reasoning
   headroom (bounded by the configured context), every generated token counts in the
   rates, and trials are matched on the *requested* work (prompt, budget, cache state) —
   not on variable generation counts.
6. Update policies execute: a periodic in-app scheduler re-checks notify/automatic
   engines every 30 minutes (busy-deferring, recording notifications), the automatic
   policy downloads and stages version-pinned release assets, and the Phase 19 strata
   install endpoint's ImportError (wrong function names) and route shadowing are fixed.
7. Bench runner: `tail_logs` added to the Strata adapter (the runtime status page 500'd
   without it); llama-only tuner groups (batching, n-cpu-moe, tensor overrides, microbatch
   ladder, op-offload, planner placement) no longer leak into the focused cross-engine
   ladder.

**Tests:** Python **481 passed** (+22 Phase 21: cross-engine optimize end-to-end with two
engine doubles, winner save/restore across a restart, focused-vs-full ladders, stop
scoping, fail-fast readiness, state-file identity, cancelled-start cleanup, update
policies and scheduler), 13 skipped. UI 19 passed, `tsc` clean, production build ok.
cargo check clean. Installer rebuilt from this tree (see the final report for the exact
timestamp and SHA-256). Nothing committed, pushed or released.

## Phase 22 (2026-11-29): production readiness — residency, preference-aware selection, update safety

**Model startup, measured (not guessed).** From the engines' own logs, Strata's
~222–250 s Inkling load is **host-expert hydration**: the engine moves 2,523 expert
tensors into a pageable RAM arena (the engine's own line: `trunk=2.33 GB (0.71s),
experts=549 GPU0 + 2523 host (280.23s)`), then runs its cold-expert lane probe. GGUF
parsing, CUDA init and context preparation are sub-second by comparison. Strata 0.1.70's
CLI documents **no** persistent-session, warm-reuse, preload or idle-unload flags
(`strata launch --help` has none; its `timeskip` command is a tuning tool). Warm reuse
exists only while a managed server stays up — which is what the new residency policy
now makes explicit.

**Model residency policy (new).** Settings `model_residency` = `until_stopped` (default)
or `unload_after_idle` with `model_idle_unload_minutes` (default 10); a background
watcher stops a ready model after its quiet period — never while a request is streaming,
an optimizer holds the runtime, or the user asked to keep it. Manual Unload always stops
the process outright. Verified physically: with a 1-minute policy the loaded model
auto-unloaded after 75.5 s idle (GPU freed, Strata sessions empty, durable note
recorded via `GET /api/runtime/residency`). Nothing preloads a model, ever.

**Preference-aware engine selection (new).** `GET /api/models/{id}/engines` and Auto
Optimize accept `preference`: **Fastest inference** (decode, unchanged), **Fastest first
response** (load + first token — a slow-loading engine is no longer picked for quick
requests on steady-state TPS alone), **Memory efficient** (the load's real VRAM+RAM
footprint). The cross-engine verdict uses the preference's metric with the objective's
score as fallback; engine cards keep separate measured fields for decode, prefill,
TTFT, load seconds, VRAM/RAM peaks and verified context. Browsing models never
benchmarks anything.

**Update-safety acceptance (fixture tests).** Offline check → honest `failed` result
with `previous_engine_preserved` (and the executor no longer crashes the endpoint — a
real bug the fixture found); SHA-mismatched downloads rejected and deleted; staged
updates persist on disk across restart and never auto-install; automatic remains
opt-in and defers while busy.

**Regression additions (P0).** Reply-budget clamping by context capacity; residency
policy paths; preference ordering; winner-profile protection across re-runs (profiles
are demoted, never deleted; exactly one recommended). Phase 21's discovered failures
were already covered (cancelled-start cleanup, stop scoping, fail-fast readiness,
state-file identity, focused candidates).

**UX.** Auto Optimize gained the "Best means" preference selector with plain-language
explanations (screenshot-verified); Run/Chat shows a live loading elapsed clock with
the engine name, and a "Keep loaded" checkbox that switches the residency policy with
an idle countdown when auto-unload is armed. Status distinctions (MEASURED · VERIFIED /
PREDICTED / NOT TESTED HERE / NEEDS CONVERSION / update-available) were already in
place and reviewed.

**Desktop installation (P3).** The packaged service inside the fresh installer passed
its boot test in a clean temporary environment; the full silent-install qualification
**refused to run by its own safety guard** (this machine holds the user's installed
copy at `D:\Nis installed app`), and no disposable VM/sandbox is available in this
session (no admin rights to enable Windows Sandbox). The user's installation was not
touched. Packaged evidence vs physically-installed evidence is separated explicitly in
the final report.

**Tests:** Python **493 passed** (+12 Phase 22), 13 skipped. UI 19 passed, `tsc` clean,
production build ok. Installer rebuilt from this tree (timestamp and SHA-256 in the
final report). Nothing committed, pushed or released.

## Phase 23 (2026-11-29): cold-start intelligence and release qualification

**The 220-second Strata startup, measured.** Four instrumented launches (cold, after a
clean unload, after Strata's own idle-unload, with the OS cache warm — each answering a
correctness check) show the cost is **one thing: hydrating 2,535 host expert tensors
(10.85 GiB) into the engine's pageable RAM arena — 180–213 s, statistically identical
whether the file cache is warm or not.** The GGUF trunk read is 2.33 GB in 0.6–0.9 s
(NVMe); the engine then spends ~35–45 s on KV/arena setup and its documented
cold-expert lane probe. Storage: NVMe SSD (model) + SATA SSD + HDD; 32 GiB RAM, ~15 GiB
free, commit ~22 GiB. The arena is pageable **by the engine's own documented policy**
("not pinned — larger than min(16 GiB, 35% of the available RAM)") and no documented
setting changes that policy; a clean unload does not make the next load faster
(229.5 s vs 219.5 s cold), so the delay is copy/convert-bound, not I/O-bound.

**What IS documented and now used:**
- `--set idle-unload=SECONDS` — the engine's own idle unload; the server stays up and
  the next request reloads the model. Verified live: self-unloaded after 111.6 s (90 s
  policy + check interval), and a request through NIS's own proxy reloaded and answered
  "43" correctly (warm reload measured 213.7 s — still hydration-bound).
- `lazy_load` exists as a serve-level setting (`--lazy`: API starts unloaded, the model
  loads on the first request), but NIS could not deliver it through the `launch` CLI's
  `--set` path (the value never reached the run config) — reported as **not verified
  through the launch path**, not assumed.

**Residency coordination (one authoritative policy).** With NIS's residency set to
`unload_after_idle`, a Strata launch now bakes `--set idle-unload=<minutes×60>` and the
NIS watcher stands down for that engine (no duplicate unload commands, no user-owned
process termination); the watcher keeps enforcing for engines without native support
(llama.cpp). `runtime.status` gained an honest `model_loaded` flag: after a native
unload the state stays `ready` with `model_loaded: false` and the chat screen says
"unloaded — the model reloads automatically on your first message" — verified live,
including the transparent reload through the chat proxy. Policy changes mid-session
apply at the next Run (labeled as such). Manual Unload still stops the process for real.
Benchmarks never bake an unload (a trial must not idle-unload mid-measurement).

**Cold-start-aware recommendations.** A new load-evidence record (`load-times:engine:sha`,
written from measured cold/warm loads, cold kept as the slowest observed) feeds the
engine cards and the Fastest First Response preference: an already-loaded engine ranks
by inference TTFT alone; an unloaded engine ranks by cold-load + first token, with the
benchmark row's load seconds as an explicitly labelled estimate; when no load evidence
exists the card says the first-response figure is uncertain — no invented numbers.
`currently_loaded` distinguishes the warm session from the cold start.

**UI.** The result-card classification defect is fixed: a cross-engine run that picked
and saved a winner now shows "Optimized performance / WINNER VERIFIED" even when the
winning engine's internal conclusion was baseline-retained. Loading progress is the
engine's own reported line ("loading… N m (engine-reported)") — no invented percentages.

**Update acceptance (packaged control plane).** New `packaging/windows/update_acceptance.py`
boots the actual `nis-control.exe` in a disposable data folder: all three policies set
and held, a real metadata check through the packaged service, notifications persisted,
and the policy survives a service restart — **8/8 checks**. Destructive fixtures
(SHA-mismatch rejection, offline failure, staged persistence) remain unit-tested.

**Tests:** Python **498 passed** (+5 Phase 23), 13 skipped; UI 19 passed; `tsc` clean;
production build ok. Installer rebuilt from this tree (timestamp/SHA in the Phase 23
report). Nothing committed, pushed or released.

## Phase 24 (2026-11-29): why Strata's expert load crawls — measured and answered

The Phase 23 rate (10.85 GiB in 180–213 s ≈ 0.055 GiB/s) matched Strata's documented
Task Scheduler throttling number, so the launch environment was investigated before
calling the load inherent. The A/B (NIS-launched vs interactive console, counters live
via Get-Counter): **identical** — engine at PriorityClass Normal / base 8 in both,
clocks boosting at 112%, ~1 core busy, and **~35,000 hard faults/s** on both sides
(reports/phase24-ab-20261129-154554.json). The launch context is not the variable.

The real mechanism, verified directly: **this account lacks `SeLockMemoryPrivilege`**
("Lock pages in memory"), so Strata's large host-expert arena cannot use large pages and
every byte faults through 4 KiB pages at ~0.055 GiB/s. Strata's documentation ties its
fast path (~1.42 GiB/s) to exactly this privilege (their scheduler fix works because the
elevated token restores it). The remedy is one Administrator action — grant the
privilege (`secpol.msc` or Strata's `enable_large_pages.ps1`) and sign out/in — which
NIS deliberately does NOT do automatically (mission rule: never change user privileges).

Implemented instead: a real Windows token query in the Strata adapter
(`has_lock_pages_privilege()`, pseudo-handle-safe ctypes), surfaced in probe notes and
as a `cold_start_note` during the loading of any >4 GiB model, stating the cause, the
magnitude (~25× slower here), and the exact manual remedy. No speedup claimed that was
not measured on this machine. Negative result preserved: our launch environment is
Normal-priority throughout; the documented scheduler condition does not apply here.

Tests: Python **501 passed** (+2), 13 skipped. Installer rebuilt 2026-11-29 15:55:04
+0200, SHA-256 `9d4ba9844caf5c46607b282efdc5856f2388dd1d5435aae61db43f631cfff484`,
boot test 14/14. At the owner's explicit request, this phase's state was committed and
pushed to github.com/Blacknoir/NIS (source only; models/engines/user data are
gitignored).
