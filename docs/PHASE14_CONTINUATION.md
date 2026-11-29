# Phase 14 — Continuation ledger

**Session:** 2026-11-27 (resumed after an interrupted session; this file replaces "another giant audit").
**Rule of the session:** recover state from evidence, fix demonstrated defects, keep every suite green, leave exact next steps here.

## State on resume (verified, not assumed)

- Working tree: ~91 uncommitted files (intentional; nothing committed or pushed all phase).
- Audit docs in `docs/audits/` (written 21:46–22:04) — `NIS_PRIORITIZED_IMPROVEMENTS.md` is the ranked ledger. Its items 1–9 marked repaired were spot-checked in code and confirmed present (7zr in the PyInstaller spec, planner-driven `build_plan`, salted `concurrent_suite`, `optimizer_repeats` table + `runner.record_repeat` hook, atomic `db.transaction()` publication, KV host/device split, `_persist_trial` job tagging, Discover progressive batches).
- Baseline on resume: **357 Python tests passed, 19 UI logic tests passed, tsc clean, build clean**.

## Completed this session

| Area | Work | Tests |
|---|---|---|
| P1 planner robustness (audit "further work" P1) | `attention_slots` + `architecture_summary` now validate every declared dimension through `_bounded_int` (`services/performance/memory_plan.py`, bound `MAX_MODEL_BLOCKS = 4096` lives in `services/models/gguf.py`). A corrupt/hostile header (block_count 3,000,000, negative, junk type) is reported as **missing metadata → UNKNOWN**, never expanded and never a 500. `plan_for` also catches `ValueError`. | `test_a_corrupt_block_count_is_bounded_never_expanded`, `test_junk_kv_dimensions_are_rejected_without_raising`, `test_bounded_int_rejects_bools_directly`, `test_a_genuine_model_geometry_is_unchanged_by_the_bound` |
| P1 runtime reservation (audit "further work" P1) | `runtime_start` re-checks `require_runtime_available()` **after** the planning await, so an exclusive job claiming the runtime mid-planning yields 409 instead of racing a model load. | `test_runtime_start_rechecks_availability_after_planning` |
| P2 calibration efficiency | `PreflightService.references()` reads each model file's header once per call (cache by lower-cased path) instead of once per benchmark row. | covered by existing preflight tests (194 passed after change) |
| P4 packaging | Installer rebuilt from the repaired tree (PyInstaller + boot test + cargo + NSIS) and qualified with `packaging/windows/install_qualification.py` in an isolated environment (see qualification results below). | see below |
| continuity | `docs/PHASE14_CONTINUATION.md` (this file) created and updated. | — |

## Verification (this session)

| Suite | Result |
|---|---|
| `pytest` full | **369 passed** (concurrency-semantics pin added) |
| TypeScript + build | clean |
| UI logic tests | 19 passed |
| Packaged boot test | 11/11 |
| UI logic tests | 19 passed |
| TypeScript `--noEmit` + production build | clean |
| Packaged-service boot test | 11/11 (rebuilt package) |
| Installer qualification | run against the rebuilt installer; results recorded in the run output (see "P4" below) |

## In progress / open

| Item | State | Next step |
|---|---|---|
| Multi-GPU probe (ledger item 10) | open: `probe_gpus`/`tuner.run`/`_hardware_view` use the first GPU only; multi-GPU users get first-card estimates | Surface per-device placement planning (`-ts` tensor split) behind an explicit multi-GPU detection; needs real 2-card hardware to validate |
| False-fit measurement (ledger item 10) | open: `validation` cannot count false fits because failed runs are not linked to predictions | Link failed loads to the prediction made for them (store prediction id on load attempts) |
| `output_stability` across salts (further work P2) | open: `run_suite` compares stability across different salted prompts | Compare identical prompts per repeat |
| Discover batch abort (further work P2) | partially open: batches stop, the in-flight request continues | Thread an `AbortController` through `api.preflightBatch` |
| `evidence_identity` 30 s memo (further work P2) | open: stale stamps can survive an apply/publish | Bypass the memo in apply/publish paths |
| DeepSeek-MTP planner skips | open question from the forensic report: all placements skipped as "exceeds dedicated VRAM" — not yet re-derived from that file's header | Read the MTP header's KV geometry; if the draft declares unusual attention dims, the planner is right and the model needs its own cohort |
| Native dialog + full acceptance (P5) | pending manual run: `docs/audits/NIS_PHASE14_ACCEPTANCE.md` steps 1–6 need a person at the screen (authorized hardware session) | Run the small-dense acceptance, then DeepSeek MTP acceptance, then the ranked Inkling comparisons |

## P4 — packaging results (this session)

- `packaging/windows/build-installer.ps1` re-run end to end from the repaired tree: PyInstaller package rebuilt, boot test 11/11, cargo release build, NSIS bundle produced at
  `apps/desktop/src-tauri/target/release/bundle/nsis/NEXUS Inference Studio_1.0.0_x64-setup.exe`.
- `packaging/windows/install_qualification.py` re-run against that installer (isolated temp install, scratch `NIS_DATA_DIR`, no GPU workloads): **31 of 31 checks passed** (silent install to a temp folder, uninstall entry + version + shortcut, packaged service starts, UI served, GPU/RAM/memory-speed discovered, library add/list/remove, settings persistence, live Hugging Face search, pre-download analysis + accuracy report available, clean shutdown, uninstall removes everything, user data untouched).
- Not testable headlessly (marked pending): the native folder **dialog** itself and the shortcut launch UX need a person at the screen.

## P5 — acceptance workflow (prepared, awaiting authorization)

The full chain install → select model → Auto Optimize → save → restart → restore best → chat is exercised headlessly by
`test_from_search_to_verified_optimum_through_a_reused_download` + `test_max_context_run_saves_its_result_and_survives_a_restart` on the stand-in engine. The remaining gap is only real-hardware confirmation of measured TPS, which is explicitly gated on user authorization.

## Important decisions

- No rebuilds of working subsystems: the interrupted session's repairs were verified and kept as-is.
- The geometry bound (`MAX_MODEL_BLOCKS = 4096`) lives in `services/models/gguf.py` so every consumer (planner, compat matrix, calibration) shares one definition; invalid counts read as *missing*, matching the existing "UNKNOWN, never guessed" contract.
- `_persist_trial` write failures deliberately propagate now (a benchmark record that cannot be written is a real failure, not a warning); trials are already durable before ranking, so a late failure still leaves evidence.
- Per-repeat evidence lives in `optimizer_repeats` (one row per repeat, salted, job-tagged) — completed by the interrupted session, verified here.

## Exact next implementation steps

1. User performs `docs/audits/NIS_PHASE14_ACCEPTANCE.md` steps 1-6 with the capture script
   after each step (small dense model first; DeepSeek MTP and Inkling comparisons after).
2. Attach the `reports/acceptance/*` folders; any failed step is then traceable from the
   captured job record, repeats, benchmark rows and diagnostics export.
3. Then continue the open P2 items below.

1. Link failed loads to their predictions (enables the false-fit metric): persist the preflight plan id on every `runtime.start` attempt, then join in `validation.validate`.
2. Thread `AbortController` through `api.preflightBatch`; abort in the Discover cleanup.
3. Bypass the `evidence_identity` memo in `apply_profile`/winner publication.
4. Compare `output_stability` across identical prompts (per-repeat rows make this joinable now).
5. Re-run `build-installer.ps1` + `install_qualification.py` after any further change (same isolated procedure).
6. When hardware testing is authorized: `docs/audits/NIS_PHASE14_ACCEPTANCE.md` steps 1–6, then the DeepSeek-MTP acceptance (thinking off/on), then the ranked Inkling comparisons.

## Acceptance preparation (verified this session)

- **Installer freshness verified**: the NSIS installer (built 2026-11-27 22:24) is newer than
  every source file - it contains the latest repaired code. Only docs/tests changed since.
- **Acceptance coverage confirmed** (`docs/audits/NIS_PHASE14_ACCEPTANCE.md`): native folder
  selection (step 2), small-model Auto Optimize with job/profile identity and per-repeat
  evidence (step 3), reuse/reference challenge rules with the >10% gate (step 4), clean
  restart + durable history + **Restore Best Settings** (step 5), real visible Chat at
  temperature zero (step 6), DeepSeek-MTP thinking on/off, and the ranked Inkling matrix.
  The `/api/optimize/{job_id}/repeats` endpoint the steps reference exists.
- **Concurrent runtime-start check**: reproducible test added
  (`test_concurrent_runtime_starts_are_deterministic_hot_swap_never_a_bypass`). Both requests
  pass the post-planning check by design (ready permits hot-swap), the manager lock serializes
  them, and the real adapter's `start()` stops the previous engine first: the outcome is
  deterministic last-wins with exactly one engine alive - **no bypass into an unsafe state,
  no production change needed**. The test pins this; if it ever fails, the lock or the
  stop-first behavior regressed.
- **Diagnostic capture prepared**: `packaging/windows/acceptance_capture.py` (read-only)
  collects health/session, hardware, model card + compat, history, job record, per-repeat
  pages, profiles, artifact benchmarks, diagnostics export and an optional SQLite copy into
  `reports/acceptance/<timestamp>-<step>/`. Verified live against a running control plane
  (all endpoints 200, folder populated). The acceptance doc now references it per step.
- A leftover sandbox app from the interrupted session (idle, no evidence in its scratch DB)
  was closed through its own shutdown path before qualification; snapshot kept in
  `%TEMP%
is-forensic-desktop\`.

## Environment note (2026-11-27)

The interrupted session left its release-build sandbox app running inside
`%TEMP%
is-phase14-277f446a-...\` (desktop shell + sidecar since 22:05 the previous day).
Its scratch database held **no evidence** (0 benchmarks / 0 profiles / 0 opt_runs — only model
registrations from acceptance prep; a read-only snapshot was kept at
`%TEMP%
is-forensic-desktop\`). It was closed through the app's own shutdown path
(POST /api/shutdown + WM_CLOSE), both processes exited cleanly, and only then was the
installer qualification run — its guard correctly refuses to install while NIS is running.

## Backend install crash (fixed 2026-11-28)

Reported by the user installing llama.cpp through the desktop app:
`Installation did not finish: dict.update() got multiple values for keyword argument 'status'`.

- **Root cause** (`services/control/main.py`, backend-install task + GGUF-to-ninfer conversion
  task): the installer's success result already contains a `status` key ("installed" /
  "already-installed" / "reused"); merging it as `**result` beside the explicit
  `status="done"` kwarg raised TypeError, and the generic handler marked the run "error" -
  after the install had actually finished.
- **Fix**: deterministic precedence at both sites (backend install + conversion): job
  lifecycle state always wins; the installer's own value is preserved under
  `installer_status`; all other metadata (dir, version, files, tag, artifact) is kept.
- **Disk evidence (Task 3)**: the install had fully succeeded on disk before the crash -
  the user store at `%LOCALAPPDATA%\NIS\backend_store\llama.cpp\b12631\bin\` holds a
  `llama-server.exe` that reports `build 12631, commit e300919cc`, plus both release zips
  (digest-verified during download). No redownload is needed:
  `install_llama_variant` short-circuits with "already-installed" when the target exists,
  and any app restart re-probes the store and detects the backend immediately.
- **Regression tests** (`tests/unit/test_control_plane.py`):
  `test_backend_install_survives_a_status_field_in_the_installer_result` and
  `test_conversion_reuse_survives_a_status_field_in_the_result` - both feed a result
  containing a `status` key and require "done" + preserved metadata + the post-install
  re-probe/adapter swap to have run. The ninfer-install branch was already dict-merge style
  (no bug there); cancellation and retry paths update the dict without expansions.

## Known blockers

- Multi-GPU and false-fit work need real hardware or real failed-load linkage respectively.
- Real TPS claims remain impossible until the user authorizes hardware benchmarks; all current numbers on record are stand-in-engine or the historical LFM3/Inkling runs.
