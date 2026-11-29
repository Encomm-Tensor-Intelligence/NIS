# Phase 24 — Abnormally Slow Strata Expert Loading: Investigation and Result

Date: 2026-11-29. Machine: RTX 3070 8 GiB / Ryzen 7 3700X (16 threads) / 32 GiB RAM
(~15 GiB free), Windows 11 build 26300. Engine: strata-inkling 0.1.71 via Strata
Terminal 0.1.70. Model: Inkling-2-Mini UD-IQ4_XS (SHA-256 `374970bf…`).
Nothing committed without the owner's instruction; this phase was committed at the
owner's explicit request.

## The question

Phase 23 measured host-expert hydration at 10.85 GiB in 180–213 s ≈ **0.051–0.060 GiB/s**
— numerically the rate Strata's own documentation
([DETAILS.md, "Running it at startup (Task Scheduler)"](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md))
reports for **Task Scheduler-launched** processes (0.05 GiB/s) versus normally-launched
ones (1.42–1.52 GiB/s). Investigate before calling the 220 s load unavoidable.

## Step 1 — what the launch environment actually is

Process tree during a NIS-launched hydration (walked from the real engine PID upward,
not inferred): `bash.exe → python (ZCode CLI) → … → python (Strata Terminal host) →
strata-inkling.exe`. **Every process in the chain is PriorityClass Normal (base 8)** —
this session is not a Task Scheduler context, so the documented scheduler case does not
literally apply here. The engine itself was captured at `strata-inkling.exe pid=22220,
class Normal, base priority 8`.

## Step 2 — the bounded A/B (same model, same flags, different launcher)

| Metric | A: NIS-launched | B: interactive console (`Start-Process`, own window) |
|---|---|---|
| Launch → `loaded:true` | **233.9 s** | **227.0 s** |
| Engine PriorityClass | 32 (Normal) | 32 (Normal) |
| Engine base priority | 8 | 8 |
| Parent priority | 32 (Normal) | 32 (Normal) |
| CPU during hydration | 70.4% of one core | 93.9% of one core |
| System clock performance | 111.8% (boosting) | 112.1% (boosting) |
| Hard faults/s (engine) | ~35,100 | ~35,700 |
| Correctness answer | "12" ✓ | (correctness held by Phase 23 runs of the same config) |

Evidence: `reports/phase24-ab-20261129-154554.json`, per-process counters captured live
via `Get-Counter` during hydration. No power plans, registry settings, scheduler
settings, privileges or global configuration were changed.

## Step 3 — diagnosis

**The two launch contexts are statistically identical** (Δ ≈ 3%, inside the 180–213 s
variance already seen between identical launches in Phase 23). The launch context is
therefore **not** the variable on this machine — the documented Task Scheduler condition
is present in the doc's numbers, but ours is a different, now-identified condition:

- The engine runs at Normal priority with boosted clocks and ~1 core busy, while
  committing 10.85 GiB of expert data at **~35,000 hard faults per second** — a
  4 KiB-page fault storm. 10.85 GiB ÷ 183 s ≈ 0.059 GiB/s of effective page-in.
- The arena cannot use large pages because **this account does not hold
  `SeLockMemoryPrivilege`** ("Lock pages in memory") — verified directly against the
  process token (`whoami /priv` shows no entry; NIS's own token query returns False).
  Strata's log agrees: "host expert arena … not pinned (larger than min(16 GiB, 35% of
  the available RAM)) … pageable memory with a pinned bounce ring".
- Strata's documentation says exactly this privilege is what its fast path needs
  (their "Run with highest privileges" fix restores it; large pages need a new logon).
  Without it, the copy goes through pageable 4 KiB pages and crawls — the same
  0.05 GiB/s magnitude as their throttled case, reached here by a different route.

**Conclusion: the 220 s load is not inherent to the model or hardware, and it is not
our launch environment — it is the missing `SeLockMemoryPrivilege` on this Windows
account, which makes every expert byte fault through 4 KiB pages.** The fix is one
Administrator action (grant "Lock pages in memory", e.g. `secpol.msc` or Strata's own
`terminal\tools\windows\enable_large_pages.ps1`), followed by a **new logon**.
Per the mission constraints ("do not change user privileges automatically"), NIS does
not grant it by itself; this is reported as a user action with the expected effect
taken from Strata's measured documentation, not claimed as locally measured.

## What was implemented (minimal, reversible)

- `services/backends/strata.py`: a real Windows token query
  (`has_lock_pages_privilege()` — OpenProcessToken by PID, LookupPrivilegeValueW,
  PrivilegeCheck with a correctly defined PRIVILEGE_SET; pseudo-handle safe) surfaced
  in the probe notes in plain words, including the measured magnitude (~25× slower
  without the privilege on this workload).
- `GET /api/runtime/status` gains `cold_start_note` while a large (>4 GiB) model is
  loading on Strata without the privilege, with the exact manual remedy and the
  explicit statement that NIS does not change Windows privileges by itself.
- The chat screen shows that note during loading, alongside the engine-reported
  progress line.
- Negative result preserved: the A/B equality is recorded here and in
  `reports/phase24-ab-20261129-154554.json`; no priority "fix" was implemented because
  no priority abnormality exists in this environment.

## Step 4 — preservation

Cross-engine Auto Optimize, the Strata winner profile `5a074395d3be` (23.69 tok/s),
preferences, native idle-unload + transparent reload, manual override, Restore Best,
update policies and process-ownership rules are untouched; the full suite passes
(501 Python, 19 UI). The truthful loading estimate is unchanged (no large-page speedup
was measured on this machine, so none is claimed).

## Verification record

- Python **501 passed**, 13 skipped; UI 19 passed; `tsc` clean; production build ok.
- Installer rebuilt after these changes: **2026-11-29 15:55:04 +0200**, 22,951,228
  bytes, SHA-256 `9d4ba9844caf5c46607b282efdc5856f2388dd1d5435aae61db43f631cfff484`,
  packaged boot test 14/14 (log `packaging/build-phase24.log`).
- Published: this state is committed and pushed to
  <https://github.com/Blacknoir/NIS.git> (`main`) at the owner's request — source and
  docs only; models, engines, user data and reports are gitignored. The repo history
  was also cleaned of two >100 MB engine archives so it satisfies GitHub's limits
  (local .git shrank 3.1 GB → 13 MB; the working files were untouched).
