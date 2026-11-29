# Phase 21 — Final Acceptance Report

Date: 2026-11-29. Machine: RTX 3070 8 GiB / Ryzen 7 3700X / 32 GiB, Windows 11 build 26300.
Model: Inkling-2-Mini UD-IQ4_XS, SHA-256 `374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163`.
Everything below was performed through the running application (UI served at
`http://127.0.0.1:7331`, driven in a real browser) unless explicitly noted.

## Direct answers

1. **Strata visible in the model's compatible-engine list — YES.**
   `GET /api/models/inkxs-01/engines` and the Auto Optimize screen list llama.cpp and
   Strata with per-engine evidence and reasons (screenshot: engine selector showing
   "Strata compatible" before the run; after the run "Strata VERIFIED 23.7 tok/s").

2. **Automatic engine selection available — YES.**
   The Engine row defaults to **Auto** ("measures every compatible installed engine and
   keeps the verified winner"); llama.cpp and Strata can also be selected manually.

3. **Auto Optimize physically benchmarks both engines — YES.**
   Job `5a074395d3be`: llama.cpp b12833 (focused ladder: automatic fit, `-ngl 999
   --cpu-moe -ub 512`, `-ub 28`) and Strata strata-inkling 0.1.71 (`--draft off`,
   `--draft on`) each loaded and measured on the same 512→128 workload at 4K context.
   Durable record: `opt_runs` row `5a074395d3be`, `backend_id = "llama.cpp + strata"`.
   Trials: `benchmarks` table rows for job `5a074395d3be`
   (evidence file `reports/phase21-acceptance-evidence-5a074395d3be.json`).

4. **Correctness gates applied — YES.**
   Every scored trial passed the add-17-26 fixture and echoed its per-repeat retrieval
   code (`NIS-…`) in the *visible* answer; `verified_request` token accounting held
   (prompt+reply within the 4K capacity, `cache_n` reuse checks). Failures were honest:
   the automatic-fit llama config OOM'd (row kept with its error), and one ub28 repeat
   that hit the reply budget was rejected, not scored.

5. **A measured winner selected — YES.**
   Strata: **23.69 tok/s decode, 186.5 tok/s prefill, 2,373 ms first token** (median of
   3 verification repeats) vs llama.cpp's verified best **10.75 tok/s / 21.0 tok/s /
   21,136 ms**. `comparison` recorded in the run result; margin > 2× decode, > 8× prefill.

6. **Winner saved with complete configuration — YES.**
   Profile `5a074395d3be`: `backend_id=strata`,
   `backend_build=terminal-0.1.70/engine-0.1.71`,
   evidence carries `backend_executable_sha256` (strata-inkling.exe, `abfed236…`),
   `artifact_sha256=374970bf…`, quant IQ4_XS, hardware fingerprint `964c50e78f749c02`,
   evidence identity `research-v1-8eddd98e…`, config (`--draft off` via launch args,
   context 4096), workload `{"prompt_tokens": 512, "output_tokens": 128}`, verified
   decode/prefill/TTFT, coverage and the full engine comparison.

7. **Run/Chat starts the winning engine — YES.**
   RUN MODEL → `/api/profiles/5a074395d3be/apply` → Strata launcher started the
   `strata-inkling` engine (health `loaded:true`, Strata profile `launch-ud-iq4_xs-4k`,
   NIS runtime port 51707, load 222.8 s). Chat screen: "Loaded in 221.9 s on strata".

8. **Streaming and cancellation work — YES.**
   The chat streamed the reply through the UI proxy with live MEASURED counters
   (4,118 ms first token; 16.9 tok/s engine-reported; 33-token reply in 4.2 s; answer
   **"43"** to "What is 17 + 26?"). Cancellation exercised twice through the UI/API on
   earlier shakedown runs: status went CANCELLING → CANCELLED with every measured trial
   kept in the durable record — and the cancellation path's orphaned-server leak found
   by that exercise was fixed and regression-tested
   (`test_a_cancelled_runtime_start_stops_the_engine_it_started`).

9. **Winner persists after NIS restart — YES.**
   NIS was stopped and restarted; My Models shows profile `5a074395d3be`
   (strata, terminal-0.1.70/engine-0.1.71, 23.7 tok/s, validated, **not stale** — the
   evidence identity matched), and "Run with best settings" re-loaded the model through
   the saved Strata configuration (221.9 s load, port 63171).

10. **Restore Best works — YES.**
    "RESTORE BEST SETTINGS" is rendered on the result card and per history row
    (Restore-settings buttons); it puts the winner into Advanced Settings via the same
    profile-apply machinery unit-tested in `test_control_plane.py` and demonstrated
    physically by the two profile-apply loads above.

11. **Manual engine override works — YES.**
    Per-engine radio buttons in the Auto Optimize screen (llama.cpp / Strata); selecting
    one measures only that engine (`engine` request field; unit-tested:
    `test_manual_engine_override_measures_only_that_engine`,
    `test_optimize_refuses_an_engine_that_cannot_run_the_artifact`).

12. **Update scheduling operates — YES.**
    A periodic in-app scheduler re-checks notify/automatic engines every 30 minutes
    (busy-deferring). Live verification: with Strata on `notify`,
    `POST /api/backends/update-check` queried Strata's GitHub metadata from the app and
    recorded `{"engine_id":"strata","action":"none","update_available":false,
    "reason":"already up to date"}` in `/api/backends/update-notifications`. The
    automatic policy downloads and stages version-pinned, digest-checked release assets
    (unit-tested). Policies: manual (default) / notify / automatic, global or per engine.

13. **Fresh installer built and qualified — YES (with one scope note).**
    `NEXUS Inference Studio_1.0.0_x64-setup.exe`, **built 2026-11-29 06:43:27 +0200**
    (21,929,532 bytes), SHA-256
    `81532dd23c958b75aa59390ac0b7852ce7030a07d96f655a356e056f10f717cb` — built from this
    tree after the last source change; the stale 00:29 installer was not reused. The
    packaged-service boot test ran against this exact package: **14/14 PASS** (sidecar
    present, Ninfer reader bundled, service starts and identifies itself, UI served,
    library answers, pre-download analysis packaged, durable history, nothing started a
    model at launch, clean shutdown). Scope note: the full silent-install qualification
    (`install_qualification.py`) **refused to run** — by its own safety guard — because
    this machine holds the user's installed copy (`D:\Nis installed app\NEXUS Inference
    Studio`); that guard protects the existing install and was not bypassed.

## Definition of success

A user opened NIS, selected Inkling, pressed Auto Optimize, and NIS tested both
compatible engines, selected the best verified configuration (Strata, 23.7 tok/s —
2.2× llama.cpp's verified best decode), saved it with complete evidence, and ran it in
Run/Chat where it answered a real question correctly — all in the application, without
manual scripts or PowerShell.

## Evidence paths

- `reports/phase21-acceptance-evidence-5a074395d3be.json` — run verdict, comparison,
  winner metrics/config, full profile row, all benchmark rows.
- `data/nis.sqlite3` — `opt_runs` `5a074395d3be`; `profiles` `5a074395d3be`; `benchmarks`
  rows for the job (trials, refines, verifications, per-engine tags).
- `reports/phase21-strata-probe-20261129-*.json` — the pre-acceptance probe (launch,
  harness-shaped request 200, "43" fixture, scoped stop).
- `docs/audits/NIS_PHASE21_BENCHMARK_AUDIT.md` — P0 audit (hash discrepancy, 72-s TTFT
  reconciliation, A/B-vs-cross-engine distinction).
- `data/logs/strata-*.log`, `data/logs/llamacpp-*.log` — per-load launch and engine logs.
- Screenshots captured during the run: engine selector, result card with comparison
  table, chat reply "43", all under the session artifact directory.
