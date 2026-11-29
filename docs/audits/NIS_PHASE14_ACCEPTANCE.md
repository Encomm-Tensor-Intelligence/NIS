# Phase 14 hardware qualification

## Evidence capture (read-only)

After any step - immediately after a failure - run:

    .venv\Scripts\python packaging\windows\acceptance_capture.py <step-label> [artifact_id] [job_id] --db <data-dir>

It collects health/session identity, hardware, the model card + compat, optimization history,
the job record and its per-repeat pages, saved profiles, the artifact's benchmark rows, the
full diagnostics export, and a copy of the live SQLite database, into
`reports\acceptance\<timestamp>-<step>\`. Attach that folder to the report; every pass/fail
criterion below is answerable from it.

Installer under test this round: `apps\desktop\src-tauri\target\release\bundle\nsis\NEXUS Inference Studio_1.0.0_x64-setup.exe`,
built 2026-11-27 22:24 from the repaired tree (368 Python / 19 UI tests green; 31/31 install
qualification). Verified: no source file is newer than the installer.

## Small dense desktop acceptance

Run manually after hardware testing is authorized. Use a disposable Windows user with WebView2 and a managed llama.cpp engine. Record the installer SHA-256, Windows and driver versions, adapter build, GPU model and starting free RAM/VRAM. Record the external model's SHA-256 before and after the session. Keep all evidence under the test user's data directory.

1. Install the candidate. Launch from its shortcut. Record the PID, data directory and session ID from the control service health endpoint. Confirm Dashboard shows an idle engine.
2. In My Models select **Choose folder…**, use the native dialog and select the folder containing the existing `D:\ENCOMM\NIS\models\Qwen3-0.6B-Q8_0.gguf`. Record the selected path and file size (639,446,688 bytes in this checkout). Open the model card. Verify its filename, GGUF architecture and backend.
3. Start Balanced Auto Optimize at 4,096 configured tokens. Keep concurrency at one. Save the job ID, history row and winner profile ID. Read the job's `/api/optimize/{job_id}/repeats` pages through the first empty page. Require the backend process model path to resolve to the selected artifact. Require the numerical fixture and retrieval checks to pass. Record actual prompt tokens, cache hits, generated tokens, finish reason, TTFT, prefill and decode for every verification repeat. Record unavailable metrics as unavailable.
4. Refresh the same objective. Require the previous configuration to be the reference. For a promoted challenger, check the prompt hashes, per-repeat counts and cache state match, every challenger score exceeds every reference score, and the median gain exceeds 10%. For a tie, require the original profile ID. Save the complete config and execution fingerprint.
5. Close NIS normally. Check that the shell's own engine and sidecar exit and that previously running unrelated processes remain. Relaunch from the shortcut, confirm a new service session, reopen the same history row and compare IDs and measurements. Choose **Restore Best Settings**, then **Apply**. Compare the backend, selected artifact, configured context and all effective runtime settings with the verified launch, including null/automatic placement and backend defaults.
6. Open Run / Chat. At temperature zero ask “What is 24 plus 19? Reply with only the number.” Require a visible 43 and a completed stream. Save visible answer, reasoning separately if present, usage and timing source. Verify decode excludes prompt processing and prefill uses backend-processed prompt tokens. Close NIS, confirm owned PIDs exit, and verify the original model digest. Uninstall in the disposable profile and confirm the external model and saved database survive.

## DeepSeek MTP acceptance

Use a separate job and evidence directory. Select the actual `DeepSeek-V4-Pro-Qwen3.5-4B-MTP-Q4_K_M.gguf` (historical header: 2,783,447,712 bytes, qwen35, 33 blocks, one next-token prediction layer). Hash it and record the exact file path, header and backend version. Start at 4,096 context with one slot. Match the ready process's model argument and the newly created loader log to the selected path and architecture before attributing a response or failure. Keep the original log on a failed load. A library label alone is insufficient.

Use the same arithmetic and salted retrieval prompts under supported thinking-off and thinking-on template settings. Allow 256 output tokens initially, then 1,024 on reasoning-budget exhaustion. Save raw backend usage, finish reason, visible text, separate reasoning, first-visible latency and actual prompt fill. Report missing reasoning-token counts as unavailable. Require a correct visible final answer for both fixtures. Treat draft enablement, draft acceptance and verified acceleration as separate observations. Failure with the wrong artifact remains unattributed.

## Ranked Inkling comparisons

The Maya v1.1.83 release reports 1.5–1.8× decode improvement on 8–16 GB cards against its former placement. Its middle layers execute three times per token. Keeping all the experts of a repeatedly visited layer resident can remove several host computations or transfers per token. That causal explanation is a hypothesis until transfer and residency counters agree. [Official release](https://github.com/mw00/project-maya/releases/tag/v1.1.83)

| Order | Controlled comparison | Deciding observation |
|---|---|---|
| 1 | Same GGUF and b12631 build. Replay the archived 14-layer Inkling baseline, then backend automatic fit and the planner hybrid. Hold KV, workload and thread count fixed. | Loader-confirmed weight buffers, expert placement, VRAM headroom and paired decode/TTFT. |
| 2 | Same Maya build and representation. Compare default whole-loop priority against `IK2_TIER_ORDER=picks`. Run only with the compatible Maya model. | Same answers, similar total residency, fewer transfers or host expert visits, lower decode latency. |
| 3 | Within each native backend, vary expert cache size and CPU/GPU miss execution independently at the winning placement. Include no cache and the original cache. | Miss rate, copied bytes, CPU expert time, GPU expert time and synchronization per generated token. |
| 4 | Hold residency fixed. Compare supported ubatch 512, 256 and 128, then change flash attention one setting at a time. | Scratch/KV bytes, paging, TTFT, prefill and decode at short and long **actual** fills. |

NIS models the loop-expanded state slots and the pinned loader's preferred tensor buffers. Its layer count, CPU expert prefix and cache controls cannot directly request an arbitrary middle interval of complete layers. NInfer exposes host residency, host budgets, cache and DMA share. Neither adapter exposes Maya's whole-layer tier ordering. Compare the IQ4_NL GGUF, converted NInfer IQ4_XS and Maya implementation as separate cohorts.

Within each cohort pin engine, artifact digest, KV precision, slot count, sampling, prompt hashes and output allowance. Run one excluded warmup, then at least three matched repeats in each of two independently restarted blocks. Reverse A/B order in block two. Save individual samples and failures. Capture device/host buffers from loader logs, peak dedicated and shared VRAM, RAM/commit, page faults, CPU/GPU activity, TTFT, processed prompt and generated-token counts, prefill/decode TPS and answer correctness. Record counters the backend does not expose as unavailable. Stop on a loader mismatch, paging that threatens host responsiveness, or incorrect visible output. Make the first GPU authorization specific to the small dense workflow; leave MTP and Inkling for separate runs.
