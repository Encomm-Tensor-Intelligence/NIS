# Phase 21 P0 — audit of the Phase 19/20 benchmark evidence

Audited 2026-11-29 before any Phase 21 code was written. Raw sources:
`reports/phase20-comparison-20261129-013709.json`, `logs/phase20-A-b12833-ub28-20261129-012656.log`,
`logs/phase20-B-b12833-ub512-20261129-013321.log`, `reports/cliff-probe-20261128-160154.json`,
`reports/moe-cache-pilot-20261128-201611.json`, `reports/correctness-reference-strata-inkling-ready.json`,
the Strata runtime logs under `%LOCALAPPDATA%\Strata\runtime\`, and a fresh SHA-256 of the model file.

## Artifact identity

- The Inkling-2-Mini UD-IQ4_XS file hashes, freshly computed for this audit, to
  **`374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163`** (17,733,756,512-byte file;
  mtime 2026-11-28 15:58 — before every benchmark discussed here). The same hash is recorded in
  `reports/cliff-probe-20261128-160154.json` (hashed 2026-11-28 16:01) and in the model library
  (`model_artifacts.sha256` for `inkxs-01`).
- **Discrepancy found, recorded, not silently fixed:** `reports/phase20-comparison-20261129-013709.json`
  writes `"model_sha256": "939fa27d9c05e7b7937d4baf6233c3c9eb14ba13b3af86a712a37d8aad920855"`.
  That value matches no known state of the file and no other artifact on this machine; the file's
  content did not change between the cliff probe and the Phase 20 run (mtime evidence above). The
  docstring constant in `tools/phase20_benchmark.py` (which recomputes the hash at the end of its
  run) says `374970bf…`, matching the true hash. Conclusion: the Phase 20 report's hash *field* is
  erroneous; the benchmarked file itself is identified beyond doubt by the two independent hashes.

## The TTFT reconciliation the mission asked for

The Phase 20 status table says "TTFT (first repeat) ~42 s (1511/20.99)". **That is wrong, and the
mission's arithmetic is right.** The raw backend log settles it:

```
logs/phase20-A-b12833-ub28-…  task 164 (repeat 2):
  prompt eval time = 71977.16 ms / 1511 tokens (20.99 tokens per second)
```

1511 tokens ÷ 20.99 tok/s = **71.99 s** — the measured prompt-evaluation time is 71,977 ms, i.e.
**cold TTFT ≈ 72 s at ub 28**, not 42 s. The "~42 s" figure was carried over from the earlier
`moe-cache-pilot-20261128-201611.json` run, whose prompt was **841 tokens** (its repeat-2 TTFT was
43.1 s at 19.64 tok/s). Different prompt, different run. The ub 512 figure in the same table
("~14 s") is consistent with its raw log (14,874 ms prompt eval, 101.59 tok/s).

Additional finding from the same log that the medians hide: at ub 512 the **first request after
load** was dramatically slower (repeat 1: prompt eval 110,932 ms = 13.62 tok/s) than repeats 2–3
(14.87 s / 14.39 s ≈ 101.6–105.0 tok/s). The published "cold prefill median 101.59" is the median
of all three cold repeats and therefore absorbs this one-time post-load cost. Both numbers are
honest as reported; the asymmetry is now recorded.

## What the Phase 20 A/B actually was

The Phase 20 comparison ran **two llama.cpp configurations against each other** (b12833 with
`-ub 28` vs default ub 512), sequentially, same artifact, `cache_prompt: false`, `cache_n == 0`
verified per repeat, `prompt_n = 1511` confirmed per repeat, correctness gate ("43") per row.
**It was not a simultaneous matched Strata-versus-llama.cpp comparison**, and it did not include a
Strata arm at all (`tools/phase20_benchmark.py` main() runs exactly two llama.cpp rows).

## Where the Strata numbers come from

The Strata measurements (decode 17.0 tok/s, cold prefill 208.9 tok/s) come from the **Phase 19
physical session** (2026-11-29 ~01:07–01:12), a separate session ~30 minutes earlier than the
Phase 20 llama.cpp run:

- Evidence: `reports/correctness-reference-strata-inkling-ready.json` (verdict CORRECT;
  token_accounting prompt 538/completion 50; arithmetic, long-prompt, reasoning, degeneration and
  determinism checks) and the engine/server logs under `%LOCALAPPDATA%\Strata\`:
  `launch-ud-iq4_xs-32k.engine.log` (engine `0.1.71-windows-x86_64-cuda-cuda13`, `--draft off`,
  expert split 2.29 GiB VRAM / 10.80 GiB RAM) and `launch-ud-iq4_xs-32k.server.log`
  (decode lines: "130 tokens in 14 s (17.0 tok/s)", "(17.4 tok/s)"; prompt reading: 1,515 tokens
  in ~7 s ≈ 208–216 tok/s).
- **Comparability caveat, recorded:** the Strata repeats used 1,515-token prompts against the
  llama.cpp arm's 1,511 (each engine's chat template renders the same text slightly differently,
  ~0.3 % token-count difference), the sessions were sequential rather than interleaved, and the
  Strata arm ran 3 repeats in one session while the llama.cpp arm ran its own 3 repeats in
  another. Both arms: unique prompt suffixes, `cache_prompt: false`, verified `cache_n == 0`,
  temperature 0, no speculative decoding (Strata `--draft off` is recorded in its launch config;
  the llama.cpp rows ran no draft flags). The comparison is therefore a **near-matched
  cross-session comparison**, not a same-session A/B — close enough to establish "Strata is
  substantially faster for this model on this hardware" (17.0 vs 10.47–10.57 decode, 208.9 vs
  20.99–101.59 cold prefill), which is exactly what the Phase 21 Auto Optimize re-measurement
  (same workload, same session, both engines) is designed to decide properly.

## Other checked items

- **Prompt caching:** disabled (`cache_prompt: false`) and verified per repeat (`cache_n == 0`,
  `cold_ok: true` in the phase 20 report; unique prompt suffixes prevent cache service).
- **Token counts:** backend-reported per repeat (`timings.prompt_n`/`usage`), matching across
  repeats (1511 / 1515); generated tokens counted from streamed deltas; Strata additionally
  reports `completion_tokens_details.reasoning_tokens` and `timings.draft_n` (0 — no drafting).
- **Timing semantics:** llama.cpp numbers come from the engine's own `timings` object
  (prompt_ms / predicted_ms), cross-checked here against the raw `print_timing` log lines — they
  agree to the digit. Strata numbers come from its server log and usage fields; its HTTP API was
  verified today to expose the same `timings` schema (prompt_per_second, predicted_per_second,
  cache_n, draft_n).
- **GPU memory:** Phase 20 rows carry the engines' own load reports (ub 28: compute 9.6 MiB;
  ub 512: 6,798.77 MiB — the allocation cliff). Strata exposes no compute-buffer figure from its
  API; its engine log records the placement (trunk 2.33 GB, 549 experts GPU / 2523 host) and the
  status doc's peak dedicated VRAM (7,492 MiB) is consistent with the engine log's "344 MiB free
  now" on the 8 GiB card.
- **Versions:** llama.cpp b12833 (commit 31b1752ed, sha256 e7487f46… registered in
  `backend_candidates`); Strata Terminal 0.1.70 (commit 4560d037), engine component
  `strata-inkling` 0.1.71 from release v0.2.23.
- A stale `reports/comp_status.json` claims a competition is "running" — that is an in-memory
  state from a process that no longer exists; a control-plane restart clears it. Not a data issue.
