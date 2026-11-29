# Phase 23 — Cold-Start Intelligence and Release Qualification: Final Report

Date: 2026-11-29. Machine: RTX 3070 8 GiB / Ryzen 7 3700X / 32 GiB RAM (~15 GiB free,
commit ~22 GiB), Windows 11 build 26300. Model: Inkling-2-Mini UD-IQ4_XS
(SHA-256 `374970bf…`), Strata Terminal 0.1.70 / strata-inkling engine 0.1.71,
llama.cpp b12833. Nothing committed, pushed or released.

## 1. Strata's measured cold-start breakdown

Six instrumented launches through NIS's own adapter (two investigation passes; each load
answered a correctness check). Evidence: `reports/phase23-cold-start-*.json`,
`reports/phase23-investigation-run2.log`, and the engine's own log
(`%LOCALAPPDATA%\Strata\launch\ud-iq4_xs-4k.engine.log`).

| Phase | Measured | Notes |
|---|---|---|
| GGUF trunk read (2.33 GiB, non-expert weights) | **0.58–0.91 s** | NVMe SSD (WDC SN530); disk is not a factor |
| Host expert hydration (2,535 tensors, 10.85 GiB) | **180–213 s** | the entire cost; engine line `experts=537 GPU0 + 2535 host (182.97s…)` |
| KV/arena setup + the engine's documented cold-expert lane probe | ~35–45 s | probe runs 18 decode steps per lane (CPU 60–73 ms/tok vs copy 192–232 ms/tok) |
| **Total launch → `loaded:true`** | **cold 219.5 s · after clean unload 229.5 s · after native idle-unload 219.6 s (243.6 s in the second pass under a busier desktop)** | |

Findings:
- The load is **copy/convert-bound into the host expert arena**, not I/O-bound: a clean
  unload did not make the next load faster (229.5 vs 219.5 s), so the OS file cache is
  irrelevant to the dominant phase. The arena is pageable **by the engine's own
  documented policy** — its log: "host expert arena 11.63 GB not pinned (larger than
  min(16 GiB, 35% of the available RAM))". No documented setting changes that policy
  (checked the terminal's Settings SPEC, launch flags and engine params).
- Warm reload after Strata's own idle-unload: **213.7 s** — effectively a cold start.
  There is no measured warm shortcut in engine 0.1.71.
- The memory-pressure sampler in the investigation script produced no samples (a
  PowerShell/Get-Counter scripting bug — subprocess capture never returned); RAM/commit
  facts were captured statically instead, and hard-fault/pagefile dynamics are reported
  as not instrumented. Not re-run, to keep the investigation bounded as instructed.

## 2. Verified improvement in loading time

- **No measured reduction in the load itself**: no documented Strata option changes the
  arena policy in engine 0.1.71, and warm reloads cost the same as cold starts. The
  honest answer to "is the delay inherent?" — within this engine version and its
  documented options, **the hydration time is engine-internal and not configurable**;
  only its *scheduling* is.
- What WAS delivered: the documented **`--set idle-unload=SECONDS`** mechanism now does
  the unloading for NIS's residency policy (the server stays up; the next request
  reloads transparently — verified live through NIS's own chat proxy: "43" after a
  230 s auto-reload). This removes the double cost of a full process restart and keeps
  the session alive.
- `lazy_load` (API starts unloaded; model loads on the first request) is documented at
  the serve level, but NIS could not deliver it through the `launch --set` path — the
  value never reached the run config in a live test. Reported **not verified through the
  launch path**; nothing built on it.

## 3. Cold vs warm engine recommendation results

- Engine cards now carry separate measured fields: cold/warm load seconds (from the
  investigation, written to the new load-evidence record), inference TTFT, prefill,
  decode, VRAM peak, verified context, and a `currently_loaded` flag from the live
  runtime.
- **Fastest First Response** ranks by *user-visible time to first answer*: an
  already-loaded engine counts TTFT only; an unloaded engine counts cold-load + first
  token (warm recorded alongside); the benchmark row's own load seconds serve as an
  explicitly labelled estimate; with no evidence at all the card says
  "load time unmeasured, so the first-response estimate is uncertain" — no invented
  numbers (unit-tested: `first_response_s` is None rather than fabricated).
- Example with the real numbers: Inkling on this machine — Strata first response
  ≈ 222 s cold / 2.4 s if already loaded (23.7 tok/s); llama.cpp ≈ 25 s cold / 21 s
  TTFT-warm (10.8 tok/s). For a single quick request with nothing loaded, the cold-aware
  ranking pulls llama.cpp ahead on time-to-first-answer; once Strata is loaded (the
  default `until_stopped` residency), Strata wins both metrics. Both orderings are
  unit-tested.

## 4. Residency-policy test results

- **Native coordination live**: NIS launched Strata with `--set idle-unload=120`
  (2-minute policy baked at launch); after 160 s idle the ENGINE had unloaded itself,
  NIS `state=ready`, `model_loaded=false` (accurate status), the Strata server process
  stayed up (no user-owned process termination), GPU fell to 1,123 MiB, and the NIS
  watcher issued **no** stop (no duplicate unload commands). A chat request then
  reloaded transparently and answered correctly.
- Watcher stand-down for native-managed engines, enforcement for non-native engines,
  no-unload during streaming or optimizer runs, and the until-stopped default are
  unit-tested. Policy changes mid-session apply at the next Run and the UI says so.
- The benchmark path never bakes an unload (a trial cannot idle-unload mid-measurement).

## 5. Update safety status

- Through the **packaged** control plane (`packaging/windows/update_acceptance.py`,
  disposable data folder, real `nis-control.exe`): policy manual/notify/automatic set
  and held, real metadata check runs from the package, notifications persisted, policy
  survives a service restart — **8/8**.
- Fixture coverage (unit): offline check → honest failure with the previous engine
  preserved (this exposed and fixed a crash in the policy executor); SHA-mismatched
  downloads rejected and deleted; staged updates persist across restart and never
  install silently; busy deferral; automatic is opt-in.
- No production engine was updated or replaced; the verified Strata 0.1.71 profile and
  evidence are intact.

## 6. Windows installation qualification status

- Fresh installer rebuilt from this tree: built **2026-11-29 15:23:30 +0200**
  (22,947,353 bytes, SHA-256 `1c1f80bbaa066a9b1a1e46c5e713665a401d2d62ea6c1989cbe97bdaae546928`),
  boot test of the packaged service **14/14 PASS** in a disposable
  temp environment (including "this build carries the current code base").
- The full installed-app qualification remains **blocked by the environment**: the
  machine holds the user's installation (`D:\Nis installed app`, untouched) which the
  qualification guard correctly refuses to touch, and no VM/sandbox is available
  (no admin rights). Not bypassed. Before public release, run
  `packaging/windows/install_qualification.py` on a clean Windows environment.

## 7. Remaining defects preventing public release

1. **Clean-environment installer qualification** — the only hard release blocker
   (environmental, not code).
2. **Real update installation end-to-end** (a genuine new release installed via the
   automatic path) — fixture- and metadata-verified only.
3. **Strata cold start is still ~220 s** and engine-internal; mitigated (not removed)
   by native idle-unload + warm auto-reload + honest progress display.
4. `lazy_load` through the launch CLI — not delivered; documented serve-level only.
5. The investigation's hard-fault/pagefile sampler produced no data (script bug);
   qualitative storage/memory facts were substituted.

## 7. Verification record

- Python **498 passed**, 13 skipped; UI 19 passed; `tsc` clean; production build ok;
  cargo release build ok.
- Installer: `apps\desktop\src-tauri\target\release\bundle\nsis\NEXUS Inference
  Studio_1.0.0_x64-setup.exe` — built **2026-11-29 15:23:30 +0200**, 22,947,353 bytes
  (21.88 MiB), SHA-256 `1c1f80bbaa066a9b1a1e46c5e713665a401d2d62ea6c1989cbe97bdaae546928`;
  boot test 14/14, packaged update acceptance 8/8.
- Preserved: the verified Strata winner profile `5a074395d3be`, all benchmark evidence,
  both installed engines, user data; the existing NIS installation untouched.
