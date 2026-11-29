# Phase 22 — Production-Readiness Assessment

Date: 2026-11-29. Machine: RTX 3070 8 GiB / Ryzen 7 3700X / 32 GiB, Windows 11 build 26300.
Repository state: Phase 21 reference implementation preserved; Phase 22 changes layered on top.
Nothing committed, pushed or released.

## 1. Physically verified functionality (real app, real engines, this session)

- **Cross-engine Auto Optimize → Run/Chat** (Phase 21 reference, re-verified intact):
  Inkling UD-IQ4_XS measured on llama.cpp b12833 and Strata strata-inkling 0.1.71 in one
  run; Strata won (23.69 decode / 186.5 prefill / 2.37 s TTFT vs 10.75 / 21.0 / 21.1 s);
  winner profile `5a074395d3be` saved with full evidence; Run/Chat streamed "43"; Unload
  left zero Strata processes; profile survived an NIS restart.
- **Model residency policy** (new): with `unload_after_idle` at 1 minute, the loaded model
  auto-unloaded after 75.5 s of quiet — runtime idle, GPU freed (nvidia-smi 662 MiB),
  zero Strata sessions, durable note in `GET /api/runtime/residency`. Default
  `until_stopped` keeps the model ready; manual Unload always stops the process; an
  active request, an optimizer holding the runtime, or no policy prevents the unload
  (unit-tested each).
- **Engine-preference selection** (new): the Auto Optimize screen's "Best means" selector
  (Fastest inference / Fastest first response / Memory efficient) changes the
  recommendation order and its plain-language reason (screenshot-verified with
  "Fastest first response"); unit-tested including the case where the memory preference
  picks a slower, lighter engine over a faster, heavy one.
- **Update scheduling** (live): a notify-policy check queried Strata's GitHub metadata
  from the running app and recorded the honest result; fixture tests cover offline
  failure (`previous_engine_preserved`), SHA-mismatch rejection and deletion, staged
  update persistence across restart, busy deferral, and never-installs-without-policy.
- **Installer**: rebuilt from the final tree — built **2026-11-29 13:21:05 +0200**,
  22,942,070 bytes (21.88 MiB), SHA-256
  `5212efff51f82213c7b5567c8e2b69744781be39d835100925aa7138a2002af9`; the packaged
  service inside it passed the boot test **14/14** (identifies itself 1.1.0, clean data
  dir, UI served, library + pre-download analysis + durable history packaged, nothing
  started a model at launch, clean shutdown) — all in a disposable temp environment.
- **Suites**: Python **493 passed**, 13 skipped; UI logic 19 passed; `tsc` clean;
  production UI build ok; cargo release build ok.

## 2. Integration-tested functionality (real code paths, test doubles for engines)

- Focused cross-engine candidate generation (planner predictions attach as warnings,
  never delete the comparison); manual engine override; refusal of engines that cannot
  run the artifact.
- Reasoning-headroom accounting: reply budget clamped by configured context; trials
  matched on requested work; headroom recorded per trial.
- Strata ownership: stop scoped by name+port (never a foreign session); launcher refusal
  fails fast; instance identity from Strata's own state files; cancelled-start cleanup.
- Winner-profile protection: re-runs demote but never delete; exactly one recommended;
  old profiles stay appliable by id.
- Update policies: manual/notify report only; automatic stages only, installs at a safe
  restart; rollback through Strata's own mechanism.

## 3. Not yet verified (no claims made)

- **Physically installed-app qualification in a disposable Windows environment** — not
  run: this session has no admin rights (cannot enable Windows Sandbox) and no VM; the
  qualification script also refuses, by its own safety guard, to run where the user's
  installed copy exists (`D:\Nis installed app` — untouched, as required). The packaged
  boot test (item 1) is the strongest installation evidence this session could produce;
  a prior session's full 30-check silent-install qualification (Phase 12) covered the
  same installer pipeline before these phases' changes.
- **Real update installation** (end-to-end download→stage→install of a NEW Strata
  release): only the stage/preserve/rollback paths are fixture-tested; no new release
  was installed on this machine.
- **Vision input, tool calling, ninfer end-to-end on this hardware** — unchanged from
  earlier phases' "not verified" notes.

## 4. Known blockers and remaining user-facing defects

- **Installed-app qualification** requires either a clean machine/VM or the user's
  explicit OK to upgrade the existing copy in place. (Blocker: environment, not code.)
- **Strata cold start remains ~220–250 s** for Inkling (2,523 host-expert tensors into a
  pageable RAM arena, per the engine's own log: `experts=… (280.23s)`). No documented
  Strata option changes this in 0.1.70; the residency policy mitigates it by keeping the
  model loaded across requests when the user wants that.
- **Reasoning models and reply budgets**: Inkling reasons ~1.8× the prompt length before
  answering; trials whose thinking exceeds the (context-clamped) budget are honestly
  rejected rather than scored. A user can raise context to fit.
- **The run-status wording of a cross-engine win whose engine kept its own baseline**
  reads "BASELINE KEPT" on the result card (the winner's internal conclusion); the
  stats, comparison table and saved profile are correct. Cosmetic; the durable
  classification was fixed in Phase 21 for new records.
- Automatic updates stage downloads only after the user opts in; without opt-in nothing
  is ever downloaded or installed (by design, verified).

## 5. Engine-selection behavior (summary)

`Auto` measures every compatible installed engine and keeps the verified winner under
the chosen preference metric; a named engine measures that engine only. Recommendations
are honest at every evidence level (verified > measured-in-comparison > only-compatible >
candidate), and browsing models performs zero loads or benchmarks.

## 6. Update safety (summary)

Manual (default): checks only when the user clicks. Notify: periodic metadata check while
running, banner only. Automatic: opt-in, download+stage verified version-pinned assets at
a safe moment, install at restart; busy engines defer; failures preserve the previous
engine; a measured winner is never silently replaced (profiles are fingerprint-gated per
executable, and a new engine version starts a fresh evidence family).
