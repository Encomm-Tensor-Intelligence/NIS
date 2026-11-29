# Public release qualification · Windows x64

**Decision: engineering preview.** A freshly frozen service starts and stops normally with no model loaded. The release installer in the checkout predates these corrections. An installed application performing correct inference, surviving upgrade and preserving external models remains the acceptance target.

| State | Scope and evidence |
|---|---|
| Implemented and verified here | SQLite lifecycle, migration/import, per-model history, failure and interruption records, one-service ownership, atomic winner publication, profile reload, optimizer ranking and chat through FastAPI with a stand-in engine. Real local GGUF headers, binary architecture lookup, pinned llama help probe. Production TS build. Fresh frozen service, bundled UI, empty library and optimization history, isolated data directory and clean shutdown |
| Implemented; hardware or desktop verification pending | First-launch guided search, native/fallback folder picking, custom download destination, zero-copy reuse, NInfer installation and preparation, result cards, restore, inference and telemetry on real engines. Tests cover public APIs and UI logic; there was no interactive WebView session here. Historical physical runs predate these changes |
| Incomplete | Fresh installer/upgrade/uninstall on a clean account, offline and interrupted engine installation, confirmed multi-shard download as a unit, signed/reproducible delivery, cross-hardware accuracy, real-template qualification and end-to-end evidence from hardware |
| Broken in the audited starting snapshot | Server objective rejected all measured bursts; some wrong arithmetic answers passed; legacy hardware grouping contaminated model holdouts; split KV could eliminate viable hybrid placements; packaged NInfer extractor missing. Corrected in source and the scratch service build |
| Unsupported as public claims | Universal fastest configuration, multi-GPU tuning, verified non-NVIDIA acceleration, native macOS/Linux distributions, authenticated remote multi-user service, managed Maya execution |

## Validation record

Commands ran from the repository root unless noted. Python service tests used unique temporary state directories. Hardware discovery and binary help probes are separate from inference.

| Command | Result |
|---|---|
| Initial .venv/Scripts/python -m pytest tests/unit -q, with temporary NIS_DATA_DIR, NIS_LOG_DIR and NIS_MODELS_DIR | 341 passed, one path test failed because its fallback assertion inherited NIS_MODELS_DIR. Made its environment explicit |
| .venv/Scripts/python -m pytest tests/unit/test_control_plane.py tests/unit/test_phase12_validation.py tests/unit/test_research.py -q -k "server_objective or confirmed_legacy or status_requires_scored or visible_integer or observation_carries" --tb=line | Before repairs, 7 failed, 2 passed, 50 deselected. After repairs the entire three-file suite passed all 59 then-existing tests |
| Intermediate .venv/Scripts/python -m pytest tests/unit -q --tb=line | 348 passed, two old feasibility fixtures failed because the corrected hybrid placement now fits. Retained the fallback and CPU-alternative scenarios with hardware/geometry that actually exercise them and added the 8 GiB hybrid case |
| Final .venv/Scripts/python -m pytest tests/unit -q --tb=line | **351 passed**, 4 warnings, 100.22 s. Deprecation warnings concern test client, event loop and WebSockets. Optimizer lifecycle uses a real HTTP stand-in; retrieval speeds in its fixtures have no hardware meaning |
| npm.cmd test and npm.cmd run build, apps/desktop/ui | **19 passed**. tsc --noEmit and Vite production build succeeded, 47 modules |
| cargo check --locked and cargo test --locked, apps/desktop/src-tauri | Both succeeded. Rust test binary contains **0 tests** |
| .venv/Scripts/python packaging/windows/boot_test.py on pre-existing package before extending the smoke suite | 11 passed. This did not catch the missing 7zr executable |
| .venv/Scripts/pyinstaller packaging/windows/nis-control.spec --distpath "$auditPkg/dist" --workpath "$auditPkg/build" --log-level WARN followed by .venv/Scripts/python packaging/windows/boot_test.py "$auditPkg/dist/nis-control/nis-control.exe" | **13 passed**, process exited 0. PyInstaller warned about hidden import tzdata; no failure on tested paths. auditPkg was a fresh temporary folder. No overwrite of the tracked sidecar or existing installer |
| Windows installer inspection | Existing NSIS setup found, 22,465,963 bytes; build recipe, Tauri bundle paths, lifecycle and qualification harness inspected. No install/uninstall transaction on this user account. Previously reported 30 checks are historical |

## Shortest release path

1. Freeze an identifiable source tree and dependency versions. Build the full installer from it in a clean Windows account. Verify helper and engine provenance, licensing inventory, digest and rollback. Run install/upgrade/uninstall with a preserved profile and external model sentinel, default port occupied, no developer tools and normal user permissions.
2. Click through Find Models → folder or split download → Optimize → results → restart → Restore → Chat in the installed WebView. Include an interrupted run, a failed candidate, a reused historical result and an unavailable engine. Check the actual settings on the backend command line. Compare cached labels with the live telemetry display.
3. Run the first three experiments in the performance report on the reference machine. Require visible correct output and per-request counts, then test a CPU-only machine and a different VRAM class. Publish only those hardware/engine combinations that pass.
4. Record predictions before downloads, including failed loads. Publish measured error, abstention and coverage by hardware/architecture. Promote new placement or scheduler policies only after matched comparisons beat the incumbent and do not regress tails or correctness.

The [implementation ledger](NIS_PRIORITIZED_IMPROVEMENTS.md) records the repaired source paths and residual risks. The [experiment register](NIS_PERFORMANCE_OPPORTUNITIES.md) defines the physical work left for explicit authorization.
