<p align="center">
  <img src="docs/logo.svg" alt="NEXUS Inference Studio" width="480"/>
</p>

<h1 align="center">NEXUS Inference Studio (NIS)</h1>

<p align="center">
  <b>Find it. Optimize it. Run it — locally.</b><br/>
  A Windows desktop studio that picks the fastest <i>verified</i> inference engine
  and configuration for your models on your own hardware — then runs and chats with them,
  no account, no cloud.
</p>

---

## Why NIS exists

Most launchers guess. NIS **measures**. When you press **Auto Optimize**, NIS loads the
model on every compatible engine installed on your machine, runs real workloads with
correctness gates, and saves the verified winner — engine, configuration, and the numbers
that justify it. Every number in the UI is labeled **MEASURED**, **CALCULATED**,
**ESTIMATED**, or **UNAVAILABLE**. Unknown is shown as unknown, never as zero.

## Highlights

- **Cross-engine Auto Optimize** — a real benchmark competition between llama.cpp and
  Strata (NInfer for converted artifacts), with correctness gates, matched workloads and
  repeated verification. The winner is saved as a complete profile and survives restarts.
- **Cold-start intelligence** — recommendations know the difference between a model that
  answers in 2 seconds (already loaded) and one that needs a 3-minute load first.
  Preferences: **Fastest Inference**, **Fastest First Response**, **Memory Efficient**.
- **Model residency** — keep a model ready until you unload it, or let it unload itself
  after a configurable idle period. On Strata, NIS coordinates with the engine's own
  native idle-unload (one authoritative policy, no double-unload).
- **Honest loading UX** — engine-reported load progress (no invented percentages),
  accurate loaded/unloaded state, and actionable cold-start hints (e.g. Windows
  "Lock pages in memory" detection for large MoE expert loads).
- **Model library** — folder registration with a bounded read-only scanner, Hugging Face
  search, SHA-256-verified downloads, pre-download hardware analysis, vision projectors
  recognized but never run as models.
- **Engine manager** — discovery, identity (version + executable hash), compatibility,
  verified profile counts, and update policies (manual / notify / automatic) that are
  actually enforced, with rollback preserved.
- **Safety** — loopback-only API, per-launch API keys, engines run in a job object that
  ends with NIS, downloads SHA-verified before use, and nothing installs silently.

## The workflow

```
Find Models ──▶ My Models ──▶ Auto Optimize ──▶ Run / Chat ──▶ Dashboard
   (search /      (library,       (measured         (streaming     (live telemetry,
    download)      folders)        competition)       chat)          honest labels)
```

1. **Find Models** — search Hugging Face, get hardware-aware verdicts *before*
   downloading, or just register a folder of models you already have.
2. **My Models** — your library with verified-performance cards and **Restore Best**.
3. **Auto Optimize** — NIS benchmarks every compatible engine, verifies correctness,
   and saves the winner. You watch which engine is being measured and why each candidate
   was skipped.
4. **Run / Chat** — one click starts the winning configuration; streaming chat with
   measured first-token and tok/s counters; clean unload frees your GPU.
5. **Dashboard** — live GPU/CPU/RAM telemetry with provenance labels.

## Engines

| Engine | What it's for | Status in NIS |
|---|---|---|
| **llama.cpp** (pinned b12631, candidates like b12833) | GGUF models, dense + MoE | fully managed, verified |
| **Strata** (strata-inkling, per-architecture components) | Inkling-2-Mini and other hybrid MoE | fully managed; native idle-unload coordinated |
| **NInfer** | `.ninfer` artifacts (converted MoE) | managed install + conversion recipes |
| Maya | attach-only (no installable release) | attach and measure, never launched |

On the reference machine (RTX 3070 8 GB, Ryzen 7 3700X, 32 GB RAM), Auto Optimize
measured Strata at **23.7 tok/s decode / 186 tok/s prefill** for Inkling-2-Mini
UD-IQ4_XS — **2.2× faster** than llama.cpp's verified best — and made it the saved
default. Your numbers will be your own; that's the point.

## Getting started

### From source (one command)

```powershell
git clone https://github.com/Blacknoir/NIS.git
cd NIS
packaging\windows\run-dev.cmd
```

The launcher creates the virtualenv, fetches the pinned engine build, starts the control
plane and opens the UI at **http://127.0.0.1:7331**.

### Installer

```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build-installer.ps1
```

produces `NEXUS Inference Studio_<version>_x64-setup.exe` — a self-contained NSIS
installer (no Python or Node needed on the target machine), with a 14-check packaged
boot qualification run as part of every build.

### OpenAI-compatible API (from other apps, this computer only)

```bash
curl http://127.0.0.1:7331/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

## Architecture in one paragraph

A Tauri desktop shell spawns a local **control plane** (FastAPI, loopback-only) that owns
every engine process in a Windows job object. A **BackendAdapter** contract (probe,
inspect, validate, launch, measure) keeps engines swappable; the **AutoTuner** runs a
staged, planner-filtered search with correctness gates; a **BenchmarkRunner** records
repeats with percentiles; the **engine manager** tracks identity and update policies;
profiles, benchmarks and optimization history live in a local SQLite database that
survives restarts. The React UI polls the same API the chat proxy serves — nothing is
hidden behind the scenes.

```
apps/desktop/ui/        # React UI (served by the control plane, shown in the desktop app)
apps/desktop/src-tauri/ # desktop shell: owns the control service, starts/stops it with the app
services/control/       # FastAPI control plane, SQLite state, runtime supervisor
services/hub/           # Hugging Face catalog, resumable verified downloads, model library
services/hardware/      # NVML/psutil/CIM profiler, stable hardware fingerprint
services/backends/      # engine adapters (llama.cpp, Strata, NInfer), process containment
services/models/        # GGUF and .ninfer metadata readers
services/performance/   # memory planner, predictor, benchmark runner, load-time evidence
services/optimizer/     # Auto Optimize search and cross-engine verification
services/telemetry/     # 500 ms collector with provenance labels
tests/unit/             # ~500 unit/integration tests
packaging/windows/      # installer build, boot test, update acceptance, dev launcher
docs/audits/            # benchmark audits, acceptance reports, cold-start investigation
```

## Testing & verification

```powershell
.venv\Scripts\python -m pytest tests/unit -q      # ~500 tests
cd apps\desktop\ui; npm test; npm run build       # UI logic + TypeScript + production build
powershell -File packaging\windows\boot_test.py   # 14-check packaged-service qualification
.venv\Scripts\python packaging\windows\update_acceptance.py   # 8-check update acceptance
```

Every release claim in `docs/` links to evidence files under `reports/` or
[`docs/audits/`](docs/audits). See [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md)
for the phase-by-phase, evidence-linked changelog — including what is **not** verified.

## License

NIS is released under the **[NIS Community License](LICENSE)** — in one sentence:
**use it, learn from it, build on it, share it — but keep the credit, and don't tell
people you wrote it.** Free for personal, educational and commercial use with visible
attribution; rebranding or passing the project off as your own is not permitted.
Third-party engines and libraries (llama.cpp, Strata, NInfer, Tauri, FastAPI, React…)
keep their own licenses.

## Compatibility

Windows 10/11 x64 · NVIDIA CUDA GPUs (13.5 or 12.4 runtimes for the pinned llama.cpp
build; Vulkan and CPU builds available) · no account, no telemetry, no cloud calls
beyond Hugging Face search/downloads and engine release checks you trigger.

---

## 💖 Support the project

NIS is free, open and local-first — built in the open with a stubborn respect for the
difference between MEASURED and ESTIMATED. If it saves you time (or VRAM), please
consider donating: every contribution funds more engine integrations, more hardware
testing, and faster fixes. Even a coffee keeps the GPUs spinning at night.

| Chain | Address |
|---|---|
| ☀️ **Solana (SOL)** | `G4rXdNKpPMuL2J7crxGS8ArPHynyfW4NSrPrcyK2ES8R` |
| ⚡ **Litecoin (LTC)** | `ltc1q0tdpadsaneuspuyk79txmct30utw6nar3w3fyt` |
| 💧 **XRP** | `rfP3BBYHBrmTGgrHskcbZ5oqkAVdwFo4jb` |

> **Want NIS to keep updating?** New engines, new optimizations, more honest benchmarks
> — all take GPU-hours and late nights. If you can, help us by donating. Thank you for
> every satoshi, litoshi and drop. 🙏

---

<p align="center">
  <sub>MEASURED, not promised. — The NIS team</sub>
</p>
