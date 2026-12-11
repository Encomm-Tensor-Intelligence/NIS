"""NEXUS Inference Studio control plane.

FastAPI app: REST + WS on 127.0.0.1 (loopback only by default), OpenAI-compatible
/v1 proxy to the active backend, static UI serving for the packaged app.
Nulls are returned for unknown predictions — never zeros (spec A6/B2).
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Optional, Literal

import httpx
import psutil
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..backends.llamacpp import LlamaCppAdapter
from ..backends.ninfer import NInferAdapter
from ..backends.base import RuntimeConfig, ExternalServerAdapter, validate_common, loopback_client
from ..backends.placement import verify_placement_vs_config
from ..backends.registry import ReleaseInstaller, BACKEND_CATALOG
from ..backends.prepare import prepare_for_backend
from ..backends.ninfer_convert import (
    NinferConverter, ConvertError, ConvertCanceled, recipe_for, conversion_disk_need_bytes,
)
from ..control.db import DB, now_iso, DEFAULT_EVIDENCE_TTL_HOURS
from ..control.runtime import RuntimeManager
from ..control.jobs import JobRegistry
from ..control.security import LoopbackGuard
from ..control.inference import InferenceMonitor
from ..hardware.profiler import scan as hw_scan, hardware_fingerprint, probe_gpus
from ..hub.catalog import Catalog
from ..hub.remote import HubInspector, RepoMemo
from ..hub.preflight import PreflightService
from ..hub.downloads import DownloadManager
from ..hub.library import ModelLibrary
from ..models.gguf import (read_metadata, read_metadata_shards, arch_of, architecture_summary,
                           artifact_role, expert_memory_split, GgufError)
from ..models.ninfer import read_ninfer_manifest, NinferManifestError, quant_label
from ..performance.memory_plan import memory_plan, ninfer_memory_plan, recommend_placement, summarize_gap
from ..performance.predictor import predict
from ..performance.evidence import evidence_identity, evidence_reusable, resource_band
from ..performance.benchmarks import BenchmarkRunner
from ..performance.competition import CompetitionRunner
from ..optimizer.tuner import AutoTuner, matched_trials, score, workload_of
from ..telemetry.collector import TelemetryCollector
from .. import paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("nis.control")

ROOT = paths.bundle_root()
DATA_DIR = paths.data_dir()
MODELS_DIR = paths.models_dir()


def find_backend_exe() -> str:
    """Pinned llama.cpp server: env override, then the user store, then the bundled store."""
    env = os.environ.get("NIS_LLAMA_SERVER")
    if env:
        return env
    for base in paths.backend_store_dirs():
        candidate = base / "llama.cpp" / BACKEND_CATALOG["llama.cpp"]["installed"] / "bin" / "llama-server.exe"
        if candidate.is_file():
            return str(candidate)
    return str(paths.backend_store_dir() / "llama.cpp" / BACKEND_CATALOG["llama.cpp"]["installed"] / "bin" / "llama-server.exe")


def find_ninfer_exe() -> str | None:
    """Newest installed ninfer-serve, searched user store first then bundled."""
    found: list[Path] = []
    for base in paths.backend_store_dirs():
        found += list((base / "ninfer").glob("*/pkg/*/ninfer-serve.exe"))
    return str(sorted(found)[-1]) if found else None


BACKEND_EXE = find_backend_exe()
CONTROL_PORT = int(os.environ.get("NIS_CONTROL_PORT", "7331"))
UI_DIST = (ROOT / "ui") if paths.is_frozen() else (ROOT / "apps" / "desktop" / "ui" / "dist")
SESSION_ID = os.environ.get("NIS_SESSION_ID") or secrets.token_hex(8)
# Optional notice shown at the top of every screen (e.g. a test instance must say so).
BANNER = (os.environ.get("NIS_BANNER") or "").strip() or None

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

db = DB(DATA_DIR / "nis.sqlite3")
telemetry = TelemetryCollector()
inference = InferenceMonitor()
catalog = Catalog()
# Pre-download analysis: bounded metadata reads against the Hub, never weights.
hub_inspector = HubInspector(token_getter=catalog._token_getter)
_repo_memo = RepoMemo()
preflight = PreflightService(
    db, hub_inspector,
    hardware=lambda: (_state.get("hardware"), _state.get("hardware_fingerprint")),
    adapter=lambda: _state.get("adapter"))
downloads = DownloadManager(db, MODELS_DIR)
library = ModelLibrary(db)
converter = NinferConverter(db, DATA_DIR)
jobs = JobRegistry()

@asynccontextmanager
async def lifespan(app):
    with db.service_lease():
        try:
            await startup()
            yield
        finally:
            await shutdown()


app = FastAPI(title="NEXUS Inference Studio Control Plane", version="1.1.0", lifespan=lifespan)
app.add_middleware(LoopbackGuard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173",
                   f"http://127.0.0.1:{CONTROL_PORT}", "http://tauri.localhost", "https://tauri.localhost"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: dict[str, Any] = {
    "adapter": None,
    "ninfer_adapter": None,
    "hardware": None,
    "hardware_scanned_at": None,
    "hardware_fingerprint": None,
    "optimize_jobs": {},     # id -> {"task":..., "tuner":...} (kept after completion for status)
    "optimize_events": {},   # id -> last event
    "bench_progress": {},    # id -> dict (kept for polling after completion)
    "backend_installs": {},  # id -> progress dict
    "installers": {},        # backend_id -> info
    "firstlaunch": None,     # cached suggestions
}


def get_adapter() -> LlamaCppAdapter:
    a = _state["adapter"]
    if a is None:
        # Phase 17 Step 6 — an activated candidate (stored preference, set through the UI)
        # replaces the runtime adapter WITHOUT touching the pinned binary on disk: the
        # stable build stays installed, and profiles are fingerprint-gated per executable
        # hash, so switching engines never loses or mixes optimized profiles. Anything
        # wrong with the candidate falls back to the pinned build.
        pref = None
        try:
            pref = db.get_json("llama_active_candidate") or {}
        except Exception:
            pref = {}
        path = pref.get("path")
        if path and Path(path).is_file():
            try:
                a = LlamaCppAdapter(path)
                a.evidence = db
                _state["adapter"] = a
                _state["active_candidate"] = {"path": path, "build": pref.get("build")}
                return a
            except Exception as e:
                log.warning("activated candidate %s could not load (%s); using the pinned build", path, e)
        a = LlamaCppAdapter(BACKEND_EXE)
        a.evidence = db
        _state["adapter"] = a
    return a


runtime = RuntimeManager(None)  # adapter set at startup probe
runner = BenchmarkRunner(None, telemetry, db)
runner.monitor = inference


async def sync_backend_pid() -> None:
    """Feed the supervised backend's PID to the telemetry sampler (Phase F)."""
    try:
        a = runtime.adapter
        pid = None
        if a is not None and runtime.state == "ready" and getattr(a, "alive", lambda: True)():
            health = await a.health()
            pid = health.get("pid")
        telemetry.set_backend_pid(pid)
    except Exception:
        pass


async def live_memory() -> tuple[int | None, int | None]:
    """Free VRAM (GPU 0) and available RAM right now, from the live sampler.

    The persisted hardware scan can be hours old; a feasibility check made
    against stale free-memory numbers is wrong whenever another program (or
    NIS itself) has loaded a model since.
    """
    vram_signal, ram_signal = telemetry.signals["gpu_vram_free_mib"], telemetry.signals["ram_available_mib"]
    fresh = lambda s: s.last is not None and s.last_ts is not None and time.time() - s.last_ts < 5  # noqa: E731
    vram, ram = vram_signal.last, ram_signal.last
    try:
        if not fresh(vram_signal) or not fresh(ram_signal):
            gpus, _, _, _ = await asyncio.to_thread(probe_gpus)
            vram = gpus[0].vram_free_mib if gpus else None
            ram = int(psutil.virtual_memory().available / 1048576)
    except Exception:
        pass
    return vram, ram


def gpu_total_mib() -> int | None:
    gpus = (_state["hardware"] or {}).get("gpus") or []
    return gpus[0].get("vram_total_mib") if gpus else None


_backend_client: tuple[Any, Any] | None = None


def backend_http() -> httpx.AsyncClient:
    """One reused HTTP client for all traffic to the local inference backend.

    Building a client costs ~250 ms on some machines (TLS context setup). Paying
    that per chat message would delay every reply; paying it inside a timed trial
    would inflate time-to-first-token. The backend is plain loopback HTTP.
    """
    global _backend_client
    loop = asyncio.get_running_loop()
    if _backend_client is None or _backend_client[1] is not loop:
        _backend_client = (loopback_client(httpx.Timeout(connect=10, read=None, write=10, pool=10)), loop)
    return _backend_client[0]


async def runtime_poll() -> None:
    """Reconcile runtime state with reality (crashed backends, measured placement)."""
    await runtime.poll()
    await sync_backend_pid()


async def startup() -> None:
    log.warning("NIS-BOOT-MARKER v8 session=%s frozen=%s data=%s", SESSION_ID, paths.is_frozen(), DATA_DIR)
    await telemetry.start()
    try:
        adapter = get_adapter()
        await adapter.probe()
        runtime.adapter = adapter
        runner.adapter = adapter
    except Exception as e:
        log.error("backend probe failed: %s", e)
    try:
        await ensure_ninfer_probed()
    except Exception as e:
        log.info("ninfer not probed: %s", e)
    try:
        strata = await ensure_strata_probed()
        if strata is not None:
            log.info("Strata %s discovered (%s)", strata.manifest.executable_version,
                     "; ".join(strata.manifest.notes))
    except Exception as e:
        log.info("strata not probed: %s", e)
    _start_update_scheduler()
    _start_residency_watch()
    # restore last hardware scan so estimator works before first scan in this process
    last = db.get_json("hardware_last_scan")
    if last:
        _state["hardware"] = last.get("hardware")
        _state["hardware_scanned_at"] = last.get("scanned_at")
        _state["hardware_fingerprint"] = last.get("fingerprint")
    downloads.restore()
    # A run still marked RUNNING at startup never finished: the process died under it. Its
    # measured trials stay; the record says INTERRUPTED instead of pretending it is going.
    legacy = db.import_legacy_opt_runs()
    if legacy:
        log.warning("imported %d optimization result(s) saved before the results history existed", legacy)
    interrupted = db.mark_interrupted_optimizations()
    if interrupted:
        log.warning("%d optimization run(s) were interrupted by a previous shutdown; marked as INTERRUPTED", interrupted)
    if not _state["hardware"]:
        # One inexpensive identity scan at first launch so the estimator has GPU/RAM totals.
        # NVML queries and CPU enumeration only — no inference, no model load.
        try:
            await scan_hardware()
        except Exception as e:
            log.info("initial hardware scan failed: %s", e)


async def shutdown() -> None:
    await jobs.shutdown()
    await runtime.stop()
    await telemetry.stop()
    for key in ("update_scheduler_task", "residency_task"):
        task = _state.get(key)
        if task is not None:
            task.cancel()


# --------------------------------------------------------------------------
# Engine update scheduling (Phase 21 — policies that actually execute)
# --------------------------------------------------------------------------
_UPDATE_CHECK_INTERVAL_MIN = 30      # notify/automatic engines are re-checked on this cadence


def _start_update_scheduler() -> None:
    """Arm the periodic engine-update check (one background task for the process)."""
    if _state.get("update_scheduler_task") is not None:
        return
    _state["update_scheduler_task"] = asyncio.create_task(_update_scheduler_loop())


async def _update_scheduler_loop() -> None:
    # Settle first: hardware scan, downloads restore and probes run at startup.
    await asyncio.sleep(15)
    while True:
        try:
            await check_engine_updates_periodic()
        except asyncio.CancelledError:
            return
        except Exception as e:                     # noqa: BLE001 — a failed check is logged, never fatal
            log.info("engine update check failed: %s", e)
        interval_min = float(db.setting("update_check_interval_minutes", _UPDATE_CHECK_INTERVAL_MIN)
                             or _UPDATE_CHECK_INTERVAL_MIN)
        await asyncio.sleep(max(5.0, interval_min * 60))


def _update_watchlist() -> list[str]:
    """Engines whose policy asks NIS to check for updates by itself."""
    from ..backends.engine_manager import _policy_for
    return [e for e in ("strata", "llama.cpp", "ninfer") if _policy_for(db, e) in ("notify", "automatic")]


async def check_engine_updates_periodic(manual: bool = False) -> dict[str, Any]:
    if _state.get("updating"):
        return {"running": True, "engine": _state["updating"]}
    try:
        return await _check_updates(manual)
    finally:
        _state.pop("updating", None)


async def _check_updates(manual: bool) -> dict[str, Any]:
    """Run the update policies that asked to be checked (notify/automatic), once.

    Never runs while inference or an exclusive job is busy: the results are
    recorded and the check is retried on the next tick.
    """
    from ..backends import engine_manager
    from ..backends.strata import terminal_version
    ids = ["strata", "llama.cpp", "ninfer"] if manual else _update_watchlist()
    if not ids:
        return {"checked": [], "results": []}
    busy = engine_manager.is_engine_busy(runtime.state, active_benchmark=bool(jobs.running_exclusive()))
    if busy:
        out = {"checked": [], "deferred_busy": True, "results": [], "checked_at": now_iso()}
        db.set_json("engine_update_notifications", out)
        return out
    results: list[dict[str, Any]] = []
    for engine_id in ids:
        _state["updating"] = engine_id
        installed = None
        if engine_id == "strata":
            installed = terminal_version()
        elif engine_id == "ninfer":
            exe = find_ninfer_exe()
            installed = Path(exe).parents[2].name if exe else None
        elif engine_id == "llama.cpp":
            pref = db.get_json("llama_active_candidate") or {}
            installed = pref.get("build") if pref.get("path") and Path(pref["path"]).is_file() else (
                BACKEND_CATALOG["llama.cpp"]["installed"] if Path(BACKEND_EXE).is_file() else None)
        if not installed:
            results.append({"engine_id":engine_id, "action":"skipped", "reason":"Not installed"})
            continue
        results.append(await asyncio.to_thread(
            engine_manager.check_and_enforce_updates, db, engine_id,
            engine_busy=busy, installed_version=installed))
        if results[-1]["action"] == "installed" and engine_id == "strata":
            _state["strata_adapter"] = None
            await ensure_strata_probed()
    db.set_json("engine_update_notifications", {"checked_at": now_iso(),
                                                "deferred_busy": busy, "results": results})
    return {"checked": ids, "deferred_busy": busy, "results": results}


@app.get("/api/backends/update-notifications")
async def update_notifications() -> dict[str, Any]:
    """The latest periodic policy check, for the Inference Engines panel."""
    return {**(db.get_json("engine_update_notifications") or {"checked_at": None, "results": []}),
            "running": _state.get("updating")}


# --------------------------------------------------------------------------
# Model residency (Phase 22): what happens to a loaded model the user is not using.
# --------------------------------------------------------------------------
_RESIDENCY_CHECK_S = 20

def _start_residency_watch() -> None:
    if _state.get("residency_task") is not None:
        return
    _state["residency_task"] = asyncio.create_task(_residency_loop())


async def _residency_loop() -> None:
    await asyncio.sleep(20)                      # settle at startup
    while True:
        try:
            await maybe_idle_unload()
        except asyncio.CancelledError:
            return
        except Exception as e:                   # noqa: BLE001 — logged, never fatal
            log.info("residency check failed: %s", e)
        await asyncio.sleep(_RESIDENCY_CHECK_S)


async def maybe_idle_unload() -> dict[str, Any] | None:
    """Stop a loaded model after its configured quiet period — only when the user
    asked for it (the residency policy), nothing is streaming, no optimizer holds
    the runtime, and the quiet period has really elapsed. A manual Unload always
    stops the process outright; this path never keeps a GPU process alive secretly."""
    if db.setting("model_residency", "until_stopped") != "unload_after_idle":
        return None
    if runtime.state != "ready" or runtime.owned_by():
        return None
    if inference.active > 0:
        return None
    applied = runtime.applied or {}
    if applied.get("residency_unload_s"):
        # The engine unloads itself natively (Strata `--set idle-unload=N`): one
        # authoritative mechanism, so the NIS watcher must not also stop it.
        return None
    idle_budget_min = float(db.setting("model_idle_unload_minutes", 10) or 10)
    last = inference.last_activity_wall or runtime.started_at
    if last is None:
        return None
    idle_s = time.time() - float(last)
    if idle_s < idle_budget_min * 60:
        return None
    who = runtime.artifact_id or "model"
    log.warning("residency policy: %s idle for %.0f s (limit %0.f min) — unloading",
                who, idle_s, idle_budget_min)
    await runtime.stop()
    note = (f"Unloaded '{who}' automatically after {idle_budget_min:.0f} minutes of no use "
            "(model residency: unload after idle).")
    runtime.detail = note
    db.set_json("residency_last_unload", {"artifact_id": who,
                                          "idle_s": round(idle_s, 1), "at": now_iso(),
                                          "note": note})
    return {"unloaded": who, "idle_s": round(idle_s, 1)}


@app.get("/api/runtime/residency")
async def residency_status() -> dict[str, Any]:
    """The current residency policy and, when it fired, the last automatic unload."""
    policy = db.setting("model_residency", "until_stopped")
    idle_min = float(db.setting("model_idle_unload_minutes", 10) or 10)
    idle_s = None
    if runtime.state == "ready":
        last = inference.last_activity_wall or runtime.started_at
        if last is not None:
            idle_s = round(time.time() - float(last), 1)
    return {"policy": policy, "idle_unload_minutes": idle_min,
            "state": runtime.state, "idle_s": idle_s,
            "last_auto_unload": db.get_json("residency_last_unload")}


@app.post("/api/backends/update-check")
async def run_update_check_now() -> dict[str, Any]:
    """Check every engine on the notify/automatic watchlist right now (manual trigger)."""
    return await check_engine_updates_periodic(manual=True)


# The uvicorn server while this module runs as a process. /api/shutdown sets its exit flag so
# the shutdown handler above runs (jobs canceled, engine unloaded, telemetry stopped).
_server: Any = None
_WATCH_INTERVAL_S = 1.5          # how often the parent watch looks for the desktop shell


def _request_exit() -> None:
    if _server is not None:
        _server.should_exit = True
    else:
        log.info("shutdown requested, but this control plane is embedded in another process")


@app.post("/api/shutdown")
async def request_shutdown() -> dict[str, Any]:
    """Stop the control plane cleanly. The desktop shell calls this when the user quits the app."""
    log.info("shutdown requested over loopback")
    asyncio.get_running_loop().call_later(0.2, _request_exit)
    return {"ok": True, "stopping": True}


def _watch_parent(server: Any) -> None:
    """Stop when the desktop shell that started this process is gone.

    The shell owns the control plane and normally stops it through /api/shutdown. If the
    shell crashes or is killed instead, nothing would ask — and a loaded model would keep
    its GPU memory with no window left to unload it. Armed only when the shell asks
    (NIS_PARENT_WATCH=1): a control plane started by hand is never stopped this way.
    """
    if os.environ.get("NIS_PARENT_WATCH") != "1":
        return
    try:
        import psutil
        # The shell names itself. The process that started us may be only a launcher: a
        # virtual environment's pythonw.exe runs the real interpreter as its own child.
        pid = int(os.environ.get("NIS_PARENT_PID") or os.getppid())
        parent = psutil.Process(pid)
    except Exception as e:                                      # no psutil, or no shell to watch
        log.info("parent watch not armed: %s", e)
        return

    def watch() -> None:
        while True:
            time.sleep(_WATCH_INTERVAL_S)
            if not parent.is_running():                         # compares creation time: PID reuse is safe
                log.warning("the desktop shell is gone; stopping the control plane")
                server.should_exit = True
                return

    threading.Thread(target=watch, name="nis-parent-watch", daemon=True).start()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class StartRequest(BaseModel):
    # Unknown keys are a client bug or a typo; reject them instead of silently ignoring.
    model_config = {"extra": "forbid"}

    artifact_id: str
    backend_id: str = "llama.cpp"
    context_tokens: int = 8192
    gpu_layers: Optional[int] = 999    # None = backend auto-fit (verified b12631)
    flash_attn: str = "auto"
    kv_k: str = "auto"
    kv_v: str = "auto"
    threads: Optional[int] = None
    batch: Optional[int] = None
    ubatch: Optional[int] = None
    parallel_slots: int = 1
    cpu_moe: bool = False
    n_cpu_moe: Optional[int] = None
    moe_cache_mib: int = 0
    moe_cache_cpu_share: float | None = None
    load_mode: Optional[str] = None
    mmproj_path: Optional[str] = None
    # Any other RuntimeConfig field (ubatch, cache_ram_mib, ninfer's expert_dma_share /
    # expert_host_mib / host_kv_mib / kv_headroom_mib, extra_args). Unknown keys are
    # rejected with a precise message instead of reaching the backend.
    extra: dict[str, Any] = Field(default_factory=dict)


class EstimateRequest(BaseModel):
    artifact_id: str
    backend_id: str = "llama.cpp"
    context_capacity_tokens: int = 32768
    planned_prompt_tokens: int = 4096
    planned_output_tokens: int = 512
    mode: str = "balanced"
    settings: dict[str, Any] = Field(default_factory=dict)


class BenchmarkRequest(BaseModel):
    artifact_id: str
    backend_id: str = "llama.cpp"
    config: dict[str, Any] = Field(default_factory=dict)
    workloads: list[dict[str, int]] = Field(default_factory=lambda: [
        {"prompt_tokens": 1024, "output_tokens": 256},
    ])
    repeats: int = 2
    context_tokens: int = 4096


class OptimizeRequest(BaseModel):
    deep_search: bool = False  # use each engine’s full candidate plan in Auto mode
    artifact_id: str
    objective: Literal["balanced", "speed", "prefill", "ttft", "max_context", "server"] = "balanced"
    context_tokens: int = Field(4096, gt=0)   # the user's choice: never capped by a speed prediction
    workload: str = "balanced"                # Phase 15 A5: shape of use the search optimizes for
    refresh: bool = False
    concurrency: int = Field(2, ge=2)
    # Phase 21: "auto" measures every compatible installed engine (focused candidates,
    # one verified cross-engine winner); naming an engine benchmarks that engine only.
    engine: Literal["auto", "llama.cpp", "strata", "ninfer"] = "auto"
    # Fastest inference follows the selected objective. Alternative rankings
    # compare load + first token or peak VRAM when all finalists report it.
    preference: Literal["fastest_inference", "fastest_first_response", "memory_efficient"] = "fastest_inference"


# --------------------------------------------------------------------------
# Health / hardware / backends
# --------------------------------------------------------------------------
@app.get("/api/health")
async def health() -> dict[str, Any]:
    await runtime_poll()
    hw = _state["hardware"]
    return {
        "ok": True,
        "app": "nis-control",
        "version": app.version,
        "session_id": SESSION_ID,
        "banner": BANNER,
        "backend": runtime.adapter.manifest.executable_version if runtime.adapter else None,
        "backend_ready": runtime.state == "ready",
        "runtime": runtime.status(),
        "hardware_scanned": hw is not None,
        "models_dir": str(MODELS_DIR),
        "data_dir": str(DATA_DIR),
        "jobs": {"exclusive": jobs.running_exclusive(), "background": jobs.running_background()},
    }


@app.get("/api/hardware")
async def get_hardware() -> dict[str, Any]:
    if _state["hardware"] is None:
        return {"scanned": False, "message": "run POST /api/hardware/scan"}
    return {"scanned": True, "scanned_at": _state["hardware_scanned_at"],
            "fingerprint": _state["hardware_fingerprint"], **_state["hardware"]}


@app.post("/api/hardware/scan")
async def scan_hardware() -> dict[str, Any]:
    # PowerShell/CIM lookups take seconds; keep them off the event loop so the UI stays responsive.
    rep = await asyncio.to_thread(hw_scan)
    _state["hardware"] = {**rep.__dict__, "gpus": [g.__dict__ for g in rep.gpus]}
    _state["hardware_scanned_at"] = now_iso()
    # Stable identity of the compute hardware (never free-memory readings).
    fp = hardware_fingerprint(rep)
    _state["hardware_fingerprint"] = fp
    db.set_json("hardware_last_scan", {"hardware": _state["hardware"],
                                       "scanned_at": _state["hardware_scanned_at"],
                                       "fingerprint": fp})
    db.exec("INSERT OR REPLACE INTO hardware_fingerprints(id,fingerprint,scanned_at) VALUES(?,?,?)",
            (fp, json.dumps({"os_build": rep.os_build, "cpu_model": rep.cpu_model,
                             "gpus": [[g.name, g.vram_total_mib, g.driver_version] for g in rep.gpus]})[:2000],
             _state["hardware_scanned_at"]))
    return {"scanned": True, "fingerprint": fp, "scanned_at": _state["hardware_scanned_at"],
            **_state["hardware"]}


def _gpu_list() -> list[dict[str, Any]]:
    return (_state["hardware"] or {}).get("gpus") or []


async def maya_status() -> dict[str, Any]:
    """Maya is not a general GGUF engine: evidence-based status, never a hardcoded verdict.

    It serves a fixed set of very large MoE models through its own server with an
    OpenAI-compatible API, ships no release binaries, and must be built from
    source. NIS can attach to a running Maya server; it cannot launch or tune one.
    """
    from ..backends.registry import toolchain_probe
    cat = BACKEND_CATALOG["maya"]
    if _state.get("toolchain") is None:
        _state["toolchain"] = await asyncio.to_thread(toolchain_probe)
    tc = _state["toolchain"]
    release = db.get_json("maya_release_check") or {
        "checked_at": None,
        "note": f"release {cat['release_tag_checked']} ships no assets (verified via GitHub API 2026-11-23)",
    }
    build_ready = bool(tc.get("nvcc") and tc.get("msvc") and tc.get("python_310_plus"))
    return {
        "backend_id": "maya", "present": False, "managed": False, "status": "ATTACH_ONLY",
        "upstream": f"github.com/{cat['repo']}",
        "reason": ("Maya runs a fixed set of very large MoE models from its own server "
                   f"(http://127.0.0.1:{cat['default_port']}); NIS can attach to a running server and measure it, "
                   "but cannot launch, configure or tune it"),
        "release": release,
        "build_prerequisites": {"cuda_toolkit_nvcc": tc.get("nvcc"), "msvc": tc.get("msvc"),
                               "python_310_plus": tc.get("python_310_plus"), "git": tc.get("git"),
                               "all_present": build_ready},
        # The prerequisites are reported structured just above; this only says what to do next.
        "build_note": (None if build_ready else
                       "Install the missing tools yourself, then enter the Maya folder above and use "
                       "\u201cCheck latest release and prerequisites\u201d, which runs Maya's own "
                       "START-MAYA.bat --check"),
        "checkout_dir": db.get_kv("maya_checkout_dir"),
        "default_port": cat["default_port"],
    }


@app.get("/api/backends")
async def backends() -> list[dict[str, Any]]:
    from ..backends.registry import LLAMA_VARIANTS, recommend_llama_variant
    out: list[dict[str, Any]] = []
    a = _state.get("adapter")
    if a is None or not Path(getattr(a, "exe", BACKEND_EXE)).is_file() or not a.manifest.verified_flags_verified_at:
        rec = recommend_llama_variant(_gpu_list())
        out.append({
            "backend_id": "llama.cpp", "present": False, "managed": True,
            "reason": f"executable not found: {BACKEND_EXE}", "status": "MISSING",
            "install": {"recommended": rec["variant"], "reason": rec["reason"],
                        "variants": {k: {"label": v["label"],
                                         "download_mib": round(sum(x[2] for x in v["assets"]) / 1048576)}
                                     for k, v in LLAMA_VARIANTS.items()}},
        })
    else:
        m = a.manifest
        out.append({
            "backend_id": "llama.cpp", "present": True, "managed": True, "active": runtime.adapter is a,
            "version": m.executable_version, "build": m.build, "commit": m.commit,
            "executable": str(a.exe), "sha256": m.executable_sha256,
            "formats": m.formats, "modalities": m.modalities,
            "verified_flags": m.verified_flags,
            "architectures_verified_here": sorted(m.architectures or []),
            "kv_types": list(getattr(a, "kv_types_allowed", ())),
            "tuning_dimensions": [d.__dict__ for d in a.tuning_dimensions()],
            "moe_capabilities": (a.moe_capabilities() if callable(getattr(a, "moe_capabilities", None)) else None),
            # P4 — say when the active engine differs from the catalog's pinned build:
            # evidence and profiles are fingerprint-gated per build, and the UI should
            # never let two builds read as one.
            "catalog_pin": BACKEND_CATALOG["llama.cpp"].get("installed"),
            "pin_matches_catalog": (str(m.build).lstrip("b") ==
                                    str(BACKEND_CATALOG["llama.cpp"].get("installed")).lstrip("b")),
            "notes": m.notes, "status": "READY",
        })
    # ninfer: discovered from the backend store if installed (probed singleton)
    ninfer_exe = find_ninfer_exe()
    if ninfer_exe:
        try:
            na = await ensure_ninfer_probed()
            manifest = na.manifest
            out.append({
                "backend_id": "ninfer", "present": True, "managed": True, "active": runtime.adapter is na,
                "version": manifest.executable_version,
                "executable": ninfer_exe, "sha256": manifest.executable_sha256,
                "formats": manifest.formats, "modalities": manifest.modalities,
                "verified_flags": manifest.verified_flags,
                "verified_flag_count": len(manifest.verified_flags),
                "tuning_dimensions": [d.__dict__ for d in na.tuning_dimensions()],
                "moe_capabilities": (na.moe_capabilities() if callable(getattr(na, "moe_capabilities", None)) else None),
                "notes": manifest.notes, "status": "READY" if manifest.verified_flags_verified_at else "PROBE_FAILED",
            })
        except Exception as e:
            out.append({"backend_id": "ninfer", "present": True, "status": "PROBE_FAILED",
                        "executable": ninfer_exe, "reason": str(e)[:200]})
    else:
        out.append({"backend_id": "ninfer", "present": False, "status": "NOT_INSTALLED",
                    "install": "POST /api/backends/ninfer/install",
                    "upstream": "github.com/iamwavecut/ninfer-all (Windows CUDA packages)"})
    # Phase 17: registered alternate llama.cpp builds, probed in place. An activated
    # candidate (UI preference) is the active runtime adapter after restart.
    active_cand = None
    try:
        active_cand = db.get_json("llama_active_candidate")
    except Exception:
        active_cand = None
    try:
        cands = _llama_candidates()
        if cands:
            out.append({"backend_id": "llama.cpp-candidates", "candidates":
                        [await _probe_candidate(c) for c in cands],
                        "activated": active_cand,
                        "note": ("registered alternate builds; an activated candidate becomes the "
                                 "runtime adapter after restart — the pinned binary is never replaced")})
    except Exception as e:                          # noqa: BLE001
        log.info("candidate listing failed: %s", e)
    out.append(await maya_status())
    for attached in db.get_json("attached_servers") or []:
        out.append({"backend_id": attached["backend_id"], "present": True, "managed": False,
                    "status": "ATTACHED", "url": attached["base_url"], "formats": [],
                    "notes": ["server NIS did not launch: measurable and proxyable, not tunable"]})
    return out


class InstallRequest(BaseModel):
    asset_substr: Optional[str] = None
    variant: Optional[str] = None     # llama.cpp: cuda-13.5 | cuda-12.4 | vulkan | cpu
    force: bool = False


@app.post("/api/backends/{backend_id}/install")
async def install_backend(backend_id: str, req: InstallRequest | None = None) -> dict[str, Any]:
    """Guided backend install: pinned assets, SHA-256 verified, staged, probed, then activated."""
    from ..backends.registry import recommend_llama_variant
    if backend_id not in BACKEND_CATALOG:
        raise HTTPException(404, f"unknown backend {backend_id}")
    if backend_id == "strata":
        # Strata is installed through its own version-pinned, digest-checked pipeline:
        # download the official release assets, run the reviewed installer script, probe.
        a = await ensure_strata_probed()
        if a is not None:
            return {"status": "already-installed", "backend_id": "strata",
                    "version": a.manifest.executable_version, "notes": a.manifest.notes}
        if jobs.running_background() and any(j["kind"] == "backend-install" for j in jobs.background.values()):
            raise HTTPException(409, "a backend installation is already running")
        inst_id = uuid.uuid4().hex[:10]
        prog: dict[str, Any] = {"id": inst_id, "backend_id": "strata", "status": "starting", "events": []}
        _state["backend_installs"][inst_id] = prog

        def cb(e: dict) -> None:
            prog["events"].append({**e, "ts": time.time()})
            prog["status"] = "running"

        async def task() -> None:
            from ..backends import strata_installer
            try:
                dl = await asyncio.to_thread(strata_installer.download_release_assets,
                                             ROOT / "backend_store" / "strata" / "installer")
                if not dl.get("ok"):
                    raise RuntimeError(f"download rejected or empty: {dl.get('rejected') or 'no assets'}")
                prog["download"] = {"tag": dl.get("tag"), "files": [f["name"] for f in dl["downloaded"]],
                                    "sha256_recorded": True}
                installer_path = Path(dl["downloaded"][0]["path"])
                result = await asyncio.to_thread(strata_installer.install_from_downloaded,
                                                 ROOT / "backend_store" / "strata", installer_path)
                if not result.get("ok"):
                    raise RuntimeError(result.get("error") or "Strata installation failed")
                _state["strata_adapter"] = None
                fresh = await ensure_strata_probed()
                prog.update({"status": "done", "cli_path": result.get("cli_path"),
                             "version": fresh.manifest.executable_version if fresh else None,
                             "output": (result.get("output") or "")[-500:]})
            except asyncio.CancelledError:
                prog.update(status="canceled", error="installation canceled")
                raise
            except Exception as e:
                log.exception("strata install failed")
                prog.update(status="error", error=str(e)[:400])

        jobs.start(False, f"install-{inst_id}", "backend-install", task(), progress=prog)
        return {"install_id": inst_id, "status": "started",
                "note": "the official release installer is downloaded with its SHA-256 recorded, "
                        "then run for review — NIS never pipe-executes from the network"}
    if backend_id == "maya":
        raise HTTPException(409, "Maya has no installable release assets; attach to a running Maya server instead")
    if jobs.running_background() and any(j["kind"] == "backend-install" for j in jobs.background.values()):
        raise HTTPException(409, "a backend installation is already running")
    cat = BACKEND_CATALOG[backend_id]
    inst_id = uuid.uuid4().hex[:10]
    prog: dict[str, Any] = {"id": inst_id, "backend_id": backend_id, "status": "starting", "events": []}
    _state["backend_installs"][inst_id] = prog

    def cb(e: dict) -> None:
        prog["events"].append({**e, "ts": time.time()})
        prog["status"] = "running"
        prog["last"] = {k: v for k, v in e.items()}
        if e.get("stage") == "download" and e.get("total"):
            prog["download_progress"] = round(e["done"] / e["total"], 4)

    async def task() -> None:
        installer = ReleaseInstaller(progress_cb=cb)
        try:
            if backend_id == "llama.cpp":
                variant = (req.variant if req else None) or recommend_llama_variant(_gpu_list())["variant"]
                prog["variant"] = variant
                result = await installer.install_llama_variant(variant, progress_cb=cb, force=bool(req and req.force))
                # Installer results carry their own `status` ("installed"/"already-installed");
                # merging them as **kwargs beside the explicit status kwarg raised
                # TypeError: dict.update() got multiple values for keyword argument 'status'
                # and marked finished installs as errors. Job lifecycle state wins; the
                # installer's own value is preserved under a distinct key.
                prog.update({**result, "status": "done", "installer_status": result.get("status")})
                # Re-probe at the canonical path and make the new build the active llama.cpp adapter.
                fresh = LlamaCppAdapter(BACKEND_EXE)
                fresh.evidence = db
                await fresh.probe()
                _state["adapter"] = fresh
                if runtime.adapter is None or getattr(runtime.adapter, "backend_id", None) == "llama.cpp":
                    runtime.adapter = fresh
                runner.adapter = fresh
            else:
                substr = (req.asset_substr if req else None) or next(iter(cat["package_filters"]), "")
                dl = await installer.download_release(cat["repo"], backend_id, substr)
                prog["download"] = {"tag": dl["tag"], "verified": dl["verified"], "parts": dl["parts"]}
                first = dl["dir"] / dl["parts"][0]
                out_dir = dl["dir"] / "pkg"
                files = await asyncio.to_thread(installer.extract_multivolume, dl["dir"], first.name, out_dir)
                exes = [f for f in files if f.endswith(".exe")]
                prog.update({"status": "done", "extracted_count": len(files), "executables": exes[:12]})
                db.set_json(f"backend_install_{backend_id}",
                            {"tag": dl["tag"], "exe_dir": str(out_dir), "verified": dl["verified"],
                             "installed_at": now_iso()})
                _state["ninfer_adapter"] = None
                await ensure_ninfer_probed()
        except asyncio.CancelledError:
            prog.update(status="canceled", error="installation canceled")
            raise
        except Exception as e:
            log.exception("backend install failed")
            prog.update(status="error", error=str(e)[:400])

    jobs.start(False, f"install-{inst_id}", "backend-install", task(), progress=prog)
    return {"install_id": inst_id, "status": "started",
            "note": "assets are SHA-256 verified against the release digests before extraction"}


@app.get("/api/backends/install/{install_id}")
async def install_status(install_id: str) -> dict[str, Any]:
    prog = _state["backend_installs"].get(install_id)
    if not prog:
        raise HTTPException(404, "unknown install job")
    return prog


# --------------------------------------------------------------------------
# Catalog + downloads + local models
# --------------------------------------------------------------------------
_REPO_ID = re.compile(r"^(?:[\w.-]+/)?[\w.-]+$")
_INSPECT_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
_RUNTIME_FIELDS = {f.name for f in dataclasses.fields(RuntimeConfig)}


def _validate_repo(repo_id: str) -> None:
    if not _REPO_ID.match(repo_id or "") or ".." in repo_id:
        raise HTTPException(400, "invalid repository id")


def _validate_file_name(file_name: str) -> None:
    # A repository may keep files in sub-folders ("BF16/model-00001-of-00002.gguf"). Every
    # part of the path must be a plain name: no drive, no colon, no backslash, no "..",
    # no empty part and no hidden file.
    parts = file_name.split("/")
    if (not file_name or len(file_name) > 400 or any(
            p in ("", ".", "..") or ":" in p or "\\" in p or p.startswith(".") for p in parts)):
        raise HTTPException(400, "invalid file name")


def _catalog_fit(detail: dict[str, Any]) -> dict[str, Any]:
    """What each file needs on this machine — from its size only, and labeled as such.

    Architecture, expert counts and KV geometry are unknown until the header is
    downloaded, so this is a floor (weights), never a fit verdict.
    """
    vram_total = gpu_total_mib()
    for entry in [*detail.get("gguf_files", []), *detail.get("other_files", [])]:
        size = entry.get("size")
        if not size:
            entry["memory"] = {"weight_gib": None, "provenance": "UNAVAILABLE(no size published)"}
            continue
        fits = (size <= (vram_total - 1024) * 1048576) if vram_total else None
        entry["memory"] = {
            "weight_gib": round(size / 1024 ** 3, 2),
            "fits_entirely_in_vram": fits,
            "provenance": "CALCULATED(file size)",
            "note": ("weights only — the KV cache and compute buffers are added on top"
                     + ("" if fits is not False else
                        ". A MoE model larger than the card can still run with its experts on the CPU")),
        }
    return {"vram_total_mib": vram_total}


@app.get("/api/catalog/search")
async def catalog_search(q: str | None = None, limit: int = 30, sort: str = "downloads",
                         trending: bool = False, author: str | None = None) -> dict[str, Any]:
    # A hub round-trip can take seconds; keep it off the event loop so scans and streams continue.
    rows = await asyncio.to_thread(catalog.search_models, query=q, limit=max(1, min(int(limit), 100)),
                                   sort=sort, trending=trending, author=author)
    return {"query": q, "count": len([r for r in rows if "repo_id" in r]), "results": rows}


# --------------------------------------------------------------------------
# Pre-download analysis (Stage A — PREDICTED OPTIMIZATION)
# Declared before `catalog_model`: its `{repo_id:path}` parameter would otherwise
# swallow the `/preflight` suffix as part of the repository id.
# --------------------------------------------------------------------------
@app.get("/api/catalog/models/{repo_id:path}/preflight")
async def catalog_preflight(repo_id: str, context: int = 8192, file: str | None = None,
                            refresh: bool = False, brief: bool = False, confirm: bool = True) -> dict[str, Any]:
    """Will this model run here, which version to download, and how fast — before downloading.

    Reads only file headers (bounded) and the repository manifest; never weights.
    ``brief`` gives verdicts only (one header read per repository, for a results list);
    ``confirm`` (full analysis) also reads the recommended file's own header.
    """
    _validate_repo(repo_id)
    if file:
        _validate_file_name(file)
    if _state.get("hardware") is None:
        try:
            await scan_hardware()
        except Exception as e:
            log.info("hardware scan before pre-download analysis failed: %s", e)
    detail = _repo_memo.get(repo_id)
    if detail is None or (refresh and not _repo_memo.get(f"fresh:{repo_id}")):
        detail = await asyncio.to_thread(catalog.model_detail, repo_id)
        if "error" not in detail:
            _repo_memo.put(repo_id, detail)
            _repo_memo.put(f"fresh:{repo_id}", True)
    if "error" in detail:
        raise HTTPException(400, detail["error"])
    ctx = max(1024, min(int(context), 1_048_576))
    try:
        return await asyncio.to_thread(preflight.analyze_repo, repo_id, detail, ctx, file, not refresh,
                                        brief_only=brief, confirm_recommended=confirm)
    except Exception as e:              # a prediction must never take the server down
        log.exception("pre-download analysis failed for %s", repo_id)
        return {"repo_id": repo_id, "stage": "PREDICTED", "error": f"analysis failed: {type(e).__name__}: {e}",
                "variants": [], "recommended": None, "preview": None, "warnings": []}


@app.get("/api/catalog/preflight")
async def catalog_preflight_batch(repos: str = "", context: int = 8192) -> dict[str, Any]:
    """Verdicts for a page of search results: one repository at a time, bounded.

    At most ``MAX_REPOS`` repositories per call, analysed concurrently, each with one
    bounded header read. The UI pages through results a few batches at a time, so a
    long result list never turns into one large remote sweep.
    """
    MAX_REPOS = 4
    ctx = max(1024, min(int(context), 1_048_576))
    wanted = [r.strip() for r in (repos or "").split(",") if r.strip()][:MAX_REPOS]

    def row(repo_id: str, reasons: list[str]) -> dict[str, Any]:
        # One shape for every entry, whatever happened: a list row never has to guess
        # which keys exist.
        return {"repo_id": repo_id, "verdict": "UNKNOWN", "reasons": reasons, "warning": None, "warnings": [],
                "decode_tps": None, "speed_provenance": "UNAVAILABLE", "low_confidence": None,
                "recommended_file": None, "cpu_capable": False, "fits_selected_context": False, "file": None,
                "error": None}

    out: list[dict[str, Any]] = []
    valid = [r for r in wanted if _REPO_ID.match(r) and ".." not in r]

    async def one(repo_id: str) -> dict[str, Any]:
        try:
            r = await catalog_preflight(repo_id, context=ctx, brief=True)
        except HTTPException as e:
            return {"repo_id": repo_id, "error": str(e.detail)}
        return {"repo_id": repo_id, "result": r}

    # The repositories of a batch are analysed concurrently: the work is waiting on
    # network round trips, not on this processor.
    done = await asyncio.gather(*(one(r) for r in valid))
    by_repo = {d["repo_id"]: d for d in done}
    for repo_id in wanted:
        if repo_id not in by_repo:
            out.append(row(repo_id, ["invalid repository id"]))
            continue
        got = by_repo[repo_id]
        if "error" in got:
            out.append(row(repo_id, [got["error"]]))
            continue
        r = got["result"]
        rec = r.get("recommended") or {}
        variants = r.get("variants") or []
        pick = next((v for v in variants if v["name"] == rec.get("file")), None)
        pick = pick or next((v for v in variants if v.get("verdict") != "NOT SUPPORTED"), None)             or (variants or [None])[0]
        entry = row(repo_id, [])
        entry.update(
            verdict=(pick or {}).get("verdict", "UNKNOWN"),
            reasons=(pick or {}).get("reasons") or ([r["warning"]] if r.get("warning") else [])
            or ([r["error"]] if r.get("error") else []),
            warning=r.get("warning"), warnings=r.get("warnings") or [], error=r.get("error"),
            decode_tps=(pick or {}).get("decode_tps"), speed_provenance=(pick or {}).get("speed_provenance"),
            low_confidence=(pick or {}).get("low_confidence"), recommended_file=rec.get("file"),
            cpu_capable=bool((pick or {}).get("cpu_capable")),
            fits_selected_context=bool((pick or {}).get("requested_context_feasible")),
        )
        if pick:
            entry["file"] = {"name": pick["name"], "size_bytes": pick["size_bytes"], "quant": pick["quant"],
                             "arch": pick.get("arch"), "model_type": pick.get("model_type"),
                             "n_params_total": pick.get("n_params_total"), "mode": pick.get("mode"),
                             "vram_mib": pick.get("vram_mib"), "ram_mib": pick.get("ram_mib"), "bpw": pick.get("bpw"),
                             "is_split": pick.get("is_split")}
        out.append(entry)
    return {"results": out, "context": ctx}


@app.get("/api/prediction/validation")
async def prediction_validation() -> dict[str, Any]:
    """How accurate the pre-download predictions have been on this computer.

    Every measurement is predicted from other models' measurements only (held out by
    model), so the result is prediction accuracy, not interpolation around a known point.
    With too few verified runs the report says so instead of giving a figure.
    """
    from ..performance import costmodel
    from ..performance.validation import validate
    adapter = _state.get("adapter")

    def identity_check(row: dict[str, Any]) -> str | None:
        try:
            art = {k: row[k] for k in ("artifact_id", "local_path", "sha256", "size_bytes") if k in row}
            art["id"] = row["artifact_id"]
            return evidence_identity(art, adapter) if adapter else None
        except (HTTPException, OSError, AttributeError, TypeError, KeyError):
            return None

    def run() -> dict[str, Any]:
        hw = preflight._hardware_view()
        return validate(db, costmodel.limits(hw["report"]), fingerprint=_state.get("hardware_fingerprint"),
                        identity_check=identity_check, hardware=hw,
                        arch_support=adapter.arch_support if adapter else None)
    return await asyncio.to_thread(run)


@app.get("/api/catalog/models/{repo_id:path}")
async def catalog_model(repo_id: str) -> dict[str, Any]:
    _validate_repo(repo_id)
    # Memoized briefly: the pre-download analysis and the file list ask for the same
    # repository several times while the user changes the context length.
    detail = _repo_memo.get(repo_id)
    if detail is None or "error" in detail:
        detail = await asyncio.to_thread(catalog.model_detail, repo_id)
        if "error" not in detail:
            _repo_memo.put(repo_id, detail)
    if "error" not in detail:
        detail["local_fit"] = _catalog_fit(detail)
    return detail


def _inspect_gguf(p: Path) -> dict[str, Any]:
    gg = read_metadata_shards(p)          # header + KV only; every shard's tensor directory merged
    summary = architecture_summary(gg.kv)
    split = expert_memory_split(gg)
    kv = gg.kv
    total = sum(s.stat().st_size for s in gg.shards if s.is_file())
    return {
        "artifact_kind": artifact_role(summary["arch"], p.name),   # "gguf" for a model, "mmproj" for a vision projector
        "file_size_bytes": total,
        "gguf_version": gg.version,
        "arch": summary["arch"],
        "model_name": kv.get("general.name"),
        "size_label": kv.get("general.size_label"),
        "quant": str(kv["general.file_type"]) if kv.get("general.file_type") is not None else None,
        "context_train": summary["context_length_train"],
        "block_count": summary["block_count"],
        "n_tensors": gg.tensor_count,
        "is_moe": summary["expert_count"] is not None,
        "n_experts": summary["expert_count"],
        "n_experts_active": summary["expert_used_count"],
        "n_params": int(kv["general.parameter_count"]) if "general.parameter_count" in kv else None,
        "vocab_size": summary.get("vocab_size"),
        "expert_bytes_est_mib": round(split["expert_bytes_est"] / 1048576, 1),
        "non_expert_bytes_est_mib": round(split["non_expert_bytes_est"] / 1048576, 1),
        "tensor_bytes_mib": round(split["total_bytes_est"] / 1048576, 1),
        "expert_share": round(split["expert_share"], 4) if split["expert_share"] is not None else None,
        "has_vision_metadata": summary["has_vision"],
        "loop_layers": summary["layer_loop_count"],
        "shard_count": len(gg.shards),
        "shards": [str(s) for s in gg.shards] if len(gg.shards) > 1 else None,
        "kv_facts": {
            "head_count": summary["head_count"],
            "head_count_kv": summary["head_count_kv"],
            "key_length": summary["key_length"],
            "value_length": summary["value_length"],
            "sliding_window": summary["sliding_window"],
        },
    }


def _inspect_ninfer(p: Path) -> dict[str, Any]:
    manifest = read_ninfer_manifest(p)
    mib = 1048576
    return {
        "artifact_kind": "ninfer",
        "file_size_bytes": manifest["file_size"],
        "digest": manifest["digest"],
        "format_version": manifest["version"],
        "arch": manifest.get("model_type"),
        "model_name": manifest.get("name"),
        "quant": quant_label(manifest),
        "context_train": manifest.get("context_train"),
        "block_count": manifest.get("layer_count"),
        "is_moe": manifest.get("is_moe"),
        "n_experts": manifest.get("n_routed_experts"),
        "n_experts_active": manifest.get("experts_per_token"),
        "components": manifest.get("components_present"),
        "expert_bytes_est_mib": round(manifest["bytes"]["experts"] / mib, 1),
        "non_expert_bytes_est_mib": round((manifest["bytes"]["text_other"] + manifest["bytes"]["resources"]) / mib, 1),
        "tensor_bytes_mib": round(manifest["bytes"]["payload"] / mib, 1),
        "has_vision_metadata": "vision" in (manifest.get("components_present") or []),
        "provenance": manifest["provenance_class"],
    }


def inspect_artifact(path: str) -> dict[str, Any]:
    """Metadata-only inspection (headers and manifests; never weights), memoized by file stamp."""
    p = Path(path)
    try:
        st = p.stat()
        stamp = (st.st_size, st.st_mtime_ns)
    except OSError:
        return {"path": path, "error": "file not found", "present": False}
    cached = _INSPECT_CACHE.get(str(p))
    if cached and cached[0] == stamp:
        return {**cached[1], "path": path}
    try:
        info = _inspect_ninfer(p) if p.suffix.lower() == ".ninfer" else _inspect_gguf(p)
    except (GgufError, NinferManifestError) as e:
        info = {"error": str(e), "file_size_bytes": st.st_size,
                "artifact_kind": "ninfer" if p.suffix.lower() == ".ninfer" else "gguf"}
    except OSError as e:
        info = {"error": f"{type(e).__name__}: {e}", "file_size_bytes": st.st_size}
    if len(_INSPECT_CACHE) > 256:
        _INSPECT_CACHE.clear()
    _INSPECT_CACHE[str(p)] = (stamp, info)
    return {**info, "path": path}


def register_artifact(path: Path, source: str = "import", repo_id: str | None = None,
                      revision: str | None = None, sha256: str | None = None,
                      kind: str | None = None) -> str:
    existing = db.query("SELECT id FROM model_artifacts WHERE local_path=?", (str(path),))
    aid = existing[0]["id"] if existing else hashlib.sha256(str(path).encode()).hexdigest()[:12]
    sha = sha256
    # Small files are hashed eagerly; multi-GB files are hashed lazily when identity is needed.
    if sha is None and path.is_file() and path.stat().st_size < (1 << 30):
        sha = _file_sha256(path)
    insp = inspect_artifact(str(path))
    if path.suffix.lower() == ".ninfer":
        resolved_kind = "ninfer"
    elif insp.get("artifact_kind") == "mmproj" or artifact_role(None, path.name) == "mmproj":
        resolved_kind = "mmproj"        # a vision projector is never registered as a runnable model
    else:
        resolved_kind = kind or "gguf"
    size = insp.get("file_size_bytes")
    notes = json.dumps({k: v for k, v in insp.items() if k not in ("path", "shards")})[:1500]
    db.exec(
        """INSERT INTO model_artifacts(id,repo_id,revision,file_name,local_path,size_bytes,sha256,quant,arch,
                                    ctx_train,is_moe,source,artifact_kind,added_at,scan_status,notes)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(id) DO UPDATE SET sha256=COALESCE(excluded.sha256, model_artifacts.sha256),
             quant=excluded.quant, arch=excluded.arch, size_bytes=excluded.size_bytes,
             ctx_train=excluded.ctx_train, is_moe=excluded.is_moe, artifact_kind=excluded.artifact_kind,
             scan_status=excluded.scan_status, availability='available', notes=excluded.notes""",
        (aid, repo_id, revision, path.name, str(path), size, sha,
         insp.get("quant"), insp.get("arch"), insp.get("context_train"),
         1 if insp.get("is_moe") else 0, source, resolved_kind, now_iso(),
         "metadata-error" if insp.get("error") else "ok", notes))
    return aid


def get_artifact(artifact_id: str) -> dict[str, Any]:
    rows = db.query("SELECT * FROM model_artifacts WHERE id=?", (artifact_id,))
    if not rows:
        raise HTTPException(404, f"artifact {artifact_id} not found")
    art = rows[0]
    if not Path(art["local_path"]).is_file():
        raise HTTPException(410, f"artifact file missing: {art['local_path']}")
    return art


def get_runnable_artifact(artifact_id: str) -> dict[str, Any]:
    """An artifact that can be run: a vision projector cannot be loaded as a model."""
    art = get_artifact(artifact_id)
    if art.get("artifact_kind") == "mmproj":
        raise HTTPException(422, "This file is a vision projector, not a language model. It is used "
                                 "together with a model for image input, which NIS does not run on its own.")
    return art


def runtime_config_from(art: dict[str, Any], config: dict[str, Any]) -> RuntimeConfig:
    """Build a RuntimeConfig from user- or tuner-supplied settings.

    Unknown keys and out-of-range values are rejected here with a precise
    message instead of becoming a TypeError or a cryptic backend failure.
    ``gpu_layers: null`` means automatic fit, so null is kept for that field.
    """
    unknown = sorted(k for k in config if k not in _RUNTIME_FIELDS)
    if unknown:
        raise HTTPException(422, f"unknown runtime settings: {', '.join(unknown)}")
    cleaned = {k: v for k, v in config.items() if v is not None or k == "gpu_layers"}
    cfg = RuntimeConfig(model_path=art["local_path"], **cleaned)
    problems = validate_common(cfg)
    if problems:
        raise HTTPException(422, "; ".join(problems))
    return cfg


def _ran_here(artifact_id: str | None, backend_id: str, build: str | None) -> bool:
    """This exact file has loaded and answered correctly on this computer.

    Decided from recorded benchmark evidence for the artifact (rows only exist after a
    correctness-gated run), not from the architecture: a 32B file that shares its
    architecture with a 0.6B file that ran here has not itself been run here.
    """
    if not artifact_id:
        return False
    return bool(db.query(
        "SELECT 1 FROM benchmarks WHERE artifact_id=? AND backend_id=? AND quality_ok=1 "
        "AND (backend_build IS NULL OR ? IS NULL OR backend_build=?) LIMIT 1",
        (artifact_id, backend_id, build, build)))


def _compat_for(path: str, insp: dict[str, Any], artifact_id: str | None = None) -> dict[str, dict[str, Any]]:
    """Per-backend compatibility from cached metadata — no extra file reads."""
    kind = insp.get("artifact_kind") or Path(path).suffix.lower().lstrip(".")
    out: dict[str, dict[str, Any]] = {}
    a = _state.get("adapter")
    if kind == "mmproj":
        accessory = ("vision projector: used beside a model for image input, not run on its own; "
                    "image input is not verified in NIS")
        out["llama.cpp"] = {"status": "ACCESSORY", "managed": True, "reason": accessory}
        out["ninfer"] = {"status": "ACCESSORY", "managed": True, "reason": accessory}
        return out
    if a is None or not Path(getattr(a, "exe", BACKEND_EXE)).is_file():
        out["llama.cpp"] = {"status": "NOT_INSTALLED", "managed": True,
                            "reason": f"llama.cpp backend is not installed ({BACKEND_EXE})"}
    elif insp.get("error"):
        out["llama.cpp"] = {"status": "INCOMPATIBLE", "managed": True, "reason": insp["error"]}
    elif kind == "ninfer":
        out["llama.cpp"] = {"status": "INCOMPATIBLE", "managed": True,
                            "reason": "llama.cpp runs GGUF; this is a .ninfer artifact"}
    else:
        # Evidence, strongest first: this file ran and answered correctly here > its
        # architecture ran here in another model > the architecture is built into this
        # engine > not found (which is "unknown", never "impossible").
        arch = insp.get("arch")
        support = a.arch_support(arch)
        build = getattr(a.manifest, "build", None)
        if _ran_here(artifact_id, "llama.cpp", build):
            out["llama.cpp"] = {"status": "VERIFIED_LOCALLY", "managed": True, "arch_support": support,
                                "reason": "this exact file has loaded and answered correctly on this computer"}
        elif support["level"] in ("verified", "builtin", "embedded"):
            reason = (f"architecture '{arch}' has run correctly on this computer in other models; "
                      "this file has not been run yet") if support["level"] == "verified" else \
                     (f"architecture '{arch}' is built into this engine version; not yet run on this computer")
            out["llama.cpp"] = {"status": "SUPPORTED_UNTESTED", "managed": True, "arch_support": support, "reason": reason}
        else:
            out["llama.cpp"] = {"status": "UNKNOWN", "managed": True, "arch_support": support,
                                "reason": f"architecture '{arch}' was not found by name in the installed "
                                          "engine; it may still run — trying it is the only way to know"}
    if kind in ("model", "gguf"):
        from ..backends.strata import model_support, prepared_qwen
        if prepared_qwen(path):
            out["llama.cpp"] = {"status":"INCOMPATIBLE", "managed":True, "reason":"Requires the Strata pack and PLE"}
        if _state.get("strata_adapter"):
            verdict = model_support(path, insp.get("arch"))
            out["strata"] = {"status":"SUPPORTED_UNTESTED" if verdict.supported else "INCOMPATIBLE",
                             "managed":True, "reason":verdict.reason}
        else:
            out["strata"] = {"status":"NOT_INSTALLED", "managed":True, "reason":"Strata is not installed"}
    na = _state.get("ninfer_adapter")
    if na is None:
        out["ninfer"] = {"status": "NOT_INSTALLED", "managed": True, "reason": "ninfer-all is not installed"}
    elif insp.get("error"):
        out["ninfer"] = {"status": "INCOMPATIBLE", "managed": True, "reason": insp["error"]}
    elif kind == "ninfer":
        verified = na.artifact_verified(insp.get("digest"))
        out["ninfer"] = {"status": "VERIFIED_LOCALLY" if verified else "SUPPORTED_UNTESTED", "managed": True,
                         "reason": ("loaded and answered correctly here" if verified
                                    else "artifact structure valid; runtime not yet verified here")}
    else:
        recipe = recipe_for(insp.get("arch"))
        out["ninfer"] = {
            "status": "NEEDS_CONVERSION", "managed": True,
            "reason": ("ninfer runs .ninfer artifacts; this GGUF would need an explicit conversion "
                       + (f"(documented recipe '{recipe['recipe']}')" if recipe
                          else "(no documented recipe for this architecture)"))}
    return out


def _decorate_models(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """File-system work for the model list. Runs in a worker thread."""
    for r in rows:
        p = Path(r["local_path"])
        r["present"] = p.is_file()
        r["personal_reference"] = db.get_json("personal-reference:" + r["id"])
        if r["present"]:
            r["inspection"] = inspect_artifact(r["local_path"])
            r["compat"] = _compat_for(r["local_path"], r["inspection"], r["id"])
        else:
            r["inspection"] = {"error": "file missing"}
            r["compat"] = {}
        # recommended profile first, then any validated one — for the My Models card
        profiles = db.query(
            "SELECT * FROM profiles WHERE artifact_id=? AND recommended=1 AND validation_state='validated' "
            "ORDER BY (objective='balanced') DESC, updated_at DESC, rowid DESC", (r["id"],))
        r["profile"] = None
        r["profile_stale"] = False
        for prof in profiles:
            if not str(prof["fingerprint"]).startswith("research-v1-"):
                r["profile"] = prof
                break
            try:
                current = evidence_identity(r, resolve_adapter(prof["backend_id"]))
            except (HTTPException, OSError, AttributeError):
                continue
            if current == prof["fingerprint"]:
                r["profile"] = prof
                break
            # kept, but the model / backend / hardware changed since it was measured
            r["profile_stale"] = True
        bench = db.query(
            "SELECT * FROM benchmarks WHERE artifact_id=? AND quality_ok=1 AND decode_tps IS NOT NULL "
            "ORDER BY decode_tps DESC LIMIT 1", (r["id"],))
        r["best_benchmark"] = bench[0] if bench else None
        last = db.query("SELECT status, objective, decode_tps, prefill_tps, finished_at, error FROM opt_runs "
                        "WHERE artifact_id=? ORDER BY started_at DESC LIMIT 1", (r["id"],))
        r["last_run"] = last[0] if last else None
        # BEST PREDICTED (before download) stays visible until a verified profile replaces it;
        # the two are never given the same status.
        predicted = db.get_json("preflight_start:" + r["id"])
        r["predicted"] = None
        if predicted and predicted.get("config"):
            same_hardware = predicted.get("hardware_fingerprint") in (None, _state.get("hardware_fingerprint"))
            r["predicted"] = {"status": "BEST PREDICTED", "config": predicted["config"],
                              "speed": predicted.get("speed"), "verdict": predicted.get("verdict"),
                              "context_tokens": predicted.get("context_tokens"),
                              "applicable": bool(same_hardware) and not r.get("profile"),
                              "note": ("predicted before download; not measured" if not r.get("profile") else
                                       "a verified profile exists and takes precedence")}
    return rows


@app.get("/api/models/local")
async def local_models() -> list[dict[str, Any]]:
    rows = db.query("SELECT * FROM model_artifacts ORDER BY added_at DESC")
    # Header reads and identity stamps touch the disk (possibly a slow or disconnected drive).
    return await asyncio.to_thread(_decorate_models, rows)


class PersonalReference(BaseModel):
    decode_tps: float = Field(gt=0, allow_inf_nan=False)
    prefill_tps: float = Field(gt=0, allow_inf_nan=False)
    engine: Literal["strata", "llama.cpp", "ninfer"]


@app.post("/api/models/{artifact_id}/reference")
async def personal_reference(artifact_id: str, req: PersonalReference):
    # A user-entered comparison point never enters the optimizer evidence tables.
    get_runnable_artifact(artifact_id)
    db.set_json("personal-reference:" + artifact_id, req.model_dump())
    return {"ok": True}


@app.post("/api/models/local/import")
async def import_model(request: Request) -> dict[str, Any]:
    body = await request.json()
    path = Path(str(body.get("path", "")))
    if not path.is_file() or path.suffix.lower() not in (".gguf", ".ninfer"):
        raise HTTPException(400, "path must be an existing .gguf or .ninfer file")
    aid = register_artifact(path, source="import")
    return await asyncio.to_thread(lambda: {"artifact_id": aid, **inspect_artifact(str(path))})


@app.delete("/api/models/local/{artifact_id}")
async def delete_model(artifact_id: str, delete_file: bool = False) -> dict[str, Any]:
    """Remove a model from the library.

    Default: forget the entry only. ``delete_file=true`` also deletes the file,
    and only for a download NIS made into its managed folder — discovered and
    imported files are user-owned and are never deleted.
    """
    rows = db.query("SELECT * FROM model_artifacts WHERE id=?", (artifact_id,))
    if not rows:
        raise HTTPException(404, f"artifact {artifact_id} not found")
    art = rows[0]
    if runtime.artifact_id == artifact_id and runtime.state in ("ready", "loading", "starting"):
        raise HTTPException(409, "this model is running — stop it before removing it")
    file_deleted, reason = False, None
    if delete_file:
        p = Path(art["local_path"])
        managed_root = Path(downloads.models_dir).resolve()
        if art["source"] != "download":
            reason = "the file was not downloaded by NIS, so it was left in place"
        elif managed_root not in p.resolve().parents:
            reason = f"the file is outside the managed folder ({managed_root}), so it was left in place"
        elif p.is_file():
            try:
                p.unlink()
                file_deleted = True
            except OSError as e:
                raise HTTPException(500, f"could not delete the file: {e}")
    # Profiles and benchmark rows are evidence and are kept: they stay bound to the
    # artifact's identity and simply stop being listed with it.
    db.exec("DELETE FROM model_artifacts WHERE id=?", (artifact_id,))
    kept = db.query("SELECT count(*) c FROM profiles WHERE artifact_id=?", (artifact_id,))[0]["c"]
    return {"deleted": artifact_id, "file_deleted": file_deleted, "reason": reason, "profiles_kept": kept}


class DownloadRequest(BaseModel):
    repo_id: str
    file_name: str
    revision: str = "main"
    kind: str = "gguf"
    expected_size: Optional[int] = None
    sha256: Optional[str] = None
    dest_dir: Optional[str] = None      # per-download destination override


def _file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _disk_free_gib(path: Path) -> float:
    try:
        return psutil.disk_usage(str(path)).free / 1024**3
    except OSError:
        return -1.0


@app.get("/api/library/disk-free")
async def disk_free(path: str = "") -> dict[str, Any]:
    """Read-only free-space lookup for a typed destination. Never creates anything."""
    if not path:
        return {"path": path, "exists": False, "free_gib": None}
    p = Path(path)
    if p.exists():
        try:
            return {"path": path, "exists": True, "is_dir": p.is_dir(),
                    "free_gib": round(psutil.disk_usage(str(p)).free / 1024**3, 1)}
        except OSError as e:
            return {"path": path, "exists": True, "free_gib": None, "error": str(e)[:120]}
    parent = p.parent
    while parent != parent.parent and not parent.exists():
        parent = parent.parent
    free = None
    try:
        free = round(psutil.disk_usage(str(parent)).free / 1024**3, 1)
    except OSError:
        pass
    return {"path": path, "exists": False, "free_gib": free,
            "note": "folder does not exist yet; free space shown for its nearest existing parent"}


@app.post("/api/downloads")
async def start_download(req: DownloadRequest) -> dict[str, Any]:
    _validate_repo(req.repo_id)
    _validate_file_name(req.file_name)
    detail = await asyncio.to_thread(catalog.model_detail, req.repo_id, req.revision)
    if "error" in detail:
        raise HTTPException(400, detail["error"])
    gguf_files = [{**f, "hub_kind": "gguf"} for f in detail["gguf_files"]]
    other_files = [{**f, "hub_kind": f.get("kind")} for f in detail.get("other_files", [])]
    match = [f for f in gguf_files + other_files if f["name"] == req.file_name]
    if not match:
        raise HTTPException(404, f"file {req.file_name} not in repo; "
                                 f"files: {[f['name'] for f in gguf_files + other_files][:20]}")
    chosen = match[0]
    expected = chosen["size"] or req.expected_size
    want_sha = chosen.get("lfs_sha256") or req.sha256
    file_kind = chosen["hub_kind"] if chosen["hub_kind"] in ("gguf", "ninfer", "mmproj") else req.kind

    # reuse-before-download: same verified artifact already registered locally?
    if want_sha:
        dup = db.query("SELECT * FROM model_artifacts WHERE sha256=? AND availability='available' LIMIT 1",
                       (want_sha,))
        if (dup and Path(dup[0]["local_path"]).is_file()
                and await asyncio.to_thread(_file_sha256, Path(dup[0]["local_path"])) == want_sha):
            await _hand_prediction_to_auto_optimize(dup[0]["id"], req.repo_id, req.file_name)
            return {"reused": True, "artifact": get_artifact(dup[0]["id"]),
                    "note": "identical verified artifact already in your library — download skipped"}

    # destination: per-download override > remembered default > managed models dir
    dest_dir = Path(req.dest_dir) if req.dest_dir else Path(db.get_kv("download_dir") or MODELS_DIR)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise HTTPException(400, f"cannot use download folder {dest_dir}: {e}")
    free = await asyncio.to_thread(_disk_free_gib, dest_dir)
    detail["required_gib"] = round(expected / 1024**3, 2) if expected else None
    detail["free_gib"] = round(free, 1) if free >= 0 else None

    # collision: never overwrite an existing verified file unexpectedly
    sub = req.repo_id.replace("/", "__") if "/" in req.repo_id else f"local__{req.repo_id}"
    final = dest_dir / sub / req.file_name
    if dest_dir.resolve() not in final.resolve().parents:
        raise HTTPException(400, "download destination outside selected folder")
    if final.exists():
        if not final.is_file() or not expected or final.stat().st_size != expected or not want_sha:
            raise HTTPException(409, "destination already exists and identity cannot be verified")
        digest = await asyncio.to_thread(_file_sha256, final)
        if digest != want_sha:
            raise HTTPException(409, "existing file differs from the requested artifact")
        aid = register_artifact(final, source="download", repo_id=req.repo_id,
                                revision=req.revision, sha256=digest, kind=file_kind)
        await _hand_prediction_to_auto_optimize(aid, req.repo_id, req.file_name)
        return {"reused": True, "artifact": get_artifact(aid), "note": "matching SHA256 at destination"}

    if expected and free >= 0 and expected / 1024**3 > free - 1.0:
        raise HTTPException(507, f"insufficient free disk space at {dest_dir}")
    revision = detail.get("sha") or req.revision
    url = catalog.download_url(req.repo_id, req.file_name, revision)
    job_id = uuid.uuid4().hex[:12]
    try:
        job = downloads.enqueue(job_id, req.repo_id, req.file_name, revision, url=url,
                                expected_size=expected, kind=file_kind,
                                sha256_expected=want_sha, dest_dir=dest_dir)
    except ValueError as e:
        raise HTTPException(409, str(e))
    snap = job.snapshot()
    snap["required_gib"] = detail.get("required_gib")
    snap["free_gib"] = detail.get("free_gib")
    return {"job": snap}


@app.get("/api/downloads")
async def list_downloads() -> dict[str, Any]:
    return {"jobs": downloads.list(), "disk": await asyncio.to_thread(downloads.disk_usage)}


@app.post("/api/downloads/{job_id}/pause")
async def pause_download(job_id: str) -> dict[str, Any]:
    j = downloads.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    j.pause()
    return {"ok": True, "job": j.snapshot()}


@app.post("/api/downloads/{job_id}/resume")
async def resume_download(job_id: str) -> dict[str, Any]:
    j = downloads.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    if j.status != "done":
        downloads.start(j)
    return {"ok": True, "job": j.snapshot()}


@app.post("/api/downloads/{job_id}/cancel")
async def cancel_download(job_id: str) -> dict[str, Any]:
    j = downloads.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    j.cancel()
    return {"ok": True, "job": j.snapshot()}


@app.delete("/api/downloads/{job_id}")
async def forget_download(job_id: str, remove_partial: bool = False) -> dict[str, Any]:
    """Drop an inactive job from the list; optionally delete its partial file."""
    j = downloads.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    if j.status in ("running", "pausing", "queued"):
        raise HTTPException(409, "stop the download before forgetting it")
    removed = False
    if remove_partial:
        part = j.dest_path.with_suffix(j.dest_path.suffix + ".part")
        if part.is_file():
            part.unlink()
            removed = True
            downloads._disk_cache = None
    downloads.jobs.pop(job_id, None)
    db.exec("DELETE FROM downloads WHERE id=?", (job_id,))
    return {"ok": True, "partial_removed": removed}


async def _hand_prediction_to_auto_optimize(artifact_id: str, repo_id: str, file_name: str) -> None:
    """Give a registered model the configuration predicted for it before download.

    Same for a fresh download and for a file that was reused: what matters to Auto Optimize
    is the model in the library, not how it got there.
    """
    try:
        plan = await asyncio.to_thread(preflight.plan_for_download, repo_id, file_name,
                                       _state.get("hardware_fingerprint"))
    except Exception as e:                       # the hand-off is a convenience; never fail a download on it
        log.info("pre-download plan not attached to %s: %s", file_name, e)
        return
    if plan:
        db.set_json("preflight_start:" + artifact_id, plan)


async def _on_download_finished(job) -> None:
    if job.kind in ("gguf", "ninfer", "mmproj"):
        job.artifact_id = await asyncio.to_thread(
            register_artifact, job.dest_path, "download", job.repo_id, job.revision, job.actual_sha256, job.kind)
        # Hand the pre-download prediction to Auto Optimize as its starting point.
        if job.kind == "gguf":
            await _hand_prediction_to_auto_optimize(job.artifact_id, job.repo_id, job.file_name)


downloads.on_finished = _on_download_finished


# --------------------------------------------------------------------------
# Model Library Manager (folders, discovery, reveal)
# --------------------------------------------------------------------------
class FolderRequest(BaseModel):
    path: str
    recursive: bool = True
    enabled: bool = True


@app.post("/api/library/folders")
async def add_folder(req: FolderRequest) -> dict[str, Any]:
    try:
        return {"folder": dict(await asyncio.to_thread(library.add_folder, req.path, req.recursive, req.enabled))}
    except ValueError as e:
        raise HTTPException(400, str(e))


class PickFolderRequest(BaseModel):
    title: str = "Select a folder"


@app.post("/api/library/pick-folder")
async def pick_folder_window(req: PickFolderRequest) -> dict[str, Any]:
    """Open a Windows folder window and return the folder that was selected.

    A browser cannot hand over an absolute path from its own folder picker, so the service
    (which runs on this computer) opens the ordinary Windows dialog instead. The request
    stays open until the window is closed. Nothing is read or written here.
    """
    if sys.platform != "win32":
        raise HTTPException(501, "The folder window is available on Windows only. Type the path instead.")
    from .picker import pick_folder
    try:
        path = await asyncio.to_thread(pick_folder, req.title[:200])
    except RuntimeError as e:
        raise HTTPException(409, f"A folder window is already open. {e}")
    return {"path": path, "canceled": path is None}


@app.get("/api/library/folders")
async def list_folders() -> dict[str, Any]:
    folders, download_dir = await asyncio.gather(asyncio.to_thread(library.list_folders),
                                                 asyncio.to_thread(db.get_kv, "download_dir"))
    return {"folders": folders, "download_dir": download_dir or str(MODELS_DIR)}


@app.delete("/api/library/folders/{folder_id}")
async def remove_folder(folder_id: str, forget: bool = False) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(library.remove_folder, folder_id, forget)
    except ValueError as e:
        raise HTTPException(404, str(e))


class FolderUpdate(BaseModel):
    enabled: Optional[bool] = None
    recursive: Optional[bool] = None


@app.patch("/api/library/folders/{folder_id}")
async def update_folder(folder_id: str, req: FolderUpdate) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(library.set_folder, folder_id, req.enabled, req.recursive)
    except (ValueError, IndexError):
        raise HTTPException(404, "unknown folder id")


def _scan_one(folder_id: str) -> dict[str, Any]:
    result = library.scan_folder(folder_id)          # raises nothing: errors are reported in the result
    return {**result, "kind": "scan", "folder_id": folder_id, "status": result.get("status", "done")}


@app.post("/api/library/folders/{folder_id}/scan")
async def scan_folder(folder_id: str) -> dict[str, Any]:
    rows = db.query("SELECT enabled FROM model_folders WHERE id=?", (folder_id,))
    if not rows:
        raise HTTPException(404, "unknown folder id")
    if not rows[0]["enabled"]:
        raise HTTPException(409, "folder is disabled")
    job_id = f"scan-{folder_id}"
    if job_id in jobs.running_background():
        return {"status": "scanning", "progress": jobs.progress.get(job_id)}
    prog: dict[str, Any] = {"status": "scanning", "kind": "scan", "folder_id": folder_id}
    # A scan is read-only disk work: it never owns the runtime, so chat can continue.
    jobs.start(False, job_id, "folder-scan", asyncio.to_thread(_scan_one, folder_id),
               cancel=lambda: library.cancel_scan(folder_id), progress=prog)
    return {"status": "scanning", "progress": prog}


@app.post("/api/library/scan-all")
async def scan_all_folders() -> dict[str, Any]:
    job_id = "scan-all"
    if job_id in jobs.running_background():
        return {"status": "scanning", "progress": jobs.progress.get(job_id)}
    prog: dict[str, Any] = {"status": "scanning", "kind": "scan-all", "scans": [], "done": 0}
    stop = {"requested": False}

    async def run() -> None:
        folders = [f for f in await asyncio.to_thread(library.list_folders) if f["enabled"] and f["accessible"]]
        prog["total"] = len(folders)
        for f in folders:
            if stop["requested"]:
                break
            result = await asyncio.to_thread(library.scan_folder, f["id"])
            prog["scans"].append({"folder": f["path"], **result})
            prog["done"] = len(prog["scans"])
        await asyncio.to_thread(library.refresh_availability)
        prog["status"] = "canceled" if stop["requested"] else "done"

    def request_stop() -> None:
        stop["requested"] = True
        for f in library.list_folders():
            library.cancel_scan(f["id"])

    jobs.start(False, job_id, "folder-scan", run(), cancel=request_stop, progress=prog)
    return {"status": "scanning", "progress": prog}


@app.get("/api/library/scan/{job_id}/progress")
async def scan_progress(job_id: str) -> dict[str, Any]:
    if not job_id.startswith("scan-"):
        raise HTTPException(404, "unknown scan")
    p = jobs.progress.get(job_id) or library.progress(job_id.removeprefix("scan-"))
    if p is None:
        raise HTTPException(404, "no scan started for this folder")
    return {**p, "running": job_id in jobs.running_background()}


@app.post("/api/library/scan/{job_id}/cancel")
async def scan_cancel(job_id: str) -> dict[str, Any]:
    if not job_id.startswith("scan-"):
        raise HTTPException(404, "unknown scan")
    if not jobs.cancel(job_id):
        raise HTTPException(404, "no running scan with this id")
    return {"ok": True, "cancelling": True}


@app.post("/api/library/availability/refresh")
async def refresh_availability() -> dict[str, Any]:
    return {"changed": await asyncio.to_thread(library.refresh_availability)}


class RevealRequest(BaseModel):
    path: str


def _is_library_path(path: str) -> bool:
    wanted = str(Path(path).resolve()).lower()
    for r in db.query("SELECT local_path FROM model_artifacts UNION SELECT path AS local_path FROM model_folders"):
        if str(Path(r["local_path"]).resolve()).lower() == wanted:
            return True
    return False


@app.post("/api/library/reveal")
async def reveal_in_folder(req: RevealRequest) -> dict[str, Any]:
    """Open Explorer on a library model or folder — nothing else (it is a privileged desktop action)."""
    p = Path(req.path)
    if not await asyncio.to_thread(_is_library_path, req.path):
        raise HTTPException(403, "only library models and folders can be revealed")
    if not p.exists():
        raise HTTPException(404, "path not found")
    args = ["explorer", "/select,", str(p)] if p.is_file() else ["explorer", str(p)]
    subprocess.Popen(args)
    return {"ok": True}


class DownloadDirRequest(BaseModel):
    path: str


@app.post("/api/library/download-dir")
async def set_download_dir(req: DownloadDirRequest) -> dict[str, Any]:
    """Remember the default download folder. An explicit action — it creates the folder."""
    p = Path(req.path)
    if p.exists() and not p.is_dir():
        raise HTTPException(400, "path exists and is not a directory")
    try:
        p.mkdir(parents=True, exist_ok=True)
        free = psutil.disk_usage(str(p)).free / 1024**3
    except OSError as e:
        raise HTTPException(400, f"cannot use {req.path}: {e}")
    resolved = str(p.resolve())
    db.set_kv("download_dir", resolved)
    downloads.models_dir = Path(resolved)
    return {"download_dir": resolved, "free_gib": round(free, 1)}


# --------------------------------------------------------------------------
# First-launch suggestions: never scan a whole drive silently — each candidate is
# existence-verified and the walk is bounded in depth, breadth and file count.
# --------------------------------------------------------------------------
def _count_models(root: Path, max_files: int = 2000, max_depth: int = 4) -> int:
    count = 0
    base_depth = len(root.parts)
    for current, dirs, files in os.walk(root, followlinks=False):
        if len(Path(current).parts) - base_depth >= max_depth:
            dirs[:] = []
        dirs[:] = dirs[:64]
        count += sum(1 for f in files if f.lower().endswith((".gguf", ".ninfer")))
        if count >= max_files:
            break
    return count


_COMMON_MODEL_FOLDERS = ("LMstudio/models", "LM Studio/models", "models", "Models", "AI/Models", "LLMs", "GGUF")


def _known_model_folders() -> list[Path]:
    """Folders where model tools and people commonly keep models. Looked at, never changed.

    Besides the fixed default locations, the usual folder names are checked at the root of
    every fixed drive: tools such as LM Studio are often pointed at a second drive, and a
    hard-coded list of user-profile paths misses those users entirely.
    """
    home = Path.home()
    folders = [home / ".cache" / "lm-studio" / "models", home / ".lmstudio" / "models",
               home / "Documents" / "models"]
    try:
        mounts = [Path(p.mountpoint) for p in psutil.disk_partitions(all=False)]
    except OSError:
        mounts = []
    for mount in mounts:
        for name in _COMMON_MODEL_FOLDERS:
            folders.append(mount / name)
    seen: set[str] = set()
    unique = []
    for f in folders:
        key = str(f).lower()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def _firstlaunch() -> dict[str, Any]:
    registered = {str(f["path"]).lower() for f in library.list_folders()}
    found = []
    for c in _known_model_folders():
        try:
            if not c.is_dir() or str(c.resolve()).lower() in registered:
                continue
            count = _count_models(c)
        except OSError:
            continue
        # Offered only when model files are actually there; an empty or unrelated folder
        # with a plausible name stays out of the suggestions.
        if count > 0:
            found.append({"path": str(c), "model_count": count, "likely_models": True})
    # Default download dir: the fixed drive with the most free space, preferring a non-system drive.
    best: tuple[tuple[bool, int], str] | None = None
    for part in psutil.disk_partitions(all=False):
        try:
            free = psutil.disk_usage(part.mountpoint).free
        except OSError:
            continue
        key = (part.mountpoint.upper()[:3] != "C:\\", free)
        if best is None or key > best[0]:
            best = (key, part.mountpoint)
    gpus = (_state["hardware"] or {}).get("gpus") or []
    # A folder of its own on that drive, not the drive's root.
    download_dir = str(Path(best[1]) / "NIS" / "models") if best else str(MODELS_DIR)
    return {
        "model_folder_candidates": found,
        "suggested_download_dir": download_dir,
        "registered_folders": [f["path"] for f in library.list_folders()],
        "has_models": bool(db.query("SELECT id FROM model_artifacts LIMIT 1")),
        "gpu": gpus[0].get("name") if gpus else None,
        "note": "candidates are only offered if they exist; nothing is scanned or modified automatically",
    }


@app.get("/api/firstlaunch/suggestions")
async def firstlaunch_suggestions() -> dict[str, Any]:
    cached = _state.get("firstlaunch")
    if cached and time.time() - cached[0] < 600:
        return cached[1]
    result = await asyncio.to_thread(_firstlaunch)
    _state["firstlaunch"] = (time.time(), result)
    return result


# --------------------------------------------------------------------------
# NInfer conversion (explicit user trigger; never at launch)
# --------------------------------------------------------------------------
def _ninfer_version() -> str | None:
    na = _state.get("ninfer_adapter")
    return getattr(getattr(na, "manifest", None), "executable_version", None)


@app.get("/api/models/{artifact_id}/convert/ninfer/availability")
async def convert_availability(artifact_id: str) -> dict[str, Any]:
    art = get_artifact(artifact_id)
    arch = art.get("arch") or inspect_artifact(art["local_path"]).get("arch")
    info = await asyncio.to_thread(converter.availability, arch, _ninfer_version())
    existing = await asyncio.to_thread(converter.find_existing_conversion, art.get("sha256"), Path(art["local_path"]))
    if existing:
        info["existing_artifact"] = str(existing)
    info["cache_dir"] = str(converter.cache_dir())
    info["source_dir"] = str(converter.source_dir())
    info["venv_dir"] = str(converter.venv_dir())
    try:
        gg = await asyncio.to_thread(read_metadata_shards, art["local_path"])
        info["source_bytes"] = sum(s.stat().st_size for s in gg.shards if s.is_file())
        info["estimated_disk_bytes"] = conversion_disk_need_bytes(Path(art["local_path"]))
    except (GgufError, OSError):
        pass
    return info


class ConvertDirsRequest(BaseModel):
    source_dir: Optional[str] = None
    cache_dir: Optional[str] = None
    venv_dir: Optional[str] = None


@app.post("/api/models/convert/ninfer/dirs")
async def set_convert_dirs(req: ConvertDirsRequest) -> dict[str, Any]:
    return converter.set_dirs(req.source_dir, req.cache_dir, req.venv_dir)


@app.post("/api/models/{artifact_id}/convert/ninfer")
async def start_conversion(artifact_id: str) -> dict[str, Any]:
    """Explicit user action: the documented GGUF→ninfer conversion (CPU, cancellable).

    A conversion is a long CPU job in its own process: it never owns the
    inference runtime, so a loaded model and an open chat keep working.
    """
    art = get_artifact(artifact_id)
    job_id = f"convert-{uuid.uuid4().hex[:12]}"
    prog: dict[str, Any] = {"status": "starting", "artifact": art["file_name"], "events": [], "output_tail": []}

    def cb(e: dict) -> None:
        if e.get("stage") == "convert-output":
            prog["output_tail"] = (prog["output_tail"] + [e.get("line", "")])[-25:]
            prog["status"] = "running"
            return
        prog["last_stage"] = e.get("stage")
        prog["events"].append(e)
        if e.get("stage") not in ("register",):
            prog["status"] = "running"

    async def run() -> None:
        try:
            result = await asyncio.to_thread(converter.run_conversion, Path(art["local_path"]), cb, None, job_id)
            prog.update({**result, "status": "done", "installer_status": result.get("status")})
            out = Path(result["artifact"])
            if out.is_file():
                prog["artifact_id"] = await asyncio.to_thread(
                    register_artifact, out, "download", None, None, None, "ninfer")
        except ConvertCanceled as e:
            prog.update({"status": "canceled", "error": str(e)})
        except ConvertError as e:
            prog.update({"status": "error", "error": str(e)[:400]})
        except Exception as e:
            log.exception("conversion failed")
            prog.update({"status": "error", "error": f"{type(e).__name__}: {e}"[:400]})

    jobs.start(False, job_id, "conversion", run(), cancel=lambda: converter.cancel(job_id), progress=prog)
    return {"convert_id": job_id, "status": "started",
            "note": "CPU conversion; the original GGUF is never modified"}


@app.get("/api/models/convert/{job_id}")
async def convert_status(job_id: str) -> dict[str, Any]:
    prog = jobs.progress.get(job_id)
    if not prog or prog.get("kind") != "conversion":
        raise HTTPException(404, "unknown conversion job")
    return {"job_id": job_id, "running": job_id in jobs.running_background(), **prog}


@app.post("/api/models/convert/{job_id}/cancel")
async def convert_cancel(job_id: str) -> dict[str, Any]:
    if jobs.progress.get(job_id, {}).get("kind") != "conversion":
        raise HTTPException(404, "unknown conversion job")
    converter.cancel(job_id)
    return {"ok": True, "cancelling": True}


# --------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------
def get_ninfer_adapter() -> Any:
    """The ninfer adapter for the newest installed ninfer-serve (probed by ensure_ninfer_probed)."""
    a = _state.get("ninfer_adapter")
    if a is not None:
        return a
    exe = find_ninfer_exe()
    if not exe:
        raise HTTPException(409, "ninfer is not installed — POST /api/backends/ninfer/install")
    a = NInferAdapter(exe)
    a.evidence = db
    _state["ninfer_adapter"] = a
    return a


async def ensure_ninfer_probed() -> Any:
    a = get_ninfer_adapter()
    if not a.manifest.verified_flags_verified_at:
        await a.probe()
    return a


def maya_summary() -> dict[str, Any]:
    cat = BACKEND_CATALOG["maya"]
    return {"status": "ATTACH_ONLY", "managed": False,
            "reason": ("Maya serves its own fixed set of very large models from its own server "
                       f"(http://127.0.0.1:{cat['default_port']}). NIS can attach to a running Maya server "
                       "to proxy and measure it, but cannot launch, configure or tune it.")}


async def _maya_adapter() -> Any:
    """An attached Maya server, or one already listening on its default port."""
    cat = BACKEND_CATALOG["maya"]
    for attached in db.get_json("attached_servers") or []:
        if attached.get("backend_id") == "maya":
            adapter = ExternalServerAdapter(attached["base_url"], "maya", "Project Maya")
            await adapter.probe()
            if not any("unreachable" in n for n in adapter.manifest.notes):
                return adapter
    try:
        async with httpx.AsyncClient(timeout=2.0, verify=False, trust_env=False) as c:
            r = await c.get(f"http://127.0.0.1:{cat['default_port']}/api/ps")
        if r.status_code == 200:
            adapter = ExternalServerAdapter(f"http://127.0.0.1:{cat['default_port']}", "maya", "Project Maya")
            await adapter.probe()
            return adapter
    except (httpx.HTTPError, ValueError):
        pass
    return None


def get_strata_adapter() -> Any:
    """The Strata adapter (probed at startup when the Terminal is installed)."""
    a = _state.get("strata_adapter")
    if a is None:
        from ..backends.strata import StrataAdapter
        a = StrataAdapter()
        a.evidence = db
        _state["strata_adapter"] = a
    return a


async def ensure_strata_probed() -> Any | None:
    """Probe Strata when the Terminal is installed; None when it is not."""
    from ..backends.strata import find_strata_cli
    if not (find_strata_cli() or _state.get("strata_adapter")):
        return None
    a = get_strata_adapter()
    if not a.manifest.verified_flags_verified_at:
        await a.probe()
    return a


def resolve_adapter(backend_id: str) -> Any:
    """Resolve a PROBED adapter by backend id; fail-closed with precise reasons."""
    if backend_id in ("llama.cpp", "llamacpp"):
        try:
            a = get_adapter()
        except FileNotFoundError as exc:
            raise HTTPException(409, "the llama.cpp backend is not installed on this machine") from exc
        if not a.manifest.verified_flags_verified_at:
            raise HTTPException(503, "the llama.cpp backend is still being probed; retry in a moment")
        return a
    if backend_id == "ninfer":
        a = _state.get("ninfer_adapter")
        if a is None or not a.manifest.verified_flags_verified_at:
            raise HTTPException(409, "ninfer is not installed or not probed yet — GET /api/backends first or retry")
        return a
    if backend_id == "strata":
        a = _state.get("strata_adapter")
        if a is None or not a.manifest.verified_flags_verified_at:
            raise HTTPException(409, "Strata is not installed or not probed yet — "
                                     "install it from the Inference Engines panel first")
        return a
    if backend_id == "maya":
        info = maya_summary()
        raise HTTPException(409, info["reason"])
    raise HTTPException(404, f"unknown backend {backend_id}")


def _plan_sync(art: dict[str, Any], cfg: dict[str, Any], vram_total: int | None,
               vram_free: int | None, ram_avail: int | None) -> dict[str, Any]:
    path = art["local_path"]
    if art.get("artifact_kind") == "ninfer" or path.lower().endswith(".ninfer"):
        try:
            manifest: dict[str, Any] | None = read_ninfer_manifest(path)
        except NinferManifestError:
            manifest = None
        measured = db.get_json(f"measured_placement:ninfer:{art.get('id')}")
        return ninfer_memory_plan(Path(path).stat().st_size, cfg, vram_total, vram_free, ram_avail,
                                  manifest=manifest, measured=measured)
    build = getattr(getattr(_state.get("adapter"), "manifest", None), "build", None)
    gg = read_metadata_shards(path)
    # Reliability concern 1 — this machine's measured allocation evidence applies ONLY to
    # the exact configuration family: same model file, hardware, backend binary, context,
    # placement and execution modes. Related families get a hint, never the numbers.
    try:
        from ..performance import alloc_evidence as ae
        manifest = getattr(_state.get("adapter"), "manifest", None)
        artifact = db.query("SELECT sha256, quant FROM model_artifacts WHERE id=?",
                            (art["id"],))[0]
        hw = db.get_json("hardware_last_scan") or {}
        dims = ae.family_dimensions(
            backend_id="llama.cpp", backend_build=getattr(manifest, "build", None),
            backend_sha256=getattr(manifest, "executable_sha256", None),
            hardware_fingerprint=(hw or {}).get("fingerprint"),
            gpu_names=[g.get("name") for g in ((hw or {}).get("hardware", {}).get("gpus") or [])
                       if isinstance(g, dict)],
            artifact_sha256=artifact.get("sha256"), quant=artifact.get("quant"),
            arch=gg.kv.get("general.architecture"), config=cfg)
        record = db.get_json(ae.exact_key(dims))
        if ae.exact_match(record, dims) and record.get("detected"):
            cfg = {**cfg, "measured_cliff": ae.measured_cliff_for_planner(record)}
        else:
            related = [r for r in (db.query("SELECT key FROM kv WHERE key LIKE 'alloc_cliff:%'")
                                    or []) if ae.related_match(db.get_json(r["key"]), dims)]
            if related:
                cfg = {**cfg, "related_allocation_hint":
                       "a related placement family was measured here; its boundary informed the "
                       "optimizer's probe, but this family's own numbers are not yet measured"}
    except (AttributeError, KeyError, IndexError, TypeError):
        pass
    return memory_plan(gg, {**cfg, "backend_build": build}, vram_total, vram_free, ram_avail)


async def plan_for(art: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Planner prediction using *live* free-memory readings. None when metadata is unreadable."""
    vram_total = gpu_total_mib()
    vram_free, ram_avail = await live_memory()
    try:
        return await asyncio.to_thread(_plan_sync, art, cfg, vram_total, vram_free, ram_avail)
    except (GgufError, NinferManifestError, OSError, ValueError) as e:
        # A corrupt header can make the geometry invalid (ValueError): plan unknown, never a 500.
        log.info("planner skipped for %s: %s", art.get("file_name"), e)
        return None


def _save_measured(status: dict[str, Any], measured: dict[str, Any]) -> dict[str, Any] | None:
    """Persist the measured placement of a load and its gap from the planner's prediction.

    Later estimates for the same artifact use these numbers instead of guessing, and the
    gap says plainly whether the planner under- or over-estimated.
    """
    backend, art_id = status.get("backend_id"), status.get("artifact_id")
    if not backend or not art_id:
        return None
    predicted = (status.get("predicted_placement") or {}).get("components") or {}
    gap: dict[str, Any] = {}
    if backend == "llama.cpp":
        weights = [predicted.get(k) for k in ("weights_non_expert_vram_mib", "weights_expert_vram_mib")]
        host = [predicted.get(k) for k in ("weights_expert_ram_mib", "weights_cpu_layers_ram_mib")]
        gap = {
            "device_weights": summarize_gap(sum(weights) if all(w is not None for w in weights) else None,
                                            measured.get("weights_device_mib")),
            "host_weights": summarize_gap(sum(host) if all(h is not None for h in host) else None,
                                          measured.get("weights_host_mib")),
            # The engine splits the cache between the card and RAM; the planner's figure covers
            # the whole cache, so totals are compared with totals.
            "kv_cache": summarize_gap(predicted.get("kv_vram_mib_at_capacity"),
                                      (None if measured.get("kv_device_mib") is None else
                                       measured["kv_device_mib"] + (measured.get("kv_host_mib") or 0))),
            "compute_buffers": summarize_gap(predicted.get("compute_buffers_mib_heuristic"),
                                             measured.get("compute_device_mib")),
        }
    applied = {k: v for k, v in (status.get("applied_config") or {}).items() if k != "model_path"}
    record = {**measured, "backend_id": backend, "config": applied, "planner_gap": gap,
              "load_s": status.get("load_s"), "saved_at": now_iso()}
    # Task 3 — the complete evidence of one real load, normalized for calibration reuse:
    # identity (build, executable hash), configuration (context, microbatch, attention,
    # expert placement), and what the engine itself reserved. Throughput and correctness
    # live in the benchmark rows — this record is about the allocation.
    manifest = getattr(_state.get("adapter"), "manifest", None) if backend == "llama.cpp" else None
    record["load_evidence"] = {
        "evidence": "MEASURED_LOCAL",
        "backend_build": getattr(manifest, "build", None),
        "executable_sha256": getattr(manifest, "executable_sha256", None),
        "context_tokens": applied.get("context_tokens"),
        "microbatch": applied.get("ubatch"), "batch": applied.get("batch"),
        "flash_attn": applied.get("flash_attn"),
        "kv_dtype": [applied.get("kv_k"), applied.get("kv_v")],
        "expert_placement": {"cpu_moe": applied.get("cpu_moe"), "n_cpu_moe": applied.get("n_cpu_moe"),
                             "moe_cache_mib": applied.get("moe_cache_mib"),
                             "cpu_expert_blocks": applied.get("cpu_expert_blocks")},
        # Concern 4 — every memory figure is labeled with what it actually is. The engine
        # reports its own reservations; dedicated-VRAM pressure comes from device-wide
        # telemetry (benchmark rows); shared-GPU paging is NOT reported by the engine.
        "memory_reporting": {
            "engine_reserved_compute_mib": measured.get("compute_device_mib"),
            "engine_reserved_kv_mib": (None if measured.get("kv_device_mib") is None else
                                       measured["kv_device_mib"] + (measured.get("kv_host_mib") or 0)),
            "engine_weights_device_mib": measured.get("weights_device_mib"),
            "engine_weights_host_mib": measured.get("weights_host_mib"),
            "expert_cache_allocated_mib": applied.get("moe_cache_mib") or 0,
            "dedicated_vram_in_use": "MEASURED(device-wide telemetry peaks; recorded with the "
                                     "benchmark rows, not with this load)",
            "shared_gpu_memory": "UNMEASURED(the engine does not report Windows shared-memory "
                                 "paging; telemetry min-free-VRAM is the only signal)",
            "runtime_overhead": "inside the engine's device total; not separately attributable",
            "provenance": "MEASURED_LOCAL(backend load report)",
        },
        "compute_reserved_mib": measured.get("compute_device_mib"),
        "kv_allocated_mib": (None if measured.get("kv_device_mib") is None else
                             measured["kv_device_mib"] + (measured.get("kv_host_mib") or 0)),
        "weights_placement": {"device_mib": measured.get("weights_device_mib"),
                              "host_mib": measured.get("weights_host_mib")},
    }
    db.set_json(f"measured_placement:{backend}:{art_id}", record)
    return gap


def _plan_cfg(cfg: RuntimeConfig) -> dict[str, Any]:
    return {
        "context_tokens": cfg.context_tokens, "gpu_layers": cfg.gpu_layers,
        "kv_k": cfg.kv_k, "kv_v": cfg.kv_v, "cpu_moe": cfg.cpu_moe, "n_cpu_moe": cfg.n_cpu_moe,
        "moe_cache_mib": cfg.moe_cache_mib or 0, "parallel_slots": cfg.parallel_slots or 1,
        "ubatch": cfg.ubatch or 512, "expert_host_mib": cfg.expert_host_mib,
        "host_kv_mib": cfg.host_kv_mib, "kv_headroom_mib": cfg.kv_headroom_mib,
    }


@app.post("/api/runtime/start")
async def runtime_start(req: StartRequest) -> dict[str, Any]:
    art = get_runnable_artifact(req.artifact_id)
    adapter = resolve_adapter(req.backend_id)
    settings = {k: v for k, v in req.model_dump(exclude_unset=True).items()
                if k in _RUNTIME_FIELDS and (v is not None or k == "gpu_layers")}
    settings.update(req.extra or {})
    cfg = runtime_config_from(art, settings)
    if db.setting("model_residency", "until_stopped") == "unload_after_idle":
        cfg.residency_unload_s = int(float(db.setting("model_idle_unload_minutes", 10) or 10) * 60)
    require_runtime_available()
    predicted = await plan_for(art, _plan_cfg(cfg))
    # Planning awaited above: an exclusive job may have claimed the runtime in that window.
    require_runtime_available()
    res = await runtime.start(cfg, artifact_id=req.artifact_id, adapter=adapter, predicted=predicted)
    res["backend_id"] = req.backend_id
    res["predicted_placement"] = predicted
    await sync_backend_pid()
    if not res.get("ok"):
        raise HTTPException(502, detail=res)
    return res


@app.post("/api/runtime/stop")
async def runtime_stop() -> dict[str, Any]:
    owner = jobs.runtime_blocked_reason()
    if owner:
        raise HTTPException(409, f"the runtime is in use: {owner}")
    res = await runtime.stop()
    await sync_backend_pid()
    return res


@app.get("/api/runtime/status")
async def runtime_status() -> dict[str, Any]:
    await runtime_poll()
    st = runtime.status()
    st["backend_id"] = getattr(runtime.adapter, "backend_id", None) if runtime.adapter else None
    st["blocked_by"] = ("Updating " + _state["updating"]) if _state.get("updating") else jobs.runtime_blocked_reason()
    st["inference"] = inference.snapshot()
    if runtime.adapter is not None and runtime.state in ("ready", "loading", "starting"):
        # While loading, surface the engine's own progress (Strata prints "Loading the
        # model… N s"); never an invented percentage.
        if runtime.state != "ready":
            prog = getattr(runtime.adapter, "loading_progress", None)
            st["loading_progress"] = prog() if callable(prog) else None
            # Phase 24 — the honest cold-start note for large host-expert loads.
            if (getattr(runtime.adapter, "backend_id", None) == "strata"
                    and runtime.applied and _artifact_is_large(runtime.artifact_id)):
                from ..backends.strata import has_lock_pages_privilege
                priv = has_lock_pages_privilege()
                if priv is False:
                    st["cold_start_note"] = (
                        "This model loads ~10.9 GiB of experts into RAM. Windows is doing "
                        "that through 4 KB pages because this account does not have "
                        "'Lock pages in memory', which is why it takes a few minutes. "
                        "An Administrator can grant it (Strata ships "
                        "terminal\\tools\\windows\\enable_large_pages.ps1), then sign out "
                        "and back in — the load should then take seconds instead of minutes. "
                        "NIS does not change Windows privileges by itself.")
        if runtime.state == "ready":
            health, metrics, logs = await asyncio.gather(runtime.adapter.health(), runtime.adapter.parse_metrics(),
                                                         runtime.adapter.tail_logs(30))
            st["backend_health"], st["backend_metrics"], st["logs_tail"] = health, metrics, logs
        st["backend_last_request"] = await runtime.adapter.request_stats()
        st["backend_live"] = await runtime.adapter.live_throughput()
        measured = runtime.measured
        if (measured and measured.get("complete") and runtime.started_at
                and getattr(runtime, "_calibration_saved", None) != runtime.started_at):
            # Once per load: keep what the backend really allocated, and how far off the plan was.
            runtime._calibration_saved = runtime.started_at
            runtime.planner_gap = await asyncio.to_thread(_save_measured, st, measured)
        # P1/P3 — did this build apply the requested expert placement and the full context?
        st["placement_verification"] = verify_placement_vs_config(st.get("applied_config"), measured)
        if runtime.started_at:
            st["since_load"] = telemetry.window(runtime.started_at, time.time(), names=[
                "gpu_vram_used_mib", "gpu_vram_free_mib", "backend_ram_mib", "backend_commit_mib",
                "ram_available_mib", "gpu_temp_c", "gpu_power_w", "gpu_util", "cpu_util"])
    return st


class CandidateRegisterRequest(BaseModel):
    path: str
    note: Optional[str] = None


def _llama_candidates() -> list[dict[str, Any]]:
    return db.get_json("backend_candidates") or []


async def _probe_candidate(entry: dict[str, Any]) -> dict[str, Any]:
    """Probe a candidate exe in place: build, commit, sha256 — never activating it."""
    try:
        fresh = LlamaCppAdapter(entry["path"])
        fresh.evidence = db
        await fresh.probe()
        m = fresh.manifest
        return {"path": entry["path"], "present": True, "build": m.build, "commit": m.commit,
                "version": m.executable_version, "sha256": m.executable_sha256,
                "moe_capabilities": fresh.moe_capabilities(),
                "matches_active_adapter": bool(_state.get("adapter")
                                               and getattr(_state.get("adapter"), "exe", None)
                                               and Path(_state["adapter"].exe).resolve() == Path(entry["path"]).resolve()),
                "note": entry.get("note"),
                "registered_at": entry.get("registered_at")}
    except Exception as e:                          # noqa: BLE001 - a candidate that fails its probe reports why
        return {"path": entry["path"], "present": False, "error": f"{type(e).__name__}: {e}"[:200],
                "note": entry.get("note"), "registered_at": entry.get("registered_at")}


@app.post("/api/backends/llama-candidates")
async def register_llama_candidate(req: CandidateRegisterRequest) -> dict[str, Any]:
    """Register an ALTERNATE llama.cpp build as a managed candidate (Phase 17).

    The candidate is probed in place (build/commit/sha256/capabilities) but never
    activated: the stable pinned backend stays the active adapter. Benchmarking a
    candidate runs it directly (harness --server or NIS_LLAMA_SERVER) — identity,
    evidence and profiles stay fingerprint-gated per executable hash.
    """
    path = Path(req.path)
    if not path.is_file():
        raise HTTPException(400, f"candidate not found: {path}")
    cands = _llama_candidates()
    if any(c.get("path") == str(path) for c in cands):
        raise HTTPException(409, "this candidate path is already registered")
    entry = {"path": str(path), "registered_at": now_iso(), "note": req.note}
    probe = await _probe_candidate(entry)
    if not probe.get("present"):
        raise HTTPException(400, f"candidate failed its version probe: {probe.get('error')}")
    entry["build"], entry["commit"], entry["sha256"] = probe.get("build"), probe.get("commit"), probe.get("sha256")
    cands.append(entry)
    db.set_json("backend_candidates", cands)
    return {"registered": True, "candidate": probe,
            "note": "registered only — the active backend is unchanged; benchmark candidates "
                    "directly (harness --server) or point NIS_LLAMA_SERVER at the path"}


class CandidateActivateRequest(BaseModel):
    path: str


@app.post("/api/backends/llama-candidates/activate")
async def activate_llama_candidate(req: CandidateActivateRequest) -> dict[str, Any]:
    """Switch the runtime adapter to a REGISTERED candidate after restart.

    The candidate must already be registered and must still pass its probe. The pinned
    binary is not modified; the preference persists and the switch takes effect on the
    next control-plane start (banner surfaced in /api/backends and the UI). Deactivate
    returns to the pinned build. Profiles are keyed by evidence fingerprint (executable
    hash), so both engines keep their own verified profiles.
    """
    cands = _llama_candidates()
    entry = next((c for c in cands if c.get("path") == req.path), None)
    if entry is None:
        raise HTTPException(404, "candidate is not registered — register it first")
    probe = await _probe_candidate(entry)
    if not probe.get("present"):
        raise HTTPException(400, f"candidate fails its probe: {probe.get('error')}")
    db.set_json("llama_active_candidate", {"path": req.path, "build": probe.get("build"),
                                           "activated_at": now_iso()})
    return {"activated": req.path, "build": probe.get("build"),
            "takes_effect": "next control-plane start (restart the app or the service)",
            "stable_binary_untouched": True,
            "profiles": "fingerprint-gated per executable hash — nothing is lost by switching"}


@app.post("/api/backends/llama-candidates/deactivate")
async def deactivate_llama_candidate() -> dict[str, Any]:
    db.set_json("llama_active_candidate", None)
    return {"activated": None, "takes_effect": "next control-plane start",
            "back_to": "the pinned build"}


@app.get("/api/backends/llama-candidates")
async def list_llama_candidates() -> dict[str, Any]:
    return {"candidates": [await _probe_candidate(c) for c in _llama_candidates()]}


@app.delete("/api/backends/llama-candidates")
async def remove_llama_candidate(path: str) -> dict[str, Any]:
    cands = _llama_candidates()
    kept = [c for c in cands if c.get("path") != path]
    if len(kept) == len(cands):
        raise HTTPException(404, "no such candidate")
    db.set_json("backend_candidates", kept)
    return {"removed": path}


# ---------------------------------------------------------------------------
# Strata installation, model import and update management (Phase 19/21)
# ---------------------------------------------------------------------------
# NOTE: POST /api/backends/strata/install is handled by the generic
# /api/backends/{backend_id}/install endpoint (registered earlier in this file),
# whose `strata` branch runs the version-pinned installer below. The specific
# route that used to live here was shadowed by the generic one AND imported
# function names that do not exist — it raised ImportError on every request.
@app.post("/api/backends/strata/import-model")
async def strata_import_model(req: StartRequest) -> dict[str, Any]:
    """Import an existing GGUF into Strata's model library (no re-download)."""
    from ..backends.strata_installer import import_model
    from ..backends.strata import find_strata_cli
    cli = find_strata_cli()
    if not cli:
        raise HTTPException(400, "Strata CLI not found; install Strata first")
    art = get_runnable_artifact(req.artifact_id)
    result = await asyncio.to_thread(import_model, cli, Path(art["local_path"]))
    if not result.get("ok"):
        raise HTTPException(502, result.get("error", "model import failed"))
    return result


@app.post("/api/backends/strata/update-check")
async def strata_update_check() -> dict[str, Any]:
    """Check for Strata updates. Metadata only — nothing is downloaded."""
    from ..backends.strata_installer import check_updates
    from ..backends.strata import terminal_version
    installed = terminal_version()
    result = await asyncio.to_thread(check_updates, installed)
    return result


class UpdatePolicyRequest(BaseModel):
    engine_id: Optional[str] = None     # None = global policy
    policy: str = "manual"              # manual | notify | automatic


@app.post("/api/backends/update-policy")
async def set_engine_update_policy(req: UpdatePolicyRequest) -> dict[str, Any]:
    """Set the update policy for all engines or a specific engine."""
    from ..backends.engine_manager import set_update_policy
    try:
        result = set_update_policy(db, req.engine_id, req.policy)
        return result
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/backends/engine-manager")
async def engine_manager_status() -> dict[str, Any]:
    """The unified engine discovery + compatibility + recommendation view."""
    from ..backends.engine_manager import discover_engines
    engines = await asyncio.to_thread(discover_engines, db, ROOT)
    return {"engines": engines, "active_preference": db.get_json("llama_active_candidate"),
            "global_policy": db.get_json("engine_update_policy_global") or "manual",
            "policies": db.get_json("engine_update_policies") or {}}


class AttachRequest(BaseModel):
    backend_id: str = "maya"
    base_url: str


@app.post("/api/backends/attach")
async def attach_server(req: AttachRequest) -> dict[str, Any]:
    """Attach to an inference server NIS did not launch (e.g. a running Maya)."""
    if req.backend_id not in ("maya", "external"):
        raise HTTPException(400, "attachable backends: maya, external")
    try:
        adapter = ExternalServerAdapter(req.base_url, req.backend_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    manifest = await adapter.probe()
    if any("unreachable" in n for n in manifest.notes):
        raise HTTPException(502, f"no OpenAI-compatible server answered at {req.base_url}/v1/models")
    attached = [a for a in db.get_json("attached_servers") or [] if a.get("backend_id") != req.backend_id]
    attached.append({"backend_id": req.backend_id, "base_url": adapter.base_url})
    db.set_json("attached_servers", attached)
    return {"attached": True, "backend_id": req.backend_id, "url": adapter.base_url,
            "notes": manifest.notes, "tunable": False}


@app.delete("/api/backends/attach/{backend_id}")
async def detach_server(backend_id: str) -> dict[str, Any]:
    attached = db.get_json("attached_servers") or []
    kept = [a for a in attached if a.get("backend_id") != backend_id]
    db.set_json("attached_servers", kept)
    return {"detached": backend_id, "removed": len(attached) - len(kept)}


@app.post("/api/backends/maya/check")
async def maya_check() -> dict[str, Any]:
    """Explicit action: refresh the release evidence and, for a configured checkout, run Maya's own
    prerequisite check (START-MAYA.bat --check reports toolchain/RAM/page file; it builds nothing
    and downloads no model)."""
    from ..backends.registry import release_summary, toolchain_probe
    repo = BACKEND_CATALOG["maya"]["repo"]
    result: dict[str, Any] = {"release": None, "check_output": None, "error": None}
    try:
        result["release"] = await release_summary(repo)
        db.set_json("maya_release_check", result["release"])
    except Exception as e:
        result["error"] = f"release check failed: {type(e).__name__}"
    _state["toolchain"] = await asyncio.to_thread(toolchain_probe)
    checkout = db.get_kv("maya_checkout_dir")
    if checkout and Path(checkout).is_dir():
        import locale
        bat = Path(checkout) / "START-MAYA.bat"
        if not bat.is_file():
            result["error"] = f"START-MAYA.bat not found in {checkout}"
        else:
            try:
                proc = await asyncio.create_subprocess_exec(
                    str(bat), "--check", cwd=str(checkout), stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=120)
                result["check_output"] = out.decode("utf-8", "replace")[-4000:]
                result["check_rc"] = proc.returncode
            except (OSError, asyncio.TimeoutError) as e:
                result["error"] = f"Maya --check could not run: {type(e).__name__}: {e}"
    return await maya_status() | {"check": result}


class MayaCheckoutRequest(BaseModel):
    path: Optional[str] = None


@app.post("/api/backends/maya/checkout")
async def maya_checkout(req: MayaCheckoutRequest) -> dict[str, Any]:
    if req.path and not Path(req.path).is_dir():
        raise HTTPException(400, "not a directory")
    db.set_kv("maya_checkout_dir", req.path or "")
    return await maya_status()


# --------------------------------------------------------------------------
# Compatibility and preparation
# --------------------------------------------------------------------------
@app.get("/api/models/{artifact_id}/prepare/{backend_id}")
async def prepare_artifact(artifact_id: str, backend_id: str) -> dict[str, Any]:
    """Backend-aware readiness: can this backend run this artifact, and what is missing?
    CPU-only; never loads weights."""
    art = get_artifact(artifact_id)
    adapter = (await ensure_ninfer_probed()) if backend_id == "ninfer" else resolve_adapter(backend_id)
    insp = await adapter.inspect_model(art["local_path"])
    if insp.supported:
        return {"status": "READY", "backend": backend_id, "artifact_path": art["local_path"],
                "artifact_id": art["id"], "compat": insp.status.value, "reason": insp.reason}
    if backend_id == "ninfer" and art["local_path"].lower().endswith(".gguf"):
        source = inspect_artifact(art["local_path"])
        recipe = recipe_for(source.get("arch"))
        can_convert = bool(converter.availability(source.get("arch"), _ninfer_version())["python_311_available"])
        return await asyncio.to_thread(prepare_for_backend, art["local_path"], backend_id, adapter,
                                       library, catalog, db, recipe, can_convert)
    return {"status": "INCOMPATIBLE", "backend": backend_id, "reason": insp.reason}


@app.get("/api/models/{artifact_id}/compat")
async def model_compat(artifact_id: str) -> dict[str, Any]:
    art = get_artifact(artifact_id)
    insp = inspect_artifact(art["local_path"])
    default_cfg = _plan_cfg(RuntimeConfig(model_path=art["local_path"], context_tokens=8192))
    plan = await plan_for(art, default_cfg)
    vram_free, ram_avail = await live_memory()
    return {"artifact_id": artifact_id, "inspection": insp, "compat": _compat_for(art["local_path"], insp, art["id"]),
            "memory_plan_preview": plan or {"feasibility": "UNKNOWN", "warnings": ["metadata unreadable"]},
            "hardware": {"vram_total_mib": gpu_total_mib(), "vram_free_mib": vram_free,
                         "ram_available_mib": ram_avail, "provenance": "MEASURED(live)"}}


# --------------------------------------------------------------------------
# Installed compatible engines for one artifact (Phase 21 cross-engine Auto Optimize)
# --------------------------------------------------------------------------
async def optimization_engines(art: dict[str, Any], requested: str = "auto") -> list[dict[str, Any]]:
    """Installed engines that can run this artifact, best-evidence first.

    Every installed engine answers for itself (its own compatibility check);
    ordering is decided by MEASURED evidence on this machine, never by which
    engine has a dedicated build. Unavailable engines are kept in the list with
    the precise reason, so the UI can say why an engine is out.
    """
    wanted: list[str] = []
    if requested == "auto":
        wanted = ["llama.cpp", "strata"]
        if art["local_path"].lower().endswith(".ninfer"):
            wanted.append("ninfer")
    elif requested == "ninfer" and not art["local_path"].lower().endswith(".ninfer"):
        raise HTTPException(422, "ninfer runs .ninfer artifacts only")
    else:
        wanted = [requested]
    out: list[dict[str, Any]] = []
    for backend_id in wanted:
        entry: dict[str, Any] = {"backend_id": backend_id}
        try:
            adapter = resolve_adapter(backend_id)
        except HTTPException as e:
            out.append({**entry, "available": False, "reason": str(e.detail)})
            continue
        try:
            insp = await adapter.inspect_model(art["local_path"])
        except Exception as e:                       # noqa: BLE001 — a broken probe must not kill the list
            out.append({**entry, "available": False, "reason": f"compatibility check failed: {e}"})
            continue
        if not insp.supported:
            out.append({**entry, "available": False, "reason": insp.reason, "compat": insp.status.value})
            continue
        out.append({**entry, "available": True, "adapter": adapter, "compat": insp.status.value,
                    "reason": insp.reason, "extra": insp.extra,
                    "version": (getattr(adapter.manifest, "build", None)
                                or adapter.manifest.executable_version)})
    available = [e for e in out if e.get("available")]
    if requested == "auto" and len(available) > 1:
        available = _engines_by_verified_evidence(art, available)
    return available + [e for e in out if not e.get("available")]


def _engines_by_verified_evidence(art: dict[str, Any], engines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order engines by their best measured decode on THIS artifact (newest row wins ties).

    An engine with no measurements goes last, in stable order — a prediction never
    outranks a measurement.
    """
    def best_decode(backend_id: str) -> tuple[float, float]:
        rows = db.query(
            "SELECT decode_tps, rowid FROM benchmarks WHERE artifact_id=? AND backend_id=? "
            "AND quality_ok=1 AND decode_tps IS NOT NULL ORDER BY decode_tps DESC LIMIT 1",
            (art["id"], backend_id))
        return (float(rows[0]["decode_tps"]), float(rows[0]["rowid"])) if rows else (-1.0, -1.0)
    return sorted(engines, key=lambda e: best_decode(e["backend_id"]), reverse=True)


def _engine_evidence(artifact_id: str, backend_id: str) -> dict[str, Any] | None:
    row = db.query(
        "SELECT decode_tps, prefill_tps, ttft_ms, load_s, peak_vram_mib, peak_ram_mib, finished_at, backend_build "
        "FROM benchmarks WHERE artifact_id=? AND backend_id=? AND quality_ok=1 AND decode_tps IS NOT NULL "
        "ORDER BY decode_tps DESC LIMIT 1", (artifact_id, backend_id))
    return dict(row[0]) if row else None


ENGINE_PREFERENCES = ("fastest_inference", "fastest_first_response", "memory_efficient")


def _preference_key(evidence: dict[str, Any] | None, preference: str) -> tuple[float, ...]:
    """Sort key for one engine's verified evidence under a user preference.

    Descending (highest key first). A first response is load + first token — a fast
    steady-state engine that takes four minutes to load is exactly what this preference
    exists to avoid. Memory counts what the load really reserved, GPU and RAM together.
    An engine with no measurements sorts under every measured one for every preference.
    """
    if not evidence:
        return (float("-inf"), 0.0)
    decode = float(evidence.get("decode_tps") or 0)
    if evidence.get("currently_loaded"):
        cold_s = (float(evidence.get("ttft_ms") or 0)) / 1000.0      # no load needed
    else:
        cold_s = (float(evidence.get("first_response_s")
                        if evidence.get("first_response_s") is not None
                        else (float(evidence.get("load_s") or 0)
                              + (float(evidence.get("ttft_ms") or 0)) / 1000.0)))
    mem = (float(evidence.get("peak_vram_mib") or 0) + float(evidence.get("peak_ram_mib") or 0))
    if preference == "memory_efficient":
        return (-mem, decode)                          # lightest first, decode breaks ties
    return (decode, -cold_s)                           # fastest_*: decode first, cold cost breaks ties


def _artifact_is_large(artifact_id: str | None) -> bool:
    """Big enough that the Windows 4 KiB-page hydration path matters (>4 GiB)."""
    if not artifact_id:
        return False
    rows = db.query("SELECT size_bytes FROM model_artifacts WHERE id=?", (artifact_id,))
    try:
        return bool(rows) and (rows[0]["size_bytes"] or 0) > (4 << 30)
    except (KeyError, IndexError, TypeError):
        return False


def _load_evidence_for(artifact_id: str, backend_id: str, art: dict[str, Any],
                       ttft_ms: float | None = None, bench_load_s: float | None = None) -> dict[str, Any]:
    """Cold/warm load evidence for one engine+artifact, plus the user-visible first
    response: (load if the model is not already loaded) + inference first token.

    Sources, best first: the recorded cold/warm investigation evidence; the verified
    benchmark row's own load seconds (labelled as a benchmark-load estimate); otherwise
    the first-response estimate is explicitly uncertain — never an invented number.
    """
    from ..performance import load_evidence
    ev = load_evidence.get(db, backend_id, art.get("sha256")) or {}
    currently_loaded = bool(
        runtime.state == "ready" and runtime.artifact_id == artifact_id
        and getattr(runtime.adapter, "backend_id", None) == backend_id
        and (runtime.model_loaded is not False))
    out: dict[str, Any] = {k: ev[k] for k in ("cold_s", "warm_s", "samples", "source",
                                              "cold_measured_at", "warm_measured_at")
                           if ev.get(k) is not None}
    out["currently_loaded"] = currently_loaded
    load_s = None
    if not currently_loaded:
        # Without session context the COLD number is the honest promise: the user can
        # always hit it. The warm reload is recorded alongside for the loaded-session case.
        load_s = ev.get("cold_s") or ev.get("warm_s") or bench_load_s
        out["load_estimate_s"] = load_s
        out["load_source"] = ("measured cold start" if ev.get("cold_s")
                              else "measured warm reload" if ev.get("warm_s")
                              else "benchmark load" if bench_load_s else None)
    # The user-visible number exists only when every part of it is grounded: an
    # unloaded engine whose load time is unknown gets NO first-response figure at all.
    if currently_loaded or load_s is not None:
        if ttft_ms:
            out["first_response_s"] = round((load_s or 0) + float(ttft_ms) / 1000.0, 1)
    out["load_uncertain"] = not currently_loaded and load_s is None
    return out


@app.get("/api/models/{artifact_id}/engines")
async def model_engines(artifact_id: str, preference: str = "fastest_inference") -> dict[str, Any]:
    """The compatible installed engines for a model, with verified performance and the
    recommendation Auto Optimize would follow under the user's preference. Honest when
    no comparison exists."""
    if preference not in ENGINE_PREFERENCES:
        raise HTTPException(422, f"unknown preference '{preference}' "
                                 f"(one of {', '.join(ENGINE_PREFERENCES)})")
    art = get_runnable_artifact(artifact_id)
    engines = await optimization_engines(art, "auto")
    cards = []
    for e in engines:
        backend_id = e["backend_id"]
        evidence = await asyncio.to_thread(_engine_evidence, artifact_id, backend_id) if e.get("available") else None
        load_ev = (await asyncio.to_thread(
            _load_evidence_for, artifact_id, backend_id, art,
            (evidence or {}).get("ttft_ms"), (evidence or {}).get("load_s"))
            if e.get("available") else None)
        if evidence is not None:
            # measured rates + load evidence, without losing either
            evidence = {**{k: v for k, v in (load_ev or {}).items()},
                        **evidence,
                        "currently_loaded": (load_ev or {}).get("currently_loaded", False),
                        "first_response_s": (load_ev or {}).get("first_response_s"),
                        "load_uncertain": (load_ev or {}).get("load_uncertain", True)}
        profiles = db.query(
            "SELECT COUNT(*) AS n FROM profiles WHERE artifact_id=? AND backend_id=? AND recommended=1",
            (artifact_id, backend_id))[0]["n"]
        cards.append({
            "engine_id": backend_id,
            "name": {"llama.cpp": "llama.cpp", "strata": "Strata", "ninfer": "NInfer"}.get(backend_id, backend_id),
            "available": bool(e.get("available")),
            "version": e.get("version"),
            "compat": e.get("compat"),
            "component": (e.get("extra") or {}).get("strata_engine"),
            "reason": e.get("reason"),
            "verified": evidence,
            "recommended_profiles": profiles,
            "measured_here": bool(evidence),
        })
    available = [c for c in cards if c["available"]]
    if len(available) > 1:
        # One ordering for every preference: measured evidence first (an engine with no
        # measurements never outranks one with them), then the preference's metric.
        available = sorted(available, key=lambda c: _preference_key(c.get("verified"), preference),
                           reverse=True)
    cards = available + [c for c in cards if not c["available"]]
    recommended = None
    if available:
        top = available[0]
        if top["measured_here"]:
            v = top["verified"]
            if preference == "fastest_first_response":
                if v.get("currently_loaded"):
                    reason = (f"already loaded on this computer — next first token in about "
                              f"{float(v.get('ttft_ms') or 0) / 1000:.1f} s "
                              f"({v.get('decode_tps'):.1f} tok/s once replying)")
                elif v.get("first_response_s") is not None:
                    est = v.get("load_source") or "measured load"
                    reason = (f"{est}: {v['first_response_s']:.1f} s until the first "
                              f"token ({v.get('decode_tps'):.1f} tok/s once replying)")
                elif v.get("load_estimate_s") is not None:
                    reason = (f"about {v['first_response_s']:.1f} s to the first token — the load part is a "
                              f"{v.get('load_source')} estimate, not a measured cold start "
                              f"({v.get('decode_tps'):.1f} tok/s once replying)")
                else:
                    reason = (f"{v.get('decode_tps'):.1f} tok/s once replying — load time unmeasured, "
                              "so the first-response estimate is uncertain")
            elif preference == "memory_efficient":
                reason = (f"measured memory footprint on this computer: "
                          f"{float(v.get('peak_vram_mib') or 0):.0f} MiB VRAM "
                          f"(+{float(v.get('peak_ram_mib') or 0):.0f} MiB RAM), "
                          f"{v.get('decode_tps'):.1f} tok/s")
            else:
                reason = f"measured on this computer: {v['decode_tps']:.1f} tok/s decode"
            recommended = {"engine_id": top["engine_id"], "confidence": "verified",
                           "reason": reason, "preference": preference}
        elif len(available) == 1:
            recommended = {"engine_id": top["engine_id"], "confidence": "documented",
                           "reason": top["reason"], "preference": preference}
        else:
            recommended = {"engine_id": top["engine_id"], "confidence": "potential",
                           "reason": "candidate — no verified comparison yet; Auto Optimize will establish the winner",
                           "preference": preference}
    return {"artifact_id": artifact_id, "engines": cards, "recommended": recommended,
            "preference": preference}


# --------------------------------------------------------------------------
# What-if estimator
# --------------------------------------------------------------------------
@app.post("/api/estimate")
async def estimate(req: EstimateRequest) -> dict[str, Any]:
    art = get_artifact(req.artifact_id)
    s = dict(req.settings or {})
    cfg = {
        "context_tokens": req.context_capacity_tokens,
        "gpu_layers": s.get("gpu_layers", 999),
        "kv_k": s.get("kv_k", "auto"), "kv_v": s.get("kv_v", "auto"),
        "moe_cache_mib": s.get("expert_cache_mib", s.get("moe_cache_mib", 0)) or 0,
        "cpu_moe": bool(s.get("cpu_moe", False)),
        "n_cpu_moe": s.get("n_cpu_moe"),
        "parallel_slots": s.get("parallel_slots", 1) or 1,
        "ubatch": s.get("ubatch", 512),
        "vram_reserve_mib": s.get("vram_reserve_mib"),
        "expert_host_mib": s.get("expert_host_mib"), "host_kv_mib": s.get("host_kv_mib"),
        "kv_headroom_mib": s.get("kv_headroom_mib"),
    }
    unreadable = {"can_run": None, "requires_restart": True, "provenance": "uncalibrated",
                  "predictions": {k: None for k in ("prefill_tps", "decode_tps", "ttft_seconds", "peak_vram_mib",
                                                     "peak_ram_mib", "prefill_time_seconds", "response_seconds")},
                  "ranges": None, "calibration_fingerprint": None, "backend_id": req.backend_id,
                  "warnings": ["Run a hardware scan and a baseline benchmark first"]}
    try:
        plan = await plan_for(art, cfg)
    except (GgufError, NinferManifestError) as e:
        return {**unreadable, "reason": f"artifact unreadable: {e}"}
    if plan is None:
        return {**unreadable, "reason": "artifact unreadable"}

    # calibrated prediction from benchmark history (same artifact, backend and settings)
    try:
        fp = await asyncio.to_thread(evidence_identity, art, resolve_adapter(req.backend_id))
    except (OSError, HTTPException):
        fp = None
    rows = db.query(
        "SELECT * FROM benchmarks WHERE artifact_id=? AND backend_id=? AND fingerprint=? AND error IS NULL AND quality_ok=1",
        (req.artifact_id, req.backend_id, fp))
    requested = {**s, "context_tokens": req.context_capacity_tokens}
    requested["moe_cache_mib"] = requested.pop("expert_cache_mib", requested.get("moe_cache_mib", 0)) or 0
    defaults = RuntimeConfig(model_path=art["local_path"]).__dict__
    def same(a: Any, b: Any) -> bool:
        # "Leave it to the engine" reaches us both as None (RuntimeConfig default, e.g.
        # load_mode) and as "auto" (settings screen). Same meaning, so they must match,
        # or a model's own saved best settings would read "cannot be predicted".
        return a == b or (a in (None, "auto") and b in (None, "auto"))
    def matches(row):
        measured = {**defaults, **json.loads(row["config_json"])}
        return all(same(measured.get(k), v) for k, v in {**defaults, **requested}.items() if k in defaults)
    rows = [r for r in rows if matches(r)]
    predictions: dict[str, Any] = {}
    ranges: dict[str, Any] | None = None
    warnings: list[str] = []
    fingerprint = None
    predicted_any = False
    if rows:
        brs = []
        for r in rows:
            cj = json.loads(r["config_json"])
            brs.append({
                "prompt_tokens": r["prompt_tokens"], "context_tokens": cj.get("context_tokens"),
                "decode_tps": r["decode_tps"], "prefill_tps": r["prefill_tps"], "ttft_ms": r["ttft_ms"],
                "p10_decode": r.get("p10_decode"), "p90_decode": r.get("p90_decode"),
                "p10_prefill": r.get("p10_prefill"), "p90_prefill": r.get("p90_prefill"),
            })
        by_ctx = predict("prompt_tokens", req.planned_prompt_tokens, brs)
        predicted_any = bool(by_ctx) and any((by_ctx.get(m) or {}).get("value") is not None for m in
                                             ("decode_tps", "prefill_tps", "ttft_ms"))
        if by_ctx:
            predictions["decode_tps"] = (by_ctx.get("decode_tps") or {}).get("value")
            predictions["prefill_tps"] = (by_ctx.get("prefill_tps") or {}).get("value")
            ttft_val = (by_ctx.get("ttft_ms") or {}).get("value")
            predictions["ttft_seconds"] = round(ttft_val / 1000.0, 3) if ttft_val else None
            ranges = {k: {"observed": v.get("observed_range"), "predicted": v.get("range"),
                          "provenance": v.get("provenance"), "spread_pct": v.get("spread_pct"),
                          "domain": v.get("domain")}
                      for k, v in by_ctx.items()}
            fingerprint = hashlib.sha256(json.dumps([[r["id"], r["decode_tps"]] for r in rows]).encode()).hexdigest()[:12]
            for key, value in by_ctx.items():
                if (value.get("provenance") or "").startswith("extrapolated"):
                    warnings.append(f"{key}: outside the measured prompt-length range — extrapolation, low confidence")
        else:
            warnings.append("benchmark rows exist but none usable for this prompt length")
    else:
        warnings.append("No local benchmark for exactly these settings yet: throughput predictions unavailable")

    if predictions.get("prefill_tps") and req.planned_prompt_tokens:
        predictions["prefill_time_seconds"] = round(req.planned_prompt_tokens / predictions["prefill_tps"], 2)
    # Memory: measured peaks for this exact configuration when they exist, otherwise the plan.
    measured_vram = [r["peak_vram_mib"] for r in rows if r.get("peak_vram_mib")]
    measured_ram = [r["peak_ram_mib"] for r in rows if r.get("peak_ram_mib")]
    summary = plan.get("summary") or {}
    predictions["peak_vram_mib"] = max(measured_vram) if measured_vram else summary.get("vram_required_mib")
    predictions["peak_ram_mib"] = max(measured_ram) if measured_ram else summary.get("ram_required_mib")
    if predictions.get("decode_tps") and predictions.get("ttft_seconds") is not None:
        predictions["response_seconds"] = round(predictions["ttft_seconds"] + req.planned_output_tokens / predictions["decode_tps"], 2)
    for k in ("prefill_tps", "decode_tps", "ttft_seconds", "peak_vram_mib", "peak_ram_mib", "prefill_time_seconds"):
        predictions.setdefault(k, None)

    can_run = None if plan.get("feasibility") == "UNKNOWN" else (plan.get("feasibility") in ("FITS_PREDICTED", "FITS_WITH_RISK"))
    reason = plan.get("warnings") or ["fit calculated from tensor metadata + live free memory"]
    limiting = plan.get("limiting_factor")
    if limiting == "dedicated_vram":
        warnings.insert(0, "predicted VRAM exceeds the card's memory: reduce context/KV/expert cache or offload layers")
        # Phase 15 B4 — the risk is stated, not enforced: the user may still apply these settings.
        warnings.insert(0, "This configuration may use shared GPU memory or system swap, resulting in "
                           "substantially lower performance. You can still apply it.")
    elif limiting == "free_vram":
        warnings.insert(0, "not enough VRAM is free right now (another program is using it): close it or use a smaller placement")
    elif limiting == "host_ram":
        warnings.insert(0, "not enough RAM is free right now for the host-resident weights: this will load but will probably page")
    # Phase 15 B4/B5 — context advice travels with the estimate: slow is a warning, never a block,
    # and beyond the trained range is explicitly experimental (no RoPE scaling is ever enabled here).
    trained = plan.get("trained_context_tokens")
    context_advice: dict[str, Any] = {"context_tokens": req.context_capacity_tokens,
                                      "trained_context_tokens": trained,
                                      "beyond_trained": bool(trained and req.context_capacity_tokens > trained),
                                      "warnings": []}
    if req.context_capacity_tokens >= 65536:
        context_advice["warnings"].append("Large context may significantly reduce inference speed on this computer.")
    if context_advice["beyond_trained"]:
        context_advice["warnings"].append(
            f"This is beyond the model's trained context ({trained} tokens): experimental — quality past "
            "the trained range is not guaranteed, and NIS does not enable RoPE scaling for you.")
    if limiting == "dedicated_vram":
        context_advice["warnings"].append(
            "This context size is predicted not to fit: it would page and run far slower.")
    # Always try a hybrid placement when the requested one does not fit.
    placement_rec = None
    if plan.get("feasibility") == "NEEDS_MORE_MEMORY" and req.backend_id != "ninfer":
        try:
            gg = await asyncio.to_thread(read_metadata_shards, art["local_path"])
            vram_free, ram_avail = await live_memory()
            rec = await asyncio.to_thread(recommend_placement, gg, {**cfg, "gpu_layers": cfg.get("gpu_layers", 999)},
                                          gpu_total_mib(), vram_free, ram_avail, req.backend_id)
            placement_rec = {k: rec[k] for k in ("backend", "requested_feasibility", "recommendation",
                                                 "recommendation_reason") if k in rec and rec[k] is not None}
            if rec.get("recommendation"):
                warnings.append("a hybrid placement exists that should fit — see the recommendation below")
        except GgufError:
            placement_rec = None

    # Difference against the saved optimized profile (same model, same environment).
    vs_recommended = None
    prof_row = db.query(
        "SELECT * FROM profiles WHERE artifact_id=? AND recommended=1 AND validation_state='validated' "
        "ORDER BY (objective='balanced') DESC, updated_at DESC LIMIT 1", (art["id"],))
    if prof_row and fp and prof_row[0]["fingerprint"] == fp:
        p = prof_row[0]

        def pct(estimate, measured):
            return round(100.0 * (estimate - measured) / measured, 1) if estimate and measured else None
        vs_recommended = {
            "decode_pct": pct(predictions.get("decode_tps"), p["decode_tps"]),
            "prefill_pct": pct(predictions.get("prefill_tps"), p["prefill_tps"]),
            "ttft_pct": pct((predictions.get("ttft_seconds") or 0) * 1000 or None, p["ttft_ms"]),
            "recommended": {"profile_id": p["id"], "decode_tps": p["decode_tps"], "prefill_tps": p["prefill_tps"],
                            "ttft_ms": p["ttft_ms"], "tested_ctx": p["tested_ctx"], "objective": p["objective"],
                            "backend_id": p["backend_id"]},
            "note": "positive = faster for throughput; for TTFT negative is better",
        }
    vram_free, ram_avail = await live_memory()
    return {
        "can_run": can_run,
        "reason": reason,
        "requires_restart": True,
        # "calibrated" only when at least one throughput number actually came from measurements
        "provenance": "calibrated" if predicted_any else "uncalibrated",
        "backend_id": req.backend_id,
        "predictions": predictions,
        "prediction_provenance": {
            "peak_vram_mib": "MEASURED(telemetry peak for this configuration)" if measured_vram else "ESTIMATED(memory plan)",
            "peak_ram_mib": "MEASURED(telemetry peak for this configuration)" if measured_ram else "ESTIMATED(memory plan)",
        },
        "ranges": ranges,
        "calibration_fingerprint": fingerprint,
        "warnings": warnings,
        "context_advice": context_advice,
        "memory_plan": plan,
        "placement_recommendation": placement_rec,
        "vs_recommended": vs_recommended,
        "hardware": {"vram_total_mib": gpu_total_mib(), "vram_free_mib": vram_free, "ram_available_mib": ram_avail,
                     "provenance": "MEASURED(live, sampled at request time)"},
        # kept for the existing UI: free VRAM at request time
        "hardware_free_vram_mib": vram_free,
    }


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------
def require_runtime_available() -> None:
    if _state.get("updating"):
        raise HTTPException(409, f"Checking updates for {_state['updating']}. Retry after the check.")
    reason = jobs.runtime_blocked_reason()
    if reason:
        raise HTTPException(409, f"a runtime operation is in progress: {reason}")
    if runtime.state in ("starting", "loading", "stopping"):
        raise HTTPException(409, f"the runtime is {runtime.state}; retry in a moment")


def _mark_verified() -> None:
    """The correctness gate passed for the loaded configuration: record it as verified here."""
    runtime.mark_verified()
    adapter, cfg = runtime.adapter, runtime.applied
    if adapter is None or not cfg:
        return
    try:
        if getattr(adapter, "backend_id", None) == "llama.cpp" and cfg.get("model_path"):
            adapter.note_verified_arch(arch_of(read_metadata(cfg["model_path"]).kv))
        elif hasattr(adapter, "note_verified_artifact") and cfg.get("model_path"):
            adapter.note_verified_artifact(cfg["model_path"])
    except Exception:
        log.debug("could not record verification evidence", exc_info=True)


runner.on_correct = _mark_verified


def _bench_peaks(t0: float) -> dict[str, Any]:
    window = telemetry.window(t0, time.time(), names=["gpu_vram_used_mib", "gpu_vram_free_mib", "backend_ram_mib",
                                                      "backend_commit_mib", "ram_available_mib"])
    get = lambda name, key: (window.get(name) or {}).get(key)  # noqa: E731
    return {"peak_vram_mib": get("gpu_vram_used_mib", "peak"), "min_free_vram_mib": get("gpu_vram_free_mib", "min"),
            "peak_ram_mib": get("backend_ram_mib", "peak"), "peak_commit_mib": get("backend_commit_mib", "peak"),
            "min_free_ram_mib": get("ram_available_mib", "min")}


def _prepare_runner(adapter: Any) -> tuple[dict[str, str], bool | None]:
    headers = adapter.auth_headers() if callable(getattr(adapter, "auth_headers", None)) else {}
    saved = (runner.auth_headers, runner.cache_prompt_default)
    runner.auth_headers = headers
    runner.cache_prompt_default = False if getattr(adapter, "backend_id", None) == "llama.cpp" else None
    return saved


def _restore_runner(saved: tuple[dict[str, str], bool | None]) -> None:
    runner.auth_headers, runner.cache_prompt_default = saved


@app.post("/api/benchmarks")
async def start_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
    art = get_runnable_artifact(req.artifact_id)
    adapter = resolve_adapter(req.backend_id)
    require_runtime_available()
    # Reject unknown or out-of-range settings before any model load.
    runtime_config_from(art, {**({"context_tokens": req.context_tokens} if req.context_tokens else {}),
                              **(req.config or {})})
    job_id = uuid.uuid4().hex[:12]
    prog: dict[str, Any] = {"status": "starting"}
    jobs.start(True, job_id, "benchmark", _bench_task(job_id, art, req), progress=prog)
    return {"job_id": job_id, "benchmark_id": job_id, "status": "started"}


@app.post("/api/benchmarks/{job_id}/cancel")
async def benchmark_cancel(job_id: str) -> dict[str, Any]:
    if not jobs.cancel(job_id):
        raise HTTPException(404, "no running job with this id")
    return {"ok": True, "cancelling": True}


async def _bench_task(job_id: str, art: dict[str, Any], req: BenchmarkRequest) -> None:
    prog = jobs.progress[job_id]
    adapter = resolve_adapter(req.backend_id)
    backend_id = adapter.backend_id
    t0 = time.time()
    saved = _prepare_runner(adapter)
    try:
        prog["status"] = "loading"
        prog["backend_id"] = backend_id
        cfg = runtime_config_from(art, {**({"context_tokens": req.context_tokens} if req.context_tokens else {}),
                                        **(req.config or {})})
        predicted = await plan_for(art, _plan_cfg(cfg))
        start = await runtime.start(cfg, artifact_id=art["id"], timeout_s=420, adapter=adapter,
                                    predicted=predicted, owner=job_id)
        if not start.get("ok"):
            prog.update({"status": "error", "error": start.get("problems"), "logs": start.get("logs")})
            db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,quality_ok,error,started_at,finished_at,provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (job_id, art["id"], backend_id, getattr(runtime.adapter.manifest, "build", None),
                     json.dumps(req.config or {}), json.dumps(req.workloads), "n/a", 0,
                     str(start.get("problems"))[:400], now_iso(), now_iso(), "measured"))
            return
        prog["status"] = "running"
        port = runtime.port
        # The engine's key is new for every start: read it only now that it is running.
        runner.auth_headers = (adapter.auth_headers()
                               if callable(getattr(adapter, "auth_headers", None)) else {})
        await sync_backend_pid()

        async def cb(e):
            prog.update({"status": "running", "progress": e})

        load_s = start.get("load_s") or round(time.time() - t0, 2)
        results = await runner.run_suite(port, req.workloads, repeats=req.repeats, progress_cb=cb)
        peaks = _bench_peaks(t0)
        fp = await asyncio.to_thread(evidence_identity, art, adapter) or "unavailable"
        hw_fp = _state.get("hardware_fingerprint")
        agg: dict[str, Any] = {"status": "done"}
        best_new: dict[str, Any] | None = None
        for r in results:
            r["load_to_ready_s"] = load_s
            bid = uuid.uuid4().hex[:12]
            config_json = json.dumps({**({"context_tokens": req.context_tokens} if req.context_tokens else {}),
                                      **(req.config or {})})
            # Compare the primary requested workload across calibration sessions.
            if (r.get("quality_ok") and r.get("decode_tps") and best_new is None
                    and r.get("requested") == req.workloads[0]
                    and all(t.get("prompt_tokens") and t.get("output_tokens")
                            and t["prompt_tokens"] + t["output_tokens"] <= (req.context_tokens or 10**9)
                            for t in r["trials"])):
                best_new = {**r, "id": bid, "backend_id": backend_id,
                            "backend_build": getattr(runtime.adapter.manifest, "build", None),
                            "config_json": config_json}
            db.exec("""INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,
                       prefill_tps,decode_tps,ttft_ms,e2e_tps,prompt_tokens,output_tokens,peak_vram_mib,peak_ram_mib,
                       repeats,p10_decode,p90_decode,p10_prefill,p90_prefill,quality_ok,started_at,finished_at,provenance,
                       hardware_fingerprint,source,load_s)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (bid, art["id"], backend_id, getattr(runtime.adapter.manifest, "build", None),
                     config_json, json.dumps(r), fp,
                     r.get("prefill_tps"), r.get("decode_tps"), r.get("ttft_ms"), r.get("e2e_tps"),
                     r.get("prompt_tokens"), r.get("output_tokens"), peaks["peak_vram_mib"], peaks["peak_ram_mib"],
                     r.get("repeats_ok"), r.get("p10_decode"), r.get("p90_decode"),
                     r.get("p10_prefill"), r.get("p90_prefill"),
                     1 if r.get("quality_ok") else 0, now_iso(), now_iso(),
                     r.get("provenance") or "client-boundaries", hw_fp, "benchmark", load_s))
        agg["results"] = results
        agg.update(peaks)
        agg["measured_placement"] = runtime.measured
        # --- recommendation auto-update (never deletes the old winner) ---
        cand = best_new
        if cand and fp != "unavailable" and cand["repeats_ok"] >= 2:
            cur = db.query("SELECT * FROM profiles WHERE artifact_id=? AND fingerprint=? AND tested_ctx=? AND objective='speed' AND recommended=1 ORDER BY updated_at DESC LIMIT 1",
                           (art["id"], fp, req.context_tokens))
            better = not cur
            if cur:
                previous = db.query("SELECT workload_json FROM benchmarks WHERE id=?", (cur[0]["benchmark_id"],))
                if previous:
                    old = json.loads(previous[0]["workload_json"])
                    better = (matched_trials(old, cand) and old.get("p90_decode") is not None
                              and cand["p10_decode"] > old["p90_decode"]
                              and cand["decode_tps"] > 1.1 * cur[0]["decode_tps"])
            if better:
                pid, now = uuid.uuid4().hex[:12], now_iso()
                db.recommend(dict(id=pid, name=f"calibration-{now}", artifact_id=art["id"],
                    backend_id=backend_id, backend_build=adapter.manifest.build,
                    config_json=cand["config_json"], fingerprint=fp, objective="speed",
                    created_at=now, updated_at=now, validation_state="validated", benchmark_id=cand["id"],
                    recommended=1, decode_tps=cand["decode_tps"], prefill_tps=cand["prefill_tps"],
                    ttft_ms=cand["ttft_ms"], tested_ctx=req.context_tokens, peak_vram_mib=peaks["peak_vram_mib"],
                    quant=art.get("quant"), artifact_sha256=art.get("sha256"), workload=json.dumps(cand["requested"]),
                    hardware_fingerprint=hw_fp, conclusion="calibration-auto-update"), None)
                agg["new_recommendation"] = {"profile_id": pid, "decode_tps": cand["decode_tps"]}
        prog.update(agg)
    except asyncio.CancelledError:
        prog.update({"status": "canceled", "error": "benchmark canceled"})
        raise
    except Exception as e:
        log.exception("benchmark failed")
        prog.update({"status": "error", "error": str(e)[:400]})
    finally:
        _restore_runner(saved)
        await runtime.stop()


@app.get("/api/benchmarks")
async def list_benchmarks(artifact_id: str | None = None) -> list[dict[str, Any]]:
    if artifact_id:
        return db.query("SELECT * FROM benchmarks WHERE artifact_id=? ORDER BY started_at DESC", (artifact_id,))
    return db.query("SELECT * FROM benchmarks ORDER BY started_at DESC LIMIT 200")


# --------------------------------------------------------------------------
# Backend competition (Phase C)
# --------------------------------------------------------------------------
class CompetitionRequest(BaseModel):
    artifact_id: str                                  # default artifact (primary backend)
    artifacts_by_backend: dict[str, str] = Field(default_factory=dict)  # backend_id -> artifact_id
    backends: list[str] = Field(default_factory=lambda: ["llama.cpp"])
    contexts: list[int] = Field(default_factory=lambda: [4096, 8192])
    workloads: list[dict[str, int]] = Field(default_factory=lambda: [
        {"prompt_tokens": 256, "output_tokens": 64},
        {"prompt_tokens": 1024, "output_tokens": 128},
    ])
    repeats: int = 2
    per_backend_config: dict[str, dict[str, Any]] = Field(default_factory=dict)


@app.post("/api/competition")
async def start_competition(req: CompetitionRequest) -> dict[str, Any]:
    art = get_runnable_artifact(req.artifact_id)
    require_runtime_available()
    adapters, adapter_errors = {}, {}
    for b in req.backends:
        try:
            adapters[b] = resolve_adapter(b)
        except HTTPException as e:
            adapters[b] = None
            adapter_errors[b] = str(e.detail)[:200]
    arts_by_backend = {b: get_runnable_artifact(aid) for b, aid in req.artifacts_by_backend.items()
                       if b in req.backends}
    vram_free, ram_avail = await live_memory()
    comp = CompetitionRunner(adapters, runtime, runner, db, telemetry, _state["hardware"], vram_free, ram_avail)
    job_id = uuid.uuid4().hex[:12]
    prog: dict[str, Any] = {"status": "running", "kind": "competition"}

    async def run() -> None:
        saved = _prepare_runner(next((a for a in adapters.values() if a is not None), None))
        try:
            def on_event(e: dict) -> None:
                prog.setdefault("events", []).append(e)
                prog["last_event"] = e
            result = await comp.run(art, req.backends, req.contexts, req.workloads,
                                    req.repeats, req.per_backend_config,
                                    progress_cb=on_event,
                                    artifacts_by_backend=arts_by_backend)
            for bid, err in adapter_errors.items():
                result["rows"].append({"backend_id": bid, "error": f"adapter unavailable: {err}"})
            result["hardware_fingerprint"] = _state.get("hardware_fingerprint")
            db.set_json(f"competition:{job_id}", result)
            prog.update({"status": "done", "result": result})
        except asyncio.CancelledError:
            prog.update({"status": "canceled", "error": "competition canceled"})
            raise
        except Exception as e:
            log.exception("competition failed")
            prog.update({"status": "error", "error": str(e)[:400]})
        finally:
            _restore_runner(saved)

    jobs.start(True, job_id, "competition", run(), cancel=lambda: setattr(comp, "cancel", True), progress=prog)
    return {"job_id": job_id, "competition_id": job_id, "status": "started"}


@app.get("/api/competition/{job_id}")
async def competition_status(job_id: str) -> dict[str, Any]:
    prog = jobs.progress.get(job_id)
    if not prog or prog.get("kind") != "competition":
        raise HTTPException(404, "unknown competition id")
    return {"job_id": job_id, "running": job_id in jobs.running_exclusive(), **prog}


@app.post("/api/competition/{job_id}/cancel")
async def competition_cancel(job_id: str) -> dict[str, Any]:
    if jobs.progress.get(job_id, {}).get("kind") != "competition":
        raise HTTPException(404, "unknown competition id")
    if not jobs.cancel(job_id):
        raise HTTPException(404, "competition is not running")
    return {"ok": True, "cancelling": True}


@app.get("/api/benchmarks/{job_id}")
async def benchmark_status(job_id: str) -> dict[str, Any]:
    prog = jobs.progress.get(job_id)
    if prog:
        return {"job": job_id, "running": job_id in jobs.running_exclusive(), **prog}
    rows = db.query("SELECT * FROM benchmarks WHERE id=?", (job_id,))
    if rows:
        return {"job": job_id, "status": "done", "row": rows[0]}
    raise HTTPException(404, "unknown benchmark id")


# --------------------------------------------------------------------------
# Optimizer — the one-click Auto Optimize pipeline
# --------------------------------------------------------------------------
def _classify_run(result: dict[str, Any]) -> str:
    """The final status of an optimization run, from the result itself.

    COMPLETED_WITH_WINNER   a verified configuration was selected and saved
    COMPLETED_BASELINE_RETAINED  the run completed; the existing settings remained the best
    COMPLETED_NO_VALID_CANDIDATE  the run completed diagnostically; nothing qualified
    CANCELLED               stopped by the user
    FAILED                  the run itself broke (the exception is recorded with it)
    INTERRUPTED             the application closed/restarted mid-run (marked at startup)
    """
    # A cross-engine run reports the winning engine's internal conclusion (which may say
    # its own baseline was kept); when a NEW profile was actually saved, the run produced
    # a winner and the record must say so.
    if result.get("ok") and result.get("winner") and result.get("profile_id") \
            and not result.get("reused"):
        return "COMPLETED_WITH_WINNER"
    from ..control.db import classify_opt_run
    return classify_opt_run(result)


@app.post("/api/optimize")
async def start_optimize(req: OptimizeRequest) -> dict[str, Any]:
    art = get_runnable_artifact(req.artifact_id)
    # Phase 21 — the engines that can run this artifact, best measured evidence first.
    # Every engine is measured through the same tuner pipeline; the winner is decided on
    # verified numbers, never on which engine has a dedicated build.
    engine_entries = await optimization_engines(art, req.engine)
    available = [e for e in engine_entries if e.get("available")]
    if not available:
        reasons = "; ".join(f"{e['backend_id']}: {e['reason']}" for e in engine_entries) or "no engine installed"
        raise HTTPException(409, f"no installed engine can run this artifact ({reasons})")
    multi = req.engine == "auto" and len(available) > 1
    require_runtime_available()
    # One durable record per run, written before anything starts: a crash or a closed app
    # then leaves behind what was requested and what had been measured so far.
    running = db.query("SELECT id FROM opt_runs WHERE status IN ('RUNNING','CANCELLING') LIMIT 1")
    if running:
        raise HTTPException(409, f"another optimization is already running ('{running[0]['id']}'). "
                                 "Cancel it first — the inference runtime cannot serve two searches at once.")
    job_id = uuid.uuid4().hex[:12]
    backend_label = " + ".join(e["backend_id"] for e in available) if multi else available[0]["backend_id"]
    trials_seen: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []   # merged progress across engines (live status feed)
    active: dict[str, Any] = {}      # the engine currently being measured (cancel target)
    # The durable record exists before anything runs: a crash or a closed app then leaves
    # behind what was requested and what had been measured so far.
    db.opt_run_start({
        "id": job_id, "artifact_id": art["id"], "model_label": art.get("file_name"),
        "model_path": art.get("local_path"), "model_sha256": art.get("sha256"), "quant": art.get("quant"),
        "arch": art.get("arch"), "is_moe": 1 if art.get("is_moe") else 0,
        "backend_id": backend_label,
        "backend_build": getattr(getattr(available[0]["adapter"], "manifest", None), "build", None),
        "hardware_fingerprint": _state.get("hardware_fingerprint"),
        "objective": req.objective, "requested_context": req.context_tokens,
        "workload_json": json.dumps(workload_of(req.workload)),
        "status": "RUNNING", "started_at": now_iso(),
    })

    async def progress_for(engine_id: str):
        async def cb(e: dict[str, Any]) -> None:
            """Persist each measurement as it happens, tagged with the engine measured."""
            e = {**e, "engine": engine_id}
            events.append(e)
            if e.get("stage") in ("trial_done", "refine_done", "verify_reference_done", "verify_challenger_done", "verify_context_done"):
                trials_seen.append({k: e.get(k) for k in ("stage", "engine", "config", "context_tokens", "decode_tps",
                                                          "prefill_tps", "ttft_ms", "score", "error") if k in e})
                db.opt_run_update(job_id, trials_json=json.dumps(trials_seen[-400:], default=str))
        return cb

    def finish(result: dict[str, Any]) -> None:
        w = result.get("winner") or {}
        db.opt_run_update(job_id, status=_classify_run(result),
                          winner_profile_id=result.get("profile_id"),
                          decode_tps=w.get("decode_tps"), prefill_tps=w.get("prefill_tps"),
                          ttft_ms=w.get("ttft_ms"), effective_context=result.get("context_tokens"),
                          tested_ctx=w.get("minimum_tested_fill"), error=result.get("detail") or result.get("reason"),
                          trials_json=json.dumps(trials_seen[-400:], default=str),
                          result_json=json.dumps(result, default=str),
                          finished_at=now_iso())

    def incumbent_profile(entry: dict[str, Any], fp: str | None) -> dict[str, Any] | None:
        rows = db.query(
            "SELECT p.* FROM profiles p LEFT JOIN opt_runs j ON j.id=p.id "
            "WHERE p.artifact_id=? AND p.fingerprint=? AND p.backend_id=? AND p.objective=? AND p.recommended=1 "
            "AND (CASE WHEN p.objective='max_context' THEN COALESCE(j.requested_context,p.tested_ctx) "
            "ELSE p.tested_ctx END)=? ORDER BY p.updated_at DESC",
            (art["id"], fp, entry["backend_id"], req.objective, req.context_tokens))
        return next((p for p in rows if req.objective != "server" or
                     json.loads(p["config_json"]).get("parallel_slots") == req.concurrency), None)

    all_tuners: list[Any] = []
    tuners_by_engine: dict[str, Any] = {}

    def new_tuner(entry: dict[str, Any]) -> Any:
        backend_id, adapter = entry["backend_id"], entry["adapter"]
        tuner = AutoTuner(runner, runtime, adapter, db, art["local_path"], art["id"], bool(art.get("is_moe")))
        tuner.engine_tag = backend_id
        all_tuners.append(tuner)
        tuner.owner = job_id
        tuner.job_id = job_id
        if backend_id == "llama.cpp":
            # Stage A -> Stage B: start the search from what was predicted before the download.
            predicted = db.get_json("preflight_start:" + art["id"])
            tuner.seed = predicted.get("config") if (predicted and predicted.get("config")
                                                     and predicted.get("hardware_fingerprint") == _state.get("hardware_fingerprint")) else None
        active["tuner"] = tuner
        tuners_by_engine[backend_id] = tuner
        return tuner

    # The first engine's tuner exists before the job starts: the cancel target and the
    # durable record are real the moment the endpoint returns.
    new_tuner(available[0])

    async def measure_engine(entry: dict[str, Any], band: list[int], ttl_hours: float,
                             hw_fp: str | None, *, allow_reuse: bool) -> dict[str, Any]:
        """One engine through the full pipeline: identity, incumbent, search, verification."""
        backend_id, adapter = entry["backend_id"], entry["adapter"]
        tuner = tuners_by_engine.get(backend_id) or new_tuner(entry)
        fp = await asyncio.to_thread(evidence_identity, art, adapter)
        tuner.fingerprint = fp
        tuner.current_identity = lambda a=adapter: evidence_identity(art, a)
        if tuner.cancel:
            raise asyncio.CancelledError
        profile = incumbent_profile(entry, fp)
        incumbent = None
        if profile:
            incumbent = json.loads(profile["config_json"])
            incumbent.pop("context_tokens", None)
            saved = db.get_json("opt-evidence:" + profile["id"])
            # A fresh multi-engine comparison measures every engine NOW on the same
            # workload — a saved verdict from an earlier session is not comparable.
            if saved and not req.refresh and not req.deep_search and allow_reuse:
                reusable, why = evidence_reusable(saved, band, ttl_hours)
                if reusable:
                    return {**saved["result"], "engine": backend_id, "reused": True,
                            "reuse_reason": why, "profile_id": profile["id"]}
        # Earlier measurements under the same identity steer the search order.
        tuner.prior = db.query(
            "SELECT config_json, decode_tps, ttft_ms, prefill_tps FROM benchmarks WHERE artifact_id=? AND backend_id=? "
            "AND fingerprint=? AND error IS NULL AND quality_ok=1", (art["id"], backend_id, fp))
        note = {"llama.cpp": "native GGUF", "strata": "GGUF via the Strata launcher's own placement",
                "ninfer": "native .ninfer artifact"}.get(backend_id, "native artifact for this backend")
        result = await tuner.run(req.objective, context_tokens=req.context_tokens, incumbent=incumbent,
                                 concurrency=req.concurrency, workload=req.workload,
                                 prepare_note=note, focused=multi and not req.deep_search,
                                 progress_cb=await progress_for(backend_id))
        if result.get("ok") and (not fp or await asyncio.to_thread(evidence_identity, art, adapter) != fp):
            result.update(ok=False, reason="execution identity unavailable or changed during verification")
            result.pop("winner", None)
        if tuner.cancel:
            raise asyncio.CancelledError
        return {"engine": backend_id, "version": entry.get("version"),
                "incumbent_profile_id": profile["id"] if profile else None,
                "incumbent_config": incumbent, "fingerprint": fp, **result}

    def _objective_score(entry: dict[str, Any]) -> float | None:
        w = entry.get("winner") or {}
        if req.objective == "max_context":
            return w.get("minimum_tested_fill")
        return score(w, req.objective)

    def _preference_score(entry: dict[str, Any]) -> float | None:
        w = entry.get("winner") or {}
        if req.preference == "fastest_first_response":
            ttft, load = w.get("ttft_ms"), w.get("load_s")
            if ttft is not None and load is not None:
                return -(ttft + 1000 * load)
        if req.preference == "memory_efficient" and w.get("peak_vram_mib") is not None:
            return -w["peak_vram_mib"]
        return None

    def cross_engine_verdict(engine_results: list[dict[str, Any]]) -> dict[str, Any]:
        """The verified winner across engines: same workload, same gates, measured now."""
        comparison = [{"engine": r.get("engine"), "ok": r.get("ok"), "conclusion": r.get("conclusion"),
                       "reason": r.get("reason") or r.get("reuse_reason"),
                       "decode_tps": (r.get("winner") or {}).get("decode_tps"),
                       "prefill_tps": (r.get("winner") or {}).get("prefill_tps"),
                       "ttft_ms": (r.get("winner") or {}).get("ttft_ms"),
                       "load_s": (r.get("winner") or {}).get("load_s"),
                       "peak_vram_mib": (r.get("winner") or {}).get("peak_vram_mib"),
                       "reused": bool(r.get("reused"))} for r in engine_results]
        # Compare like units. Missing timing or VRAM must never outrank a
        # measurement just because a positive TPS beats a negative latency.
        eligible = [r for r in engine_results if r.get("ok") and _objective_score(r)]
        preferred = [(_preference_score(r), r) for r in eligible]
        use_preference = all(value is not None for value, _ in preferred)
        scored = preferred if use_preference else [(_objective_score(r), r) for r in eligible]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if not scored:
            return {"ok": False, "engine_results": engine_results, "comparison": comparison,
                    "reason": "no engine produced a verified winner", "objective": req.objective,
                    "context_tokens": req.context_tokens,
                    "detail": "; ".join(f"{r.get('engine')}: {r.get('reason') or r.get('detail') or 'no eligible trial'}"
                                        for r in engine_results)}
        s, best = scored[0]
        margin = None
        if len(scored) > 1 and req.preference == "fastest_inference" and scored[1][0]:
            margin = round(s / scored[1][0], 3)
        return {**best, "engine": best["engine"], "engines": engine_results,
                "comparison": comparison, "cross_engine": True,
                "preference": req.preference,
                "preference_fallback": req.preference != "fastest_inference" and not use_preference,
                "cross_engine_margin": margin}

    async def optimize() -> dict[str, Any]:
        band = await asyncio.to_thread(resource_band)
        hw_fp = _state.get("hardware_fingerprint")
        ttl_hours = float(db.setting("evidence_ttl_hours", DEFAULT_EVIDENCE_TTL_HOURS) or DEFAULT_EVIDENCE_TTL_HOURS)
        engine_results: list[dict[str, Any]] = []
        incumbent_profiles: dict[str, Any] = {}
        for entry in available:
            row = await measure_engine(entry, band, ttl_hours, hw_fp, allow_reuse=not multi)
            if row.get("incumbent_profile_id"):
                rows_p = db.query("SELECT * FROM profiles WHERE id=?", (row["incumbent_profile_id"],))
                incumbent_profiles[row["engine"]] = rows_p[0] if rows_p else None
            engine_results.append(row)
        if multi:
            result = cross_engine_verdict(engine_results)
        else:
            result = engine_results[0]
        # Fresh evidence (single engine): the saved verdict stands, nothing re-measured.
        if result.get("reused") and not multi:
            finish(result)
            return result
        # Step 8 — persist the outcome with everything a later comparison needs.
        if result.get("ok"):
            w, now = result["winner"], now_iso()
            winner_engine = result.get("engine") or available[0]["backend_id"]
            win_entry = next(e for e in available if e["backend_id"] == winner_engine)
            win_adapter = win_entry["adapter"]
            win_profile = incumbent_profiles.get(winner_engine)
            if win_profile is not None and result.get("conclusion") == "baseline-retained-no-significant-win":
                result["profile_id"] = win_profile["id"]
                with db.transaction():
                    db.set_json("opt-evidence:" + win_profile["id"],
                                {"band": band, "ts": time.time(), "result": result,
                                 "hardware_fingerprint": hw_fp})
                    if multi:
                        db.exec("UPDATE profiles SET recommended=0 WHERE artifact_id=? AND objective=? "
                                "AND tested_ctx=? AND id!=?",
                                (art["id"], req.objective, result["context_tokens"], win_profile["id"]))
                    finish(result)
                return result
            fp = result.get("fingerprint")
            pid = job_id
            result["profile_id"] = pid
            bid = uuid.uuid4().hex[:12]
            bench = dict(id=bid, artifact_id=art["id"], backend_id=winner_engine,
                         backend_build=getattr(win_adapter.manifest, "build", None),
                         config_json=json.dumps({**w["config"], "context_tokens": result["context_tokens"]}),
                         workload_json=json.dumps(w), fingerprint=fp, decode_tps=w["decode_tps"],
                         prefill_tps=w["prefill_tps"], ttft_ms=w["ttft_ms"], prompt_tokens=w["prompt_tokens"],
                         output_tokens=w["output_tokens"], repeats=w["repeats_ok"], quality_ok=1,
                         # Spread across the verification repeats: lets the predictor show a range.
                         p10_decode=w.get("p10_decode"), p90_decode=w.get("p90_decode"),
                         p10_prefill=w.get("p10_prefill"), p90_prefill=w.get("p90_prefill"),
                         peak_vram_mib=w.get("peak_vram_mib"), peak_ram_mib=w.get("peak_ram_mib"),
                         load_s=w.get("load_s"), hardware_fingerprint=hw_fp, source="optimizer",
                         finished_at=now, provenance="verified-workload")
            evidence = {k: result.get(k) for k in ("coverage", "skipped", "reference_source", "elapsed_s",
                                                   "screen_workload", "workload", "engine", "comparison",
                                                   "cross_engine", "cross_engine_margin", "preference")}
            evidence["backend_version"] = getattr(win_adapter.manifest, "executable_version", None)
            evidence["backend_build"] = getattr(win_adapter.manifest, "build", None)
            evidence["backend_executable_sha256"] = getattr(win_adapter.manifest, "executable_sha256", None)
            with db.transaction():
                db.set_json("opt-evidence:" + pid, {"band": band, "ts": time.time(), "result": result,
                                                    "hardware_fingerprint": hw_fp})
                bench["job_id"] = job_id
                db.recommend(dict(id=pid, name=f"opt-{req.objective}-{now}", artifact_id=art["id"],
                    backend_id=winner_engine, backend_build=getattr(win_adapter.manifest, "build", None),
                    config_json=json.dumps(w["config"]),
                    fingerprint=fp, benchmark_id=bid, objective=req.objective, created_at=now, updated_at=now,
                    validation_state="validated", recommended=1, decode_tps=w["decode_tps"], prefill_tps=w["prefill_tps"],
                    ttft_ms=w["ttft_ms"], tested_ctx=result["context_tokens"], peak_vram_mib=w.get("peak_vram_mib"),
                    quant=art.get("quant"), artifact_sha256=art.get("sha256"), workload=json.dumps(w["requested"]),
                    hardware_fingerprint=hw_fp, conclusion=result.get("conclusion"),
                    uncertainty=json.dumps(result.get("uncertainty")), evidence=json.dumps(evidence)), bench)
                if multi:
                    # Exactly one Best per model+objective+context: the losing engines'
                    # profiles are kept (their rows and their Restore-settings buttons
                    # survive), they are just no longer the recommendation.
                    db.exec("UPDATE profiles SET recommended=0 WHERE artifact_id=? AND objective=? "
                            "AND tested_ctx=? AND id!=?",
                            (art["id"], req.objective, result["context_tokens"], pid))
                finish(result)
        else:
            finish(result)
        return result

    async def optimize_recorded() -> dict[str, Any]:
        """The same search, with the durable record finished whatever happens."""
        try:
            return await optimize()
        except asyncio.CancelledError:
            result = {"ok": False, "reason": "canceled", "objective": req.objective,
                      "backend_id": backend_label, "results": trials_seen}
            finish(result)
            return result
        except Exception as e:
            # Everything measured so far is already in the benchmarks table and the record's
            # trials list; the record says the run itself failed, and why.
            db.opt_run_update(job_id, status="FAILED", error=f"{type(e).__name__}: {e}"[:400],
                              trials_json=json.dumps(trials_seen[-400:], default=str),
                              result_json=json.dumps({"ok": False, "reason": "failed", "error": str(e)[:300]},
                                                     default=str),
                              finished_at=now_iso())
            raise

    def cancel() -> None:
        db.opt_run_update(job_id, status="CANCELLING")
        t = active.get("tuner")
        if t is not None:
            t.request_cancel()

    task = jobs.start(True, job_id, "optimizer", optimize_recorded(), cancel=cancel)
    _state["optimize_jobs"][job_id] = {"task": task, "tuner": tuners_by_engine[available[0]["backend_id"]],
                                       "active_tuner": active, "tuners": all_tuners, "events": events}
    return {"job_id": job_id, "optimize_id": job_id, "status": "started",
            "backend_id": backend_label, "engines": [e["backend_id"] for e in available],
            "cross_engine": multi}


@app.get("/api/optimize/history")
async def optimize_history(artifact_id: str | None = None, limit: int = 30) -> dict[str, Any]:
    """Past optimization runs, newest first — including failed and interrupted ones.

    Every run keeps its own record: model, status, measured speeds, the winner's profile,
    and the trials it completed (with why the others were rejected).
    """
    limit = max(1, min(int(limit), 100))
    rows = await asyncio.to_thread(db.opt_runs_list, artifact_id, limit)
    runs = []
    for r in rows:
        try:
            trials = json.loads(r.get("trials_json") or "[]")
        except ValueError:
            trials = []
        summary = {}
        if r.get("result_json"):
            try:
                full = json.loads(r["result_json"])
                summary = {"conclusion": full.get("conclusion"), "reason": full.get("reason"),
                           "ok": full.get("ok"), "reused": bool(full.get("reused")),
                           "minimum_tested_fill": (full.get("winner") or full).get("minimum_tested_fill"),
                           "skipped": (full.get("skipped") or [])[:12],
                           "results_count": len(full.get("results") or [])}
            except ValueError:
                pass
        summary["recorded_requests"] = db.query("SELECT count(*) AS n FROM optimizer_repeats WHERE job_id=?",
                                                (r["id"],))[0]["n"]
        runs.append({k: r.get(k) for k in ("id", "artifact_id", "model_label", "model_path", "quant", "arch",
                                           "backend_id", "backend_build", "objective", "requested_context",
                                           "effective_context", "status", "winner_profile_id", "decode_tps",
                                           "prefill_tps", "ttft_ms", "tested_ctx", "error",
                                           "started_at", "finished_at")} | {"trials": trials[-40:], **summary})
    return {"runs": runs, "count": len(runs)}


@app.get("/api/optimize/{job_id}/repeats")
async def optimize_repeats(job_id: str, offset: int = 0, limit: int = 100):
    if not db.opt_run_get(job_id):
        raise HTTPException(404, "unknown optimize job")
    rows = db.query("SELECT measurement, repeat_no, client, evidence FROM optimizer_repeats "
                    "WHERE job_id=? ORDER BY rowid LIMIT ? OFFSET ?", (job_id, max(1, min(limit, 500)), max(0, offset)))
    return {"job_id": job_id, "repeats": [{**row, "evidence": json.loads(row["evidence"])} for row in rows]}


@app.get("/api/optimize/{job_id}")
async def optimize_status(job_id: str) -> dict[str, Any]:
    """Live status of a running job, or the durable record of a finished one.

    The record survives an application restart: this is how a result comes back after
    closing and reopening NIS.
    """
    record = await asyncio.to_thread(db.opt_run_get, job_id)
    j = _state["optimize_jobs"].get(job_id)
    if not j:
        saved = db.get_json("opt-run:" + job_id)
        result = (json.loads(record["result_json"]) if record and record.get("result_json") else None) or saved
        if record or saved:
            if result and "ok" not in result and (record or {}).get("status") == "COMPLETED_WITH_WINNER":
                result = {**result, "ok": True, "winner": result}
            if not result and record:
                result = {"ok": False, "reason": record["status"].lower(), "detail": record.get("error"),
                          "results": json.loads(record.get("trials_json") or "[]")}
            return {"job_id": job_id, "done": True, "result": result,
                    "status": (record or {}).get("status") or _classify_run(saved or {}),
                    "profile_id": (record or {}).get("winner_profile_id") or (saved or {}).get("profile_id"),
                    "model_label": (record or {}).get("model_label"), "objective": (record or {}).get("objective"),
                    "error": (record or {}).get("error")}
        raise HTTPException(404, "unknown optimize job")
    done = j["task"].done()
    tuners = j.get("tuners")
    if tuners:                             # Phase 21: one tuner per engine, run in order
        feed = [e for t in tuners for e in t.events]
    else:                                  # jobs started before Phase 21 keep one tuner
        feed = j["tuner"].events
    out: dict[str, Any] = {"job_id": job_id, "done": done, "events": feed[-60:],
                           "status": (record or {}).get("status") or ("RUNNING" if not done else None),
                           "model_label": (record or {}).get("model_label")}
    if done:
        try:
            result = j["task"].result()
            out.update(result=result,
                       status=(record or {}).get("status") or _classify_run(result) if isinstance(result, dict) else None,
                       profile_id=result.get("profile_id") if isinstance(result, dict) else None)
        except asyncio.CancelledError:
            out.update(result={"ok": False, "reason": "canceled"}, status="CANCELLED", error="canceled")
        except Exception as e:
            out["error"] = str(e)[:400]
            out["result"] = {"ok": False, "reason": "failed", "error": str(e)[:300]}
            out["status"] = (record or {}).get("status") or "FAILED"
    return out


@app.post("/api/optimize/{job_id}/cancel")
async def optimize_cancel(job_id: str) -> dict[str, Any]:
    j = _state["optimize_jobs"].get(job_id)
    if not j:
        raise HTTPException(404, "unknown optimize job")
    if j["task"].done():
        return {"ok": False, "cancelling": False, "note": "already finished"}
    jobs.cancel(job_id)
    return {"ok": True, "cancelling": True}


class MoeTuneRequest(BaseModel):
    artifact_id: str
    max_mib: int = 2048
    context_tokens: int = 4096


@app.post("/api/optimize/moe-tune")
async def moe_tune(req: MoeTuneRequest) -> dict[str, Any]:
    """Run the OFFICIAL llama.cpp moe-cache-tune.py (pinned commit e300919cc)
    against this artifact. Six server launches, bounded by --max-mib. Only for
    MoE models on the llama.cpp backend."""
    require_runtime_available()
    art = get_runnable_artifact(req.artifact_id)
    if not art.get("is_moe"):
        raise HTTPException(400, "moe-cache-tune applies to MoE artifacts only")
    script = ROOT / "vendor" / "llama.cpp" / "moe-cache-tune.py"
    if not script.is_file():
        raise HTTPException(501, f"official tuner script is not available in this installation: {script}")
    if paths.is_frozen():
        raise HTTPException(501, "the official tuner needs a Python interpreter and is not bundled with the "
                                 "desktop build; use Auto Optimize, which covers the same settings")
    server_argv = [BACKEND_EXE, "-m", art["local_path"], "-ngl", "999", "--cpu-moe", "-c", str(req.context_tokens),
                   "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", "0"]
    job_id = f"moetune-{uuid.uuid4().hex[:10]}"
    prog: dict[str, Any] = {"status": "running", "note": "official ggml-org tuner: 2 cache sizes x 3 cpu shares"}
    proc_holder: dict[str, Any] = {}

    def stop() -> None:
        proc = proc_holder.get("proc")
        if proc is not None and proc.poll() is None:
            proc.terminate()   # NIS-owned child only

    async def run() -> None:
        try:
            def execute() -> dict[str, Any]:
                proc = subprocess.Popen([sys.executable, str(script), "--max-mib", str(req.max_mib), "--", *server_argv],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT),
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                proc_holder["proc"] = proc
                out, _ = proc.communicate(timeout=5400)
                return {"rc": proc.returncode, "out": out}
            r = await asyncio.to_thread(execute)
            prog.update({"status": "done" if r["rc"] == 0 else "error", "rc": r["rc"], "output_tail": r["out"][-4000:]})
            db.set_json(f"moe_tune_{art['id']}", {"ts": now_iso(), "result": r["out"][-1500:]})
        except asyncio.CancelledError:
            stop()
            prog.update({"status": "canceled", "error": "tuner canceled"})
            raise
        except subprocess.TimeoutExpired:
            stop()
            prog.update({"status": "error", "error": "official tuner timed out"})
        except Exception as e:
            prog.update({"status": "error", "error": str(e)[:300]})

    jobs.start(True, job_id, "moe-tune", run(), cancel=stop, progress=prog)
    return {"job_id": job_id, "status": "started", "server_argv": server_argv,
            "note": "uses the official tuner verbatim; ~6 model loads"}


@app.post("/api/profiles/{profile_id}/apply")
async def apply_profile(profile_id: str) -> dict[str, Any]:
    rows = db.query("SELECT * FROM profiles WHERE id=?", (profile_id,))
    if not rows:
        raise HTTPException(404, "unknown profile")
    p = rows[0]
    cfgj = json.loads(p["config_json"])
    art_id = p["artifact_id"]
    art = get_runnable_artifact(art_id)
    require_runtime_available()
    adapter = resolve_adapter(p["backend_id"] or "llama.cpp")
    if str(p["fingerprint"]).startswith("research-v1-") and evidence_identity(art, adapter) != p["fingerprint"]:
        raise HTTPException(409, "model or execution environment changed. Recalibrate this profile.")
    settings = {k: v for k, v in cfgj.items() if k != "context_tokens"}
    settings["context_tokens"] = cfgj.get("context_tokens", p.get("tested_ctx") or 4096)
    cfg = runtime_config_from(art, settings)
    if db.setting("model_residency", "until_stopped") == "unload_after_idle":
        cfg.residency_unload_s = int(float(db.setting("model_idle_unload_minutes", 10) or 10) * 60)
    predicted = await plan_for(art, _plan_cfg(cfg))
    res = await runtime.start(cfg, artifact_id=art_id, adapter=adapter, predicted=predicted)
    return {"applied": profile_id, "profile": {"objective": p.get("objective"), "tested_ctx": p.get("tested_ctx"),
                                               "conclusion": p.get("conclusion")}, **res}


@app.get("/api/profiles")
async def list_profiles() -> list[dict[str, Any]]:
    return db.query("SELECT * FROM profiles ORDER BY updated_at DESC")


@app.delete("/api/profiles/{profile_id}")
async def delete_profile(profile_id: str) -> dict[str, Any]:
    """Forget a profile the user no longer wants. A recommended profile is demoted, not lost silently."""
    rows = db.query("SELECT * FROM profiles WHERE id=?", (profile_id,))
    if not rows:
        raise HTTPException(404, "unknown profile")
    if runtime.artifact_id == rows[0]["artifact_id"] and rows[0]["recommended"] and runtime.state == "ready":
        raise HTTPException(409, "this profile's configuration is running; stop the model first")
    db.exec("DELETE FROM profiles WHERE id=?", (profile_id,))
    db.exec("DELETE FROM kv WHERE key IN (?, ?)", (f"opt-evidence:{profile_id}", f"opt-run:{profile_id}"))
    return {"deleted": profile_id}


# --------------------------------------------------------------------------
# Telemetry + inference events
# --------------------------------------------------------------------------
@app.get("/api/telemetry/current")
async def telemetry_current() -> dict[str, Any]:
    return telemetry.snapshot()


@app.get("/api/inference/current")
async def inference_current() -> dict[str, Any]:
    snap = inference.snapshot()
    snap["runtime_state"] = runtime.state
    snap["blocked_by"] = jobs.runtime_blocked_reason()
    return snap


@app.get("/api/telemetry/history")
async def telemetry_history(signal: str, points: int = 600) -> dict[str, Any]:
    h = telemetry.history(signal, points)
    if h is None:
        raise HTTPException(404, f"unknown signal {signal}")
    return h


@app.websocket("/api/events")
async def events_ws(ws: WebSocket) -> None:
    await ws.accept()
    q = telemetry.subscribe()
    try:
        await ws.send_json({"type": "hello", "note": "typed telemetry frames; null = unavailable"})
        while True:
            try:
                payload = await asyncio.wait_for(q.get(), timeout=15)
                payload["inference"] = {"active_requests": inference.active}
                await ws.send_json(payload)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping", "timestamp": time.time()})
    except WebSocketDisconnect:
        pass
    finally:
        telemetry.unsubscribe(q)


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
@app.get("/api/diagnostics/export")
async def diagnostics_export() -> dict[str, Any]:
    await runtime_poll()
    hw = _state["hardware"] or {}
    active = runtime.adapter
    backend_rows = await backends()
    diag = {
        "generated_at": now_iso(),
        "app": f"nis-control {app.version}",
        "data_dir": str(DATA_DIR),
        "backend_active": {
            "id": getattr(active, "backend_id", None),
            "version": active.manifest.executable_version if active else None,
            "build": active.manifest.build if active else None,
            "sha256": active.manifest.executable_sha256 if active else None,
        },
        "backends": [{k: b.get(k) for k in ("backend_id", "status", "present", "managed", "version", "sha256",
                                              "architectures_verified_here", "build_prerequisites", "release")}
                     for b in backend_rows],
        "hardware": {k: hw.get(k) for k in ("os_name", "os_build", "cpu_model", "cpu_physical_cores",
                                            "cpu_logical_cores", "cpu_instructions", "ram_total_mib", "gpus",
                                            "cuda_driver_version")},
        "hardware_fingerprint": _state.get("hardware_fingerprint"),
        "models": db.query("SELECT id,repo_id,file_name,size_bytes,quant,arch,source,artifact_kind,scan_status "
                           "FROM model_artifacts"),
        "benchmarks_summary": db.query(
            "SELECT artifact_id,backend_id,count(*) n,max(decode_tps) best_decode,max(prefill_tps) best_prefill "
            "FROM benchmarks GROUP BY artifact_id, backend_id"),
        "runtime": runtime.status(),
        "jobs": {"exclusive": jobs.running_exclusive(), "background": jobs.running_background()},
        "redaction_note": "model paths, prompts and credentials are never included in diagnostics",
    }
    return diag


@app.get("/api/settings")
async def get_settings() -> dict[str, Any]:
    return {"evidence_ttl_hours": db.setting("evidence_ttl_hours", DEFAULT_EVIDENCE_TTL_HOURS),
            "download_dir": db.get_kv("download_dir"),
            # Phase 22 — model residency: what happens to a loaded model while the user
            # is not using it. "until_stopped" (default) keeps it ready; "unload_after_idle"
            # stops it after a configurable quiet period. Nothing is ever preloaded, and a
            # manual Unload always stops the process for real.
            "model_residency": db.setting("model_residency", "until_stopped"),
            "model_idle_unload_minutes": float(db.setting("model_idle_unload_minutes", 10) or 10),
            "data_dir": str(DATA_DIR), "models_dir": str(MODELS_DIR), "log_dir": str(paths.log_dir()),
            "backend_store": [str(p) for p in paths.backend_store_dirs()]}


class SettingsRequest(BaseModel):
    evidence_ttl_hours: Optional[float] = Field(None, ge=0.25, le=720)
    model_residency: Optional[Literal["until_stopped", "unload_after_idle"]] = None
    model_idle_unload_minutes: Optional[float] = Field(None, ge=1, le=1440)


@app.post("/api/settings")
async def set_settings(req: SettingsRequest) -> dict[str, Any]:
    if req.evidence_ttl_hours is not None:
        db.set_setting("evidence_ttl_hours", req.evidence_ttl_hours)
    if req.model_residency is not None:
        db.set_setting("model_residency", req.model_residency)
    if req.model_idle_unload_minutes is not None:
        db.set_setting("model_idle_unload_minutes", req.model_idle_unload_minutes)
    return await get_settings()


# --------------------------------------------------------------------------
# OpenAI-compatible proxy (loopback)
# --------------------------------------------------------------------------
@app.get("/v1/models")
async def v1_models() -> dict[str, Any]:
    if runtime.state != "ready":
        return {"object": "list", "data": [], "note": "no model loaded"}
    art = next(iter(db.query("SELECT file_name FROM model_artifacts WHERE id=?", (runtime.artifact_id or "",))), {})
    return {
        "object": "list",
        "data": [{"id": "nis-active", "object": "model", "owned_by": "nis",
                  "meta": {"artifact_id": runtime.artifact_id, "model": art.get("file_name"),
                           "port": runtime.port, "backend": getattr(runtime.adapter, "backend_id", None)}}],
    }


def _sse_pieces(obj: dict[str, Any]) -> int:
    """Content pieces (≈ generated tokens) carried by one SSE JSON event."""
    choice = next(iter(obj.get("choices") or []), None)
    if not isinstance(choice, dict):
        return 0
    delta = choice.get("delta")
    if isinstance(delta, dict):
        return (1 if delta.get("content") else 0) + (1 if delta.get("reasoning_content") else 0)
    return 1 if choice.get("text") else 0


async def _relay(url: str, body: dict[str, Any], headers: dict[str, str], path: str,
                 before: int | None = None) -> Any:
    """Pass bytes through untouched; observe the SSE stream only to measure it."""
    rid = inference.begin(path, streaming=True)
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    ok, done_seen, buf = False, False, b""
    try:
        async with backend_http().stream("POST", url, json=body, headers=headers) as r:
            if r.status_code != 200:
                detail = (await r.aread()).decode("utf-8", "replace")[:300]
                yield f"data: {json.dumps({'error': {'message': detail, 'backend_status': r.status_code}})}\n\n".encode()
                return
            ok = True
            async for chunk in r.aiter_bytes():
                yield chunk
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done_seen = True
                        continue
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    usage = obj.get("usage") or usage
                    timings = obj.get("timings") or timings
                    inference.chunk(rid, _sse_pieces(obj))
            if not done_seen:
                yield b"data: [DONE]\n\n"
    except asyncio.CancelledError:
        inference.end(rid, usage, timings, ok=False, error="client disconnected")
        raise
    except httpx.HTTPError as e:
        ok = False
        yield f"data: {json.dumps({'error': {'message': f'backend stream failed: {type(e).__name__}'}})}\n\n".encode()
    finally:
        inference.end(rid, usage, timings, ok=ok)
        if ok:
            await _backend_account(rid, before, bool(timings))


async def _backend_request_counter() -> int | None:
    """The backend's current request counter, to attribute log lines to the right request."""
    reader = getattr(runtime.adapter, "request_stats", None)
    if not callable(reader):
        return None
    try:
        stats = await asyncio.wait_for(reader(), timeout=2)
    except (asyncio.TimeoutError, OSError):
        return None
    return stats.get("request") if stats else None


async def _backend_account(rid: int, before: int | None, had_timings: bool) -> None:
    """When a response carried no timings, take the backend's own account of it from its log.

    Only a request line the backend wrote *after* this request started is used, so an
    older request's numbers are never attributed to this one.
    """
    if had_timings or before is None:
        return
    reader = getattr(runtime.adapter, "request_stats", None)
    try:
        stats = await asyncio.wait_for(reader(), timeout=2)
    except (asyncio.TimeoutError, OSError):
        return
    if stats and stats.get("request") is not None and stats["request"] > before:
        inference.annotate(rid, stats)


async def _proxy(request: Request, path: str, body: dict[str, Any]) -> Any:
    owner = jobs.runtime_blocked_reason()
    if owner:
        raise HTTPException(409, f"chat is unavailable while {owner}")
    if runtime.state != "ready" or runtime.port is None:
        raise HTTPException(503, "no model loaded; start one via /api/runtime/start")
    # Reconcile with the real process first: a crashed backend must surface as a clear 503,
    # not as a connection error after the client has already started waiting.
    await runtime_poll()
    if runtime.state != "ready":
        raise HTTPException(503, runtime.detail or "the backend is not ready")
    base = f"http://127.0.0.1:{runtime.port}"
    headers = runtime.adapter.auth_headers() if callable(getattr(runtime.adapter, "auth_headers", None)) else {}
    body.setdefault("stream", False)
    before = await _backend_request_counter()
    if body.get("stream"):
        return StreamingResponse(_relay(base + path, body, headers, path, before), media_type="text/event-stream")
    rid = inference.begin(path, streaming=False)
    try:
        r = await backend_http().post(base + path, json=body, headers=headers,
                                      timeout=httpx.Timeout(connect=10, read=600, write=10, pool=10))
    except httpx.HTTPError as e:
        inference.end(rid, ok=False, error=type(e).__name__)
        raise HTTPException(503, f"backend unreachable: {type(e).__name__}")
    try:
        payload = r.json()
    except ValueError:
        inference.end(rid, ok=False, error="non-JSON backend response")
        raise HTTPException(502, "backend returned a non-JSON response")
    usage = payload.get("usage") if isinstance(payload, dict) else None
    timings = payload.get("timings") if isinstance(payload, dict) else None
    completion = None
    if isinstance(payload, dict):
        choices = payload.get("choices") or []
        completion = (choices[0].get("message") or {}).get("content") if choices and isinstance(choices[0], dict) else None
        if completion is None and choices and isinstance(choices[0], dict):
            completion = choices[0].get("text")
        inference.chunk(rid, 1 if completion else 0)
    inference.end(rid, usage, timings, ok=r.status_code == 200)
    if r.status_code == 200:
        await _backend_account(rid, before, bool(timings))
    return JSONResponse(status_code=r.status_code, content=payload)


@app.post("/v1/chat/completions")
async def v1_chat(request: Request) -> Any:
    body = await request.json()
    return await _proxy(request, "/v1/chat/completions", body)


@app.post("/v1/completions")
async def v1_completions(request: Request) -> Any:
    body = await request.json()
    return await _proxy(request, "/v1/completions", body)


@app.get("/v1/{rest:path}")
async def v1_get_passthrough(rest: str, request: Request) -> Any:
    """Read-only backend endpoints (e.g. /v1/models of the engine itself) pass through unchanged."""
    if runtime.state != "ready" or runtime.port is None:
        raise HTTPException(503, "no model loaded")
    if not rest.startswith("models"):
        raise HTTPException(404, "only /v1/models is proxied for reads")
    headers = runtime.adapter.auth_headers() if callable(getattr(runtime.adapter, "auth_headers", None)) else {}
    try:
        r = await backend_http().get(f"http://127.0.0.1:{runtime.port}/v1/{rest}", headers=headers, timeout=10)
        return JSONResponse(status_code=r.status_code, content=r.json())
    except (httpx.HTTPError, ValueError) as e:
        raise HTTPException(503, f"backend unreachable: {type(e).__name__}")


# --------------------------------------------------------------------------
# Static UI (packaged mode)
# --------------------------------------------------------------------------
if UI_DIST.is_dir():
    app.mount("/ui", StaticFiles(directory=str(UI_DIST), html=True), name="ui")

    @app.get("/")
    async def root_index():
        return RedirectResponse("/ui/")


def serve() -> None:
    """Run the control plane as a process until /api/shutdown or the parent watch stops it."""
    global _server
    import uvicorn
    _server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=CONTROL_PORT, log_level="info"))
    _watch_parent(_server)
    _server.run()


if __name__ == "__main__":
    serve()
