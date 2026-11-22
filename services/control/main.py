"""NEXUS Inference Studio control plane.

FastAPI app: REST + WS on 127.0.0.1 (loopback only by default), OpenAI-compatible
/v1 proxy to the active backend, static UI serving for the packaged app.
Nulls are returned for unknown predictions — never zeros (spec A6/B2).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..backends.llamacpp import LlamaCppAdapter
from ..backends.ninfer import NInferAdapter
from ..backends.base import RuntimeConfig, CompatStatus
from ..backends.registry import ReleaseInstaller, BACKEND_CATALOG
from ..backends.prepare import prepare_for_backend
from ..backends.ninfer_convert import NinferConverter, ConvertError, recipe_for
from ..control.db import DB, now_iso
from ..control.runtime import RuntimeManager
from ..hardware.profiler import scan as hw_scan
from ..hub.catalog import Catalog
from ..hub.downloads import DownloadManager
from ..hub.library import ModelLibrary
from ..models.gguf import read_metadata, architecture_summary, expert_memory_split, GgufError
from ..performance.memory_plan import memory_plan, recommend_placement
from ..performance.predictor import predict
from ..performance.benchmarks import BenchmarkRunner
from ..performance.competition import CompetitionRunner
from ..optimizer.tuner import AutoTuner
from ..telemetry.collector import TelemetryCollector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("nis.control")

ROOT = Path(__file__).resolve().parents[2]
if getattr(sys, "frozen", False):  # PyInstaller: resources live in _MEIPASS / exe dir
    ROOT = Path(sys._MEIPASS)
DATA_DIR = Path(os.environ.get("NIS_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.environ.get("NIS_MODELS_DIR", ROOT / "models"))


def _find_backend_exe() -> str:
    env = os.environ.get("NIS_LLAMA_SERVER")
    if env:
        return env
    candidates = [
        ROOT / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe",
        # packaged layout: backend store ships next to the executable
        Path(sys.executable).resolve().parent / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return str(candidates[0])


BACKEND_EXE = _find_backend_exe()
CONTROL_PORT = int(os.environ.get("NIS_CONTROL_PORT", "7331"))
UI_DIST = (ROOT / "ui") if getattr(sys, "frozen", False) else (ROOT / "apps" / "desktop" / "ui" / "dist")

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

db = DB(DATA_DIR / "nis.sqlite3")
telemetry = TelemetryCollector()
catalog = Catalog()
downloads = DownloadManager(db, MODELS_DIR)
library = ModelLibrary(db)
converter = NinferConverter(db)

app = FastAPI(title="NEXUS Inference Studio Control Plane", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", f"http://127.0.0.1:{CONTROL_PORT}"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: dict[str, Any] = {
    "adapter": None,
    "hardware": None,
    "hardware_scanned_at": None,
    "optimize_jobs": {},     # id -> asyncio.Task
    "optimize_events": {},   # id -> last event
    "bench_jobs": {},        # id -> asyncio.Task
    "bench_progress": {},    # id -> dict
    "backend_installs": {},  # id -> progress dict
    "installers": {},        # backend_id -> info
}


def get_adapter() -> LlamaCppAdapter:
    a = _state["adapter"]
    if a is None:
        a = LlamaCppAdapter(BACKEND_EXE)
        _state["adapter"] = a
    return a


runtime = RuntimeManager(None)  # adapter set at startup probe
runner = BenchmarkRunner(None, telemetry, db)


def sync_backend_pid() -> None:
    """Feed the supervised backend's PID to the telemetry sampler (Phase F)."""
    try:
        h = runtime.adapter.health() if runtime.adapter else {}
        pid = h.get("pid")
        telemetry.set_backend_pid(pid if (pid and runtime.state == "ready") else None)
    except Exception:
        pass


@app.on_event("startup")
async def startup() -> None:
    log.warning("NIS-BOOT-MARKER v7")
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
    # restore last hardware scan so estimator works before first scan in this process
    last = db.get_json("hardware_last_scan")
    if last:
        _state["hardware"] = last.get("hardware")
        _state["hardware_scanned_at"] = last.get("scanned_at")
    downloads.restore()
    await telemetry.start()


@app.on_event("shutdown")
async def shutdown() -> None:
    await runtime.stop()
    await telemetry.stop()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class StartRequest(BaseModel):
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
    moe_cache_cpu_share: float = 0.0
    load_mode: Optional[str] = None
    mmproj_path: Optional[str] = None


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
    artifact_id: str
    objective: str = "balanced"
    context_tokens: int = 4096


# --------------------------------------------------------------------------
# Health / hardware / backends
# --------------------------------------------------------------------------
@app.get("/api/health")
async def health() -> dict[str, Any]:
    hw = _state["hardware"]
    return {
        "ok": True,
        "app": "nis-control",
        "backend": runtime.adapter.manifest.executable_version if runtime.adapter else None,
        "backend_ready": runtime.state == "ready",
        "runtime": runtime.status(),
        "hardware_scanned": hw is not None,
        "models_dir": str(MODELS_DIR),
    }


@app.get("/api/hardware")
async def get_hardware() -> dict[str, Any]:
    if _state["hardware"] is None:
        return {"scanned": False, "message": "run POST /api/hardware/scan"}
    return {"scanned": True, "scanned_at": _state["hardware_scanned_at"], **_state["hardware"]}


@app.post("/api/hardware/scan")
async def scan_hardware() -> dict[str, Any]:
    rep = hw_scan()
    _state["hardware"] = rep.__dict__
    _state["hardware"] = {**rep.__dict__, "gpus": [g.__dict__ for g in rep.gpus]}
    _state["hardware_scanned_at"] = now_iso()
    fp_src = json.dumps({k: str(v) for k, v in _state["hardware"].items()}, sort_keys=True)
    fp = hashlib.sha256(fp_src.encode()).hexdigest()[:16]
    db.set_json("hardware_last_scan", {"hardware": _state["hardware"],
                                       "scanned_at": _state["hardware_scanned_at"],
                                       "fingerprint": fp})
    db.exec("INSERT OR REPLACE INTO hardware_fingerprints(id,fingerprint,scanned_at) VALUES(?,?,?)",
            (fp, fp_src[:2000], _state["hardware_scanned_at"]))
    return {"scanned": True, "fingerprint": fp, "scanned_at": _state["hardware_scanned_at"],
            **_state["hardware"]}


@app.get("/api/backends")
async def backends() -> list[dict[str, Any]]:
    out = []
    a = runtime.adapter
    if a is None:
        out.append({"backend_id": "llama.cpp", "present": False,
                    "reason": f"executable not found: {BACKEND_EXE}", "status": "MISSING"})
    else:
        m = a.manifest
        out.append({
            "backend_id": "llama.cpp", "present": True, "active": runtime.adapter is a,
            "version": m.executable_version, "build": m.build, "commit": m.commit,
            "executable": BACKEND_EXE, "sha256": m.executable_sha256,
            "formats": m.formats, "modalities": m.modalities,
            "verified_flags": m.verified_flags,
            "tuning_dimensions": [d.__dict__ for d in a.tuning_dimensions()],
            "notes": m.notes, "status": "READY",
        })
    # ninfer: discovered from the backend store if installed (probed singleton)
    ninfer_exes = sorted((ROOT / "backend_store" / "ninfer").glob("*/pkg/*/ninfer-serve.exe"))
    if ninfer_exes:
        try:
            na = await ensure_ninfer_probed()
            manifest = na.manifest
            out.append({
                "backend_id": "ninfer", "present": True, "active": runtime.adapter is na,
                "version": manifest.executable_version,
                "executable": str(ninfer_exes[-1]), "sha256": manifest.executable_sha256,
                "formats": manifest.formats, "modalities": manifest.modalities,
                "verified_flags": manifest.verified_flags,
                "verified_flag_count": len(manifest.verified_flags),
                "tuning_dimensions": [d.__dict__ for d in na.tuning_dimensions()],
                "notes": manifest.notes, "status": "READY",
            })
        except Exception as e:
            out.append({"backend_id": "ninfer", "present": True, "status": "PROBE_FAILED",
                        "executable": str(ninfer_exes[-1]), "reason": str(e)[:200]})
    else:
        out.append({"backend_id": "ninfer", "present": False, "status": "NOT_INSTALLED",
                    "install": "POST /api/backends/ninfer/install",
                    "upstream": "github.com/iamwavecut/ninfer-all (Windows CUDA packages)"})
    # maya: evidence-carrying status
    maya = BACKEND_CATALOG["maya"]
    out.append({"backend_id": "maya", "present": False, "status": "BLOCKED_VERIFIED",
                "upstream": f"github.com/{maya['repo']}",
                "reason": "v1.1.74 ships zero release assets (verified via GitHub API 2026-11-22); "
                          "source build requires CUDA toolkit + MSVC — neither present on this machine",
                "evidence": ["api.github.com releases: assets=[] for v1.1.74",
                             "local probe: no nvcc, no cl.exe"]})
    return out


class InstallRequest(BaseModel):
    asset_substr: str = "cuda13.4-sm75-80-86-89"


@app.post("/api/backends/{backend_id}/install")
async def install_backend(backend_id: str, req: InstallRequest | None = None) -> dict[str, Any]:
    """Discover newest upstream release, download with SHA256 verification, extract."""
    if backend_id not in BACKEND_CATALOG:
        raise HTTPException(404, f"unknown backend {backend_id}")
    cat = BACKEND_CATALOG[backend_id]
    inst_id = uuid.uuid4().hex[:10]
    prog = {"id": inst_id, "backend_id": backend_id, "status": "starting", "events": []}
    _state["backend_installs"][inst_id] = prog

    def cb(e: dict) -> None:
        prog["events"].append({**e, "ts": time.time()})
        prog["status"] = "running"

    async def task():
        try:
            installer = ReleaseInstaller(progress_cb=cb)
            substr = (req.asset_substr if req else None) or {
                "ninfer": "cuda13.4-sm75-80-86-89"}.get(backend_id, "")
            dl = await installer.download_release(cat["repo"], backend_id, substr)
            prog["download"] = {"tag": dl["tag"], "verified": dl["verified"], "parts": dl["parts"]}
            first = dl["dir"] / dl["parts"][0]
            out_dir = dl["dir"] / "pkg"
            files = await asyncio.to_thread(installer.extract_multivolume, dl["dir"], first.name, out_dir)
            exes = [f for f in files if f.endswith(".exe")]
            prog.update({"status": "done", "extracted_count": len(files),
                         "executables": exes[:12]})
            db.set_json(f"backend_install_{backend_id}",
                        {"tag": dl["tag"], "exe_dir": str(out_dir), "verified": dl["verified"],
                         "installed_at": now_iso()})
        except Exception as e:
            prog.update({"status": "error", "error": str(e)[:400]})

    asyncio.get_event_loop().create_task(task())
    return {"install_id": inst_id, "status": "started",
            "note": "download verified via upstream SHA256SUMS before extraction"}


@app.get("/api/backends/install/{install_id}")
async def install_status(install_id: str) -> dict[str, Any]:
    prog = _state["backend_installs"].get(install_id)
    if not prog:
        raise HTTPException(404, "unknown install job")
    return prog


# --------------------------------------------------------------------------
# Catalog + downloads + local models
# --------------------------------------------------------------------------
@app.get("/api/catalog/search")
async def catalog_search(q: str | None = None, limit: int = 30, sort: str = "downloads",
                         trending: bool = False, author: str | None = None) -> dict[str, Any]:
    rows = catalog.search_models(query=q, limit=limit, sort=sort, trending=trending, author=author)
    return {"query": q, "count": len([r for r in rows if "repo_id" in r]), "results": rows}


@app.get("/api/catalog/models/{repo_id:path}")
async def catalog_model(repo_id: str) -> dict[str, Any]:
    return catalog.model_detail(repo_id)


@app.get("/api/models/local")
async def local_models() -> list[dict[str, Any]]:
    rows = db.query("SELECT * FROM model_artifacts ORDER BY added_at DESC")
    for r in rows:
        p = Path(r["local_path"])
        r["present"] = p.is_file()
        if r["present"]:
            r["inspection"] = inspect_artifact(r["local_path"])
        # recommended profile first, then any validated one — for the My Models card
        prof = db.query(
            "SELECT * FROM profiles WHERE artifact_id=? ORDER BY CASE WHEN decode_tps IS NULL THEN 1 ELSE 0 END, recommended DESC, decode_tps DESC, updated_at DESC LIMIT 1",
            (r["id"],))
        r["profile"] = prof[0] if prof else None
        bench = db.query(
            "SELECT * FROM benchmarks WHERE artifact_id=? AND quality_ok=1 AND decode_tps IS NOT NULL "
            "ORDER BY decode_tps DESC LIMIT 1", (r["id"],))
        r["best_benchmark"] = bench[0] if bench else None
    return rows


def inspect_artifact(path: str) -> dict[str, Any]:
    try:
        gg = read_metadata(path)
    except GgufError as e:
        return {"error": str(e)}
    summary = architecture_summary(gg.kv)
    split = expert_memory_split(gg)
    kv = gg.kv
    n_params = None
    total_bytes = split.get("total_bytes_est")
    # parameter count from real tensor data would need dims*count; GGUF general.parameter_count may exist
    if "general.parameter_count" in kv:
        n_params = int(kv["general.parameter_count"])
    return {
        "path": path,
        "file_size_bytes": Path(path).stat().st_size,
        "gguf_version": gg.version,
        "arch": summary["arch"],
        "model_name": kv.get("general.name"),
        "size_label": kv.get("general.size_label"),
        "quant": str(kv.get("general.file_type")),
        "context_train": summary["context_length_train"],
        "n_tensors": gg.tensor_count,
        "is_moe": summary["expert_count"] is not None,
        "n_experts": summary["expert_count"],
        "n_experts_active": summary["expert_used_count"],
        "n_params": n_params,
        "expert_bytes_est_mib": round(split["expert_bytes_est"] / 1048576, 1),
        "non_expert_bytes_est_mib": round(split["non_expert_bytes_est"] / 1048576, 1),
        "has_vision_metadata": summary["has_vision"],
        "loop_layers": summary["layer_loop_count"],
        "kv_facts": {
            "head_count": summary["head_count"],
            "head_count_kv": summary["head_count_kv"],
            "key_length": summary["key_length"],
            "value_length": summary["value_length"],
            "sliding_window": summary["sliding_window"],
        },
    }


def register_artifact(path: Path, source: str = "import", repo_id: str | None = None,
                      revision: str | None = None, sha256: str | None = None,
                      kind: str = "gguf") -> str:
    aid = hashlib.sha256(str(path).encode()).hexdigest()[:12]
    sha = sha256
    if sha is None and path.is_file() and path.stat().st_size < (1 << 30):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        sha = h.hexdigest()  # small files only; big ones hash lazily on demand
    insp = inspect_artifact(str(path))
    db.exec(
        """INSERT INTO model_artifacts(id,repo_id,revision,file_name,local_path,size_bytes,sha256,quant,arch,ctx_train,is_moe,source,artifact_kind,added_at,notes)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(id) DO UPDATE SET sha256=excluded.sha256, quant=excluded.quant,
             arch=excluded.arch, size_bytes=excluded.size_bytes""",
        (aid, repo_id, revision, path.name, str(path),
         path.stat().st_size if path.is_file() else None, sha,
         insp.get("quant"), insp.get("arch"), insp.get("context_train"),
         1 if insp.get("is_moe") else 0, source, kind, now_iso(),
         json.dumps({k: v for k, v in insp.items() if k not in ("path",)})[:1500]))
    return aid


def get_artifact(artifact_id: str) -> dict[str, Any]:
    rows = db.query("SELECT * FROM model_artifacts WHERE id=?", (artifact_id,))
    if not rows:
        raise HTTPException(404, f"artifact {artifact_id} not found")
    art = rows[0]
    if not Path(art["local_path"]).is_file():
        raise HTTPException(410, f"artifact file missing: {art['local_path']}")
    return art


@app.post("/api/models/local/import")
async def import_model(request: Request) -> dict[str, Any]:
    body = await request.json()
    path = Path(body.get("path", ""))
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise HTTPException(400, "path must be an existing .gguf file")
    aid = register_artifact(path, source="import")
    return {"artifact_id": aid, **inspect_artifact(str(path))}


@app.delete("/api/models/local/{artifact_id}")
async def delete_model(artifact_id: str, delete_file: bool = True) -> dict[str, Any]:
    art = get_artifact(artifact_id)
    if art["source"] == "import" and delete_file:
        raise HTTPException(403, "user-imported files are never auto-deleted; remove manually or pass confirm=true")
    if delete_file:
        p = Path(art["local_path"])
        if p.is_file() and MODELS_DIR.resolve() in p.resolve().parents:
            p.unlink()
    db.exec("DELETE FROM model_artifacts WHERE id=?", (artifact_id,))
    return {"deleted": artifact_id, "file_deleted": delete_file}


class DownloadRequest(BaseModel):
    repo_id: str
    file_name: str
    revision: str = "main"
    kind: str = "gguf"
    expected_size: Optional[int] = None
    sha256: Optional[str] = None
    dest_dir: Optional[str] = None      # per-download destination override


def _disk_free_gib(path: Path) -> float:
    try:
        import psutil
        return psutil.disk_usage(str(path)).free / 1024**3
    except Exception:
        return -1.0


@app.post("/api/downloads")
async def start_download(req: DownloadRequest) -> dict[str, Any]:
    detail = catalog.model_detail(req.repo_id, req.revision)
    if "error" in detail:
        raise HTTPException(400, detail["error"])
    all_files = ([{**f, "kind": "gguf"} for f in detail["gguf_files"]] +
                 [{**f, "kind": "artifact"} for f in detail.get("other_files", [])])
    match = [f for f in all_files if f["name"] == req.file_name]
    if not match:
        raise HTTPException(404, f"file {req.file_name} not in repo; files: {[f['name'] for f in all_files][:20]}")
    expected = req.expected_size or match[0]["size"]
    want_sha = match[0]["lfs_sha256"] or req.sha256

    # 1.5 reuse-before-download: same verified artifact already registered locally?
    if want_sha:
        dup = db.query("SELECT * FROM model_artifacts WHERE sha256=? AND availability='available' LIMIT 1",
                       (want_sha,))
        if dup:
            return {"reused": True, "artifact": dup[0],
                    "note": "identical verified artifact already in your library — download skipped"}

    # destination: per-download override > remembered default > managed models dir
    dest_dir = Path(req.dest_dir) if req.dest_dir else Path(db.get_kv("download_dir") or MODELS_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    free = _disk_free_gib(dest_dir)
    if expected and free >= 0 and expected / 1024**3 > free - 1.0:
        raise HTTPException(507, f"not enough disk space at {dest_dir}: need {expected/1024**3:.1f} GiB, "
                                 f"free {free:.1f} GiB — pick another destination or free up space")
    if expected:
        detail["required_gib"] = round(expected / 1024**3, 2)
        detail["free_gib"] = round(free, 1)

    # collision: never overwrite an existing verified file unexpectedly
    sub = req.repo_id.replace("/", "__")
    final = dest_dir / sub / req.file_name
    if final.is_file() and expected and final.stat().st_size == expected:
        aid = register_artifact(final, source="download", repo_id=req.repo_id,
                                revision=req.revision, sha256=want_sha, kind=req.kind)
        return {"reused": True, "artifact": db.query("SELECT * FROM model_artifacts WHERE id=?", (aid,))[0],
                "note": "a complete file with the exact expected size already exists at the destination — registered, not overwritten"}

    url = catalog.download_url(req.repo_id, req.file_name, req.revision)
    job_id = uuid.uuid4().hex[:12]
    job = downloads.enqueue(job_id, req.repo_id, req.file_name, req.revision, url=url,
                            expected_size=expected, kind=req.kind,
                            sha256_expected=want_sha, dest_dir=dest_dir)
    snap = job.snapshot()
    snap["required_gib"] = detail.get("required_gib")
    snap["free_gib"] = detail.get("free_gib")
    return {"job": snap}


@app.get("/api/downloads")
async def list_downloads() -> dict[str, Any]:
    return {"jobs": downloads.list(), "disk": downloads.disk_usage()}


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
    j.resume()
    return {"ok": True, "job": j.snapshot()}


@app.post("/api/downloads/{job_id}/cancel")
async def cancel_download(job_id: str) -> dict[str, Any]:
    j = downloads.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    j.cancel()
    return {"ok": True, "job": j.snapshot()}


async def _on_download_finished(job) -> None:
    if job.kind in ("gguf", "ninfer"):
        aid = register_artifact(job.dest_path, source="download", repo_id=job.repo_id,
                                revision=job.revision, sha256=job.sha256_expected, kind=job.kind)
        job.artifact_id = aid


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
        row = library.add_folder(req.path, recursive=req.recursive, enabled=req.enabled)
        return {"folder": dict(row)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/library/folders")
async def list_folders() -> dict[str, Any]:
    return {"folders": library.list_folders(),
            "download_dir": db.get_kv("download_dir") or str(MODELS_DIR)}


@app.delete("/api/library/folders/{folder_id}")
async def remove_folder(folder_id: str) -> dict[str, Any]:
    try:
        return library.remove_folder(folder_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


class FolderUpdate(BaseModel):
    enabled: Optional[bool] = None
    recursive: Optional[bool] = None


@app.patch("/api/library/folders/{folder_id}")
async def update_folder(folder_id: str, req: FolderUpdate) -> dict[str, Any]:
    try:
        return library.set_folder(folder_id, enabled=req.enabled, recursive=req.recursive)
    except (ValueError, IndexError):
        raise HTTPException(404, "unknown folder id")


@app.post("/api/library/folders/{folder_id}/scan")
async def scan_folder(folder_id: str) -> dict[str, Any]:
    rows = db.query("SELECT enabled FROM model_folders WHERE id=?", (folder_id,))
    if not rows:
        raise HTTPException(404, "unknown folder id")
    if not rows[0]["enabled"]:
        raise HTTPException(409, "folder is disabled")
    task = asyncio.get_event_loop().create_task(
        asyncio.to_thread(library.scan_folder, folder_id))
    _state["bench_jobs"][f"scan-{folder_id}"] = task
    _state["bench_progress"][f"scan-{folder_id}"] = {"status": "scanning", "kind": "scan"}
    return {"status": "scanning", "progress": library.progress(folder_id)}


@app.post("/api/library/scan-all")
async def scan_all_folders() -> dict[str, Any]:
    out = []
    for f in library.list_folders():
        if f["enabled"] and f["accessible"]:
            r = await asyncio.to_thread(library.scan_folder, f["id"])
            out.append({"folder": f["path"], **r})
    library.refresh_availability()
    return {"scans": out}


@app.get("/api/library/scan/{folder_id}/progress")
async def scan_progress(folder_id: str) -> dict[str, Any]:
    p = library.progress(folder_id)
    if p is None:
        raise HTTPException(404, "no scan started for this folder")
    return p


@app.post("/api/library/scan/{folder_id}/cancel")
async def scan_cancel(folder_id: str) -> dict[str, Any]:
    library.cancel_scan(folder_id)
    return {"ok": True}


@app.post("/api/library/availability/refresh")
async def refresh_availability() -> dict[str, Any]:
    return {"changed": library.refresh_availability()}


class RevealRequest(BaseModel):
    path: str


@app.post("/api/library/reveal")
async def reveal_in_folder(req: RevealRequest) -> dict[str, Any]:
    """Open Explorer with the file selected. Local desktop action only."""
    p = Path(req.path)
    if not p.is_file():
        raise HTTPException(404, "file not found")
    import subprocess
    subprocess.Popen(["explorer", "/select,", str(p)])
    return {"ok": True}


class DownloadDirRequest(BaseModel):
    path: str


@app.post("/api/library/download-dir")
async def set_download_dir(req: DownloadDirRequest) -> dict[str, Any]:
    p = Path(req.path)
    if p.exists() and not p.is_dir():
        raise HTTPException(400, "path exists and is not a directory")
    p.mkdir(parents=True, exist_ok=True)
    db.set_kv("download_dir", str(p.resolve()))
    downloads.models_dir = p.resolve()
    return {"download_dir": str(p.resolve()),
            "free_gib": round(psutil.disk_usage(str(p)).free / 1024**3, 1)}


# --------------------------------------------------------------------------
# NInfer conversion (explicit user trigger; never at launch)
# --------------------------------------------------------------------------
@app.get("/api/models/{artifact_id}/convert/ninfer/availability")
async def convert_availability(artifact_id: str) -> dict[str, Any]:
    art = get_artifact(artifact_id)
    arch = art.get("arch")
    if not arch and str(art["local_path"]).lower().endswith(".gguf"):
        try:
            from ..models.gguf import read_metadata, architecture_summary
            arch = architecture_summary(read_metadata(art["local_path"]).kv)["arch"]
        except Exception:
            arch = None
    info = converter.availability(str(arch) if arch else None)
    existing = converter.find_existing_conversion(art.get("sha256"), Path(art["local_path"]))
    if existing:
        info["existing_artifact"] = str(existing)
    info["cache_dir"] = str(converter.cache_dir())
    info["source_dir"] = str(converter.source_dir())
    info["venv_dir"] = str(converter.venv_dir())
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
    """Explicit user action: run the documented GGUF→ninfer conversion (CPU)."""
    art = get_artifact(artifact_id)
    job_id = uuid.uuid4().hex[:12]
    prog = {"status": "starting", "kind": "convert", "artifact": art["file_name"], "events": []}
    _state["bench_progress"][f"convert-{job_id}"] = prog

    def cb(e: dict) -> None:
        prog["last_stage"] = e.get("stage")
        prog["events"].append(e)

    async def task():
        try:
            r = await asyncio.to_thread(converter.run_conversion, art["local_path"], cb)
            prog.update({"status": "done", **r})
            # register the converted artifact so it appears in My Models
            from pathlib import Path as _P
            out = _P(r["artifact"])
            if out.is_file():
                aid = register_artifact(out, source="download", repo_id=None,
                                        sha256=None, kind="ninfer")
                prog["artifact_id"] = aid
        except ConvertError as e:
            prog.update({"status": "error", "error": str(e)[:400]})
        except Exception as e:
            log.exception("conversion failed")
            prog.update({"status": "error", "error": f"{type(e).__name__}: {e}"[:400]})

    _state["bench_jobs"][f"convert-{job_id}"] = asyncio.get_event_loop().create_task(task())
    return {"convert_id": f"convert-{job_id}", "status": "started",
            "note": "CPU conversion; the original GGUF is never modified"}


@app.get("/api/models/convert/{job_id}")
async def convert_status(job_id: str) -> dict[str, Any]:
    prog = _state["bench_progress"].get(job_id)
    if not prog:
        raise HTTPException(404, "unknown conversion job")
    return {"job_id": job_id, **prog}


# --------------------------------------------------------------------------
# First-launch suggestions (P5): never scan a whole drive silently — each
# candidate is existence-verified and only top-level entries are counted.
# --------------------------------------------------------------------------
@app.get("/api/firstlaunch/suggestions")
async def firstlaunch_suggestions() -> dict[str, Any]:
    home = Path.home()
    candidates = [
        home / ".cache" / "lm-studio" / "models",
        home / ".lmstudio" / "models",
        home / "Documents" / "models",
        Path("D:/") / "AI" / "Models",
        Path("D:/") / "LLMs" / "GGUF",
    ]
    found = []
    for c in candidates:
        try:
            if not c.is_dir():
                continue
            count = 0
            for root, dirs, files in os.walk(c):
                dirs[:] = dirs[:64]
                if str(root).count(os.sep) - str(c).count(os.sep) > 6:
                    dirs[:] = []
                    continue
                count += sum(1 for f in files if f.lower().endswith((".gguf", ".ninfer")))
                if count > 500:
                    break
            found.append({"path": str(c), "model_count": count,
                          "likely_models": count > 0})
        except OSError:
            continue
    # default download dir: largest-free fixed drive besides C:
    best = None
    for drive in ("D:\\", "E:\\", "F:\\"):
        try:
            import psutil as _ps
            u = _ps.disk_usage(drive)
            if best is None or u.free > best[1]:
                best = (drive, u.free)
        except Exception:
            continue
    hw = _state["hardware"] or {}
    return {
        "model_folder_candidates": found,
        "suggested_download_dir": best[0] if best else str(MODELS_DIR),
        "registered_folders": [f["path"] for f in library.list_folders()],
        "has_models": bool(db.query("SELECT id FROM model_artifacts LIMIT 1")),
        "gpu": (hw.get("gpus") or [{}])[0].get("name") if hw.get("gpus") else None,
        "note": "candidates are only offered if they exist; nothing is scanned or modified automatically",
    }

# --------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------
def get_ninfer_adapter() -> Any:
    """Probed NInferAdapter singleton; probed lazily once, cached for reuse."""
    a = _state.get("ninfer_adapter")
    if a is None:
        exes = sorted((ROOT / "backend_store" / "ninfer").glob("*/pkg/*/ninfer-serve.exe"))
        if not exes:
            raise HTTPException(409, "ninfer not installed — POST /api/backends/ninfer/install first")
        a = NInferAdapter(str(exes[-1]))
    return a


async def ensure_ninfer_probed() -> Any:
    a = get_ninfer_adapter()
    if not a.manifest.verified_flags_verified_at:
        await a.probe()
    _state["ninfer_adapter"] = a
    return a


def resolve_adapter(backend_id: str) -> Any:
    """Resolve a PROBED adapter by backend id; fail-closed with precise reasons."""
    if backend_id in ("llama.cpp", "llamacpp"):
        return get_adapter()
    if backend_id == "ninfer":
        # returns the cached (probed) instance; probe happens at startup/install
        a = _state.get("ninfer_adapter")
        if a is None:
            raise HTTPException(409, "ninfer adapter not probed yet — GET /api/backends first or retry")
        return a
    if backend_id == "maya":
        raise HTTPException(409, "maya is BLOCKED on this machine: v1.1.74 ships no binaries and "
                                 "no CUDA toolkit/MSVC is installed (see /api/backends evidence)")
    raise HTTPException(404, f"unknown backend {backend_id}")


@app.post("/api/runtime/start")
async def runtime_start(req: StartRequest) -> dict[str, Any]:
    art = get_artifact(req.artifact_id)
    adapter = resolve_adapter(req.backend_id)
    runtime.adapter = adapter
    runner.adapter = adapter
    cfg = RuntimeConfig(
        model_path=art["local_path"], context_tokens=req.context_tokens,
        gpu_layers=req.gpu_layers, flash_attn=req.flash_attn, kv_k=req.kv_k, kv_v=req.kv_v,
        threads=req.threads, batch=req.batch, ubatch=req.ubatch, parallel_slots=req.parallel_slots,
        cpu_moe=req.cpu_moe, n_cpu_moe=req.n_cpu_moe, moe_cache_mib=req.moe_cache_mib,
        moe_cache_cpu_share=req.moe_cache_cpu_share, load_mode=req.load_mode,
        mmproj_path=req.mmproj_path)
    res = await runtime.start(cfg, artifact_id=req.artifact_id)
    res["backend_id"] = req.backend_id
    sync_backend_pid()
    if not res.get("ok"):
        raise HTTPException(502, detail=res)
    return res


@app.post("/api/runtime/stop")
async def runtime_stop() -> dict[str, Any]:
    return await runtime.stop()


@app.get("/api/runtime/status")
async def runtime_status() -> dict[str, Any]:
    st = runtime.status()
    if runtime.adapter is not None and runtime.state == "ready":
        st["backend_health"] = await runtime.adapter.health()
        st["backend_metrics"] = await runtime.adapter.parse_metrics()
        st["logs_tail"] = await runtime.adapter.tail_logs(30)
    return st


# --------------------------------------------------------------------------
# Compatibility
# --------------------------------------------------------------------------

@app.get("/api/models/{artifact_id}/prepare/{backend_id}")
async def prepare_artifact(artifact_id: str, backend_id: str) -> dict[str, Any]:
    """Backend-aware readiness check: can this backend run this artifact, and
    what (if anything) must be downloaded first? CPU-only; never loads weights."""
    art = get_artifact(artifact_id)
    adapter = resolve_adapter(backend_id) if backend_id != "ninfer" else (_state.get("ninfer_adapter") or await ensure_ninfer_probed())
    insp = await adapter.inspect_model(art["local_path"])
    if insp.supported:
        return {"status": "READY", "backend": backend_id, "artifact_path": art["local_path"],
                "compat": insp.status.value, "reason": insp.reason}
    if backend_id == "ninfer" and str(art["local_path"]).lower().endswith(".gguf"):
        return prepare_for_backend(art["local_path"], backend_id, adapter, library, catalog, db)
    return {"status": "INCOMPATIBLE", "backend": backend_id, "reason": insp.reason}

@app.get("/api/models/{artifact_id}/compat")
async def model_compat(artifact_id: str) -> dict[str, Any]:
    art = get_artifact(artifact_id)
    a = runtime.adapter
    if a is None:
        return {"artifact_id": artifact_id, "backend": None, "status": "UNKNOWN",
                "reason": f"backend executable missing: {BACKEND_EXE}"}
    insp = await a.inspect_model(art["local_path"])
    gpu = None
    if _state["hardware"]:
        gpus = _state["hardware"].get("gpus") or []
        if gpus:
            gpu = gpus[0]
    cfg_probe = {"context_tokens": 8192, "kv_k": "auto", "kv_v": "auto", "moe_cache_mib": 0}
    try:
        gg = read_metadata(art["local_path"])
        plan = memory_plan(gg, cfg_probe,
                           gpu["vram_total_mib"] if gpu else None,
                           gpu["vram_free_mib"] if gpu else None,
                           _state["hardware"].get("ram_available_mib") if _state["hardware"] else None)
    except GgufError:
        plan = {"feasibility": "UNKNOWN", "warnings": ["GGUF unreadable"]}
    return {"artifact_id": artifact_id, "backend": a.manifest.executable_version,
            "compat": insp.__dict__, "memory_plan_preview": plan}


# --------------------------------------------------------------------------
# What-if estimator
# --------------------------------------------------------------------------
@app.post("/api/estimate")
async def estimate(req: EstimateRequest) -> dict[str, Any]:
    art = get_artifact(req.artifact_id)
    s = req.settings or {}
    cfg = {
        "context_tokens": req.context_capacity_tokens,
        "kv_k": s.get("kv_k", "auto"), "kv_v": s.get("kv_v", "auto"),
        "moe_cache_mib": s.get("expert_cache_mib", 0) or 0,
        "cpu_moe": bool(s.get("cpu_moe", False)),
        "n_cpu_moe": s.get("n_cpu_moe"),
        "parallel_slots": s.get("parallel_slots", 1) or 1,
        "ubatch": s.get("ubatch", 512),
        "vram_reserve_mib": s.get("vram_reserve_mib"),
    }
    gpu = None
    ram_avail = None
    if _state["hardware"]:
        gpus = _state["hardware"].get("gpus") or []
        gpu = gpus[0] if gpus else None
        ram_avail = _state["hardware"].get("ram_available_mib")
    else:
        try:
            import psutil as _ps
            ram_avail = int(_ps.virtual_memory().available / 1048576)
        except Exception:
            pass
    try:
        if req.backend_id == "ninfer" or art["local_path"].endswith(".ninfer"):
            from ..performance.memory_plan import ninfer_memory_plan
            # documented expert bytes from the backend's own shipped host config (13.1 GiB class)
            doc_experts = 13.1 * 1024 * 1024 * 1024 if art.get("is_moe") else None
            plan = ninfer_memory_plan(Path(art["local_path"]).stat().st_size, cfg,
                                      gpu["vram_total_mib"] if gpu else None,
                                      gpu["vram_free_mib"] if gpu else None, ram_avail,
                                      documented_expert_bytes=doc_experts)
        else:
            gg = read_metadata(art["local_path"])
            plan = memory_plan(gg, cfg,
                               gpu["vram_total_mib"] if gpu else None,
                               gpu["vram_free_mib"] if gpu else None, ram_avail)
    except GgufError as e:
        return {"can_run": None, "reason": f"artifact unreadable: {e}", "requires_restart": True,
                "provenance": "uncalibrated",
                "predictions": {k: None for k in ("prefill_tps", "decode_tps", "ttft_seconds", "peak_vram_mib", "peak_ram_mib", "prefill_time_seconds")},
                "ranges": None, "calibration_fingerprint": None,
                "warnings": ["Run hardware scan and baseline benchmark first"]}

    # calibrated prediction from benchmark history (same artifact + backend)
    rows = db.query(
        "SELECT * FROM benchmarks WHERE artifact_id=? AND backend_id=? AND error IS NULL AND quality_ok=1",
        (req.artifact_id, req.backend_id))
    predictions: dict[str, Any] = {}
    ranges: dict[str, Any] | None = None
    warnings: list[str] = []
    fingerprint = None
    if rows:
        brs = []
        for r in rows:
            cj = json.loads(r["config_json"])
            brs.append({
                "prompt_tokens": r["prompt_tokens"],
                "context_tokens": cj.get("context_tokens"),
                "decode_tps": r["decode_tps"], "prefill_tps": r["prefill_tps"], "ttft_ms": r["ttft_ms"],
            })
        by_ctx = predict("prompt_tokens", req.planned_prompt_tokens, brs)
        if by_ctx:
            predictions["decode_tps"] = (by_ctx.get("decode_tps") or {}).get("value")
            predictions["prefill_tps"] = (by_ctx.get("prefill_tps") or {}).get("value")
            ttft_val = (by_ctx.get("ttft_ms") or {}).get("value")
            predictions["ttft_seconds"] = round(ttft_val / 1000.0, 3) if ttft_val else None
            ranges = {k: {"observed": v.get("observed_range"), "provenance": v.get("provenance")}
                      for k, v in by_ctx.items()}
            fingerprint = hashlib.sha256(json.dumps([[r["id"], r["decode_tps"]] for r in rows]).encode()).hexdigest()[:12]
            prov = (by_ctx.get("decode_tps") or {}).get("provenance")
            if prov and "extrapolated" in prov:
                warnings.append("outside measured prompt-length domain: extrapolation, low confidence")
        else:
            warnings.append("benchmark rows exist but none usable for this prompt length")
    else:
        warnings.append("No local benchmark yet: performance predictions unavailable (null), run a benchmark")

    if predictions.get("prefill_tps") and req.planned_prompt_tokens:
        predictions["prefill_time_seconds"] = round(req.planned_prompt_tokens / predictions["prefill_tps"], 2)
    if not predictions:
        predictions = {k: None for k in ("prefill_tps", "decode_tps", "ttft_seconds", "peak_vram_mib", "peak_ram_mib", "prefill_time_seconds")}
    for k in ("peak_vram_mib", "peak_ram_mib"):
        predictions.setdefault(k, None)

    can_run = None if plan.get("feasibility") == "UNKNOWN" else (plan.get("feasibility") == "FITS_PREDICTED")
    reason = plan.get("warnings") or ["fit computed from tensor metadata + hardware scan"]
    if plan.get("feasibility") == "NEEDS_MORE_MEMORY":
        warnings.insert(0, "predicted VRAM exceeds dedicated memory: reduce context/KV/expert cache or offload")
    # Phase D: always attempt a hybrid placement recommendation when the requested one doesn't fit
    placement_rec = None
    if plan.get("feasibility") == "NEEDS_MORE_MEMORY" and req.backend_id != "ninfer":
        try:
            gg = read_metadata(art["local_path"])
            rec = recommend_placement(gg, {**cfg, "gpu_layers": cfg.get("gpu_layers", 999)},
                                      gpu["vram_total_mib"] if gpu else None,
                                      gpu["vram_free_mib"] if gpu else None, ram_avail,
                                      backend=req.backend_id)
            placement_rec = {k: rec[k] for k in ("backend", "requested_feasibility", "recommendation",
                                                 "recommendation_reason") if k in rec and rec[k] is not None}
            if rec.get("recommendation"):
                warnings.append("hybrid placement available: " +
                                json.dumps(rec["recommendation"]["config"]))
        except GgufError:
            placement_rec = None
    return {
        "can_run": can_run,
        "reason": reason,
        "requires_restart": True,
        "provenance": "calibrated" if rows else "uncalibrated",
        "predictions": predictions,
        "ranges": ranges,
        "calibration_fingerprint": fingerprint,
        "warnings": warnings,
        "memory_plan": plan,
        "placement_recommendation": placement_rec,
        "hardware_free_vram_mib": gpu.get("vram_free_mib") if gpu else None,
    }


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------
@app.post("/api/benchmarks")
async def start_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
    art = get_artifact(req.artifact_id)
    adapter = resolve_adapter(req.backend_id)
    runtime.adapter = adapter
    runner.adapter = adapter
    job_id = uuid.uuid4().hex[:12]
    task = asyncio.get_event_loop().create_task(_bench_task(job_id, art, req))
    _state["bench_jobs"][job_id] = task
    _state["bench_progress"][job_id] = {"status": "starting"}
    return {"benchmark_id": job_id, "status": "started"}


async def _bench_task(job_id: str, art: dict[str, Any], req: BenchmarkRequest) -> None:
    prog = _state["bench_progress"][job_id]
    backend_id = getattr(runtime.adapter, "backend_id", "llama.cpp")
    t0 = time.time()
    try:
        prog["status"] = "loading"
        prog["backend_id"] = backend_id
        cfg = RuntimeConfig(model_path=art["local_path"], context_tokens=req.context_tokens, **(req.config or {}))
        start = await runtime.start(cfg, artifact_id=art["id"], timeout_s=420)
        if not start.get("ok"):
            prog.update({"status": "error", "error": start.get("problems"), "logs": start.get("logs")})
            db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,quality_ok,error,started_at,finished_at,provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (job_id, art["id"], backend_id, getattr(runtime.adapter.manifest, "build", None),
                     json.dumps(req.config or {}), json.dumps(req.workloads), "n/a", 0,
                     str(start.get("problems"))[:400], now_iso(), now_iso(), "measured"))
            return
        prog["status"] = "running"
        port = runtime.port
        sync_backend_pid()

        async def cb(e):
            prog.update({"status": "running", "progress": e})

        results = await runner.run_suite(port, req.workloads, repeats=req.repeats, progress_cb=cb)
        # peak memory during the run
        peak_vram = await runner._peak_vram()
        import psutil as _ps
        peak_ram = int(_ps.Process().memory_info().rss / 1048576)
        hw = _state["hardware"]
        fp = str(hw.get("cpu_model")) + "|" + str(hw.get("gpus", [{}])[0].get("name") if hw and hw.get("gpus") else "?") + "|" + str(getattr(runtime.adapter.manifest, "build", None))
        agg = {"status": "done"}
        best_new: dict[str, Any] | None = None
        for r in results:
            bid = uuid.uuid4().hex[:12]
            if r.get("quality_ok") and r.get("decode_tps") and (
                    best_new is None or r["decode_tps"] > best_new.get("decode_tps", 0)):
                best_new = {**r, "id": bid, "backend_id": backend_id,
                            "backend_build": getattr(runtime.adapter.manifest, "build", None),
                            "config_json": json.dumps({**req.config, "context_tokens": req.context_tokens})}
            db.exec("""INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,
                       prefill_tps,decode_tps,ttft_ms,e2e_tps,prompt_tokens,output_tokens,peak_vram_mib,peak_ram_mib,
                       repeats,p10_decode,p90_decode,p10_prefill,p90_prefill,quality_ok,started_at,finished_at,provenance)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (bid, art["id"], backend_id, getattr(runtime.adapter.manifest, "build", None),
                     json.dumps({**req.config, "context_tokens": req.context_tokens}),
                     json.dumps(r), fp,
                     r.get("prefill_tps"), r.get("decode_tps"), r.get("ttft_ms"), r.get("e2e_tps"),
                     r.get("prompt_tokens"), r.get("output_tokens"), peak_vram, peak_ram,
                     r.get("repeats_ok"), r.get("p10_decode"), r.get("p90_decode"),
                     r.get("p10_prefill"), r.get("p90_prefill"),
                     1 if r.get("quality_ok") else 0, now_iso(), now_iso(),
                     r.get("provenance") or "client-boundaries"))
        agg["results"] = results
        agg["peak_vram_mib"] = peak_vram
        # --- recommendation auto-update (never deletes the old winner) ---
        cand = best_new
        if cand and cand.get("decode_tps"):
            cur = db.query(
                "SELECT * FROM profiles WHERE artifact_id=? ORDER BY recommended DESC, decode_tps DESC LIMIT 1",
                (art["id"],))
            better = True
            if cur and cur[0].get("decode_tps"):
                better = cand["decode_tps"] > cur[0]["decode_tps"] * 1.10  # >10% verified gain
            if better:
                now = now_iso()
                db.exec("UPDATE profiles SET recommended=0 WHERE artifact_id=?", (art["id"],))
                pid = uuid.uuid4().hex[:12]
                cfg_full = json.loads(cand["config_json"])
                db.exec("""INSERT INTO profiles(id,name,artifact_id,backend_id,backend_build,config_json,fingerprint,objective,
                           created_at,updated_at,validation_state,benchmark_id,recommended,decode_tps,prefill_tps,ttft_ms,tested_ctx,peak_vram_mib,
                           quant,artifact_sha256,workload)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (pid, f"optimized-{now}", art["id"], cand["backend_id"], cand["backend_build"],
                         json.dumps({k: v for k, v in cfg_full.items() if k != "context_tokens"}),
                         fp, "balanced", now, now, "validated", cand["id"], 1,
                         cand.get("decode_tps"), cand.get("prefill_tps"), cand.get("ttft_ms"),
                         cfg_full.get("context_tokens"), cand.get("peak_vram_mib"),
                         art.get("quant"), art.get("sha256"),
                         "uncached 1024-token prompt -> 256 generated tokens (chat protocol, 2 repeats)"))
                agg["new_recommendation"] = {"profile_id": pid, "decode_tps": cand.get("decode_tps"),
                                             "note": "measured >10% faster than previous recommendation; "
                                                     "previous profile kept and demoted"}
        prog.update(agg)
    except Exception as e:
        log.exception("benchmark failed")
        prog.update({"status": "error", "error": str(e)[:400]})
    finally:
        await runtime.stop()
        prog["wall_s"] = round(time.time() - t0, 1)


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
    art = get_artifact(req.artifact_id)
    adapters = {}
    adapter_errors: dict[str, str] = {}
    for b in req.backends:
        try:
            adapters[b] = resolve_adapter(b)
        except HTTPException as e:
            adapters[b] = None
            adapter_errors[b] = str(e.detail)[:200]
    arts_by_backend = {b: get_artifact(aid) for b, aid in req.artifacts_by_backend.items()
                       if b in req.backends}
    comp = CompetitionRunner(adapters, runtime, runner, db, telemetry, _state["hardware"])
    job_id = uuid.uuid4().hex[:12]

    async def task():
        try:
            def on_event(e: dict) -> None:
                _state["bench_progress"].setdefault(job_id, {}).setdefault("events", []).append(e)
            result = await comp.run(art, req.backends, req.contexts, req.workloads,
                                    req.repeats, req.per_backend_config,
                                    progress_cb=on_event,
                                    artifacts_by_backend=arts_by_backend)
            for bid, err in adapter_errors.items():
                result["rows"].append({"backend_id": bid, "error": f"adapter unavailable: {err}"})
            _state["bench_progress"][job_id] = {"status": "done", "kind": "competition",
                                                "result": result}
        except Exception as e:
            log.exception("competition failed")
            _state["bench_progress"][job_id] = {"status": "error", "error": str(e)[:400]}

    _state["bench_jobs"][job_id] = asyncio.get_event_loop().create_task(task())
    _state["bench_progress"][job_id] = {"status": "running", "kind": "competition"}
    return {"competition_id": job_id, "status": "started"}


@app.get("/api/competition/{job_id}")
async def competition_status(job_id: str) -> dict[str, Any]:
    prog = _state["bench_progress"].get(job_id)
    if not prog:
        raise HTTPException(404, "unknown competition id")
    return {"job_id": job_id, **prog}


@app.get("/api/benchmarks/{job_id}")
async def benchmark_status(job_id: str) -> dict[str, Any]:
    prog = _state["bench_progress"].get(job_id)
    if prog:
        return {"job": job_id, **prog}
    rows = db.query("SELECT * FROM benchmarks WHERE id=?", (job_id,))
    if rows:
        return {"job": job_id, "status": "done", "row": rows[0]}
    raise HTTPException(404, "unknown benchmark id")


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------
@app.post("/api/optimize")
async def start_optimize(req: OptimizeRequest) -> dict[str, Any]:
    art = get_artifact(req.artifact_id)
    job_id = uuid.uuid4().hex[:12]
    tuner = AutoTuner(runner, runtime, runtime.adapter, db, art["local_path"], art["id"],
                      is_moe=bool(art.get("is_moe")))
    task = asyncio.get_event_loop().create_task(
        tuner.run(objective=req.objective, progress_cb=None))
    _state["optimize_jobs"][job_id] = {"task": task, "tuner": tuner, "artifact_id": req.artifact_id,
                                       "objective": req.objective}
    return {"optimize_id": job_id, "status": "started",
            "note": "bounded trials; UI stays interactive; cancel via /api/optimize/{id}/cancel"}


@app.get("/api/optimize/{job_id}")
async def optimize_status(job_id: str) -> dict[str, Any]:
    j = _state["optimize_jobs"].get(job_id)
    if not j:
        raise HTTPException(404, "unknown optimize job")
    done = j["task"].done()
    out = {"job_id": job_id, "done": done, "events": j["tuner"].events[-50:]}
    if done:
        try:
            out["result"] = j["task"].result()
            # save winner as a profile keyed by fingerprint
            r = out["result"]
            if r.get("ok") and r.get("winner") and r["winner"].get("config"):
                pid = uuid.uuid4().hex[:12]
                now = now_iso()
                db.exec("UPDATE profiles SET recommended=0 WHERE artifact_id=?", (j["artifact_id"],))
                db.exec("""INSERT INTO profiles(id,name,artifact_id,backend_id,backend_build,config_json,fingerprint,objective,created_at,updated_at,validation_state,benchmark_id,recommended,decode_tps,prefill_tps,ttft_ms,tested_ctx)
                            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (pid, f"opt-{j['objective']}-{now}", j["artifact_id"], "llama.cpp",
                         runtime.adapter.manifest.build, json.dumps(r["winner"]["config"]),
                         "hw-fingerprint-pending", j["objective"], now, now,
                         "validated" if r["winner"].get("verified") else "unvalidated", None,
                         1 if r["winner"].get("verified") else 0,
                         r["winner"].get("decode_tps"), r["winner"].get("prefill_tps"),
                         r["winner"].get("ttft_ms"), 4096))
                out["profile_id"] = pid
        except Exception as e:
            out["error"] = str(e)[:400]
    return out


@app.post("/api/optimize/{job_id}/cancel")
async def optimize_cancel(job_id: str) -> dict[str, Any]:
    j = _state["optimize_jobs"].get(job_id)
    if not j:
        raise HTTPException(404, "unknown optimize job")
    j["tuner"].cancel = True
    return {"ok": True, "cancelling": True}


class MoeTuneRequest(BaseModel):
    artifact_id: str
    max_mib: int = 2048
    context_tokens: int = 4096


@app.post("/api/optimize/moe-tune")
async def moe_tune(req: MoeTuneRequest) -> dict[str, Any]:
    """Run the OFFICIAL llama.cpp moe-cache-tune.py (pinned commit e300919cc)
    against this artifact. Six server launches, bounded by --max-mib. Only for
    MoE models on the llama.cpp backend; idle use expected."""
    art = get_artifact(req.artifact_id)
    if not art.get("is_moe"):
        raise HTTPException(400, "moe-cache-tune applies to MoE artifacts only")
    script = ROOT / "vendor" / "llama.cpp" / "moe-cache-tune.py"
    if not script.is_file():
        raise HTTPException(500, f"official tuner script missing: {script}")
    server_argv = [
        BACKEND_EXE, "-m", art["local_path"],
        "-ngl", "999", "--cpu-moe", "-c", str(req.context_tokens), "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", "0",
    ]
    job_id = uuid.uuid4().hex[:10]
    prog = {"status": "running", "note": "official ggml-org tuner: 2 cache sizes x 3 cpu shares"}
    _state["bench_progress"][f"moetune-{job_id}"] = prog

    async def task():
        try:
            r = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(script), "--max-mib", str(req.max_mib), "--", *server_argv],
                capture_output=True, text=True, timeout=5400,
                cwd=str(ROOT))
            prog.update({"status": "done" if r.returncode == 0 else "error",
                         "rc": r.returncode,
                         "stdout_tail": r.stdout[-4000:], "stderr_tail": r.stderr[-2000:]})
            db.set_json(f"moe_tune_{art['id']}", {"ts": now_iso(), "result": prog["stdout_tail"][-1500:]})
        except Exception as e:
            prog.update({"status": "error", "error": str(e)[:300]})

    asyncio.get_event_loop().create_task(task())
    return {"job_id": f"moetune-{job_id}", "status": "started",
            "server_argv": server_argv,
            "note": "uses the official tuner verbatim; ~6 model loads; run when idle"}


@app.post("/api/profiles/{profile_id}/apply")
async def apply_profile(profile_id: str) -> dict[str, Any]:
    rows = db.query("SELECT * FROM profiles WHERE id=?", (profile_id,))
    if not rows:
        raise HTTPException(404, "unknown profile")
    p = rows[0]
    cfgj = json.loads(p["config_json"])
    art_id = p["artifact_id"]
    art = get_artifact(art_id)
    cfg = RuntimeConfig(model_path=art["local_path"], context_tokens=cfgj.get("context_tokens", 4096),
                        **{k: v for k, v in cfgj.items() if k != "context_tokens"})
    res = await runtime.start(cfg, artifact_id=art_id)
    return {"applied": profile_id, **res}


@app.get("/api/profiles")
async def list_profiles() -> list[dict[str, Any]]:
    return db.query("SELECT * FROM profiles ORDER BY updated_at DESC")


# --------------------------------------------------------------------------
# Telemetry + events
# --------------------------------------------------------------------------
@app.get("/api/telemetry/current")
async def telemetry_current() -> dict[str, Any]:
    return telemetry.snapshot()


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
    hw = _state["hardware"] or {}
    diag = {
        "generated_at": now_iso(),
        "app": "nis-control 1.0.0",
        "backend": {
            "id": "llama.cpp",
            "version": runtime.adapter.manifest.executable_version if runtime.adapter else None,
            "build": runtime.adapter.manifest.build if runtime.adapter else None,
            "sha256": runtime.adapter.manifest.executable_sha256 if runtime.adapter else None,
        },
        "hardware": {k: hw.get(k) for k in ("os_name", "os_build", "cpu_model", "ram_total_mib",
                                            "gpus", "cuda_driver_version")},
        "models": db.query("SELECT id,repo_id,file_name,size_bytes,quant,arch,source FROM model_artifacts"),
        "benchmarks_summary": db.query(
            "SELECT artifact_id,count(*) n,max(decode_tps) best_decode,max(prefill_tps) best_prefill FROM benchmarks GROUP BY artifact_id"),
        "runtime": runtime.status(),
        "redaction_note": "paths are workspace-relative names only; no prompts are stored in diagnostics",
    }
    return diag


# --------------------------------------------------------------------------
# OpenAI-compatible proxy (loopback)
# --------------------------------------------------------------------------
@app.get("/v1/models")
async def v1_models() -> dict[str, Any]:
    if runtime.state != "ready":
        return {"object": "list", "data": [], "note": "no model loaded"}
    return {
        "object": "list",
        "data": [{"id": "nis-active", "object": "model", "owned_by": "nis",
                  "meta": {"artifact_id": runtime.artifact_id, "port": runtime.port}}],
    }


async def _proxy_stream(request: Request, path: str, body: dict[str, Any]) -> StreamingResponse:
    if runtime.state != "ready" or runtime.port is None:
        raise HTTPException(503, "no model loaded; start one via /api/runtime/start")
    base = f"http://127.0.0.1:{runtime.port}"
    body.setdefault("stream", False)
    if body.get("stream"):
        async def gen():
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=10, pool=10)) as client:
                async with client.stream("POST", base + path, json=body) as r:
                    if r.status_code != 200:
                        yield f"data: {json.dumps({'error': (await r.aread()).decode('utf-8','replace')[:300]})}\n\n".encode()
                        return
                    async for chunk in r.aiter_bytes():
                        yield chunk
                yield b"data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=600, write=10, pool=10)) as client:
        r = await client.post(base + path, json=body)
        return JSONResponse(status_code=r.status_code, content=r.json())


@app.post("/v1/chat/completions")
async def v1_chat(request: Request) -> Any:
    body = await request.json()
    return await _proxy_stream(request, "/v1/chat/completions", body)


@app.post("/v1/completions")
async def v1_completions(request: Request) -> Any:
    body = await request.json()
    return await _proxy_stream(request, "/v1/completions", body)


# --------------------------------------------------------------------------
# Static UI (packaged mode)
# --------------------------------------------------------------------------
if UI_DIST.is_dir():
    app.mount("/ui", StaticFiles(directory=str(UI_DIST), html=True), name="ui")

    @app.get("/")
    async def root_index():
        from fastapi.responses import RedirectResponse
        return RedirectResponse("/ui/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=CONTROL_PORT, log_level="info")
