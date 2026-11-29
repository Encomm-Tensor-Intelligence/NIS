"""Model Library Manager (Phase: Universal Model Library).

Zero-copy discovery: models found in user folders stay exactly where they are;
NIS stores references and runs them from their original paths. Scans are
read-only, bounded, cancellation-aware, symlink/junction-loop safe, and never
execute or modify discovered files. Metadata inspection is CPU-only and never
loads weights.

Sharded GGUF: `model-00001-of-00003.gguf` groups register as ONE artifact
pointing at the first shard (llama.cpp loads from the first shard); the
shard list is preserved in notes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from ..control.db import DB, now_iso
from ..models.gguf import (GgufError, arch_of, architecture_summary, artifact_role, expert_memory_split,
                           read_metadata, read_metadata_shards)
from ..models.ninfer import NinferManifestError, quant_label, read_ninfer_manifest

log = logging.getLogger("nis.library")

SUPPORTED_EXTENSIONS = (".gguf", ".ninfer")
MAX_FILES_PER_SCAN = 5000
MAX_DEPTH = 12
SOFT_TIME_BUDGET_S = 180.0
_SHARD_TOTAL = re.compile(r"-\d{5}-of-(\d{5})\.gguf$", re.I)


def _declared_shard_count(first_shard: Path) -> int | None:
    m = _SHARD_TOTAL.search(first_shard.name)
    return int(m[1]) if m else None


class ScanCanceled(Exception):
    pass


class ModelLibrary:
    def __init__(self, db: DB):
        self.db = db
        self._cancel_flags: dict[str, bool] = {}
        self._progress: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------------- folders
    def add_folder(self, path: str, recursive: bool = True, enabled: bool = True) -> dict[str, Any]:
        p = Path(path)
        if not p.exists() or not p.is_dir():
            raise ValueError(f"folder does not exist or is not a directory: {path}")
        canonical = str(p.resolve())
        existing = self.db.query("SELECT * FROM model_folders WHERE path=?", (canonical,))
        if existing:
            return existing[0]
        fid = uuid.uuid4().hex[:10]
        self.db.exec(
            "INSERT INTO model_folders(id,path,recursive,enabled,added_at,status) VALUES(?,?,?,?,?,?)",
            (fid, canonical, 1 if recursive else 0, 1 if enabled else 0, now_iso(), "pending"))
        row = self.db.query("SELECT * FROM model_folders WHERE id=?", (fid,))[0]
        return row

    def list_folders(self) -> list[dict[str, Any]]:
        folders = self.db.query("SELECT * FROM model_folders ORDER BY added_at")
        for f in folders:
            f["accessible"] = Path(f["path"]).is_dir()
        return folders

    def remove_folder(self, folder_id: str, forget: bool = False) -> dict[str, Any]:
        """Stop looking in a folder. Files are never touched.

        By default the models found there stay listed (their path is still
        valid). ``forget=True`` also removes those *discovered* entries from the
        library; downloaded and manually imported models are never removed here.
        """
        rows = self.db.query("SELECT * FROM model_folders WHERE id=?", (folder_id,))
        if not rows:
            raise ValueError("unknown folder id")
        forgotten = 0
        if forget:
            forgotten = self.db.query("SELECT COUNT(*) AS n FROM model_artifacts WHERE folder_id=? AND source='discovered'", (folder_id,))[0]["n"]
            self.db.exec("DELETE FROM model_artifacts WHERE folder_id=? AND source='discovered'", (folder_id,))
        # Remaining references keep their records but lose the folder link.
        self.db.exec("UPDATE model_artifacts SET folder_id=NULL WHERE folder_id=?", (folder_id,))
        self.db.exec("DELETE FROM model_folders WHERE id=?", (folder_id,))
        return {"removed": rows[0]["path"],
                "note": (f"folder registration removed; {forgotten} discovered model entries removed; files untouched"
                         if forget else "folder registration removed; files untouched; discovered model entries kept"),
                "forgotten": forgotten}

    def set_folder(self, folder_id: str, enabled: bool | None = None,
                   recursive: bool | None = None) -> dict[str, Any]:
        if enabled is not None:
            self.db.exec("UPDATE model_folders SET enabled=? WHERE id=?", (1 if enabled else 0, folder_id))
        if recursive is not None:
            self.db.exec("UPDATE model_folders SET recursive=? WHERE id=?", (1 if recursive else 0, folder_id))
        return self.db.query("SELECT * FROM model_folders WHERE id=?", (folder_id,))[0]

    # ------------------------------------------------------------------ scan
    def cancel_scan(self, folder_id: str) -> None:
        self._cancel_flags[folder_id] = True

    def progress(self, folder_id: str) -> dict[str, Any] | None:
        return self._progress.get(folder_id)

    def scan_folder(self, folder_id: str, progress_cb: Callable[[dict], Any] | None = None) -> dict[str, Any]:
        """Synchronous bounded scan — call via asyncio.to_thread from endpoints."""
        rows = self.db.query("SELECT * FROM model_folders WHERE id=?", (folder_id,))
        if not rows:
            raise ValueError("unknown folder id")
        folder = rows[0]
        root = Path(folder["path"])
        if not root.is_dir():
            self.db.exec("UPDATE model_folders SET status='inaccessible', error=? WHERE id=?",
                         ("folder not accessible", folder_id))
            return {"folder_id": folder_id, "status": "inaccessible", "discovered": 0}

        self._cancel_flags[folder_id] = False
        prog = {"folder_id": folder_id, "status": "scanning", "files_seen": 0,
                "discovered": 0, "skipped": 0, "errors": [], "current": ""}
        self._progress[folder_id] = prog
        emit = (lambda e: progress_cb(e)) if progress_cb else (lambda e: None)

        t0 = time.time()
        visited_real: set[str] = set()
        candidates: list[Path] = []
        try:
            base_real = os.path.realpath(root)
            visited_real.add(base_real)
            depth = 0
            # iterative DFS with explicit depth cap + real-path loop protection
            stack: list[tuple[Path, int]] = [(root, 0)]
            while stack:
                if self._cancel_flags.get(folder_id):
                    raise ScanCanceled()
                if time.time() - t0 > SOFT_TIME_BUDGET_S:
                    prog["errors"].append("scan stopped: time budget exceeded (partial results kept)")
                    break
                current, depth = stack.pop()
                if depth > MAX_DEPTH:
                    continue
                prog["current"] = str(current)
                try:
                    entries = list(os.scandir(current))
                except (PermissionError, OSError) as e:
                    prog["errors"].append(f"cannot read {current}: {type(e).__name__}")
                    continue
                for entry in entries:
                    if self._cancel_flags.get(folder_id):
                        raise ScanCanceled()
                    prog["files_seen"] += 1
                    if prog["files_seen"] > MAX_FILES_PER_SCAN:
                        prog["errors"].append("scan stopped: file count cap reached (partial results kept)")
                        stack.clear()
                        break
                    try:
                        if entry.is_file(follow_symlinks=False):
                            if entry.name.lower().endswith(SUPPORTED_EXTENSIONS):
                                candidates.append(Path(entry.path))
                        elif entry.is_dir(follow_symlinks=False) and folder.get("recursive"):
                            # junctions/symlinked dirs: follow only if the REAL path is new
                            real = os.path.realpath(entry.path)
                            if real not in visited_real:
                                visited_real.add(real)
                                stack.append((Path(entry.path), depth + 1))
                    except OSError:
                        continue
        except ScanCanceled:
            self.db.exec("UPDATE model_folders SET status='canceled' WHERE id=?", (folder_id,))
            prog["status"] = "canceled"
            return prog

        # register candidates (zero-copy, dedup by canonical path; shards grouped)
        registered = 0
        skipped = 0
        try:
            for path in candidates:
                if self._cancel_flags.get(folder_id):
                    raise ScanCanceled()
                try:
                    outcome = self._register_candidate(path, folder_id)
                    if outcome:
                        registered += 1
                    else:
                        skipped += 1  # duplicate
                    prog["discovered"] = registered
                    emit({"stage": "found", "path": str(path)})
                except ScanCanceled:
                    raise
                except Exception as e:  # metadata errors must not kill the scan
                    prog["errors"].append(f"{path.name}: {type(e).__name__}")
                    self.db.exec(
                        """INSERT INTO model_artifacts(id,repo_id,revision,file_name,local_path,size_bytes,source,
                           artifact_kind,folder_id,availability,scan_status,added_at,notes)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                           ON CONFLICT(local_path) DO NOTHING""",
                        (uuid.uuid4().hex[:12], None, None, path.name, str(path),
                         path.stat().st_size if path.exists() else None, "discovered",
                         path.suffix.lower().lstrip("."), folder_id, "available", "metadata-error",
                         now_iso(), f"metadata unreadable: {type(e).__name__}"))
        except ScanCanceled:
            self.db.exec("UPDATE model_folders SET status='canceled' WHERE id=?", (folder_id,))
            prog["status"] = "canceled"
            return prog
        self.db.exec("UPDATE model_folders SET status='ok', last_scan=?, discovered=? WHERE id=?",
                     (now_iso(), registered, folder_id))
        prog["status"] = "done"
        prog["discovered"] = registered
        return prog

    def _register_candidate(self, path: Path, folder_id: str) -> dict[str, Any] | None:
        """Zero-copy registration. Returns None on duplicate path."""
        canonical = str(Path(path).resolve())
        if self.db.query("SELECT id FROM model_artifacts WHERE local_path=?", (canonical,)):
            return None
        kind = "ninfer" if path.suffix.lower() == ".ninfer" else "gguf"
        notes: dict[str, Any] = {}
        arch = quant = ctx = None
        is_moe = 0
        scan_status = "ok"
        if kind == "gguf":
            first_shard, shards = self._shard_group(path)
            canonical = str(first_shard.resolve())
            if self.db.query("SELECT id FROM model_artifacts WHERE local_path=?", (canonical,)):
                return None
            # Report the whole artifact's size, not just the first shard's.
            size = sum(s.stat().st_size for s in shards if s.is_file())
            declared = _declared_shard_count(first_shard)
            if len(shards) > 1 or (declared or 0) > 1:
                notes["shards"] = [str(s) for s in shards]
                notes["shard_count"] = len(shards)
                if declared and len(shards) != declared:
                    scan_status = "partial"
                    notes["shards_missing"] = declared - len(shards)
            try:
                # Every shard's tensor directory, merged; headers only — never weights.
                gg = read_metadata_shards(first_shard)
                summary = architecture_summary(gg.kv)
                split = expert_memory_split(gg)
                arch = summary["arch"]
                ctx = int(summary["context_length_train"]) if summary["context_length_train"] else None
                is_moe = 1 if summary["expert_count"] else 0
                quant = str(gg.kv.get("general.file_type")) if gg.kv.get("general.file_type") is not None else None
                notes.update(size_label=summary.get("general_size_label"), model_name=summary.get("general_name"),
                             experts=summary["expert_count"], tensor_bytes=split["total_bytes_est"])
            except GgufError as e:
                scan_status = "metadata-error"
                notes["metadata_error"] = str(e)[:200]
            # A vision projector is not a model: list it as an accessory, never as runnable.
            if artifact_role(arch, first_shard.name) == "mmproj":
                kind = "mmproj"
                notes["role"] = "vision projector: used beside a model for image input, not run on its own"
            path = first_shard
        else:
            size = path.stat().st_size
            try:
                manifest = read_ninfer_manifest(path)
                arch = manifest.get("model_type")
                quant = quant_label(manifest)
                ctx = manifest.get("context_train")
                is_moe = 1 if manifest.get("is_moe") else 0
                notes.update(name=manifest.get("name"), experts=manifest.get("n_routed_experts"),
                             components=manifest.get("components_present"),
                             expert_bytes=manifest["bytes"]["experts"], version=manifest["version"])
            except NinferManifestError as e:
                scan_status = "metadata-error"
                notes["metadata_error"] = str(e)[:200]
        aid = uuid.uuid4().hex[:12]
        self.db.exec(
            """INSERT INTO model_artifacts(id,repo_id,revision,file_name,local_path,size_bytes,sha256,source,
               artifact_kind,folder_id,availability,scan_status,added_at,notes,quant,arch,ctx_train,is_moe)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (aid, None, None, path.name, canonical, size, None, "discovered", kind, folder_id,
             "available", scan_status, now_iso(), None if not notes else json.dumps(notes),
             quant, arch, ctx, is_moe))
        return {"id": aid, "path": canonical}

    @staticmethod
    def _shard_group(path: Path) -> tuple[Path, list[Path]]:
        """If path is `X-00001-of-00003.gguf`, return (first_shard, [shards]) —
        preserving the complete artifact grouping without touching files."""
        import re
        m = re.match(r"^(.*?)(-\d{5})-of-(\d{5})\.gguf$", path.name, re.I)
        if not m:
            return path, [path]
        base, idx, total = m.group(1), m.group(2), int(m.group(3))
        if idx != "-00001":
            # a non-first shard was found directly: reconstruct the first shard path
            first = path.with_name(f"{base}-00001-of-{m.group(3)}.gguf")
            if first.is_file():
                path = first
        shards = []
        for i in range(1, total + 1):
            s = path.with_name(f"{base}-{i:05d}-of-{m.group(3)}.gguf")
            if s.is_file():
                shards.append(s)
        return path, shards or [path]

    # ---------------------------------------------------------- availability
    def refresh_availability(self) -> int:
        """Mark artifacts unavailable when their file is gone (e.g. disconnected
        drive) — records are NEVER deleted."""
        rows = self.db.query("SELECT id, local_path, availability FROM model_artifacts")
        changed = 0
        for r in rows:
            exists = Path(r["local_path"]).is_file()
            want = "available" if exists else "missing"
            if r["availability"] != want:
                self.db.exec("UPDATE model_artifacts SET availability=? WHERE id=?", (want, r["id"]))
                changed += 1
        return changed

    def lazy_hash(self, artifact_id: str) -> str | None:
        """Full sha256 only when identity verification is actually needed
        (expensive; never run during scans)."""
        rows = self.db.query("SELECT local_path, sha256 FROM model_artifacts WHERE id=?", (artifact_id,))
        if not rows:
            return None
        if rows[0]["sha256"]:
            return rows[0]["sha256"]
        p = Path(rows[0]["local_path"])
        if not p.is_file():
            return None
        import hashlib
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        self.db.exec("UPDATE model_artifacts SET sha256=? WHERE id=?", (h.hexdigest(), artifact_id))
        return h.hexdigest()
