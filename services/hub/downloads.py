"""Download manager: resumable, pausable, checksum-verified downloads.

Uses the official hub URL scheme with Range requests; reports verified bytes.
State machine: queued -> running -> paused/done/error/canceled.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Callable

import httpx

from ..control.db import DB, now_iso

log = logging.getLogger("nis.downloads")

CHUNK = 1 << 20  # 1 MiB


class DownloadJob:
    def __init__(self, id: str, repo_id: str, file_name: str, revision: str,
                 dest_path: Path, expected_size: int | None, kind: str = "gguf",
                 sha256_expected: str | None = None, token: str | None = None):
        self.id = id
        self.repo_id = repo_id
        self.file_name = file_name
        self.revision = revision
        self.dest_path = dest_path
        self.expected_size = expected_size
        self.kind = kind
        self.sha256_expected = sha256_expected
        self.token = token
        self.status = "queued"
        self.bytes_done = 0
        self.error: str | None = None
        self._pause = asyncio.Event()
        self._pause.set()
        self._cancel = False
        self._task: asyncio.Task | None = None

    def pause(self) -> None:
        self._pause.clear()
        if self.status == "running":
            self.status = "pausing"

    def resume(self) -> None:
        self._pause.set()

    def cancel(self) -> None:
        self._cancel = True
        self._pause.set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id, "repo_id": self.repo_id, "file_name": self.file_name,
            "revision": self.revision, "dest_path": str(self.dest_path),
            "expected_size": self.expected_size, "bytes_done": self.bytes_done,
            "status": self.status, "error": self.error, "kind": self.kind,
            "progress": (self.bytes_done / self.expected_size) if self.expected_size else None,
        }


class DownloadManager:
    def __init__(self, db: DB, models_dir: Path, on_finished: Callable[[DownloadJob], Any] | None = None):
        self.db = db
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, DownloadJob] = {}
        self.on_finished = on_finished

    # -- persistence -------------------------------------------------------
    def _persist(self, j: DownloadJob) -> None:
        self.db.exec(
            """INSERT INTO downloads(id,repo_id,file_name,revision,dest_path,expected_size,status,bytes_done,error,started_at,finished_at,kind)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET status=excluded.status, bytes_done=excluded.bytes_done,
                 error=excluded.error, finished_at=excluded.finished_at""",
            (j.id, j.repo_id, j.file_name, j.revision, str(j.dest_path), j.expected_size,
             j.status, j.bytes_done, j.error,
             now_iso() if j.status == "running" else None,
             now_iso() if j.status in ("done", "error", "canceled") else None, j.kind))

    def restore(self) -> None:
        """Mark interrupted downloads as paused so the UI can resume them."""
        for row in self.db.query("SELECT * FROM downloads WHERE status IN ('running','queued','pausing')"):
            self.db.exec("UPDATE downloads SET status='paused' WHERE id=?", (row["id"],))

    # -- operations --------------------------------------------------------
    def enqueue(self, job_id: str, repo_id: str, file_name: str, revision: str = "main",
                url: str | None = None, expected_size: int | None = None,
                kind: str = "gguf", sha256_expected: str | None = None,
                token: str | None = None, dest_dir: Path | None = None) -> DownloadJob:
        # repo-identity structure avoids collisions between similarly named files:
        # <dest>/<owner>__<repo-name>/<file>
        owner = repo_id.split("/")[0] if "/" in repo_id else "local"
        name = repo_id.split("/")[-1]
        base = (Path(dest_dir) if dest_dir else self.models_dir) / f"{owner}__{name}"
        base.mkdir(parents=True, exist_ok=True)
        dest = base / file_name
        j = DownloadJob(job_id, repo_id, file_name, revision, dest, expected_size, kind,
                        sha256_expected, token)
        j.url = url
        self.jobs[job_id] = j
        self._persist(j)
        j._task = asyncio.get_event_loop().create_task(self._run(j))
        return j

    async def _run(self, j: DownloadJob) -> None:
        url: str = getattr(j, "url", None)
        if not url:
            from huggingface_hub import HfApi
            api = HfApi()
            url = api.hf_hub_url(repo_id=j.repo_id, filename=j.file_name, revision=j.revision)
        headers = {}
        if j.token:
            headers["authorization"] = f"Bearer {j.token}"
        tmp = j.dest_path.with_suffix(j.dest_path.suffix + ".part")
        sha = hashlib.sha256()
        max_attempts = 8
        try:
            j.status = "running"
            self._persist(j)
            for attempt in range(max_attempts):
                sha = hashlib.sha256()
                # resume: hash the already-downloaded prefix, then stream the rest
                pos = tmp.stat().st_size if tmp.is_file() else 0
                if pos:
                    with tmp.open("rb") as f:
                        for chunk in iter(lambda: f.read(1 << 22), b""):
                            sha.update(chunk)
                async with httpx.AsyncClient(timeout=httpx.Timeout(connect=20, read=120, write=60, pool=20), follow_redirects=True) as client:
                    probe = await client.head(url, headers=headers)
                    cl = probe.headers.get("content-length")
                    if cl:
                        j.expected_size = int(cl)
                    if pos == j.expected_size and j.expected_size:
                        break  # file complete
                    headers["range"] = f"bytes={pos}-"
                    async with client.stream("GET", url, headers=headers) as r:
                        if r.status_code not in (200, 206):
                            if r.status_code == 416 and pos and cl and pos == int(cl):
                                break  # already complete
                            raise RuntimeError(f"HTTP {r.status_code} for {url}")
                        mode = "ab" if (r.status_code == 206 and pos) else "wb"
                        j.bytes_done = pos if mode == "ab" else 0
                        with tmp.open(mode) as f:
                            async for chunk in r.aiter_bytes(CHUNK):
                                while not j._pause.is_set() and not j._cancel:
                                    j.status = "paused"
                                    await asyncio.sleep(0.3)
                                if j._cancel:
                                    raise asyncio.CancelledError()
                                if j.status == "paused":
                                    j.status = "running"
                                f.write(chunk)
                                j.bytes_done += len(chunk)
                                sha.update(chunk)
                if j.expected_size and j.bytes_done >= j.expected_size:
                    break
                # connection dropped mid-stream: loop and resume from .part
                log.info("download %s interrupted at %s bytes; resuming (attempt %d)", j.id, j.bytes_done, attempt + 1)
                await asyncio.sleep(2)
            if j.expected_size and j.bytes_done != j.expected_size:
                raise RuntimeError(f"incomplete transfer {j.bytes_done}/{j.expected_size}")
            digest = sha.hexdigest()
            if j.sha256_expected and j.sha256_expected != digest:
                raise RuntimeError(f"sha256 mismatch: expected {j.sha256_expected}, got {digest}")
            # atomic rename
            if j.dest_path.exists():
                j.dest_path.unlink()
            tmp.rename(j.dest_path)
            j.status = "done"
            self._persist(j)
            if self.on_finished:
                try:
                    r = self.on_finished(j)
                    if asyncio.iscoroutine(r):
                        await r
                except Exception as e:  # never break download completion
                    log.warning("on_finished hook failed: %s", e)
        except asyncio.CancelledError:
            j.status = "canceled"
            self._persist(j)
        except Exception as e:
            j.status = "error"
            j.error = str(e)[:400]
            self._persist(j)
            log.warning("download %s failed: %s", j.id, e)

    def list(self) -> list[dict[str, Any]]:
        return [j.snapshot() for j in self.jobs.values()]

    def get(self, job_id: str) -> DownloadJob | None:
        return self.jobs.get(job_id)

    def disk_usage(self) -> dict[str, Any]:
        total = 0
        count = 0
        for p in self.models_dir.rglob("*.gguf"):
            total += p.stat().st_size
            count += 1
        return {"managed_models_dir": str(self.models_dir), "gguf_count": count, "gguf_bytes": total}
