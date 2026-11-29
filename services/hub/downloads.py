"""Download manager: resumable, pausable, checksum-verified downloads.

Uses the official hub URL scheme with Range requests; reports verified bytes.
State machine: queued -> running -> paused/done/error/canceled.

- Bytes are verified (SHA-256 when the hub publishes one) before the final
  path is published, and publishing never replaces an existing file.
- A download interrupted by a restart or a dropped connection resumes from
  the ``.part`` file; the already-downloaded prefix is re-hashed off the
  event loop so the control plane never freezes on a multi-GB file.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from ..control.db import DB, now_iso

log = logging.getLogger("nis.downloads")

CHUNK = 1 << 20  # 1 MiB
MAX_STALLED_ATTEMPTS = 8
HUB_RESOLVE = "https://huggingface.co/{repo_id}/resolve/{revision}/{file_name}"


def hub_url(repo_id: str, file_name: str, revision: str) -> str:
    from urllib.parse import quote
    return HUB_RESOLVE.format(repo_id=repo_id, revision=quote(revision, safe=""), file_name=quote(file_name))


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
        self.url: str | None = None
        self.actual_sha256: str | None = None
        self.status = "queued"
        self.bytes_done = 0
        self.error: str | None = None
        self._pause = asyncio.Event()
        self._pause.set()
        self._cancel = False
        self._task: asyncio.Task | None = None
        self._rate: list[tuple[float, int]] = []   # (time, bytes) samples for speed/ETA

    def pause(self) -> None:
        self._pause.clear()
        if self.status == "running":
            self.status = "pausing"

    def resume(self) -> None:
        self._pause.set()

    def cancel(self) -> None:
        self._cancel = True
        self._pause.set()

    def _rate_sample(self) -> None:
        now = time.monotonic()
        self._rate.append((now, self.bytes_done))
        self._rate = [s for s in self._rate if now - s[0] <= 8]

    def rate(self) -> tuple[float | None, float | None]:
        """(bytes per second, seconds remaining) over the last few seconds."""
        if len(self._rate) < 2:
            return None, None
        t0, b0 = self._rate[0]
        t1, b1 = self._rate[-1]
        dt = t1 - t0
        if dt < 0.5:
            return None, None
        speed = max(b1 - b0, 0) / dt
        eta = ((self.expected_size - self.bytes_done) / speed) if (speed > 0 and self.expected_size) else None
        return (round(speed, 1), round(eta, 1) if eta is not None else None)

    def snapshot(self) -> dict[str, Any]:
        speed, eta = self.rate() if self.status == "running" else (None, None)
        return {
            "id": self.id, "repo_id": self.repo_id, "file_name": self.file_name,
            "revision": self.revision, "dest_path": str(self.dest_path),
            "expected_size": self.expected_size, "bytes_done": self.bytes_done,
            "status": self.status, "error": self.error, "kind": self.kind,
            "progress": (self.bytes_done / self.expected_size) if self.expected_size else None,
            "bytes_per_second": speed, "eta_s": eta, "sha256": self.actual_sha256,
        }


class DownloadManager:
    def __init__(self, db: DB, models_dir: Path, on_finished: Callable[[DownloadJob], Any] | None = None):
        self.db = db
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, DownloadJob] = {}
        self.on_finished = on_finished
        self._disk_cache: tuple[float, dict[str, Any]] | None = None

    # -- persistence -------------------------------------------------------
    def _persist(self, j: DownloadJob) -> None:
        self.db.exec(
            """INSERT INTO downloads(id,repo_id,file_name,revision,dest_path,expected_size,status,bytes_done,error,started_at,finished_at,kind,sha256_expected)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET status=excluded.status, bytes_done=excluded.bytes_done,
                 error=excluded.error, finished_at=excluded.finished_at, sha256_expected=excluded.sha256_expected""",
            (j.id, j.repo_id, j.file_name, j.revision, str(j.dest_path), j.expected_size,
             j.status, j.bytes_done, j.error,
             now_iso() if j.status == "running" else None,
             now_iso() if j.status in ("done", "error", "canceled") else None, j.kind, j.sha256_expected))

    def restore(self) -> None:
        """Rebuild in-memory jobs for downloads interrupted by a restart.

        Rows that were in flight are marked paused and get a real job object, so
        the UI lists them and Resume actually restarts them from the ``.part``.
        """
        rows = self.db.query("SELECT * FROM downloads WHERE status IN ('running','queued','pausing','paused')")
        for row in rows:
            if row["status"] != "paused":
                self.db.exec("UPDATE downloads SET status='paused' WHERE id=?", (row["id"],))
            dest = Path(row["dest_path"])
            part = dest.with_suffix(dest.suffix + ".part")
            if not dest.is_file() and not part.is_file():
                self.db.exec("UPDATE downloads SET status='canceled', error='no partial file to resume from' WHERE id=?", (row["id"],))
                continue
            job = DownloadJob(row["id"], row["repo_id"], row["file_name"], row["revision"] or "main",
                              dest, row["expected_size"], row["kind"] or "gguf", row.get("sha256_expected"))
            job.url = hub_url(job.repo_id, job.file_name, job.revision)
            job.status = "paused"
            job.bytes_done = part.stat().st_size if part.is_file() else 0
            self.jobs[job.id] = job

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
        if base.resolve() not in dest.resolve().parents:
            raise ValueError("filename lies outside the repository folder")
        dest.parent.mkdir(parents=True, exist_ok=True)
        for active in self.jobs.values():
            if active.dest_path == dest and active._task and not active._task.done():
                raise ValueError("a download at this destination is already active")
        j = DownloadJob(job_id, repo_id, file_name, revision, dest, expected_size, kind,
                        sha256_expected, token)
        j.url = url
        self.jobs[job_id] = j
        self._persist(j)
        j._task = asyncio.get_running_loop().create_task(self._run(j))
        return j

    def start(self, j: DownloadJob) -> None:
        """(Re)start a paused, errored or restored job."""
        if j._task is not None and not j._task.done():
            return
        j._cancel = False
        j.error = None
        j.status = "queued"
        j._pause.set()
        j._task = asyncio.get_running_loop().create_task(self._run(j))

    @staticmethod
    def _hash_prefix(tmp: Path) -> tuple["hashlib._Hash", int]:
        """Hash the already-downloaded prefix so a resumed transfer verifies end to end."""
        sha = hashlib.sha256()
        pos = tmp.stat().st_size if tmp.is_file() else 0
        if pos:
            with tmp.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    sha.update(chunk)
        return sha, pos

    async def _wait_while_paused(self, j: DownloadJob) -> None:
        announced = False
        while not j._pause.is_set():
            if j._cancel:
                raise asyncio.CancelledError()
            if not announced:
                j.status, announced = "paused", True
                self._persist(j)
            await asyncio.sleep(0.25)

    async def _stream(self, j: DownloadJob, url: str, headers: dict, tmp: Path,
                      sha: "hashlib._Hash", pos: int) -> str:
        """Stream from ``pos``: 'complete', 'paused' (left mid-stream), or 'incomplete'.

        A server may honour a Range request with an empty body; the caller bounds
        how often that is retried so a dead endpoint can never spin forever.
        """
        COMPLETE, PAUSED, INCOMPLETE = "complete", "paused", "incomplete"
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=20, read=120, write=60, pool=20),
                                     follow_redirects=True) as client:
            probe = await client.head(url, headers={k: v for k, v in headers.items() if k != "range"})
            cl = probe.headers.get("content-length")
            if probe.is_success and cl and not j.expected_size:
                j.expected_size = int(cl)
            if pos and cl and pos == int(cl):
                j.bytes_done = pos
                return COMPLETE  # already complete
            if pos == j.expected_size and j.expected_size:
                j.bytes_done = pos
                return COMPLETE
            headers["range"] = f"bytes={pos}-"
            async with client.stream("GET", url, headers=headers) as r:
                if r.status_code not in (200, 206):
                    if r.status_code == 416 and pos and cl and pos == int(cl):
                        return COMPLETE
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                mode = "ab" if (r.status_code == 206 and pos) else "wb"
                j.bytes_done = pos if mode == "ab" else 0
                j.status = "running"
                self._persist(j)
                with tmp.open(mode) as f:
                    async for chunk in r.aiter_bytes(CHUNK):
                        if j._cancel:
                            raise asyncio.CancelledError()
                        if not j._pause.is_set():
                            # Drop the connection instead of holding it open for the whole pause;
                            # the caller re-enters from the bytes already on disk.
                            return PAUSED
                        await asyncio.to_thread(f.write, chunk)
                        j.bytes_done += len(chunk)
                        sha.update(chunk)
                        j._rate_sample()
                        if j.status == "pausing":
                            j.status = "running"
        return COMPLETE if (not j.expected_size or j.bytes_done >= j.expected_size) else INCOMPLETE

    async def _run(self, j: DownloadJob) -> None:
        url: str = getattr(j, "url", None) or hub_url(j.repo_id, j.file_name, j.revision)
        headers = {}
        if j.token:
            headers["authorization"] = f"Bearer {j.token}"
        tmp = j.dest_path.with_suffix(j.dest_path.suffix + ".part")
        stalled = 0
        try:
            j.status = "running"
            self._persist(j)
            while True:
                await self._wait_while_paused(j)
                j.status = "running"
                # Hashing a multi-GB .part inline would freeze every other request.
                sha, pos = await asyncio.to_thread(self._hash_prefix, tmp)
                progress_before = pos
                try:
                    outcome = await self._stream(j, url, dict(headers), tmp, sha, pos)
                except asyncio.CancelledError:
                    raise
                except httpx.HTTPError as e:
                    stalled = 0 if j.bytes_done > progress_before else stalled + 1
                    if stalled > MAX_STALLED_ATTEMPTS:
                        raise RuntimeError(f"download interrupted {stalled - 1} times without progress: "
                                           f"{type(e).__name__}") from e
                    log.info("download %s interrupted at %s bytes; resuming (attempt %d)",
                             j.id, j.bytes_done, stalled)
                    await asyncio.sleep(min(2 ** stalled, 20))
                    continue
                if outcome == "complete":
                    break
                if outcome == "paused":
                    continue               # the pause gate at the top of the loop waits for resume
                # The connection ended, or answered the range request with nothing, before the end.
                stalled = 0 if j.bytes_done > progress_before else stalled + 1
                if stalled > MAX_STALLED_ATTEMPTS:
                    raise RuntimeError(f"download stalled: no data received in {stalled - 1} attempts "
                                       f"({j.bytes_done}/{j.expected_size} bytes)")
                await asyncio.sleep(min(1.5 ** stalled, 5))
            if j.expected_size and j.bytes_done != j.expected_size:
                raise RuntimeError(f"incomplete transfer {j.bytes_done}/{j.expected_size}")
            digest = sha.hexdigest()
            if j.sha256_expected and j.sha256_expected != digest:
                raise RuntimeError(f"sha256 mismatch: expected {j.sha256_expected}, got {digest}")
            # Publish without replacing a file created while the download was in flight.
            if os.name == "nt":
                os.rename(tmp, j.dest_path)
            else:
                os.link(tmp, j.dest_path)
                tmp.unlink()
            j.actual_sha256 = digest
            j.status = "done"
            j._rate = []
            self._persist(j)
            self._disk_cache = None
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
        """Managed-folder totals, cached briefly (the UI polls this endpoint every second)."""
        if self._disk_cache and time.time() - self._disk_cache[0] < 30:
            return self._disk_cache[1]
        total = 0
        count = 0
        for pattern in ("*.gguf", "*.ninfer"):
            for p in self.models_dir.rglob(pattern):
                try:
                    total += p.stat().st_size
                    count += 1
                except OSError:
                    continue
        self._disk_cache = (time.time(), {"managed_models_dir": str(self.models_dir),
                                          "model_file_count": count, "model_bytes": total,
                                          "gguf_count": count, "gguf_bytes": total})
        return self._disk_cache[1]
