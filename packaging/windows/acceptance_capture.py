r"""Acceptance evidence capture — run this after any manual acceptance step.

    .venv\Scripts\python packaging\windows\acceptance_capture.py <step-label> [artifact] [job_id]

Example:
    .venv\Scripts\python packaging\windows\acceptance_capture.py step3-optimize fdc0d29ea238 <job_id>

Read-only. Pulls, for the running NIS (default http://127.0.0.1:7331, override with
NIS_CONTROL_URL): health, session identity, hardware, the model card, the optimization
history, one job's record and its per-repeat pages, the saved profiles, the benchmark rows
for the artifact, and the full diagnostics export — into a timestamped folder under
`reports\acceptance\`. Optionally copies the live SQLite database (use `--db` with the data
directory) so any later question can be answered from the exact state at capture time.

If a step fails, run this once; the folder is the complete evidence for the report.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

BASE = os.environ.get("NIS_CONTROL_URL", "http://127.0.0.1:7331")


def get(path: str, timeout: float = 30.0):
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:                                   # noqa: BLE001
        return None, str(e).encode()


def save(folder: Path, name: str, status, body: bytes) -> None:
    (folder / f"{name}.json").write_bytes(body if body.strip().startswith((b"{", b"[")) else
                                           json.dumps({"status": status, "body": body.decode(errors="replace")}).encode())
    print(f"  captured {name}  [{status}]")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    db_dir = Path(sys.argv[sys.argv.index("--db") + 1]) if "--db" in sys.argv else None
    step = args[0] if args else "unlabeled"
    artifact = args[1] if len(args) > 1 else None
    job_id = args[2] if len(args) > 2 else None

    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = Path(__file__).resolve().parents[2] / "reports" / "acceptance" / f"{stamp}-{step}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"capture folder: {folder}")

    status, body = get("/api/health")
    save(folder, "health", status, body)
    save(folder, "hardware", *get("/api/hardware"))
    save(folder, "models", *get("/api/models/local"))
    save(folder, "optimize-history", *get("/api/optimize/history?limit=50"))
    save(folder, "profiles", *get("/api/profiles"))
    save(folder, "diagnostics-export", *get("/api/diagnostics/export", timeout=60))
    if artifact:
        save(folder, f"model-{artifact}-compat", *get(f"/api/models/{artifact}/compat"))
        save(folder, f"artifact-benchmarks", *get(f"/api/benchmarks?artifact_id={artifact}"))
    if job_id:
        save(folder, f"optimize-job-{job_id}", *get(f"/api/optimize/{job_id}"))
        offset, page = 0, 0
        while page < 20:                                     # page through per-repeat evidence
            status, body = get(f"/api/optimize/{job_id}/repeats?offset={offset}&limit=100")
            save(folder, f"optimize-job-{job_id}-repeats-{page}", status, body)
            try:
                got = json.loads(body).get("repeats", [])
            except ValueError:
                break
            if not got:
                break
            offset += len(got)
            page += 1
    if db_dir:
        for name in ("nis.sqlite3", "nis.sqlite3-wal", "nis.sqlite3-shm"):
            src = db_dir / name
            if src.is_file():
                shutil.copy2(src, folder / f"db-{name}")
                print(f"  captured db-{name}")
    (folder / "captured-at.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    print("done. attach this folder to the acceptance report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
