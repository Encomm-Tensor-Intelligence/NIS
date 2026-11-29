"""One-shot driver: download the Inkling artifact with NIS's verified downloader, run the
A/B/C cliff probe with hardware telemetry, and leave all evidence in reports/. Temporary
experiment driver for the authorized physical validation; safe to delete afterwards."""
import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO = "unsloth/Inkling-2-Mini-GGUF"
FILE = "Inkling-2-Mini-UD-IQ4_XS.gguf"
EXPECTED_SIZE = 15733756512


def full_sha(repo_id: str, filename: str) -> str | None:
    from services.hub.catalog import Catalog
    d = Catalog().model_detail(repo_id)
    for f in d.get("gguf_files") or []:
        if f.get("name") == filename:
            return f.get("lfs_sha256")
    return None


async def download() -> Path:
    from services.control.db import DB
    from services.hub.downloads import DownloadManager
    db = DB(ROOT / "data" / "experiment-download.sqlite3")
    models_dir = ROOT / "models"
    dm = DownloadManager(db, models_dir)
    sha = full_sha(REPO, FILE)
    print("published LFS sha256:", sha, flush=True)
    dest = models_dir / "unsloth__Inkling-2-Mini-GGUF" / FILE
    if dest.is_file() and dest.stat().st_size == EXPECTED_SIZE:
        print("already downloaded:", dest, flush=True)
        return dest
    job_id = "cliff-exp-01"
    j = dm.enqueue(job_id, REPO, FILE, expected_size=EXPECTED_SIZE,
                   sha256_expected=sha, dest_dir=models_dir)
    last = -1
    while not j._task.done():
        await asyncio.sleep(5)
        done = j.bytes_done or 0
        if abs(done - last) > (1 << 28):
            print(f"  {done/2**30:.2f} GiB / {EXPECTED_SIZE/2**30:.2f} GiB", flush=True)
            last = done
    if j.status != "done":
        raise RuntimeError(f"download {j.status}: {j.error}")
    print("download verified:", dest, "sha256", j.actual_sha256[:16], flush=True)
    return dest


def main() -> int:
    dest = asyncio.run(download())

    # Telemetry sampler: dedicated-VRAM and system-RAM every 500 ms while the probe runs.
    samples: list[dict] = []
    stop = threading.Event()

    def sampler() -> None:
        import psutil
        while not stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                used, total = out.stdout.strip().split("\n")[0].split(",")
                vm = psutil.virtual_memory()
                proc = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                procs = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
                samples.append({"t": round(time.time(), 1), "vram_used_mib": int(used),
                                "vram_total_mib": int(total),
                                "ram_used_mib": int((vm.total - vm.available) / 1048576),
                                "engine_gpu_entries": procs})
            except Exception as e:                    # a failed sample is skipped, never fatal
                samples.append({"t": round(time.time(), 1), "error": str(e)[:80]})
            stop.wait(0.5)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        rc = subprocess.call([sys.executable, str(ROOT / "tools" / "moe_cliff_probe.py"),
                              "--model", str(dest)])
    finally:
        stop.set()
        th.join(timeout=2)
    (ROOT / "reports" / "cliff-probe-hardware-telemetry.json").write_text(
        json.dumps({"model": str(dest), "samples": samples,
                    "peak_vram_used_mib": max((s.get("vram_used_mib", 0) for s in samples), default=None),
                    "peak_ram_used_mib": max((s.get("ram_used_mib", 0) for s in samples), default=None)},
                   indent=1), encoding="utf-8")
    print("telemetry samples:", len(samples), "-> reports/cliff-probe-hardware-telemetry.json")
    return rc


if __name__ == "__main__":
    sys.exit(main())
