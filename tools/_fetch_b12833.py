"""Download the b12833 CUDA 12.4 candidate + cudart into the managed backend store."""
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "backend_store" / "llama.cpp" / "b12833"
URLS = [
    "https://github.com/ggml-org/llama.cpp/releases/download/b12833/llama-b12833-bin-win-cuda-12.4-x64.zip",
    "https://github.com/ggml-org/llama.cpp/releases/download/b12833/cudart-llama-bin-win-cuda-12.4-x64.zip",
]


def fetch(url: Path | str, dest: Path) -> None:
    print("downloading", url, flush=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(urllib.request.Request(str(url), headers={"User-Agent": "nis"}), timeout=120) as r, \
            open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        last = -1
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if abs(done - last) > (1 << 28):
                print(f"  {done/2**20:.0f} MiB / {total/2**20:.0f} MiB", flush=True)
                last = done
    tmp.rename(dest)
    print("sha256:", hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)


def main() -> int:
    STORE.mkdir(parents=True, exist_ok=True)
    server = None
    for url in URLS:
        dest = STORE / url.rsplit("/", 1)[-1]
        if dest.is_file() and dest.stat().st_size > (1 << 20):
            print("already downloaded:", dest.name)
        else:
            fetch(url, dest)
        with zipfile.ZipFile(dest) as z:
            names = z.namelist()
            server_in = [n for n in names if n.endswith("llama-server.exe")]
            print(f"  {dest.name}: {len(names)} files, server entries: {server_in}", flush=True)
            z.extractall(STORE)
            if server_in:
                extracted = STORE / server_in[0]
                if not extracted.is_file():
                    # some archives nest a directory
                    cands = list(STORE.rglob("llama-server.exe"))
                    extracted = cands[0] if cands else extracted
                server = extracted
    if server is None:
        server = next(STORE.rglob("llama-server.exe"))
    final = STORE / "bin" / "llama-server.exe"
    final.parent.mkdir(parents=True, exist_ok=True)
    if server.resolve() != final.resolve():
        shutil.move(str(server), str(final))
        # ensure sibling DLLs (cudart, ggml) sit beside the exe
        for dll in STORE.rglob("*.dll"):
            tgt = final.parent / dll.name
            if not tgt.is_file():
                shutil.move(str(dll), str(tgt))
    print("server:", final)
    r = subprocess_run_version(final)
    return 0 if r else 1


def subprocess_run_version(exe: Path) -> bool:
    import subprocess
    p = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=60)
    txt = (p.stdout + p.stderr).strip()
    print("version:", txt.splitlines()[0] if txt else "?")
    return "12833" in txt


if __name__ == "__main__":
    sys.exit(main())
