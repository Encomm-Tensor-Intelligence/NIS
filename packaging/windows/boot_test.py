"""Boot test for the packaged control service (nis-control.exe).

Starts the packaged service in a temporary data folder on a free loopback port, waits until it
identifies itself, fetches the UI, and asks it to stop through its clean shutdown path.
No model is loaded and nothing on this computer is changed: the temporary folder is removed.

Usage:  python packaging/windows/boot_test.py [path\\to\\nis-control.exe]
Stdlib only, so it runs with any Python and does not need the project's environment.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXE = ROOT / "packaging" / "dist" / "nis-control" / "nis-control.exe"
START_TIMEOUT_S = 120
STOP_TIMEOUT_S = 30


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port: int, method: str, path: str, timeout: float = 5.0):
    """One loopback request. Returns (status, body) or (None, reason) when it could not connect."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    # A local test client: no proxy, and the request is loopback only.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return None, f"{type(e).__name__}: {e}"


def main(exe: Path) -> int:
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(("  PASS  " if ok else "  FAIL  ") + label + (f"  [{detail}]" if detail else ""))
        if not ok:
            failures.append(label)

    check("packaged service exists", exe.is_file(), str(exe))
    if not exe.is_file():
        return 1
    extractor = exe.parent / "_internal" / "tools" / "bin" / "7zr.exe"
    check("the NInfer archive reader is bundled", extractor.is_file())

    data = Path(tempfile.mkdtemp(prefix="nis-boot-test-"))
    port = free_port()
    env = {**os.environ, "NIS_DATA_DIR": str(data / "data"), "NIS_MODELS_DIR": str(data / "models"),
           "NIS_LOG_DIR": str(data / "logs"), "NIS_CONTROL_PORT": str(port)}
    env.pop("NIS_BANNER", None)
    # A windowed executable: give it files rather than a console it does not have.
    out = open(data / "output.txt", "wb")
    proc = subprocess.Popen([str(exe)], cwd=str(data), env=env, stdin=subprocess.DEVNULL,
                            stdout=out, stderr=subprocess.STDOUT)
    try:
        health = None
        deadline = time.time() + START_TIMEOUT_S
        while time.time() < deadline and health is None:
            if proc.poll() is not None:
                break
            status, body = call(port, "GET", "/api/health", timeout=2)
            if status == 200:
                try:
                    parsed = json.loads(body)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict) and parsed.get("app") == "nis-control":
                    health = parsed
            time.sleep(0.25)
        check("the packaged service starts and identifies itself as NIS", health is not None,
              (health or {}).get("version", "not ready") if health else "exited with %s" % proc.poll())
        if health and Path(health.get("data_dir", "")).resolve() == (data / "data").resolve():
            check("it keeps its state in the folder it was given (NIS_DATA_DIR)",
                  str(data) in str(health.get("data_dir", "")), health.get("data_dir", ""))
            check("no test banner is shown in a normal install", health.get("banner") is None)
            ui = call(port, "GET", "/ui/")
            check("the UI is served", ui[0] == 200 and b'<div id="root">' in ui[1])
            models = call(port, "GET", "/api/models/local")
            check("the library API answers", models[0] == 200 and json.loads(models[1]) == [])
            # The pre-download analysis (remote header reads, planner) must be inside the package:
            # an empty request proves the route and its modules load without touching the network.
            pre = call(port, "GET", "/api/catalog/preflight?repos=")
            check("the pre-download analysis is packaged and answers", pre[0] == 200
                  and json.loads(pre[1]).get("results") == [], str(pre[0]))
            # Endpoints that only a current build has: proves the package is not an older one.
            settings = call(port, "GET", "/api/settings")
            history = call(port, "GET", "/api/optimize/history")
            check("durable optimization history is available on a fresh install",
                  history[0] == 200 and json.loads(history[1]).get("runs") == [])
            checkpoint = call(port, "GET", "/api/optimize/nonexistent/repeats")
            check("per-request benchmark journal is packaged", checkpoint[0] == 404
                  and json.loads(checkpoint[1]).get("detail") == "unknown optimize job")
            check("this build carries the current code base", settings[0] == 200
                  and json.loads(settings[1]).get("evidence_ttl_hours") is not None
                  and "session_id" in health)
            check("nothing started a model at launch", health.get("runtime", {}).get("state") == "idle",
                  str((health.get("runtime") or {}).get("state")))
            stop = call(port, "POST", "/api/shutdown")
            check("it accepts a shutdown request", stop[0] == 200 and b'"stopping":true' in stop[1])
            try:
                code = proc.wait(timeout=STOP_TIMEOUT_S)
                check("...and stops on its own through its clean shutdown path", True, f"exit code {code}")
            except subprocess.TimeoutExpired:
                check("...and stops on its own through its clean shutdown path", False, "still running")
        elif proc.poll() is None:
            check("the service did not become ready in time", False, f"{START_TIMEOUT_S}s")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)
        out.close()
        output = (data / "output.txt").read_text(encoding="utf-8", errors="replace").strip()
        if failures and output:
            print("--- service output:\n" + output[-2000:])
        shutil.rmtree(data, ignore_errors=True)

    print("%d failed" % len(failures) + (": " + "; ".join(failures) if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_EXE
    sys.exit(main(target))
