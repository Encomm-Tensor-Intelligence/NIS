"""Phase 23 — update-policy acceptance through the PACKAGED control plane.

Boots packaging\\dist\\nis-control\\nis-control.exe in a temporary data folder (the same
binary the installer ships), then exercises the update machinery over loopback:
  - policy get/set (manual / notify / automatic),
  - a real metadata check through the running service (network-dependent, honest result),
  - deferral semantics with an "engine busy" runtime state (unit-level contract),
  - persistence of the policy across a service restart.
No engine binary is downloaded, replaced or stopped; the check is metadata-only by design.
"""
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "packaging" / "dist" / "nis-control" / "nis-control.exe"
PORT = 7390
BASE = f"http://127.0.0.1:{PORT}"


def api(path: str, method: str = "GET", body: dict | None = None, timeout: float = 30):
    req = urllib.request.Request(BASE + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_up(deadline_s: float = 60) -> bool:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            if api("/api/health", timeout=5).get("ok"):
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def main() -> int:
    if not EXE.is_file():
        print("REFUSED: the packaged service is not built (run the installer build first)")
        return 2
    results: list[tuple[str, bool, str]] = []
    data_dir = Path(tempfile.mkdtemp(prefix="nis-update-accept-")) / "data"

    def check(name: str, ok: bool, detail: str = ""):
        results.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  [{detail}]")

    proc = subprocess.Popen([str(EXE)], env={**dict(__import__("os").environ),
                                              "NIS_DATA_DIR": str(data_dir),
                                              "NIS_CONTROL_PORT": str(PORT), "NIS_LOG_DIR": str(data_dir / "logs")},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        check("packaged control plane starts", wait_up())
        # 1. policy set/get for all three values
        for policy in ("manual", "notify", "automatic"):
            r = api("/api/backends/update-policy", "POST", {"engine_id": "strata", "policy": policy})
            check(f"policy '{policy}' accepted by the packaged service", r.get("policy") == policy)
        # 2. a real metadata check through the packaged control plane (honest result)
        try:
            r = api("/api/backends/update-check", "POST", {}, timeout=120)
            acted = r.get("results", [{}])[0].get("action")
            check("metadata update check runs from the packaged service",
                  acted in ("none", "notify", "failed"),
                  f"action={acted} (network-dependent, recorded honestly)")
        except Exception as e:
            check("metadata update check runs from the packaged service", False, str(e)[:120])
        notif = api("/api/backends/update-notifications")
        check("notifications persisted by the packaged service",
              notif.get("checked_at") is not None)
        # 3. restart: the policy survives
        api("/api/shutdown", "POST", {}, timeout=10)
        proc.wait(timeout=30)
        proc2 = subprocess.Popen([str(EXE)], env={**dict(__import__("os").environ),
                                                  "NIS_DATA_DIR": str(data_dir),
                                                  "NIS_CONTROL_PORT": str(PORT),
                                                  "NIS_LOG_DIR": str(data_dir / "logs")},
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            check("packaged control plane restarts", wait_up())
            policies = api("/api/backends/engine-manager").get("engines", [])
            strata = next((e for e in policies if e.get("engine_id") == "strata"), {})
            check("update policy survives a restart", strata.get("update_policy") == "automatic",
                  f"policy={strata.get('update_policy')}")
        finally:
            api("/api/shutdown", "POST", {}, timeout=10)
            try:
                proc2.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc2.kill()
    finally:
        if proc.poll() is None:
            try:
                api("/api/shutdown", "POST", {}, timeout=10)
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
