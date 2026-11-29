"""Installer qualification: install the built installer the way a user's machine would, run
the installed app, check it, shut it down, uninstall it, and verify nothing is left behind.

    .venv\\Scripts\\python packaging\\windows\\install_qualification.py <path-to-setup.exe>

Run in a disposable Windows user session. NSIS creates ordinary per-user registry and shortcut entries.
The application uses a scratch data directory. A sentinel models an externally owned file.
Only the desktop child started here is eligible for cleanup.
The native folder *dialog* needs a person at the screen and is not exercised here.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

PRODUCT = "NEXUS Inference Studio"
# The desktop shell keeps its binary name (the product name is only the display name).
APP_EXE = "nis-desktop.exe"
SIDECAR = "nis-control.exe"
PORT = int(os.environ.get("NIS_CONTROL_PORT", "7331"))

results: list[tuple[bool, str, str]] = []


def check(label: str, ok: bool, detail: str = "") -> bool:
    results.append((bool(ok), label, detail))
    print(("  PASS  " if ok else "  FAIL  ") + label + (f"  [{detail}]" if detail else ""), flush=True)
    return bool(ok)


def call(path: str, method: str = "GET", body: dict | None = None, timeout: float = 10.0):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:                                   # connection refused, timeout
        return None, str(e).encode()


def owns_service(health: dict | None, data: Path) -> bool:
    return bool(health and health.get("app") == "nis-control" and health.get("session_id")
                and health.get("data_dir") and Path(health["data_dir"]).resolve() == data.resolve())


def powershell(script: str) -> str:
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                          timeout=120).stdout.strip()


def uninstall_entries() -> list[dict]:
    out = powershell(
        "$keys = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*',"
        "'HKLM:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*',"
        "'HKLM:\\Software\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*';"
        "@(Get-ItemProperty $keys -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -eq "
        f"'{PRODUCT}' }}) | ForEach-Object {{ $_.PSPath -replace 'Microsoft.PowerShell.Core\\\\Registry::', '' }}")
    return [line for line in out.splitlines() if line.strip()]


def entry_field(key: str, field: str) -> str | None:
    out = powershell(f"(Get-ItemProperty -Path ('Registry::' + '{key}') -ErrorAction SilentlyContinue).{field}")
    return out.strip().strip('"') or None


def shortcuts() -> list[str]:
    out = powershell(
        "$dirs = @(\"$env:APPDATA\\Microsoft\\Windows\\Start Menu\\Programs\", \"$env:USERPROFILE\\Desktop\");"
        "@(Get-ChildItem $dirs -Recurse -Depth 1 -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "
        f"'*{PRODUCT.split()[0]} Inference*' }} | ForEach-Object {{ $_.FullName }})")
    return [line for line in out.splitlines() if line.strip()]


def process_named(name: str) -> list[int]:
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"], capture_output=True,
                         text=True, timeout=30).stdout
    pids = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) > 1 and parts[0].lower() == name.lower():
            pids.append(int(parts[1]))
    return pids


def wait_until(fn, timeout: float, interval: float = 0.5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        v = fn()
        if v:
            return v
        time.sleep(interval)
    return None


def run_uninstaller(un: Path, root: Path) -> bool:
    """Start the silent uninstaller and wait for the program folder to disappear (one retry).

    The Tauri uninstaller re-launches a copy of itself and returns at once, so it is
    started rather than waited on. No compatibility variables: the installer is per-user.
    """
    for _ in range(2):
        subprocess.Popen([str(un), "/S"], cwd=str(root))
        if wait_until(lambda: not un.parent.exists(), 180):
            return True
        if not un.is_file():
            return bool(wait_until(lambda: not un.parent.exists(), 60))
        time.sleep(3)
    return not un.parent.exists()


def main(installer: Path) -> int:
    print(f"Installer qualification: {installer}")
    if not installer.is_file():
        check("installer exists", False, str(installer))
        return 1
    before = uninstall_entries()
    if before or process_named(APP_EXE) or process_named(SIDECAR):
        print("  REFUSED  use a clean session without an installed or running NIS.")
        return 2
    shortcut_before = set(shortcuts())
    root = Path(tempfile.mkdtemp(prefix="nis-qual-"))
    install_dir, data_dir = root / "app", root / "data"
    app = install_dir / APP_EXE
    child = None
    sentinel = root / "library" / "user-owned.txt"
    sentinel.parent.mkdir()
    sentinel.write_bytes(b"existing user file")
    try:
        # ---- install (silent, into the temporary folder; /D must come last and unquoted)
        proc = subprocess.run([str(installer), "/S", f"/D={install_dir}"], capture_output=True, timeout=600)
        wait_until(lambda: app.is_file() and (install_dir / "uninstall.exe").is_file(), 120)
        check("installer runs silently and finishes", proc.returncode == 0, f"exit code {proc.returncode}")
        check("the app is installed where asked", app.is_file(), str(install_dir))
        check("its control service is installed beside it", (install_dir / SIDECAR).is_file())
        check("the service is a self-contained package (its Python runtime is inside)",
              (install_dir / "_internal").is_dir() or (install_dir / "python312.dll").is_file())
        after = uninstall_entries()
        check("the installer registers an uninstall entry", len(after) == 1, "; ".join(after) or "none")
        if after:
            loc = entry_field(after[0], "InstallLocation") or ""
            check("the entry points at the install folder",
                  bool(loc) and Path(loc).resolve() == install_dir.resolve(), loc or "no InstallLocation")
            check("the entry names the version", entry_field(after[0], "DisplayVersion") == "1.0.0",
                  str(entry_field(after[0], "DisplayVersion")))
        new_shortcuts = set(shortcuts()) - shortcut_before
        check("a Start Menu shortcut is created", bool(new_shortcuts), "; ".join(sorted(new_shortcuts))[:120])

        # ---- launch with a scratch data folder
        env = {**os.environ, "NIS_DATA_DIR": str(data_dir)}
        child = subprocess.Popen([str(app)], env=env, cwd=str(install_dir))
        health = wait_until(lambda: (lambda s, b: json.loads(b) if s == 200 else None)(*call("/api/health", timeout=3)),
                            120)
        if not check("the installed app starts its own scratch service", owns_service(health, data_dir)):
            return 1
        if health:
            check("the service identifies itself as NIS", health.get("app") == "nis-control", str(health.get("app")))
            check("the UI is served by the installed app",
                  call("/ui/")[0] == 200 and b'<div id="root">' in call("/ui/")[1])
            scanned = wait_until(lambda: call("/api/hardware")[1] not in (None, b'') and
                                 json.loads(call("/api/hardware")[1] or b"{}").get("scanned"), 120)
            hw = json.loads(call("/api/hardware")[1] or b"{}")
            check("hardware is discovered", bool(scanned), f"{(hw.get('gpus') or [{}])[0].get('name', 'no GPU')}; "
                  f"RAM {hw.get('ram_total_mib')} MiB; fingerprint {str(hw.get('fingerprint'))[:10]}")
            check("the memory configuration is detected", bool(hw.get("ram_bus_peak_gbps")),
                  str(hw.get("ram_bus_peak_provenance"))[:70])
            check("no model is started by the app itself", health.get("runtime", {}).get("state") == "idle",
                  str(health.get("runtime", {}).get("state")))
            models = json.loads(call("/api/models/local")[1] or b"null")
            check("the model library answers (empty on a fresh install)", models == [], str(models)[:80])

            # settings persist across requests (and so across restarts: they live in the data folder)
            call("/api/settings", "POST", {"evidence_ttl_hours": 5})
            saved = json.loads(call("/api/settings")[1] or b"{}")
            check("settings persist", saved.get("evidence_ttl_hours") == 5, str(saved.get("evidence_ttl_hours")))
            call("/api/settings", "POST", {"evidence_ttl_hours": 24})

            # a library folder can be added, listed and removed through the installed app
            folder = root / "library"
            folder.mkdir(exist_ok=True)
            status, body = call("/api/library/folders", "POST", {"path": str(folder)})
            added = json.loads(body or b"{}").get("folder", {})
            check("a library folder can be added", status == 200 and bool(added.get("id")), str(body)[:90])
            listed = json.loads(call("/api/library/folders")[1] or b"{}")
            check("it is listed", any(f.get("path") == str(folder) for f in (listed.get("folders") or [])))
            if added.get("id"):
                check("and can be removed", call(f"/api/library/folders/{added['id']}", "DELETE")[0] == 200)

            # live Hugging Face search through the installed, packaged service
            status, body = call("/api/catalog/search?q=qwen3&limit=5", timeout=60)
            found = json.loads(body or b"{}").get("results", []) if status == 200 else []
            check("Hugging Face search works from the installed app", len(found) > 0,
                  f"{len(found)} results" if status == 200 else f"HTTP {status}")

            # the pre-download analysis is in the package and answers
            status, body = call("/api/catalog/preflight?repos=", timeout=30)
            check("the pre-download analysis is available", status == 200 and json.loads(body).get("results") == [],
                  str(status))
            status, body = call("/api/prediction/validation", timeout=60)
            report = json.loads(body or b"{}")
            check("the prediction-accuracy report is available", status == 200 and report.get("stage") == "VALIDATION",
                  str(report.get("status")))

            # ---- clean shutdown through the app's own path
            status, _ = call("/api/shutdown", "POST")
            check("the service accepts a shutdown request", status == 200)
            gone = wait_until(lambda: not process_named(SIDECAR), 60)
            check("the service stops on its own", bool(gone))
            if child.poll() is None:
                subprocess.run(["taskkill", "/PID", str(child.pid)], capture_output=True, timeout=30)
            check("closing the app ends it", bool(wait_until(lambda: child.poll() is not None, 60)))
            if child.poll() is None:
                child.kill()
                child.wait(timeout=30)
        else:
            log = data_dir / "logs" / "control-service-output.log"
            print("      service output log:", log.read_text(errors="replace")[-600:] if log.is_file() else "none")

        # ---- uninstall, once the app is completely gone (the uninstaller will not remove a
        # program whose files are still held)
        un = install_dir / "uninstall.exe"
        wait_until(lambda: not (process_named(SIDECAR) + process_named(APP_EXE)), 60)
        time.sleep(3)
        if un.is_file():
            run_uninstaller(un, root)
        check("uninstalling removes the program folder", not install_dir.exists(), str(install_dir))
        left = [p for p in (process_named(SIDECAR) + process_named(APP_EXE))]
        check("no NIS process is left running", not left, str(left))
        check("the uninstall entry is removed", uninstall_entries() == [], "; ".join(uninstall_entries()))
        check("the shortcut is removed", not (set(shortcuts()) - shortcut_before),
              "; ".join(sorted(set(shortcuts()) - shortcut_before))[:120])
    finally:
        # Whatever happened above, the test installation is taken off this machine again.
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        un = install_dir / "uninstall.exe"
        if un.is_file():
            try:
                run_uninstaller(un, root)
            except Exception as e:                                   # noqa: BLE001
                print("      uninstaller did not run in cleanup:", e)
    check("uninstall preserves an externally owned library file",
          sentinel.is_file() and sentinel.read_bytes() == b"existing user file")
    check("uninstall preserves the scratch user database", (data_dir / "nis.sqlite3").is_file())
    shutil.rmtree(root, ignore_errors=True)                    # the test leaves no scratch folder either
    failed = [r for r in results if not r[0]]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    for _, label, detail in failed:
        print(f"  FAILED: {label}  {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1])))
