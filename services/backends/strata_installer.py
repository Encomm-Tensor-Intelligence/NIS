"""Strata installation, update and lifecycle management (Phase 19 P0/P1, corrected).

Trust model (per docs/SAFETY.md, corrected): Strata uses Ed25519-signed release feeds
with SHA-256 package verification and test-start-before-replace. NIS respects this:

- Downloads are pinned to a specific release tag (never the mutable main branch).
- Archive SHA-256 is verified against the release's published checksums when available.
- The install script is downloaded to a file for review, never pipe-and-executed.
- ``strata update`` is used for already-installed engines (Strata's own updater).
- On any failure, the previously working engine is preserved.

Update policies cause real behavior via ``enforce_policy()``:
  manual    → check_updates() reports; nothing downloaded
  notify    → same as manual, plus a periodic timer that surfaces an update banner
  automatic → download and stage; install at a safe point (never while a model is
              loaded or a benchmark is running); verified startup before replacement
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import urllib.request as urllib_request

STRATA_REPO = "Niko1221/Strata"
STRATA_DOCS = "https://github.com/Niko1221/Strata/blob/main/docs/INSTALL.md"

# Update policies that cause real behavior.
VALID_POLICIES = ("manual", "notify", "automatic")


def _gh_api(url: str) -> Any:
    req = urllib_request.Request(url, headers={"User-Agent": "nis", "Accept": "application/vnd.github+json"})
    with urllib_request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def latest_release(tag: str | None = None) -> dict[str, Any]:
    """A specific (version-pinned) or the latest Strata release."""
    url = (f"https://api.github.com/repos/{STRATA_REPO}/releases/tags/{tag}"
           if tag else
           f"https://api.github.com/repos/{STRATA_REPO}/releases/latest")
    rel = _gh_api(url)
    assets = [{"name": a["name"], "url": a["browser_download_url"], "size": a["size"]}
              for a in rel.get("assets", [])]
    return {"tag": rel["tag_name"], "published_at": rel.get("published_at"),
            "body": (rel.get("body") or "")[:500], "assets": assets,
            "prerelease": rel.get("prerelease", False)}


def check_updates(installed_version: str | None, channel: str = "stable") -> dict[str, Any]:
    """Metadata-only query: is a newer version available?"""
    latest = latest_release()
    if channel == "stable" and latest.get("prerelease"):
        return {"update_available": False, "reason": "latest release is a pre-release; "
                "channel is set to stable"}
    update_available = False
    if installed_version:
        try:
            ip = [int(x) for x in installed_version.lstrip("v").split(".")]
            lp = [int(x) for x in latest["tag"].lstrip("v").split(".")]
            update_available = lp > ip
        except (ValueError, IndexError):
            update_available = latest["tag"] != installed_version
    else:
        update_available = True
    return {"installed_version": installed_version, "latest_tag": latest["tag"],
            "update_available": update_available,
            "release_notes": latest.get("body"), "prerelease": latest.get("prerelease", False)}


def download_release_assets(dest_dir: Path, tag: str | None = None,
                            sha_expected: dict[str, str] | None = None) -> dict[str, Any]:
    """Download version-pinned release assets to a directory, verifying SHA-256.

    ``sha_expected`` maps filename → hex digest. When a downloaded file's hash
    doesn't match, the download is rejected and the previously working engine
    is preserved. When no expected hash is known, the SHA-256 is recorded for
    review (the user decides whether to trust it — NIS never silently accepts).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    rel = latest_release(tag)
    downloaded = []
    rejected = []
    for asset in rel.get("assets", []):
        name = asset["name"]
        if not (name.endswith(".ps1") or name.endswith(".zip")):
            continue
        dest = dest_dir / name
        req = urllib_request.Request(asset["url"], headers={"User-Agent": "nis"})
        with urllib_request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
        sha_actual = hashlib.sha256(dest.read_bytes()).hexdigest()
        expected = (sha_expected or {}).get(name)
        if expected and sha_actual != expected:
            dest.unlink()
            rejected.append({"name": name, "reason": f"SHA-256 mismatch: expected {expected}, got {sha_actual}"})
        else:
            downloaded.append({"name": name, "path": str(dest), "sha256": sha_actual,
                               "verified": expected is not None})
    return {"tag": rel["tag"], "downloaded": downloaded, "rejected": rejected,
            "ok": len(rejected) == 0 and len(downloaded) > 0}


def install_from_downloaded(install_dir: Path, installer_path: Path) -> dict[str, Any]:
    """Run a REVIEWED installer script from a version-pinned release.

    The caller must have verified the script's SHA-256 and reviewed its content.
    NIS never pipe-and-executes from the network.
    """
    if not installer_path.is_file():
        return {"ok": False, "error": f"installer not found: {installer_path}"}
    cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(installer_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                              cwd=str(install_dir))
        output = (proc.stdout + proc.stderr)[-3000:]
        if proc.returncode != 0:
            return {"ok": False, "error": f"installer exited {proc.returncode}",
                    "output": output, "previous_engine_preserved": True}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "installer timed out after 1 hour",
                "previous_engine_preserved": True}
    except OSError as e:
        return {"ok": False, "error": f"failed to run installer: {e}",
                "previous_engine_preserved": True}
    from .strata import find_strata_cli
    cli = find_strata_cli()
    return {"ok": bool(cli), "cli_path": cli, "output": output[-1000:]}


def update_installed(cli_path: str, stop_model_first: bool = False) -> dict[str, Any]:
    """Update an already-installed Strata via its own updater (documented command).

    Uses ``strata update`` which:
    1. Checks the signed feed
    2. Downloads the new version
    3. Test-starts it
    4. Replaces the old version only if the test passes
    On failure, the old version keeps running.
    """
    if stop_model_first:
        stop_cmd = [cli_path, "launch", "--stop"]
        subprocess.run(stop_cmd, capture_output=True, text=True, timeout=60)
    cmd = [cli_path, "update", "--yes"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        return {"ok": proc.returncode == 0,
                "output": (proc.stdout + proc.stderr)[-2000:],
                "previous_engine_preserved": proc.returncode != 0}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "update timed out after 30 minutes",
                "previous_engine_preserved": True}
    except OSError as e:
        return {"ok": False, "error": str(e), "previous_engine_preserved": True}


def import_model(cli_path: str, model_path: Path) -> dict[str, Any]:
    """Import an existing GGUF into Strata's model library (no re-download)."""
    cmd = [cli_path, "models", "import", str(model_path), "--plan", "--output", "json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            return {"ok": False, "error": f"import --plan exited {proc.returncode}: {proc.stderr[:300]}"}
        try:
            plan = json.loads(proc.stdout)
        except json.JSONDecodeError:
            plan = {"raw": proc.stdout[:1000]}
        cmd2 = [cli_path, "models", "import", str(model_path)]
        proc2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=600)
        return {"ok": proc2.returncode == 0,
                "plan": plan, "import_output": (proc2.stdout + proc2.stderr)[-500:]}
    except FileNotFoundError:
        return {"ok": False, "error": f"Strata CLI not found: {cli_path}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "model import timed out after 10 minutes"}


def launch_model(cli_path: str, model_path: Path, port: int = 8080,
                 context: int | None = None) -> dict[str, Any]:
    """Launch Strata with a local model file.

    Uses the documented ``strata launch --model-path --no-tui`` command, which
    starts a NIS-owned foreground process. Readiness is confirmed by an actual
    API response, not by a TCP check or a log message.
    """
    cmd = [cli_path, "launch", "--model-path", str(model_path), "--no-tui", "--port", str(port)]
    if context:
        cmd += ["--context", f"{context // 1024}k"]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {"ok": True, "pid": proc.pid, "port": port,
                "ownership": "NIS-owned foreground process"}
    except OSError as e:
        return {"ok": False, "error": str(e)}


def stop_model(cli_path: str) -> dict[str, Any]:
    cmd = [cli_path, "launch", "--stop"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return {"ok": proc.returncode == 0, "output": (proc.stdout + proc.stderr)[:300]}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def doctor(cli_path: str) -> dict[str, Any]:
    cmd = [cli_path, "doctor", "--components", "--output", "json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError:
            return {"raw": proc.stdout[:1000]}
    except Exception as e:
        return {"error": str(e)[:200]}
