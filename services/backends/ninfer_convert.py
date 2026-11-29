"""NInfer GGUF conversion orchestration (upstream-documented pathway).

Source of truth: ninfer-all docs/weight-conversion.md and tools/convert/__main__.py
at the pinned commit below (fetched 2026-11-23):
  python -m tools.convert --model <checkpoint dir with config.json/tokenizer/
      chat_template.jinja/generation_config.json> --recipe inkling2_gguf
      --components text --source gguf=<llama.cpp GGUF> --device cpu --out <out>.ninfer
Validated afterwards with: python -m tools.artifact.inspect <out> --json

Verified against that source: ``--device`` defaults to *cuda* upstream, so the
CPU conversion must pass ``--device cpu`` explicitly; the converter reads GGUF
with its own parser and needs only Python 3.11, PyTorch and NumPy (no `gguf`
package); upstream ships no requirements file, so the resolved versions are
recorded in the provenance instead of assumed.

Design contract:
- Explicit user trigger only (endpoint / Auto Optimize prepare step) — never at launch.
- Pinned source checkout (zipball at the release commit) in a configurable dir.
- Managed Python 3.11 venv (upstream requirement) with torch/numpy.
- CPU conversion. Original GGUF untouched. Output to a configurable cache dir.
  Existing compatible conversions are reused (by source hash in the provenance
  record). Output files are never overwritten (upstream rule).
- Conversion is gated by documented recipes; every other architecture reports
  UNAVAILABLE with the known-recipes list instead of pretending support.

This module builds the plan/commands and runs them as background jobs; tests
mock execution. No conversion is started implicitly.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Callable

from ..control.db import DB, now_iso

log = logging.getLogger("nis.convert")

PINNED_COMMIT = "719119a271ed76db81fe7c82e0c599464dd322db"  # release 2026-11-22.5
PINNED_RELEASE = "2026-11-22.5"
SOURCE_ZIPBALL = f"https://github.com/iamwavecut/ninfer-all/zipball/{PINNED_COMMIT}"
BASE_CHECKPOINT_REPO = "thinkingmachines/Inkling-2-Mini"  # config/tokenizer source (inkling2 recipe)
CHECKPOINT_FILES = ["config.json", "chat_template.jinja", "generation_config.json"]
# Converter dependencies at the pinned commit (docs/weight-conversion.md: Python 3.11, PyTorch, NumPy).
CONVERTER_PACKAGES = ["torch", "numpy"]

# recipes documented upstream (docs/weight-conversion.md)
KNOWN_RECIPES: dict[str, dict[str, Any]] = {
    "inkling2_loop": {"recipe": "inkling2_gguf", "checkpoint_repo": BASE_CHECKPOINT_REPO,
                      "components": "text"},
    "inkling2": {"recipe": "inkling2_gguf", "checkpoint_repo": BASE_CHECKPOINT_REPO,
                 "components": "text"},
    "qwen3_6": {"recipe": "qwen3_6_27b", "checkpoint_repo": None,  # user supplies checkpoint
                "components": "text,vision,mtp"},
}
SUPPORTED_GGUF_TYPES_DOC = [
    "Q8_0", "Q2_0", "Q4_0", "Q5_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
]

STAGES = ["source-checkout", "venv", "dependencies", "checkpoint-files", "convert", "validate", "register"]
CONVERT_TIMEOUT_S = 86400
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ConvertError(RuntimeError):
    pass


class ConvertCanceled(ConvertError):
    pass


def recipe_for(arch: str | None) -> dict[str, Any] | None:
    """Documented recipe for an architecture, else None (never pretend support)."""
    if not arch:
        return None
    for key, spec in KNOWN_RECIPES.items():
        if arch.lower().startswith(key.lower()):
            return spec
    return None


def build_convert_command(python_exe: str, source_dir: Path, gguf_path: Path,
                          checkpoint_dir: Path, out_path: Path,
                          recipe: str, components: str = "text",
                          device: str = "cpu") -> list[str]:
    """The exact documented invocation (argument array — no shell)."""
    return [
        python_exe, "-m", "tools.convert",
        "--model", str(checkpoint_dir),
        "--recipe", recipe,
        "--components", components,
        "--source", f"gguf={gguf_path}",
        "--device", device,
        "--out", str(out_path),
    ]


def validate_command(python_exe: str, source_dir: Path, artifact: Path) -> list[str]:
    return [python_exe, "-m", "tools.artifact.inspect", str(artifact), "--json"]


def conversion_disk_need_bytes(gguf_path: Path) -> int:
    """Output is a single artifact of roughly the source payload; keep 1.3x headroom."""
    try:
        return int(gguf_path.stat().st_size * 1.3)
    except OSError:
        return 0


def find_python_311() -> str | None:
    """Interpreter for the managed venv: any CPython 3.11 this machine has — the
    `py` launcher's default 3.11, any other registered 3.11 (e.g. a uv-managed
    one), or this process when it already is an unpackaged 3.11. A frozen NIS
    executable is never used as a base interpreter (it is not Python)."""
    try:
        out = subprocess.run(["py", "-3.11", "-c", "import sys;print(sys.executable)"],
                             capture_output=True, text=True, timeout=20)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    try:
        listing = subprocess.run(["py", "-0p"], capture_output=True, text=True, timeout=20).stdout
        for line in listing.splitlines():
            m = re.match(r"\s*-V:[^\s]*3\.11[^\s]*\s+\*?\s*(.+)$", line)
            if m and Path(m[1].strip()).is_file():
                return m[1].strip()
    except Exception:
        pass
    if not getattr(sys, "frozen", False) and sys.version_info[:2] == (3, 11):
        return sys.executable
    return None


def safe_extract_zip(archive: Path, dest: Path) -> None:
    """Extract a zip, refusing any entry that would land outside ``dest``."""
    base = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (dest / member.filename).resolve()
            if base != target and base not in target.parents:
                raise ConvertError(f"archive entry escapes the extraction directory: {member.filename}")
        z.extractall(dest)


class NinferConverter:
    def __init__(self, db: DB, data_dir: Path | None = None):
        self.db = db
        # Defaults live under the data directory, never the process working directory
        # (a packaged app can be started from anywhere, including a read-only folder).
        self._data_dir = Path(data_dir) if data_dir else Path("data")
        self._cancel: dict[str, bool] = {}

    # ---------------------------------------------------------------- config
    def _setting(self, key: str, default: Path) -> Path:
        v = self.db.get_kv(key)
        return Path(v) if v else default

    def source_dir(self) -> Path:
        return self._setting("ninfer_source_dir", self._data_dir / "ninfer-src" / PINNED_COMMIT[:12])

    def cache_dir(self) -> Path:
        return self._setting("ninfer_convert_cache", self._data_dir / "ninfer-converted")

    def venv_dir(self) -> Path:
        return self._setting("ninfer_convert_venv", self._data_dir / "ninfer-convert-venv")

    def set_dirs(self, source_dir: str | None = None, cache_dir: str | None = None,
                 venv_dir: str | None = None) -> dict[str, str]:
        if source_dir:
            self.db.set_kv("ninfer_source_dir", source_dir)
        if cache_dir:
            self.db.set_kv("ninfer_convert_cache", cache_dir)
        if venv_dir:
            self.db.set_kv("ninfer_convert_venv", venv_dir)
        return {"source_dir": str(self.source_dir()), "cache_dir": str(self.cache_dir()),
                "venv_dir": str(self.venv_dir())}

    def cancel(self, job_token: str) -> None:
        self._cancel[job_token] = True

    # ------------------------------------------------------------- reuse/gate
    def find_existing_conversion(self, source_sha: str | None, gguf_path: Path) -> Path | None:
        """Use a successfully inspected artifact associated with this exact source digest."""
        if not source_sha:
            return None
        cache = self.cache_dir()
        for artifact in cache.glob("*.ninfer"):
            provenance = self.db.get_json(f"convert_provenance:{artifact.name}")
            if (provenance and provenance.get("source_sha256") == source_sha
                    and provenance.get("pinned_commit") == PINNED_COMMIT
                    and provenance.get("inspect_rc") == 0
                    and provenance.get("artifact_path") == str(artifact.resolve())):
                stat = artifact.stat()
                if [stat.st_size, stat.st_mtime_ns] == provenance.get("artifact_stamp"):
                    return artifact
        return None

    def availability(self, arch: str | None, installed_backend_version: str | None = None) -> dict[str, Any]:
        spec = recipe_for(arch)
        py = find_python_311()
        notes = None if py else (
            "upstream requires Python 3.11 for source-weight conversion and none was found; "
            f"install Python 3.11 (this control plane runs {sys.version.split()[0]}). "
            "The published .ninfer artifact on Hugging Face needs no conversion.")
        mismatch = None
        if installed_backend_version and PINNED_RELEASE not in installed_backend_version:
            mismatch = (f"the converter source is pinned to release {PINNED_RELEASE} but the installed "
                        f"ninfer-serve reports {installed_backend_version}; the artifact format should still "
                        f"be read, but the pairing is unverified")
        return {
            "arch": arch,
            "recipe": spec["recipe"] if spec else None,
            "supported": bool(spec),
            "known_recipes": sorted({s["recipe"] for s in KNOWN_RECIPES.values()}),
            "supported_gguf_types": SUPPORTED_GGUF_TYPES_DOC,
            "python_311_available": bool(py),
            "python_note": notes,
            "pinned_commit": PINNED_COMMIT,
            "pinned_release": PINNED_RELEASE,
            "converter_packages": CONVERTER_PACKAGES,
            "backend_version_pairing": mismatch,
            "device": "cpu",
            "estimated_disk_bytes": None,
        }

    # ---------------------------------------------------------------- job run
    def run_conversion(self, gguf_path: Path, progress_cb: Any = None,
                       cancel_check: Any = None, job_token: str | None = None) -> dict[str, Any]:
        """Full pipeline. CPU-only conversion; invoked only by explicit user action."""
        def stage(name: str, **kw):
            if progress_cb:
                progress_cb({"stage": name, **kw})
            if (cancel_check and cancel_check()) or (job_token and self._cancel.get(job_token)):
                raise ConvertCanceled("conversion canceled")

        gguf_path = Path(gguf_path).resolve()
        if not gguf_path.is_file():
            raise ConvertError(f"source GGUF missing: {gguf_path}")
        try:
            from ..models.gguf import read_metadata
            arch = read_metadata(gguf_path).kv.get("general.architecture")
        except Exception:
            arch = None
        spec = recipe_for(str(arch) if arch else None)
        if not spec:
            raise ConvertError(
                f"no documented conversion recipe for architecture '{arch}'; "
                f"known recipes: {sorted({s['recipe'] for s in KNOWN_RECIPES.values()})}")

        def hashed() -> str:
            with gguf_path.open("rb") as source:
                return hashlib.file_digest(source, "sha256").hexdigest()
        stage("hash-source")
        sha = hashed()
        existing = self.find_existing_conversion(sha, gguf_path)
        if existing:
            return {"status": "reused", "artifact": str(existing), "conversion": "cached"}

        need = conversion_disk_need_bytes(gguf_path)
        cache = self.cache_dir().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache).free
        if free < need:
            raise ConvertError(f"insufficient disk space at {cache}: need ~{need >> 30} GiB, have {free >> 30} GiB")

        out_path = cache / f"{gguf_path.stem}-ninfer-v3.ninfer"
        if out_path.exists():
            raise ConvertError(f"output already exists (upstream never overwrites): {out_path}")

        # stage: source checkout (pinned zipball; reuse if present)
        stage("source-checkout")
        src = self.source_dir().resolve()
        if not (src / "tools" / "convert" / "__main__.py").exists():
            # A selected source directory may contain user files. Install into a
            # versioned child and extract only inside a new private staging area.
            src = src / PINNED_COMMIT
            if not (src / "tools" / "convert" / "__main__.py").exists():
                if src.exists():
                    raise ConvertError(f"incomplete checkout at {src}")
                src.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
                    stage_dir = Path(tmp)
                    archive = stage_dir / "source.zip"
                    import urllib.request
                    stage("source-download")
                    with urllib.request.urlopen(SOURCE_ZIPBALL, timeout=120) as r, archive.open("xb") as f:
                        shutil.copyfileobj(r, f)
                    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
                    extracted = stage_dir / "checkout"
                    safe_extract_zip(archive, extracted)
                    roots = list(extracted.iterdir())
                    if len(roots) != 1 or not (roots[0] / "tools" / "convert" / "__main__.py").is_file():
                        raise ConvertError("archive lacks the expected converter")
                    (roots[0] / ".nis-source.json").write_text(
                        json.dumps({"commit": PINNED_COMMIT, "zipball_sha256": archive_sha,
                                    "fetched_at": now_iso()}), encoding="utf8")
                    roots[0].rename(src)
        if not (src / "tools" / "convert" / "__main__.py").exists():
            raise ConvertError(f"pinned source checkout lacks tools/convert at {src}")

        # stage: venv + dependencies (Python 3.11 per upstream)
        stage("venv")
        venv = self.venv_dir().resolve()
        base_py = find_python_311()
        if not base_py:
            raise ConvertError("Python 3.11 was not found — install it to convert locally "
                               "(the published .ninfer artifact needs no conversion)")
        if not (venv / "Scripts" / "python.exe").exists() and not (venv / "bin" / "python").exists():
            subprocess.run([base_py, "-m", "venv", str(venv)], check=True, timeout=300,
                           creationflags=NO_WINDOW)
        vpy = str(venv / "Scripts" / "python.exe")
        if not Path(vpy).is_file():
            vpy = str(venv / "bin" / "python")

        stage("dependencies")
        reqs = subprocess.run([vpy, "-m", "pip", "install", "--quiet", *CONVERTER_PACKAGES],
                              capture_output=True, text=True, timeout=7200, creationflags=NO_WINDOW)
        if reqs.returncode != 0:
            raise ConvertError(f"dependency install failed: {reqs.stderr[-400:]}")
        resolved = subprocess.run([vpy, "-m", "pip", "freeze"], capture_output=True, text=True,
                                  timeout=120, creationflags=NO_WINDOW).stdout
        resolved_versions = sorted(line for line in resolved.splitlines()
                                   if line.split("==")[0].lower().replace("_", "-")
                                   in {p.lower() for p in CONVERTER_PACKAGES})

        # stage: checkpoint files from the base HF revision (small config/tokenizer files)
        stage("checkpoint-files")
        ckpt = cache / f"checkpoint-{spec['recipe']}"
        ckpt.mkdir(parents=True, exist_ok=True)
        repo = spec.get("checkpoint_repo")
        checkpoint_revision = None
        if repo:
            import httpx
            for fname in CHECKPOINT_FILES + ["tokenizer.json", "tokenizer_config.json", "tokenizer.model"]:
                dest = ckpt / fname
                if dest.is_file():
                    continue
                url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
                with httpx.stream("GET", url, timeout=120, follow_redirects=True) as r:
                    if r.status_code == 200:
                        checkpoint_revision = r.headers.get("x-repo-commit", checkpoint_revision)
                        dest.write_bytes(b"".join(r.iter_bytes()))
                # 404 for optional files (e.g. tokenizer.model on some repos) is tolerated
            if checkpoint_revision:
                (ckpt / ".revision").write_text(checkpoint_revision, encoding="utf8")
        checkpoint_revision = checkpoint_revision or (
            (ckpt / ".revision").read_text(encoding="utf8") if (ckpt / ".revision").is_file() else None)

        # stage: convert (CPU; documented invocation)
        stage("convert", cmd_preview=True)
        cmd = build_convert_command(vpy, src, gguf_path, ckpt, out_path,
                                    recipe=spec["recipe"], components=spec.get("components", "text"))
        conv = self._run_streaming(cmd, cwd=src, stage=stage, tail_cb=progress_cb, timeout_s=CONVERT_TIMEOUT_S)
        provenance = {
            "recipe": spec["recipe"], "pinned_commit": PINNED_COMMIT, "pinned_release": PINNED_RELEASE,
            "source_gguf": str(gguf_path), "source_sha256": sha,
            "device": "cpu", "finished_at": now_iso(),
            "converter_versions": resolved_versions, "python": vpy,
            "checkpoint_repo": repo, "checkpoint_revision": checkpoint_revision,
            "command": cmd, "elapsed_s": round(conv["elapsed_s"], 1),
            "stdout_tail": "".join(conv["tail"])[-1000:], "stderr_tail": "",
        }
        if conv["rc"] != 0 or not out_path.is_file():
            self.db.set_json(f"convert_fail:{gguf_path.name}", provenance)
            raise ConvertError(f"conversion failed rc={conv['rc']}: {''.join(conv['tail'])[-400:]}")

        # stage: validate (upstream inspection utility)
        stage("validate")
        insp = subprocess.run(validate_command(vpy, src, out_path), capture_output=True,
                              text=True, cwd=str(src), timeout=3600, creationflags=NO_WINDOW)
        provenance["inspect_rc"] = insp.returncode
        provenance["inspect_json_head"] = insp.stdout[:2000]
        try:
            report = json.loads(insp.stdout)
            provenance["inspect_summary"] = ({"objects": len(report.get("objects") or []),
                                              "components": list((report.get("components") or {}).keys())}
                                             if isinstance(report, dict) else None)
        except ValueError:
            provenance["inspect_summary"] = None
        if insp.returncode != 0:
            self.db.set_json(f"convert_fail:{gguf_path.name}", provenance)
            raise ConvertError(f"post-conversion inspection failed: {insp.stderr[-300:]}")

        stat = out_path.stat()
        provenance.update(artifact_path=str(out_path.resolve()), artifact_stamp=[stat.st_size, stat.st_mtime_ns])
        self.db.set_json(f"convert_provenance:{out_path.name}", provenance)
        stage("register", artifact=str(out_path))
        return {"status": "converted", "artifact": str(out_path), "provenance": provenance}

    def _run_streaming(self, cmd: list[str], cwd: Path, stage: Callable, tail_cb: Any,
                       timeout_s: int) -> dict[str, Any]:
        """Run a long conversion, surfacing its output as it happens and honoring cancel."""
        tail: deque[str] = deque(maxlen=40)
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        assert proc.stdout is not None

        def pump() -> None:
            for line in proc.stdout:
                tail.append(line)
                if tail_cb and len(line.strip()) > 0:
                    tail_cb({"stage": "convert-output", "line": line.rstrip()[-200:]})

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        try:
            while proc.poll() is None:
                if time.monotonic() - t0 > timeout_s:
                    proc.kill()
                    raise ConvertError(f"conversion exceeded {timeout_s}s")
                try:
                    stage("convert")  # raises ConvertCanceled when asked to stop
                except ConvertCanceled:
                    proc.terminate()   # NIS-owned child only
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise
                reader.join(timeout=0.5)
        finally:
            reader.join(timeout=5)
        return {"rc": proc.returncode, "tail": list(tail), "elapsed_s": time.monotonic() - t0}
