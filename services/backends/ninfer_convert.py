"""NInfer GGUF conversion orchestration (upstream-documented pathway).

Source of truth: ninfer-all docs/weight-conversion.md (master, fetched 2026-11-22):
  python -m tools.convert --recipe inkling2_gguf --source gguf=<llama.cpp GGUF> \\
      --model <checkpoint dir with config.json/tokenizer/chat_template.jinja/generation_config.json> \\
      [--components text] --device cpu --out <cache>/<name>.ninfer
Validated afterwards with: python -m tools.artifact.inspect <out> --json

Design contract:
- Explicit user trigger only (endpoint / Auto Optimize prepare step) — never at launch.
- Pinned source checkout (zipball at the release commit) in a configurable dir.
- Managed Python 3.11 venv (upstream requirement) with torch/numpy/gguf.
- CPU conversion (--device cpu). Original GGUF untouched. Output to a configurable
  cache dir. Existing compatible conversions reused (by source hash in the
  sidecar .conversion.json). Output files are never overwritten (upstream rule).
- Conversion is gated by documented recipes: today inkling2_gguf (inkling2_loop
  arch) and qwen3_6_27b; every other architecture reports UNAVAILABLE with the
  known-recipes list instead of pretending support.

This module builds the plan/commands and runs them as background jobs; tests
mock execution. No conversion is started implicitly.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from ..control.db import DB, now_iso

log = logging.getLogger("nis.convert")

PINNED_COMMIT = "719119a271ed76db81fe7c82e0c599464dd322db"  # release 2026-11-22.5
SOURCE_ZIPBALL = f"https://github.com/iamwavecut/ninfer-all/zipball/{PINNED_COMMIT}"
BASE_CHECKPOINT_REPO = "thinkingmachines/Inkling-2-Mini"  # config/tokenizer source (inkling2 recipe)
CHECKPOINT_FILES = ["config.json", "chat_template.jinja", "generation_config.json"]

# recipes documented upstream (docs/weight-conversion.md)
KNOWN_RECIPES: dict[str, dict[str, Any]] = {
    "inkling2_loop": {"recipe": "inkling2_gguf", "checkpoint_repo": BASE_CHECKPOINT_REPO,
                      "components": "text"},
    "qwen3_6": {"recipe": "qwen3_6_27b", "checkpoint_repo": None,  # user supplies checkpoint
                "components": "text,vision,mtp"},
}
SUPPORTED_GGUF_TYPES_DOC = [
    "Q8_0", "Q2_0", "Q4_0", "Q5_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
]

STAGES = ["source-checkout", "venv", "dependencies", "checkpoint-files", "convert", "validate", "register"]


class ConvertError(RuntimeError):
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


class NinferConverter:
    def __init__(self, db: DB):
        self.db = db

    # ---------------------------------------------------------------- config
    def _setting(self, key: str, default: Path) -> Path:
        v = self.db.get_kv(key)
        return Path(v) if v else default

    def source_dir(self) -> Path:
        return self._setting("ninfer_source_dir", Path("data") / "ninfer-src" / PINNED_COMMIT[:12])

    def cache_dir(self) -> Path:
        return self._setting("ninfer_convert_cache", Path("data") / "ninfer-converted")

    def venv_dir(self) -> Path:
        return self._setting("ninfer_convert_venv", Path("data") / "ninfer-convert-venv")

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

    # ------------------------------------------------------------- reuse/gate
    def find_existing_conversion(self, source_sha: str | None, gguf_path: Path) -> Path | None:
        """Reuse: a cached .ninfer whose sidecar conversion.json names our source
        (by path or hash), or whose artifact is already registered in the library."""
        cache = self.cache_dir()
        if cache.is_dir():
            for sidecar in cache.glob("*.ninfer.conversion.json"):
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                blob = json.dumps(meta)
                if (source_sha and source_sha in blob) or gguf_path.stem.lower() in blob.lower():
                    artifact = sidecar.with_name(sidecar.name.replace(".conversion.json", ""))
                    if artifact.is_file():
                        return artifact
        return None

    def availability(self, arch: str | None) -> dict[str, Any]:
        spec = recipe_for(arch)
        py_ok = sys.version_info[:2] == (3, 11)
        return {
            "arch": arch,
            "recipe": spec["recipe"] if spec else None,
            "supported": bool(spec),
            "known_recipes": sorted({s["recipe"] for s in KNOWN_RECIPES.values()}),
            "supported_gguf_types": SUPPORTED_GGUF_TYPES_DOC,
            "python_311_available": py_ok,
            "python_note": None if py_ok else "upstream requires Python 3.11 for source-weight conversion; "
                                             f"this interpreter is {sys.version.split()[0]} — install 3.11 and "
                                             "set it as the conversion interpreter",
            "pinned_commit": PINNED_COMMIT,
        }

    # ---------------------------------------------------------------- job run
    def run_conversion(self, gguf_path: Path, progress_cb: Any = None,
                       cancel_check: Any = None) -> dict[str, Any]:
        """Full pipeline. CPU-only conversion; invoked only by explicit user action."""
        def stage(name: str, **kw):
            if progress_cb:
                progress_cb({"stage": name, **kw})
            if cancel_check and cancel_check():
                raise ConvertError("canceled")

        gguf_path = Path(gguf_path).resolve()
        if not gguf_path.is_file():
            raise ConvertError(f"source GGUF missing: {gguf_path}")
        try:
            gg = __import__("services.models.gguf", fromlist=["read_metadata"]).read_metadata(gguf_path)
            arch = gg.kv.get("general.architecture")
        except Exception:
            arch = None
        spec = recipe_for(str(arch) if arch else None)
        if not spec:
            raise ConvertError(
                f"no documented conversion recipe for architecture '{arch}'; "
                f"known recipes: {sorted({s['recipe'] for s in KNOWN_RECIPES.values()})}")

        need = conversion_disk_need_bytes(gguf_path)
        cache = self.cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache).free
        if free < need:
            raise ConvertError(f"insufficient disk space for conversion: need ~{need/2**30:.1f} GiB, "
                               f"free {free/2**30:.1f} GiB at {cache}")

        # reuse
        sha = self.db.get_kv(f"lazy_sha:{gguf_path}")  # computed earlier if verified
        existing = self.find_existing_conversion(sha, gguf_path)
        if existing:
            return {"status": "reused", "artifact": str(existing), "conversion": "cached"}

        out_path = cache / f"{gguf_path.stem}-ninfer-v3.ninfer"
        if out_path.exists():
            raise ConvertError(f"output already exists (upstream never overwrites): {out_path}")

        # stage: source checkout (pinned zipball; reuse if present)
        stage("source-checkout")
        src = self.source_dir()
        if not (src / "tools" / "convert").exists():
            src.mkdir(parents=True, exist_ok=True)
            import urllib.request
            zip_path = src.parent / "ninfer-src.zip"
            with urllib.request.urlopen(SOURCE_ZIPBALL, timeout=120) as r, zip_path.open("wb") as f:
                shutil.copyfileobj(r, f)
            import zipfile
            with zipfile.ZipFile(zip_path) as z:
                names = z.namelist()
                root0 = names[0].split("/")[0]
                z.extractall(src.parent)
            extracted = src.parent / root0
            if src.exists():
                shutil.rmtree(src)
            extracted.rename(src)
            zip_path.unlink(missing_ok=True)
        if not (src / "tools" / "convert").exists():
            raise ConvertError(f"pinned source checkout lacks tools/convert at {src}")

        # stage: venv + dependencies (Python 3.11 per upstream)
        stage("venv")
        venv = self.venv_dir()
        py311 = shutil.which("py") and True
        base_py = [sys.executable]
        try:
            out = subprocess.run(["py", "-3.11", "-c", "import sys;print(sys.executable)"],
                                 capture_output=True, text=True, timeout=20)
            if out.returncode == 0 and out.stdout.strip():
                base_py = [out.stdout.strip()]
        except Exception:
            pass
        if not (venv / "Scripts" / "python.exe").exists():
            subprocess.run([*base_py, "-m", "venv", str(venv)], check=True, timeout=300)
        vpy = str(venv / "Scripts" / "python.exe")
        if not Path(vpy).is_file():
            vpy = str(venv / "bin" / "python")

        stage("dependencies")
        reqs = subprocess.run([vpy, "-m", "pip", "install", "--quiet", "torch", "numpy", "gguf"],
                              capture_output=True, text=True, timeout=7200)
        if reqs.returncode != 0:
            raise ConvertError(f"dependency install failed: {reqs.stderr[-400:]}")

        # stage: checkpoint files from the base HF revision (small config/tokenizer files)
        stage("checkpoint-files")
        ckpt = cache / f"checkpoint-{spec['recipe']}"
        ckpt.mkdir(parents=True, exist_ok=True)
        repo = spec.get("checkpoint_repo")
        if repo:
            for fname in CHECKPOINT_FILES + ["tokenizer.json", "tokenizer.model"]:
                dest = ckpt / fname
                if dest.is_file():
                    continue
                url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
                import httpx
                r = __import__("httpx").get(url, timeout=120, follow_redirects=True)
                if r.status_code == 200:
                    dest.write_bytes(r.content)
                # 404 for optional files (e.g. tokenizer.model on some repos) is tolerated

        # stage: convert (CPU; documented invocation)
        stage("convert", cmd_preview=True)
        cmd = build_convert_command(vpy, src, gguf_path, ckpt, out_path,
                                    recipe=spec["recipe"], components=spec.get("components", "text"))
        conv = subprocess.run(cmd, capture_output=True, text=True, cwd=str(src), timeout=86400)
        provenance = {
            "recipe": spec["recipe"], "pinned_commit": PINNED_COMMIT,
            "source_gguf": str(gguf_path), "source_sha256": sha,
            "device": "cpu", "finished_at": now_iso(),
            "stdout_tail": conv.stdout[-1000:], "stderr_tail": conv.stderr[-1000:],
        }
        if conv.returncode != 0 or not out_path.is_file():
            self.db.set_json(f"convert_fail:{gguf_path.name}", provenance)
            raise ConvertError(f"conversion failed rc={conv.returncode}: {conv.stderr[-400:]}")

        # stage: validate (upstream inspection utility)
        stage("validate")
        insp = subprocess.run(validate_command(vpy, src, out_path), capture_output=True,
                              text=True, cwd=str(src), timeout=3600)
        provenance["inspect_rc"] = insp.returncode
        provenance["inspect_json_head"] = insp.stdout[:2000]
        if insp.returncode != 0:
            self.db.set_json(f"convert_fail:{gguf_path.name}", provenance)
            raise ConvertError(f"post-conversion inspection failed: {insp.stderr[-300:]}")

        self.db.set_json(f"convert_provenance:{out_path.name}", provenance)
        stage("register", artifact=str(out_path))
        return {"status": "converted", "artifact": str(out_path), "provenance": provenance}
