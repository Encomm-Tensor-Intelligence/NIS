"""Backend registry: discovery, verified install, lifecycle for native backends.

Install flows (every stage records evidence; failures carry the exact reason):

- ``ninfer`` — GitHub release discovery -> SHA256 verification (the release's
  SHA256SUMS, or the GitHub API ``digest`` field) -> multi-part 7z extraction
  via the standalone 7zr.exe -> executable probe by the backend's adapter.
- ``llama.cpp`` — pinned release assets chosen for this machine's driver,
  SHA256-pinned here, extracted from plain zip archives (no external tool).

Nothing is installed system-wide and no system toolchain is ever installed
silently. The store is user-writable (see ``services.paths``).
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import httpx

from .. import paths

log = logging.getLogger("nis.registry")

ROOT = paths.bundle_root()
STORE = paths.backend_store_dir()       # default; tests and env may override
SEVENZR = ROOT / "tools" / "bin" / "7zr.exe"
RELEASE_API = "https://api.github.com/repos/{repo}/releases?per_page=10"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

BACKEND_CATALOG = {
    "llama.cpp": {
        "repo": "ggml-org/llama.cpp",
        "installed": "b12631",
        "commit": "e300919cc",
        "exe": "backend_store/llama.cpp/b12631/bin/llama-server.exe",
        "adapter": "llamacpp",
        "models": ["gguf"],
    },
    "ninfer": {
        "repo": "iamwavecut/ninfer-all",
        "installed": None,          # filled by installer
        "exe": None,
        "adapter": "ninfer",
        "models": ["ninfer"],
        # arch support must include the local GPU; packages are selected by substring
        "package_filters": ["cuda13.4-sm75-80-86-89", "cuda12.9-sm70-75-80-86-89",
                            "cuda12.9-13.4"],
    },
    "strata": {
        # Not installed through the release pipeline below: the Strata Terminal's own
        # signed installer owns the install/update lifecycle (services/backends/strata_installer.py).
        # Discovery is live: the Terminal directory, its CLI and the per-architecture
        # engine components under %LOCALAPPDATA%\Strata\components.
        "repo": "Niko1221/Strata",
        "installed": None,          # discovered at runtime (Terminal + engine components)
        "exe": None,
        "adapter": "strata",
        "models": ["gguf", "strata"],
        "note": "per-architecture engine components; launch path verified on this machine "
                "(Phase 19/21 physical runs); managed by Strata's own signed installer",
        "release_tag_checked": "v0.2.23",
    },
    "maya": {
        "repo": "mw00/project-maya",
        "installed": None,
        "exe": None,
        "adapter": "maya",
        "models": ["maya-gguf"],
        # Re-verified against the GitHub releases API on 2026-11-23: v1.1.75 and older
        # ship no release assets (source-only). The engine targets a fixed set of very
        # large MoE models and serves its own OpenAI-compatible API; it is not a
        # general GGUF engine, so NIS can only attach to a running Maya server.
        "note": "source-only releases: no assets to install; build needs CUDA toolkit + MSVC",
        "release_tag_checked": "v1.1.75",
        "default_port": 8080,
    },
}

# Pinned llama.cpp Windows x64 assets for build b12631. Digests are the release's
# own SHA-256 values (GitHub release digests, re-verified 2026-11-23; the two
# CUDA 13.5 archives also match backend_store/llama.cpp/b12631/SHA256SUMS).
LLAMA_TAG = "b12631"
LLAMA_VARIANTS: dict[str, dict[str, Any]] = {
    "cuda-13.5": {
        "label": "NVIDIA CUDA 13.5", "vendor": "nvidia", "min_cuda_driver": (13, 5),
        "assets": [("llama-b12631-bin-win-cuda-13.5-x64.zip", "3880f2092689cb0085f85b1ac569caad693aabd825556ab953f238673e6e71c0", 225651583),
                   ("cudart-llama-bin-win-cuda-13.5-x64.zip", "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba", 426314199)],
    },
    "cuda-12.4": {
        "label": "NVIDIA CUDA 12.4 (older drivers)", "vendor": "nvidia", "min_cuda_driver": (12, 4),
        "assets": [("llama-b12631-bin-win-cuda-12.4-x64.zip", "2c0a950896f370185f704ef0bc4085278462c444049c47158007af870515aef5", 357975625),
                   ("cudart-llama-bin-win-cuda-12.4-x64.zip", "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6", 391443627)],
    },
    "vulkan": {
        "label": "Vulkan (NVIDIA, AMD, Intel)", "vendor": "any",
        "assets": [("llama-b12631-bin-win-vulkan-x64.zip", "f54121061f29cfcd59a3e3ca17870c41957f4a226146185ab6c5297258203fc4", 38879485)],
    },
    "cpu": {
        "label": "CPU only", "vendor": "cpu",
        "assets": [("llama-b12631-bin-win-cpu-x64.zip", "8b3639c62c6c41b8134797ea9beedd6b6c26caad6a1ed99a3d5a2802262923d7", 25038105)],
    },
}
LLAMA_VARIANT_ORDER = ("cuda-13.5", "cuda-12.4", "vulkan", "cpu")


def parse_cuda_driver(version: str | None) -> tuple[int, int] | None:
    if not version:
        return None
    m = re.match(r"(\d+)\.(\d+)", str(version))
    return (int(m[1]), int(m[2])) if m else None


def recommend_llama_variant(gpus: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Pick the pinned backend build for this machine.

    NVML's "CUDA driver version" is the newest CUDA runtime the installed
    driver can run. The newest pinned CUDA build within that limit wins; a
    driver older than both CUDA builds gets Vulkan; no NVIDIA GPU gets CPU.
    Which GPU architectures a prebuilt package contains is not stated by the
    release, so that is reported as unverified rather than assumed.
    """
    nvidia = [g for g in (gpus or []) if g and "nvidia" in str(g.get("name") or "").lower()]
    if not nvidia:
        return {"variant": "cpu", "reason": "no NVIDIA GPU detected — CPU build (Vulkan is available for AMD/Intel)",
                "alternatives": ["vulkan"], "arch_unverified": False}
    gpu = nvidia[0]
    cuda = parse_cuda_driver(gpu.get("cuda_driver_version"))
    for name in LLAMA_VARIANT_ORDER:
        spec = LLAMA_VARIANTS[name]
        if spec["vendor"] == "nvidia" and cuda and cuda >= tuple(spec["min_cuda_driver"]):
            cc = (gpu.get("cuda_compute_major"), gpu.get("cuda_compute_minor"))
            old = bool(cc[0] is not None and cc < (7, 5))
            return {"variant": name, "reason": f"driver {gpu.get('driver_version')} supports CUDA {cuda[0]}.{cuda[1]}",
                    "alternatives": [v for v in LLAMA_VARIANT_ORDER if v != name],
                    "arch_unverified": old,
                    "note": ("this GPU reports compute capability below 7.5; whether the prebuilt package "
                             "contains kernels for it is unverified") if old else None}
    return {"variant": "vulkan", "reason": f"driver {gpu.get('driver_version')} is older than the pinned CUDA builds",
            "alternatives": ["cpu"], "arch_unverified": False}


class ReleaseInstaller:
    def __init__(self, progress_cb=None):
        self.progress_cb = progress_cb or (lambda e: None)

    async def _emit(self, e: dict) -> None:
        self.progress_cb(e)

    async def github_release(self, repo: str, prefer_substr: str | None = None) -> dict[str, Any]:
        """Discover newest release; optional asset-name filter."""
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as c:
            r = await c.get(RELEASE_API.format(repo=repo),
                            headers={"Accept": "application/vnd.github+json"})
            r.raise_for_status()
            releases = r.json()
        for rel in releases:
            assets = rel.get("assets") or []
            if prefer_substr:
                assets = [a for a in assets if prefer_substr in a["name"]]
            if assets:
                return {"tag": rel["tag_name"], "published": rel.get("published_at"),
                        "commit_sha": (rel.get("target_commitish") or "")[:12], "assets": assets,
                        "body": (rel.get("body") or "")[:2000]}
        raise RuntimeError(f"no release with matching assets for {repo} (checked {len(releases)} releases)")

    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()

    async def download_verified(self, url: str, dest: Path, sha256: str | None = None,
                                expect_size: int | None = None) -> Path:
        """Stream to ``<dest>.part``; publish only after size and SHA-256 agree."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        done = 0
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30, read=120, write=30, pool=30),
                                     follow_redirects=True) as c:
            async with c.stream("GET", url) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length") or 0) or expect_size
                with tmp.open("wb") as f:
                    async for chunk in r.aiter_bytes(1 << 20):
                        # Disk writes are small, but keep them off the event loop under slow storage.
                        await asyncio.to_thread(f.write, chunk)
                        done += len(chunk)
                        await self._emit({"stage": "download", "url": url.split("/")[-1],
                                          "done": done, "total": total})
        if expect_size and done != expect_size:
            raise RuntimeError(f"size mismatch {done} != {expect_size}")
        # Hashing a multi-hundred-MB archive would freeze the control plane if done inline.
        digest = await asyncio.to_thread(self._sha256_file, tmp)
        if sha256 and digest != sha256.lower():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"sha256 mismatch for {dest.name}: got {digest[:16]}…")
        tmp.replace(dest)
        return dest

    async def download_release(self, repo: str, backend_id: str, asset_substr: str,
                              max_parts: int = 4) -> dict[str, Any]:
        """Download newest matching release with its SHA256SUMS; verify; return info."""
        rel = await self.github_release(repo)
        parts = sorted([a for a in rel["assets"] if asset_substr in a["name"]
                        and a["name"].endswith(tuple(f".7z.{i:03d}" for i in range(1, max_parts + 1)))],
                       key=lambda a: a["name"])
        if not parts:
            raise RuntimeError(f"release {rel['tag']}: no assets match '{asset_substr}' — "
                               f"available: {[a['name'] for a in rel['assets']][:10]}")
        sums = next((a for a in rel["assets"] if "SHA256SUMS" in a["name"] and asset_substr in a["name"]), None)
        manifest: dict[str, str] = {}
        dest_dir = STORE / backend_id / rel["tag"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        if sums:
            mfile = await self.download_verified(sums["browser_download_url"], dest_dir / sums["name"])
            for line in mfile.read_text().splitlines():
                bits = line.split(maxsplit=1)
                if len(bits) == 2:
                    manifest[bits[1].strip().lstrip("*")] = bits[0]

        def valid_digest(value: Any) -> str:
            text = str(value or "").lower().removeprefix("sha256:")
            return text if _HEX64.match(text) else ""

        digests = {p["name"]: valid_digest(manifest.get(p["name"])) or valid_digest(p.get("digest"))
                   for p in parts}
        # Decide for every volume before downloading any: a partially verified set is never extracted.
        missing = [name for name, digest in digests.items() if not digest]
        if missing:
            raise RuntimeError(f"release missing valid SHA256 for {missing[0]}")
        for p in parts:
            await self.download_verified(p["browser_download_url"], dest_dir / p["name"],
                                         sha256=digests[p["name"]], expect_size=p.get("size"))
        return {"tag": rel["tag"], "dir": dest_dir, "parts": [p["name"] for p in parts],
                "verified": bool(manifest) or all(digests.values())}

    @staticmethod
    def _assert_contained(root: Path, files: list[Path]) -> None:
        base = root.resolve()
        for f in files:
            resolved = f.resolve()
            if base != resolved and base not in resolved.parents:
                raise RuntimeError(f"archive entry escapes the extraction directory: {f.name}")
            if f.is_symlink() or (f.stat().st_file_attributes & 0x400):  # FILE_ATTRIBUTE_REPARSE_POINT
                raise RuntimeError(f"archive entry is a link/reparse point: {f.name}")

    def extract_multivolume(self, dir_: Path, first_part: str, out_dir: Path) -> list[str]:
        if not SEVENZR.is_file():
            raise RuntimeError(f"7zr.exe missing at {SEVENZR} — cannot extract multi-part archive")
        out_dir.mkdir(parents=True, exist_ok=True)
        # 7zr reads .001 and follows subsequent volumes automatically
        r = subprocess.run([str(SEVENZR), "x", str(dir_ / first_part), f"-o{out_dir}", "-y"],
                           capture_output=True, text=True, timeout=1800, cwd=str(out_dir))
        if r.returncode != 0:
            raise RuntimeError(f"7zr extraction failed rc={r.returncode}: {r.stdout[-400:]} {r.stderr[-400:]}")
        files = [p for p in out_dir.rglob("*") if p.is_file()]
        self._assert_contained(out_dir, files)
        return sorted(str(p.relative_to(out_dir)) for p in files)

    @staticmethod
    def _extract_zip(zip_path: Path, out_dir: Path) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            total = sum(i.file_size for i in z.infolist())
            if shutil.disk_usage(out_dir).free < total + (512 << 20):
                raise RuntimeError(f"not enough disk space to extract {zip_path.name} ({total >> 20} MiB)")
            z.extractall(out_dir)   # zipfile strips absolute paths and '..' components
        return [p for p in out_dir.rglob("*") if p.is_file()]

    async def install_llama_variant(self, variant: str, progress_cb=None, force: bool = False) -> dict[str, Any]:
        """Install a pinned llama.cpp build into the user store. Staged, verified, then swapped in."""
        spec = LLAMA_VARIANTS.get(variant)
        if not spec:
            raise ValueError(f"unknown llama.cpp variant '{variant}'")
        emit = progress_cb or (lambda e: None)
        build_dir = STORE / "llama.cpp" / LLAMA_TAG
        target = build_dir / "bin"
        if (target / "llama-server.exe").is_file() and not force:
            return {"status": "already-installed", "variant": variant, "dir": str(target)}
        build_dir.mkdir(parents=True, exist_ok=True)
        stage = build_dir / f".staging-{variant}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        try:
            for name, digest, size in spec["assets"]:
                emit({"stage": "download", "asset": name, "status": "starting"})
                archive = await self.download_verified(
                    f"https://github.com/{BACKEND_CATALOG['llama.cpp']['repo']}/releases/download/{LLAMA_TAG}/{name}",
                    build_dir / name, sha256=digest, expect_size=size)
                emit({"stage": "extract", "asset": name})
                await asyncio.to_thread(self._extract_zip, archive, stage)
            files = await asyncio.to_thread(lambda: [p for p in stage.rglob("*") if p.is_file()])
            await asyncio.to_thread(self._assert_contained, stage, files)
            servers = [p for p in files if p.name.lower() == "llama-server.exe"]
            if len(servers) != 1:
                raise RuntimeError(f"expected exactly one llama-server.exe, found {len(servers)}")
            if servers[0].parent != stage:
                for p in list(servers[0].parent.iterdir()):
                    shutil.move(str(p), str(stage / p.name))
            probe = await asyncio.to_thread(lambda: subprocess.run(
                [str(stage / "llama-server.exe"), "--version"], capture_output=True, text=True, timeout=60))
            version = (probe.stdout + probe.stderr).strip().splitlines()[0] if (probe.stdout + probe.stderr).strip() else ""
            if probe.returncode != 0 or LLAMA_TAG.lstrip("b") not in version:
                raise RuntimeError(f"staged llama-server failed its version probe: rc={probe.returncode} {version[:120]}")
            backup = None
            if target.exists():
                backup = build_dir / f"bin.previous-{variant}-{int(asyncio.get_event_loop().time())}"
                target.rename(backup)
            stage.rename(target)
            return {"status": "installed", "variant": variant, "dir": str(target), "version": version,
                    "previous_kept_at": str(backup) if backup else None, "files": len(files)}
        except Exception:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)
            raise

    def sha256_file(self, path: Path) -> str:
        return self._sha256_file(path)


async def release_summary(repo: str, max_assets: int = 6) -> dict[str, Any]:
    """Small, cacheable summary of a project's newest releases (asset counts)."""
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as c:
        r = await c.get(RELEASE_API.format(repo=repo), headers={"Accept": "application/vnd.github+json"})
        r.raise_for_status()
        releases = r.json()
    return {"repo": repo, "checked_at": asyncio.get_event_loop().time(),
            "releases": [{"tag": rel.get("tag_name"), "published": rel.get("published_at"),
                          "assets": [a.get("name") for a in (rel.get("assets") or [])][:max_assets],
                          "asset_count": len(rel.get("assets") or [])} for rel in releases[:5]]}


def toolchain_probe() -> dict[str, Any]:
    """What a from-source build would need, measured on this machine right now."""
    def on_path(name: str) -> str | None:
        return shutil.which(name)
    msvc = None
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        try:
            out = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property",
                                  "installationPath"], capture_output=True, text=True, timeout=20)
            msvc = out.stdout.strip() or None
        except Exception:
            msvc = None
    try:
        out = subprocess.run(["py", "-0p"], capture_output=True, text=True, timeout=20)
        # lines look like:  -V:3.12 * C:\Users\me\AppData\Local\Programs\Python\Python312\python.exe
        pythons = [line.strip() for line in out.stdout.splitlines() if line.strip().startswith("-V:")]
    except Exception:
        pythons = []
    versions = []
    for line in pythons:
        m = re.match(r"-V:(\d+)\.(\d+)", line)
        if m:
            versions.append((int(m[1]), int(m[2])))
    return {"nvcc": on_path("nvcc"), "cl": on_path("cl"), "msvc": msvc, "git": on_path("git"),
            "pythons": pythons, "python_310_plus": any(v >= (3, 10) for v in versions)}
