"""Backend registry: discovery, verified install, lifecycle for native backends.

Release installer flow (spec Phase B): GitHub release discovery -> verified
download (SHA256 manifests when provided) -> multi-part 7z extraction via the
standalone 7zr.exe -> executable probe by the backend's adapter. Every stage
records evidence; failures carry the exact reason (never a silent disable).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("nis.registry")

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "backend_store"
SEVENZR = ROOT / "tools" / "bin" / "7zr.exe"

BACKEND_CATALOG = {
    "llama.cpp": {
        "repo": "ggml-org/llama.cpp",
        "installed": "b12631",
        "exe": "backend_store/llama.cpp/b12631/bin/llama-server.exe",
        "adapter": "llamacpp",
        "models": ["gguf"],
    },
    "ninfer": {
        "repo": "iamwavecut/ninfer-all",
        "installed": None,          # filled by installer
        "exe": None,
        "adapter": "ninfer",
        "models": ["ninfer", "gguf"],
        # pinned package spec: arch support must include sm_86; verified 2026-11-22.5
        "package_filter": {"arch": ["sm75", "sm80", "sm86", "sm89"]},
    },
    "maya": {
        "repo": "mw00/project-maya",
        "installed": None,
        "exe": None,
        "adapter": "maya",
        "models": ["gguf", "exl3"],
        "note": "v1.1.74 is a source-only release (no assets) — build requires CUDA toolkit + MSVC",
    },
}


class ReleaseInstaller:
    def __init__(self, progress_cb=None):
        self.progress_cb = progress_cb or (lambda e: None)

    async def _emit(self, e: dict) -> None:
        self.progress_cb(e)

    async def github_release(self, repo: str, prefer_substr: str | None = None) -> dict[str, Any]:
        """Discover newest release; optional asset-name filter."""
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as c:
            r = await c.get(f"https://api.github.com/repos/{repo}/releases?per_page=10",
                            headers={"Accept": "application/vnd.github+json"})
            r.raise_for_status()
            releases = r.json()
        for rel in releases:
            assets = rel.get("assets") or []
            if prefer_substr:
                assets = [a for a in assets if prefer_substr in a["name"]]
            if assets:
                return {"tag": rel["tag_name"], "published": rel["published_at"],
                        "commit_sha": (rel.get("target_commitish") or "")[:12], "assets": assets,
                        "body": (rel.get("body") or "")[:2000]}
        raise RuntimeError(f"no release with matching assets for {repo} (checked {len(releases)} releases)")

    async def download_verified(self, url: str, dest: Path, sha256: str | None = None,
                                expect_size: int | None = None) -> Path:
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
                        f.write(chunk)
                        done += len(chunk)
                        await self._emit({"stage": "download", "url": url.split("/")[-1],
                                          "done": done, "total": total})
        if expect_size and done != expect_size:
            raise RuntimeError(f"size mismatch {done} != {expect_size}")
        h = hashlib.sha256()
        with tmp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        digest = h.hexdigest()
        if sha256 and digest != sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"sha256 mismatch for {dest.name}: got {digest[:16]}…")
        tmp.rename(dest)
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
        for p in parts:
            sha = manifest.get(p["name"])
            await self.download_verified(p["browser_download_url"], dest_dir / p["name"],
                                         sha256=sha, expect_size=p.get("size"))
        return {"tag": rel["tag"], "dir": dest_dir, "parts": [p["name"] for p in parts],
                "verified": bool(manifest)}

    def extract_multivolume(self, dir_: Path, first_part: str, out_dir: Path) -> list[str]:
        if not SEVENZR.is_file():
            raise RuntimeError(f"7zr.exe missing at {SEVENZR} — cannot extract multi-part archive")
        out_dir.mkdir(parents=True, exist_ok=True)
        # 7zr reads .001 and follows subsequent volumes automatically
        r = subprocess.run([str(SEVENZR), "x", str(dir_ / first_part), f"-o{out_dir}", "-y"],
                           capture_output=True, text=True, timeout=1800, cwd=str(out_dir))
        if r.returncode != 0:
            raise RuntimeError(f"7zr extraction failed rc={r.returncode}: {r.stdout[-400:]} {r.stderr[-400:]}")
        return sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())

    def sha256_file(self, path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()
