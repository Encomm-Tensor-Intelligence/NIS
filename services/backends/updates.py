"""Idle-only provider updates. Store each verified build beside its predecessor."""
import asyncio
import json
import re
import subprocess
import tempfile
from pathlib import Path

import httpx

from . import registry
from .strata import find_strata_terminal


def strata_update(apply=False):
    terminal = find_strata_terminal()
    if not terminal:
        return {"error": "Strata Terminal not installed"}
    command = [str(terminal / "python/python.exe"), str(terminal / "strata.py"),
               "update", "--yes" if apply else "--check", "--json"]
    proc = subprocess.run(command, capture_output=True, timeout=1800 if apply else 90,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    data = json.loads(proc.stdout)
    if proc.returncode or not data.get("ok"):
        return {"error": str(data.get("error") or proc.stderr.decode(errors="replace"))[:300]}
    if apply:
        return {"installed": True}
    parts = [data.get("control"), data.get("engine"), *(data.get("shape_engines") or [])]
    changes = [p for p in parts if p and p.get("status") == "available"]
    return {"available": bool(changes), "latest_tag": "feed " + str(data["feed"]["sequence"]),
            "busy": bool(data.get("serving"))}


def latest_release(engine):
    repo = registry.BACKEND_CATALOG[engine]["repo"]
    regex = r"b[0-9]+" if engine == "llama.cpp" else r"[0-9]{4}-[0-9]{2}-[0-9]{2}\.[0-9]+"
    response = httpx.get(registry.RELEASE_API.format(repo=repo), timeout=30)
    response.raise_for_status()
    for release in response.json():
        # llama.cpp publishes its numbered Windows builds as prereleases.
        if (engine == "llama.cpp" or not release.get("prerelease")) and not release.get("draft") and re.fullmatch(regex, release["tag_name"]):
            return release
    raise RuntimeError("No compatible stable release found")


def newer(engine, installed, tag):
    if engine == "llama.cpp":
        return int(tag[1:]) > int(str(installed).removeprefix("b"))
    return tuple(map(int, re.findall(r"\d+", tag))) > tuple(map(int, re.findall(r"\d+", installed)))


def package_files(engine, release, db):
    tag = release["tag_name"]
    assets = {a["name"]: a for a in release["assets"]}
    if engine == "llama.cpp":
        gpus = ((db.get_json("hardware_last_scan") or {}).get("hardware") or {}).get("gpus", [])
        variant = registry.recommend_llama_variant(gpus)["variant"]
        # Keep the working acceleration family even if NVML omits its CUDA version.
        current = (db.get_json("llama_active_candidate") or {}).get("path")
        folder = Path(current).parent if current else registry.STORE / engine / registry.LLAMA_TAG / "bin"
        for dll, family in (("cudart64_12.dll","cuda-12.4"), ("cudart64_13.dll","cuda-13.5"),
                            ("ggml-vulkan.dll","vulkan")):
            if (folder / dll).is_file():
                variant = family
                break
        names = [name.replace(registry.LLAMA_TAG, tag) for name, *_ in registry.LLAMA_VARIANTS[variant]["assets"]]
    else:
        installed = sorted((registry.STORE / "ninfer").glob("*/pkg/*/ninfer-serve.exe"))
        if not installed:
            raise RuntimeError("No managed NInfer package found")
        family = installed[-1].parent.name.rsplit("-", 1)[0]
        names = sorted(n for n in assets if re.fullmatch(re.escape(family) + r"-[a-f0-9]+\.7z\.\d{3}", n))
        if not names or not names[0].endswith(".001"):
            raise RuntimeError("No update matching the installed NInfer GPU package")
    for name in names:
        if name not in assets or not re.fullmatch(r"sha256:[a-f0-9]{64}", assets[name].get("digest") or ""):
            raise RuntimeError(f"Missing package or SHA-256 for {name}")
    return [assets[n] for n in names]


async def install(engine, release, db):
    tag = release["tag_name"]
    repo = registry.BACKEND_CATALOG[engine]["repo"]
    files = package_files(engine, release, db)
    root = registry.STORE / engine
    target = root / tag / ("bin" if engine == "llama.cpp" else "pkg")
    installer = registry.ReleaseInstaller()
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=registry.STORE, prefix=".nis-update-") as work:
        stage = Path(work) / "stage"
        for asset in files:
            name = asset["name"]
            url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
            await installer.download_verified(url, Path(work) / name, asset["digest"][7:], asset["size"])
            if engine == "llama.cpp":
                installer._extract_zip(Path(work) / name, stage)
        if engine == "ninfer":
            installer.extract_multivolume(Path(work), files[0]["name"], stage)
        installer._assert_contained(stage, list(stage.rglob("*")))
        exe_name = "llama-server.exe" if engine == "llama.cpp" else "ninfer-serve.exe"
        servers = list(stage.rglob(exe_name))
        if len(servers) != 1:
            raise RuntimeError(f"Expected one {exe_name}")
        exe = servers[0]
        result = subprocess.run([str(exe), "--help"], cwd=exe.parent, capture_output=True,
                                timeout=45, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode or b"--port" not in result.stdout + result.stderr:
            raise RuntimeError(f"{exe_name} failed its startup probe")
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            raise RuntimeError(f"{tag} already exists on disk. Existing files preserved.")
        stage.rename(target)
        path = target / exe.relative_to(stage)
        if engine == "llama.cpp":
            entry = {"path": str(path), "build": tag[1:], "sha256": installer.sha256_file(path),
                     "note": "Verified automatic update"}
            db.set_json("backend_candidates", [*(db.get_json("backend_candidates") or []), entry])
            db.set_json("llama_active_candidate", entry)
        else:
            db.set_json("backend_install_ninfer", {"tag": tag, "exe_dir": str(target), "verified": True})
    return {"installed": True, "restart": True}


def provider(db, engine):
    release = None

    def check(version, busy, stage=False):
        nonlocal release
        if engine == "strata":
            return strata_update(stage)
        if engine not in ("llama.cpp", "ninfer") or not version:
            return {"error": "No managed installation"}
        if not stage:
            release = latest_release(engine)
            tag = release["tag_name"]
            return {"available": newer(engine, version, tag), "latest_tag": tag}
        return asyncio.run(install(engine, release, db))
    return check
