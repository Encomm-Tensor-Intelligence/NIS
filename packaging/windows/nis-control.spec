# -*- mode: python ; coding: utf-8 -*-
# NIS control plane — packaged one-dir executable (PyInstaller 6.x)
# Build: .venv/Scripts/pyinstaller packaging/windows/nis-control.spec --noconfirm
# The exe serves the built React UI and the OpenAI-compatible API on 127.0.0.1:7331.
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, "..", ".."))

a = Analysis(
    [os.path.join(ROOT, "services", "control", "launcher.py")],
    pathex=[ROOT],
    binaries=[(os.path.join(ROOT, "tools", "bin", "7zr.exe"), "tools/bin")],
    datas=[
        (os.path.join(ROOT, "apps", "desktop", "ui", "dist"), "ui"),
    ],
    hiddenimports=[
        "uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets.auto", "uvicorn.lifespan.on",
        # Every service module, so a new one (e.g. the pre-download analysis) cannot be
        # left out of the package by accident.
        *collect_submodules("services"),
        "services.control.main", "services.backends.llamacpp", "services.backends.ninfer",
        "services.hub.library", "services.hub.catalog", "services.hub.downloads",
        "services.telemetry.collector", "services.performance.benchmarks",
        "services.performance.competition", "services.optimizer.tuner",
        "anyio._backends._asyncio",
    ],
    excludes=["tkinter", "matplotlib", "numpy", "torch"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="nis-control",
    console=False,
    disable_windowed_traceback=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="nis-control")
