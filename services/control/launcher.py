"""Packaged entry point for the NIS control plane (PyInstaller target).

Serves the bundled React UI + REST/WS + OpenAI-compatible API on 127.0.0.1:7331.
Data directory resolves next to the executable so a packaged install keeps its
SQLite library, model folders registration and logs in one place.
"""
import os
import sys
from pathlib import Path


def _data_dir() -> Path:
    if os.environ.get("NIS_DATA_DIR"):
        return Path(os.environ["NIS_DATA_DIR"])
    # PyInstaller: sys.executable is nis-control.exe; repo dev runs use this file's dir
    if getattr(sys, "frozen", False):
        # installed under Program Files: per-user data MUST go to %LOCALAPPDATA%
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "NIS" / "data"
    return Path(__file__).resolve().parents[2] / "data"


os.environ.setdefault("NIS_DATA_DIR", str(_data_dir()))


def main() -> None:
    # One code path for "run until stopped" (clean shutdown, parent watch) for the packaged
    # executable and for `python -m services.control.main` alike.
    from services.control.main import serve

    serve()


if __name__ == "__main__":
    main()
