"""Filesystem layout — one source of truth for dev and packaged runs.

Every directory NIS writes to must resolve without depending on the process
working directory or on the (read-only, possibly temporary) bundle directory:

- dev checkout:            ``<repo>/data``, ``<repo>/backend_store``, ``<repo>/models``
- packaged (PyInstaller):  ``%LOCALAPPDATA%\\NIS\\{data,backend_store,models,logs}``

Explicit ``NIS_*`` environment variables always win, which keeps tests and the
desktop launcher in control of the layout.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR_NAME = "NIS"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    """Read-only resources (UI bundle, bundled backends). Never written to.

    This file is ``<repo>/services/paths.py`` (``<bundle>/services/paths.py`` when
    packaged), so the root is two levels up from this file's directory.
    """
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parents[1]


def exe_dir() -> Path:
    return Path(sys.executable).resolve().parent


def _local_app_data() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / APP_DIR_NAME


def data_dir() -> Path:
    """SQLite state, logs, caches, converted artifacts."""
    env = os.environ.get("NIS_DATA_DIR")
    if env:
        return Path(env)
    if is_frozen():
        return _local_app_data() / "data"
    return bundle_root() / "data"


def backend_store_dir() -> Path:
    """User-writable store for downloaded/extracted inference backends."""
    env = os.environ.get("NIS_BACKEND_STORE")
    if env:
        return Path(env)
    if is_frozen():
        return _local_app_data() / "backend_store"
    return bundle_root() / "backend_store"


def bundled_backend_store_dir() -> Path | None:
    """Read-only backends shipped inside the installer, when present."""
    if not is_frozen():
        return None
    for candidate in (exe_dir() / "backend_store", bundle_root() / "backend_store"):
        if candidate.is_dir():
            return candidate
    return None


def backend_store_dirs() -> list[Path]:
    """Search order for installed backends: user store first, then bundled."""
    dirs = [backend_store_dir()]
    bundled = bundled_backend_store_dir()
    if bundled and bundled not in dirs:
        dirs.append(bundled)
    return dirs


def log_dir() -> Path:
    env = os.environ.get("NIS_LOG_DIR")
    if env:
        return Path(env)
    return data_dir() / "logs"


def models_dir() -> Path:
    """Default download destination; a user-chosen folder overrides it in the DB."""
    env = os.environ.get("NIS_MODELS_DIR")
    if env:
        return Path(env)
    if is_frozen():
        return data_dir() / "models"
    return bundle_root() / "models"


def cache_dir() -> Path:
    return data_dir() / "cache"
