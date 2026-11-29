"""Unified engine manager: discovers, tracks and recommends inference engines.

Phase 19 — one management layer over llama.cpp (pinned + candidates), NInfer and
Strata. Each installed engine reports its identity (version, build, sha256),
compatibility (which model architectures it supports), update availability, and
its measured performance profiles.

Update policies (user-selectable, global or per-engine):
  manual    — check for updates, display, never install without user action
  notify    — check periodically while running, display availability
  automatic — download and stage verified compatible releases when safe;
              never install while a model is loaded or a benchmark is running

Compatibility levels (per model × engine):
  verified        — loaded and answered correctly on this computer
  documented      — supported according to official docs, not locally tested
  potential       — the format/architecture is accepted but not confirmed
  unsupported     — the engine does not support this architecture or format
  unknown         — not enough information

Engine switching never loses profiles: they are fingerprint-gated per executable
hash, so each engine keeps its own verified winners.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .llamacpp import LlamaCppAdapter
from .strata import StrataAdapter, find_strata_cli, find_engine_components as find_strata_components

# The pinned b12631 is never replaced; candidates are managed separately.
VALID_POLICIES = ("manual", "notify", "automatic")
COMPAT_LEVELS = ("verified", "documented", "potential", "unsupported", "unknown")


def discover_engines(db: Any, root: Path) -> list[dict[str, Any]]:
    """Discover all installed inference engines and their status.

    Returns a list of engine-card dicts for the UI and the recommendation engine.
    Each card contains: engine_id, name, provider, installed, version, build,
    sha256, architectures, active, profiles_count, update_policy, notes.
    """
    engines: list[dict[str, Any]] = []
    # 1) The pinned llama.cpp build (always present, always active unless a candidate is activated).
    pinned_exe = root / "backend_store" / "llama.cpp" / _pinned_build(db) / "bin" / "llama-server.exe"
    if pinned_exe.is_file():
        engines.append(_llama_engine_card(db, "llama.cpp-pinned", pinned_exe, active=_is_active(db, str(pinned_exe))))
    # 2) llama.cpp candidates (registered but not activated).
    for c in db.get_json("backend_candidates") or []:
        p = Path(c["path"])
        if p.is_file():
            engines.append(_llama_engine_card(db, f"llama.cpp-{c.get('build', '?')}", p,
                                              active=_is_active(db, c["path"]), candidate=True))
    # 3) ninfer (discovered from the backend store or registry).
    ninfer = _find_ninfer(root)
    if ninfer:
        engines.append({"engine_id": "ninfer", "name": "NInfer", "provider": "ninfer-all",
                        "installed": True, "path": ninfer, "active": False,
                        "profiles_count": _profile_count(db, "ninfer"),
                        "update_policy": _policy_for(db, "ninfer"),
                        "notes": ["native .ninfer artifact support; separate artifact format"]})
    else:
        engines.append({"engine_id": "ninfer", "name": "NInfer", "provider": "ninfer-all",
                        "installed": False, "active": False, "profiles_count": 0,
                        "update_policy": _policy_for(db, "ninfer"),
                        "notes": ["not installed; managed installer available in Diagnostics"]})
    # 4) Strata.
    cli = find_strata_cli()
    components = find_strata_components()
    strata_installed = bool(cli or components)
    engines.append({"engine_id": "strata", "name": "Strata", "provider": "Niko1221/Strata",
                    "installed": strata_installed, "cli_path": cli,
                    "components": len(components), "active": False,
                    "profiles_count": _profile_count(db, "strata"),
                    "update_policy": _policy_for(db, "strata"),
                    "architectures": sorted({c.get("arch", "?") for c in components}),
                    "notes": ["EXPERIMENTAL adapter; dedicated strata-inkling engine for Inkling-2-Mini",
                              "MIT license; OpenAI-compatible API; GGUF import supported"]})
    return engines


def recommend_engine(engines: list[dict[str, Any]], model_arch: str | None,
                     model_format: str, db: Any) -> dict[str, Any]:
    """Recommend the best engine for a model, with the reason.

    Priority: verified-faster > only-compatible > documented-compatible > prediction.
    """
    compatible = [e for e in engines if e.get("installed") and _supports_arch(e, model_arch, model_format)]
    if not compatible:
        return {"engine_id": None, "reason": "no installed engine supports this model's architecture"}
    # Prefer engines with verified profiles (real measurements on this machine).
    verified = [e for e in compatible if e.get("profiles_count", 0) > 0]
    if verified:
        best = max(verified, key=lambda e: e.get("profiles_count", 0))
        return {"engine_id": best["engine_id"],
                "reason": f"verified faster ({best['profiles_count']} measured profile(s) on this computer)",
                "confidence": "verified"}
    # Only one compatible engine? Recommend it.
    if len(compatible) == 1:
        return {"engine_id": compatible[0]["engine_id"],
                "reason": "only compatible engine installed", "confidence": "documented"}
    # Multiple compatible, none verified: prefer the one with dedicated architecture support.
    dedicated = [e for e in compatible if e.get("engine_id") == "strata" and
                 model_arch in (e.get("architectures") or [])]
    if dedicated:
        return {"engine_id": "strata",
                "reason": f"dedicated Strata engine for '{model_arch}' (prediction awaiting validation)",
                "confidence": "documented"}
    return {"engine_id": compatible[0]["engine_id"],
            "reason": "predicted compatible; run Auto Optimize to verify",
            "confidence": "potential"}


def _pinned_build(db: Any) -> str:
    from ..backends.registry import BACKEND_CATALOG
    return BACKEND_CATALOG.get("llama.cpp", {}).get("installed", "b12631")


def _is_active(db: Any, path: str) -> bool:
    pref = db.get_json("llama_active_candidate") or {}
    return pref.get("path") == path


def _find_ninfer(root: Path) -> str | None:
        return None  # ninfer discovery is in the control plane (find_ninfer_exe), not the registry


def _profile_count(db: Any, backend_id: str) -> int:
    try:
        rows = db.query("SELECT COUNT(*) c FROM profiles WHERE backend_id=? AND validation_state='validated'",
                        (backend_id,))
        return rows[0]["c"] if rows else 0
    except Exception:
        return 0


def _policy_for(db: Any, engine_id: str) -> str:
    per_engine = db.get_json("engine_update_policies") or {}
    return per_engine.get(engine_id) or db.get_json("engine_update_policy_global") or "manual"


def _llama_engine_card(db: Any, engine_id: str, exe: Path, *, active: bool,
                       candidate: bool = False) -> dict[str, Any]:
    sha = _quick_sha(exe)
    return {"engine_id": engine_id, "name": "llama.cpp", "provider": "ggml-org",
            "installed": True, "path": str(exe), "sha256": sha,
            "active": active, "candidate": candidate,
            "profiles_count": _profile_count(db, "llama.cpp"),
            "update_policy": _policy_for(db, "llama.cpp"),
            "architectures": ["llama", "qwen2", "qwen3", "qwen3moe", "gemma", "inkling2_loop",
                              "qwen35moe", "smallthinker", "lfm3"],
            "notes": []}


def _supports_arch(engine: dict[str, Any], arch: str | None, fmt: str) -> bool:
    if not arch:
        return bool(engine.get("installed"))
    archs = engine.get("architectures") or []
    if arch in archs:
        return True
    # Strata has per-architecture engines; the adapter declares them.
    if engine.get("engine_id") == "strata":
        from .strata import STRATA_ARCH_ENGINES
        return arch in STRATA_ARCH_ENGINES
    return bool(archs) is False or len(archs) > 5   # llama.cpp supports most known archs


def _quick_sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "unavailable"


def set_update_policy(db: Any, engine_id: str | None, policy: str) -> dict[str, Any]:
    """Set the update policy: global (engine_id=None) or per-engine."""
    if policy not in ("manual", "notify", "automatic"):
        raise ValueError(f"invalid update policy: {policy}")
    if engine_id is None:
        db.set_json("engine_update_policy_global", policy)
    else:
        policies = db.get_json("engine_update_policies") or {}
        policies[engine_id] = policy
        db.set_json("engine_update_policies", policies)
    return {"engine_id": engine_id, "policy": policy}


# ---------------------------------------------------------------------------
# P1 — real update-policy enforcement (not just storage)
# ---------------------------------------------------------------------------
def check_and_enforce_updates(db: Any, engine_id: str, *,
                              engine_busy: bool = False,
                              installed_version: str | None = None,
                              update_fn: Any = None) -> dict[str, Any]:
    """Check for updates and act according to the policy. Real behavior, not storage.

    Policy actions:
      manual    → report available update; nothing downloaded or installed
      notify    → same as manual (the UI surfaces the banner)
      automatic → download and stage the update; install only when the engine
                  is not busy (no active inference or benchmark)

    ``update_fn`` is injectable for testing: it receives (installed_version, engine_busy)
    and returns a dict with ``available``, ``staged``, ``installed`` keys.

    Never interrupts active inference. On failure, preserves the previous engine.
    """
    policy = _policy_for(db, engine_id)
    if policy not in VALID_POLICIES:
        return {"engine_id": engine_id, "policy": policy, "action": "none",
                "reason": f"invalid policy '{policy}'"}
    if update_fn is None:
        from .strata_installer import check_updates as default_check

        def update_fn(iv, busy, stage=False):   # noqa: E306
            info = default_check(iv)
            if stage and info.get("available") and not busy:
                # Automatic policy: download and stage now; install happens at a safe
                # restart. Strata's own updater keeps the previous engine on failure.
                from pathlib import Path
                from .strata_installer import download_release_assets
                dest = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata" / "updates"
                try:
                    dl = download_release_assets(dest, tag=info.get("latest_tag"))
                    info = {**info, "staged": bool(dl.get("ok")),
                            "staged_files": [f["name"] for f in (dl.get("downloaded") or [])]}
                except Exception as e:  # noqa: BLE001
                    info = {**info, "staged": False, "error": str(e)[:200]}
            return info

    base = {"engine_id": engine_id, "policy": policy,
            "engine_busy": engine_busy, "installed_version": installed_version}
    try:
        info = update_fn(installed_version, engine_busy)
    except Exception as e:  # noqa: BLE001 — an unreachable checker is a failed check, never a crash
        return {**base, "action": "failed", "reason": f"{type(e).__name__}: {str(e)[:180]}",
                "update_available": None, "previous_engine_preserved": True}
    if info.get("error"):
        return {**base, "action": "failed", "reason": info["error"],
                "previous_engine_preserved": True}
    available = info.get("available", False)
    base["update_available"] = available

    if not available:
        return {**base, "action": "none", "reason": "already up to date"}
    if engine_busy:
        return {**base, "action": "deferred",
                "reason": "engine is busy (model loaded or benchmark running); update deferred"}

    if policy in ("manual", "notify"):
        return {**base, "action": "notify",
                "reason": f"policy '{policy}' reports the update; user must click Install",
                "latest_tag": info.get("latest_tag"), "release_notes": info.get("release_notes")}

    # automatic: download and stage
    if info.get("staged"):
        return {**base, "action": "staged", "reason": "update downloaded and staged; "
                "will be installed at the next safe restart"}
    # Attempt to stage (download without installing)
    try:
        result = update_fn(installed_version, engine_busy, stage=True)
    except Exception as e:  # noqa: BLE001
        return {**base, "action": "failed", "reason": f"staging failed: {type(e).__name__}: {str(e)[:160]}",
                "update_available": True, "previous_engine_preserved": True}
    if result.get("staged"):
        return {**base, "action": "staged", "reason": "update downloaded and staged; "
                "will be installed at the next safe restart"}
    return {**base, "action": "failed", "reason": result.get("error", "download failed"),
            "previous_engine_preserved": True}


def is_engine_busy(db: Any, runtime_state: str | None = None,
                   active_benchmark: bool = False) -> bool:
    """Whether an engine is currently busy (model loaded or benchmark running)."""
    if active_benchmark:
        return True
    return runtime_state in ("loading", "ready", "starting")


def rollback_engine(db: Any, engine_id: str, rollback_fn: Any = None) -> dict[str, Any]:
    """Roll back to the last known-good version using Strata's own mechanism."""
    if rollback_fn:
        return rollback_fn(engine_id)
    from .strata import find_strata_cli
    cli = find_strata_cli()
    if not cli:
        return {"ok": False, "error": "Strata CLI not found"}
    cmd = [cli, "components", "rollback"]
    import subprocess
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return {"ok": proc.returncode == 0, "output": (proc.stdout + proc.stderr)[:500]}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}
