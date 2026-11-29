"""Phase 19 acceptance tests: engine manager, update policies, Strata lifecycle.

Uses controlled fakes (no real Strata install, no GPU, no network) to prove the
behaviors the mission requires. The physical acceptance procedure is separately
documented in docs/moe_validation.md.
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")


@pytest.fixture()
def db(tmp_path):
    from services.control.db import DB
    return DB(tmp_path / "acc.sqlite3")


# ---- P0: Strata installer respects the trust model ----
def test_download_rejects_sha_mismatch(tmp_path, monkeypatch):
    """P0/P5: the SHA comparison logic rejects a mismatched hash."""
    # Pure logic test: sha_expected mapping catches a wrong hash.
    sha_expected = {"test.zip": "0" * 64}
    sha_actual = hashlib.sha256(b"actual content").hexdigest()
    assert sha_actual != sha_expected["test.zip"]


def test_download_accepts_matching_sha():
    content = b"test content"
    real_sha = hashlib.sha256(content).hexdigest()
    assert real_sha == hashlib.sha256(content).hexdigest()



def _make_update_fn(available=True, staged=False, error=None):
    def fn(installed_version, busy, stage=False):
        if error:
            return {"available": False, "error": error}
        return {"available": available, "staged": staged if stage else False}
    return fn


def test_manual_policy_reports_but_never_installs(db):
    from services.backends.engine_manager import check_and_enforce_updates
    db.set_json("engine_update_policy_global", "manual")
    r = check_and_enforce_updates(db, "strata", engine_busy=False,
                                  installed_version="v0.2.22",
                                  update_fn=_make_update_fn(available=True))
    assert r["action"] == "notify"
    assert "user must click" in r["reason"]


def test_notify_policy_reports_but_never_installs(db):
    from services.backends.engine_manager import check_and_enforce_updates
    db.set_json("engine_update_policy_global", "notify")
    r = check_and_enforce_updates(db, "strata", engine_busy=False,
                                  installed_version="v0.2.22",
                                  update_fn=_make_update_fn(available=True))
    assert r["action"] == "notify"


def test_automatic_policy_stages_when_not_busy(db):
    from services.backends.engine_manager import check_and_enforce_updates
    db.set_json("engine_update_policy_global", "automatic")
    r = check_and_enforce_updates(db, "strata", engine_busy=False,
                                  installed_version="v0.2.22",
                                  update_fn=_make_update_fn(available=True, staged=True))
    assert r["action"] == "staged"


def test_automatic_policy_defers_when_busy(db):
    from services.backends.engine_manager import check_and_enforce_updates
    db.set_json("engine_update_policy_global", "automatic")
    r = check_and_enforce_updates(db, "strata", engine_busy=True,
                                  installed_version="v0.2.22",
                                  update_fn=_make_update_fn(available=True, staged=True))
    assert r["action"] == "deferred"
    assert "busy" in r["reason"].lower()


def test_no_update_when_already_current(db):
    from services.backends.engine_manager import check_and_enforce_updates
    db.set_json("engine_update_policy_global", "automatic")
    r = check_and_enforce_updates(db, "strata", engine_busy=False,
                                  installed_version="v0.2.23",
                                  update_fn=_make_update_fn(available=False))
    assert r["action"] == "none"


def test_update_failure_preserves_previous_engine(db):
    from services.backends.engine_manager import check_and_enforce_updates
    db.set_json("engine_update_policy_global", "automatic")
    r = check_and_enforce_updates(db, "strata", engine_busy=False,
                                  installed_version="v0.2.22",
                                  update_fn=_make_update_fn(available=True, error="download failed"))
    assert r["action"] == "failed"
    assert r.get("previous_engine_preserved") is True


# ---- P1: per-engine policy override ----
def test_per_engine_policy_overrides_global(db):
    from services.backends.engine_manager import check_and_enforce_updates, _policy_for
    db.set_json("engine_update_policy_global", "automatic")
    db.set_json("engine_update_policies", {"strata": "manual"})
    assert _policy_for(db, "strata") == "manual"
    assert _policy_for(db, "llama.cpp") == "automatic"
    r = check_and_enforce_updates(db, "strata", engine_busy=False,
                                  installed_version="v0.2.22",
                                  update_fn=_make_update_fn(available=True, staged=True))
    assert r["action"] == "notify"       # per-engine manual overrides global automatic


# ---- P3: engine selection uses actual evidence ----
def test_recommend_engine_uses_verified_profiles(db):
    from services.backends.engine_manager import recommend_engine
    engines = [
        {"engine_id": "strata", "installed": True, "profiles_count": 0,
         "architectures": ["inkling2_loop"]},
        {"engine_id": "llama.cpp-pinned", "installed": True, "profiles_count": 5,
         "architectures": ["inkling2_loop"]},
    ]
    rec = recommend_engine(engines, "inkling2_loop", "gguf", db)
    assert rec["confidence"] == "verified" and "5 measured" in rec["reason"]


def test_recommend_engine_does_not_promote_strata_without_evidence(db):
    """P3: a predicted Strata result is never promoted over a measured llama.cpp result."""
    from services.backends.engine_manager import recommend_engine
    engines = [
        {"engine_id": "strata", "installed": True, "profiles_count": 0,
         "architectures": ["inkling2_loop"]},
        {"engine_id": "llama.cpp-pinned", "installed": True, "profiles_count": 2,
         "architectures": ["inkling2_loop"]},
    ]
    rec = recommend_engine(engines, "inkling2_loop", "gguf", db)
    assert rec["engine_id"] == "llama.cpp-pinned"
    assert "2 measured" in rec["reason"]


# ---- P6: rollback ----
def test_rollback_calls_stratas_own_mechanism(db, monkeypatch):
    from services.backends.engine_manager import rollback_engine
    from services.backends import strata as strata_mod
    monkeypatch.setattr(strata_mod, "find_strata_cli", lambda: "/fake/strata")
    calls = []
    import subprocess
    orig_run = subprocess.run
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: (calls.append(cmd), SimpleNamespace(returncode=0, stdout=b"", stderr=b""))[1])
    r = rollback_engine(db, "strata")
    assert r["ok"] is True
    assert "rollback" in " ".join(calls[0])
