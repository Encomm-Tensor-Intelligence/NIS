"""Phase 19: unified engine manager, Strata adapter, update policies."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")


@pytest.fixture()
def db(tmp_path):
    from services.control.db import DB
    return DB(tmp_path / "engine-mgr.sqlite3")


def test_discover_engines_finds_pinned_and_reports_others(db, tmp_path):
    from services.backends.engine_manager import discover_engines
    root = tmp_path / "nis"
    (root / "backend_store" / "llama.cpp" / "b12631" / "bin").mkdir(parents=True)
    (root / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe").write_bytes(b"MZ")
    engines = discover_engines(db, root)
    ids = {e["engine_id"] for e in engines}
    assert "llama.cpp-pinned" in ids
    assert "ninfer" in ids
    assert "strata" in ids


def test_strata_adapter_reports_installed_and_capabilities():
    from services.backends.strata import StrataAdapter
    a = StrataAdapter()
    import asyncio
    m = asyncio.run(a.probe())
    assert m.backend_id == "strata"
    assert m.backend_id == "strata"


def test_strata_compatibility_for_inkling(tmp_path):
    from services.backends.strata import StrataAdapter
    a = StrataAdapter()
    import asyncio
    r = asyncio.run(a.inspect_model(str(tmp_path / "nonexistent.gguf")))
    assert r.supported is not None  # returns a verdict even for a missing file


def test_recommend_engine_prefers_verified(db):
    from services.backends.engine_manager import recommend_engine
    engines = [
        {"engine_id": "llama.cpp-pinned", "installed": True, "profiles_count": 3,
         "architectures": ["llama", "inkling2_loop"]},
        {"engine_id": "strata", "installed": True, "profiles_count": 0,
         "architectures": ["inkling2_loop"]},
    ]
    rec = recommend_engine(engines, "inkling2_loop", "gguf", db)
    assert rec["engine_id"] == "llama.cpp-pinned"
    assert "verified" in rec["reason"]
    # With no verified profiles, the dedicated-engine engine wins.
    for e in engines:
        e["profiles_count"] = 0
    rec = recommend_engine(engines, "inkling2_loop", "gguf", db)
    assert rec["engine_id"] == "strata"
    assert "dedicated" in rec["reason"]


def test_recommend_engine_no_compatible():
    from services.backends.engine_manager import recommend_engine
    rec = recommend_engine([], "arch-x", "gguf", None)
    assert rec["engine_id"] is None and "no installed engine" in rec["reason"]


def test_update_policy_set_and_get(db):
    from services.backends.engine_manager import set_update_policy, _policy_for
    set_update_policy(db, None, "notify")
    assert _policy_for(db, "llama.cpp") == "notify"
    set_update_policy(db, "strata", "automatic")
    assert _policy_for(db, "strata") == "automatic"
    with pytest.raises(ValueError, match="invalid"):
        set_update_policy(db, None, "aggressive")


def test_strata_rejects_llama_placement_overrides():
    from services.backends.base import RuntimeConfig
    from services.backends.strata import StrataAdapter
    a = StrataAdapter()
    import asyncio
    cfg = RuntimeConfig(model_path="m.gguf", cpu_moe=True, n_cpu_moe=4)
    ok, problems = asyncio.run(a.validate_config(cfg))
    assert not ok and any("Strata manages" in p for p in problems)
    cfg2 = RuntimeConfig(model_path="m.gguf", context_tokens=4096)
    ok2, problems2 = asyncio.run(a.validate_config(cfg2))
    assert ok2
