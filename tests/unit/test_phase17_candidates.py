"""Phase 17: alternate-backend candidate registry (managed, never auto-activated)."""
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")


@pytest.fixture()
def control_env(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("NIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("NIS_MODELS_DIR", str(tmp_path / "models"))
    control = importlib.import_module("services.control.main")
    from services.control.db import DB
    db = DB(tmp_path / "cand.sqlite3")
    monkeypatch.setattr(control, "db", db)
    exe = tmp_path / "fake-llama-server.exe"
    exe.write_bytes(b"MZ")
    yield control, db, exe, tmp_path


@pytest.mark.asyncio
async def test_register_probe_reject_missing_path(control_env):
    control, db, exe, tmp_path = control_env
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as e:
        await control.register_llama_candidate(control.CandidateRegisterRequest(
            path=str(tmp_path / "nope.exe")))
    assert "not found" in e.value.detail


@pytest.mark.asyncio
async def test_register_rejects_a_candidate_that_fails_its_probe(control_env, monkeypatch):
    control, db, exe, tmp_path = control_env
    from fastapi import HTTPException
    monkeypatch.setattr(control, "LlamaCppAdapter",
                        lambda p: (_ for _ in ()).throw(FileNotFoundError(p)))
    with pytest.raises(HTTPException) as e:
        await control.register_llama_candidate(control.CandidateRegisterRequest(path=str(exe)))
    assert "version probe" in e.value.detail
    assert db.get_json("backend_candidates") is None          # nothing stored on failure


@pytest.mark.asyncio
async def test_register_list_and_remove_round_trip(control_env, monkeypatch):
    control, db, exe, tmp_path = control_env
    manifest = SimpleNamespace(build="12833", commit="abc1234", executable_version="b12833-abc",
                               executable_sha256="c" * 64)
    probed = {"path": str(exe)}

    class FakeAdapter:
        def __init__(self, p):
            pass
        async def probe(self):
            return manifest
        def moe_capabilities(self):
            return {"flags": {}}
    FakeAdapter.manifest = manifest
    monkeypatch.setattr(control, "LlamaCppAdapter", FakeAdapter)
    monkeypatch.setattr(control, "Path", control.Path)          # real Path for resolve()
    r = await control.register_llama_candidate(control.CandidateRegisterRequest(
        path=str(exe), note="phase17 candidate"))
    assert r["registered"] is True
    assert r["candidate"]["build"] == "12833" and r["candidate"]["present"] is True
    listing = await control.list_llama_candidates()
    assert listing["candidates"] and listing["candidates"][0]["build"] == "12833"
    # Duplicate registration is refused.
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as e:
        await control.register_llama_candidate(control.CandidateRegisterRequest(path=str(exe)))
    assert e.value.status_code == 409
    # Removal works, then the listing is empty.
    await control.remove_llama_candidate(str(exe))
    assert (await control.list_llama_candidates())["candidates"] == []


@pytest.mark.asyncio
async def test_duplicates_are_detected_by_identity_not_path(control_env, monkeypatch):
    """Two paths pointing at the SAME binary (build+sha) are distinct candidates here —
    but the registry stores the sha so /api/backends can show when a candidate's build
    matches the active adapter (the actual dup-protection happens at evidence level)."""
    control, db, exe, tmp_path = control_env
    exe2 = tmp_path / "copy.exe"
    exe2.write_bytes(b"MZ")
    manifest = SimpleNamespace(build="12833", commit="abc", executable_version="v",
                               executable_sha256="c" * 64)

    class FakeAdapter:
        def __init__(self, p):
            pass
        async def probe(self):
            return manifest
        def moe_capabilities(self):
            return {}
    FakeAdapter.manifest = manifest
    monkeypatch.setattr(control, "LlamaCppAdapter", FakeAdapter)
    await control.register_llama_candidate(control.CandidateRegisterRequest(path=str(exe)))
    await control.register_llama_candidate(control.CandidateRegisterRequest(path=str(exe2)))
    listing = await control.list_llama_candidates()
    sha_set = {c["sha256"] for c in listing["candidates"]}
    assert len(sha_set) == 1          # same binary content: same identity, both registered


@pytest.mark.asyncio
async def test_activate_requires_registration_and_valid_probe(control_env, monkeypatch):
    control, db, exe, tmp_path = control_env
    from fastapi import HTTPException
    # Unregistered path: 404.
    with pytest.raises(HTTPException) as e:
        await control.activate_llama_candidate(control.CandidateActivateRequest(path=str(exe)))
    assert e.value.status_code == 404
    # Register with a good probe, then activate.
    manifest = SimpleNamespace(build="12833", commit="abc", executable_version="v",
                               executable_sha256="c" * 64)

    class FakeAdapter:
        manifest = None
        def __init__(self, p):
            pass
        async def probe(self):
            return manifest
        def moe_capabilities(self):
            return {}
    FakeAdapter.manifest = manifest
    monkeypatch.setattr(control, "LlamaCppAdapter", FakeAdapter)
    await control.register_llama_candidate(control.CandidateRegisterRequest(path=str(exe)))
    r = await control.activate_llama_candidate(control.CandidateActivateRequest(path=str(exe)))
    assert r["activated"] == str(exe) and "next control-plane start" in r["takes_effect"]
    assert r["stable_binary_untouched"] is True
    pref = db.get_json("llama_active_candidate")
    assert pref and pref["path"] == str(exe) and pref["build"] == "12833"
    # Deactivate clears the preference.
    await control.deactivate_llama_candidate()
    assert db.get_json("llama_active_candidate") is None


def test_get_adapter_prefers_activated_candidate_but_falls_back(control_env, monkeypatch):
    """Phase 17 Step 6: switching engines is possible without replacing the stable binary
    or losing profiles — get_adapter honors the stored candidate and falls back to the
    pinned build when the candidate file disappears."""
    control, db, exe, tmp_path = control_env
    monkeypatch.setattr(control, "BACKEND_EXE", str(exe))
    real_exe = tmp_path / "candidate-llama-server.exe"
    real_exe.write_bytes(b"MZ")
    manifest = SimpleNamespace(build="12833", commit="abc", executable_version="v",
                               executable_sha256="c" * 64)
    created = []

    class FakeAdapter:
        def __init__(self, path):
            self.exe = path
            self.manifest = manifest
            created.append(path)
        async def probe(self):
            return manifest
        def moe_capabilities(self):
            return {}
    monkeypatch.setattr(control, "LlamaCppAdapter", FakeAdapter)
    control._state["adapter"] = None
    # No preference: the pinned build is used.
    a = control.get_adapter()
    assert str(created[-1]) == str(exe)
    # Preference set to a MISSING path: falls back, does not raise.
    db.set_json("llama_active_candidate", {"path": str(tmp_path / "gone.exe"), "build": "x"})
    control._state["adapter"] = None
    a = control.get_adapter()
    assert str(created[-1]) == str(exe)
    # Preference set to an EXISTING candidate: the candidate becomes the adapter.
    db.set_json("llama_active_candidate", {"path": str(real_exe), "build": "12833"})
    control._state["adapter"] = None
    a = control.get_adapter()
    assert str(created[-1]) == str(real_exe)
    assert control._state["active_candidate"]["build"] == "12833"
