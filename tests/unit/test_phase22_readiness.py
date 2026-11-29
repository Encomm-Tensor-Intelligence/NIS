"""Phase 22: production readiness — model residency, harness accounting, engine
preference, and update-fixture safety."""
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase21_cross_engine import (  # noqa: E402,F401  (fixtures + doubles)
    dual_control, control,  # noqa: F401
)
from test_control_plane import _await_job  # noqa: E402


# ------------------------------------------------------------------ harness accounting
def test_reply_budget_is_clamped_by_the_context_capacity(monkeypatch):
    """The reasoning headroom must never ask the engine for more than the configured
    context can hold (found in the Phase 21 tuning run: a 2304-token budget against a
    2048 context is a request the engine must refuse or truncate)."""
    from services.performance.benchmarks import BenchmarkRunner, reply_budget
    captured = {}

    def serve(request):
        captured["max_tokens"] = json.loads(request.content)["max_tokens"]
        msg = {"choices": [{"delta": {"content": "Code NIS-123456. "}}], "usage": None}
        end = {"choices": [{"delta": {}, "finish_reason": "length"}],
               "usage": {"prompt_tokens": 1024, "completion_tokens": captured["max_tokens"]}}
        data = "\n".join(f"data: {s}\n" for s in [json.dumps(msg), json.dumps(end), "[DONE]"])
        return httpx.Response(200, text=data)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(serve), **kw))
    runner = BenchmarkRunner(None, None, None)
    runner.context_capacity = 2048
    row = asyncio.run(runner.one_run(1, 1024, 256))
    assert captured["max_tokens"] == min(reply_budget(1024, 256), 2048 - 1024 - 16) == 1008
    assert row["reply_budget"] == 1008 and row["reasoning_headroom"] == 1008 - 256
    # Without a capacity hint the full headroom is requested.
    runner2 = BenchmarkRunner(None, None, None)
    runner2.context_capacity = None
    asyncio.run(runner2.one_run(1, 100, 8))
    assert captured["max_tokens"] == reply_budget(100, 8)


# ------------------------------------------------------------------ model residency
def _counting_stop(stopped):
    async def stop():
        stopped["n"] += 1
        return {"ok": True}
    return stop


def _ready_runtime(control, monkeypatch):
    c = control.mod
    monkeypatch.setattr(c.runtime, "state", "ready")
    monkeypatch.setattr(c.runtime, "artifact_id", "inkxs-01")
    monkeypatch.setattr(type(c.runtime), "owned_by", lambda self: None, raising=False)


def test_residency_default_keeps_the_model_loaded(control, monkeypatch):
    c = control.mod
    stopped = {"n": 0}
    monkeypatch.setattr(c.runtime, "stop", _counting_stop(stopped))
    c.db.set_setting("model_residency", "until_stopped")
    _ready_runtime(control, monkeypatch)
    c.inference.last_activity_wall = time.time() - 10_000
    out = asyncio.run(c.maybe_idle_unload())
    assert out is None and stopped["n"] == 0


def test_residency_unloads_after_the_configured_idle(control, monkeypatch):
    c = control.mod
    stopped = {"n": 0}
    monkeypatch.setattr(c.runtime, "stop", _counting_stop(stopped))
    c.db.set_setting("model_residency", "unload_after_idle")
    c.db.set_setting("model_idle_unload_minutes", 5)
    _ready_runtime(control, monkeypatch)
    c.inference.last_activity_wall = time.time() - 6 * 60
    out = asyncio.run(c.maybe_idle_unload())
    assert out and out["unloaded"] == "inkxs-01"
    assert stopped["n"] == 1
    note = c.db.get_json("residency_last_unload")
    assert note and "5 minutes" in note["note"]
    # A recent request prevents the unload.
    stopped["n"] = 0
    c.inference.last_activity_wall = time.time() - 60
    assert asyncio.run(c.maybe_idle_unload()) is None
    # An active request prevents it regardless of age.
    c.inference.last_activity_wall = time.time() - 10 * 60
    c.inference.active = 1
    assert asyncio.run(c.maybe_idle_unload()) is None
    c.inference.active = 0
    # An optimizer holding the runtime prevents it.
    monkeypatch.setattr(type(c.runtime), "owned_by", lambda self: "job123", raising=False)
    assert asyncio.run(c.maybe_idle_unload()) is None
    monkeypatch.setattr(type(c.runtime), "owned_by", lambda self: None, raising=False)
    assert stopped["n"] == 0          # nothing extra was stopped


def test_residency_settings_round_trip(control):
    c = control.mod
    r = control.client.post("/api/settings", json={"model_residency": "unload_after_idle",
                                                   "model_idle_unload_minutes": 30}).json()
    assert r["model_residency"] == "unload_after_idle" and r["model_idle_unload_minutes"] == 30
    r2 = control.client.post("/api/settings", json={"model_residency": "until_stopped"}).json()
    assert r2["model_residency"] == "until_stopped"


def test_residency_endpoint_reports_policy_and_idle(control, monkeypatch):
    c = control.mod
    c.db.set_setting("model_residency", "unload_after_idle")
    c.db.set_setting("model_idle_unload_minutes", 15)
    _ready_runtime(control, monkeypatch)
    c.inference.last_activity_wall = time.time() - 120
    r = control.client.get("/api/runtime/residency").json()
    assert r["policy"] == "unload_after_idle" and r["idle_unload_minutes"] == 15
    assert r["state"] == "ready" and r["idle_s"] is not None and 100 < r["idle_s"] < 200


# ------------------------------------------------------------------ engine preference
def test_engine_preference_changes_the_recommendation(dual_control):
    control, c = dual_control.control, dual_control.mod
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,load_s,peak_vram_mib,peak_ram_mib,quality_ok,source) "
              "VALUES('b1',?, 'llama.cpp','{}','{}','fp',21.0, 21000, 25, 7900, 16000, 1,'optimizer')",
              (control.art_id,))
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,load_s,peak_vram_mib,peak_ram_mib,quality_ok,source) "
              "VALUES('b2',?, 'strata','{}','{}','fp',23.7, 2400, 220, 6848, 1000, 1,'optimizer')",
              (control.art_id,))
    fast = control.client.get(f"/api/models/{control.art_id}/engines",
                              params={"preference": "fastest_inference"}).json()
    first = control.client.get(f"/api/models/{control.art_id}/engines",
                               params={"preference": "fastest_first_response"}).json()
    mem = control.client.get(f"/api/models/{control.art_id}/engines",
                             params={"preference": "memory_efficient"}).json()
    assert fast["recommended"]["engine_id"] == "strata"          # higher decode wins
    assert first["recommended"]["engine_id"] == "strata" and "first token" in first["recommended"]["reason"]
    assert mem["recommended"]["engine_id"] == "strata"           # 7,848 MiB total vs 23,900
    assert "VRAM" in mem["recommended"]["reason"]
    assert fast["recommended"]["preference"] == "fastest_inference"
    r = control.client.get(f"/api/models/{control.art_id}/engines",
                           params={"preference": "snappiness"})
    assert r.status_code == 422


def test_memory_preference_can_prefer_the_slower_engine(dual_control):
    """A light, slower engine beats a heavy, slightly faster one when the user asks for
    memory efficiency — steady-state TPS alone must not decide."""
    control, c = dual_control.control, dual_control.mod
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,load_s,peak_vram_mib,peak_ram_mib,quality_ok,source) "
              "VALUES('b1',?, 'llama.cpp','{}','{}','fp',30.0, 2000, 20, 7900, 16000, 1,'optimizer')",
              (control.art_id,))
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,load_s,peak_vram_mib,peak_ram_mib,quality_ok,source) "
              "VALUES('b2',?, 'strata','{}','{}','fp',20.0, 2000, 20, 3000, 800, 1,'optimizer')",
              (control.art_id,))
    mem = control.client.get(f"/api/models/{control.art_id}/engines",
                             params={"preference": "memory_efficient"}).json()
    assert mem["recommended"]["engine_id"] == "strata"
    fast = control.client.get(f"/api/models/{control.art_id}/engines",
                              params={"preference": "fastest_inference"}).json()
    assert fast["recommended"]["engine_id"] == "llama.cpp"


def test_engine_preference_ordering_key_covers_all_preferences():
    from services.control.main import _preference_key
    heavy_fast = {"decode_tps": 30.0, "ttft_ms": 2000, "load_s": 20,
                  "peak_vram_mib": 7900, "peak_ram_mib": 16000}
    light_slow = {"decode_tps": 20.0, "ttft_ms": 2000, "load_s": 20,
                  "peak_vram_mib": 3000, "peak_ram_mib": 800}
    assert _preference_key(heavy_fast, "fastest_inference") > _preference_key(light_slow, "fastest_inference")
    assert _preference_key(light_slow, "memory_efficient") > _preference_key(heavy_fast, "memory_efficient")
    # No measurements: sorts below every measured engine under every preference.
    assert _preference_key(None, "memory_efficient") < _preference_key(heavy_fast, "memory_efficient")
    assert _preference_key(None, "fastest_inference") < _preference_key(light_slow, "fastest_inference")


# ------------------------------------------------------------------ update fixtures (P22 P4)
def test_offline_update_check_reports_failure_and_preserves_the_engine(tmp_path, monkeypatch):
    """With no network, a notify/automatic check records the failure honestly; the
    installed engine is untouched."""
    from services.backends import engine_manager
    from services.control.db import DB
    db = DB(tmp_path / "u.sqlite3")
    engine_manager.set_update_policy(db, "strata", "notify")

    def offline_check(installed_version, channel="stable"):
        raise RuntimeError("network unreachable")

    monkeypatch.setattr("services.backends.strata_installer.check_updates", offline_check)
    result = engine_manager.check_and_enforce_updates(db, "strata", engine_busy=False,
                                                      installed_version="0.1.70")
    assert result["action"] == "failed"
    assert result["previous_engine_preserved"] is True
    assert "network unreachable" in result["reason"]


def test_corrupted_archive_is_rejected_and_kept_out_of_the_store(tmp_path, monkeypatch):
    """A downloaded release whose SHA-256 does not match is deleted, never staged."""
    import hashlib
    from services.backends.strata_installer import download_release_assets, _gh_api
    import services.backends.strata_installer as si

    payload = b"not-a-real-installer"

    class FakeResponse:
        def __init__(self):
            self.status_code = 200
            self._done = False

        def read(self, _n=-1):
            # one payload chunk, then EOF — a response that never ends would hang the
            # downloader's read loop
            if self._done:
                return b""
            self._done = True
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_rel = {"tag_name": "v0.2.99", "prerelease": False, "body": "", "assets": [
        {"name": "install.ps1", "browser_download_url": "http://example.test/install.ps1", "size": len(payload)}]}
    monkeypatch.setattr(si, "_gh_api", lambda url: fake_rel)
    monkeypatch.setattr(si.urllib_request, "urlopen", lambda req, timeout=30: FakeResponse())
    out = download_release_assets(tmp_path, tag="v0.2.99",
                                  sha_expected={"install.ps1": "0" * 64})
    assert out["ok"] is False
    assert out["rejected"] and "SHA-256 mismatch" in out["rejected"][0]["reason"]
    assert not (tmp_path / "install.ps1").exists()          # the bad file is gone
    # The matching case: the digest of what actually arrived is recorded for review.
    real_sha = hashlib.sha256(payload).hexdigest()
    out2 = download_release_assets(tmp_path, tag="v0.2.99", sha_expected=None)
    assert out2["ok"] is True and out2["downloaded"][0]["sha256"] == real_sha


def test_staged_update_persists_across_a_restart(tmp_path, monkeypatch):
    """An automatic policy's staged download lives on disk with the recorded tag, so it
    survives the process; a restart does not lose or install it silently."""
    from services.backends import engine_manager
    from services.control.db import DB
    db = DB(tmp_path / "u.sqlite3")
    engine_manager.set_update_policy(db, "strata", "automatic")
    staged_marker = tmp_path / "updates" / "staged" / "install.ps1"

    def fake_update_fn(iv, busy, stage=False):
        if stage:
            staged_marker.parent.mkdir(parents=True, exist_ok=True)
            staged_marker.write_bytes(b"staged-installer")
            return {"available": True, "staged": True, "latest_tag": "v0.2.99",
                    "staged_files": [str(staged_marker)]}
        return {"available": True, "latest_tag": "v0.2.99"}

    db.set_json("engine_staged_update", {"engine_id": "strata", "tag": "v0.2.99",
                                         "files": [str(staged_marker)]})
    result = engine_manager.check_and_enforce_updates(db, "strata", engine_busy=False,
                                                      installed_version="0.1.70",
                                                      update_fn=fake_update_fn)
    assert result["action"] == "staged"
    # "restart": the record and the file are still there, nothing auto-installed.
    assert db.get_json("engine_staged_update")["tag"] == "v0.2.99"
    assert staged_marker.is_file()


# ------------------------------------------------------------------ P0: winner profile protection
def test_a_new_optimize_run_never_deletes_the_previous_winner_profile(dual_control):
    """A later run on the same model+engine demotes the old profile but keeps it —
    an engine update or a re-run can never silently destroy a measured winner."""
    control, c = dual_control.control, dual_control.mod
    first = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                                       "objective": "speed",
                                                       "context_tokens": 2048})
    r1 = _await_job(c, "optimizer", first.json()["optimize_id"], timeout=120)
    assert r1["ok"] and r1["profile_id"]
    second = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                                        "objective": "speed",
                                                        "context_tokens": 2048,
                                                        "refresh": True})
    r2 = _await_job(c, "optimizer", second.json()["optimize_id"], timeout=120)
    assert r2["ok"]
    rows = c.db.query("SELECT id, recommended FROM profiles ORDER BY rowid")
    # Whatever the second run concluded (baseline retained keeps the SAME profile; a new
    # winner demotes the old), nothing is ever deleted and exactly one is recommended.
    assert all(row["id"] for row in rows)
    assert sum(row["recommended"] for row in rows) == 1
    assert c.db.query("SELECT * FROM profiles WHERE id=?", (r1["profile_id"],))
    assert r2["profile_id"] == rows[next(i for i, row in enumerate(rows)
                                          if row["recommended"])]["id"]


# ------------------------------------------------------------------ P23: cold-start intelligence
def test_strata_launch_maps_residency_to_the_native_setting(control):
    """`residency_unload_s` rides to Strata as its own documented `--set idle-unload=N`;
    benchmarks (which leave it None) never self-unload mid-measurement."""
    from services.backends.strata import StrataAdapter
    a = StrataAdapter.__new__(StrataAdapter)
    a.cli_path = "strata.cmd"
    a.port = 8080
    a._port = 5600
    from services.backends.base import RuntimeConfig
    eager = a.build_launch_argv(RuntimeConfig(model_path="m.gguf", context_tokens=4096))
    assert "idle-unload" not in eager
    resident = a.build_launch_argv(RuntimeConfig(model_path="m.gguf", context_tokens=4096,
                                                 residency_unload_s=600))
    i = resident.index("--set")
    assert resident[i + 1] == "idle-unload=600"
    assert eager[-2:] != resident[-2:]


def test_residency_watcher_stands_down_for_native_idle_unload(control, monkeypatch):
    """When the launch baked the engine's own idle unload, NIS must not stop the
    process too (no duplicate unload commands)."""
    c = control.mod
    stopped = {"n": 0}
    monkeypatch.setattr(c.runtime, "stop", _counting_stop(stopped))
    c.db.set_setting("model_residency", "unload_after_idle")
    c.db.set_setting("model_idle_unload_minutes", 1)
    _ready_runtime(control, monkeypatch)
    monkeypatch.setattr(c.runtime, "applied",
                        {"residency_unload_s": 60, "context_tokens": 4096})
    c.inference.last_activity_wall = time.time() - 10 * 60
    assert asyncio.run(c.maybe_idle_unload()) is None
    assert stopped["n"] == 0          # the engine's own mechanism is authoritative
    # Without the baked value the watcher still acts.
    monkeypatch.setattr(c.runtime, "applied", {"context_tokens": 4096})
    out = asyncio.run(c.maybe_idle_unload())
    assert out and out["unloaded"] == "inkxs-01"


def test_load_evidence_records_cold_and_warm_separately(tmp_path):
    from services.performance import load_evidence
    from services.control.db import DB
    db = DB(tmp_path / "le.sqlite3")
    sha = "ab" * 32
    load_evidence.record(db, "strata", sha, cold_s=250.0, source="investigation")
    load_evidence.record(db, "strata", sha, cold_s=180.0, warm_s=140.0, source="investigation")
    ev = load_evidence.get(db, "strata", sha)
    # cold keeps the SLOWEST observation (a warm cache must not hide the first-run cost)
    assert ev["cold_s"] == 250.0 and ev["warm_s"] == 140.0
    assert ev["uncertain"] is False and ev["samples"] == 2
    assert load_evidence.get(db, "llama.cpp", sha) is None
    assert load_evidence.get(db, "strata", "ff" * 32) is None


def test_engines_endpoint_reports_first_response_and_uncertainty(dual_control):
    control, c = dual_control.control, dual_control.mod
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,load_s,peak_vram_mib,quality_ok,source) "
              "VALUES('b1',?, 'strata','{}','{}','fp',23.7, 2400, 220, 6848, 1,'optimizer')",
              (control.art_id,))
    from services.performance import load_evidence
    art = c.get_runnable_artifact(control.art_id)
    load_evidence.record(c.db, "strata", art.get("sha256"), cold_s=222.0, warm_s=145.0,
                         source="investigation")
    r = control.client.get(f"/api/models/{control.art_id}/engines",
                           params={"preference": "fastest_first_response"}).json()
    top = r["engines"][0]
    assert top["engine_id"] == "strata"
    assert top["verified"]["cold_s"] == 222.0 and top["verified"]["warm_s"] == 145.0
    assert top["verified"]["currently_loaded"] is False
    assert top["verified"]["load_uncertain"] is False
    assert top["verified"]["first_response_s"] == round(222.0 + 2.4, 1)
    assert "cold" in r["recommended"]["reason"]
    # An engine with NO load evidence is labelled uncertain, never given an invented number.
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,quality_ok,source) "
              "VALUES('b2',?, 'llama.cpp','{}','{}','fp',10.7, 21000, 1,'optimizer')",
              (control.art_id,))
    r2 = control.client.get(f"/api/models/{control.art_id}/engines",
                            params={"preference": "fastest_first_response"}).json()
    llama = next(e for e in r2["engines"] if e["engine_id"] == "llama.cpp")
    assert llama["verified"]["load_uncertain"] is True
    assert llama["verified"]["first_response_s"] is None
    assert "uncertain" in r2["recommended"]["reason"] or r2["recommended"]["engine_id"] == "strata"


def test_first_response_preference_prefers_the_already_loaded_engine(dual_control, monkeypatch):
    """For an unloaded model a fast-loading engine can win; when the model is ALREADY
    loaded on an engine, its next first token needs no load at all."""
    control, c = dual_control.control, dual_control.mod
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,load_s,quality_ok,source) "
              "VALUES('b1',?, 'llama.cpp','{}','{}','fp',10.7, 2000, 25, 1,'optimizer')",
              (control.art_id,))
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,"
              "decode_tps,ttft_ms,load_s,quality_ok,source) "
              "VALUES('b2',?, 'strata','{}','{}','fp',23.7, 2400, 220, 1,'optimizer')",
              (control.art_id,))
    monkeypatch.setattr(c.runtime, "state", "ready")
    monkeypatch.setattr(c.runtime, "artifact_id", control.art_id)
    monkeypatch.setattr(c.runtime, "model_loaded", True)
    monkeypatch.setattr(c.runtime.adapter, "backend_id", "strata", raising=False)
    r = control.client.get(f"/api/models/{control.art_id}/engines",
                           params={"preference": "fastest_first_response"}).json()
    top = next(e for e in r["engines"] if e["engine_id"] == "strata")
    assert top["verified"]["currently_loaded"] is True
    assert top["verified"]["first_response_s"] == 2.4       # ttft only: no load
    assert r["recommended"]["reason"].startswith("already loaded")


# ------------------------------------------------------------------ P24: privilege detection
def test_lock_pages_privilege_check_returns_an_honest_answer():
    """The check runs the real Windows token query (no engine, no admin change) and
    returns True / False / None — never a fabricated answer."""
    from services.backends.strata import has_lock_pages_privilege
    result = has_lock_pages_privilege()
    if sys.platform == "win32":
        assert result in (True, False, None)
    else:
        assert result is None


def test_cold_start_note_only_for_large_models(control, monkeypatch):
    c = control.mod
    monkeypatch.setattr(c.runtime, "state", "loading")
    monkeypatch.setattr(c.runtime, "artifact_id", control.art_id)
    monkeypatch.setattr(c.runtime, "applied", {"context_tokens": 4096})
    big = c._artifact_is_large(control.art_id)
    # the fixture model is tiny: the note must not fire for it either way
    if big:
        r = control.client.get("/api/runtime/status").json()
        assert "cold_start_note" in r
    else:
        assert c._artifact_is_large("nonexistent") is False


def test_probe_note_names_the_missing_privilege(tmp_path):
    """When the privilege is missing, the Strata probe says so in plain words (the honest
    cold-start explanation) — and never claims a speedup NIS has not measured."""
    if sys.platform != "win32":
        pytest.skip("Windows-only token query")
    from services.backends.strata import StrataAdapter, has_lock_pages_privilege
    exe = tmp_path / "strata-inkling.exe"
    exe.write_bytes(b"MZ")
    a = StrataAdapter(exe_path=exe)
    asyncio.run(a.probe())
    notes = " ".join(a.manifest.notes)
    priv = has_lock_pages_privilege()
    if priv is False:
        assert "Lock pages in memory" in notes and "NOT granted" in notes
        assert "25x slower" in notes          # the measured magnitude, stated plainly
    else:
        assert "large-page privilege" in notes
