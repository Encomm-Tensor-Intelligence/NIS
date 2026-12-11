"""Phase 21: cross-engine Auto Optimize and Strata Run/Chat.

The pipeline must choose, benchmark, save and re-run the fastest VERIFIED engine
for a model — not the one with a dedicated build. These tests use two distinct
test doubles (a llama.cpp stand-in and a Strata stand-in) against the real
control plane: real tuner, real runner, real database, real gates.
"""
import asyncio
import contextlib
import httpx
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_control_plane import (        # noqa: E402  (shared stand-ins and helpers)
    SERVER, FakeAdapter, LOAD_LOG, _serve, _await_job, control,  # noqa: F401,F401
    make_model,
)
from services.backends.base import (    # noqa: E402
    BackendManifest, CompatStatus, InspectResult, RuntimeConfig, TuningDimension, validate_common,
)

STRATA_STATE: dict = {"instances": [], "stopped": [], "draft_penalty": 1.6}


class FakeStrataAdapter(FakeAdapter):
    """Stands in for the Strata Terminal: launch CLI semantics, its own placement.

    Differs from the llama.cpp double exactly where the real engines differ: the
    launch argv names the model via --model-path, drafting is the tuning axis
    (--draft on is slower), placement is managed by the engine (no measured
    placement report), and stop goes through Strata's own scoped mechanism.
    """
    backend_id = "strata"

    def __init__(self, exe: Path):
        super().__init__(exe)
        self.manifest = BackendManifest(backend_id=self.backend_id, formats=["gguf"],
                                        executable_version="term-0.1.70", build="terminal-0.1.70/engine-0.1.71",
                                        executable_sha256="a" * 64)
        self.manifest.verified_flags_verified_at = "now"

    async def inspect_model(self, path):
        arch = None
        try:
            from services.models.gguf import arch_of, read_metadata
            arch = arch_of(read_metadata(path).kv)
        except Exception:
            pass
        if arch == "fixture":
            return InspectResult(True, CompatStatus.SUPPORTED_UNTESTED,
                                 "dedicated Strata engine for this architecture", arch=arch)
        return InspectResult(False, CompatStatus.UNKNOWN,
                             f"no dedicated Strata engine for architecture '{arch}'", arch=arch)

    async def validate_config(self, config):
        problems = validate_common(config)
        for key in ("cpu_moe", "moe_cache_mib", "ubatch", "batch", "load_mode", "flash_attn",
                    "kv_k", "kv_v", "n_cpu_moe", "moe_cache_cpu_share"):
            if getattr(config, key, None) not in (None, "auto", False, 0):
                problems.append(f"Strata manages '{key}' internally")
        return (not problems, problems)

    def build_launch_argv(self, config):
        argv = ["strata", "launch", "--model-path", str(config.model_path),
                "--port", str(getattr(self, "port", 8080)), "--no-tui", "--yes"]
        if config.context_tokens:
            argv += ["--context", str(config.context_tokens)]
        argv += [a for a in (config.extra_args or []) if isinstance(a, str)]
        return argv

    async def start(self, config, port):
        await self.stop()
        self.config, self.port = config, port
        self.key = f"strata-key-{time.time_ns()}"
        SERVER["api_key"] = self.key
        # The evidence configuration (--draft off) decodes fastest here; drafting on is
        # slower; prefill is several times faster than the llama.cpp double.
        draft_on = "--draft" in (config.extra_args or []) and "on" in (config.extra_args or [])
        SERVER["sleep"] = 0.005 * (STRATA_STATE["draft_penalty"] if draft_on else 1.0)
        SERVER["prompt_ms"] = 20.0
        self.loads.append(config)
        self.server = _serve(port)
        self.alive_flag = True
        STRATA_STATE["instances"].append({"port": port, "pid": 4000 + len(STRATA_STATE["instances"]),
                                          "profile": f"launch-{config.context_tokens}"})

    async def stop(self, graceful=True):
        if self.server is not None:
            self.server.should_exit = True
            self.server = None
        self.alive_flag = False
        if STRATA_STATE["instances"]:
            STRATA_STATE["stopped"].append(STRATA_STATE["instances"].pop())

    def running_command(self):
        return (self._pid(), self.build_launch_argv(self.config))

    def _pid(self):
        return STRATA_STATE["instances"][-1]["pid"] if STRATA_STATE["instances"] else None

    def tuning_dimensions(self):
        return [TuningDimension("context_tokens", "Context capacity (tokens)", True, "int"),
                TuningDimension("draft", "Speculative drafting", True, "enum", choices=["off", "on"])]

    async def measured_placement(self):
        return None       # the real Strata exposes no allocation report


@pytest.fixture()
def two_engines(tmp_path, monkeypatch):
    """The control fixture with BOTH engines installed: llama.cpp (fake) + Strata (fake)."""
    # control is function-scoped; request it first so the app/db/model exist.
    return None


@pytest.fixture()
def dual_control(control, monkeypatch):
    """The standard control fixture, plus a Strata engine that can run the fixture model."""
    c = control.mod
    strata = FakeStrataAdapter(control.tmp / "strata.cmd")
    (control.tmp / "strata.cmd").write_bytes(b"MZ")
    # The llama.cpp double decodes at 50 tok/s on this pretend machine (the Strata
    # double at 200): the comparison has something real to decide.
    orig_start = control.adapter.start

    async def llama_start(config, port):
        await orig_start(config, port)
        SERVER["sleep"] = 0.02
    monkeypatch.setattr(control.adapter, "start", llama_start)

    def _resolve(backend_id):
        if backend_id == "strata":
            return strata
        if backend_id in ("llama.cpp", "llamacpp"):
            return control.adapter
        raise c.HTTPException(409, f"{backend_id} is not installed in this test")

    monkeypatch.setattr(c, "resolve_adapter", _resolve)
    return SimpleNamespace(control=control, strata=strata, mod=c)


# ------------------------------------------------------------------ engine discovery
def test_engine_list_reports_both_engines_with_recommendation(dual_control):
    control, c = dual_control.control, dual_control.mod
    r = control.client.get(f"/api/models/{control.art_id}/engines")
    assert r.status_code == 200, r.text
    body = r.json()
    ids = [e["engine_id"] for e in body["engines"]]
    assert ids == ["llama.cpp", "strata"]            # both installed and compatible
    rec = body["recommended"]
    assert rec["engine_id"] == "llama.cpp" and rec["confidence"] == "potential"
    # No engine has measurements: the recommendation is an honest candidate, not a winner.
    assert all(not e["measured_here"] for e in body["engines"])


def test_verified_evidence_orders_the_engines(dual_control):
    control, c = dual_control.control, dual_control.mod
    c.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,decode_tps,quality_ok,source) "
              "VALUES('b1',?, 'strata', '{}', '{}', 'research-v1-x', 17.0, 1, 'optimizer')", (control.art_id,))
    r = control.client.get(f"/api/models/{control.art_id}/engines").json()
    ids = [e["engine_id"] for e in r["engines"]]
    assert ids == ["strata", "llama.cpp"]            # measured evidence, not dedication, decides
    assert r["recommended"]["engine_id"] == "strata" and r["recommended"]["confidence"] == "verified"
    top = next(e for e in r["engines"] if e["engine_id"] == "strata")
    assert top["verified"]["decode_tps"] == 17.0


def test_incompatible_engine_is_listed_with_its_reason(control):
    # Only the llama.cpp double is resolvable here: strata answers fail-closed.
    r = control.client.get(f"/api/models/{control.art_id}/engines").json()
    ids = [e["engine_id"] for e in r["engines"]]
    assert "llama.cpp" in ids
    strata = next((e for e in r["engines"] if e["engine_id"] == "strata"), None)
    assert strata is not None and strata["available"] is False and "not installed" in strata["reason"]


# ------------------------------------------------------------------ cross-engine optimize
def test_cross_engine_auto_optimize_measures_both_and_saves_the_winner(dual_control):
    control, c, strata = dual_control.control, dual_control.mod, dual_control.strata
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                                         "objective": "speed", "context_tokens": 2048})
    assert started.status_code == 200, started.text
    body = started.json()
    assert body["cross_engine"] is True and sorted(body["engines"]) == ["llama.cpp", "strata"]
    result = _await_job(c, "optimizer", body["optimize_id"], timeout=90)
    assert result["ok"], result
    assert result["cross_engine"] is True
    # Strata prefills in a fifth of the time on this pretend machine: it must win.
    assert result["engine"] == "strata", result.get("comparison")
    comparison = {e["engine"]: e for e in result["comparison"]}
    assert comparison["strata"]["decode_tps"] > comparison["llama.cpp"]["decode_tps"]
    assert comparison["llama.cpp"]["ok"] is True
    # The winner profile is a COMPLETE Strata profile and the only recommended one.
    profiles = c.db.query("SELECT * FROM profiles ORDER BY recommended DESC")
    assert profiles[0]["backend_id"] == "strata" and profiles[0]["recommended"] == 1
    assert profiles[0]["artifact_sha256"] and profiles[0]["hardware_fingerprint"]
    assert json.loads(profiles[0]["evidence"])["cross_engine"] is True
    # The durable record names every engine that was measured.
    run = c.db.opt_run_get(body["optimize_id"])
    assert "strata" in run["backend_id"] and "llama.cpp" in run["backend_id"]
    engines_measured = {e["engine"] for e in result["engines"]}
    assert engines_measured == {"llama.cpp", "strata"}
    # Every measured trial is persisted with its engine tag, and the losing engine
    # keeps its own measured trials — a user can return to it manually.
    trials = c.db.query("SELECT * FROM benchmarks WHERE job_id=?", (body["optimize_id"],))
    assert {t["backend_id"] for t in trials} == {"llama.cpp", "strata"}
    llama_trials = [t for t in trials if t["backend_id"] == "llama.cpp"]
    assert llama_trials


def test_deep_search_uses_full_plans_and_reports_both_rates(dual_control, monkeypatch):
    control, c = dual_control.control, dual_control.mod
    calls = {}
    original = c.AutoTuner.run

    async def record_plan(self, *args, **kwargs):
        calls[self.engine_tag] = kwargs["focused"]
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(c.AutoTuner, "run", record_plan)
    response = control.client.post("/api/optimize", json={
        "artifact_id": control.art_id, "objective": "speed", "deep_search": True,
        "context_tokens": 2048,
    })
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    result = _await_job(c, "optimizer", job_id, timeout=90)
    assert result["ok"], result
    assert calls == {"llama.cpp": False, "strata": False}
    events = control.client.get(f"/api/optimize/{job_id}").json()["events"]
    measured = [e for e in events if e["stage"] == "trial_done" and e.get("score")]
    assert measured and all(e["decode_tps"] > 0 and e["prefill_tps"] > 0 for e in measured)


def test_cross_engine_winning_profile_applies_after_a_restart(dual_control):
    """The saved winner must re-start through its own engine after the process 'restarted'."""
    control, c, strata = dual_control.control, dual_control.mod, dual_control.strata
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                                         "objective": "speed", "context_tokens": 2048})
    result = _await_job(c, "optimizer", started.json()["optimize_id"], timeout=90)
    assert result["ok"] and result["engine"] == "strata"
    profile_id = result["profile_id"]
    # Simulate a restart: a fresh resolve (the app re-probes at startup; the profile's
    # backend id is what selects the engine).
    assert c.resolve_adapter("strata") is strata
    # My Models picks exactly the winner as the recommended card.
    listed = next(m for m in control.client.get("/api/models/local").json() if m["id"] == control.art_id)
    assert listed["profile"]["id"] == profile_id
    assert listed["profile"]["backend_id"] == "strata"
    applied = control.client.post(f"/api/profiles/{profile_id}/apply")
    assert applied.status_code == 200, applied.text
    assert applied.json()["ok"] is True
    assert c.runtime.adapter is strata


def test_manual_engine_override_measures_only_that_engine(dual_control):
    control, c = dual_control.control, dual_control.mod
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                                         "objective": "speed", "context_tokens": 2048,
                                                         "engine": "llama.cpp"})
    body = started.json()
    assert body["cross_engine"] is False and body["engines"] == ["llama.cpp"]
    result = _await_job(c, "optimizer", body["optimize_id"], timeout=90)
    assert result["ok"], result
    assert result["engine"] == "llama.cpp" and "comparison" not in result
    assert {p["backend_id"] for p in c.db.query("SELECT backend_id FROM profiles")} == {"llama.cpp"}


def test_auto_optimize_with_one_compatible_engine_keeps_the_full_ladder(control):
    """Single engine = the existing deep search (focused mode is for comparisons only)."""
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                                         "objective": "prefill", "context_tokens": 2048})
    result = _await_job(control.mod, "optimizer", started.json()["optimize_id"], timeout=90)
    assert result["ok"] and result["conclusion"] == "candidate-wins"
    assert len(result["results"]) >= 5               # the deep ladder ran
    assert "cross_engine" not in result


# ------------------------------------------------------------------ strata plan + launch identity
def test_strata_plan_is_focused_on_drafting():
    from services.optimizer.tuner import build_plan
    plan = build_plan("strata", True, {"context_tokens", "draft"}, gg=None, focused=True)
    names = [(g["stage"], [tuple(x.get("extra_args") or []) for x in g["configs"]]) for g in plan["groups"]]
    assert names[0][0] == "residency"
    assert ("--draft", "off") in names[0][1]         # the verified evidence config first
    assert ("--draft", "on") in names[0][1]
    # Without the draft dimension: only the verified default.
    plan2 = build_plan("strata", True, {"context_tokens"}, gg=None, focused=False)
    assert [tuple(x.get("extra_args") or []) for x in plan2["groups"][0]["configs"]] == [("--draft", "off")]


def test_strata_validate_rejects_llama_knobs_but_accepts_draft():
    from services.backends.strata import StrataAdapter
    a = StrataAdapter.__new__(StrataAdapter)         # no filesystem probing needed
    a.manifest = BackendManifest(backend_id="strata")
    cfg = RuntimeConfig(model_path="m.gguf", cpu_moe=True, moe_cache_mib=512, ubatch=28)
    ok, problems = asyncio.run(a.validate_config(cfg))
    assert not ok and any("cpu_moe" in p for p in problems)
    good = RuntimeConfig(model_path="m.gguf", context_tokens=4096, extra_args=["--draft", "off"])
    ok2, problems2 = asyncio.run(a.validate_config(good))
    assert ok2, problems2
    bad_flag = RuntimeConfig(model_path="m.gguf", extra_args=["--n-gl", "14"])
    ok3, problems3 = asyncio.run(a.validate_config(bad_flag))
    assert not ok3 and any("not a verified Strata flag" in p for p in problems3)


def test_tuner_launch_verification_reads_model_path_argv(dual_control):
    """The strata launcher argv records the model via --model-path; the check must find it."""
    from services.optimizer.tuner import AutoTuner
    control, strata = dual_control.control, dual_control.strata
    strata.config = RuntimeConfig(model_path=str(control.model), context_tokens=2048,
                                  extra_args=["--draft", "off"])
    strata.port = 5432
    control.mod.runtime.artifact_id = control.art_id          # set by a real runtime.start
    tuner = AutoTuner(control.mod.runner, control.mod.runtime, strata, control.db,
                      str(control.model), control.art_id, False)
    tuner.job_id = "j1"
    tuner.fingerprint = "research-v1-fixture"
    tuner.current_identity = lambda: "research-v1-fixture"
    identity = tuner._verify_launch()
    assert identity["pid"] == strata._pid()
    assert identity["model_path"] == str(control.model)


def test_engine_command_key_distinguishes_drafting():
    from services.optimizer.tuner import engine_command_key
    off = engine_command_key({"extra_args": ["--draft", "off"]})
    on = engine_command_key({"extra_args": ["--draft", "on"]})
    assert off != on


# ------------------------------------------------------------------ stop scoping
def test_strata_stop_is_scoped_to_the_instance_nis_started(monkeypatch):
    import services.backends.strata as st

    calls = []
    status = {"running": [
        {"name": "m-4k", "profile": "launch-m-4k", "state": "ready", "port": 5001},
        {"name": "other", "profile": "launch-other", "state": "ready", "port": 7450},
    ]}

    def fake_run_cli(cli, args, timeout_s=120):
        calls.append(list(args))
        if args[:2] == ["launch", "--status"]:
            return {"rc": 0, "stdout": json.dumps(status), "stderr": ""}
        if args[:2] == ["launch", "--stop"]:
            status["running"] = [r for r in status["running"] if r.get("port") != 5001]
        return {"rc": 0, "stdout": "Stopped", "stderr": ""}

    monkeypatch.setattr(st, "run_cli", fake_run_cli)
    a = st.StrataAdapter.__new__(st.StrataAdapter)
    a.cli_path = "strata.cmd"
    a._port = 5001
    a._proc = None
    a._api_key = None
    a._instance = {"name": "m-4k", "profile": "launch-m-4k", "port": 5001, "pid": 4100}
    a._client = st.loopback_client()
    a._loaded_config = None
    a._log_file = None
    a._log_handle = None
    asyncio.run(a.stop())
    # Exactly one scoped stop for OUR instance, and no bare stop that could hit 'other'.
    assert ["launch", "--stop", "--preset", "m-4k"] in calls
    assert not any(c == ["launch", "--stop"] for c in calls)


def test_strata_stop_never_touches_a_foreign_session(monkeypatch):
    import services.backends.strata as st

    calls = []

    def fake_run_cli(cli, args, timeout_s=120):
        calls.append(list(args))
        if args[:2] == ["launch", "--status"]:
            return {"rc": 0, "stdout": json.dumps({"running": [
                {"name": "other", "profile": "launch-other", "state": "ready", "port": 7450},
            ]}), "stderr": ""}
        return {"rc": 0, "stdout": "Stopped", "stderr": ""}

    monkeypatch.setattr(st, "run_cli", fake_run_cli)
    monkeypatch.setattr(st, "running_instances", lambda cli=None: [])
    a = st.StrataAdapter.__new__(st.StrataAdapter)
    a.cli_path = "strata.cmd"
    a._port = 5001                      # OUR instance is already gone (not in status)
    a._proc = None
    a._api_key = None
    a._instance = None
    a._client = st.loopback_client()
    a._loaded_config = None
    a._log_file = None
    a._log_handle = None
    asyncio.run(a.stop())
    assert calls == []                  # nothing to stop, nothing touched


# ------------------------------------------------------------------ update policies
def test_automatic_update_policy_stages_without_typeerror(monkeypatch, tmp_path):
    from services.backends import engine_manager
    from services.control.db import DB
    db = DB(tmp_path / "u.sqlite3")
    engine_manager.set_update_policy(db, "strata", "automatic")

    def fake_update_fn(iv, busy, stage=False):
        if stage:
            return {"available": True, "staged": True, "staged_files": ["strata.zip"]}
        return {"available": True, "latest_tag": "v0.2.24"}

    result = engine_manager.check_and_enforce_updates(db, "strata", engine_busy=False,
                                                      installed_version="0.1.70",
                                                      update_fn=fake_update_fn)
    assert result["action"] == "staged", result
    # While the engine is busy, an automatic update is deferred, never installed.
    result2 = engine_manager.check_and_enforce_updates(db, "strata", engine_busy=True,
                                                       installed_version="0.1.70",
                                                       update_fn=fake_update_fn)
    assert result2["action"] == "deferred"
    # The default update path no longer raises TypeError (the Phase 19 bug).
    monkeypatch.setattr("services.backends.strata_installer.check_updates",
                        lambda iv, channel="stable": {"available": False, "update_available": False})
    result3 = engine_manager.check_and_enforce_updates(db, "strata", engine_busy=False,
                                                       installed_version="0.1.70")
    assert result3["action"] in ("none", "notify")


def test_update_scheduler_check_runs_policies_and_records_notifications(control, monkeypatch):
    c = control.mod
    c.db.set_json("engine_update_policies", {"strata": "notify"})
    seen = []

    def fake_check(db, engine_id, engine_busy=False, installed_version=None):
        seen.append((engine_id, engine_busy, installed_version))
        return {"engine_id": engine_id, "action": "notify", "update_available": True}

    import services.backends.engine_manager as em
    monkeypatch.setattr(em, "check_and_enforce_updates", fake_check)
    monkeypatch.setattr(em, "is_engine_busy", lambda state, active_benchmark=False: state == "ready")
    out = asyncio.run(c.check_engine_updates_periodic())
    assert "strata" in out["checked"]
    assert seen and seen[0][0] == "strata"
    stored = c.db.get_json("engine_update_notifications")
    assert stored and stored["results"][0]["action"] == "notify"
    # Manual policies are never probed on the timer.
    c.db.set_json("engine_update_policies", {"strata": "manual"})
    seen.clear()
    asyncio.run(c.check_engine_updates_periodic())
    assert seen == []
    # GET endpoint serves the last check.
    r = control.client.get("/api/backends/update-notifications").json()
    assert r["results"][0]["engine_id"] == "strata"


# ------------------------------------------------------------------ registry + catalog
def test_strata_is_a_first_class_catalog_entry():
    from services.backends.registry import BACKEND_CATALOG
    entry = BACKEND_CATALOG["strata"]
    assert entry["adapter"] == "strata" and "gguf" in entry["models"]
    assert entry["repo"] == "Niko1221/Strata"


def test_optimize_refuses_an_engine_that_cannot_run_the_artifact(control):
    r = control.client.post("/api/optimize", json={"artifact_id": control.art_id, "engine": "strata"})
    assert r.status_code == 409 and "strata" in r.text.lower()


def test_engine_list_names_the_reason_an_engine_is_out(control):
    r = control.client.get(f"/api/models/{control.art_id}/engines").json()
    strata = next(e for e in r["engines"] if e["engine_id"] == "strata")
    assert strata["available"] is False and strata["reason"]


def test_focused_candidates_are_measured_even_when_the_planner_predicts_a_skip(dual_control, monkeypatch):
    """The cross-engine comparison measures its evidence-backed candidates; the planner's
    prediction stays attached as a warning instead of deleting the comparison."""
    control, c, strata = dual_control.control, dual_control.mod, dual_control.strata
    # Make the planner reject every candidate, as it predicts for a fresh engine build
    # with no measured allocation evidence.
    import services.optimizer.tuner as tuner_mod
    orig_screen = tuner_mod.AutoTuner._screen
    monkeypatch.setattr(tuner_mod.AutoTuner, "_screen",
                        lambda self, cfg, ctx, gg, vt, vf, ra: ("skip", "exceeds the card's usable VRAM (fake prediction)"))
    started = control.client.post("/api/optimize", json={"artifact_id": control.art_id,
                                                         "objective": "speed", "context_tokens": 2048})
    result = _await_job(c, "optimizer", started.json()["optimize_id"], timeout=120)
    assert result["ok"], result
    # The llama arm measured its focused placements anyway (nothing was deleted by a
    # prediction) — with this double the focused group is the automatic placement, and
    # it must appear as a measured row carrying the planner's warning.
    llama_engine = next(e for e in result["engines"] if e["engine"] == "llama.cpp")
    all_rows = llama_engine.get("results") or []
    assert all_rows, "the focused llama candidates were all deleted by the planner prediction"
    assert all(r.get("score") is not None for r in all_rows)
    assert all((r.get("planner_screen") or {}).get("measured_anyway") for r in all_rows)
    assert {e["engine"] for e in result["engines"]} == {"llama.cpp", "strata"}


def test_strata_wait_ready_fails_fast_when_the_launcher_refuses(monkeypatch):
    """A launcher that exits non-zero with no server coming up must not burn the
    whole readiness budget (a busy-profile refusal is final)."""
    import services.backends.strata as st

    started = time.time()

    class DeadProc:
        returncode = 5                      # refused

        async def wait(self):
            return 5

    a = st.StrataAdapter.__new__(st.StrataAdapter)
    a._port = 59999
    a._proc = DeadProc()
    a._instance = None
    a._api_key = None
    a._log_file = None
    a._log_handle = None

    class FailingClient:
        headers = {}
        async def get(self, *a, **k):
            raise httpx.HTTPError("connection refused")
    a._client = FailingClient()
    # Health always fails (nothing listens); the sleep is instant for the test.
    async def fast_sleep(_):
        return None
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    ok = asyncio.run(a.wait_ready(timeout_s=600))
    elapsed = time.time() - started
    assert ok is False
    assert elapsed < 60, f"wait_ready burned {elapsed:.0f}s against a refusal"
    assert a._load_error is not None     # the refusal tail was captured


def test_strata_instance_record_comes_from_stratas_own_state_files(tmp_path, monkeypatch):
    """The serving process is identified from Strata's ready-file + proc record —
    available the moment health is, without spawning the CLI."""
    import services.backends.strata as st
    rtd = tmp_path / "runtime"; rtd.mkdir()
    pd = tmp_path / "procs"; pd.mkdir()
    (rtd / "launch-m-4k-abc.ready.json").write_text(json.dumps(
        {"api_state": "ready", "bound_port": 5222, "pid": 4242, "instance_id": "i" * 32,
         "model_state": "ready", "model_id": "m", "schema_version": 1}), encoding="utf-8")
    (pd / "4242.json").write_text(json.dumps(
        {"schema": 1, "pid": 4242, "profile": "launch-m-4k", "cmd": ["x"]}), encoding="utf-8")
    monkeypatch.setattr(st, "_runtime_dir", lambda: rtd)
    monkeypatch.setattr(st, "_procs_dir", lambda: pd)
    rec = st.instance_for_port(5222)
    assert rec and rec["pid"] == 4242 and rec["profile"] == "launch-m-4k" and rec["name"] == "m-4k"
    assert st.instance_for_port(5999) is None


def test_a_cancelled_runtime_start_stops_the_engine_it_started(control, monkeypatch):
    """Cancelling mid-start must not orphan the engine (the Phase 21 acceptance found
    a Strata server left serving after a cancelled optimization)."""
    c = control.mod
    stopped = {"n": 0}
    orig_stop = c.runtime.stop

    async def counting_stop():
        stopped["n"] += 1
        return await orig_stop()

    monkeypatch.setattr(c.runtime, "stop", counting_stop)

    class SlowAdapter:
        backend_id = "llama.cpp"
        manifest = control.adapter.manifest
        managed = True

        async def validate_config(self, config):
            return True, []

        async def start(self, config, port):
            await asyncio.sleep(30)              # the cancel lands while "loading"

        async def stop(self, graceful=True):
            stopped["adapter_stopped"] = stopped.get("adapter_stopped", 0) + 1

        def alive(self):
            return False

    async def go():
        task = asyncio.ensure_future(c.runtime.start(
            RuntimeConfig(model_path="m.gguf"), artifact_id="m", adapter=SlowAdapter()))
        await asyncio.sleep(0.2)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await c.runtime.stop()                  # the supervisor's own cleanup path

    asyncio.run(go())
    assert stopped["n"] >= 1
    # The decisive evidence: the cancelled START itself took the engine back — without
    # the CancelledError cleanup the adapter would never be stopped here.
    assert stopped.get("adapter_stopped", 0) >= 1


