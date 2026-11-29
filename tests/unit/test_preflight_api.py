"""Pre-download analysis service and HTTP endpoints: caching, invalidation, error handling,
and the hand-off of the predicted configuration to download and Auto Optimize.

Synthetic models and a stand-in for the Hub (tests/unit/synthetic.py). Nothing here
touches the network, loads a model or starts a backend.
"""
import asyncio
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, ".")

from services.backends.base import TuningDimension
from services.control.db import DB
from services.control.jobs import JobRegistry
from services.control.runtime import RuntimeManager
from services.hub.downloads import DownloadManager
from services.hub.library import ModelLibrary
from services.backends.ninfer_convert import NinferConverter
from services.hub.preflight import PREFLIGHT_CACHE_MAX, PreflightService
from services.hub.remote import MetadataBudgetExceeded, RangeNotHonored, SHARD_HEADER_BUDGET
from services.models.gguf import parse_header, read_metadata
from services.optimizer.tuner import AutoTuner, build_plan, seed_config
from services.performance.benchmarks import BenchmarkRunner
from services.performance.preflight import VERDICTS, quant_from_name
from tests.unit.synthetic import dense_model, header_bytes, model as synth_model
from tests.unit.test_control_plane import FakeAdapter

REPO = "acme/model"
GPU = {"name": "NVIDIA GeForce RTX 3070", "vram_total_mib": 8192, "vram_free_mib": 8192,
       "pcie_gen": 3, "pcie_link_width": 16}
REPORT = {"gpus": [GPU], "cpu_physical_cores": 8, "cpu_logical_cores": 16, "cpu_model": "AMD Ryzen 7 3700X",
          "ram_total_mib": 32679, "ram_available_mib": 20000}
QUANTS = ("Q2_K", "Q4_K_M", "Q8_0")


def _size(gg) -> int:
    """The published size of a synthetic file: header plus its tensor payloads."""
    return gg.bytes_read + sum(t.stored_bytes for t in gg.tensors.values())


def files():
    """Three quantizations of one small model: bigger file = higher quality."""
    return {f"model-{q}.gguf": dense_model(layers=8, block_mib=mb)
            for q, mb in zip(QUANTS, (5, 10, 18))}


def detail(sha: str = "rev1", hub_files=None, names=None) -> dict:
    hub_files = hub_files if hub_files is not None else files()
    names = names or list(hub_files)
    return {"repo_id": REPO, "sha": sha,
            "gguf_files": [{"name": n, "size": _size(hub_files[n]), "quant": quant_from_name(n),
                            "is_split": "-of-" in n, "lfs_sha256": "ab" * 32} for n in names],
            "other_files": []}


class FakeHub:
    """Stands in for the Hub's metadata endpoint: serves synthetic headers by file name."""

    def __init__(self, hub_files=None):
        self.files = hub_files if hub_files is not None else files()
        self.fail: set[str] = set()
        self.transferred = 0
        self.calls: list[tuple[str, str]] = []
        self.flaky: dict[str, int] = {}        # file -> transport faults still to raise before succeeding

    def gguf_header(self, repo_id, file_name, size, revision="main", budget=SHARD_HEADER_BUDGET):
        self.calls.append((file_name, revision))
        if self.flaky.get(file_name, 0) > 0:
            self.flaky[file_name] -= 1
            raise httpx.ReadTimeout(f"simulated timeout reading {file_name}")
        if file_name in self.fail:
            raise RangeNotHonored("server answered a range request with HTTP 200; refusing to read the whole file")
        gg = self.files[file_name]
        head = header_bytes(gg.kv, [(t.name, t.dims, t.type, t.stored_bytes) for t in gg.tensors.values()])
        if len(head) > budget:
            raise MetadataBudgetExceeded("header exceeds budget")
        self.transferred += len(head)
        gg = parse_header(io.BytesIO(head), size)
        gg.header_bytes = len(head)
        return gg


@pytest.fixture()
def env(tmp_path):
    hub = FakeHub()
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")
    adapter = FakeAdapter(exe)
    hardware = {"report": REPORT, "fingerprint": "hw-1"}
    db = DB(tmp_path / "state.sqlite3")
    svc = PreflightService(db, hub, hardware=lambda: (hardware["report"], hardware["fingerprint"]),
                           adapter=lambda: adapter)
    return SimpleNamespace(svc=svc, db=db, hub=hub, hardware=hardware, adapter=adapter, tmp=tmp_path)


def run(env, ctx=8192, d=None, **kw):
    return env.svc.analyze_repo(REPO, d if d is not None else detail(), ctx, **kw)


# ------------------------------------------------------------------ the analysis
def test_every_version_is_described_and_one_is_recommended(env):
    r = run(env)
    assert r["stage"] == "PREDICTED" and r["repo_id"] == REPO and r["revision"] == "rev1"
    assert [v["name"] for v in r["variants"]] == [f"model-{q}.gguf" for q in QUANTS]
    for v in r["variants"]:
        assert v["verdict"] in VERDICTS and v["reasons"] and v["arch"] == "llama" and v["model_type"] == "dense"
        assert v["size_bytes"] == _size(files()[v["name"]])             # the real file size, never guessed
        assert v["speed_provenance"] in ("ANALYTICAL ESTIMATE", "CALIBRATED ESTIMATE", "UNAVAILABLE")
    assert r["recommended"]["file"] == "model-Q8_0.gguf"                 # best quality that runs well
    p = r["preview"]
    assert p["name"] == "model-Q8_0.gguf" and p["speed"]["provenance"] == "ANALYTICAL ESTIMATE"
    assert p["memory"]["vram_mib"] > 0 and p["best"]["config"]["gpu_layers"] == 9
    assert p["context_options"] and p["context_options"][0]["verified"] is False
    assert r["hardware"]["vram_total_mib"] == 8192 and r["rates"]["ram_source"].startswith("ASSUMED")


def test_only_headers_are_read_and_only_as_many_as_needed(env):
    r = run(env)
    headers = {n: len(header_bytes(m.kv, [(t.name, t.dims, t.type, t.stored_bytes) for t in m.tensors.values()]))
               for n, m in files().items()}
    # the smallest file is read to learn the architecture, the recommended one to confirm it
    assert sorted(n for n, _ in env.hub.calls) == ["model-Q2_K.gguf", "model-Q8_0.gguf"]
    assert r["metadata"]["bytes_fetched"] == sum(headers[n] for n in ("model-Q2_K.gguf", "model-Q8_0.gguf"))
    assert r["metadata"]["bytes_fetched"] < 64 * 1024                       # far below any weight file
    bases = {v["name"]: v["metadata_basis"] for v in r["variants"]}
    assert bases["model-Q2_K.gguf"] == "header" and bases["model-Q8_0.gguf"] == "header"
    assert bases["model-Q4_K_M.gguf"] == "sibling:model-Q2_K.gguf"        # and says so
    assert "architecture from" in next(v for v in r["variants"] if v["name"] == "model-Q4_K_M.gguf")["metadata_basis_label"]


def test_a_specific_file_can_be_asked_for(env):
    r = run(env, exact_file="model-Q2_K.gguf")
    assert r["preview"]["name"] == "model-Q2_K.gguf" and r["preview"]["metadata_basis"] == "header"
    assert r["recommended"]["file"] == "model-Q8_0.gguf"                  # the recommendation is still shown


def test_requesting_a_file_that_is_not_a_model_shows_the_recommendation(env):
    r = run(env, exact_file="README.md")
    assert r["preview"]["name"] == "model-Q8_0.gguf" and r["recommended"]["file"] == "model-Q8_0.gguf"


def test_prediction_is_never_presented_as_a_measurement_or_verification(env):
    text = json.dumps(run(env))
    assert "BEST PREDICTED" not in text and "BEST VERIFIED" not in text
    assert "MEASURED" not in text.replace("MEASURED FLOOR", "")            # only the workspace's provenance may say it


# ------------------------------------------------------------------ caching and invalidation
def test_repeated_analysis_is_served_from_cache_without_any_request(env):
    assert run(env)["cached"] is False
    calls, fetched = len(env.hub.calls), env.hub.transferred
    again = run(env)
    assert again["cached"] is True and len(env.hub.calls) == calls and env.hub.transferred == fetched
    assert again["variants"] == run(env)["variants"]


def test_cache_is_keyed_by_everything_the_prediction_depends_on(env):
    run(env)
    calls = len(env.hub.calls)
    assert run(env, ctx=4096)["cached"] is False                         # another context
    assert len(env.hub.calls) == calls                                   # the header itself is still cached
    assert run(env)["cached"] is True and run(env, ctx=4096)["cached"] is True
    env.hardware["fingerprint"] = "hw-2"                                 # other hardware
    other = run(env)
    assert other["cached"] is False and other["hardware"]["fingerprint"] == "hw-2"
    env.hardware["fingerprint"] = "hw-1"
    assert run(env)["cached"] is True


def test_new_repository_revision_invalidates_headers_and_predictions(env):
    run(env)
    calls = len(env.hub.calls)
    moved = run(env, d=detail(sha="rev2"))
    assert moved["cached"] is False and moved["revision"] == "rev2"
    assert ("model-Q2_K.gguf", "rev2") in env.hub.calls and len(env.hub.calls) > calls   # re-read at the new revision
    assert run(env)["cached"] is True                                    # the old revision's entry still serves


def test_cached_header_expires_and_is_read_again(env):
    run(env)
    calls = len(env.hub.calls)
    key = f"remote_gguf:{REPO}:rev1:model-Q2_K.gguf"
    entry = env.db.get_json(key)
    entry["ts"] = time.time() - 30 * 86400
    env.db.set_json(key, entry)
    run(env, ctx=2048)
    assert len(env.hub.calls) == calls + 1


def test_prediction_cache_is_pruned_to_a_bound(env, monkeypatch):
    import services.hub.preflight as module
    monkeypatch.setattr(module, "PREFLIGHT_CACHE_MAX", 3)
    for ctx in (2048, 3072, 4096, 5120, 6144, 7168):
        run(env, ctx=ctx)
    rows = env.db.query("SELECT key FROM kv WHERE key LIKE 'preflight:%'")
    assert len(rows) == 3


def test_refresh_recomputes_instead_of_using_the_cache(env):
    assert run(env)["cached"] is False and run(env)["cached"] is True
    assert run(env, use_cache=False)["cached"] is False


# ------------------------------------------------------------------ missing information
def test_refused_range_request_reports_unknown_and_guesses_nothing(env):
    env.hub.fail = set(files())
    r = run(env)
    assert all(v["verdict"] == "UNKNOWN" and v["decode_tps"] is None and v["config"] is None for v in r["variants"])
    assert all("could not be read" in reason for v in r["variants"] for reason in v["reasons"])
    assert "nothing is guessed" in r["warning"] and r["preview"] is None and r["recommended"] is None


def test_hardware_that_has_not_been_detected_gives_unknown(env):
    env.hardware["report"] = {}
    r = run(env)
    assert all(v["verdict"] == "UNKNOWN" for v in r["variants"])
    assert "hardware has not been detected" in r["warning"] and env.hub.calls == []


def test_missing_engine_gives_unknown_not_unsupported(env, monkeypatch):
    monkeypatch.setattr(env.svc, "_adapter", lambda: None)
    r = run(env)
    assert all(v["verdict"] == "UNKNOWN" and "engine is not installed" in v["reasons"][0] for v in r["variants"])


def test_architecture_the_engine_does_not_list_is_unknown(env, monkeypatch):
    monkeypatch.setattr(env.adapter, "arch_support", lambda arch: {"level": "unlisted"})
    v = run(env)["variants"][0]
    assert v["verdict"] == "UNKNOWN" and "does not list architecture 'llama'" in v["reasons"][0]


def test_a_vision_projector_is_not_supported(env):
    clip = synth_model({"general.architecture": "clip", "clip.vision.image_size": 336},
                       [("v.image_embedding.proj.weight", [4, 4], 0, 4096)])
    hub = {"vision-projector.gguf": clip}
    env.hub.files = hub
    r = run(env, d=detail(hub_files=hub))
    v = r["variants"][0]
    assert v["verdict"] == "NOT SUPPORTED" and "vision projector" in v["reasons"][0]


def test_vision_projector_files_are_not_offered_as_models(env):
    hub = dict(files(), **{"mmproj-f16.gguf": dense_model(layers=1, block_mib=1)})
    env.hub.files = hub
    names = ["mmproj-f16.gguf", "model-Q8_0.gguf"]
    assert [v["name"] for v in run(env, d=detail(hub_files=hub, names=names))["variants"]] == ["model-Q8_0.gguf"]


def test_incomplete_split_model_is_flagged_and_not_called_feasible(env):
    first = dense_model(layers=2, block_mib=1)
    first.kv["split.count"] = 2                                  # the header itself declares two shards
    first.shard_count_declared = 2
    env.hub.files = {"m-00001-of-00002.gguf": first}
    d = {"repo_id": REPO, "sha": "rev1", "gguf_files": [{"name": "m-00001-of-00002.gguf", "size": _size(first)}],
         "other_files": []}
    r = run(env, d=d)
    v = r["variants"][0]
    assert v["is_split"] is True and v["complete"] is False and v["feasibility"] == "UNKNOWN"
    # Missing shards are missing information, not a verdict that the model cannot run.
    assert v["verdict"] == "INSUFFICIENT METADATA" and v["verdict_code"] == "UNKNOWN"
    assert any("1 of 2 shards are in the repository" in x for x in v["reasons"])
    assert any("1 missing" in w for w in r["warnings"])


def test_repository_without_gguf_files(env):
    r = run(env, d={"repo_id": REPO, "sha": "rev1", "gguf_files": [], "other_files": []})
    assert r["variants"] == [] and "no GGUF model files" in r["warning"]


def test_warning_when_another_program_is_using_the_memory(env, monkeypatch):
    import services.hub.preflight as module

    class Busy:
        vram_free_mib = 1000
        vram_total_mib = 8192

    monkeypatch.setattr(module, "probe_gpus", lambda: ([Busy()], None, None, []))
    monkeypatch.setattr(module.psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=256 * 1024 * 1024))
    r = run(env)
    assert any("another program is using" in w for w in r["warnings"])
    assert any("close other programs" in w for w in r["warnings"])


def test_several_gpus_are_reported_and_the_first_is_used(env):
    env.hardware["report"] = {**REPORT, "gpus": [GPU, {**GPU, "name": "NVIDIA GeForce RTX 4090"}]}
    r = run(env)
    assert "2 GPUs were detected" in r["warnings"][0] and r["hardware"]["gpu_count"] == 2
    assert r["hardware"]["vram_total_mib"] == 8192


# ------------------------------------------------------------------ calibration from local evidence
def _write_model(path: Path, gg) -> None:
    head = header_bytes(gg.kv, [(t.name, t.dims, t.type, t.stored_bytes) for t in gg.tensors.values()])
    with path.open("wb") as f:
        f.write(head + bytes(_size(gg) - len(head)))


_ROW = [0]


def _bench_row(db, art_id, fp, decode_tps, config, evidence="research-v1-x"):
    _ROW[0] += 1
    db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,config_json,workload_json,fingerprint,decode_tps,"
            "prefill_tps,prompt_tokens,quality_ok,hardware_fingerprint,provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"b-{_ROW[0]}", art_id, "llama.cpp", json.dumps(config), "{}", evidence, decode_tps,
             5000.0, 1024, 1, fp, "measured"))


def test_calibration_uses_benchmarks_made_on_this_hardware(env, monkeypatch):
    import services.hub.preflight as module
    measured = dense_model(layers=8, block_mib=2)
    path = env.tmp / "Measured-Q4_K_M.gguf"
    _write_model(path, measured)
    env.db.exec("INSERT INTO model_artifacts(id,file_name,local_path,size_bytes,source,artifact_kind,added_at) "
                "VALUES(?,?,?,?,?,?,?)", ("art-1", path.name, str(path), path.stat().st_size, "import", "gguf", "now"))
    cfg = {"context_tokens": 4096, "gpu_layers": 9}
    _bench_row(env.db, "art-1", "hw-1", 200.0, cfg)                 # this hardware
    _bench_row(env.db, "art-1", "hw-other", 20.0, cfg)              # another computer: must not be used
    monkeypatch.setattr(module, "evidence_identity", lambda art, adapter: "research-v1-x")
    _bench_row(env.db, "art-1", None, 150.0, cfg)                   # older row: identity must still match
    _bench_row(env.db, "art-1", None, 150.0, cfg, evidence="research-v1-stale")
    refs = env.svc.references()
    bench = [r for r in refs if r.source.startswith("benchmark row (verified")]
    assert [r.decode_tps for r in bench] == [200.0, 150.0]
    # This is the reference machine, so the documented Inkling run applies too (low confidence).
    documented = [r for r in refs if r.source.startswith("DOCUMENTED")]
    assert len(documented) == 1 and documented[0].decode_low == 0.6 and documented[0].decode_high == 1.5
    r = run(env)
    p = r["preview"]
    assert p["speed"]["provenance"] == "CALIBRATED ESTIMATE" and p["speed"]["usable_references"] == 2
    assert p["speed"]["basis"] == "scaled from a measured model of the same architecture on this hardware"
    assert all("DOCUMENTED" not in ref["source"] for ref in p["speed"]["references"])   # another architecture


def test_stale_identity_rows_are_not_calibration(env, monkeypatch):
    import services.hub.preflight as module
    measured = dense_model(layers=8, block_mib=2)
    path = env.tmp / "Measured-Q4_K_M.gguf"
    _write_model(path, measured)
    env.db.exec("INSERT INTO model_artifacts(id,file_name,local_path,size_bytes,source,artifact_kind,added_at) "
                "VALUES(?,?,?,?,?,?,?)", ("art-1", path.name, str(path), path.stat().st_size, "import", "gguf", "now"))
    _bench_row(env.db, "art-1", None, 150.0, {"context_tokens": 4096, "gpu_layers": 9})
    monkeypatch.setattr(module, "evidence_identity", lambda art, adapter: "research-v1-different")
    assert not [r for r in env.svc.references() if r.source.startswith("benchmark row")]
    assert run(env)["preview"]["speed"]["provenance"] == "ANALYTICAL ESTIMATE"


# ------------------------------------------------------------------ hand-off to Auto Optimize
def test_predicted_configuration_is_saved_for_the_recommended_file(env):
    run(env)
    plan = env.svc.plan_for_download(REPO, "model-Q8_0.gguf", "hw-1")
    assert plan["stage"] == "PREDICTED" and plan["config"]["gpu_layers"] == 9 and plan["context_tokens"] == 8192
    assert plan["backend_id"] == "llama.cpp" and "Auto Optimize replaces it" in plan["note"]
    assert env.svc.plan_for_download(REPO, "model-Q8_0.gguf", "hw-2") is None     # other hardware
    assert env.svc.plan_for_download(REPO, "never-analyzed.gguf", "hw-1") is None
    assert env.svc.plan_for_download("other/repo", "model-Q8_0.gguf", "hw-1") is None


def test_tuner_measures_the_predicted_configuration_first():
    dims = {"gpu_layers", "flash_attn", "kv_k", "kv_v", "ubatch", "cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"}
    seed = {"gpu_layers": 14, "cpu_moe": True, "moe_cache_mib": 512, "moe_cache_cpu_share": 0.5, "kv_k": "q8_0",
            "kv_v": "q8_0", "flash_attn": "on", "ubatch": 512, "context_tokens": 8192, "threads": None}
    plan = build_plan("llama.cpp", True, dims, seed=seed)
    assert plan["groups"][0]["name"] == "predicted configuration"
    assert plan["groups"][0]["configs"] == [{"gpu_layers": 14, "flash_attn": "on", "kv_k": "q8_0", "kv_v": "q8_0",
                                             "ubatch": 512, "cpu_moe": True, "moe_cache_mib": 512,
                                             "moe_cache_cpu_share": 0.5}]
    assert build_plan("llama.cpp", True, dims)["groups"][0]["name"] != "predicted configuration"


def test_seed_is_reduced_to_what_the_backend_can_be_given():
    dims = {"gpu_layers", "flash_attn", "kv_k", "kv_v", "cpu_moe", "moe_cache_mib", "context_tokens"}
    seed = {"gpu_layers": 14, "cpu_moe": False, "moe_cache_mib": 512, "kv_k": "auto", "kv_v": "auto",
            "flash_attn": "auto", "nonsense": 1}
    # experts that stay on the GPU carry no expert settings; "auto" is a default, not a prediction
    assert seed_config(seed, dims, is_moe=True) == {"gpu_layers": 14}
    assert seed_config(seed, dims, is_moe=False) == {"gpu_layers": 14}
    assert seed_config({**seed, "cpu_moe": True}, dims, is_moe=True) == {"gpu_layers": 14, "cpu_moe": True,
                                                                        "moe_cache_mib": 512}
    assert seed_config({**seed, "cpu_moe": True}, dims, is_moe=False) == {"gpu_layers": 14}
    assert seed_config({**seed, "gpu_layers": None}, dims, True) is None          # no placement, nothing to seed
    assert seed_config({}, dims, True) is None


def test_microbatch_is_an_automatic_tuning_dimension():
    dims = {"gpu_layers", "ubatch", "flash_attn"}
    groups = build_plan("llama.cpp", False, dims)["groups"]
    ubatch = next(g for g in groups if g["stage"] == "ubatch")
    assert [c["ubatch"] for c in ubatch["configs"]] == [256, 128]
    assert "ubatch" not in [g["stage"] for g in build_plan("llama.cpp", False, {"gpu_layers"})["groups"]]


def test_tuner_carries_the_seed_attribute():
    t = AutoTuner(None, None, None, None, "x.gguf", "a", False)
    assert t.seed is None


# ------------------------------------------------------------------ HTTP endpoints
@pytest.fixture()
def control(tmp_path, monkeypatch):
    import services.control.main as module
    db = DB(tmp_path / "control.sqlite3")
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")
    adapter = FakeAdapter(exe)
    hub = FakeHub()
    details = {REPO: detail(), "acme/other": detail(sha="r9")}
    monkeypatch.setattr(module, "db", db)
    monkeypatch.setattr(module, "BACKEND_EXE", str(exe))
    monkeypatch.setattr(module, "downloads", DownloadManager(db, tmp_path / "models"))
    monkeypatch.setattr(module, "library", ModelLibrary(db))
    monkeypatch.setattr(module, "converter", NinferConverter(db, tmp_path))
    monkeypatch.setattr(module, "jobs", JobRegistry())
    monkeypatch.setattr(module, "runtime", RuntimeManager(adapter))
    monkeypatch.setattr(module, "runner", BenchmarkRunner(adapter, module.telemetry, db))
    def _resolve_adapter(backend_id):
        if backend_id not in ("llama.cpp", "llamacpp"):
            raise module.HTTPException(409, f"{backend_id} is not installed in this test")
        return adapter
    monkeypatch.setattr(module, "resolve_adapter", _resolve_adapter)
    monkeypatch.setattr(module, "get_adapter", lambda: adapter)
    monkeypatch.setattr(module, "find_ninfer_exe", lambda: None)
    monkeypatch.setattr(module, "_state", {
        "adapter": adapter, "ninfer_adapter": None, "hardware": REPORT, "hardware_fingerprint": "hw-1",
        "optimize_jobs": {}, "bench_progress": {}, "backend_installs": {},
    })
    module.preflight.db = db
    module.preflight.inspector = hub
    module._repo_memo._data.clear()
    monkeypatch.setattr(module.catalog, "model_detail",
                        lambda repo_id, revision=None: details.get(repo_id) or {"error": "repository not found"})
    with TestClient(module.app) as client:
        yield SimpleNamespace(mod=module, db=db, hub=hub, details=details, client=client, adapter=adapter, tmp=tmp_path)


def test_preflight_route_is_not_swallowed_by_the_repository_route(control):
    r = control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": 4096})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["repo_id"] == REPO and body["requested_context_tokens"] == 4096
    assert [v["name"] for v in body["variants"]] == [f"model-{q}.gguf" for q in QUANTS]
    assert control.client.get(f"/api/catalog/models/{REPO}").status_code == 200     # the plain route still works


def test_repository_manifest_is_fetched_once_for_several_analyses(control):
    calls = []
    original = control.mod.catalog.model_detail

    def counting(repo_id, revision=None):
        calls.append(repo_id)
        return original(repo_id, revision)
    control.mod.catalog.model_detail = counting
    for ctx in (4096, 8192, 16384):
        assert control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": ctx}).status_code == 200
    assert calls == [REPO]


def test_batch_analysis_is_bounded_per_request(control):
    repos = ",".join([REPO] * 6)
    r = control.client.get("/api/catalog/preflight", params={"repos": repos, "context": 4096})
    assert r.status_code == 200 and len(r.json()["results"]) == 4          # at most four repositories per call
    first = r.json()["results"][0]
    assert first["repo_id"] == REPO and first["verdict"] in VERDICTS and first["recommended_file"]
    assert first["file"]["size_bytes"] == _size(files()[first["file"]["name"]])
    bad = control.client.get("/api/catalog/preflight", params={"repos": "a/b,../..,x"}).json()["results"]
    assert [r["verdict"] for r in bad] == ["UNKNOWN", "UNKNOWN", "UNKNOWN"]
    assert "repository not found" in bad[0]["reasons"][0] and "invalid repository id" in bad[1]["reasons"][0]
    assert control.client.get("/api/catalog/preflight").json() == {"results": [], "context": 8192}


def test_invalid_input_is_rejected_before_any_request(control):
    assert control.client.get("/api/catalog/models/a/b/preflight", params={"file": "../etc/passwd"}).status_code == 400
    assert control.client.get("/api/catalog/models/a/b/preflight", params={"file": "x/y.gguf"}).status_code == 400
    assert control.client.get("/api/catalog/models/..%2F..%2Fx/preflight").status_code == 400
    assert control.hub.calls == []


def test_hub_error_is_passed_on_as_a_client_error(control):
    control.details["acme/gated"] = {"error": "gated: access requires accepting terms", "gated": True}
    r = control.client.get("/api/catalog/models/acme/gated/preflight")
    assert r.status_code == 400 and "gated" in r.json()["detail"]


def test_a_failing_analysis_never_takes_the_server_down(control, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("unexpected")
    monkeypatch.setattr(control.mod.preflight, "analyze_repo", boom)
    r = control.client.get(f"/api/catalog/models/{REPO}/preflight")
    assert r.status_code == 200 and "analysis failed" in r.json()["error"]
    assert control.client.get("/api/health").status_code == 200


def test_hardware_is_scanned_before_the_first_analysis(control, monkeypatch):
    scanned = []
    control.mod._state["hardware"] = None
    monkeypatch.setattr(control.mod, "scan_hardware", _record_scan(scanned))
    assert control.client.get(f"/api/catalog/models/{REPO}/preflight").status_code == 200
    assert scanned == [True]


def _record_scan(scanned):
    async def scan():
        scanned.append(True)
        control_mod(). _state["hardware"] = REPORT
        return {"scanned": True}
    return scan


def control_mod():
    import services.control.main as module
    return module


def test_download_finish_hands_the_prediction_to_the_downloaded_model(control):
    r = control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": 8192}).json()
    name = r["recommended"]["file"]
    dest = control.tmp / "downloads" / "acme__model" / name
    dest.parent.mkdir(parents=True)
    _write_model(dest, files()[name])
    job = SimpleNamespace(kind="gguf", dest_path=dest, repo_id=REPO, revision="rev1", actual_sha256=None,
                          file_name=name)
    asyncio.run(control.mod._on_download_finished(job))
    saved = control.db.get_json("preflight_start:" + job.artifact_id)
    assert saved["stage"] == "PREDICTED" and saved["config"]["gpu_layers"] == 9
    row = control.db.query("SELECT * FROM model_artifacts WHERE id=?", (job.artifact_id,))[0]
    shown = control.mod._decorate_models([row])[0]
    assert shown["predicted"]["status"] == "BEST PREDICTED" and shown["predicted"]["applicable"] is True
    assert shown["profile"] is None                                            # nothing has been verified yet


def test_best_predicted_yields_to_a_verified_profile(control):
    r = control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": 8192}).json()
    name = r["recommended"]["file"]
    dest = control.tmp / "d" / name
    dest.parent.mkdir(parents=True)
    _write_model(dest, files()[name])
    aid = control.mod.register_artifact(dest, source="download", repo_id=REPO)
    control.db.set_json("preflight_start:" + aid, {"config": {"gpu_layers": 9}, "hardware_fingerprint": "hw-1",
                                                   "speed": {"decode": {"value": 100}}})
    control.db.exec("INSERT INTO profiles(id,name,artifact_id,backend_id,config_json,fingerprint,objective,"
                    "created_at,updated_at,validation_state,recommended,decode_tps) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("p1", "best", aid, "llama.cpp", "{}", "research-v1-x", "balanced", "now", "now", "validated", 1, 77.0))
    monkey_fp = control.mod._state.get("hardware_fingerprint")
    import services.control.main as module
    original = module.evidence_identity
    module.evidence_identity = lambda art, adapter: "research-v1-x"
    try:
        shown = module._decorate_models(control.db.query("SELECT * FROM model_artifacts WHERE id=?", (aid,)))[0]
    finally:
        module.evidence_identity = original
    assert shown["profile"]["decode_tps"] == 77.0                       # verified: takes precedence
    assert shown["predicted"]["status"] == "BEST PREDICTED" and shown["predicted"]["applicable"] is False
    assert "verified profile exists" in shown["predicted"]["note"]
    assert monkey_fp == "hw-1"


def test_auto_optimize_starts_from_the_predicted_configuration(control, monkeypatch):
    captured = {}

    class TunerSpy:
        def __init__(self, *a, **k):
            captured["tuner"] = self
            self.seed = None
            self.owner = None
            self.events = []

    r = control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": 8192}).json()
    name = r["recommended"]["file"]
    dest = control.tmp / "d" / name
    dest.parent.mkdir(parents=True)
    _write_model(dest, files()[name])
    aid = control.mod.register_artifact(dest, source="download", repo_id=REPO)
    control.db.set_json("preflight_start:" + aid, {"config": {"gpu_layers": 7, "ubatch": 256},
                                                   "hardware_fingerprint": "hw-1"})
    monkeypatch.setattr(control.mod, "AutoTuner", TunerSpy)
    monkeypatch.setattr(control.mod, "require_runtime_available", lambda: None)
    coros = {}
    def capture_start(exclusive, job_id, kind, coro, cancel=None):
        # Phase 21 builds the tuner inside the job (one per engine); drive the coroutine
        # just far enough to construct it, then let whatever follows fail harmlessly.
        coros["coro"] = coro
        return SimpleNamespace(done=lambda: False)
    monkeypatch.setattr(control.mod.jobs, "start", capture_start)
    resp = control.client.post("/api/optimize", json={"artifact_id": aid, "context_tokens": 8192})
    assert resp.status_code == 200, resp.text
    import asyncio, contextlib
    with contextlib.suppress(Exception):
        asyncio.run(coros["coro"])
    assert captured["tuner"].seed == {"gpu_layers": 7, "ubatch": 256}


# ------------------------------------------------------------------ speed of a first contact
def test_brief_analysis_for_a_results_list_reads_exactly_one_header(env):
    r = run(env, brief_only=True)
    assert [n for n, _ in env.hub.calls] == ["model-Q2_K.gguf"]            # the smallest file only
    assert r["preview"] is None and r["context_options"] == []
    assert r["recommended"]["file"] == "model-Q8_0.gguf"
    assert r["variants"][0]["verdict"] == "GOOD FIT" and r["variants"][0]["cpu_capable"] is not None
    assert r["metadata"] == {"bytes_fetched": env.hub.transferred, "headers_read": 1,
                             "architecture_source": "model-Q2_K.gguf"}
    assert r["elapsed_ms"] >= 0
    # A later full analysis of the same repository is a different cache entry.
    assert run(env)["cached"] is False and len(env.hub.calls) == 2


def test_unconfirmed_analysis_answers_from_one_header_and_says_so(env):
    r = run(env, confirm_recommended=False)
    assert [n for n, _ in env.hub.calls] == ["model-Q2_K.gguf"]
    assert r["preview"]["name"] == "model-Q8_0.gguf"
    assert r["preview"]["metadata_basis"] == "sibling:model-Q2_K.gguf"
    assert r["recommended"]["file"] == "model-Q8_0.gguf"
    # Confirming reads the file's own header and keeps the recommendation.
    full = run(env)
    assert full["cached"] is False and [n for n, _ in env.hub.calls].count("model-Q8_0.gguf") == 1
    assert full["preview"]["metadata_basis"] == "header"
    assert full["cached"] is False and run(env)["cached"] is True


def test_batch_endpoint_uses_brief_analysis(control):
    r = control.client.get("/api/catalog/preflight", params={"repos": f"{REPO},{REPO}", "context": 4096})
    assert r.status_code == 200
    # One header per call at most; two simultaneous calls for the same repository may share one.
    assert 1 <= len(control.hub.calls) <= 2 and {n for n, _ in control.hub.calls} == {"model-Q2_K.gguf"}
    full = control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": 4096}).json()
    assert full["preview"]["metadata_basis"] == "header"
    fast = control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": 4096, "confirm": "false"}).json()
    assert fast["preview"]["metadata_basis"] != "header"


# ------------------------------------------------------------------ what a real repository looks like
def test_files_that_are_not_models_are_left_out_and_never_describe_the_model(env):
    """Found live: a repository's smallest .gguf was its imatrix calibration data."""
    imatrix = synth_model({"general.type": "imatrix", "imatrix.chunk_count": 3}, [("q.weight", [8, 8], 0, 1024)])
    hub = {"calib/imatrix_unsloth.gguf": imatrix, **files()}
    env.hub.files = hub
    r = run(env, d=detail(hub_files=hub))
    assert [v["name"] for v in r["variants"]] == [f"model-{q}.gguf" for q in QUANTS]
    assert [(a["name"], a["size_bytes"]) for a in r["auxiliary_files"]] == [("calib/imatrix_unsloth.gguf", _size(imatrix))]
    assert r["recommended"]["file"] == "model-Q8_0.gguf" and r["variants"][0]["verdict"] == "GOOD FIT"
    assert not any("imatrix" in n for n, _ in env.hub.calls)


def test_a_file_whose_header_says_it_is_not_a_model_is_not_supported(env):
    """When nothing in the repository is a language model, each file is judged by its own header."""
    tools = synth_model({"general.type": "tools", "general.architecture": "llama"}, [("tok.weight", [8, 8], 0, 1024)])
    env.hub.files = {"vocab-only.gguf": tools}
    r = run(env, d=detail(hub_files={"vocab-only.gguf": tools}))
    v = r["variants"][0]
    assert v["verdict"] == "NOT SUPPORTED" and "'tools' file" in v["reasons"][0]
    assert v["metadata_confirmed"] is True and r["recommended"] is None


def test_a_repository_holding_several_models_analyses_the_main_one_and_lists_the_rest(env):
    """Found live: quantizations of a model, a separate MTP draft model, a BF16 split."""
    draft = dense_model(layers=2, block_mib=1)
    hub = {**files(), "MTP/mtp-model-Q4_0.gguf": draft}
    env.hub.files = hub
    r = run(env, d=detail(hub_files=hub))
    assert r["model_family"] == "model"
    assert [v["name"] for v in r["variants"]] == [f"model-{q}.gguf" for q in QUANTS]
    assert r["other_models"] == [{"family": "mtp-model", "files": ["MTP/mtp-model-Q4_0.gguf"]}]
    assert not any("mtp" in n for n, _ in env.hub.calls)          # the draft is never read or measured
    # Asking for the draft analyses the draft, on its own.
    asked = run(env, d=detail(hub_files=hub), exact_file="MTP/mtp-model-Q4_0.gguf")
    assert asked["model_family"] == "mtp-model" and asked["preview"]["name"] == "MTP/mtp-model-Q4_0.gguf"
    assert asked["other_models"] == [{"family": "model", "files": [f"model-{q}.gguf" for q in QUANTS]}]


def test_a_split_file_is_described_from_its_first_part_and_says_so(env):
    from services.hub.remote import shard_groups
    first = dense_model(layers=2, block_mib=2)            # holds the first two of the model's four blocks
    first.kv["split.count"] = 2
    first.kv["llama.block_count"] = 4
    total = 2 * _size(first)
    hub = {"big-00001-of-00002.gguf": first}
    env.hub.files = hub
    d = {"repo_id": REPO, "sha": "rev1", "gguf_files": [
        {"name": "big-00001-of-00002.gguf", "size": _size(first)},
        {"name": "big-00002-of-00002.gguf", "size": _size(first)}], "other_files": []}
    r = run(env, d=d)
    v = r["variants"][0]
    assert [n for n, _ in env.hub.calls] == ["big-00001-of-00002.gguf"]     # one header, not one per shard
    assert v["size_bytes"] == total and v["is_split"] and v["metadata_confirmed"] is True
    assert "2 parts read" in v["metadata_basis_label"]
    assert v["feasibility"] == "FITS_PREDICTED" and v["verdict"] in VERDICTS
    assert len(shard_groups(d["gguf_files"])[0]["shards"]) == 2


def test_files_in_repository_subfolders_can_be_downloaded_safely(control, monkeypatch):
    """Found live: models are kept in sub-folders; the name check used to reject them."""
    d = detail()
    d["gguf_files"].append({"name": "BF16/model-BF16.gguf", "size": 5000, "lfs_sha256": "cd" * 32})
    control.details[REPO] = d
    queued = []

    def fake_enqueue(job_id, repo_id, file_name, revision, url=None, expected_size=None, kind="gguf",
                     sha256_expected=None, dest_dir=None):
        queued.append((file_name, expected_size, sha256_expected))
        return SimpleNamespace(snapshot=lambda: {"id": job_id})
    monkeypatch.setattr(control.mod.downloads, "enqueue", fake_enqueue)
    r = control.client.post("/api/downloads", json={"repo_id": REPO, "file_name": "BF16/model-BF16.gguf",
                                                    "dest_dir": str(control.tmp / "dl")})
    assert r.status_code == 200, r.text
    assert queued == [("BF16/model-BF16.gguf", 5000, "cd" * 32)]
    for bad in ("../x.gguf", "a/../../x.gguf", "C:/x.gguf", "a" + chr(92) + "b.gguf",  ".hidden/x.gguf", "a//b.gguf", ".."):
        assert control.client.post("/api/downloads", json={"repo_id": REPO, "file_name": bad}).status_code == 400, bad
    assert control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"file": "../x"}).status_code == 400
    assert len(queued) == 1


def test_a_draft_model_is_never_taken_for_the_repository_model(env):
    """Found live: a repository held a 3-file model and a 3-file MTP draft; the tie went to the draft."""
    draft = dense_model(layers=2, block_mib=1)
    hub = {"model-Q4_K_M.gguf": dense_model(layers=8, block_mib=2), "model-Q8_0.gguf": dense_model(layers=8, block_mib=3),
           "mtp-model-Q4_0.gguf": draft, "mtp-model-Q8_0.gguf": draft, "dflash-model-Q8_0.gguf": draft}
    env.hub.files = hub
    r = run(env, d=detail(hub_files=hub))
    assert r["model_family"] == "model" and [v["name"] for v in r["variants"]] == ["model-Q4_K_M.gguf", "model-Q8_0.gguf"]
    assert sorted(o["family"] for o in r["other_models"]) == ["dflash-model", "mtp-model"]
    assert not any(n.startswith(("mtp", "dflash")) for n, _ in env.hub.calls)


def test_a_file_already_at_the_destination_folder_is_reused_and_gets_the_prediction(control):
    """The other reuse path: nothing in the library yet, but the identical file is where the
    user chose to download. Nothing is downloaded, and the prediction still reaches the model."""
    r = control.client.get(f"/api/catalog/models/{REPO}/preflight", params={"context": 8192}).json()
    name = r["recommended"]["file"]
    dest_dir = control.tmp / "downloads"
    final = dest_dir / "acme__model" / name
    final.parent.mkdir(parents=True)
    _write_model(final, files()[name])
    import hashlib
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    next(f for f in control.details[REPO]["gguf_files"] if f["name"] == name)["lfs_sha256"] = digest
    queued = []
    monkey_calls = []

    def fake_enqueue(*a, **k):
        monkey_calls.append(a)
        raise AssertionError("nothing must be downloaded")
    control.mod.downloads.enqueue = fake_enqueue
    dl = control.client.post("/api/downloads", json={"repo_id": REPO, "file_name": name, "dest_dir": str(dest_dir),
                                                    "sha256": digest, "kind": "gguf"})
    assert dl.status_code == 200, dl.text
    body = dl.json()
    assert body["reused"] is True and "matching SHA256 at destination" in body["note"] and not monkey_calls
    aid = body["artifact"]["id"]
    saved = control.db.get_json("preflight_start:" + aid)
    assert saved["stage"] == "PREDICTED" and saved["config"]["gpu_layers"] == 9


def test_a_failed_hand_off_never_fails_a_download(control, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("plan lookup broke")
    monkeypatch.setattr(control.mod.preflight, "plan_for_download", boom)
    name = "model-Q8_0.gguf"
    final = control.tmp / "d2" / "acme__model" / name
    final.parent.mkdir(parents=True)
    _write_model(final, files()[name])
    import hashlib
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    next(f for f in control.details[REPO]["gguf_files"] if f["name"] == name)["lfs_sha256"] = digest
    dl = control.client.post("/api/downloads", json={"repo_id": REPO, "file_name": name,
                                                    "dest_dir": str(control.tmp / "d2"), "sha256": digest})
    assert dl.status_code == 200 and dl.json()["reused"] is True


def test_prediction_validation_endpoint_reports_this_computers_evidence(control):
    report = control.client.get("/api/prediction/validation").json()
    assert report["stage"] == "VALIDATION" and "other models' measurements" in report["method"]
    assert report["status"] == "INSUFFICIENT_DATA" and report["counts"]["observations"] == 0
    assert "cannot be measured" in report["statement"] and report["metrics"] == {}
    # After a verified run exists it is counted, and still not called "accuracy" from one run.
    from tests.unit.test_control_plane import make_model
    (control.tmp / "val").mkdir()
    aid = control.mod.register_artifact(make_model(control.tmp / "val"), source="import")
    control.db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,"
                    "fingerprint,decode_tps,prefill_tps,prompt_tokens,quality_ok,hardware_fingerprint,provenance) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("b-val", aid, "llama.cpp", "1", '{"context_tokens": 4096, "gpu_layers": 9}',
                     '{"prompt_tokens": 1024, "output_tokens": 256, "cache_n": 0}', "research-v1-fixture", 40.0,
                     900.0, 1024, 1, control.mod._state["hardware_fingerprint"], "measured"))
    report = control.client.get("/api/prediction/validation").json()
    assert report["counts"]["observations"] == 1 and report["counts"]["models"] == 1
    assert report["status"] == "INSUFFICIENT_DATA"
    obs = report["observations"][0]
    assert obs["decode_tps"] == 40.0
    assert obs["hardware_fingerprint"] == control.mod._state["hardware_fingerprint"]
    assert report["evaluation_errors"] == []
    assert obs["context_capacity"] == 4096 and obs["placement"]["gpu_layers"] == 9
