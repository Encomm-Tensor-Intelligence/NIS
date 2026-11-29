"""Phase 12, prediction validation: held-out evaluation, leakage exclusion, metrics arithmetic.

Synthetic models and synthetic "measured" speeds (TEST-ONLY). The numbers exist to check
the arithmetic and the exclusion rules, not to say anything about real prediction accuracy.
"""
import sys

import pytest

sys.path.insert(0, ".")

from services.control.db import DB
from services.performance import costmodel as cm
from services.performance import preflight as pf
from services.performance import validation as v
from tests.unit.synthetic import dense_model, header_bytes

MIB = 1048576
HW = {"vram_total_mib": 8192, "vram_free_mib": 8192, "ram_total_mib": 32679, "ram_available_mib": 30631,
      "shared_vram_mib": 0, "cpu_physical_cores": 8}
LIM = cm.limits({"gpus": [{"name": "NVIDIA GeForce RTX 3070", "pcie_gen": 3, "pcie_link_width": 16}],
                 "cpu_physical_cores": 8, "ram_total_mib": 32679})
TINY_RAM = {**HW, "ram_available_mib": 100}


def write_model(path, layers, block_mib):
    gg = dense_model(layers=layers, block_mib=block_mib)
    head = header_bytes(gg.kv, [(t.name, t.dims, t.type, t.stored_bytes) for t in gg.tensors.values()])
    size = sum(t.stored_bytes + (-t.stored_bytes % 32) for t in gg.tensors.values())
    path.write_bytes(head + bytes(size))
    return path


_ROWS = [0]


def add_run(db, tmp_path, name, layers, block_mib, decode, prefill=1000.0, ctx=4096, prompt=1024, rid=None,
            gpu_layers=999):
    """A model file on disk plus one verified benchmark row for it (a model may have several)."""
    path = tmp_path / f"{name}.gguf"
    if not path.exists():
        write_model(path, layers, block_mib)
    aid = f"art-{name}"
    if not db.query("SELECT 1 FROM model_artifacts WHERE id=?", (aid,)):
        db.exec("INSERT INTO model_artifacts(id,file_name,local_path,size_bytes,sha256,quant,arch,is_moe,source,"
                "artifact_kind,added_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (aid, path.name, str(path), path.stat().st_size, f"sha-{name}", "Q4_K_M", "llama", 0, "import",
                 "gguf", "now"))
    config = {"context_tokens": ctx, "gpu_layers": gpu_layers, "kv_k": "auto", "kv_v": "auto"}
    _ROWS[0] += 1
    rid = rid or f"b-{_ROWS[0]}"
    db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,workload_json,fingerprint,"
            "decode_tps,prefill_tps,ttft_ms,prompt_tokens,output_tokens,peak_vram_mib,peak_ram_mib,quality_ok,"
            "hardware_fingerprint,provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, aid, "llama.cpp", "12631", __import__("json").dumps(config),
             __import__("json").dumps({"prompt_tokens": prompt, "output_tokens": 256, "cache_n": 0}),
             f"research-v1-{name}", decode, prefill, 50.0, prompt, 256, 2000.0, 1500.0, 1, "hw-1", "measured"))
    return rid


# --------------------------------------------------------------------------- observations
def test_observation_carries_everything_a_validation_needs(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    add_run(db, tmp_path, "a", 8, 5, 100.0, prefill=2000.0, ctx=8192, prompt=2048, gpu_layers=9)
    obs = v.load_observations(db, fingerprint="hw-1")["observations"]
    assert len(obs) == 1
    o = obs[0]
    pub = v.observation_public(o)
    for key in ("hardware_fingerprint", "architecture", "model_id", "quant", "backend_build", "workload",
                "context_capacity", "filled_context", "placement", "decode_tps", "prefill_tps", "peak_vram_mib",
                "peak_ram_mib"):
        assert key in pub, key
    assert pub["hardware_fingerprint"] == "hw-1" and pub["quant"] == "Q4_K_M" and pub["backend_build"] == "12631"
    assert pub["context_capacity"] == 8192 and pub["filled_context"] == 2048    # none reused from cache
    assert pub["placement"] == {"context_tokens": 8192, "gpu_layers": 9, "kv_k": "auto", "kv_v": "auto"}
    assert pub["decode_tps"] == 100.0 and pub["prefill_tps"] == 2000.0
    assert "facts" not in pub and "placement_view" not in pub                 # internal, not exported


def test_runs_from_other_hardware_and_unconfirmed_runs_are_left_out(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    add_run(db, tmp_path, "a", 8, 5, 100.0)
    add_run(db, tmp_path, "b", 8, 5, 90.0)
    add_run(db, tmp_path, "c", 8, 5, 80.0)
    db.exec("UPDATE benchmarks SET hardware_fingerprint='hw-other' WHERE artifact_id='art-b'")
    db.exec("UPDATE benchmarks SET hardware_fingerprint=NULL WHERE artifact_id='art-c'")
    got = v.load_observations(db, fingerprint="hw-1")
    assert [o.model_id for o in got["observations"]] == ["sha-a"]
    assert got["skipped"]["other_hardware"] == 1 and got["skipped"]["identity_not_confirmed"] == 1
    # An older row qualifies when its evidence identity still matches; one from another machine does not.
    def identity_check(row):
        return "research-v1-c" if "art-c" in row["artifact_id"] else "something-else"
    got = v.load_observations(db, fingerprint="hw-1", identity_check=identity_check)
    assert sorted(o.model_id for o in got["observations"]) == ["sha-a", "sha-c"]


# --------------------------------------------------------------------------- leakage
def test_confirmed_legacy_rows_share_the_current_hardware_identity(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    add_run(db, tmp_path, "a", 8, 1, 100.0, rid="old")
    add_run(db, tmp_path, "a", 8, 1, 100.0, rid="current")
    db.exec("UPDATE benchmarks SET hardware_fingerprint=NULL WHERE id='old'")
    calls = []
    report = v.validate(db, LIM, fingerprint="hw-1", identity_check=lambda row: "research-v1-a",
                        predict=spy_predictor(calls))
    assert report["counts"]["models"] == report["counts"]["hardware"] == 1
    assert all(not refs for _, refs in calls[::2])


def test_cross_model_status_requires_scored_predictions(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    three_models(db, tmp_path)
    report = v.validate(db, LIM, fingerprint="hw-1", predict=spy_predictor([]))
    assert report["cross_model"]["status"] == "INSUFFICIENT_DATA"
    assert report["metrics"]["analytical"]["decode"]["n"] == 6
    assert "None" not in report["statement"]


def spy_predictor(calls):
    def predict(obs, gg, refs):
        calls.append((obs.id, [r.label for r in refs]))
        return {"analytic": {"decode": {"low": 1, "value": 1, "high": 100000}, "prefill": None}}
    return predict


def test_the_target_measurement_and_its_model_are_excluded_from_its_calibration(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    for model, decode in (("a", 100.0), ("b", 80.0), ("c", 60.0)):
        add_run(db, tmp_path, model, 8, 5, decode, rid=f"r-{model}-1")
        add_run(db, tmp_path, model, 8, 5, decode * 1.1, rid=f"r-{model}-2")
    calls = []
    r = v.validate(db, LIM, fingerprint="hw-1", predict=spy_predictor(calls))
    # For each measurement the predictor is asked twice: held out (other models only), then
    # same-model. The held-out answer is what is scored, so that is the call checked here.
    assert len(calls) == 12
    held = {oid: labels for oid, labels in calls[0::2]}
    same_model = {oid: labels for oid, labels in calls[1::2]}
    assert len(held) == 6
    assert all(len(labels) == 1 for labels in same_model.values())     # the one other run of the same model
    for obs_id, labels in held.items():
        model = obs_id.split("-")[1]
        assert labels and all(not label.startswith(f"{model}.gguf") for label in labels), (obs_id, labels)
        assert len(labels) == 4                                   # two runs of each of the other two models
    assert all(row["held_out"] for row in r["rows"])


def test_same_model_rows_are_never_used_to_score_a_held_out_prediction(tmp_path):
    """Calibrating with the target's own measurement is interpolation; it must not count as accuracy."""
    db = DB(tmp_path / "s.sqlite3")
    add_run(db, tmp_path, "a", 8, 5, 100.0)
    r = v.validate(db, LIM, fingerprint="hw-1", predict=spy_predictor([]))
    assert r["metrics"]["held_out_calibrated"]["decode"]["n"] == 0
    assert r["metrics"]["same_model_calibrated"]["decode"]["n"] == 0
    assert r["status"] == "INSUFFICIENT_DATA" and "cannot be measured" in r["statement"]


# --------------------------------------------------------------------------- metrics
def banded(value_by_model):
    def predict(obs, gg, refs):
        if not refs:
            return {"analytic": {"decode": {"low": 1.0, "value": 50.0, "high": 500.0}}}
        value = value_by_model(obs)
        return {"analytic": {"decode": {"low": 1.0, "value": 50.0, "high": 500.0}},
                "calibrated": {"decode": {"low": value * 0.5, "value": value, "high": value * 1.5}}}
    return predict


def test_error_and_interval_coverage_are_computed_on_held_out_predictions(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    # measured decode: a 100, b 200, c 400 ; the predictor says 80, 300, 400 => errors 20 %, 50 %, 0 %
    for model, decode, guess in (("a", 100.0, 80.0), ("b", 200.0, 300.0), ("c", 400.0, 400.0)):
        for i in range(2):
            add_run(db, tmp_path, model, 8, 5, decode, rid=f"r-{model}-{i}")
    guesses = {"a.gguf": 80.0, "b.gguf": 300.0, "c.gguf": 400.0}
    calls = []
    r = v.validate(db, LIM, fingerprint="hw-1",
                   predict=banded(lambda o: guesses[o.model_label]))
    dec = r["metrics"]["held_out_calibrated"]["decode"]
    assert dec["n"] == 6 and dec["median_ape_pct"] == pytest.approx(20.0)
    assert dec["mean_ape_pct"] == pytest.approx(23.3, abs=0.1)
    cov = r["metrics"]["interval_coverage"]
    # a: 100 in [40,120] yes; b: 200 in [150,450] yes; c: 400 in [200,600] yes -> all inside
    assert cov["n"] == 6 and cov["share"] == 1.0 and "never a guaranteed bound" in cov["note"]
    assert r["status"] == "MEASURED" and r["cross_model"]["status"] == "MEASURED"
    assert r["cross_hardware"]["status"] == "INSUFFICIENT_DATA"        # one computer cannot show cross-hardware accuracy
    assert "not guaranteed bounds" in r["statement"]
    assert {row["estimator"] for row in r["rows"]} == {"calibrated", "analytic", "calibrated-same-model"}
    # Same-model rows are reported for contrast only and are never marked as held out.
    assert all(row["held_out"] is False for row in r["rows"] if row["estimator"] == "calibrated-same-model")


def test_an_interval_that_misses_lowers_coverage(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    for model, decode in (("a", 100.0), ("b", 200.0), ("c", 400.0)):
        for i in range(2):
            add_run(db, tmp_path, model, 8, 5, decode, rid=f"r-{model}-{i}")
    r = v.validate(db, LIM, fingerprint="hw-1", predict=banded(lambda o: 1000.0))   # always predicts 1000
    cov = r["metrics"]["interval_coverage"]
    assert cov["n"] == 6 and cov["share"] == 0.0                          # never inside [500, 1500]


# --------------------------------------------------------------------------- real predictor
def three_models(db, tmp_path):
    for model, decode, mb in (("a", 100.0, 5), ("b", 60.0, 10), ("c", 40.0, 18)):
        for i in range(2):
            add_run(db, tmp_path, model, 8, mb, decode, rid=f"r-{model}-{i}")


def test_the_production_predictor_is_evaluated_held_out(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    three_models(db, tmp_path)
    r = v.validate(db, LIM, fingerprint="hw-1")
    assert r["status"] == "MEASURED" and r["counts"]["models"] == 3 and r["counts"]["observations"] == 6
    held = [x for x in r["rows"] if x["estimator"] == "calibrated"]
    assert held and all(x["held_out"] and x["ape_pct"] is not None for x in held)
    assert all(x["metric"] in ("decode", "prefill") for x in r["rows"])
    assert r["metrics"]["analytical"]["decode"]["n"] == 6                  # analytical always has an answer here


def test_a_model_that_ran_here_but_is_called_not_supported_is_counted_as_a_false_unsupported(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    three_models(db, tmp_path)
    ok = v.validate(db, LIM, fingerprint="hw-1", hardware=HW, arch_support=lambda a: {"level": "builtin"})
    assert ok["metrics"]["memory_feasibility"]["false_unsupported"] == 0
    assert ok["metrics"]["memory_feasibility"]["evaluated"] == 6
    # The same runs, judged against a computer with almost no RAM: "not supported" is now wrong for each.
    bad = v.validate(db, cm.limits({}), fingerprint="hw-1", hardware=TINY_RAM,
                     arch_support=lambda a: {"level": "builtin"})
    assert bad["metrics"]["memory_feasibility"]["false_unsupported"] == 6
    assert sorted(bad["metrics"]["memory_feasibility"]["false_unsupported_models"]) == ["a.gguf", "b.gguf", "c.gguf"]
    assert bad["metrics"]["memory_feasibility"]["false_fits"] is None        # honestly not measurable yet


def test_unknown_hardware_gives_no_held_out_speed_and_says_so(tmp_path):
    db = DB(tmp_path / "s.sqlite3")
    three_models(db, tmp_path)
    lim = cm.limits({"gpus": [{"name": "Fixture GPU", "vram_total_mib": 8192}], "cpu_physical_cores": 8})
    r = v.validate(db, lim, fingerprint="hw-1")
    # No speed can be derived from the hardware alone, so the analytical figure is absent ...
    assert r["metrics"]["analytical"]["decode"]["n"] == 0
    # ... but measurements of other models are still scaled by bytes: usable, and flagged as weak.
    held = [x for x in r["rows"] if x["estimator"] == "calibrated" and x["metric"] == "decode"]
    assert len(held) == 6 and all(x["low_confidence"] is True for x in held)


def test_no_runs_means_no_accuracy_figure(tmp_path):
    r = v.validate(DB(tmp_path / "s.sqlite3"), LIM, fingerprint="hw-1")
    assert r["status"] == "INSUFFICIENT_DATA" and r["metrics"] == {} and r["rows"] == []
    assert "cannot be measured" in r["statement"]


# --------------------------------------------------------------------------- confidence
def test_confidence_follows_counted_calibration_support():
    target = {"arch": "llama", "model_type": "dense", "n_params_active": 1e9, "bits_per_weight": 4.5}
    def ref(arch, label, source="benchmark row (verified on this computer)", params=1e9):
        return pf.Ref({"arch": arch, "model_type": "dense", "n_params_active": params, "bits_per_weight": 4.5},
                      {}, use_gpu=True, cache_mib=0, decode_tps=1, prefill_tps=1, prompt_tokens=1024,
                      label=label, source=source)
    assert pf.confidence_class(pf.calibration_support(target, [])) == ("NONE", "no measurement of a comparable model on this computer")
    s = pf.calibration_support(target, [ref("llama", "m1")])
    assert s["comparable_measurements"] == 1 and pf.confidence_class(s)[0] == "LOW"
    s = pf.calibration_support(target, [ref("llama", "m1"), ref("llama", "m1")])
    assert s["distinct_models"] == 1 and pf.confidence_class(s)[0] == "LOW"
    s = pf.calibration_support(target, [ref("llama", "m1"), ref("llama", "m2"), ref("qwen3", "x")])
    assert s["comparable_measurements"] == 2 and pf.confidence_class(s)[0] == "LOW"       # too few points
    s = pf.calibration_support(target, [ref("llama", f"m{i}") for i in range(5)])
    assert pf.confidence_class(s)[0] == "MEDIUM"
    assert "not a verified benchmark" in pf.confidence_class(pf.calibration_support(
        target, [ref("llama", f"m{i}", source="DOCUMENTED MEASUREMENT") for i in range(5)]))[1]
    # A model of another architecture is not comparable evidence.
    assert pf.calibration_support(target, [ref("qwen3", "other")])["comparable_measurements"] == 0


def test_every_prediction_states_its_support_and_that_its_band_is_not_a_guarantee():
    gg = dense_model(layers=8, block_mib=30)
    facts = __import__("services.models.architecture", fromlist=["classify_gguf"]).classify_gguf(gg)
    r = pf.analyze(gg, facts, 8192, HW, LIM, arch_support={"level": "builtin"}, backend_available=True, refs=[])
    s = r["speed"]
    assert s["confidence"] == "NONE" and s["support"]["comparable_measurements"] == 0
    assert "not a guaranteed bound" in s["interval_note"] and s["support"]["distinct_hardware"] == 1
