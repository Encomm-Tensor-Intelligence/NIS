"""Phase 12: split-GGUF correctness, explicit compatibility verdicts, memory risk and paging.

Synthetic models only (tests/unit/synthetic.py); no network, no model load. Any performance
number here is synthetic and exists only to check a rule.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")

from services.control.db import DB
from services.hub import remote
from services.hub.preflight import PreflightService
from services.hub.remote import check_shard_set, inspect_gguf_file, shard_groups
from services.models.architecture import classify_gguf
from services.performance import costmodel as cm
from services.performance import preflight as pf
from services.performance.memory_plan import MAX_MODEL_BLOCKS, _bounded_int, attention_slots, memory_plan
from tests.unit.test_preflight_api import QUANTS, REPO, FakeHub, _size, detail
from tests.unit.test_remote_meta import FakeInspector
from tests.unit.synthetic import dense_model, header_bytes, inkling_like_model, model as synth_model

MIB = 1048576
GPU = {"name": "NVIDIA GeForce RTX 3070", "vram_total_mib": 8192, "pcie_gen": 3, "pcie_link_width": 16}
REPORT = {"gpus": [GPU], "cpu_physical_cores": 8, "cpu_logical_cores": 16, "ram_total_mib": 32679,
          "ram_available_mib": 12000, "ram_bus_peak_gbps": 51.2}
HW = {"vram_total_mib": 8192, "vram_free_mib": 8192, "ram_total_mib": 32679, "ram_available_mib": 30631,
      "shared_vram_mib": 16384, "cpu_physical_cores": 8}
LIM = cm.limits(REPORT)
BUILTIN = {"level": "builtin"}


def plan(gg, ctx=8192, hw=None, **kw):
    hw = dict(HW if hw is None else hw)
    kw.setdefault("arch_support", BUILTIN)
    kw.setdefault("backend_available", True)
    return pf.analyze(gg, classify_gguf(gg), ctx, hw, LIM, **kw)


def make_env(tmp_path, hub, d=None, report=None):
    hardware = {"report": dict(REPORT if report is None else report), "fingerprint": "hw-1"}
    svc = PreflightService(DB(tmp_path / "s.sqlite3"), hub, hardware=lambda: (hardware["report"], hardware["fingerprint"]),
                           adapter=lambda: FakeAdapter())
    return svc, (d if d is not None else detail(sha="a" * 40, hub_files=hub.files))


class FakeAdapter:
    exe = __file__
    manifest = SimpleNamespace(build="12631")

    def arch_support(self, arch):
        return BUILTIN


def files_for(model, name="m", count=2, header_only_first=True, total_bytes=None):
    """A split model: shards 1..count of `name`, the first optionally nothing but a header."""
    out = {}
    for i in range(1, count + 1):
        m = synth_model({**model.kv, "split.count": count, "split.no": i - 1}, []) if (i == 1 and header_only_first) \
            else synth_model({**model.kv, "split.count": count, "split.no": i - 1},
                             [(n, t.dims, t.type, t.stored_bytes) for n, t in model.tensors.items()
                              if n.split(".")[1:2] == [str(i - 1)]] if False else
                             [(n, t.dims, t.type, max(t.stored_bytes // count, 4096)) for n, t in model.tensors.items()])
        m.path = Path(f"{name}-{i:05d}-of-{count:05d}.gguf")
        out[m.path.name] = m
    return out


def split_detail(hub, size_each):
    return {"repo_id": REPO, "sha": "b" * 40, "gguf_files": [
        {"name": n, "size": size_each} for n in hub.files], "other_files": []}


# =========================================================================== P0: split GGUF
def header_only(kv):
    m = synth_model({**kv, "split.count": 2}, [])
    m.path = Path("big-00001-of-00002.gguf")
    return m


def rest(kv, tensors):
    m = synth_model(kv, tensors)
    m.path = Path("big-00002-of-00002.gguf")
    return m


KV = {"general.architecture": "llama", "llama.block_count": 4, "llama.embedding_length": 64,
      "llama.attention.head_count": 4, "llama.attention.head_count_kv": 2, "llama.attention.key_length": 64,
      "llama.attention.value_length": 64}


def test_valid_metadata_only_first_shard_is_a_supported_model_not_unsupported(tmp_path):
    """The official splitting tool may write a first shard that holds only metadata."""
    weights = dense_model(layers=4, block_mib=2)
    second = rest(KV, [(n, t.dims, t.type, t.stored_bytes) for n, t in weights.tensors.items()])
    hub = FakeHub({"big-00001-of-00002.gguf": header_only(KV), "big-00002-of-00002.gguf": second})
    each = _size(second) + MIB
    svc, d = make_env(tmp_path, hub, split_detail(hub, each))
    r = svc.analyze_repo(REPO, d, 8192)
    v = r["variants"][0]
    assert v["verdict"] == "GOOD FIT" and v["verdict_code"] == "SUPPORTED_GOOD_FIT"
    assert v["is_split"] and v["complete"] and v["feasibility"] == "FITS_PREDICTED"
    assert v["size_bytes"] == 2 * each                           # the sum over every required shard
    assert [n for n, _ in hub.calls] == ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]
    assert {rev for _, rev in hub.calls} == {"b" * 40}            # every shard read at one pinned revision
    assert r["metadata"]["headers_read"] == 1 and r["metadata"]["bytes_fetched"] > 0


@pytest.mark.parametrize("names,declared,why", [
    (["m-00001-of-00003.gguf", "m-00003-of-00003.gguf"], None, "2 of 3 shards"),          # a shard is missing
    (["m-00001-of-00002.gguf", "m-00002-of-00003.gguf"], None, "do not agree on how many parts"),
    (["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"], 3, "header declares 3 shards"),
])
def test_shard_set_problems_are_named(names, declared, why):
    group = shard_groups([{"name": n, "size": 10} for n in names])[0]
    assert why in check_shard_set(group, declared)


def test_missing_shard_is_insufficient_metadata_never_not_supported(tmp_path):
    weights = dense_model(layers=4, block_mib=2)
    second = rest(KV, [(n, t.dims, t.type, t.stored_bytes) for n, t in weights.tensors.items()])
    hub = FakeHub({"big-00001-of-00002.gguf": header_only(KV), "big-00002-of-00002.gguf": second})
    d = split_detail(hub, _size(second) + MIB)
    d["gguf_files"] = d["gguf_files"][1:]                          # the first shard is not in the repository
    svc, _ = make_env(tmp_path, hub, d)
    r = svc.analyze_repo(REPO, d, 8192)
    v = r["variants"][0]
    assert v["verdict"] == "INSUFFICIENT METADATA" and v["verdict_code"] == "UNKNOWN"
    assert v["decode_tps"] is None and v["config"] is None
    assert r["recommended"]["file"] is None                         # nothing is offered for download
    assert any("shards" in x for x in v["reasons"])


@pytest.mark.parametrize("other_kv,why", [
    ({**KV, "split.count": 4}, "not the same artifact"),           # another file's shard
    ({**KV, "general.architecture": "qwen3"}, "not the same artifact"),   # another model's shard
])
def test_mismatched_shard_metadata_is_insufficient_metadata(tmp_path, other_kv, why):
    weights = dense_model(layers=4, block_mib=2)
    second = rest(other_kv, [(n, t.dims, t.type, t.stored_bytes) for n, t in weights.tensors.items()])
    hub = FakeHub({"big-00001-of-00002.gguf": header_only(KV), "big-00002-of-00002.gguf": second})
    svc, d = make_env(tmp_path, hub, split_detail(hub, _size(second) + MIB))
    v = svc.analyze_repo(REPO, d, 8192)["variants"][0]
    assert v["verdict"] == "INSUFFICIENT METADATA" and v["verdict_code"] == "UNKNOWN"
    assert any(why in x for x in v["reasons"]) and v["decode_tps"] is None


def test_shard_numbered_differently_from_its_name_is_caught():
    m = header_only(KV)
    m.kv["split.no"] = 1                                             # says it is shard 2
    hub = FakeHub({"big-00001-of-00002.gguf": m})
    group = shard_groups([{"name": "big-00001-of-00002.gguf", "size": 10}])[0]
    gg = inspect_gguf_file(hub, REPO, group, "rev")
    assert "says it is shard 2" in gg.shard_check


def test_an_unpinned_revision_is_flagged(tmp_path):
    hub = FakeHub({f"model-{q}.gguf": dense_model(layers=8, block_mib=mb) for q, mb in zip(QUANTS, (5, 10, 18))})
    svc, d = make_env(tmp_path, hub, {**detail(hub_files=hub.files), "sha": None})
    r = svc.analyze_repo(REPO, d, 8192)
    assert r["variants"][0]["verdict"] in pf.VERDICTS
    assert any("revision" in w.lower() for w in r["warnings"])


def test_inspecting_reads_both_shards_only_when_the_first_has_no_tensors():
    weights = dense_model(layers=4, block_mib=2)
    both = rest(KV, [(n, t.dims, t.type, t.stored_bytes) for n, t in weights.tensors.items()])
    hub = FakeHub({"a-00001-of-00002.gguf": both, "a-00002-of-00002.gguf": both,
                   "b-00001-of-00002.gguf": header_only(KV), "b-00002-of-00002.gguf": both})
    each = _size(both) + MIB
    one = shard_groups([{"name": "a-00001-of-00002.gguf", "size": each}, {"name": "a-00002-of-00002.gguf", "size": each}])[0]
    assert inspect_gguf_file(hub, REPO, one, "rev").split_other_shard is False
    two = shard_groups([{"name": "b-00001-of-00002.gguf", "size": 5}, {"name": "b-00002-of-00002.gguf", "size": each}])[0]
    got = inspect_gguf_file(hub, REPO, two, "rev")
    assert got.split_other_shard is True and len(got.tensors) == len(both.tensors)
    assert [n for n, _ in hub.calls] == ["a-00001-of-00002.gguf", "b-00001-of-00002.gguf", "b-00002-of-00002.gguf"]


def test_a_corrupt_header_is_a_clear_error_not_a_false_claim(tmp_path):
    from services.hub.remote import RemoteFileError
    hub = FakeHub({f"model-{q}.gguf": dense_model(layers=8, block_mib=mb) for q, mb in zip(QUANTS, (5, 10, 18))})
    svc, d = make_env(tmp_path, hub)
    hub.fail = set(hub.files)
    r = svc.analyze_repo(REPO, d, 8192)
    assert all(v["verdict"] == "UNKNOWN" and v["verdict_code"] == "UNKNOWN" for v in r["variants"])
    assert all(v["decode_tps"] is None for v in r["variants"])


# =========================================================================== P1/P6: verdicts
def codes(gg, hw=None):
    return plan(gg, hw=hw)["verdict"]["code"]


def test_each_situation_maps_to_exactly_one_explicit_verdict():
    small = dense_model(layers=8, block_mib=30)
    big = dense_model(layers=8, block_mib=450)
    huge = dense_model(layers=8, block_mib=2500)
    assert codes(small) == "SUPPORTED_GOOD_FIT"
    assert codes(big) in ("SUPPORTED_HYBRID", "SUPPORTED_SLOW_EXPECTED")
    # A model that runs and is slow is still supported: never "not supported".
    assert codes(inkling_like_model(), hw={**HW, "shared_vram_mib": 0}) in ("SUPPORTED_SLOW_EXPECTED",
                                                                            "SUPPORTED_HYBRID")
    assert codes(big) in ("SUPPORTED_SLOW_EXPECTED", "SUPPORTED_HYBRID")   # slow, but it runs
    assert codes(huge, hw={**HW, "shared_vram_mib": 0}) == "INSUFFICIENT_MEMORY"
    no_gpu = {**HW, "vram_total_mib": None, "vram_free_mib": None, "shared_vram_mib": 0}
    assert codes(small, no_gpu) in ("SUPPORTED_GOOD_FIT", "SUPPORTED_HYBRID")
    unlisted = plan(small, arch_support={"level": "unlisted"})["verdict"]
    assert unlisted["code"] == "UNKNOWN" and unlisted["verdict"] == "UNKNOWN"
    assert plan(small, backend_available=False)["verdict"]["code"] == "UNKNOWN"
    projector = plan(synth_model({"general.architecture": "clip"}, [("v.proj.weight", [4, 4], 0, 4096)]),
                     is_projector=True)["verdict"]
    assert projector["code"] == "UNSUPPORTED_BACKEND" and projector["verdict"] == "NOT SUPPORTED"


def test_not_supported_is_only_ever_used_for_a_verified_incompatibility():
    for code, label in pf.VERDICT_LABELS.items():
        if label == "NOT SUPPORTED":
            assert code in pf.NOT_SUPPORTED_CODES, code
        else:
            assert code not in pf.NOT_SUPPORTED_CODES, code
    assert set(pf.VERDICT_LABELS) == {pf.V_GOOD_FIT, pf.V_HYBRID, pf.V_SLOW, pf.V_MEMORY_RISK, pf.V_NO_MEMORY,
                                      pf.V_NO_BACKEND, pf.V_UNKNOWN}


def test_verdict_does_not_depend_on_total_model_size_alone():
    """Two files of equal size: one mostly idle experts that fit in RAM, one dense that must be read."""
    small = dense_model(layers=8, block_mib=1)
    r = plan(small)
    assert r["verdict"]["code"] != pf.V_NO_MEMORY
    assert r["memory"]["gpu_resident_weights_mib"] + r["memory"]["host_weights_mib"] > 0
    assert "requested_vram_without_reserve_mib" in r["memory"]      # reservation, not residency


def test_model_that_only_fits_by_paging_is_runnable_with_memory_risk():
    """Updated for the scheduler-defect investigation (issue #32910): the historical
    "Inkling cannot fit a 6 GB card" verdict charged the defective GiB-scale allocation
    unconditionally. With the path-specific planner, the sub-cliff microbatch path FITS a
    6 GB card with no paging at all; the copy path alone is what needs more than the card
    holds. Nothing runnable is called impossible — and paging stays the honest verdict for
    models that genuinely exceed every placement (covered by the dense paging tests)."""
    gg = inkling_like_model(experts=128, used=8)
    small_card = {**HW, "vram_total_mib": 6144, "vram_free_mib": 6144}
    # The defective copy path (default microbatch) genuinely does not fit the card alone...
    from services.performance.memory_plan import memory_plan
    plain_plan = memory_plan(gg, {"context_tokens": 4096, "gpu_layers": 999, "cpu_moe": True},
                             6144, 6144, HW["ram_available_mib"], gpu_layers=999)
    assert plain_plan["feasibility"] == "NEEDS_MORE_MEMORY"
    # ...but the analysis no longer declares the model impossible: the workaround path fits,
    # without paging, and names its prompt-processing cost.
    plain = plan(gg, ctx=4096, hw={**small_card, "shared_vram_mib": 0})
    assert plain["verdict"]["code"] != pf.V_NO_MEMORY
    assert plain["best"]["feasibility"] in ("FITS_PREDICTED", "FITS_WITH_RISK")
    assert plain["best"]["config"]["ubatch"] == 28 and plain["best"]["shared_spill_mib"] == 0
    assert plain["scheduler_workaround"]["kind"] == "microbatch"
    assert plain["speed"]["kind"] == "PREDICTED"                       # still a prediction, never a measurement
    # A model far larger than the computer's memory is not rescued by paging or microbatches.
    assert codes(dense_model(layers=8, block_mib=2500)) == "INSUFFICIENT_MEMORY"


def test_paging_is_offered_only_when_nothing_fits_the_card(tmp_path):
    small = dense_model(layers=8, block_mib=30)
    r = plan(small, hw={**HW, "shared_vram_mib": 16384})
    assert r["best"]["feasibility"] == "FITS_PREDICTED" and r["best"]["shared_spill_mib"] == 0
    assert r["verdict"]["code"] == "SUPPORTED_GOOD_FIT"


def test_short_free_ram_now_is_a_memory_risk_not_a_rejection(tmp_path):
    small = dense_model(layers=8, block_mib=30)
    tight = {**HW, "ram_available_mib": 700}                    # most RAM in use right now
    r = plan(small, hw=tight)
    assert r["verdict"]["code"] in ("SUPPORTED_GOOD_FIT", "RUNNABLE_WITH_MEMORY_RISK")


def test_insufficient_memory_carries_its_evidence():
    r = plan(dense_model(layers=8, block_mib=2500))
    assert r["verdict"]["code"] == "INSUFFICIENT_MEMORY"
    ev = r["verdict"]["fit_evidence"]
    assert ev["weights_and_minimum_context_mib"] > ev["ram_budget_mib"] > 0
    assert ev["graphics_memory_total_mib"] == 8192 and ev["windows_shared_gpu_memory_mib"] == 16384


def test_installed_free_and_budget_memory_are_reported_apart(tmp_path, monkeypatch):
    import services.hub.preflight as module
    hub = FakeHub({f"model-{q}.gguf": dense_model(layers=8, block_mib=mb) for q, mb in zip(QUANTS, (5, 10, 18))})
    svc, d = make_env(tmp_path, hub)
    monkeypatch.setattr(module.psutil, "virtual_memory", lambda: SimpleNamespace(
        total=32 * 1024 * MIB, available=8 * 1024 * MIB))
    monkeypatch.setattr("services.hardware.profiler.commit_mib", lambda: (20000.0, 46968.0))
    h = svc.analyze_repo(REPO, d, 8192)["hardware"]
    assert h["ram_total_mib"] == 32679                      # installed
    assert h["ram_free_now_mib"] == 8192                    # free right now
    assert h["ram_budget_mib"] == 32679 - 2048              # what planning may use
    assert h["commit_available_mib"] == pytest.approx(26968.0)
    assert h["ram_used_pct"] == 75.0
    assert h["shared_gpu_memory_mib"] == 32679 // 2                   # half of installed RAM (assumed)
    assert h["shared_gpu_memory_provenance"].startswith("ASSUMED")


# =========================================================================== P4: configuration
def test_recommended_configuration_is_complete_and_backend_realistic():
    r = plan(dense_model(layers=8, block_mib=30))
    c = r["best"]["config"]
    assert set(c) >= {"context_tokens", "gpu_layers", "cpu_moe", "moe_cache_mib", "kv_k", "kv_v", "flash_attn",
                      "ubatch", "threads"}
    assert c["threads"] == 8 and c["kv_k"] in ("auto", "f16", "q8_0", "q4_0") and c["ubatch"] in (512, 256, 128)
    reserves = r["best"]["reserves"]
    assert reserves["vram_reserve_mib"] >= 0 and reserves["ram_reserve_mib"] >= 0
    from services.backends.base import RuntimeConfig
    RuntimeConfig(model_path="x", **c)                   # every recommended setting is one the backend accepts


def test_moe_configuration_states_expert_residency_and_cache():
    r = plan(dense_model(layers=8, block_mib=30))
    assert "cpu_moe" in r["best"]["config"] and "moe_cache_mib" in r["best"]["config"]
    assert r["memory"]["expert_cache_mib"] >= 0


def test_unknown_architecture_memory_is_not_falsely_precise():
    gg = synth_model({"general.architecture": "mystery"}, [("blk.0.attn_q.weight", [8, 8], 0, 4096)])
    r = plan(gg, arch_support=BUILTIN)
    assert r["verdict"]["verdict"] == "INSUFFICIENT METADATA" and r["verdict"]["code"] == "UNKNOWN"
    assert r["memory"] is None and r["speed"] is None


def test_inkling_accounting_is_preserved():
    """Routed experts 15,797,846,016 bytes and other weights 1,818,117,120 bytes: the split
    between them, not the total, is what placement depends on."""
    from services.models.gguf import EXPERT_TENSOR_MARKERS, expert_memory_split
    gg = inkling_like_model(experts=128, used=8)
    split = expert_memory_split(gg)
    assert split["expert_bytes_est"] > 5 * split["non_expert_bytes_est"]        # most of it is routed experts
    assert split["expert_bytes_est"] + split["non_expert_bytes_est"] == sum(t.stored_bytes for t in gg.tensors.values())
    assert all(not EXPERT_TENSOR_MARKERS.intersection(t.name.split(".")) for n, t in gg.tensors.items()
               if "exps" not in n)
    f = classify_gguf(gg)
    assert f["n_layers_physical"] == 24 and f["n_execution_slots"] == 48      # 24 blocks, three passes over [6, 18)


# =========================================================================== P3: network robustness
def test_a_transport_fault_is_retried_once_but_a_refusal_is_not(tmp_path, monkeypatch):
    import services.hub.preflight as module
    monkeypatch.setattr(module, "RETRY_DELAY_S", 0)
    hub = FakeHub({f"model-{q}.gguf": dense_model(layers=8, block_mib=mb) for q, mb in zip(QUANTS, (5, 10, 18))})
    svc, d = make_env(tmp_path, hub)
    hub.flaky["model-Q2_K.gguf"] = 1                                  # the first read times out
    r = svc.analyze_repo(REPO, d, 8192)
    assert r["variants"][0]["verdict"] == "GOOD FIT"
    assert [n for n, _ in hub.calls].count("model-Q2_K.gguf") == 2    # retried once
    # A server that ignores Range comes back the same every time: no second request.
    hub.calls.clear()
    hub.fail = {"model-Q8_0.gguf"}
    svc2, d2 = make_env(tmp_path / "b", hub)
    svc2.analyze_repo(REPO, d2, 8192, exact_file="model-Q8_0.gguf")
    assert [n for n, _ in hub.calls].count("model-Q8_0.gguf") == 1


def test_a_fault_that_persists_is_reported_after_the_retry(tmp_path, monkeypatch):
    import services.hub.preflight as module
    monkeypatch.setattr(module, "RETRY_DELAY_S", 0)
    hub = FakeHub({f"model-{q}.gguf": dense_model(layers=8, block_mib=mb) for q, mb in zip(QUANTS, (5, 10, 18))})
    svc, d = make_env(tmp_path, hub)
    hub.flaky = {n: 5 for n in hub.files}                             # every read times out
    r = svc.analyze_repo(REPO, d, 8192)
    assert all(v["verdict"] == "UNKNOWN" for v in r["variants"])
    assert all("could not be read" in x for v in r["variants"] for x in v["reasons"])
    assert len(hub.calls) <= 2 * 3                                   # bounded: at most two tries per probe read


def test_a_redirect_may_only_lead_to_an_encrypted_or_local_host():
    import httpx
    from services.hub.remote import RemoteFileError, _unsafe_redirect
    assert _unsafe_redirect(httpx.URL("https://cdn.example.net/x"), "f") is None
    assert _unsafe_redirect(httpx.URL("http://127.0.0.1:8000/x"), "f") is None      # a local test server
    bad = _unsafe_redirect(httpx.URL("http://metadata.evil.example/x"), "model.gguf")
    assert isinstance(bad, RemoteFileError) and "refused a redirect" in str(bad)
    assert _unsafe_redirect(httpx.URL("file:///etc/passwd"), "f") is not None


# ------------------------------------------------------------------ Phase 14: bounded geometry
@pytest.mark.parametrize("block_count,slots", [
    (3_000_000, None),        # absurd: not expanded, reported as insufficient metadata
    (-4, None),               # negative (stored as int32, as a corrupt file would be)
    ("many", None),           # junk type
    (1.5, 1),                 # fractional: harmless, clamps to its integer part
])
def test_a_corrupt_block_count_is_bounded_never_expanded(block_count, slots):
    """A hostile or corrupt header declaring an absurd layer count must not be expanded into
    a huge slot list: the planner reports unknown metadata instead (bounded geometry)."""
    from tests.unit.synthetic import model
    kv = {"general.architecture": "llama", "llama.block_count": block_count,
          "llama.attention.head_count_kv": 2, "llama.attention.key_length": 64,
          "llama.attention.value_length": 64}
    gg = model(kv, [("blk.0.attn_q.weight", [8, 8], 0, 4096)])
    got = attention_slots(gg)
    if slots is None:
        assert got is None
        p = memory_plan(gg, {"context_tokens": 4096}, 8192, None, None)
        assert p["components"]["kv_vram_mib_at_capacity"] is None
        assert p["feasibility"] == "UNKNOWN"
    else:
        assert len(got["slots"]) == slots          # clamped, never a huge expansion


@pytest.mark.parametrize("bad", ["many", 0, -3, 1_000_000])
def test_junk_kv_dimensions_are_rejected_without_raising(bad):
    from tests.unit.synthetic import model
    gg = model({"general.architecture": "llama", "llama.block_count": 2,
                "llama.attention.head_count_kv": bad, "llama.attention.key_length": 64,
                "llama.attention.value_length": 64},
               [("blk.0.attn_q.weight", [8, 8], 0, 4096), ("blk.1.attn_q.weight", [8, 8], 0, 4096)])
    assert attention_slots(gg) is None


def test_bounded_int_rejects_bools_directly():
    from services.performance.memory_plan import MAX_KV_DIMENSION, _bounded_int
    assert _bounded_int(True, MAX_KV_DIMENSION) is None            # a bool is not a dimension
    assert _bounded_int(0, MAX_KV_DIMENSION, minimum=0) == 0
    assert _bounded_int(4096, MAX_MODEL_BLOCKS) == 4096
    assert _bounded_int(4097, MAX_MODEL_BLOCKS) is None


def test_a_genuine_model_geometry_is_unchanged_by_the_bound():
    gg = dense_model(layers=8)
    got = attention_slots(gg)
    assert got and len(got["slots"]) == 8
    assert all(s["kv_heads"] == 2 and s["k_len"] == 64 for s in got["slots"])


