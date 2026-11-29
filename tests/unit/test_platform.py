"""Unit tests for the platform modules added in this phase: process containment, the
runtime placement parser, the inference monitor, the loopback guard, the backend
registry, downloads, evidence reuse, the predictor's uncertainty, paths, hardware
identity, split GGUF metadata and the search planner. CPU-only; no model loads."""
import asyncio
import copy
import hashlib
import json
import os
import ssl
import sys
import time
import zipfile
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))
sys.path.insert(0, os.path.dirname(__file__))

from services import paths
from services.backends import procctl, registry
from services.backends.base import ExternalServerAdapter, RuntimeConfig, loopback_client, validate_common, verify_extra_args
from services.backends.placement import parse_llamacpp_log, parse_ninfer_log
from services.control.db import DB
from services.control.inference import InferenceMonitor
from services.control.security import is_cross_site, is_local_host, is_local_origin
from services.hardware.profiler import GpuInfo, HardwareReport, cpu_features, fixed_drives, hardware_fingerprint
from services.hub.downloads import DownloadManager
from services.hub.library import ModelLibrary
from services.models.gguf import architecture_summary, expert_memory_split, read_metadata, read_metadata_shards, shard_group
from services.optimizer.tuner import build_plan, output_identical, trials_equivalent
from services.performance.evidence import bands_close, evidence_reusable
from services.performance.predictor import predict
from services.telemetry.collector import TelemetryCollector
from test_gguf import _make_minimal_gguf
from test_phase8_backends import _make_minimal_ninfer

WIN = sys.platform == "win32"


# ---------------------------------------------------------------- process containment
@pytest.mark.skipif(not WIN, reason="Windows job objects")
def test_job_object_kills_owned_children_when_released_and_never_claims_others():
    async def scenario():
        child = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
        other = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
        try:
            assert await asyncio.to_thread(procctl.contain, child.pid) is True
            assert procctl.contains(child.pid) is True
            # Only the process NIS assigned is "owned": this process and an unassigned child are not.
            assert procctl.contains(os.getpid()) is False
            assert procctl.contains(other.pid) is False
        finally:
            other.kill()
            await other.wait()
            released = procctl.release()
            await asyncio.wait_for(child.wait(), timeout=10)
        assert released == 1 and child.returncode is not None   # the kernel ended it with the job

    asyncio.run(scenario())


# ---------------------------------------------------------------- placement parser
def test_placement_parser_reads_the_pinned_log_format():
    lines = [
        "0.01.914.000 I load_tensors: offloading output layer to GPU",
        "0.01.914.100 I load_tensors: offloading 14 repeating layers to GPU",
        "0.01.914.200 I load_tensors: offloaded 15/49 layers to GPU",
        "0.01.915.000 I load_tensors:           CUDA0 model buffer size =    469.16 MiB",
        "0.01.915.100 I load_tensors:           CUDA0 model buffer size =     12.50 MiB",
        "0.01.915.200 I load_tensors:             CPU model buffer size =    135.40 MiB",
        "0.01.915.300 I load_tensors:       CUDA_Host model buffer size =     64.00 MiB",
        "0.02.000.000 I llama_kv_cache:        CUDA0 KV buffer size =    112.00 MiB",
        "0.02.100.000 I llama_context:          CUDA0 compute buffer size =    208.00 MiB",
        "0.02.100.500 I llama_context: n_ctx                 = 4096",
        "0.02.100.600 I llama_context: n_ubatch              = 512",
        "0.02.100.700 I llama_context: flash_attn            = enabled",
        "0.03.000.000 I srv  server_run_i: model loaded",
        "0.03.000.100 I srv  server_on_li: listening on http://127.0.0.1:18811",
    ]
    p = parse_llamacpp_log(lines)
    assert (p["offloaded_layers"], p["layer_total"], p["repeating_layers_gpu"]) == (15, 49, 14)
    assert p["output_layer_gpu"] is True and p["fit"] is None            # no fitter ran: placement was explicit
    assert p["weights_device_mib"] == pytest.approx(481.66)
    assert p["weights_host_mib"] == pytest.approx(135.40 + 64.00)        # pinned (CUDA_Host) is still host memory
    assert p["kv_device_mib"] == 112.0 and p["compute_device_mib"] == 208.0
    assert p["device_total_mib"] == pytest.approx(481.66 + 112 + 208)
    assert p["scalars"]["n_ctx"] == 4096 and p["scalars"]["n_ubatch"] == 512
    assert p["scalars"]["flash_attn"] == "enabled"
    assert p["complete"] is True and p["model_loaded"] and p["listening"]
    assert p["provenance"] == "MEASURED(backend-load-log)"


def test_placement_parser_recognizes_an_aborted_fitter_and_incomplete_logs():
    # The exact line from the archived automatic-fit run.
    aborted = parse_llamacpp_log([
        "0.05.867.081 W common_fit_params: failed to fit params to free device memory: "
        "n_gpu_layers already set by user to 14, abort",
        "0.03.000.000 I srv  server_run_i: model loaded"])
    assert aborted["fit"]["aborted"] is True and "already set by user" in aborted["fit"]["reason"]
    # "model loaded" without any buffer report is not a complete placement.
    assert aborted["complete"] is False and aborted["weights_device_mib"] == 0 and aborted["offloaded_layers"] is None
    empty = parse_llamacpp_log([])
    assert empty["complete"] is False and empty["device_total_mib"] == 0
    # A loader failure the server printed is kept as its diagnosis.
    failed = parse_llamacpp_log(["load_tensors:   CUDA0 model buffer size =    100.00 MiB",
                                "0.06.367.000 E load: CUDA error (out of memory) at ggml-cuda.cu:1700"])
    assert failed["errors"] and "out of memory" in failed["errors"][0].lower()
    assert failed["complete"] is False                       # no "model loaded": not a placement


# ---------------------------------------------------------------- inference monitor
def test_inference_monitor_tracks_live_and_finished_requests():
    m = InferenceMonitor()
    rid = m.begin("/v1/chat/completions", True)
    m.chunk(rid)
    time.sleep(0.01)
    m.chunk(rid)
    live = m.snapshot()
    assert live["active_requests"] == 1 and live["live"][0]["pieces"] == 2 and live["live"][0]["decode_tps"]
    m.end(rid, {"prompt_tokens": 9, "completion_tokens": 2}, {"prompt_ms": 5.0, "prompt_n": 9, "cache_n": 0})
    last = m.snapshot()["last_request"]
    assert last["pieces"] == 2 and last["backend"]["prompt_ms"] == 5.0 and last["output_tokens"] == 2
    assert last["provenance"]["backend"].startswith("MEASURED")
    # No backend-exported expert-cache statistics exist: the field stays explicitly unavailable.
    assert m.snapshot()["expert_cache_hit_rate"] is None
    assert m.snapshot()["expert_cache_hit_rate_provenance"].startswith("UNAVAILABLE")
    # Without backend timings the backend view is unavailable, never zero.
    second = m.begin("/v1/chat/completions", True)
    m.chunk(second)
    row = m.end(second)
    assert row["backend"] is None and row["provenance"]["backend"] is None and row["decode_tps"] is None
    failed = m.begin("/v1/chat/completions", True)
    m.end(failed, ok=False, error="boom")
    assert m.snapshot()["totals"]["failed"] == 1 and m.snapshot()["active_requests"] == 0
    assert m.end(99999) is None


def test_telemetry_window_reports_min_and_marks_missing_sensors():
    telemetry = TelemetryCollector()
    signal = telemetry.signals["gpu_vram_free_mib"]
    for ts, value in ((1, 7000), (2, 6500), (3, 6800)):
        signal.push(ts, value)
    window = telemetry.window(1, 3, names=["gpu_vram_free_mib"])
    assert window[signal.name]["min"] == 6500 and window[signal.name]["peak"] == 7000
    assert list(window) == [signal.name]                        # other signals were not asked for
    snap = telemetry.snapshot()
    assert snap["cpu_per_core_util"]["unit"] == "%" and snap["signals"]["gpu_shared_mem_used_mib"]["value"] is None


# ---------------------------------------------------------------- loopback guard
def test_guard_classifies_hosts_and_origins():
    for host in ("127.0.0.1:7331", "localhost:5173", "[::1]:80", "testserver", "tauri.localhost"):
        assert is_local_host(host), host
    for host in ("evil.example:7331", "192.168.1.5:7331", "127.0.0.1.evil.example", "", None):
        assert not is_local_host(host), host
    for origin in (None, "http://127.0.0.1:5173", "http://localhost:5173", "http://tauri.localhost"):
        assert is_local_origin(origin), origin
    for origin in ("https://evil.example", "http://127.0.0.1.evil.example", "null"):
        assert not is_local_origin(origin), origin
    assert not is_cross_site({"origin": "http://127.0.0.1:7331", "sec-fetch-site": "same-origin"})
    assert not is_cross_site({})                                   # curl / desktop shell: no browser headers
    assert is_cross_site({"origin": "https://evil.example"})
    assert is_cross_site({"sec-fetch-site": "cross-site"})         # even when no Origin header is sent


# ---------------------------------------------------------------- runtime settings and clients
def test_runtime_config_validation_is_strict():
    def problems(**kw):
        return validate_common(RuntimeConfig(model_path="m", **kw))

    assert problems() == []
    assert problems(gpu_layers=None) == [] and problems(gpu_layers="max") == [] and problems(gpu_layers=14.0) == []
    for bad in (-1, 7.5, "maxx", True):
        assert any("gpu_layers" in p for p in problems(gpu_layers=bad)), bad
    assert any("context_tokens" in p for p in problems(context_tokens=0))
    assert any("parallel_slots" in p for p in problems(parallel_slots=0))
    assert any("flash_attn" in p for p in problems(flash_attn="maybe"))
    assert any("fraction" in p for p in problems(moe_cache_cpu_share=1.5))
    assert problems(expert_dma_share=1.0) == []
    assert any("ubatch cannot exceed" in p for p in problems(batch=256, ubatch=512))
    assert verify_extra_args(["--no-webui", "-fa", "on"], {"--no-webui": "", "-fa": ""}) == []
    assert verify_extra_args(["--definitely-not-a-flag", "x"], {"--no-webui": ""})
    assert verify_extra_args(["--api-key=my-key"], {"--api-key": ""}) == []


def test_loopback_clients_skip_tls_setup_but_attached_servers_keep_verification():
    t0 = time.perf_counter()
    client = loopback_client()
    elapsed = time.perf_counter() - t0
    pool = client._transport._pool
    assert pool._ssl_context.verify_mode == ssl.CERT_NONE          # plain loopback HTTP: nothing to verify
    # Building a verified context costs ~250 ms on some machines; that must never be paid per request.
    assert elapsed < 0.2, f"loopback client construction took {elapsed:.3f}s"
    external = ExternalServerAdapter("https://example.invalid")
    assert external._client._transport._pool._ssl_context.verify_mode == ssl.CERT_REQUIRED
    with pytest.raises(ValueError):
        ExternalServerAdapter("ftp://example.invalid")


# ---------------------------------------------------------------- registry
def test_llama_variant_follows_the_installed_driver():
    def gpu(name, cuda, major=8, minor=6):
        return {"name": name, "cuda_driver_version": cuda, "driver_version": "x",
                "cuda_compute_major": major, "cuda_compute_minor": minor}

    assert registry.recommend_llama_variant([gpu("NVIDIA GeForce RTX 3070", "13.5")])["variant"] == "cuda-13.5"
    assert registry.recommend_llama_variant([gpu("NVIDIA GeForce RTX 3070", "12.6")])["variant"] == "cuda-12.4"
    older = registry.recommend_llama_variant([gpu("NVIDIA GeForce GTX 1060", "11.4")])
    assert older["variant"] == "vulkan" and "older" in older["reason"]
    none = registry.recommend_llama_variant([{"name": "AMD Radeon RX 7900 XTX"}])
    assert none["variant"] == "cpu" and "vulkan" in none["alternatives"]
    assert registry.recommend_llama_variant([])["variant"] == "cpu"
    old_cc = registry.recommend_llama_variant([gpu("NVIDIA Tesla P40", "13.5", 6, 1)])
    assert old_cc["arch_unverified"] is True and old_cc["note"]
    assert registry.parse_cuda_driver(None) is None and registry.parse_cuda_driver("13.5") == (13, 5)


def test_pinned_llama_assets_carry_full_sha256_digests():
    for name, spec in registry.LLAMA_VARIANTS.items():
        assert spec["assets"], name
        for asset, digest, size in spec["assets"]:
            assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), asset
            assert size > 1_000_000
            assert asset.startswith(("llama-b12631-bin-win-", "cudart-llama-bin-win-"))
    # The two archives this checkout was built from must match the digests already on record.
    recorded = Path(__file__).resolve().parents[2] / "backend_store" / "llama.cpp" / "b12631" / "SHA256SUMS"
    if recorded.is_file():
        text = recorded.read_text()
        for asset, digest, _ in registry.LLAMA_VARIANTS["cuda-13.5"]["assets"]:
            assert digest in text and asset in text


@pytest.mark.asyncio
async def test_release_digest_falls_back_to_the_api_and_never_fetches_unverified_parts(tmp_path, monkeypatch):
    installer = registry.ReleaseInstaller()

    def release(digests):
        async def _release(repo):
            return {"tag": "t", "assets": [{"name": n, "browser_download_url": n, "digest": d} for n, d in digests]}
        return _release

    async def download(url, dest, **kw):
        dest.write_bytes(b"x")

    monkeypatch.setattr(registry, "STORE", tmp_path)
    monkeypatch.setattr(installer, "download_verified", download)
    monkeypatch.setattr(installer, "github_release", release([("w.7z.001", "sha256:" + "a" * 64), ("w.7z.002", None)]))
    with pytest.raises(RuntimeError, match="w.7z.002"):
        await installer.download_release("repo", "engine", "w")
    assert not list(tmp_path.rglob("*.7z.*"))                      # nothing fetched before every part verifies
    monkeypatch.setattr(installer, "github_release",
                        release([("w.7z.001", "sha256:" + "a" * 64), ("w.7z.002", "b" * 64)]))
    out = await installer.download_release("repo", "engine", "w")
    assert out["parts"] == ["w.7z.001", "w.7z.002"] and out["verified"]


def test_archive_extraction_stays_inside_the_destination(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.txt", "x")                           # traversal attempt
        z.writestr("/abs/path.txt", "y")
        z.writestr("pkg/llama-server.exe", "MZ")
    out = tmp_path / "out"
    files = registry.ReleaseInstaller._extract_zip(archive, out)
    names = {f.relative_to(out) for f in files}
    assert Path("pkg/llama-server.exe") in names and Path("escape.txt") in names   # flattened, kept inside
    assert not (tmp_path / "escape.txt").exists() and not Path("D:/abs/path.txt").exists()
    registry.ReleaseInstaller._assert_contained(out, files)          # the sanitized extraction passes
    with pytest.raises(RuntimeError, match="escapes"):
        registry.ReleaseInstaller._assert_contained(out, [archive])  # a file outside the root is refused


@pytest.mark.asyncio
async def test_download_verified_publishes_only_verified_content(tmp_path, monkeypatch):
    factory = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: factory(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, content=b"hello-world"))))
    installer = registry.ReleaseInstaller()
    good = tmp_path / "good.bin"
    await installer.download_verified("http://x/y", good, sha256=hashlib.sha256(b"hello-world").hexdigest(),
                                      expect_size=11)
    assert good.read_bytes() == b"hello-world" and not good.with_suffix(".bin.part").exists()
    bad = tmp_path / "bad.bin"
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        await installer.download_verified("http://x/y", bad, sha256="0" * 64)
    assert not bad.exists() and not bad.with_suffix(".bin.part").exists()   # failed content is removed


def test_registry_states_only_what_is_known_about_maya_and_ninfer():
    maya = registry.BACKEND_CATALOG["maya"]
    assert "no assets" in maya["note"] and maya["default_port"] == 8080
    assert registry.BACKEND_CATALOG["ninfer"]["models"] == ["ninfer"]     # ninfer never executes GGUF directly


# ---------------------------------------------------------------- downloads
def _manager(tmp_path):
    return DownloadManager(DB(tmp_path / "d.sqlite3"), tmp_path)


def _insert_download(manager, dest, size, status="running"):
    manager.db.exec(
        "INSERT INTO downloads(id,repo_id,file_name,revision,dest_path,expected_size,status,bytes_done,kind,sha256_expected) "
        "VALUES('job1','org/repo','model.gguf','main',?,?,?,?, 'gguf',?)",
        (str(dest), size, status, 0, hashlib.sha256(bytes(range(256)) * 64).hexdigest()))


@pytest.mark.asyncio
async def test_interrupted_download_is_restored_and_resumed_from_its_partial_file(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 64                                 # 16 KiB
    manager = _manager(tmp_path)
    dest = tmp_path / "org__repo" / "model.gguf"
    dest.parent.mkdir()
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(payload[:4096])                                 # downloaded before a restart
    manager.db.exec(
        "INSERT INTO downloads(id,repo_id,file_name,revision,dest_path,expected_size,status,bytes_done,kind,sha256_expected) "
        "VALUES('job1','org/repo','model.gguf','main',?,?,'running',4096,'gguf',?)",
        (str(dest), len(payload), hashlib.sha256(payload).hexdigest()))
    manager.restore()
    job = manager.jobs["job1"]
    assert job.status == "paused" and job.bytes_done == 4096         # listed again, and resumable
    served = []

    def respond(request):
        served.append(request.headers.get("range"))
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(payload))})
        start = int(request.headers["range"].split("=")[1].split("-")[0])
        return httpx.Response(206, content=payload[start:])

    factory = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: factory(transport=httpx.MockTransport(respond)))
    manager.start(job)
    await job._task
    assert job.status == "done", job.error
    assert served == [None, "bytes=4096-"]                            # probed, then resumed: never restarted from zero
    assert dest.read_bytes() == payload and not part.exists()
    assert job.actual_sha256 == hashlib.sha256(payload).hexdigest()
    assert job.snapshot()["bytes_per_second"] is None                 # idle: no speed rather than a fake 0


@pytest.mark.asyncio
async def test_download_resume_rejects_a_corrupted_partial_file(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 16
    manager = _manager(tmp_path)
    dest = tmp_path / "org__repo" / "model.gguf"
    dest.parent.mkdir()
    part = dest.with_suffix(".gguf.part")
    part.write_bytes(b"corrupt!" + payload[9:])                        # same length, wrong bytes
    _insert_download(manager, dest, len(payload))
    manager.restore()

    def respond(request):
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(payload))})
        start = int(request.headers["range"].split("=")[1].split("-")[0])
        return httpx.Response(206, content=payload[start:])            # the rest arrives intact

    factory = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: factory(transport=httpx.MockTransport(respond)))
    manager.start(manager.jobs["job1"])
    await asyncio.wait_for(manager.jobs["job1"]._task, timeout=30)
    job = manager.jobs["job1"]
    assert job.status == "error" and "sha256 mismatch" in job.error
    assert not dest.exists()                                           # never published under the real name


@pytest.mark.asyncio
async def test_download_that_receives_no_data_fails_instead_of_spinning(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    dest = tmp_path / "org__repo" / "model.gguf"
    dest.parent.mkdir()
    dest.with_suffix(".gguf.part").write_bytes(b"x" * 10)
    _insert_download(manager, dest, 1000)
    manager.restore()
    calls = []
    # Speed the retry back-off up: the bound is what matters here, not the waiting.
    monkeypatch.setattr("services.hub.downloads.MAX_STALLED_ATTEMPTS", 3)

    def respond(request):
        calls.append(request.method)
        return httpx.Response(200, headers={"content-length": "1000"}) if request.method == "HEAD" \
            else httpx.Response(206, content=b"")                     # range honoured, zero bytes sent

    factory = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: factory(transport=httpx.MockTransport(respond)))
    real_sleep = asyncio.sleep

    async def quick_sleep(delay, *a, **k):
        await real_sleep(0)

    monkeypatch.setattr("services.hub.downloads.asyncio.sleep", quick_sleep)
    manager.start(manager.jobs["job1"])
    await asyncio.wait_for(manager.jobs["job1"]._task, timeout=30)
    job = manager.jobs["job1"]
    assert job.status == "error" and "stalled" in job.error
    assert calls.count("GET") == 4                                    # bounded: 3 retries, then a clear error
    assert not dest.exists()


def test_download_restore_drops_rows_with_nothing_to_resume(tmp_path):
    manager = _manager(tmp_path)
    _insert_download(manager, tmp_path / "gone" / "model.gguf", 100)
    manager.restore()
    status = manager.db.query("SELECT status, error FROM downloads")[0]
    assert status["status"] == "canceled" and "no partial file" in status["error"]
    assert manager.jobs == {}


def test_disk_usage_is_cached_and_counts_every_model_format(tmp_path):
    manager = _manager(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "a.gguf").write_bytes(b"x" * 10)
    (tmp_path / "models" / "b.ninfer").write_bytes(b"x" * 20)
    first = manager.disk_usage()
    (tmp_path / "models" / "c.gguf").write_bytes(b"x" * 5)
    assert manager.disk_usage() == first                              # polled every second: served from cache
    manager._disk_cache = None
    assert manager.disk_usage()["model_file_count"] == 3 and manager.disk_usage()["model_bytes"] == 35


# ---------------------------------------------------------------- evidence reuse
def test_evidence_reuse_depends_on_age_and_free_memory():
    now = time.time()
    saved = {"ts": now - 600, "band": [16, 28]}
    ok, why = evidence_reusable(saved, [16, 28], ttl_hours=24, now=now)
    assert ok and "reused" in why
    assert evidence_reusable(saved, [17, 29], 24, now)[0]            # a browser tab's worth of RAM is tolerated
    assert not evidence_reusable(saved, [10, 28], 24, now)[0]        # 6 GiB less free RAM: other conditions
    assert not evidence_reusable(saved, [16, 24], 24, now)[0]        # about a GiB less free VRAM
    stale = evidence_reusable(saved, [16, 28], 0.1, now)                # 10 minutes old, 6-minute limit
    assert not stale[0] and "old" in stale[1]
    assert evidence_reusable(None, [16, 28], 24)[0] is False
    assert evidence_reusable({"ts": now}, [16, 28], 24)[0] is False  # no recorded conditions: not reusable
    assert not bands_close([16], [16, 28])                            # a GPU appeared or disappeared


# ---------------------------------------------------------------- predictor
def test_predictor_reports_ranges_from_recorded_spread_and_withholds_out_of_domain():
    rows = [{"prompt_tokens": 100, "decode_tps": 10, "prefill_tps": 100, "ttft_ms": 50, "p10_decode": 9, "p90_decode": 11},
            {"prompt_tokens": 300, "decode_tps": 8, "prefill_tps": 90, "ttft_ms": 70, "p10_decode": 7.5, "p90_decode": 8.4}]
    p = predict("prompt_tokens", 200, rows)
    assert p["decode_tps"]["value"] == pytest.approx(9) and p["decode_tps"]["provenance"] == "interpolated"
    assert p["decode_tps"]["range"] == [pytest.approx(8.25), pytest.approx(9.7)]
    assert "range" not in p["ttft_ms"]                                # no recorded spread for TTFT: none is invented
    far = predict("prompt_tokens", 10_000, rows)
    assert far["decode_tps"]["value"] is None and "out-of-domain" in far["decode_tps"]["provenance"]
    assert predict("prompt_tokens", 450, rows)["decode_tps"]["low_confidence"] is True
    one = predict("prompt_tokens", 100, [{"prompt_tokens": 100, "decode_tps": None, "prefill_tps": 500}])
    assert one["prefill_tps"]["value"] == 500 and one["decode_tps"]["value"] is None
    assert predict("prompt_tokens", 100, []) is None
    # The engine counts the prompt itself: one measured point must still answer a request that is
    # a few tokens away from it (1024 asked, 1013 measured), and must not answer one far away.
    single = [{"prompt_tokens": 1013, "decode_tps": 12.0, "prefill_tps": 900, "ttft_ms": 1100}]
    near = predict("prompt_tokens", 1024, single)
    assert near["decode_tps"]["value"] == 12.0 and near["decode_tps"]["provenance"] == "measured"
    assert near["ttft_ms"]["value"] == 1100 and near["decode_tps"]["domain"] == [1013.0, 1013.0]
    for asked in (512, 900, 1500):
        away = predict("prompt_tokens", asked, single)["decode_tps"]
        assert away["value"] is None and "out-of-domain" in away["provenance"], asked


# ---------------------------------------------------------------- paths and hardware identity
def test_paths_resolve_from_environment_first_and_never_write_into_a_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("NIS_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("NIS_BACKEND_STORE", str(tmp_path / "store"))
    assert paths.data_dir() == tmp_path / "d" and paths.backend_store_dir() == tmp_path / "store"
    monkeypatch.delenv("NIS_DATA_DIR")
    monkeypatch.delenv("NIS_BACKEND_STORE")
    monkeypatch.delenv("NIS_LOG_DIR", raising=False)
    monkeypatch.delenv("NIS_MODELS_DIR", raising=False)
    monkeypatch.setattr(paths, "is_frozen", lambda: False)
    assert paths.bundle_root().name == "NIS" and paths.data_dir() == paths.bundle_root() / "data"
    assert paths.bundle_root() / "services" / "paths.py" is not None and (paths.bundle_root() / "services" / "paths.py").is_file()
    monkeypatch.setattr(paths, "is_frozen", lambda: True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert paths.data_dir() == tmp_path / "local" / "NIS" / "data"
    assert paths.log_dir() == paths.data_dir() / "logs"
    assert paths.backend_store_dir() == tmp_path / "local" / "NIS" / "backend_store"
    assert paths.models_dir() == paths.data_dir() / "models"


def test_hardware_fingerprint_ignores_volatile_readings():
    base = HardwareReport(os_name="Windows 11", os_build="26300", cpu_model="CPU", cpu_physical_cores=8,
                          cpu_logical_cores=16, ram_total_mib=32679,
                          gpus=[GpuInfo(0, "GPU", vram_total_mib=8192, driver_version="1", pcie_gen=3, pcie_link_width=16)])
    volatile = copy.deepcopy(base)
    volatile.ram_available_mib = 1
    volatile.storage = [{"free_gib": 0}]
    volatile.gpus[0].vram_free_mib = 3
    volatile.gpus[0].pcie_link_width_current = 1
    volatile.gpus[0].pcie_link_gen_current = 1
    volatile.gpus[0].power_limit_w = 1
    assert hardware_fingerprint(base) == hardware_fingerprint(volatile)      # same machine, other moment
    for field, value in (("driver_version", "2"), ("vram_total_mib", 16000)):
        changed = copy.deepcopy(base)
        setattr(changed.gpus[0], field, value)
        assert hardware_fingerprint(base) != hardware_fingerprint(changed), field
    more_ram = copy.deepcopy(base)
    more_ram.ram_total_mib = 64000
    assert hardware_fingerprint(base) != hardware_fingerprint(more_ram)
    fp = hardware_fingerprint(base)
    assert fp.startswith("hw-") and len(fp) == 19 and fp == hardware_fingerprint(copy.deepcopy(base).__dict__)


@pytest.mark.skipif(not WIN, reason="Windows OS feature API")
def test_real_cpu_features_and_fixed_drives_are_reported():
    features = cpu_features()
    assert {"sse3", "sse4.2"} <= set(features)
    assert "avx512f" not in features or "avx2" in features           # AVX-512 capable CPUs also report AVX2
    drives = fixed_drives()
    assert drives and any(d.upper().startswith("C:") for d in drives)


# ---------------------------------------------------------------- split GGUF and library
def test_split_gguf_metadata_merges_every_shard(tmp_path):
    meta = {"general.architecture": "f", "f.block_count": 2, "f.attention.head_count_kv": 2,
            "f.attention.key_length": 64, "f.attention.value_length": 64}
    first = _make_minimal_gguf(tmp_path / "m-00001-of-00002.gguf", meta,
                               tensors=[("blk.0.attn_q.weight", [4, 4], 0, 128)])
    second = _make_minimal_gguf(tmp_path / "m-00002-of-00002.gguf", {},
                                tensors=[("blk.1.ffn_down_exps.weight", [4, 4, 2], 0, 256)])
    assert set(read_metadata(first).tensors) == {"blk.0.attn_q.weight"}   # first shard alone under-counts
    merged = read_metadata_shards(first)
    assert set(merged.tensors) == {"blk.0.attn_q.weight", "blk.1.ffn_down_exps.weight"} and len(merged.shards) == 2
    split = expert_memory_split(merged)
    assert split["total_bytes_est"] == 384 and split["expert_bytes_est"] == 256
    assert architecture_summary(merged.kv)["vocab_size"] is None        # never guessed
    assert shard_group(second)[0].name == "m-00001-of-00002.gguf"        # any shard resolves the whole group
    assert shard_group(tmp_path / "plain.gguf") == [tmp_path / "plain.gguf"]


def test_library_reports_whole_artifact_size_and_ninfer_metadata(tmp_path):
    db = DB(tmp_path / "l.sqlite3")
    lib = ModelLibrary(db)
    folder = tmp_path / "lib"
    folder.mkdir()
    meta = {"general.architecture": "f", "f.block_count": 2}
    a = _make_minimal_gguf(folder / "m-00001-of-00002.gguf", meta, tensors=[("blk.0.attn_q.weight", [4, 4], 0, 128)])
    b = _make_minimal_gguf(folder / "m-00002-of-00002.gguf", {}, tensors=[("blk.1.attn_q.weight", [4, 4], 0, 256)])
    native = _make_minimal_ninfer(folder / "x.ninfer")
    f = lib.add_folder(str(folder))
    assert lib.scan_folder(f["id"])["status"] == "done"
    gguf = db.query("SELECT * FROM model_artifacts WHERE artifact_kind='gguf'")[0]
    assert gguf["size_bytes"] == a.stat().st_size + b.stat().st_size   # not just the first shard
    assert json.loads(gguf["notes"])["shard_count"] == 2 and gguf["scan_status"] == "ok"
    art = db.query("SELECT * FROM model_artifacts WHERE artifact_kind='ninfer'")[0]
    assert (art["arch"], art["is_moe"], art["quant"]) == ("fixture2", 1, "IQ4_XS")
    assert art["size_bytes"] == native.stat().st_size and art["scan_status"] == "ok"


def test_removing_a_folder_may_forget_discovered_entries_but_never_files_or_downloads(tmp_path):
    db = DB(tmp_path / "l.sqlite3")
    lib = ModelLibrary(db)
    folder = tmp_path / "lib"
    folder.mkdir()
    model = _make_minimal_gguf(folder / "keep.gguf", {"general.architecture": "f", "f.block_count": 1})
    f = lib.add_folder(str(folder))
    lib.scan_folder(f["id"])
    db.exec("INSERT INTO model_artifacts(id,file_name,local_path,added_at,source,folder_id) VALUES('dl','d.gguf','x','t','download',?)",
            (f["id"],))
    out = lib.remove_folder(f["id"], forget=True)
    assert model.exists() and out["forgotten"] == 1
    remaining = db.query("SELECT id, source, folder_id FROM model_artifacts")
    assert [(r["id"], r["source"]) for r in remaining] == [("dl", "download")] and remaining[0]["folder_id"] is None


# ---------------------------------------------------------------- search planner
def test_moe_plan_never_mixes_automatic_fit_with_expert_overrides():
    dims = {"cpu_moe", "moe_cache_mib", "moe_cache_cpu_share", "load_mode"}
    groups = build_plan("llama.cpp", True, dims, vram_total_mib=8192)["groups"]
    automatic = groups[0]["configs"]
    assert len(automatic) == 1 and automatic[0]["gpu_layers"] is None and "cpu_moe" not in automatic[0]
    host = groups[1]["configs"]
    assert host and all(c["gpu_layers"] is not None and c["cpu_moe"] for c in host)
    # Later refinement groups vary one knob at a time around an explicit placement (the optional
    # last group is a complete CPU-only configuration, not a refinement).
    for group in groups[2:]:
        if group["stage"] == "fallback":
            continue
        assert all("gpu_layers" not in c for c in group["configs"]), group["name"]
    dense = build_plan("llama.cpp", False, dims)["groups"]
    assert all("cpu_moe" not in c for g in dense for c in g["configs"])
    assert build_plan("llama.cpp", True, dims, vram_total_mib=None)["groups"][0]["configs"][0]["gpu_layers"] == 0
    ninfer = build_plan("ninfer", True, {"cpu_moe", "expert_dma_share"})["groups"]
    assert ninfer[0]["configs"] == [{"cpu_moe": False}, {"cpu_moe": True}]
    assert {"cpu_moe": True, "expert_dma_share": 0.0} in ninfer[1]["configs"]
    assert "moe_cache_cpu_share" not in json.dumps(ninfer)               # llama.cpp's CPU share is never sent to ninfer
    # With the budget knobs available, the pair that served on the reference machine is searched.
    full = build_plan("ninfer", True, {"cpu_moe", "expert_dma_share", "expert_host_mib", "host_kv_mib",
                                       "moe_cache_mib"})["groups"]
    assert {"cpu_moe": True, "expert_host_mib": 6144, "host_kv_mib": 1024} in full[1]["configs"]
    assert full[1]["stage"] == "budgets"
    assert all(c.get("expert_host_mib") == 6144 and c.get("host_kv_mib") == 1024 for c in full[1]["configs"])
    server = build_plan("llama.cpp", False, set(), objective="server", concurrency=4)["groups"]
    assert all(c["parallel_slots"] == 4 for g in server for c in g["configs"])


def test_trials_are_matched_on_work_not_on_generated_text():
    a = {"prompt_sha256": "p", "prompt_tokens": 10, "output_tokens": 5, "cache_n": 0, "output_sha256": "x"}
    b = {**a, "output_sha256": "different-but-valid"}
    assert trials_equivalent(a, b)                                      # same prompt, same amount of work
    assert not trials_equivalent(a, {**b, "output_tokens": 4})
    assert not trials_equivalent(a, {**b, "cache_n": 3})                # different prompt-cache reuse
    assert not trials_equivalent(a, {**b, "prompt_sha256": None})
    assert output_identical({"trials": [a]}, {"trials": [b]}) is False
    assert output_identical({"trials": [a]}, {"trials": [{**b, "output_sha256": None}]}) is None
    assert output_identical({"trials": [a]}, {"trials": []}) is None


# ---------------------------------------------------------------- per-request backend statistics
LLAMA_TIMING_LINES = [  # verbatim from reports/llama-inkling-baseline-repro.log (build b12631)
    "0.04.736.688 I slot print_timing: id  0 | task 0 | prompt eval time =   86466.73 ms /   323 tokens (  267.70 ms per token,     3.74 tokens per second)",
    "0.04.736.695 I slot print_timing: id  0 | task 0 |        eval time =   23478.47 ms /    48 tokens (  499.54 ms per token,     2.00 tokens per second)",
    "0.04.736.697 I slot print_timing: id  0 | task 0 |       total time =  109945.20 ms /   371 tokens",
    "0.04.58.693 I slot print_timing: id  1 | task 50 | prompt eval time =   22358.50 ms /   336 tokens (   66.54 ms per token,    15.03 tokens per second)",
    "0.04.58.693 I slot print_timing: id  1 | task 50 |        eval time =   19830.13 ms /    48 tokens (  421.92 ms per token,     2.37 tokens per second)",
    "0.04.58.693 I slot print_timing: id  1 | task 50 |       total time =  42188.63 ms /   384 tokens",
]
NINFER_REQUEST_LINE = (  # verbatim from an archived ninfer startup log
    "INFO  req#4 done | openai-completions | output limit | prompt 320 | output 48 | cache 0 (0.0%) | "
    "TTFT 6.0s | total 22.7s | prefill 53.5 tok/s | decode 2.8 tok/s | dspark accepted 29/37 (78.4%)")
NINFER_THROUGHPUT_LINES = [
    "INFO  throughput | 5.0s | running 1 (prefill 1) | host 0.0% (0 us)",
    "INFO  throughput | 5.0s | prefill 64.6 tok/s (323 tok) | decode 0.8 tok/s (4 tok) | running 1 (decode-ready 1) | batch 1.00 | host 0.0% (0 us)",
    "INFO  throughput | 5.0s | decode 3.2 tok/s (16 tok) | running 1 (decode-ready 1) | batch 1.00 | host 12.5% (62000 us)",
]


def test_request_stats_match_the_archived_measurements():
    from services.backends.placement import live_throughput, request_stats
    # The most recent completed llama.cpp request, in the backend's own numbers.
    last = request_stats(LLAMA_TIMING_LINES, "llama.cpp")
    assert (last["prompt_n"], last["predicted_n"]) == (336, 48)
    assert last["predicted_per_second"] == pytest.approx(2.37, abs=0.01)      # the archived 2.37 tok/s
    assert last["prompt_per_second"] == pytest.approx(15.03, abs=0.01)
    assert last["total_ms"] == pytest.approx(42188.63) and 22000 < last["ttft_ms"] < 23000
    # A prompt line without its generation line is an unfinished request: nothing is reported.
    assert request_stats(LLAMA_TIMING_LINES[:1], "llama.cpp") is None
    assert request_stats([], "llama.cpp") is None and request_stats(LLAMA_TIMING_LINES, "ninfer") is None

    stats = request_stats([NINFER_REQUEST_LINE], "ninfer")
    assert (stats["prompt_tokens"], stats["predicted_n"], stats["cache_n"]) == (320, 48, 0)
    assert (stats["prompt_per_second"], stats["predicted_per_second"]) == (53.5, 2.8)
    assert stats["ttft_ms"] == 6000.0 and stats["total_ms"] == pytest.approx(22700.0)
    assert stats["draft"] == {"method": "dspark", "accepted": 29, "proposed": 37, "acceptance_pct": 78.4}
    assert stats["request"] == 4 and "drafted-and-verified" in stats["provenance"]
    live = live_throughput(NINFER_THROUGHPUT_LINES)
    assert (live["decode_tps"], live["prefill_tps"], live["running"], live["host_share_pct"]) == (3.2, None, 1, 12.5)
    assert live_throughput([]) is None


def test_inference_monitor_annotates_only_the_matching_record():
    m = InferenceMonitor()
    first, second = m.begin("/v1/chat/completions", True), m.begin("/v1/chat/completions", True)
    m.chunk(first)
    m.end(first)
    m.chunk(second)
    m.end(second)
    stats = {"request": 7, "prompt_n": 100, "predicted_n": 20, "prompt_per_second": 50.0,
             "predicted_per_second": 4.0, "ttft_ms": 2100.0,
             "draft": {"method": "dspark", "acceptance_pct": 80.0}, "provenance": "MEASURED(backend log)"}
    row = m.annotate(second, stats)
    assert row["backend"]["decode_tps"] == 4.0 and row["backend"]["prefill_tps"] == 50.0
    assert row["output_tokens"] == 20 and set(row["backend"]) >= {"decode_tps", "prefill_tps", "ttft_ms"}
    assert row["draft"]["acceptance_pct"] == 80.0 and row["provenance"]["backend"].startswith("MEASURED")
    history = m.snapshot()["history"]
    assert history[0]["backend"] is None and history[1]["backend"] is not None   # the older record is untouched
    assert m.annotate(99999, stats) is None and m.annotate(second, None) is None


# ---------------------------------------------------------------- engine evidence
def test_architecture_evidence_comes_from_the_engine_library_not_a_guessed_list(tmp_path):
    from services.backends import llamacpp
    from services.backends.placement import request_stats
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")
    assert llamacpp.engine_arch_evidence(exe, "llama") is None               # library unreadable: nothing is claimed
    adapter = llamacpp.LlamaCppAdapter(exe, store_dir=tmp_path)
    assert adapter.arch_support("llama")["level"] == "builtin" and "fallback" in adapter.arch_support("llama")["builtin_source"]
    assert adapter.arch_support("zzz_not_an_arch")["level"] == "unlisted"

    (tmp_path / "llama.dll").write_bytes(
        b"junk\x00llama\x00filler\x00some_long_name_qwen35\x00qwen35\x00deepseek41\x00mmproj_clip\x00")
    assert "engine's library" in adapter.arch_support("llama")["builtin_source"]
    # An exact entry, a tail merged into a longer string, a prefix and a longer name, and nothing.
    for arch, expected in {"llama": "builtin", "qwen35": "builtin", "deepseek41": "builtin", "clip": "embedded",
                           "proj": "absent", "qwen": "absent", "name": "absent", "": "absent"}.items():
        assert llamacpp.engine_arch_evidence(exe, arch) == expected, arch
    assert [adapter.arch_support(a)["level"] for a in ("llama", "Qwen35", "clip")] == ["builtin", "builtin", "embedded"]
    assert adapter.arch_supported("clip") and not adapter.arch_supported("zzz_not_an_arch")
    assert adapter.arch_support("zzz_not_an_arch")["builtin_source"] == "not found in the installed engine's library"
    verdict = asyncio.run(adapter.inspect_model(
        _make_minimal_gguf(tmp_path / "mmproj-F16.gguf", {"general.architecture": "clip"}, tensors=[("v.patch_embd.weight", [4, 4], 0, 64)])))
    assert verdict.supported is False and "vision projector" in verdict.reason


@pytest.mark.skipif(not (paths.bundle_root() / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe").is_file(),
                    reason="pinned llama.cpp build not present")
def test_installed_engine_is_asked_which_architectures_it_contains():
    from services.backends import llamacpp
    from services.backends.placement import request_stats
    exe = paths.bundle_root() / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe"
    # Names read from the engine's own library on this machine; a newer build may legitimately add more.
    for arch in ("llama", "qwen3", "qwen3moe", "qwen35", "lfm3", "inkling2_loop", "smallthinker", "gemma4"):
        assert llamacpp.engine_arch_evidence(exe, arch) == "builtin", arch
    assert llamacpp.engine_arch_evidence(exe, "clip") == "embedded"
    for arch in ("zzz_not_an_arch", "small thinker", "granite-4.0"):
        assert llamacpp.engine_arch_evidence(exe, arch) == "absent", arch


def test_library_keeps_vision_projectors_apart_from_models(tmp_path):
    from services.models.gguf import artifact_role
    db = DB(tmp_path / "l.sqlite3")
    lib = ModelLibrary(db)
    folder = tmp_path / "lib"
    folder.mkdir()
    _make_minimal_gguf(folder / "mmproj-model-F16.gguf", {"general.architecture": "clip"}, tensors=[("v.patch_embd.weight", [4, 4], 0, 64)])
    (folder / "mmproj-unreadable.gguf").write_bytes(b"not a gguf")
    (folder / "broken.gguf").write_bytes(b"not a gguf either")
    _make_minimal_gguf(folder / "model-Q8_0.gguf", {"general.architecture": "f", "f.block_count": 2},
                       tensors=[("blk.0.attn_q.weight", [4, 4], 0, 128)])
    f = lib.add_folder(str(folder))
    result = lib.scan_folder(f["id"])
    assert result["status"] == "done" and result["errors"] == []
    rows = {r["file_name"]: r for r in db.query("SELECT file_name, artifact_kind, scan_status, notes FROM model_artifacts")}
    assert rows["mmproj-model-F16.gguf"]["artifact_kind"] == "mmproj" and rows["mmproj-model-F16.gguf"]["scan_status"] == "ok"
    assert "vision projector" in rows["mmproj-model-F16.gguf"]["notes"]
    assert rows["model-Q8_0.gguf"]["artifact_kind"] == "gguf"                          # a model beside it is untouched
    assert rows["mmproj-unreadable.gguf"]["artifact_kind"] == "mmproj"                 # by name only, and said so
    assert rows["mmproj-unreadable.gguf"]["scan_status"] == "metadata-error"
    assert rows["broken.gguf"]["artifact_kind"] == "gguf" and rows["broken.gguf"]["scan_status"] == "metadata-error"
    assert artifact_role("clip", "anything.gguf") == "mmproj" and artifact_role("Clip", "x.gguf") == "mmproj"
    assert artifact_role(None, "MMProj-x.gguf") == "mmproj"
    assert artifact_role("llama", "model.gguf") == "model" and artifact_role("llama", "not-mmproj-ish.gguf") == "model"


# Verbatim load report of the real engine (build b12631) for Qwen3-0.6B Q8_0, 2048 context.
# These lines are only printed at verbosity 4; the adapter must ask for that level.
REAL_LOAD_REPORT = [
    "0.01.298.044 I print_info: n_layer               = 28",
    "0.01.408.107 I load_tensors: offloaded 29/29 layers to GPU",
    "0.01.408.133 I load_tensors:   CPU_Mapped model buffer size =   157.65 MiB",
    "0.01.408.155 I load_tensors:        CUDA0 model buffer size =   604.15 MiB",
    "0.01.939.693 I llama_context: n_ctx                 = 2048",
    "0.01.949.570 I llama_kv_cache:      CUDA0 KV buffer size =   224.00 MiB",
    "0.01.970.125 I sched_reserve:      CUDA0 compute buffer size =   28.01 MiB",
    "0.01.970.153 I sched_reserve:  CUDA_Host compute buffer size =   10.02 MiB",
    "0.02.460.760 I slot print_timing: id  0 | task 0 | prompt eval time =     204.33 ms /    24 tokens (    8.51 ms per token,   117.46 tokens per second)",
    "0.02.460.767 I slot print_timing: id  0 | task 0 |        eval time =      71.23 ms /    12 tokens (    6.48 ms per token,   154.42 tokens per second)",
    "0.02.460.769 I slot print_timing: id  0 | task 0 |       total time =     275.56 ms /    36 tokens",
    "0.01.645.202 I srv  server_run_i: model loaded",
    "0.01.645.213 I srv  server_on_li: listening on http://127.0.0.1:52501",
]


def test_real_engine_load_report_is_read_and_requested(tmp_path):
    from services.backends import llamacpp
    from services.backends.placement import request_stats
    p = parse_llamacpp_log(REAL_LOAD_REPORT)
    assert p["complete"] and p["offloaded_layers"] == 29 and p["layer_total"] == 29
    assert p["weights_device_mib"] == 604.15 and p["weights_host_mib"] == 157.65     # CPU_Mapped is host memory
    assert p["kv_device_mib"] == 224.0                                              # 114,688 bytes per token
    assert p["compute_device_mib"] == 28.01 and p["compute_host_mib"] == 10.02
    assert p["scalars"]["n_ctx"] == 2048 and not p["errors"]
    stats = request_stats(REAL_LOAD_REPORT, "llama.cpp")
    assert stats["predicted_per_second"] == pytest.approx(154.43, abs=0.01)
    assert stats["prompt_per_second"] == pytest.approx(117.46, abs=0.01)
    # The report exists only at verbosity 4: asked for by default, never twice.
    from services.backends.base import RuntimeConfig
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")
    adapter = llamacpp.LlamaCppAdapter(exe, store_dir=tmp_path)
    argv = adapter.build_launch_argv(RuntimeConfig(model_path="m.gguf", gpu_layers=None))
    assert argv.count("-lv") == 1 and argv[argv.index("-lv") + 1] == "4"
    own = adapter.build_launch_argv(RuntimeConfig(model_path="m.gguf", gpu_layers=None, extra_args=["--verbosity", "2"]))
    assert "-lv" not in own and own[own.index("--verbosity") + 1] == "2"     # a user's own choice is kept
