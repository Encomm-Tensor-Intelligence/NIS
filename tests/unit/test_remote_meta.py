"""Pre-download metadata retrieval: bounded HTTP range reads against a local fake server.

Every test runs on this machine against an in-process HTTP server; nothing touches the
network. The fixtures are synthetic GGUF/safetensors bytes (TEST-ONLY).
"""
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from services.hub import remote
from services.hub.remote import (HttpRangeFile, HubInspector, MetadataBudgetExceeded, RangeNotHonored,
                                 RemoteFileError, compact_gguf, gguf_from_compact, inspect_gguf_file,
                                 is_model_header, looks_like_aux_file, model_family, shard_groups, split_families)
from services.models.gguf import GgufError, parse_header, read_metadata
from tests.unit.synthetic import dense_model, header_bytes
from tests.unit.synthetic import model as synth_model


# --------------------------------------------------------------------------- fake server
class _State:
    mode = "honor"            # honor | ignore | ignore_later | wrong_start | long_body | error
    served = 0                # range requests answered so far
    body = b""
    sent = 0                  # body bytes the server has written
    requests = []             # Range headers received
    lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):          # keep test output clean
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        with _State.lock:
            _State.requests.append(rng)
            first = _State.served == 0
            _State.served += 1
        total = len(_State.body)
        if _State.mode == "ignore_later" and not first:
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self._write(_State.body)
            return
        if _State.mode == "error":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if _State.mode == "ignore" or not rng:
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self._write(_State.body)
            return
        start, end = (int(x) for x in rng.replace("bytes=", "").split("-"))
        n = end - start + 1
        self.send_response(206)
        reported = start + 1 if _State.mode == "wrong_start" else start
        self.send_header("Content-Range", f"bytes {reported}-{end}/{total}")
        self.send_header("Content-Length", str(n + 4096 if _State.mode == "long_body" else n))
        self.end_headers()
        self._write(_State.body[start:end + 1])

    def _write(self, data: bytes) -> None:
        try:
            for i in range(0, len(data), 512):
                piece = data[i:i + 512]
                self.wfile.write(piece)
                self.wfile.flush()
                with _State.lock:
                    _State.sent += len(piece)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass          # the client closed the connection: exactly what a refused read does


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):     # a client that hung up is the test's point
        pass


@pytest.fixture()
def server():
    httpd = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/file"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture()
def payload():
    """A synthetic dense GGUF followed by a payload the reader must never fetch."""
    _State.mode, _State.sent, _State.requests, _State.served = "honor", 0, [], 0
    gg = dense_model(layers=2, block_mib=0.002, embd_mib=0.001, out_mib=0.001)
    head = header_bytes({k: v for k, v in gg.kv.items()},
                        [(t.name, t.dims, t.type, t.stored_bytes) for t in gg.tensors.values()])
    _State.body = head + bytes(512 * 1024)          # 512 KiB of "weights" after the header
    return head


def _reader(url, **kw) -> HttpRangeFile:
    return HttpRangeFile(httpx.Client(), url, len(_State.body), kw.pop("budget", 16 << 20), **kw)


# --------------------------------------------------------------------------- range reads
def test_reads_only_the_header_and_stops_before_the_weights(server, payload):
    received = []
    with _reader(server, on_bytes=received.append) as fh:
        gg = parse_header(fh, len(_State.body))
    assert fh.fetched == sum(received)
    assert 0 <= len(payload) - fh.pos < 32        # only the alignment padding after the metadata is unread
    # transport granularity: at most one stream chunk beyond what the parser consumed
    assert len(payload) <= fh.fetched < len(payload) + remote.STREAM_CHUNK
    assert fh.fetched < len(_State.body) // 4            # the payload was never transferred
    assert gg.kv["general.architecture"] == "llama" and len(gg.tensors) == 21
    assert sum(t.stored_bytes for t in gg.tensors.values()) == len(_State.body) - len(payload)


def test_header_matches_a_local_read_of_the_same_file(server, payload, tmp_path):
    """Remote planning data is identical to what the local reader would produce."""
    path = tmp_path / "same.gguf"
    path.write_bytes(_State.body)
    with _reader(server) as fh:
        far = parse_header(fh, len(_State.body))
    near = read_metadata(path)
    assert far.kv == near.kv
    assert {n: (t.dims, t.type, t.offset, t.stored_bytes) for n, t in far.tensors.items()} == \
        {n: (t.dims, t.type, t.offset, t.stored_bytes) for n, t in near.tensors.items()}


def test_server_that_ignores_range_is_refused_before_any_body_is_read(server, payload):
    _State.mode = "ignore"
    with _reader(server) as fh:
        with pytest.raises(RangeNotHonored, match="refusing to read the whole file"):
            parse_header(fh, len(_State.body))
    assert fh.fetched == 0
    assert _State.sent < remote.WINDOW            # the server was cut off, not downloaded from


def test_wrong_content_range_start_is_refused(server, payload):
    _State.mode = "wrong_start"
    with _reader(server) as fh:
        with pytest.raises(RangeNotHonored, match="different byte range"):
            fh.read(4)
    assert fh.fetched == 0


def test_body_longer_than_the_requested_range_is_refused(server, payload):
    _State.mode = "long_body"
    with _reader(server) as fh:
        with pytest.raises(RangeNotHonored, match="more bytes than the requested range"):
            fh.read(4)
    assert fh.fetched == 0


def test_byte_budget_is_a_hard_ceiling(server, payload):
    received = []
    with _reader(server, budget=900, on_bytes=received.append) as fh:
        with pytest.raises(MetadataBudgetExceeded, match="metadata budget"):
            parse_header(fh, len(_State.body))
    assert fh.fetched == sum(received) <= 900 < len(payload)


def test_header_larger_than_one_window_continues_in_the_next(server, payload, monkeypatch):
    monkeypatch.setattr(remote, "WINDOW", 700)
    monkeypatch.setattr(remote, "PARALLEL_AFTER_WINDOWS", 99)       # stay sequential for this test
    monkeypatch.setattr(remote, "STREAM_CHUNK", 64)
    with _reader(server) as fh:
        gg = parse_header(fh, len(_State.body))
    assert fh.requests == (len(payload) + 699) // 700      # exactly enough windows for the header
    assert fh.requests >= 3
    assert len(gg.tensors) == 21 and fh.fetched < len(payload) + 64


def test_budget_spans_windows(server, payload, monkeypatch):
    monkeypatch.setattr(remote, "WINDOW", 700)
    monkeypatch.setattr(remote, "PARALLEL_AFTER_WINDOWS", 99)        # stay sequential for this test
    with _reader(server, budget=1000) as fh:
        with pytest.raises(MetadataBudgetExceeded):
            parse_header(fh, len(_State.body))
    assert fh.fetched <= 1000


def test_http_error_is_reported_not_parsed(server, payload):
    _State.mode = "error"
    with _reader(server, label="model.gguf") as fh:
        with pytest.raises(RemoteFileError, match=r"HTTP 404 for model.gguf"):
            fh.read(4)
    assert fh.fetched == 0


def test_reader_never_reads_past_the_declared_file_size(server, payload):
    small = _reader(server)
    with small:
        small.size = len(payload) + 10
        assert len(small.read(len(payload) + 100)) == len(payload) + 10
        assert small.read(4) == b""


def test_timeouts_are_bounded():
    inspector = HubInspector()
    try:
        t = inspector._client().timeout
        assert t.connect is not None and t.read is not None and t.read <= 30
    finally:
        if inspector._pooled:
            inspector._pooled.close()


# --------------------------------------------------------------------------- other formats
@pytest.fixture()
def local_hub(server, monkeypatch):
    """HubInspector addressing the in-process server instead of huggingface.co."""
    monkeypatch.setattr(HubInspector, "url", staticmethod(lambda repo_id, file_name, revision: server))
    return server


def test_safetensors_header_is_parsed_from_a_bounded_read(local_hub, monkeypatch):
    header = json.dumps({"__metadata": {"format": "pt"}, "model.layers.0.weight": {"dtype": "F16", "shape": [4, 4]}}).encode()
    _State.body = len(header).to_bytes(8, "little") + header + bytes(256 * 1024)
    inspector = HubInspector()
    try:
        got = inspector.safetensors_header("o/m", "m.safetensors", len(_State.body), "main")
    finally:
        if inspector._pooled:
            inspector._pooled.close()
    assert got["model.layers.0.weight"]["shape"] == [4, 4]
    assert inspector.transferred < 8 + len(header) + remote.STREAM_CHUNK


def test_small_text_file_is_read_whole_within_its_budget(local_hub):
    _State.body = b'{"model_type": "qwen3"}'
    inspector = HubInspector()
    try:
        assert inspector.text_file("o/m", "config.json") == _State.body
        with pytest.raises(MetadataBudgetExceeded):
            inspector.text_file("o/m", "config.json", budget=4)
    finally:
        if inspector._pooled:
            inspector._pooled.close()


# --------------------------------------------------------------------------- shards and cache
def _file(name, size):
    return {"name": name, "size": size}


def test_split_model_is_grouped_and_every_shard_is_counted():
    files = [_file("m-00002-of-00003.gguf", 200), _file("m-00001-of-00003.gguf", 100),
             _file("other-Q4_K_M.gguf", 50), _file("mmproj-f16.gguf", 5)]
    groups = shard_groups(files)
    split = next(g for g in groups if g["is_split"])
    assert split["name"] == "m-00001-of-00003.gguf"
    assert [s["name"] for s in split["shards"]] == ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf"]
    assert split["size"] == 300                      # the sum over shards, not the first shard
    assert split["complete"] is False and split["shards_expected"] == 3
    assert [g["name"] for g in groups if not g["is_split"]] == ["mmproj-f16.gguf", "other-Q4_K_M.gguf"]


def test_complete_split_is_marked_complete():
    groups = shard_groups([_file("a-00001-of-00002.gguf", 1), _file("a-00002-of-00002.gguf", 1)])
    assert groups[0]["complete"] is True and groups[0]["size"] == 2


class FakeInspector:
    """Serves synthetic shard headers by file name; counts bytes like the real one."""

    def __init__(self, files: dict, fail: set[str] = frozenset()):
        self.files, self.fail, self.transferred = files, set(fail), 0
        self.calls: list[tuple[str, str]] = []

    def gguf_header(self, repo_id, file_name, size, revision="main", budget=remote.SHARD_HEADER_BUDGET):
        self.calls.append((file_name, revision))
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


def _shard(kv_extra, tensors, name):
    from tests.unit.synthetic import model
    m = model(kv_extra, tensors)
    m.path = __import__("pathlib").Path(name)
    return m


def test_only_the_first_shard_of_a_split_is_read():
    """Every shard repeats the full tokenizer; the manifest already gives the other sizes."""
    kv = {"general.architecture": "llama", "llama.block_count": 2, "split.count": 2}
    first = _shard(kv, [("token_embd.weight", [8, 8], 0, 4096), ("blk.0.attn_q.weight", [8, 8], 0, 4096)],
                   "s-00001-of-00002.gguf")
    second = _shard(kv, [("blk.1.attn_q.weight", [8, 8], 0, 8192)], "s-00002-of-00002.gguf")
    insp = FakeInspector({"s-00001-of-00002.gguf": first, "s-00002-of-00002.gguf": second})
    group = shard_groups([_file("s-00001-of-00002.gguf", 1_000_000), _file("s-00002-of-00002.gguf", 2_000_000)])[0]
    gg = inspect_gguf_file(insp, "o/m", group, "rev")
    assert insp.calls == [("s-00001-of-00002.gguf", "rev")]          # the first shard has tensors: one read
    assert gg.split_other_shard is False
    assert set(gg.tensors) == {"token_embd.weight", "blk.0.attn_q.weight"}
    assert gg.tensors["blk.0.attn_q.weight"].stored_bytes == 1_000_000 - 256 - 4096   # last tensor: to the shard's end
    assert group["size"] == 3_000_000 and group["complete"] is True


def test_incomplete_split_is_seen_in_the_manifest_not_in_the_header():
    group = shard_groups([_file("s-00001-of-00003.gguf", 10)])[0]
    assert group["complete"] is False and group["shards_expected"] == 3


def test_header_cache_round_trip_preserves_the_planner_input():
    from services.performance.memory_plan import memory_plan
    gg = dense_model(layers=3)
    before = memory_plan(gg, {"context_tokens": 2048, "gpu_layers": 4}, 8192, None, None, gpu_layers=4)
    back = gguf_from_compact(compact_gguf(gg))
    assert json.dumps(compact_gguf(gg)) and "tokenizer.ggml.tokens" not in compact_gguf(gg)["kv"]
    after = memory_plan(back, {"context_tokens": 2048, "gpu_layers": 4}, 8192, None, None, gpu_layers=4)
    assert after["components"] == before["components"] and after["kv_geometry"] == before["kv_geometry"]
    assert [str(p) for p in back.shards] == [str(p) for p in gg.shards]
    assert back.shard_count_declared == gg.shard_count_declared


def test_corrupt_header_is_a_clear_error_not_a_crash(server):
    _State.body = b"NOT-GGUF" + bytes(4096)
    with _reader(server) as fh:
        with pytest.raises(GgufError, match="bad magic"):
            parse_header(fh, len(_State.body))


def test_remote_file_error_is_raised_for_missing_size():
    inspector = HubInspector()
    try:
        with pytest.raises(RemoteFileError, match="size is not published"):
            inspector.gguf_header("o/m", "x.gguf", 0)
    finally:
        if inspector._pooled:
            inspector._pooled.close()


# --------------------------------------------------------------------------- large headers
def _big_body(kv_pad: int):
    """A model whose header is padded by a large string field, as a big tokenizer would."""
    gg = dense_model(layers=2, block_mib=0.002, embd_mib=0.001, out_mib=0.001)
    head = header_bytes({**gg.kv, "tokenizer.chat_template": "x" * kv_pad},
                        [(t.name, t.dims, t.type, t.stored_bytes) for t in gg.tensors.values()])
    _State.body = head + bytes(256 * 1024)
    return head


def _small_parallel(monkeypatch):
    monkeypatch.setattr(remote, "WINDOW", 2000)
    monkeypatch.setattr(remote, "PARALLEL_AFTER_WINDOWS", 2)
    monkeypatch.setattr(remote, "PART", 1000)
    monkeypatch.setattr(remote, "PARTS", 4)
    monkeypatch.setattr(remote, "PART_HIGH_WATER", 300)
    monkeypatch.setattr(remote, "STREAM_CHUNK", 64)


def test_large_header_is_fetched_by_parallel_requests_and_stops_with_the_parser(server, monkeypatch):
    _small_parallel(monkeypatch)
    head = _big_body(20_000)
    with _reader(server) as fh:
        gg = parse_header(fh, len(_State.body))
    assert gg.kv["tokenizer.chat_template"] == "x" * 20_000 and len(gg.tensors) == 21
    assert fh._parallel is True and fh.requests > 2 + remote.PARTS // 2      # several requests at once
    # Only what the parser needed, plus at most one high-water buffer per parallel request.
    assert len(head) <= fh.fetched < len(head) + remote.PARTS * (remote.PART_HIGH_WATER + remote.STREAM_CHUNK) + 2000
    assert fh.fetched < len(_State.body) // 2
    settled = fh.fetched
    time.sleep(0.4)
    assert fh.fetched == settled                                        # nothing keeps downloading after close


def test_parallel_read_returns_the_same_bytes_as_one_request(server, monkeypatch):
    _small_parallel(monkeypatch)
    head = _big_body(9_000)
    with _reader(server) as fh:
        data = fh.read(len(head) + 5000)                                # one call spanning many parts
        assert data[:len(head)] == head and len(data) == len(head) + 5000
        assert fh.pos == len(data) and fh.read(10) == _State.body[len(data):len(data) + 10]
        assert fh.read(len(_State.body)) == _State.body[len(data) + 10:]    # through to the end of the file
        assert fh.read(10) == b""                                        # past the end: nothing, no error
    # Like any closed file: a clear error instead of a silent wait or a new request.
    with pytest.raises(ValueError, match="closed"):
        fh.read(10)


def test_parallel_requests_respect_the_byte_budget(server, monkeypatch):
    _small_parallel(monkeypatch)
    head = _big_body(20_000)
    with _reader(server, budget=len(head) - 1500) as fh:
        with pytest.raises(MetadataBudgetExceeded, match="metadata budget"):
            parse_header(fh, len(_State.body))
    assert fh.fetched <= len(head) - 1500


def test_parallel_requests_refuse_a_server_that_stops_honouring_ranges(server, monkeypatch):
    _small_parallel(monkeypatch)
    head = _big_body(20_000)
    _State.mode = "ignore_later"                 # the first window is honoured, later ones are not
    with _reader(server) as fh:
        with pytest.raises(RangeNotHonored, match="refusing to read the whole file"):
            parse_header(fh, len(_State.body))
    assert fh.fetched < 2 * remote.WINDOW + remote.STREAM_CHUNK   # far less than the whole file


def test_parallel_mode_reports_wrong_ranges_too(server, monkeypatch):
    _small_parallel(monkeypatch)
    _big_body(20_000)
    _State.mode = "wrong_start"
    with _reader(server) as fh:
        with pytest.raises(RangeNotHonored):
            fh.read(4)
    assert fh.fetched == 0


# --------------------------------------------------------------------------- what a repository holds
def test_repository_files_are_sorted_into_the_models_they_belong_to():
    """The shape of a real repository: many quantizations, a split BF16, an MTP draft model,
    a vision projector and an imatrix file."""
    names = ["BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
             "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-UD-IQ1_M.gguf",
             "Qwen3.8-27B-UD-Q4_K_M.gguf", "Qwen3.8-27B-UD-Q8_K_XL.gguf", "imatrix_unsloth.gguf",
             "mmproj-BF16.gguf", "mmproj-F16.gguf"]
    fam = split_families([_file(n, 1000) for n in names])
    assert fam["main"] == "qwen3.8-27b"
    assert [g["name"] for g in fam["main_groups"]] == [
        "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-UD-IQ1_M.gguf",
        "Qwen3.8-27B-UD-Q4_K_M.gguf", "Qwen3.8-27B-UD-Q8_K_XL.gguf"]
    assert fam["main_groups"][0]["is_split"] and fam["main_groups"][0]["size"] == 2000
    assert [o["family"] for o in fam["others"]] == ["mtp-qwen3.8-27b"]
    assert sorted(a["name"] for a in fam["aux"]) == ["imatrix_unsloth.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"]
    assert split_families([]) == {"main": None, "main_groups": [], "others": [], "aux": []}


@pytest.mark.parametrize("name,family", [
    ("Qwen3.8-27B-UD-IQ1_M.gguf", "qwen3.8-27b"),
    ("Qwen3.8-27B-Q4_0.gguf", "qwen3.8-27b"),
    ("Qwen3.8-27B-BF16-00001-of-00002.gguf", "qwen3.8-27b"),
    ("Qwen3.5-4B-UD-Q8_K_XL.gguf", "qwen3.5-4b"),
    ("model-00001-of-00002.gguf", "model"),
    ("model-Q4_K_M.gguf", "model"),
    ("llama-3.2-1b-instruct-q4_k_m.gguf", "llama-3.2-1b-instruct"),
    ("Qwen3-0.6B-Q8_0.gguf", "qwen3-0.6b"),                 # "qwen" is not a quantization label
    ("Q4_K_M.gguf", "q4_k_m"),                              # nothing left to strip: the name is kept
])
def test_model_family_removes_only_quantization_and_shard_labels(name, family):
    assert model_family(name) == family


@pytest.mark.parametrize("name,aux", [("imatrix_unsloth.gguf", True), ("Qwen/imatrix.gguf", True),
                                      ("mmproj-F16.gguf", True), ("Qwen3-8B-Q4_K_M.gguf", False),
                                      ("Qwen3-8B-F16.gguf", False)])
def test_auxiliary_files_are_recognised_by_name_for_ordering_only(name, aux):
    assert looks_like_aux_file(name) is aux


@pytest.mark.parametrize("kv,ok,why", [
    ({"general.architecture": "llama"}, True, None),
    ({"general.architecture": "llama", "general.type": "model"}, True, None),
    ({"general.type": "imatrix"}, False, "'imatrix' file"),
    ({"general.architecture": "llama", "general.type": "tools"}, False, "'tools' file"),
    ({}, False, "does not declare an architecture"),
    ({"general.architecture": "clip"}, False, "vision projector"),
])
def test_only_language_models_count_as_models_by_their_own_header(kv, ok, why):
    gg = synth_model(kv, [("blk.0.attn_q.weight", [8, 8], 0, 4096)])
    good, reason = is_model_header(gg)
    assert good is ok and (reason is None if ok else why in reason)
