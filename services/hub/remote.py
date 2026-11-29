"""Pre-download model inspection: metadata only, never model weights.

A GGUF keeps its whole header (architecture facts, tokenizer, tensor directory)
at the front of each shard, so bounded HTTP range reads describe a multi-gigabyte
file without transferring it. Every read here is bounded by a byte budget, a
timeout and a size check on the response:

- a range request that is answered with ``200`` (the server ignoring ``Range``
  and starting to send the whole file) is abandoned before its body is read;
- a ``206`` whose ``Content-Range`` does not start where it was asked to is
  rejected (a cache or proxy answering with a different window);
- a response announcing more bytes than the requested window is rejected;
- the total transferred for one header may not exceed its budget.

Nothing in this module writes to disk, loads a model or starts a backend.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from ..models.gguf import GgufError, parse_header

log = logging.getLogger("nis.hub")
# Each range read redirects to a signed CDN URL, and httpx logs every request at INFO:
# hundreds of characters of signature per request would fill the application log.
logging.getLogger("httpx").setLevel(logging.WARNING)

HUB_RESOLVE = "https://huggingface.co/{repo_id}/resolve/{revision}/{file_name}"
MIB = 1048576
# Byte budget for one file's header. A header is the tokenizer (1-12 MiB for a 250k-word
# vocabulary, 60 MiB and more for the largest current models) plus the tensor directory.
# Only bytes actually received count; a header that does not fit is reported, never read past.
HEADER_BUDGET = 96 * MIB
SHARD_HEADER_BUDGET = HEADER_BUDGET        # same budget; the name is kept for callers
TOTAL_HEADER_BUDGET = HEADER_BUDGET
JSON_BUDGET = 2 * MIB
SAFETENSORS_HEADER_BUDGET = 4 * MIB
WINDOW = 4 * MIB                   # bytes requested per HTTP range (one round trip)
STREAM_CHUNK = 64 * 1024           # transport granularity handed to the parser
# A header larger than two windows is fetched by several requests at once: the cost of a
# request is its round trip, not its bytes. The over-read when the parser stops early is
# bounded by what the parallel requests may hold unread (about PARTS x PART_HIGH_WATER).
PARALLEL_AFTER_WINDOWS = 2
PART = WINDOW
PARTS = 8
PART_HIGH_WATER = 1 * MIB


class RangeNotHonored(RuntimeError):
    """The server did not honour the range: it is sending, or would send, the whole file."""


class MetadataBudgetExceeded(RuntimeError):
    """The header did not fit in its byte budget (or is not a header at all)."""


class RemoteFileError(RuntimeError):
    """The file could not be inspected (HTTP error, gone, not parseable)."""


class ShardMetadataError(RemoteFileError):
    """The shards of a split file do not agree with each other or with the repository listing.

    Not a statement that the model cannot run: an artifact whose parts cannot be shown to
    belong together is reported as insufficient metadata.
    """


def _unsafe_redirect(url: Any, label: str) -> RemoteFileError | None:
    """A redirect may only lead to an encrypted host (or, for tests, to this machine).

    The Hub redirects to its CDN; a redirect to plain HTTP anywhere else would let a
    tampered response substitute the metadata a prediction is based on.
    """
    host = getattr(url, "host", "") or ""
    scheme = getattr(url, "scheme", "") or ""
    if scheme == "https" or host in ("127.0.0.1", "localhost", "::1"):
        return None
    return RemoteFileError(f"{label}: refused a redirect to {scheme}://{host} (not an encrypted host)")


def _content_range_start(value: str | None) -> int | None:
    m = re.match(r"^\s*bytes\s+(\d+)-", value or "")
    return int(m[1]) if m else None


class _Part:
    """One parallel range request: bytes [start, end) of the file."""

    def __init__(self, start: int, end: int):
        self.start, self.end = start, end
        self.buf = bytearray()      # received, not yet handed to the parser
        self.given = 0              # bytes of the file this part has handed over
        self.finished = False


class HttpRangeFile:
    """``read(n)`` over HTTP range requests, for a parser that reads forward.

    Each request costs about a second of round-trip time (the Hub redirects to a CDN),
    so bytes are requested in large windows — but a window is streamed and handed to
    the parser as it arrives, and the connection is closed the moment the parser stops.
    What is transferred is what is parsed, not the whole window. Only a header that
    turns out to be larger than two windows switches to parallel requests.
    """

    def __init__(self, client: httpx.Client, url: str, size: int, budget: int,
                 headers: dict[str, str] | None = None, on_bytes: Callable[[int], None] | None = None,
                 label: str = "the requested file"):
        self._client, self._url, self.size, self.budget = client, url, int(size), int(budget)
        self._headers = dict(headers or {})
        self.label = label           # the file's name, for messages only (never sent)
        self.pos = 0                 # logical position handed to the parser
        self._buf = bytearray()      # received bytes not yet consumed
        self.fetched = 0             # bytes received from the network
        self.requests = 0
        self._on_bytes = on_bytes
        self._ctx = None             # open stream of the sequential path (its context manager)
        self._chunks = None          # iterator over its body
        self._window_end = 0
        self._windows = 0            # windows opened so far
        self._resolved = None        # CDN URL the Hub redirected to
        self._parallel = False
        self._buf_end = 0            # in parallel mode: file offset just past ``_buf``
        self._off = 0                # in parallel mode: start of the unconsumed bytes in ``_buf``
        self._parts: list[_Part] = []
        self._cond = threading.Condition()
        self._closed = False
        self._error: BaseException | None = None

    # -- one ranged request -----------------------------------------------------
    def _open(self, start: int, n: int):
        """Open a stream for ``n`` bytes at ``start``. Returns (context manager, response).

        Every response is checked before any of its body is read: the status must be
        206, the byte range must start exactly where it was asked to, and it must not
        announce more bytes than were requested. The caller owns the context manager.
        """
        headers = {**self._headers, "range": f"bytes={start}-{start + n - 1}"}
        # The Hub answers with a redirect to a signed CDN URL. Later requests go there
        # directly, saving one round trip each.
        ctx = self._client.stream("GET", self._resolved or self._url, headers=headers)
        # Keep the context manager itself alive: if it were a temporary, it would be
        # garbage-collected right away and its `finally` would close the stream.
        r = ctx.__enter__()
        self.requests += 1
        problem = None
        if r.status_code != 206:
            # 200 = the whole file is about to stream. None of its body has been read.
            if r.status_code >= 400:
                problem = RemoteFileError(f"HTTP {r.status_code} for {self.label}: the file is missing, "
                                          "private or requires accepting the publisher's terms")
            else:
                problem = RangeNotHonored(f"server answered a range request with HTTP {r.status_code}; "
                                          "refusing to read the whole file")
        elif _content_range_start(r.headers.get("content-range")) != start:
            problem = RangeNotHonored("server returned a different byte range than requested")
        else:
            length = r.headers.get("content-length")
            if length is not None and int(length) > n:
                problem = RangeNotHonored("server returned more bytes than the requested range")
        problem = problem or _unsafe_redirect(r.url, self.label)
        if problem is not None:
            ctx.__exit__(None, None, None)
            raise problem
        self._resolved = str(r.url)
        return ctx, r

    # -- sequential path: ordinary headers ----------------------------------------
    def _pull(self) -> bool:
        """Receive the next transport chunk of the current window. False at end of file."""
        if self._chunks is None:
            start = self.pos + len(self._buf)
            if start >= self.size:
                return False
            n = min(WINDOW, self.size - start)
            remaining = self.budget - self.fetched
            if n > remaining:
                if remaining <= 0:
                    raise self._budget_error()
                n = remaining
            if self._windows >= PARALLEL_AFTER_WINDOWS:
                self._switch_to_parallel(start)
                return True
            ctx, r = self._open(start, n)
            self._ctx, self._window_end = ctx, start + n
            self._chunks = r.iter_bytes(chunk_size=STREAM_CHUNK)
            self._windows += 1
        for chunk in self._chunks:
            if self.pos + len(self._buf) + len(chunk) > self._window_end:
                raise RangeNotHonored("response body is longer than the requested range")
            self._receive(len(chunk))
            self._buf += chunk
            return True
        self._close_stream()
        return self._pull()          # window exhausted: continue with the next one

    def _budget_error(self) -> MetadataBudgetExceeded:
        return MetadataBudgetExceeded(
            f"header exceeds its {self.budget // MIB} MiB metadata budget after {self.fetched} bytes")

    def _receive(self, n: int) -> None:
        if self.fetched + n > self.budget:
            raise self._budget_error()
        self.fetched += n
        if self._on_bytes:
            self._on_bytes(n)

    # -- parallel path: large headers -----------------------------------------------
    def _switch_to_parallel(self, start: int) -> None:
        self._close_stream()
        self._parallel, self._buf_end, self._off = True, start, 0
        self._cover(start + PART * PARTS)

    def _cover(self, upto: int) -> None:
        """Start requests until [buf_end, upto) is covered — but never more than ``PARTS``
        at a time, never further ahead than ``PART * PARTS``, and never beyond the file or
        the byte budget. Those three bounds are what keep a large header from turning into
        a burst of connections or an unbounded read."""
        frontier = self._parts[-1].end if self._parts else self._buf_end
        active = sum(1 for p in self._parts if not p.finished and p.given < p.end - p.start)
        limit = min(upto, self.size, self._buf_end + PART * PARTS,
                    self._buf_end + max(self.budget - self.fetched, 0))
        end = frontier
        while end < limit and active < PARTS:
            part = _Part(end, min(end + PART, limit))
            self._parts.append(part)
            threading.Thread(target=self._fetch_part, args=(part,), daemon=True, name="nis-range-part").start()
            end = part.end
            active += 1

    def _fetch_part(self, part: _Part) -> None:
        ctx = None
        try:
            with self._cond:
                if self._closed:
                    return
            ctx, r = self._open(part.start + len(part.buf), part.end - part.start - len(part.buf))
            for chunk in r.iter_bytes(chunk_size=STREAM_CHUNK):
                with self._cond:
                    # Stop pulling while this part holds more than the high water unread:
                    # that is what bounds the over-read if the parser finishes early.
                    while len(part.buf) - part.given >= PART_HIGH_WATER and not self._closed:
                        self._cond.wait(0.25)
                    if self._closed or self._error:
                        break
                    self._receive(len(chunk))      # the budget is checked under the lock
                    part.buf += chunk
                    self._cond.notify_all()
        except BaseException as e:                  # reported to the reader thread
            with self._cond:
                if self._error is None and not self._closed:
                    self._error = e
                self._cond.notify_all()
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
            with self._cond:
                part.finished = True
                self._cond.notify_all()

    def _promote(self) -> None:
        """Move bytes of the leading part into the buffer, in file order."""
        while self._parts:
            part = self._parts[0]
            if part.start + part.given != self._buf_end:
                break
            fresh = part.buf[part.given:]
            self._buf += fresh
            part.given += len(fresh)
            self._buf_end += len(fresh)
            if part.given >= part.end - part.start:
                self._parts.pop(0)
            else:
                break
        # A part that was holding back can pull again now that its bytes were taken.
        self._cond.notify_all()

    def _read_parallel(self, n: int) -> bytes:
        end = min(self.pos + n, self.size)
        with self._cond:
            while True:
                self._promote()
                if self.pos + len(self._buf) - self._off >= end:
                    break
                if self._error is not None:
                    raise self._error
                self._cover(end + PART * PARTS)
                if not any(not p.finished for p in self._parts):
                    # Nothing is in flight and the buffer is still short. Either the file
                    # simply ends here, or the byte budget is spent to the last byte without
                    # any single request having overshot it — which no request will ever
                    # report by itself, so it must be recognised here.
                    if not self._parts and self._buf_end >= self.size:
                        break
                    raise self._budget_error()
                self._cond.wait(0.5)
            # Consumed bytes are skipped by offset and dropped in bulk now and then: a
            # tokenizer makes hundreds of thousands of tiny reads, and moving the rest of a
            # multi-megabyte buffer on every one of them costs more than the network does.
            k = end - self.pos
            out = bytes(self._buf[self._off:self._off + k])
            self._off += k
            if self._off > 4 * MIB:
                del self._buf[:self._off]
                self._off = 0
        self.pos = end
        return out

    # -- file-like interface -----------------------------------------------------------
    def read(self, n: int = -1) -> bytes:
        if self._closed:
            # As with any closed file: a clear error, never a silent wait or a fresh request.
            raise ValueError(f"{self.label}: read on a closed file")
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0:
            return b""
        if self._parallel:
            return self._read_parallel(n)
        while len(self._buf) < n:
            try:
                if not self._pull():
                    break          # end of file
                if self._parallel:
                    return self._read_parallel(n)
            except BaseException:
                self.close()
                raise
        out = bytes(self._buf[:n])
        del self._buf[:n]
        self.pos += len(out)
        return out

    def _close_stream(self) -> None:
        ctx, self._ctx = self._ctx, None
        self._chunks = None
        if ctx is not None:
            ctx.__exit__(None, None, None)

    def close(self) -> None:
        """Stop everything: the open stream, and the parallel requests at their next check."""
        self._closed = True
        self._close_stream()
        with self._cond:
            self._cond.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class HubInspector:
    """Bounded metadata reads against the Hugging Face Hub."""

    def __init__(self, token_getter: Callable[[], str | None] | None = None, timeout: float = 20.0):
        self._token_getter = token_getter or (lambda: None)
        self._timeout = timeout
        self._lock = threading.Lock()
        self._pooled: httpx.Client | None = None
        self.transferred = 0        # bytes received by this process for metadata, for the diagnostics view

    def _client(self) -> httpx.Client:
        # One pooled client; it is safe to use from several threads.
        with self._lock:
            if self._pooled is None or self._pooled.is_closed:
                # trust_env keeps the user's proxy settings; redirects lead to the signed CDN URL.
                self._pooled = httpx.Client(
                    timeout=httpx.Timeout(connect=10, read=self._timeout, write=10, pool=10),
                    follow_redirects=True, trust_env=True)
            return self._pooled

    def _auth(self) -> dict[str, str]:
        token = self._token_getter()
        return {"authorization": f"Bearer {token}"} if token else {}

    def _count(self, n: int) -> None:
        self.transferred += n

    @staticmethod
    def url(repo_id: str, file_name: str, revision: str) -> str:
        return HUB_RESOLVE.format(repo_id=repo_id, revision=quote(revision or "main", safe=""),
                                  file_name=quote(file_name))

    # -- GGUF ---------------------------------------------------------------
    def gguf_header(self, repo_id: str, file_name: str, size: int, revision: str = "main",
                    budget: int = HEADER_BUDGET):
        """Header + tensor directory of the first shard of one GGUF file."""
        if not size or size <= 0:
            raise RemoteFileError("file size is not published")
        with HttpRangeFile(self._client(), self.url(repo_id, file_name, revision), size, budget,
                           self._auth(), self._count, label=file_name) as fh:
            try:
                model = parse_header(fh, size, max_meta_bytes=budget)
                model.header_bytes = fh.fetched          # what this one read cost (exact, even in parallel)
                return model
            except GgufError as e:
                raise RemoteFileError(f"{file_name}: {e}") from e

    def text_file(self, repo_id: str, file_name: str, revision: str = "main", budget: int = JSON_BUDGET) -> bytes:
        """A small non-weight file (config.json, a safetensors index) in full."""
        url = self.url(repo_id, file_name, revision)
        with self._client().stream("GET", url, headers=self._auth()) as r:
            if r.status_code != 200:
                raise RemoteFileError(f"HTTP {r.status_code} for {file_name}")
            length = r.headers.get("content-length")
            if length is not None and int(length) > budget:
                raise MetadataBudgetExceeded(f"{file_name} is larger than its {budget // MIB} MiB budget")
            body = bytearray()
            for chunk in r.iter_bytes():
                body += chunk
                if len(body) > budget:
                    raise MetadataBudgetExceeded(f"{file_name} is larger than its {budget // MIB} MiB budget")
        self._count(len(body))
        return bytes(body)

    def safetensors_header(self, repo_id: str, file_name: str, size: int, revision: str = "main",
                           budget: int = SAFETENSORS_HEADER_BUDGET) -> dict[str, Any]:
        """Tensor names, dtypes and shapes from a safetensors file (8-byte length + JSON header)."""
        if not size or size <= 0:
            raise RemoteFileError("file size is not published")
        with HttpRangeFile(self._client(), self.url(repo_id, file_name, revision), size, budget,
                           self._auth(), self._count, label=file_name) as fh:
            return self._safetensors_json(fh, file_name, budget)

    @staticmethod
    def _safetensors_json(fh: HttpRangeFile, file_name: str, budget: int) -> dict[str, Any]:
        import json

        raw = fh.read(8)
        if len(raw) != 8:
            raise RemoteFileError(f"{file_name}: too short for a safetensors file")
        n = int.from_bytes(raw, "little")
        if n <= 0 or n > budget:
            raise MetadataBudgetExceeded(f"{file_name}: safetensors header of {n} bytes exceeds its budget")
        try:
            return json.loads(fh.read(n))
        except ValueError as e:
            raise RemoteFileError(f"{file_name}: invalid safetensors header") from e


# ---------------------------------------------------------------------------
# What the files of a repository are
# ---------------------------------------------------------------------------
def shard_key(name: str) -> str | None:
    """``base`` for ``base-00001-of-00003.gguf``; None when the name is not a split shard."""
    m = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.gguf", name, re.I)
    return m[1] if m else None


def shard_groups(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group GGUF entries into model files: one entry per file or per split group."""
    groups: dict[str, dict[str, Any]] = {}
    for f in files:
        base = shard_key(f["name"])
        key = base or f["name"]
        g = groups.setdefault(key, {"name": f["name"], "shards": [], "size": 0, "is_split": bool(base)})
        g["shards"].append(f)
        g["size"] += int(f.get("size") or 0)
    for g in groups.values():
        g["shards"].sort(key=lambda s: s["name"])
        g["name"] = g["shards"][0]["name"]          # the first shard names a split model
        g["complete"] = True
        if g["is_split"]:
            g["shards_expected"] = int(g["shards"][0]["name"].rsplit("-of-", 1)[1][:5])
            g["complete"] = len(g["shards"]) == g["shards_expected"]
    return sorted(groups.values(), key=lambda g: g["name"])


# Files that ship beside a model but are not one. Used only to decide which file to read
# first and what to leave out of a list; a file's own header is what actually decides.
AUX_NAME = re.compile(r"^(imatrix|mmproj)([._-]|$)", re.I)
# Quantization labels as they appear in file names (known families and anything shaped like one).
_QUANT_TOKEN = re.compile(
    r"(?i)(^|[-_.])(ud)?[-_.]?(iq[0-9](?:_[a-z0-9]+){0,2}|q[0-9](?:_[a-z0-9]+){0,2}|bf16|f16|f32|fp16|"
    r"fp8[a-z0-9_]*|fp4|mxfp4|nvfp4|tf16|[0-9]+bit|[0-9]+(?:\.[0-9]+)?bpw|moe)(?=$|[-_.])")
_SHARD_SUFFIX = re.compile(r"-\d{5}-of-\d{5}$")
DRAFT_FAMILY = re.compile(r"^(mtp|dflash|draft|eagle)([-_.]|$)", re.I)


def looks_like_aux_file(name: str) -> bool:
    return bool(AUX_NAME.search(Path(name).name))


def model_family(name: str) -> str:
    """Which model a file is a version of, from its name alone.

    This is only used to group the files of a repository for display: quantization labels
    and shard suffixes are removed, and what remains names the model ("model-Q4_K_M" and
    "model-Q8_0" are one family; "mtp-model-Q4_0" is another). It is never used to infer
    anything about a model's architecture or size.
    """
    base = re.sub(r"\.gguf$", "", Path(name).name.lower())
    base = _SHARD_SUFFIX.sub("", base)
    stem = base
    while True:
        stripped = _QUANT_TOKEN.sub(r"\1", stem)
        if stripped == stem:
            break
        stem = stripped
    # A name that is nothing but a quantization label still identifies its own family.
    return stem.strip("-_. ") or base.strip("-_. ") or base


def split_families(files: list[dict[str, Any]]) -> dict[str, Any]:
    """Sort a repository's GGUF files into the models they belong to.

    Returns the main family (the most files; ties go to the smallest name), the others,
    and the auxiliary files that are not models at all.
    """
    families: dict[str, list[dict[str, Any]]] = {}
    aux: list[dict[str, Any]] = []
    for f in files:
        if looks_like_aux_file(f["name"]):
            aux.append(f)
            continue
        families.setdefault(model_family(f["name"]), []).append(f)
    # A draft model (MTP, DFlash, EAGLE: a small net that only proposes tokens for another
    # model) is never "the model of this repository", however many files it has.
    ordered = sorted(families.items(), key=lambda kv: (bool(DRAFT_FAMILY.match(kv[0])), -len(kv[1]), kv[0]))
    return {
        "main": ordered[0][0] if ordered else None,
        "main_groups": shard_groups(ordered[0][1]) if ordered else [],
        "others": [{"family": key, "files": [{"name": f["name"], "size": f.get("size"), "size_bytes": f.get("size")}
                                             for f in members]} for key, members in ordered[1:]],
        "aux": [{"name": f["name"], "size": f.get("size"), "size_bytes": f.get("size")} for f in aux],
    }


def is_model_header(gg) -> tuple[bool, str | None]:
    """Whether a header describes a language model. (False, why) for anything else."""
    declared = gg.kv.get("general.type")
    if declared not in (None, "", "model"):
        return False, f"its header says it is a '{declared}' file, not a model"
    arch = gg.kv.get("general.architecture")
    if not arch:
        return False, "its header does not declare an architecture"
    if str(arch).lower() in ("clip",):
        return False, "it is a vision projector, not a language model"
    return True, None


def compact_gguf(gg) -> dict[str, Any]:
    """Header facts that fit in the cache: metadata without the tokenizer, plus the tensor directory."""
    import json

    kv = {k: v for k, v in gg.kv.items() if not str(k).startswith("tokenizer.")}
    try:
        json.dumps(kv)
    except (TypeError, ValueError):
        kv = {k: v for k, v in kv.items() if isinstance(v, (str, int, float, bool, list))}
    return {"version": gg.version, "kv": kv, "bytes_read": gg.bytes_read,
            "bytes_fetched": getattr(gg, "header_bytes", None),
            "shard_count_declared": gg.shard_count_declared,
            "split_other_shard": bool(getattr(gg, "split_other_shard", False)),
            "shard_check": getattr(gg, "shard_check", None),
            "shard_names": [str(p) for p in (gg.shards or [gg.path])],
            "tensors": [[t.name, t.dims, t.type, t.offset, t.stored_bytes] for t in gg.tensors.values()]}


def gguf_from_compact(data: dict[str, Any]):
    """The planner's model object rebuilt from a cached header (no network)."""
    from ..models.gguf import GgufModel, TensorInfo

    tensors = {name: TensorInfo(name=name, n_dims=len(dims), dims=list(dims), type=ttype, offset=offset,
                                stored_bytes=stored)
               for name, dims, ttype, offset, stored in data["tensors"]}
    names = data["shard_names"]
    model = GgufModel(path=Path(names[0]), version=data["version"], tensor_count=len(tensors), kv=dict(data["kv"]),
                      tensors=tensors, bytes_read=data["bytes_read"])
    model.shards = [Path(n) for n in names]
    model.shard_count_declared = data.get("shard_count_declared")
    model.header_bytes = data.get("bytes_fetched")
    model.split_other_shard = bool(data.get("split_other_shard"))
    model.shard_check = data.get("shard_check")
    return model


def inspect_gguf_file(inspector: HubInspector, repo_id: str, group: dict[str, Any], revision: str,
                      budget: int = HEADER_BUDGET) -> Any:
    """Describe a model file from as few of its shard headers as possible.

    The first shard is read: it carries the model's metadata (architecture, tokenizer).
    The other shards' byte sizes are published in the repository manifest, so they are
    not read — except in one layout, found on a 330 GiB model split into eight files,
    where the first shard is nothing but the header (11 MiB, not one tensor) and the
    others hold the tensors without declaring an architecture. Then the largest shard is
    read as well, and the two are combined: metadata from the first, tensors from the
    largest. The result is marked ``split_other_shard`` so callers can label it.
    """
    return _inspect_split(inspector, repo_id, group, revision, budget)


def _shard_position(name: str) -> tuple[int, int] | None:
    """(index, count) from 'name-00003-of-00008.gguf', counting from 1."""
    m = re.fullmatch(r".+-(\d{5})-of-(\d{5})\.gguf", Path(name).name, re.I)
    return (int(m[1]), int(m[2])) if m else None


def check_shard_set(group: dict[str, Any], declared: int | None = None) -> str | None:
    """Why the shards of a split cannot be shown to form one complete artifact, or None.

    ``declared`` is the shard count written in the header (``split.count``). A set is
    consistent when every shard is numbered within the same total, no position appears
    twice, and the listing holds exactly that many — and the header, when it says,
    agrees.
    """
    if not group.get("is_split"):
        return None
    shards = group["shards"]
    positions = [_shard_position(s["name"]) for s in shards]
    if any(p is None for p in positions):
        return "a shard name is not of the form name-00001-of-00002.gguf"
    totals = {p[1] for p in positions}            # type: ignore[union-attr]
    if len(totals) != 1:
        return f"the shards do not agree on how many parts the file has ({sorted(totals)})"
    total = totals.pop()                          # type: ignore[assignment]
    if declared is not None and declared != total:
        return f"the file header declares {declared} shards but the names say {total}"
    indices = [p[0] for p in positions]           # type: ignore[union-attr]
    if len(set(indices)) != len(indices):
        return "two files claim the same shard position"
    if len(indices) != total:
        return f"{len(indices)} of {total} shards are in the repository ({total - len(indices)} missing)"
    if sorted(indices) != list(range(1, total + 1)):
        return "the shard positions are not consecutive from 1"
    if any(not (s.get("size") or 0) for s in shards):
        return "the repository does not publish a size for every shard"
    return None


def _inspect_split(inspector: HubInspector, repo_id: str, group: dict[str, Any], revision: str,
                   budget: int) -> Any:
    first = group["shards"][0]
    gg = inspector.gguf_header(repo_id, first["name"], first["size"], revision, budget=budget)
    gg.path = Path(first["name"])
    gg.header_bytes = getattr(gg, "header_bytes", 0) or 0
    gg.split_other_shard = False
    gg.shard_check = check_shard_set(group, gg.kv.get("split.count"))
    position = _shard_position(first["name"])
    declared_no = gg.kv.get("split.no")
    if position and isinstance(declared_no, int) and declared_no + 1 != position[0]:
        gg.shard_check = f"the header of {first['name']} says it is shard {declared_no + 1} of the file"
    if gg.tensors or len(group["shards"]) == 1:
        return gg
    # The first shard is only the header: the tensors are in the other shards.
    shard = max(group["shards"][1:], key=lambda s: s.get("size") or 0)
    other = inspector.gguf_header(repo_id, shard["name"], shard["size"], revision, budget=budget)
    gg.header_bytes += getattr(other, "header_bytes", 0) or 0
    other_declared = other.kv.get("split.count")
    other_arch = other.kv.get("general.architecture")
    first_declared = gg.kv.get("split.count")
    first_arch = gg.kv.get("general.architecture")
    if other_declared is not None and first_declared is not None and other_declared != first_declared:
        gg.shard_check = (f"{first['name']} declares {first_declared} shards and {shard['name']} "
                          f"declares {other_declared}: they are not the same artifact")
    if other_arch and first_arch and other_arch != first_arch:
        gg.shard_check = (f"{first['name']} is a '{first_arch}' model and {shard['name']} is a "
                          f"'{other_arch}' model: they are not the same artifact")
    if not other.tensors:
        gg.shard_check = gg.shard_check or f"{shard['name']} holds no tensors either"
    gg.tensors = dict(other.tensors)
    gg.tensor_count = len(gg.tensors)
    gg.split_other_shard = True
    return gg


class RepoMemo:
    """Short-lived memo of repository revisions so a context change does not re-query the Hub."""

    def __init__(self, ttl: float = 300.0, max_entries: int = 256):
        self.ttl, self.max_entries = ttl, max_entries
        self._data: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        hit = self._data.get(key)
        if hit and time.time() - hit[0] < self.ttl:
            return hit[1]
        return None

    def put(self, key: str, value: Any) -> None:
        if len(self._data) >= self.max_entries:
            self._data.clear()
        self._data[key] = (time.time(), value)


RETRIEVABLE = (RangeNotHonored, MetadataBudgetExceeded, RemoteFileError, httpx.HTTPError, OSError)
