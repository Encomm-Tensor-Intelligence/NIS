"""Backend adapter contract (spec B1): typed, testable, fail-closed.

Every adapter declares its capability manifest tied to the executable
version/hash. Anything unverified is reported as UNKNOWN/unsupported — never
assumed.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator

import httpx


class CompatStatus(str, Enum):
    VERIFIED_LOCALLY = "VERIFIED_LOCALLY"
    SUPPORTED_UNTESTED = "SUPPORTED_BY_BACKEND_BUT_NOT_TESTED_LOCALLY"
    EXPERIMENTAL = "EXPERIMENTAL"
    NEEDS_MORE_MEMORY = "NEEDS_MORE_MEMORY"
    INCOMPATIBLE = "INCOMPATIBLE"
    UNKNOWN = "UNKNOWN"


@dataclass
class TuningDimension:
    key: str                     # logical name, e.g. "context_tokens"
    label: str
    requires_restart: bool
    value_type: str              # "int" | "float" | "enum" | "bool"
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    default: Any = None
    provenance: str = "adapter-manifest"


@dataclass
class BackendManifest:
    backend_id: str
    executable_version: str | None = None
    build: str | None = None
    commit: str | None = None
    executable_sha256: str | None = None
    formats: list[str] = field(default_factory=list)          # e.g. ["gguf"]
    architectures: list[str] = field(default_factory=list)    # detected archs, empty = all-known
    modalities: list[str] = field(default_factory=list)       # ["text"] (+ "vision" only if verified)
    features: list[str] = field(default_factory=list)         # verified feature keys
    verified_flags: dict[str, str] = field(default_factory=dict)  # flag -> help summary line
    verified_flags_verified_at: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class InspectResult:
    supported: bool
    status: CompatStatus
    reason: str
    arch: str | None = None
    quant: str | None = None
    n_params: int | None = None
    context_train: int | None = None
    modalities: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeConfig:
    model_path: str
    context_tokens: int = 8192
    gpu_layers: int | str | None = 999     # int, "max", or None = backend auto-fit
    flash_attn: str = "auto"               # on|off|auto
    kv_k: str = "auto"
    kv_v: str = "auto"
    threads: int | None = None             # default: physical cores
    batch: int | None = None
    ubatch: int | None = None
    parallel_slots: int = 1
    cpu_moe: bool = False                  # --cpu-moe
    n_cpu_moe: int | None = None           # --n-cpu-moe N
    moe_cache_mib: int = 0                 # --moe-cache-mib
    moe_cache_cpu_share: float | None = None  # omitted means use the engine's miss scheduling default
    load_mode: str | None = None           # --load-mode
    cache_ram_mib: int | None = None       # --cache-ram
    extra_args: list[str] = field(default_factory=list)
    mmproj_path: str | None = None
    # Phase 23 — engine-side model residency: unload the model after this many seconds
    # without requests, using the ENGINE's own documented mechanism (Strata's
    # `--set idle-unload=N`; the server stays up and reloads on the next request).
    # None = never unload from the engine side (the NIS residency watcher handles
    # engines without native support). Benchmarks always leave it None: a trial must
    # never idle-unload mid-measurement.
    residency_unload_s: int | None = None
    # ninfer-only knobs (ignored by llama.cpp). Kept separate from the llama.cpp
    # fields on purpose: `--expert-dma-share` is the GPU share of cache misses,
    # the complement of llama.cpp's CPU share, so the two must never share a field.
    expert_dma_share: float | None = None  # ninfer --expert-dma-share (GPU share of misses)
    expert_host_mib: int | None = None     # ninfer --expert-host-mib (pinned host expert budget)
    host_kv_mib: int | None = None         # ninfer --host-kv-mib
    kv_headroom_mib: int | None = None     # ninfer --kv-headroom-mib


def loopback_client(timeout: Any = None) -> httpx.AsyncClient:
    """HTTP client for an inference backend NIS launched on this machine.

    The backend always listens as plain ``http://127.0.0.1:<port>`` (the URL is
    built by NIS, never supplied from outside), so:

    - no TLS is ever negotiated: no certificate context is built. Building one
      costs ~250 ms per client on some Windows machines, which would otherwise be
      added to every chat message and to every measured time-to-first-token;
    - proxies from the environment are never consulted for loopback traffic.

    Never use this for a user-supplied address (see ``ExternalServerAdapter``).
    """
    return httpx.AsyncClient(timeout=timeout, verify=False, trust_env=False)


def validate_common(config: RuntimeConfig) -> list[str]:
    """Range and enum checks that hold for every backend. Fail-closed."""
    problems: list[str] = []
    if config.context_tokens is not None and config.context_tokens < 1:
        problems.append(f"context_tokens must be >= 1 (got {config.context_tokens})")
    if config.parallel_slots is not None and (not isinstance(config.parallel_slots, int)
                                              or config.parallel_slots < 1 or config.parallel_slots > 64):
        problems.append(f"parallel_slots must be an integer in 1..64 (got {config.parallel_slots!r})")
    if config.flash_attn not in ("auto", "on", "off"):
        problems.append(f"flash_attn must be auto|on|off (got {config.flash_attn!r})")
    for name, value in (("kv_k", config.kv_k), ("kv_v", config.kv_v)):
        if value not in ("auto", "f16", "bf16", "q8_0", "q4_0", "fp8"):
            problems.append(f"{name} '{value}' is not a supported cache type")
    if config.threads is not None and (not isinstance(config.threads, int) or config.threads < 1):
        problems.append(f"threads must be a positive integer (got {config.threads!r})")
    for name, value in (("batch", config.batch), ("ubatch", config.ubatch)):
        if value is not None and (not isinstance(value, int) or value < 1):
            problems.append(f"{name} must be a positive integer (got {value!r})")
    if config.ubatch and config.batch and config.ubatch > config.batch:
        problems.append("ubatch cannot exceed batch")
    layers_ok = False
    if config.gpu_layers is None or config.gpu_layers == "max":
        layers_ok = True
    elif isinstance(config.gpu_layers, bool):
        layers_ok = False
    elif isinstance(config.gpu_layers, (int, float)):
        layers_ok = float(config.gpu_layers).is_integer() and config.gpu_layers >= 0
    if not layers_ok:
        problems.append(f"gpu_layers must be an integer >= 0, 'max', or null for auto-fit "
                        f"(got {config.gpu_layers!r})")
    if config.moe_cache_mib is not None and (not isinstance(config.moe_cache_mib, int)
                                             or config.moe_cache_mib < 0):
        problems.append(f"moe_cache_mib must be a non-negative integer (got {config.moe_cache_mib!r})")
    for name, value in (("moe_cache_cpu_share", config.moe_cache_cpu_share),
                        ("expert_dma_share", config.expert_dma_share)):
        if value is not None and not (isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0):
            problems.append(f"{name} must be a fraction in 0..1 (got {value!r})")
    if config.n_cpu_moe is not None and (not isinstance(config.n_cpu_moe, int) or config.n_cpu_moe < 0):
        problems.append(f"n_cpu_moe must be a non-negative integer (got {config.n_cpu_moe!r})")
    return problems


def verify_extra_args(extra_args: list[str], verified_flags: dict[str, str] | set[str]) -> list[str]:
    """Only flags the probed binary documents may be passed through verbatim."""
    problems: list[str] = []
    for token in extra_args or []:
        if isinstance(token, str) and token.startswith("-") and not token.startswith("--"):
            continue  # short form (-cmoe, -fa, -ngl): the help lists them with their long form
        if isinstance(token, str) and token.startswith("--"):
            name = token.split("=", 1)[0]
            if name not in verified_flags:
                problems.append(f"extra arg {name} is not a documented flag of this backend build")
    return problems


@dataclass
class CompletionChunk:
    token_text: str | None
    index: int
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None   # backend-exported timings if any
    raw: dict[str, Any] | None = None


class BackendAdapter(ABC):
    """Contract per spec B1. All adapters supervise a real subprocess."""

    manifest: BackendManifest

    @abstractmethod
    async def probe(self) -> BackendManifest:
        """Verify executable exists, run --version/--help probe, refresh manifest."""

    @abstractmethod
    async def inspect_model(self, path: str) -> InspectResult:
        """Compatibility verdict for a specific model artifact, with precise reason."""

    @abstractmethod
    async def validate_config(self, config: RuntimeConfig) -> tuple[bool, list[str]]:
        """Catch unsupported combinations + headroom checks. Returns (ok, problems)."""

    @abstractmethod
    def build_launch_argv(self, config: RuntimeConfig) -> list[str]:
        """Argument array, never shell interpolation."""

    @abstractmethod
    async def start(self, config: RuntimeConfig, port: int) -> None:
        """Spawn supervised process; wait_ready is implied before health() passes."""

    @abstractmethod
    async def wait_ready(self, timeout_s: float = 300) -> bool:
        ...

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        ...

    @abstractmethod
    async def stop(self, graceful: bool = True) -> None:
        ...

    @abstractmethod
    async def stream_completion(self, payload: dict[str, Any]) -> AsyncIterator[CompletionChunk]:
        """Yield typed chunks from the backend's OpenAI-compatible endpoint."""

    @abstractmethod
    def tuning_dimensions(self) -> list[TuningDimension]:
        ...

    @abstractmethod
    async def parse_metrics(self) -> dict[str, Any]:
        """Backend-exported counters (KV usage, cache hits...). Missing -> {}."""

    # ---- optional contract (not every backend can honour it) ----------------
    #: True when this engine implements `residency_unload_s` itself (the server stays
    # up and reloads on the next request); the NIS residency watcher then stands down
    # for this engine instead of issuing a duplicate unload.
    manages_idle_unload = False

    def auth_headers(self) -> dict[str, str]:
        """Headers a direct caller must send to the backend's own HTTP endpoint."""
        return {}

    def alive(self) -> bool:
        """False once a supervised process has exited. True for adapters without a process."""
        return True

    async def measured_placement(self) -> dict[str, Any] | None:
        """What the backend really allocated, from its own load log. None if unavailable."""
        return None

    async def request_stats(self) -> dict[str, Any] | None:
        """The last completed request as the backend timed it in its own log (None if unsupported)."""
        return None

    async def live_throughput(self) -> dict[str, Any] | None:
        """The backend's latest periodic throughput report (None if it prints none)."""
        return None


class ExternalServerAdapter(BackendAdapter):
    """Attach to an inference server NIS did not launch (Maya, a remote box).

    NIS can measure and proxy such a server but cannot load models into it or
    tune it, so it exposes no tuning dimensions and never owns a process.
    """

    backend_id = "external"
    managed = False

    def __init__(self, base_url: str, backend_id: str = "external", display_name: str | None = None):
        from urllib.parse import urlsplit
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"invalid server URL: {base_url}")
        self.base_url = base_url.rstrip("/")
        self.backend_id = backend_id
        self.exe = Path(parts.hostname)  # evidence_identity expects a path; unusable by design
        self.display_name = display_name or backend_id
        self.manifest = BackendManifest(
            backend_id=backend_id, formats=[], modalities=[],
            notes=["attached server: not launched or tuned by NIS; measurements only"],
        )
        self.verified_flags_verified_at = None
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(connect=5, read=None, write=10, pool=10))

    async def probe(self) -> BackendManifest:
        try:
            r = await self._client.get(self.base_url + "/v1/models", timeout=8)
            if r.status_code == 200:
                ids = [m.get("id") for m in (r.json().get("data") or [])]
                self.manifest.notes.append(f"reachable; models served: {', '.join(map(str, ids)) or 'none'}")
                self.manifest.executable_version = "external-server"
        except (httpx.HTTPError, ValueError) as exc:
            self.manifest.notes.append(f"unreachable: {type(exc).__name__}")
        self.manifest.verified_flags_verified_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        return self.manifest

    async def inspect_model(self, path: str) -> InspectResult:
        return InspectResult(False, CompatStatus.UNKNOWN,
                             "attached server manages its own models; NIS cannot load local files into it")

    async def validate_config(self, config: RuntimeConfig) -> tuple[bool, list[str]]:
        return False, ["attached servers are not configurable from NIS"]

    def build_launch_argv(self, config: RuntimeConfig) -> list[str]:
        return []

    async def start(self, config: RuntimeConfig, port: int) -> None:
        raise RuntimeError("cannot start an attached server")

    async def wait_ready(self, timeout_s: float = 300) -> bool:
        try:
            return (await self._client.get(self.base_url + "/v1/models", timeout=5)).status_code == 200
        except httpx.HTTPError:
            return False

    async def health(self) -> dict[str, Any]:
        ready = await self.wait_ready()
        return {"http_status": 200 if ready else None, "ready": ready,
                "state": "ready" if ready else "unreachable", "pid": None, "port": None,
                "model": self.base_url}

    async def stop(self, graceful: bool = True) -> None:
        return None  # never terminate a process NIS did not start

    async def stream_completion(self, payload: dict[str, Any]) -> AsyncIterator[CompletionChunk]:
        body = dict(payload)
        body.setdefault("stream", True)
        async with self._client.stream("POST", self.base_url + "/v1/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    obj = json.loads(line[5:].strip())
                    choices = obj.get("choices") or []
                    delta = (choices[0].get("delta") if choices else {}) or {}
                    yield CompletionChunk(delta.get("content"), 0, usage=obj.get("usage"),
                                          timings=obj.get("timings"))

    def tuning_dimensions(self) -> list[TuningDimension]:
        return []

    async def parse_metrics(self) -> dict[str, Any]:
        return {}
