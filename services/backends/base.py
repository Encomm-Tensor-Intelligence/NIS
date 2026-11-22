"""Backend adapter contract (spec B1): typed, testable, fail-closed.

Every adapter declares its capability manifest tied to the executable
version/hash. Anything unverified is reported as UNKNOWN/unsupported — never
assumed.
"""
from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator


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
    moe_cache_cpu_share: float = 0.0       # --moe-cache-cpu-share
    load_mode: str | None = None           # --load-mode
    cache_ram_mib: int | None = None       # --cache-ram
    extra_args: list[str] = field(default_factory=list)
    mmproj_path: str | None = None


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
