"""ninfer-all backend adapter (Phase B2).

Fail-closed: only flags verified against the extracted build's --help are ever
sent. Inkling 2 Mini runs from its .ninfer v3 artifact (GGUF is NOT run
directly by this backend — conversion is a separate explicit step, never
silent). Flag semantics follow docs/cli.md at the pinned commit
719119a271ed; every flag is re-verified at probe() time against the actual
executable.

Two shares look alike and are NOT the same quantity:

- llama.cpp ``--moe-cache-cpu-share F`` — the **CPU** computes fraction F of
  expert-cache misses;
- ninfer     ``--expert-dma-share F``   — the **GPU** computes fraction F of
  cache misses ("the CPU computes the rest").

They therefore live in separate fields (``moe_cache_cpu_share`` and
``expert_dma_share``) and are never copied from one another.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from . import procctl
from .base import (
    BackendAdapter, BackendManifest, CompletionChunk, CompatStatus,
    InspectResult, RuntimeConfig, TuningDimension, validate_common, verify_extra_args, loopback_client,
)
from .placement import live_throughput, parse_ninfer_log, request_stats
from ..models.gguf import GgufError, arch_of, read_metadata
from ..models.ninfer import NinferManifestError, quant_label, read_ninfer_manifest
from ..paths import log_dir

log = logging.getLogger("nis.ninfer")

# flags documented at commit 719119a271ed (docs/cli.md); probe() re-verifies live
DOCUMENTED_FLAGS = [
    "--expert-residency", "--expert-cache-mib", "--expert-host-mib", "--expert-dma-share",
    "--expert-cpu-threads", "--expert-cache-adaptive", "--expert-misses",
    "--max-context", "--kv-capacity", "--kv-headroom-mib", "--kv-dtype", "--host-kv-mib",
    "--max-concurrency", "--port", "--config", "--device",
    "--spec", "--draft-model", "--expert-prefill-buffers", "--api-key",
]

KV_DTYPE_MAP = {  # NIS kv dtype name -> ninfer --kv-dtype value
    "auto": "bf16", "f16": "fp16", "bf16": "bf16", "q8_0": "int8", "fp8": "fp8",
}


class NInferAdapter(BackendAdapter):
    backend_id = "ninfer"

    def __init__(self, exe_path: str | Path):
        self.exe = Path(exe_path)
        self.manifest = BackendManifest(
            backend_id=self.backend_id, formats=["ninfer"],
            modalities=["text"],
            notes=["GGUF not executed directly; .ninfer v3 artifact required (explicit conversion only)",
                   "flags re-verified from --help at probe()"],
        )
        self._proc: Any = None
        self._port: int | None = None
        self._client = loopback_client(httpx.Timeout(connect=10, read=None, write=10, pool=10))
        self._log_file: Path | None = None
        self._log_handle: Any = None
        self._started_at: float | None = None
        self._loaded_config: RuntimeConfig | None = None
        self._verified_flags: set[str] = set()
        self._api_key: str | None = None
        self.evidence: Any = None  # optional store for runtime-verified evidence

    # ------------------------------------------------------------------ probe
    async def probe(self) -> BackendManifest:
        if not self.exe.is_file():
            note = f"executable missing: {self.exe}"
            if note not in self.manifest.notes:
                self.manifest.notes.append(note)
            return self.manifest
        h = hashlib.sha256()
        with self.exe.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.manifest.executable_sha256 = h.hexdigest()
        out = await asyncio.to_thread(lambda: subprocess.run(
            [str(self.exe), "--version"], capture_output=True, text=True, timeout=30))
        text = (out.stdout + out.stderr).strip()
        m = re.search(r"(?:ninfer[ -]?(?:all|serve)?\s*)?v?(\d{4}-\d{2}-\d{2}\.\d+|\d+\.\d+\.\d+)", text)
        self.manifest.executable_version = m.group(1) if m else (text.splitlines()[0][:80] if text else "unknown")
        self.manifest.commit = None
        help_out = await asyncio.to_thread(lambda: subprocess.run(
            [str(self.exe), "--help"], capture_output=True, text=True, timeout=60))
        help_text = help_out.stdout + help_out.stderr
        self._verified_flags = {f for f in DOCUMENTED_FLAGS if f in help_text}
        self.manifest.verified_flags = {f: "verified in --help" for f in sorted(self._verified_flags)}
        self.manifest.verified_flags_verified_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        if "--port" in self._verified_flags and "openai-api" not in self.manifest.features:
            self.manifest.features.append("openai-api")
        return self.manifest

    # ---------------------------------------------------------------- support
    async def inspect_model(self, path: str) -> InspectResult:
        p = Path(path)
        if p.suffix.lower() == ".ninfer":
            try:
                manifest = await asyncio.to_thread(read_ninfer_manifest, p)
            except NinferManifestError as e:
                return InspectResult(False, CompatStatus.INCOMPATIBLE,
                                     f".ninfer artifact rejected by structural inspection: {e}")
            verified = bool(self.evidence and self.evidence.get_json(self._evidence_key(manifest)))
            return InspectResult(
                supported=True,
                status=CompatStatus.VERIFIED_LOCALLY if verified else CompatStatus.SUPPORTED_UNTESTED,
                reason=(f".ninfer v{manifest['version']} artifact '{manifest['name']}' ({manifest['model_type']}): "
                        + ("loaded and answered correctly on this machine with this backend build"
                           if verified else
                           "structure valid; runtime performance and correctness not yet verified here")),
                arch=manifest.get("model_type"), quant=quant_label(manifest),
                context_train=manifest.get("context_train"),
                extra={"artifact_kind": "ninfer-v3", "manifest": {k: manifest[k] for k in (
                    "digest", "bytes", "layer_count", "n_routed_experts", "experts_per_token",
                    "components_present", "is_moe")}},
            )
        if p.suffix.lower() == ".gguf":
            try:
                gg = read_metadata(path)
                arch = arch_of(gg.kv)
            except GgufError as e:
                return InspectResult(False, CompatStatus.UNKNOWN, f"unreadable: {e}")
            return InspectResult(
                supported=False, status=CompatStatus.INCOMPATIBLE,
                reason=("this backend executes .ninfer v3 artifacts; GGUF requires an explicit "
                        f"conversion step (recipes such as inkling2_gguf) — not run directly. "
                        f"source arch: {arch}"),
                arch=arch)
        return InspectResult(False, CompatStatus.INCOMPATIBLE,
                             f"unsupported artifact extension: {p.suffix or '(none)'}")

    def _evidence_key(self, manifest: dict) -> str:
        return f"verified_artifacts:ninfer:{self.manifest.executable_sha256 or 'unhashed'}:{manifest['digest']}"

    def note_verified_artifact(self, path: str) -> None:
        """Record that this artifact loaded and passed the correctness gate here."""
        if self.evidence is None:
            return
        try:
            manifest = read_ninfer_manifest(path)
            key = self._evidence_key(manifest)
            if not self.evidence.get_json(key):
                self.evidence.set_json(key, {"name": manifest["name"], "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        except Exception:
            return

    def artifact_verified(self, digest: str | None) -> bool:
        """True when this artifact (by manifest digest) loaded and passed the gate with this build."""
        if not digest or self.evidence is None:
            return False
        try:
            return bool(self.evidence.get_json(
                f"verified_artifacts:ninfer:{self.manifest.executable_sha256 or 'unhashed'}:{digest}"))
        except Exception:
            return False

    async def validate_config(self, config: RuntimeConfig) -> tuple[bool, list[str]]:
        problems: list[str] = validate_common(config)
        p = Path(config.model_path)
        if not p.is_file():
            problems.append(f"model artifact missing: {p}")
        elif p.suffix.lower() != ".ninfer":
            problems.append("ninfer requires a .ninfer artifact — run the explicit conversion step first")
        for flag in ("--expert-residency", "--max-context"):
            if flag not in self._verified_flags:
                problems.append(f"flag {flag} not verified on this build")
        for flag, requested in (("--expert-cache-mib", config.moe_cache_mib),
                                ("--expert-dma-share", config.expert_dma_share is not None
                                 or bool(config.moe_cache_cpu_share)),
                                ("--expert-cpu-threads", config.threads),
                                ("--kv-dtype", config.kv_k != "auto"),
                                ("--max-concurrency", config.parallel_slots > 1),
                                ("--expert-host-mib", config.expert_host_mib is not None),
                                ("--host-kv-mib", config.host_kv_mib is not None),
                                ("--kv-headroom-mib", config.kv_headroom_mib is not None)):
            if requested and flag not in self._verified_flags:
                problems.append(f"flag {flag} not verified on this build")
        problems += verify_extra_args(config.extra_args, self._verified_flags)
        if config.kv_k != "auto" and config.kv_k not in KV_DTYPE_MAP:
            problems.append(f"kv dtype '{config.kv_k}' has no ninfer --kv-dtype mapping "
                            f"(auto|{'|'.join(KV_DTYPE_MAP)})")
        host_only = (config.moe_cache_mib or config.moe_cache_cpu_share or config.expert_dma_share
                     or config.expert_host_mib)
        if host_only and not config.cpu_moe:
            problems.append("host expert residency is required for cache, DMA-share and host-budget controls")
        return (not problems, problems)

    # ----------------------------------------------------------------- launch
    def gpu_miss_share(self, config: RuntimeConfig) -> float | None:
        """Fraction of expert-cache misses computed on the GPU, or None for the backend default."""
        if config.expert_dma_share is not None:
            return float(config.expert_dma_share)
        if config.moe_cache_cpu_share:
            # Legacy profiles stored the CPU share only; ninfer wants its complement.
            return round(1.0 - float(config.moe_cache_cpu_share), 6)
        return None

    def build_launch_argv(self, config: RuntimeConfig) -> list[str]:
        # usage: ninfer-serve <model.ninfer> [options] — artifact is positional-FIRST
        argv = [str(self.exe), str(Path(config.model_path).resolve())]
        if self._port:
            argv += ["--port", str(self._port)]
        if self._api_key and "--api-key" in self._verified_flags:
            argv += ["--api-key", self._api_key]
        argv += ["--max-context", str(config.context_tokens)]
        if config.cpu_moe:
            argv += ["--expert-residency", "host"]
            if config.moe_cache_mib:
                argv += ["--expert-cache-mib", str(config.moe_cache_mib)]
            share = self.gpu_miss_share(config)
            if share is not None and "--expert-dma-share" in self._verified_flags:
                argv += ["--expert-dma-share", str(share)]
            if config.expert_host_mib and "--expert-host-mib" in self._verified_flags:
                argv += ["--expert-host-mib", str(config.expert_host_mib)]
        elif "--expert-residency" in self._verified_flags:
            argv += ["--expert-residency", "device"]
        if config.kv_k != "auto":
            dtype = KV_DTYPE_MAP.get(config.kv_k)
            if dtype and "--kv-dtype" in self._verified_flags:
                argv += ["--kv-dtype", dtype]
        if config.host_kv_mib and "--host-kv-mib" in self._verified_flags:
            argv += ["--host-kv-mib", str(config.host_kv_mib)]
        if config.kv_headroom_mib and "--kv-headroom-mib" in self._verified_flags:
            argv += ["--kv-headroom-mib", str(config.kv_headroom_mib)]
        if config.threads and "--expert-cpu-threads" in self._verified_flags:
            argv += ["--expert-cpu-threads", str(config.threads)]
        if config.parallel_slots > 1 and "--max-concurrency" in self._verified_flags:
            argv += ["--max-concurrency", str(config.parallel_slots)]
        argv += list(config.extra_args)
        return argv

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    async def start(self, config: RuntimeConfig, port: int) -> None:
        await self.stop()
        self._port = port
        self._api_key = (secrets.token_urlsafe(24) if "--api-key" in self._verified_flags else None)
        self._client.headers.update(self.auth_headers())
        argv = self.build_launch_argv(config)
        ts = time.strftime("%Y%m%d-%H%M%S")
        directory = log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        self._log_file = directory / f"ninfer-{ts}-{time.time_ns()}.log"
        self._log_handle = self._log_file.open("x", encoding="utf-8", errors="replace")
        masked = [a if not (i and argv[i - 1] == "--api-key") else "***" for i, a in enumerate(argv)]
        log.info("starting ninfer-serve: %s", " ".join(masked))
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv, stdout=self._log_handle, stderr=asyncio.subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            self._log_handle.close()
            self._log_handle = None
            raise
        if not await asyncio.to_thread(procctl.contain, self._proc.pid):
            log.warning("backend pid %s is not in a kill-on-close job", self._proc.pid)
        self._started_at = time.time()
        self._loaded_config = config

    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def wait_ready(self, timeout_s: float = 420) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self._proc is not None and self._proc.returncode is not None:
                return False
            try:
                r = await self._client.get(f"http://127.0.0.1:{self._port}/health", timeout=4)
                if r.status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        return False

    def running_command(self):
        import psutil
        if self._proc is None or self._proc.returncode is not None:
            raise RuntimeError("backend process is unavailable")
        return self._proc.pid, psutil.Process(self._proc.pid).cmdline()

    async def health(self) -> dict[str, Any]:
        base = {"pid": self._proc.pid if self._proc else None,
                "returncode": self._proc.returncode if self._proc else None, "port": self._port}
        if not self.alive():
            return {"http_status": None, "ready": False, "state": "exited", **base}
        try:
            r = await self._client.get(f"http://127.0.0.1:{self._port}/health", timeout=5)
            return {"http_status": r.status_code, "ready": r.status_code == 200,
                    "state": r.text[:120], **base}
        except httpx.HTTPError as e:
            return {"http_status": None, "ready": False, "state": f"unreachable: {type(e).__name__}", **base}

    async def stop(self, graceful: bool = True) -> None:
        proc, self._proc = self._proc, None
        self._port = None
        self._started_at = None
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=8)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            except ProcessLookupError:
                pass
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None
        self._api_key = None
        self._client.headers.pop("authorization", None)

    async def tail_logs(self, n: int = 60) -> list[str]:
        if self._log_file and self._log_file.is_file():
            try:
                return await asyncio.to_thread(
                    lambda: self._log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
            except OSError:
                return []
        return []

    async def _log_lines(self) -> list[str]:
        if not self._log_file or not self._log_file.is_file():
            return []
        try:
            return await asyncio.to_thread(
                lambda: self._log_file.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            return []

    async def measured_placement(self) -> dict[str, Any] | None:
        lines = await self._log_lines()
        return parse_ninfer_log(lines) if lines else None

    async def request_stats(self) -> dict[str, Any] | None:
        """``req#N done | ... | TTFT ..s | prefill .. tok/s | decode .. tok/s | dspark accepted a/b``."""
        return request_stats((await self._log_lines())[-400:], self.backend_id)

    async def live_throughput(self) -> dict[str, Any] | None:
        """The backend reports throughput every 5 s while requests run."""
        return live_throughput((await self._log_lines())[-40:], self.backend_id)

    async def stream_completion(self, payload: dict[str, Any]) -> AsyncIterator[CompletionChunk]:
        body = dict(payload)
        body.setdefault("stream", True)
        idx = 0
        async with self._client.stream("POST", f"http://127.0.0.1:{self._port}/v1/chat/completions",
                                       json=body) as r:
            if r.status_code != 200:
                text = (await r.aread()).decode("utf-8", "replace")[:400]
                raise RuntimeError(f"ninfer {r.status_code}: {text}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    return
                try:
                    obj = json.loads(d)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                delta = (choices[0].get("delta") if choices else {}) or {}
                idx += 1
                yield CompletionChunk(token_text=delta.get("content"), index=idx,
                                      finish_reason=(choices[0].get("finish_reason") if choices else None),
                                      usage=obj.get("usage"), timings=obj.get("timings"))

    def tuning_dimensions(self) -> list[TuningDimension]:
        vf = self._verified_flags
        dims = [
            TuningDimension("context_tokens", "Max context", True, "int", 2048, 262144, 1024, None, 4096),
            TuningDimension("kv_k", "KV dtype", True, "enum", None, None, None,
                            ["auto", "f16", "bf16", "q8_0", "fp8"], "auto"),
        ]
        if "--expert-residency" in vf:
            dims.append(TuningDimension("cpu_moe", "Experts host-resident", True, "bool", None, None, None, None, False))
        if "--expert-cache-mib" in vf:
            dims.append(TuningDimension("moe_cache_mib", "Device expert cache (MiB)", True, "int", 0, 65536, 128, None, 0))
        if "--expert-dma-share" in vf:
            dims.append(TuningDimension("expert_dma_share", "GPU share of cache misses", True, "float", 0.0, 1.0, 0.05, None, None))
        if "--expert-host-mib" in vf:
            dims.append(TuningDimension("expert_host_mib", "Pinned host expert budget (MiB)", True, "int", 0, 262144, 256, None, None))
        if "--host-kv-mib" in vf:
            dims.append(TuningDimension("host_kv_mib", "Host KV budget (MiB)", True, "int", 0, 262144, 256, None, None))
        if "--expert-cpu-threads" in vf:
            dims.append(TuningDimension("threads", "CPU expert threads", True, "int", 1, 64, 1, None, None))
        if "--max-concurrency" in vf:
            dims.append(TuningDimension("parallel_slots", "Max concurrency", True, "int", 1, 16, 1, None, 1))
        return dims

    async def parse_metrics(self) -> dict[str, Any]:
        try:
            r = await self._client.get(f"http://127.0.0.1:{self._port}/metrics", timeout=5)
            if r.status_code != 200:
                return {}
            out: dict[str, Any] = {}
            for line in r.text.splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split(" ", 1)
                if len(parts) == 2:
                    try:
                        out.setdefault(parts[0].split("{")[0], []).append(float(parts[1]))
                    except ValueError:
                        pass
            return out
        except httpx.HTTPError:
            return {}
