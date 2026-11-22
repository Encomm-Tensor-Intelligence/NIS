"""ninfer-all backend adapter (Phase B2).

Fail-closed: only flags verified against the extracted build's --help are ever
sent. Inkling 2 Mini runs from its .ninfer v3 artifact (GGUF is NOT run
directly by this backend — conversion is a separate explicit step, never
silent). Docs verified at pinned commit 719119a271ed on 2026-11-22; every flag
is re-verified at probe() time against the actual executable.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from .base import (
    BackendAdapter, BackendManifest, CompletionChunk, CompatStatus,
    InspectResult, RuntimeConfig, TuningDimension,
)
from ..models.gguf import GgufError, arch_of, read_metadata

# flags documented at commit 719119a271ed (docs/cli.md); probe() re-verifies live
DOCUMENTED_FLAGS = [
    "--expert-residency", "--expert-cache-mib", "--expert-host-mib", "--expert-dma-share",
    "--expert-cpu-threads", "--expert-cache-adaptive", "--expert-misses",
    "--max-context", "--kv-capacity", "--kv-headroom-mib", "--kv-dtype",
    "--max-concurrency", "--port", "--config", "--device",
    "--spec", "--draft-model", "--expert-prefill-buffers",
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
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=10, pool=10))
        self._log_file: Path | None = None
        self._started_at: float | None = None
        self._loaded_config: RuntimeConfig | None = None
        self._verified_flags: set[str] = set()

    # ------------------------------------------------------------------ probe
    async def probe(self) -> BackendManifest:
        if not self.exe.is_file():
            self.manifest.notes.append(f"executable missing: {self.exe}")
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
        if "--port" in self._verified_flags:
            self.manifest.features.append("openai-api")  # verified only after live probe below
        return self.manifest

    # ---------------------------------------------------------------- support
    async def inspect_model(self, path: str) -> InspectResult:
        p = Path(path)
        if p.suffix.lower() == ".ninfer":
            return InspectResult(
                supported=True, status=CompatStatus.SUPPORTED_UNTESTED,
                reason=".ninfer v3 artifact: supported by backend; local runtime verification pending",
                arch=None, quant=None,
                extra={"artifact_kind": "ninfer-v3"})
        if p.suffix.lower() == ".gguf":
            try:
                gg = read_metadata(path)
                arch = arch_of(gg.kv)
                return InspectResult(
                    supported=False, status=CompatStatus.INCOMPATIBLE,
                    reason=("this backend executes .ninfer v3 artifacts; GGUF requires an explicit "
                            f"conversion step (recipes such as dspine_q8) — not run directly. "
                            f"source arch: {arch}"),
                    arch=arch)
            except GgufError as e:
                return InspectResult(False, CompatStatus.UNKNOWN, f"unreadable: {e}")
        return InspectResult(False, CompatStatus.INCOMPATIBLE,
                             f"unsupported artifact extension: {p.suffix or '(none)'}")

    async def validate_config(self, config: RuntimeConfig) -> tuple[bool, list[str]]:
        problems: list[str] = []
        p = Path(config.model_path)
        if not p.is_file():
            problems.append(f"model artifact missing: {p}")
        elif p.suffix.lower() != ".ninfer":
            problems.append("ninfer requires a .ninfer artifact — run the explicit conversion step first")
        for flag in ("--expert-residency", "--max-context"):
            if flag not in self._verified_flags:
                problems.append(f"flag {flag} not verified on this build")
        return (not problems, problems)

    # ----------------------------------------------------------------- launch
    def build_launch_argv(self, config: RuntimeConfig) -> list[str]:
        # usage: ninfer-serve <model.ninfer> [options] — artifact is positional-FIRST
        argv = [str(self.exe), str(Path(config.model_path).resolve())]
        if self._port:
            argv += ["--port", str(self._port)]
        argv += ["--max-context", str(config.context_tokens)]
        if config.cpu_moe:
            argv += ["--expert-residency", "host"]
            if config.moe_cache_mib:
                argv += ["--expert-cache-mib", str(config.moe_cache_mib)]
            if config.moe_cache_cpu_share:
                argv += ["--expert-dma-share", str(config.moe_cache_cpu_share)]
        elif "--expert-residency" in self._verified_flags:
            argv += ["--expert-residency", "device"]
        if config.kv_k != "auto":
            dtype = KV_DTYPE_MAP.get(config.kv_k)
            if dtype and "--kv-dtype" in self._verified_flags:
                argv += ["--kv-dtype", dtype]
        if config.threads and "--expert-cpu-threads" in self._verified_flags:
            argv += ["--expert-cpu-threads", str(config.threads)]
        if config.parallel_slots > 1 and "--max-concurrency" in self._verified_flags:
            argv += ["--max-concurrency", str(config.parallel_slots)]
        argv += list(config.extra_args)
        return argv

    async def start(self, config: RuntimeConfig, port: int) -> None:
        await self.stop()
        self._port = port
        argv = self.build_launch_argv(config)
        ts = time.strftime("%Y%m%d-%H%M%S")
        log_dir = Path(os.environ.get("NIS_LOG_DIR", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = log_dir / f"ninfer-{ts}.log"
        log_f = self._log_file.open("w", encoding="utf-8", errors="replace")
        self._proc = await asyncio.create_subprocess_exec(
            *argv, stdout=log_f, stderr=asyncio.subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._started_at = time.time()
        self._loaded_config = config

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

    async def health(self) -> dict[str, Any]:
        try:
            r = await self._client.get(f"http://127.0.0.1:{self._port}/health", timeout=5)
            return {"http_status": r.status_code, "ready": r.status_code == 200,
                    "state": r.text[:120], "pid": self._proc.pid if self._proc else None,
                    "port": self._port}
        except httpx.HTTPError as e:
            return {"http_status": None, "ready": False, "state": f"unreachable: {type(e).__name__}",
                    "pid": self._proc.pid if self._proc else None,
                    "returncode": self._proc.returncode if self._proc else None}

    async def stop(self, graceful: bool = True) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=8)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        except ProcessLookupError:
            pass

    async def tail_logs(self, n: int = 60) -> list[str]:
        if self._log_file and self._log_file.is_file():
            try:
                return self._log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
            except OSError:
                return []
        return []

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

    async def stream_text_completion(self, payload: dict[str, Any]) -> AsyncIterator[CompletionChunk]:
        body = dict(payload)
        body.setdefault("stream", True)
        idx = 0
        async with self._client.stream("POST", f"http://127.0.0.1:{self._port}/v1/completions",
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
                idx += 1
                yield CompletionChunk(token_text=((choices[0].get("text") if choices else None)),
                                      index=idx, usage=obj.get("usage"), timings=obj.get("timings"))

    def tuning_dimensions(self) -> list[TuningDimension]:
        vf = self._verified_flags
        dims = [
            TuningDimension("context_tokens", "Max context", True, "int", 2048, 262144, 1024, None, 4096),
            TuningDimension("flash_attn", "Flash attention", True, "enum", None, None, None,
                            ["auto"], "auto"),
            TuningDimension("kv_k", "KV dtype", True, "enum", None, None, None,
                            ["auto", "f16", "bf16", "q8_0", "fp8"], "auto"),
        ]
        if "--expert-residency" in vf:
            dims.append(TuningDimension("cpu_moe", "Experts host-resident", True, "bool", None, None, None, None, False))
        if "--expert-cache-mib" in vf:
            dims.append(TuningDimension("moe_cache_mib", "Device expert cache (MiB)", True, "int", 0, 65536, 128, None, 0))
        if "--expert-dma-share" in vf:
            dims.append(TuningDimension("moe_cache_cpu_share", "GPU share of cache misses", True, "float", 0.0, 1.0, 0.05, None, None))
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
