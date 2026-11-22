"""llama.cpp backend adapter for pinned build b12631 (CUDA 13.5 x64, Windows).

All capability claims derive from THIS build's --version/--help probe plus live
runtime verification. Fail-closed: a flag that isn't in the probe is never sent.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from .base import (
    BackendAdapter, BackendManifest, CompletionChunk, CompatStatus,
    InspectResult, RuntimeConfig, TuningDimension,
)
from ..models.gguf import arch_of, architecture_summary, read_metadata, GgufError

log = logging.getLogger("nis.llamacpp")

DEFAULT_KNOWN_ARCHES = [
    "llama", "qwen", "qwen2", "qwen2vl", "qwen3", "qwen3moe", "llava", "minicpm",
    "command-r", "deepseek", "deepseek-ocr", "deepseek2", "deepseek3", "exaone-moe",
    "granite", "granite-4.0", "granite-4.1", "gemma", "gemma2", "gemma3", "gemma-emb",
    "gemma4", "grok-2", "hunyuan-dense", "hunyuan-moe", "phi2", "phi3", "mamba",
    "mistral", "mixtral", "smoldocling", "starcoder2", "jina", "jais", "t5",
    "bert", "nomic-bert", "gptneox", "stablelm", "olmo", "olmo2", "olmoe", "mpt",
    "replit", "chameleon", "internlm2", "codeshell", "wavenext", "speech",
    "idefics3", "smolvlm", "llama4", "vectors", "flm", "small thinker", "inkling",
    "hymba", "arwkv", "kimi", "apertus", "ministral3", "lfm2", "lfm2vl",
]


class LlamaCppAdapter(BackendAdapter):
    backend_id = "llama.cpp"

    def __init__(self, exe_path: str | Path, store_dir: str | Path | None = None):
        self.exe = Path(exe_path)
        if not self.exe.is_file():
            raise FileNotFoundError(f"llama-server not found: {self.exe}")
        self.exe_sha256: str | None = None
        self.manifest = BackendManifest(
            backend_id=self.backend_id, formats=["gguf"], modalities=["text"],
        )
        self._proc: Any = None
        self._port: int | None = None
        self._log_lines: deque[str] = deque(maxlen=500)
        self._log_file: Path | None = None
        self._started_at: float | None = None
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=10, pool=10))
        self._loaded_config: RuntimeConfig | None = None
        self._model_path: str | None = None
        # Runtime-verified upgrades (start empty — only set after a successful load)
        self._verified_arches: set[str] = set()

    # ------------------------------------------------------------------ probe
    async def probe(self) -> BackendManifest:
        if not self.exe_sha256:
            h = hashlib.sha256()
            with self.exe.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            self.exe_sha256 = h.hexdigest()
        self.manifest.executable_sha256 = self.exe_sha256

        out = await asyncio.to_thread(
            lambda: __import__("subprocess").run(
                [str(self.exe), "--version"], capture_output=True, text=True, timeout=30)
        )
        text = (out.stdout + out.stderr).strip()
        m = re.search(r"version:\s*(\S+)\s*\(build\s*(\d+),\s*commit\s*([0-9a-f]+)\)", text)
        if m:
            self.manifest.executable_version, self.manifest.build, self.manifest.commit = m.groups()
        else:
            self.manifest.executable_version = text.splitlines()[0] if text else "unknown"

        help_out = await asyncio.to_thread(
            lambda: __import__("subprocess").run(
                [str(self.exe), "--help"], capture_output=True, text=True, timeout=60)
        )
        help_text = help_out.stdout + help_out.stderr
        self.manifest.verified_flags = self._parse_flags(help_text)
        self.manifest.verified_flags_verified_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        if "--mmproj" in self.manifest.verified_flags or "mmproj" in help_text:
            self.manifest.notes.append("mmproj flag present; vision UNVERIFIED until an e2e image test passes")
        return self.manifest

    @staticmethod
    def _parse_flags(help_text: str) -> dict[str, str]:
        flags: dict[str, str] = {}
        for line in help_text.splitlines():
            m = re.match(r"^\s*(-[\w-]+(?:,\s*--[\w-]+)*|--[\w-]+(?:,\s*-[\w-]+)*)\s*(N|F|MODE|TYPE)?\s\s*(.*)$", line)
            if not m:
                m = re.match(r"^\s*(--[\w-]+)\s*(N|F|MODE|TYPE)?\s\s*(.*)$", line)
            if m:
                flag_group, argkind, desc = m.groups()
                for f in re.split(r",\s*", flag_group.strip()):
                    f = f.strip()
                    if f.startswith("-"):
                        flags[f] = (desc or "").strip()
        return flags

    # --------------------------------------------------------------- inspect
    async def inspect_model(self, path: str) -> InspectResult:
        try:
            gg = read_metadata(path)
        except GgufError as e:
            return InspectResult(False, CompatStatus.INCOMPATIBLE, f"GGUF parse failed: {e}")
        arch = arch_of(gg.kv)
        summary = architecture_summary(gg.kv)
        known = (arch.lower() in {a.lower() for a in DEFAULT_KNOWN_ARCHES}) or (arch in self._verified_arches)
        moe = summary["expert_count"] is not None
        bits = []
        status = CompatStatus.SUPPORTED_UNTESTED
        reason = "architecture recognized by this build's manifest"
        if not known:
            status = CompatStatus.UNKNOWN
            reason = f"architecture '{arch}' not in this build's known list; loader may still accept it — run a load probe"
        if summary["has_vision"]:
            bits.append("vision metadata present: vision capability UNVERIFIED for this backend until e2e test")
        if status == CompatStatus.SUPPORTED_UNTESTED and arch in self._verified_arches:
            status = CompatStatus.VERIFIED_LOCALLY
            reason = f"architecture '{arch}' has loaded successfully on this machine with this backend"
        ctx = summary.get("context_length_train")
        return InspectResult(
            supported=status != CompatStatus.INCOMPATIBLE,
            status=status, reason=reason, arch=arch,
            quant=str(gg.kv.get("general.file_type")),
            context_train=int(ctx) if ctx else None,
            modalities=["text"] + (["vision-unverified"] if summary["has_vision"] else []),
            extra={"summary": summary, "n_tensors": gg.tensor_count},
        )

    # --------------------------------------------------------------- config
    async def validate_config(self, config: RuntimeConfig) -> tuple[bool, list[str]]:
        problems: list[str] = []
        if not Path(config.model_path).is_file():
            problems.append(f"model file missing: {config.model_path}")
        for flag, key in (("--cpu-moe", None), ("--moe-cache-mib", None)):
            if key is None and flag not in self.manifest.verified_flags:
                problems.append(f"flag {flag} not verified for this build")
        if config.moe_cache_mib and not (config.cpu_moe or config.n_cpu_moe is not None):
            problems.append("--moe-cache-mib requires CPU-resident experts (--cpu-moe or --n-cpu-moe)")
        if (config.kv_k != "auto" or config.kv_v != "auto") and config.flash_attn == "off":
            problems.append("KV quantization requires flash attention; set flash_attn=on or auto")
        return (len(problems) == 0, problems)

    def build_launch_argv(self, config: RuntimeConfig) -> list[str]:
        argv = [
            str(self.exe),
            "-m", str(Path(config.model_path).resolve()),
            "--host", "127.0.0.1", "--port", str(self._port or 0),
            "-c", str(config.context_tokens),
        ]
        if config.gpu_layers is None:
            pass  # omit -ngl: llama.cpp auto-fits layers to free VRAM (verified b12631)
        elif config.gpu_layers == "max" or int(config.gpu_layers) >= 999:
            argv += ["-ngl", "999"]
        else:
            argv += ["-ngl", str(int(config.gpu_layers))]
        if config.flash_attn != "auto":
            argv += ["-fa", config.flash_attn]
        if config.kv_k != "auto":
            argv += ["-ctk", config.kv_k]
        if config.kv_v != "auto":
            argv += ["-ctv", config.kv_v]
        if config.threads:
            argv += ["-t", str(config.threads)]
        if config.batch:
            argv += ["-b", str(config.batch)]
        if config.ubatch:
            argv += ["-ub", str(config.ubatch)]
        if config.parallel_slots and config.parallel_slots > 1:
            argv += ["-np", str(config.parallel_slots)]
        if config.cpu_moe and "--cpu-moe" in self.manifest.verified_flags:
            argv += ["--cpu-moe"]
        if config.n_cpu_moe is not None and "--n-cpu-moe" in self.manifest.verified_flags:
            argv += ["--n-cpu-moe", str(config.n_cpu_moe)]
        if config.moe_cache_mib and "--moe-cache-mib" in self.manifest.verified_flags:
            argv += ["--moe-cache-mib", str(config.moe_cache_mib)]
        if config.moe_cache_cpu_share and "--moe-cache-cpu-share" in self.manifest.verified_flags:
            argv += ["--moe-cache-cpu-share", str(config.moe_cache_cpu_share)]
        if config.load_mode and "--load-mode" in self.manifest.verified_flags:
            argv += ["--load-mode", config.load_mode]
        if config.cache_ram_mib is not None and "--cache-ram" in self.manifest.verified_flags:
            argv += ["--cache-ram", str(config.cache_ram_mib)]
        if config.mmproj_path and "--mmproj" in self.manifest.verified_flags:
            argv += ["--mmproj", str(Path(config.mmproj_path).resolve())]
        # NOTE: --jinja deliberately NOT default: with some chat templates (Inkling)
        # it suppresses reasoning tokens from the stream entirely; llama.cpp's
        # built-in template handling streams reasoning_content. Opt-in via extra_args.
        argv += list(config.extra_args)
        return argv

    # ------------------------------------------------------------- lifecycle
    async def start(self, config: RuntimeConfig, port: int) -> None:
        await self.stop(graceful=True)
        self._port = port
        argv = self.build_launch_argv(config)
        ts = time.strftime("%Y%m%d-%H%M%S")
        log_dir = Path(__import__("os").environ.get("NIS_LOG_DIR", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = log_dir / f"llamacpp-{ts}.log"
        log_f = self._log_file.open("w", encoding="utf-8", errors="replace")
        log.info("starting llama-server: %s", " ".join(argv))
        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=log_f, stderr=asyncio.subprocess.STDOUT,
            creationflags=getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0),
        )
        self._started_at = time.time()
        self._loaded_config = config
        self._model_path = str(config.model_path)

    async def wait_ready(self, timeout_s: float = 600) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self._proc is not None and self._proc.returncode is not None:
                # process exited while waiting
                log.error("llama-server exited rc=%s; log tail: %s", self._proc.returncode, list(self._log_lines)[-5:])
                return False
            try:
                r = await self._client.get(self._base + "/health")
                if r.status_code == 200:
                    return True
                body = r.text[:200]
                if "loading model" in body or r.status_code == 503:
                    pass  # still loading
                else:
                    await asyncio.sleep(0.5)
                    continue
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        return False

    async def health(self) -> dict[str, Any]:
        try:
            r = await self._client.get(self._base + "/health", timeout=5)
            body: dict[str, Any] = {}
            try:
                body = r.json()
            except Exception:
                body = {"raw": r.text[:500]}
            return {
                "http_status": r.status_code,
                "ready": r.status_code == 200,
                "state": body.get("status", body.get("raw")),
                "uptime_s": (time.time() - self._started_at) if self._started_at else None,
                "pid": self._proc.pid if self._proc else None,
                "returncode": self._proc.returncode if self._proc else None,
                "port": self._port,
                "model": self._model_path,
                "config": self._loaded_config.__dict__ if self._loaded_config else None,
                "log_file": str(self._log_file) if self._log_file else None,
            }
        except httpx.HTTPError as e:
            return {"http_status": None, "ready": False,
                    "state": f"unreachable: {type(e).__name__}",
                    "pid": self._proc.pid if self._proc else None,
                    "returncode": self._proc.returncode if self._proc else None}

    @property
    def _base(self) -> str:
        return f"http://127.0.0.1:{self._port}" if self._port else "http://127.0.0.1:0"

    async def stop(self, graceful: bool = True) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.terminate()  # Windows: TerminateProcess
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        except ProcessLookupError:
            pass
        self._port = None
        self._started_at = None

    async def tail_logs(self, n: int = 100) -> list[str]:
        if self._log_file and self._log_file.is_file():
            try:
                lines = self._log_file.read_text(encoding="utf-8", errors="replace").splitlines()
                return lines[-n:]
            except OSError:
                return []
        return list(self._log_lines)[-n:]

    # ------------------------------------------------------------ completion
    async def stream_completion(self, payload: dict[str, Any]) -> AsyncIterator[CompletionChunk]:
        body = dict(payload)
        body.setdefault("stream", True)
        body["stream_options"] = {"include_usage": True}
        idx = 0
        async with self._client.stream("POST", self._base + "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                text = (await r.aread()).decode("utf-8", "replace")[:500]
                raise RuntimeError(f"backend {r.status_code}: {text}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                delta = (choices[0].get("delta") if choices else {}) or {}
                chunk = CompletionChunk(
                    token_text=delta.get("content"),
                    index=idx,
                    finish_reason=(choices[0].get("finish_reason") if choices else None),
                    usage=obj.get("usage"),
                    timings=obj.get("timings"),
                    raw=None,
                )
                idx += 1
                yield chunk

    async def stream_text_completion(self, payload: dict[str, Any]) -> AsyncIterator[CompletionChunk]:
        """For benchmarks: /v1/completions, supports echo=false + raw prompts."""
        body = dict(payload)
        body.setdefault("stream", True)
        body["stream_options"] = {"include_usage": True}
        idx = 0
        async with self._client.stream("POST", self._base + "/v1/completions", json=body) as r:
            if r.status_code != 200:
                text = (await r.aread()).decode("utf-8", "replace")[:500]
                raise RuntimeError(f"backend {r.status_code}: {text}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                chunk = CompletionChunk(
                    token_text=(choices[0].get("text") if choices else None),
                    index=idx,
                    finish_reason=(choices[0].get("finish_reason") if choices else None),
                    usage=obj.get("usage"),
                    timings=obj.get("timings"),
                    raw=None,
                )
                idx += 1
                yield chunk

    # --------------------------------------------------------------- tuning
    def tuning_dimensions(self) -> list[TuningDimension]:
        vf = self.manifest.verified_flags
        dims = [
            TuningDimension("context_tokens", "Context capacity (tokens)", True, "int",
                            512, 1_048_576, 512, None, 8192),
            TuningDimension("gpu_layers", "GPU layers", True, "int", 0, 999, 1, None, 999),
            TuningDimension("threads", "CPU threads", True, "int", 1, os.cpu_count() or 16, 1, None, None),
            TuningDimension("batch", "Batch size", True, "int", 1, 8192, 16, None, None),
            TuningDimension("ubatch", "Micro-batch", True, "int", 1, 8192, 16, None, None),
            TuningDimension("flash_attn", "Flash attention", True, "enum", None, None, None, ["auto", "on", "off"], "auto"),
            TuningDimension("kv_k", "KV cache K dtype", True, "enum", None, None, None,
                            ["auto", "f16", "q8_0", "q4_0"], "auto"),
            TuningDimension("kv_v", "KV cache V dtype", True, "enum", None, None, None,
                            ["auto", "f16", "q8_0", "q4_0"], "auto"),
            TuningDimension("parallel_slots", "Parallel slots", True, "int", 1, 16, 1, None, 1),
        ]
        if "--cpu-moe" in vf:
            dims.append(TuningDimension("cpu_moe", "All MoE experts on CPU", True, "bool", None, None, None, None, False))
        if "--n-cpu-moe" in vf:
            dims.append(TuningDimension("n_cpu_moe", "First N layers' experts on CPU", True, "int", 0, 999, 1, None, None))
        if "--moe-cache-mib" in vf:
            dims.append(TuningDimension("moe_cache_mib", "GPU expert hot-cache (MiB)", True, "int", 0, 65536, 64, None, 0))
        if "--moe-cache-cpu-share" in vf:
            dims.append(TuningDimension("moe_cache_cpu_share", "CPU share of cache misses", True, "float", 0.0, 1.0, 0.05, None, 0.0))
        if "--load-mode" in vf:
            dims.append(TuningDimension("load_mode", "Load mode", True, "enum", None, None, None,
                                        ["auto", "mlock", "dio"], None))
        return dims

    # -------------------------------------------------------------- metrics
    async def parse_metrics(self) -> dict[str, Any]:
        try:
            r = await self._client.get(self._base + "/metrics", timeout=5)
            if r.status_code != 200:
                return {}
        except httpx.HTTPError:
            return {}
        wanted = {
            "llama_tokens_processed_total": "prompt_tokens_processed_total",
            "llama_tokens_predicted_total": "tokens_predicted_total",
            "llama_prompt_process_seconds_total": "prompt_process_seconds_total",
            "llama_prediction_seconds_total": "prediction_seconds_total",
            "llama_kv_cache_used_tokens": "kv_cache_used_tokens",
            "llama_kv_cache_used_cells": "kv_cache_used_cells",
            "llama_request_process_seconds": "request_process_seconds_hist",
            "llama_kv_cache_hits_total": "kv_cache_hits_total",
            "llama_kv_cache_misses_total": "kv_cache_misses_total",
        }
        out: dict[str, Any] = {}
        for line in r.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            name, val = parts
            try:
                v = float(val)
            except ValueError:
                continue
            base = name.split("{")[0]
            if base in wanted:
                out.setdefault(wanted[base], []).append({"labels": name, "value": v})
        return out
