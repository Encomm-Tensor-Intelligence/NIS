"""llama.cpp backend adapter for pinned build b12631 (CUDA 13.5 x64, Windows).

All capability claims derive from THIS build's --version/--help probe plus live
runtime verification. Fail-closed: a flag that isn't in the probe is never sent.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mmap
import os
import re
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from .base import (
    BackendAdapter, BackendManifest, CompletionChunk, CompatStatus,
    InspectResult, RuntimeConfig, TuningDimension, validate_common, verify_extra_args, loopback_client,
)
from . import procctl
from .placement import parse_llamacpp_log, request_stats
from ..models.gguf import arch_of, architecture_summary, read_metadata, GgufError
from ..paths import log_dir

log = logging.getLogger("nis.llamacpp")

# Last resort, used only when the engine's own library cannot be read. The authoritative
# check is engine_has_arch(): this hand-maintained list has been wrong before (typos, names
# the build does not have) and is kept deliberately short.
FALLBACK_KNOWN_ARCHES = ("llama", "qwen2", "qwen3", "qwen3moe", "gemma", "gemma2", "gemma3", "phi3", "mistral")

# A vision projector (CLIP) ships beside a model and is loaded *with* it; it is never a model.
PROJECTOR_ARCHITECTURES = {"clip"}

KV_TYPES = ("f16", "q8_0", "q4_0")


def _engine_library(exe: Path) -> Path | None:
    for name in ("llama.dll", "libllama.so", "libllama.dylib"):
        candidate = exe.parent / name
        if candidate.is_file():
            return candidate
    return None


_ARCH_NAME = re.compile(r"[a-z0-9_]{2,40}")
_IDENTIFIER_BYTE = re.compile(rb"[A-Za-z0-9_]")


def engine_arch_evidence(exe: Path, arch: str | None) -> str | None:
    """How the installed engine's own library mentions an architecture name.

    llama.cpp keeps its architecture names as plain strings in its core library
    (``LLM_ARCH_NAMES``), so finding the name is direct evidence that the build was
    compiled with that architecture. Verified against the pinned build b12631:
    ``qwen35``, ``lfm3``, ``inkling2_loop`` and ``smallthinker`` are present; obsolete
    or invented names are not.

    Returns one of:

    - ``"builtin"``  the exact name ends a string on its own;
    - ``"embedded"`` the name only ends a longer string (compilers merge such tails;
      ``clip`` is one such case) — suggestive, not certain;
    - ``"absent"``   not found. NOT proof of absence: the search can miss names;
    - ``None``       the engine's library cannot be read at all.
    """
    library = _engine_library(exe)
    if library is None:
        return None
    if not arch:
        return "absent"
    if not _ARCH_NAME.fullmatch(arch):
        return "absent"
    try:
        with open(library, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as view:
            needle = arch.encode("ascii") + b"\x00"
            pos = view.find(needle)
            embedded = False
            while pos != -1:
                if pos == 0 or not _IDENTIFIER_BYTE.match(view[pos - 1:pos]):
                    return "builtin"
                embedded = True
                pos = view.find(needle, pos + 1)
            return "embedded" if embedded else "absent"
    except (OSError, ValueError):
        return None


def engine_has_arch(exe: Path, arch: str | None) -> bool | None:
    """Backward-compatible form of ``engine_arch_evidence`` (positive evidence only)."""
    evidence = engine_arch_evidence(exe, arch)
    return None if evidence is None else evidence == "builtin"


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
        self._log_tail: deque[str] = deque(maxlen=500)   # not "_log_lines": that name is the reader method below
        self._log_file: Path | None = None
        self._log_handle: Any = None
        self._started_at: float | None = None
        self._client = loopback_client(httpx.Timeout(connect=10, read=None, write=10, pool=10))
        self._loaded_config: RuntimeConfig | None = None
        self._model_path: str | None = None
        self._api_key: str | None = None
        # Cache types documented by this exact build (filled by probe()).
        self.kv_types_allowed: tuple[str, ...] = KV_TYPES
        # Runtime-verified upgrades (only set after a successful load)
        self._verified_arches: set[str] = set()
        # Optional evidence store (object with get_json/set_json) so "verified locally"
        # survives restarts and stays bound to the exact executable hash.
        self.evidence: Any = None

    # ------------------------------------------------------------ evidence
    def _evidence_key(self) -> str:
        return f"verified_arches:{self.backend_id}:{self.exe_sha256 or 'unhashed'}"

    def _load_verified_arches(self) -> set[str]:
        if self.evidence is None:
            return set()
        try:
            return set(self.evidence.get_json(self._evidence_key()) or [])
        except Exception:
            return set()

    def note_verified_arch(self, arch: str | None) -> None:
        """Record that this architecture loaded and answered correctly here."""
        if not arch or self.evidence is None:
            return
        known = self._load_verified_arches()
        if arch not in known:
            known.add(arch)
            try:
                self.evidence.set_json(self._evidence_key(), sorted(known))
            except Exception:
                pass

    def arch_verified(self, arch: str | None) -> bool:
        """True when this exact build has loaded this architecture and passed the gate here."""
        if not arch:
            return False
        return arch in self._verified_arches or arch in self._load_verified_arches()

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
        self.kv_types_allowed = self._parse_kv_types(help_text)
        self.manifest.notes = [n for n in self.manifest.notes
                              if not n.startswith("mmproj flag") and not n.startswith("architectures")]
        if "--mmproj" in self.manifest.verified_flags or "mmproj" in help_text:
            self.manifest.notes.append("the engine accepts a vision projector (--mmproj); image input is UNVERIFIED in NIS")
        if _engine_library(self.exe) is not None:
            self.manifest.notes.append("architectures: checked against the installed engine's own library")
        else:
            self.manifest.notes.append("architectures: engine library not readable; using a short fallback list")
        self.manifest.architectures = sorted(self._load_verified_arches())
        return self.manifest

    @staticmethod
    def _parse_kv_types(help_text: str) -> tuple[str, ...]:
        """Cache types this build documents under --cache-type-k (fail-closed)."""
        m = re.search(r"--cache-type-k\s+TYPE\s*\n\s*allowed values:\s*([^\n]+)", help_text)
        if not m:
            return KV_TYPES
        values = tuple(v.strip() for v in m[1].split(",") if v.strip())
        return values or KV_TYPES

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
    def arch_support(self, arch: str | None) -> dict[str, Any]:
        """How well this engine build is known to support an architecture, and why.

        Three levels, strongest first:
        - ``verified``: it has loaded and answered correctly here (recorded, survives restarts);
        - ``builtin``: the exact name is compiled into the installed engine's library;
        - ``embedded``: the name only appears inside a longer string there (suggestive).
        Anything else is ``unlisted``, which means "not found", never "impossible".
        ``builtin_source`` says which evidence was used.
        """
        if not arch:
            return {"level": "unlisted", "builtin_source": None}
        if arch in self._verified_arches or arch in self._load_verified_arches():
            return {"level": "verified", "builtin_source": "runtime verification on this computer"}
        evidence = engine_arch_evidence(self.exe, arch.lower())
        if evidence == "builtin":
            return {"level": "builtin", "builtin_source": "found as its own entry in the installed engine's library"}
        if evidence == "embedded":
            return {"level": "embedded", "builtin_source": "found only inside a longer string of the installed engine's library"}
        if evidence == "absent":
            return {"level": "unlisted", "builtin_source": "not found in the installed engine's library"}
        return {"level": "builtin" if arch.lower() in FALLBACK_KNOWN_ARCHES else "unlisted",
                "builtin_source": "fallback list (engine library not readable)"}

    def arch_supported(self, arch: str | None) -> bool:
        """True only with positive evidence (verified here, or found in the engine library)."""
        return self.arch_support(arch)["level"] in ("builtin", "embedded", "verified")

    async def inspect_model(self, path: str) -> InspectResult:
        from .strata import prepared_qwen
        if prepared_qwen(path):
            return InspectResult(False, CompatStatus.INCOMPATIBLE, "Strata prepared trunk · requires its companion pack and PLE")
        try:
            gg = await asyncio.to_thread(read_metadata, path)
        except GgufError as e:
            return InspectResult(False, CompatStatus.INCOMPATIBLE, f"GGUF parse failed: {e}")
        arch = arch_of(gg.kv)
        summary = architecture_summary(gg.kv)
        if arch.lower() in PROJECTOR_ARCHITECTURES:
            # A CLIP "model" is a vision projector: llama.cpp loads it next to a language
            # model (--mmproj); it cannot hold a conversation by itself.
            return InspectResult(
                False, CompatStatus.INCOMPATIBLE,
                "this file is a vision projector, not a language model: it is used together with a model "
                "for image input, which NIS has not verified. Keep it beside the model it came with.",
                arch=arch, extra={"artifact_role": "mmproj"})
        support = self.arch_support(arch)
        level = support["level"]
        if level == "verified":
            status, reason = CompatStatus.VERIFIED_LOCALLY, (
                f"architecture '{arch}' has loaded and answered correctly on this computer with this engine build")
        elif level == "builtin":
            status, reason = CompatStatus.SUPPORTED_UNTESTED, (
                f"architecture '{arch}' is built into this engine version; not yet run on this computer")
        elif level == "embedded":
            status, reason = CompatStatus.SUPPORTED_UNTESTED, (
                f"architecture '{arch}' appears in this engine version; not yet run on this computer")
        else:
            # Not found is NOT proof of absence: a name stored inside a longer string is
            # missed by the search. Say so instead of claiming the engine cannot run it.
            status, reason = CompatStatus.UNKNOWN, (
                f"architecture '{arch}' was not found by name in the installed engine version; "
                "it may still run — trying it is the only way to know")
        bits = []
        if summary["has_vision"]:
            bits.append("the file also carries vision components; image input is UNVERIFIED and NIS runs it as text-only")
        ctx = summary.get("context_length_train")
        return InspectResult(
            supported=status != CompatStatus.INCOMPATIBLE,
            status=status, reason=reason + ("; " + "; ".join(bits) if bits else ""), arch=arch,
            quant=str(gg.kv.get("general.file_type")),
            context_train=int(ctx) if ctx else None,
            modalities=["text"] + (["vision-unverified"] if summary["has_vision"] else []),
            extra={"summary": summary, "n_tensors": gg.tensor_count, "arch_support": support},
        )

    # --------------------------------------------------------------- config
    async def validate_config(self, config: RuntimeConfig) -> tuple[bool, list[str]]:
        problems: list[str] = validate_common(config)
        from .strata import prepared_qwen
        if prepared_qwen(config.model_path):
            problems.append("Prepared Qwen4 trunks require Strata")
        if not Path(config.model_path).is_file():
            problems.append(f"model file missing: {config.model_path}")
            return (False, problems)
        flags = self.manifest.verified_flags
        wanted = {
            "-c": True, "-ngl": config.gpu_layers is not None, "-t": bool(config.threads),
            "-b": bool(config.batch), "-ub": bool(config.ubatch), "-np": True,
            "-fa": config.flash_attn != "auto", "-ctk": config.kv_k != "auto",
            "-ctv": config.kv_v != "auto", "--cpu-moe": bool(config.cpu_moe),
            "--n-cpu-moe": config.n_cpu_moe is not None,
            "--moe-cache-mib": bool(config.moe_cache_mib),
            "--moe-cache-cpu-share": config.moe_cache_cpu_share is not None and bool(
                config.moe_cache_mib or config.moe_cache_cpu_share),
            "--load-mode": bool(config.load_mode), "--cache-ram": config.cache_ram_mib is not None,
            "--mmproj": bool(config.mmproj_path),
        }
        for flag, requested in wanted.items():
            if requested and flag not in flags:
                problems.append(f"flag {flag} not verified for this build")
        problems += verify_extra_args(config.extra_args, flags)
        if config.kv_k != "auto" and config.kv_k not in self.kv_types_allowed:
            problems.append(f"K cache type '{config.kv_k}' is not supported by this build "
                            f"(auto|{'|'.join(self.kv_types_allowed)})")
        if config.kv_v != "auto" and config.kv_v not in self.kv_types_allowed:
            problems.append(f"V cache type '{config.kv_v}' is not supported by this build "
                            f"(auto|{'|'.join(self.kv_types_allowed)})")
        if config.moe_cache_mib and not (config.cpu_moe or config.n_cpu_moe is not None):
            problems.append("--moe-cache-mib requires CPU-resident experts (--cpu-moe or --n-cpu-moe)")
        if (config.kv_k != "auto" or config.kv_v != "auto") and config.flash_attn == "off":
            problems.append("KV quantization requires flash attention; set flash_attn=on or auto")
        if config.mmproj_path and not Path(config.mmproj_path).is_file():
            problems.append(f"mmproj file missing: {config.mmproj_path}")
        moe_requested = bool(config.cpu_moe or config.n_cpu_moe is not None or config.moe_cache_mib
                             or config.moe_cache_cpu_share)
        if moe_requested:
            try:
                if architecture_summary(read_metadata(config.model_path).kv)["expert_count"] is None:
                    problems.append("this model has no routed experts; --cpu-moe/--n-cpu-moe/--moe-cache-mib do not apply")
            except GgufError:
                pass  # the load will report the unreadable file precisely
        return (len(problems) == 0, problems)

    def build_launch_argv(self, config: RuntimeConfig) -> list[str]:
        argv = [
            str(self.exe),
            "-m", str(Path(config.model_path).resolve()),
            "--host", "127.0.0.1", "--port", str(self._port or 0),
            "-c", str(config.context_tokens),
        ]
        if self._api_key and "--api-key" in self.manifest.verified_flags:
            # Without a key llama-server accepts any local caller and allows all origins.
            argv += ["--api-key", self._api_key]
        if "--no-webui" in self.manifest.verified_flags:
            argv += ["--no-webui"]  # NIS serves its own UI; the engine's web app stays off
        if config.gpu_layers is None:
            pass  # omit -ngl: llama.cpp auto-fits layers to free VRAM (verified b12631).
            # The fitter aborts if -ngl or expert-buffer overrides are also set
            # (common/fit.cpp), so auto-fit must stay free of MoE knobs.
        elif config.gpu_layers == "max" or int(config.gpu_layers) >= 999:
            argv += ["-ngl", "999"]
        else:
            argv += ["-ngl", str(int(config.gpu_layers))]
        if config.flash_attn != "auto" and "-fa" in self.manifest.verified_flags:
            argv += ["-fa", config.flash_attn]
        if config.kv_k != "auto" and "-ctk" in self.manifest.verified_flags:
            argv += ["-ctk", config.kv_k]
        if config.kv_v != "auto" and "-ctv" in self.manifest.verified_flags:
            argv += ["-ctv", config.kv_v]
        if config.threads and "-t" in self.manifest.verified_flags:
            argv += ["-t", str(config.threads)]
        if config.batch and "-b" in self.manifest.verified_flags:
            argv += ["-b", str(config.batch)]
        if config.ubatch and "-ub" in self.manifest.verified_flags:
            argv += ["-ub", str(config.ubatch)]
        if config.parallel_slots and "-np" in self.manifest.verified_flags:
            argv += ["-np", str(config.parallel_slots)]
        if config.cpu_moe and "--cpu-moe" in self.manifest.verified_flags:
            argv += ["--cpu-moe"]
        if config.n_cpu_moe is not None and "--n-cpu-moe" in self.manifest.verified_flags:
            argv += ["--n-cpu-moe", str(config.n_cpu_moe)]
        if config.moe_cache_mib and "--moe-cache-mib" in self.manifest.verified_flags:
            argv += ["--moe-cache-mib", str(config.moe_cache_mib)]
        if (config.moe_cache_cpu_share is not None and (config.moe_cache_mib or config.moe_cache_cpu_share)
                and "--moe-cache-cpu-share" in self.manifest.verified_flags):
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
        # Verbosity 4 makes the engine print its load report — layers offloaded and every
        # buffer size — exactly once. That report is what NIS shows as "actual memory" and
        # what it compares its own estimate against. The default (3) leaves it out, and 5 or
        # above repeats it for a sizing pass with zero sizes. Measured on build b12631.
        if not any(a in ("-lv", "--verbosity") or a.startswith("--verbosity=") for a in argv):
            argv += ["-lv", "4"]
        return argv

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    # ------------------------------------------------------------- lifecycle
    async def start(self, config: RuntimeConfig, port: int) -> None:
        await self.stop(graceful=True)
        self._port = port
        self._api_key = (secrets.token_urlsafe(24) if "--api-key" in self.manifest.verified_flags else None)
        self._client.headers.update(self.auth_headers())
        argv = self.build_launch_argv(config)
        ts = time.strftime("%Y%m%d-%H%M%S")
        directory = log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        self._log_file = directory / f"llamacpp-{ts}-{time.time_ns()}.log"
        self._log_handle = self._log_file.open("x", encoding="utf-8", errors="replace")
        # The per-launch API key is a credential for this process only: never log it.
        mask = self._redactions(argv)
        log.info("starting llama-server: %s", " ".join("***" if hidden else a for a, hidden in zip(argv, mask)))
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=self._log_handle, stderr=asyncio.subprocess.STDOUT,
                creationflags=getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            self._log_handle.close()
            raise
        # Contain the child: if this process dies, the kernel reaps the backend.
        contained = await asyncio.to_thread(procctl.contain, self._proc.pid)
        if not contained:
            log.warning("backend pid %s is not in a kill-on-close job", self._proc.pid)
        self._started_at = time.time()
        self._loaded_config = config
        self._model_path = str(config.model_path)

    @staticmethod
    def _redactions(argv: list[str]) -> list[bool]:
        """Mask the per-launch API key when logging the command line."""
        out = [False] * len(argv)
        for i, token in enumerate(argv[:-1]):
            if token == "--api-key":
                out[i + 1] = True
        return out

    async def wait_ready(self, timeout_s: float = 600) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self._proc is not None and self._proc.returncode is not None:
                log.error("llama-server exited rc=%s; log tail: %s",
                          self._proc.returncode, await self.tail_logs(8))
                return False
            try:
                r = await self._client.get(self._base + "/health")
                if r.status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        return False

    def alive(self) -> bool:
        """True while the supervised process exists (ready or still loading)."""
        return self._proc is not None and self._proc.returncode is None

    def running_command(self):
        import psutil
        if self._proc is None or self._proc.returncode is not None:
            raise RuntimeError("backend process is unavailable")
        return self._proc.pid, psutil.Process(self._proc.pid).cmdline()

    async def health(self) -> dict[str, Any]:
        base = {"pid": self._proc.pid if self._proc else None,
                "returncode": self._proc.returncode if self._proc else None,
                "port": self._port, "model": self._model_path,
                "config": self._loaded_config.__dict__ if self._loaded_config else None,
                "log_file": str(self._log_file) if self._log_file else None,
                "contained": bool(self._proc and procctl.contains(self._proc.pid))}
        if not self.alive():
            return {"http_status": None, "ready": False, "state": "exited", **base}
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
                **base,
            }
        except httpx.HTTPError as e:
            return {"http_status": None, "ready": False,
                    "state": f"unreachable: {type(e).__name__}", **base}

    @property
    def _base(self) -> str:
        return f"http://127.0.0.1:{self._port}" if self._port else "http://127.0.0.1:0"

    async def stop(self, graceful: bool = True) -> None:
        proc, self._proc = self._proc, None
        self._port = None
        self._started_at = None
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()  # Windows: TerminateProcess — the only reliable stop for a stuck loader
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            except ProcessLookupError:
                pass
        if self._log_handle is not None:
            # Keep the handle open only for the process' lifetime: an open handle
            # would otherwise pin the log file for the rest of the session.
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None
        self._api_key = None
        self._client.headers.pop("authorization", None)

    async def tail_logs(self, n: int = 100) -> list[str]:
        if self._log_file and self._log_file.is_file():
            try:
                return await asyncio.to_thread(
                    lambda: self._log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
            except OSError:
                return []
        return list(self._log_tail)[-n:]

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
        return parse_llamacpp_log(lines) if lines else None

    async def request_stats(self) -> dict[str, Any] | None:
        """``prompt eval time = .. ms / N tokens`` / ``eval time = ..`` as the server logs them."""
        return request_stats((await self._log_lines())[-400:], self.backend_id)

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

    # --------------------------------------------------------------- tuning
    def moe_capabilities(self) -> dict[str, Any]:
        """Which MoE expert-execution capabilities THIS build's probe verified — no more.

        Derived only from the ``--help`` probe (fail-closed, like every capability
        claim here): a flag the pinned build does not document is reported absent,
        whatever upstream llama.cpp may support in newer versions. ``strategies``
        mirrors services/performance/moe_plan.py's A–F codes so callers can reason
        about execution modes without importing the planner.
        """
        vf = self.manifest.verified_flags
        cpu_moe = "--cpu-moe" in vf
        cache = "--moe-cache-mib" in vf
        share = "--moe-cache-cpu-share" in vf
        n_cpu = "--n-cpu-moe" in vf
        override = "--override-tensor" in vf or "-ot" in vf
        return {
            "backend": self.backend_id,
            "build": self.manifest.build,
            "provenance": "VERIFIED(--help probe of the installed executable)",
            "flags": {"--cpu-moe": cpu_moe, "--n-cpu-moe": n_cpu,
                      "--moe-cache-mib": cache, "--moe-cache-cpu-share": share,
                      "--override-tensor": override,
                      "--no-op-offload": "--op-offload" in vf,
                      "--load-mode": "--load-mode" in vf},
            "strategies": {
                "A_gpu_resident_experts": True,
                "B_cpu_resident_experts": cpu_moe,
                "C_gpu_expert_streaming": cpu_moe,
                "D_gpu_cache_with_cpu_misses": cache,
                "E_adaptive_hybrid_calibrated": cache,
                # Exact loop-aware placement needs a tensor override: --n-cpu-moe selects
                # the FIRST N layers, which is not the revisited region of a looped model.
                "F_model_specific_looped": override,
            },
            "notes": [
                "flag support is this exact build's, from its own --help: newer upstream "
                "capabilities (docs/moe-cache.md) are adopted only when the probe shows them",
            ],
        }

    def tuning_dimensions(self) -> list[TuningDimension]:
        vf = self.manifest.verified_flags
        dims = [
            TuningDimension("context_tokens", "Context capacity (tokens)", True, "int",
                            512, 1_048_576, 512, None, 8192),
            TuningDimension("gpu_layers", "GPU layers (blank = automatic fit)", True, "int", 0, 999, 1, None, 999),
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
        if "--override-tensor" in vf or "-ot" in vf:
            # Not hand-tuned; it is what model-specific (loop-aware) placement is built on.
            # The search uses it via extra_args, never as a user knob.
            dims.append(TuningDimension("override_tensor", "Tensor overrides (-ot)", True, "bool",
                                        None, None, None, None, False))
        if "--op-offload" in vf:
            # The search uses --no-op-offload via extra_args for looped models: it avoids
            # the scheduler weight-copy defect (issue #32910) at a prompt-processing cost.
            dims.append(TuningDimension("op_offload", "Host op offload", True, "bool",
                                        None, None, None, None, True))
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
            # MoE expert-cache counters: mapped only when the build actually exports
            # them. Absent counters simply never appear — they are never fabricated.
            "llama_moe_cache_hits_total": "moe_cache_hits_total",
            "llama_moe_cache_misses_total": "moe_cache_misses_total",
            "llama_moe_cache_used_mib": "moe_cache_used_mib",
            "llama_moe_cpu_tokens_total": "moe_cpu_share_tokens_total",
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
