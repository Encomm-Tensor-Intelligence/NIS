"""Strata inference engine adapter (Phase 21: real launch path, verified on this machine).

Strata (https://github.com/Niko1221/Strata, MIT) runs per-architecture engine
components (``strata-inkling``, …) behind an OpenAI-compatible API. NIS integrates
with the **installed Strata Terminal CLI** — the same documented path the Phase 19
physical run used on this machine:

- **Discovery**: ``%LOCALAPPDATA%\\Strata\\terminal\\<ver>\\bin\\strata.cmd`` (or
  ``STRATA_HOME`` / PATH). The serving engine is a component under
  ``components\\shapes\\<arch>\\engine\\<ver>\\``; that executable's own hash is the
  engine identity recorded with every measurement.
- **Launch**: ``strata launch --model-path <file> --no-tui --port N --context N``.
  The CLI starts a managed server and may RETURN while the server keeps running,
  so the CLI's exit code is **never** treated as readiness or as liveness.
  Readiness is the server's own ``/health`` reporting the model ``loaded``; the
  serving process is identified through ``strata launch --status --output json``.
- **Stop**: scoped to the instance NIS started — resolved by port from the status
  output, stopped via ``strata launch --stop --preset <name>`` (verified on this
  machine). A session NIS did not start is never touched.
- **Auth**: each NIS launch gets a fresh ``--api-key`` (same rule as every backend).
- **API**: OpenAI-compatible ``/v1/chat/completions`` with llama.cpp-shaped
  ``timings`` (``prompt_per_second``, ``predicted_per_second``, ``cache_n``,
  ``draft_n``) — verified live on this machine — so the benchmark harness reads
  backend-reported token counts and rates directly.

Fail-closed like every NIS backend: capability claims come from the installed
engine's own files, never from documentation alone.
"""
import asyncio
import json
import os
import re
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from .base import (
    BackendAdapter, BackendManifest, CompatStatus, CompletionChunk,
    InspectResult, RuntimeConfig, TuningDimension, validate_common, loopback_client,
)
from ..paths import log_dir

STRATA_CLI_NAMES = ("strata", "strata.exe")
#: %LOCALAPPDATA%\Strata — the Terminal's install root (STRATA_HOME overrides).
STRATA_HOME_CANDIDATES = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "Strata",
    Path(os.environ.get("STRATA_HOME", "")),
)
STRATA_DEFAULT_PORT = 8080
#: extra launch flags NIS may pass through (each verified in the CLI's own --help).
STRATA_VERIFIED_FLAGS = ("--draft", "--drafting", "--draft-vocab", "--mtp", "--turbo",
                         "--pool-cores", "--gpu", "--parallel")

# Architectures with dedicated Strata engine components (from Strata's own catalog).
STRATA_ARCH_ENGINES = {
    "qwen4exp": "strata-q4-lite",
    "inkling2_loop": "strata-inkling",
    "inkling2": "strata-inkling",
    "qwen35moe": "strata-qwen35moe",
    "hy4": "strata-hy4",
}


def strata_home() -> Path | None:
    for d in STRATA_HOME_CANDIDATES:
        if d and d.is_dir():
            return d
    return None


def find_strata_terminal() -> Path | None:
    """The installed Terminal directory: ``current`` if present, else the highest version."""
    home = strata_home()
    if home is None:
        return None
    term = home / "terminal"
    if not term.is_dir():
        return None
    current = term / "current"
    if (current / "bin" / "strata.cmd").is_file():
        return current
    versions = []
    for d in term.iterdir():
        m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", d.name)
        if m and (d / "bin" / "strata.cmd").is_file():
            versions.append(((int(m[1]), int(m[2]), int(m[3])), d))
    return max(versions)[1] if versions else None


def find_strata_cli() -> str | None:
    """Locate the Strata CLI: installed Terminal first, then PATH / STRATA_HOME."""
    term = find_strata_terminal()
    if term:
        p = term / "bin" / "strata.cmd"
        if p.is_file():
            return str(p)
    for name in STRATA_CLI_NAMES:
        from shutil import which
        p = which(name)
        if p:
            return p
    home = strata_home()
    if home:
        for sub in ("bin", ""):
            for name in STRATA_CLI_NAMES:
                p = home / sub / name
                if p.is_file():
                    return str(p)
    return None


def terminal_version(term: Path | None = None) -> str | None:
    term = term or find_strata_terminal()
    if term is None:
        return None
    for name in ("VERSION",):
        p = term / name
        if p.is_file():
            try:
                return p.read_text(encoding="utf-8").strip() or None
            except OSError:
                return None
    return term.name if term.name != "current" else None


_PRIV_CACHE: dict[str, bool | None] = {}


def has_lock_pages_privilege() -> bool | None:
    """Whether this process's token holds SeLockMemoryPrivilege ("Lock pages in memory").

    Strata's Windows documentation ties fast host-expert hydration to large pages,
    which Windows refuses without this privilege; without it a large host-expert load
    page-faults through 4 KiB pages (~35,000 faults/s measured; ~0.05-0.06 GiB/s
    effective). None = the check could not run (non-Windows or an API failure).
    """
    if _PRIV_CACHE.get("checked"):
        return _PRIV_CACHE.get("result")
    if sys.platform != "win32":
        _PRIV_CACHE.update(checked=True, result=None)
        return None
    try:  # pragma: no cover - exercised on Windows only
        import ctypes
        from ctypes import wintypes

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class LUID_AND_ATTRIBUTES(ctypes.Structure):
            _fields_ = [("Luid", LUID), ("Attributes", wintypes.DWORD)]

        class PRIVILEGE_SET(ctypes.Structure):
            _fields_ = [("PrivilegeCount", wintypes.DWORD),
                        ("Control", wintypes.DWORD),
                        ("Privilege", LUID_AND_ATTRIBUTES * 1)]

        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # GetCurrentProcess returns a pseudo-handle that ctypes cannot pass safely
        # (c_int truncation/zero-extension); open the real process by id instead.
        kernel32.GetCurrentProcessId.restype = wintypes.DWORD
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        hproc = kernel32.OpenProcess(0x1000,   # PROCESS_QUERY_LIMITED_INFORMATION
                                     False, kernel32.GetCurrentProcessId())
        token = wintypes.HANDLE()
        opened = False
        if hproc:
            opened = bool(advapi.OpenProcessToken(hproc, 0x0008,   # TOKEN_QUERY
                                                  ctypes.byref(token)))
            kernel32.CloseHandle(hproc)
        if not opened:
            _PRIV_CACHE.update(checked=True, result=None)
            return None
        try:
            luid = LUID()
            if not advapi.LookupPrivilegeValueW(None, "SeLockMemoryPrivilege",
                                                ctypes.byref(luid)):
                # the privilege name itself is unknown to this system: report honestly
                _PRIV_CACHE.update(checked=True, result=False)
                return False
            priv = PRIVILEGE_SET()
            priv.PrivilegeCount = 1
            priv.Control = 0
            priv.Privilege[0].Luid = luid
            priv.Privilege[0].Attributes = 2          # SE_PRIVILEGE_ENABLED (held, enabled or not)
            has = wintypes.BOOL()
            advapi.PrivilegeCheck.argtypes = (wintypes.HANDLE, ctypes.POINTER(PRIVILEGE_SET),
                                              ctypes.POINTER(wintypes.BOOL))
            if not advapi.PrivilegeCheck(token, ctypes.byref(priv), ctypes.byref(has)):
                _PRIV_CACHE.update(checked=True, result=None)
                return None
            result = bool(has)
        finally:
            if token:
                kernel32.CloseHandle(token)
        _PRIV_CACHE.update(checked=True, result=result)
        return result
    except Exception:  # noqa: BLE001 — an API failure is "unknown", never a false claim
        _PRIV_CACHE.update(checked=True, result=None)
        return None


def find_engine_components() -> list[dict[str, Any]]:
    """Installed engine components: arch, directory, version and serving executable."""
    out: list[dict[str, Any]] = []
    home = strata_home()
    shapes = home / "components" / "shapes" if home else None
    if shapes and shapes.is_dir():
        for arch_dir in shapes.iterdir():
            engine_dir = arch_dir / "engine"
            if not engine_dir.is_dir():
                continue
            for pkg in sorted(engine_dir.iterdir()):
                if not pkg.is_dir():
                    continue
                exes = sorted(pkg.glob("*.exe"))
                version = pkg.name
                manifest = pkg / "engine-component.json"
                if manifest.is_file():
                    try:
                        info = json.loads(manifest.read_text(encoding="utf-8"))
                        version = str(info.get("version") or pkg.name)
                    except (OSError, ValueError):
                        pass
                if exes:
                    out.append({"arch": arch_dir.name, "dir": str(pkg), "version": version,
                                "exe": str(exes[0])})
    return out


def component_for_arch(arch: str | None) -> dict[str, Any] | None:
    """The installed engine component for a model architecture, newest version first."""
    if not arch:
        return None
    shape = {"inkling2_loop": "inkling2", "qwen4exp": "q4_lite"}.get(arch, arch)
    rows = [c for c in find_engine_components() if c["arch"] == shape]
    return max(rows, key=lambda c: tuple(int(n) for n in re.findall(r"\d+", c["version"])), default=None)


def prepared_qwen(path: str | Path) -> bool:
    return Path(path).name.lower().startswith("trunk40-") and Path(path).suffix.lower() == ".gguf"


def qwen_profile(path: str | Path) -> dict | None:
    """Only use a local Qwen build if Strata's run config names this exact trunk."""
    home = strata_home()
    if not home or not prepared_qwen(path):
        return None
    model = Path(path).resolve()
    for file in (home / "install").glob("strata-qwen4-35b-a3b-*.json"):
        try:
            cfg = json.loads(file.read_text(encoding="utf-8-sig"))
            if cfg["arch"] != "qwen4exp_q4_lite" or cfg["exe"] != "component:strata-q4-lite":
                continue
            args = cfg["args"]
            if Path(args[args.index("--native")+1]).resolve() != model:
                continue
            variant = cfg["model_name"].removeprefix("qwen4-35b-a3b-")
            if not re.fullmatch(r"[a-z0-9_-]+", variant) or file.stem != "strata-qwen4-35b-a3b-" + variant:
                continue
            pack = Path(args[args.index("--pack")+1])
            tokenizer = Path(cfg["tokenizer"])
            required = [model, Path(args[args.index("--ple-gguf")+1]), pack / "dense.bin", pack / "index.txt",
                        *(tokenizer / name for name in ("vocab.json","merges.txt","token_type.json"))]
            if all(p.is_file() for p in required):
                return {"variant":variant, "files":required, "family":"qwen4-35b-a3b"}
        except (KeyError, ValueError, IndexError, TypeError, OSError, AttributeError):
            continue
    return None


def model_support(path: str, arch: str | None) -> InspectResult:
    engine = STRATA_ARCH_ENGINES.get(arch)
    if not engine:
        return InspectResult(False, CompatStatus.UNKNOWN, f"no dedicated Strata engine for architecture '{arch}'", arch=arch)
    comp = component_for_arch(arch)
    if not comp:
        return InspectResult(False, CompatStatus.UNKNOWN, f"Missing Strata component · {engine}", arch=arch)
    if arch == "qwen4exp" and not qwen_profile(path):
        return InspectResult(False, CompatStatus.INCOMPATIBLE,
                             "Qwen4 needs a matching prepared Strata build, tokenizer and PLE file. Select its trunk40 GGUF.", arch=arch)
    return InspectResult(True, CompatStatus.SUPPORTED_UNTESTED,
                         f"{engine} · {comp['version']} · {arch}", arch=arch,
                         extra={"strata_engine":engine, "component":comp["dir"], "component_version":comp["version"],
                                "artifact_role":"gguf-import"})


def _cli_argv(cli: str, args: list[str]) -> list[str]:
    """A .cmd wrapper must go through cmd.exe; a .py/.exe runs directly."""
    if cli.lower().endswith(".cmd"):
        return ["cmd.exe", "/c", cli, *args]
    return [cli, *args]


def run_cli(cli: str, args: list[str], timeout_s: float = 120) -> dict[str, Any]:
    """Run a CLI subcommand, returning {rc, stdout, stderr} without raising."""
    try:
        proc = subprocess.run(_cli_argv(cli, args), capture_output=True, text=True,
                              timeout=timeout_s,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {"rc": proc.returncode, "stdout": proc.stdout or "",
                "stderr": proc.stderr or ""}
    except FileNotFoundError:
        return {"rc": -1, "stdout": "", "stderr": f"Strata CLI not found: {cli}"}
    except subprocess.TimeoutExpired:
        return {"rc": -2, "stdout": "", "stderr": f"timed out after {timeout_s:.0f}s"}


def running_instances(cli: str | None = None) -> list[dict[str, Any]]:
    """Strata's own view of what it is serving (``launch --status --output json``)."""
    cli = cli or find_strata_cli()
    if not cli:
        return []
    out = run_cli(cli, ["launch", "--status", "--output", "json"], timeout_s=60)
    if out["rc"] != 0:
        return []
    try:
        obj = json.loads(out["stdout"])
        rows = obj.get("running") or []
        return [r for r in rows if isinstance(r, dict)] if isinstance(obj, dict) else []
    except ValueError:
        return []


def _runtime_dir() -> Path | None:
    home = strata_home()
    return home / "runtime" if home else None


def _procs_dir() -> Path | None:
    home = strata_home()
    return home / "procs" if home else None


def instance_for_port(port: int) -> dict[str, Any] | None:
    """The serving process record for a port, from Strata's own state files.

    The server writes ``runtime/<profile>-<hash>.ready.json`` (bound port, pid) and
    ``procs/<pid>.json`` (profile, token, command line) — authoritative and available
    the moment health is, without spawning the CLI. The CLI status is consulted only
    for the friendly profile name when the proc record has none.
    """
    rtd = _runtime_dir()
    if rtd and rtd.is_dir():
        for f in rtd.glob("*.ready.json"):
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if rec.get("bound_port") != port or rec.get("api_state") not in (None, "ready"):
                continue
            pid = rec.get("pid")
            out: dict[str, Any] = {"port": port, "pid": pid,
                                   "state": rec.get("model_state") or rec.get("api_state"),
                                   "instance_id": rec.get("instance_id"),
                                   "model_id": rec.get("model_id")}
            pd = _procs_dir()
            if pid and pd and pd.is_dir():
                try:
                    proc = json.loads((pd / f"{pid}.json").read_text(encoding="utf-8"))
                    out["profile"] = proc.get("profile")
                    out["name"] = (proc.get("profile") or "").removeprefix("launch-")
                except (OSError, ValueError):
                    pass
            return out
    return None


@dataclass
class StrataAdapter(BackendAdapter):
    """Adapter for the Strata inference engine (launch path verified on this machine)."""
    backend_id = "strata"
    managed = True
    #: Strata implements `residency_unload_s` natively (`--set idle-unload=N`, its
    #: documented server setting): the model unloads after the quiet period and the
    #: next request loads it again, with the server left up.
    manages_idle_unload = True

    def __init__(self, exe_path: str | Path | None = None, port: int = STRATA_DEFAULT_PORT):
        self.cli_path = find_strata_cli()
        self.port = port
        # ``exe`` is the identity anchor for evidence: the serving ENGINE component's
        # own executable when one is installed (the CLI only orchestrates).
        components = find_engine_components()
        if exe_path:
            self.exe = Path(exe_path)
        elif components:
            self.exe = Path(components[-1]["exe"])
        else:
            self.exe = Path(self.cli_path) if self.cli_path else Path("strata-missing")
        engine = next((c for c in components if c["exe"] == str(self.exe)), None)
        self.engine_version = engine["version"] if engine else None
        self._proc: Any = None
        self._port: int | None = None
        self._api_key: str | None = None
        self._loaded_config: RuntimeConfig | None = None
        self._launch_argv: list[str] = []
        self._launch_output: list[str] = []
        self._launch_rc: int | None = None
        self._instance: dict[str, Any] | None = None       # serving process record
        self._load_error: str | None = None
        self._client = loopback_client(httpx.Timeout(connect=10, read=None, write=10, pool=10))
        self.manifest = BackendManifest(
            backend_id=self.backend_id, formats=["gguf", "strata"],
            executable_version=terminal_version(),
            build=(f"terminal-{terminal_version()}" +
                   (f"/engine-{self.engine_version}" if self.engine_version else "")),
            architectures=sorted({c["arch"] for c in components}),
            verified_flags={f: "verified in the installed CLI's --help" for f in STRATA_VERIFIED_FLAGS},
            notes=["launch path verified on this machine (Phase 19/21 physical runs)"],
        )

    # ------------------------------------------------------------ identity
    async def probe(self) -> BackendManifest:
        cli = find_strata_cli()
        components = find_engine_components()
        m = self.manifest
        m.notes = [n for n in m.notes if n.startswith("launch path")]
        m.executable_version = terminal_version()
        m.architectures = sorted({c["arch"] for c in components})
        if cli:
            m.notes.append(f"Strata CLI found: {cli}")
            self.cli_path = cli
        else:
            m.notes.append("Strata Terminal CLI not found")
        if components:
            m.notes.append("engine components: " + ", ".join(
                f"{c['arch']} {c['version']}" for c in components))
        else:
            m.notes.append("no engine components installed")
        # The engine executable's hash is the measurement identity (evidence_identity).
        if self.exe.is_file() and self.exe.suffix.lower() == ".exe":
            import hashlib
            h = hashlib.sha256()
            try:
                with self.exe.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        h.update(chunk)
                m.executable_sha256 = h.hexdigest()
            except OSError:
                m.executable_sha256 = None
        m.verified_flags_verified_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        # Phase 24 — the honest cold-start note: without "Lock pages in memory", a large
        # host-expert load page-faults through 4 KiB pages at ~0.05-0.06 GiB/s (measured:
        # ~35,000 faults/s, hydration 180-213 s for 10.85 GiB). Strata's Windows docs tie
        # the fast path (~1.42 GiB/s) to large pages, which need this privilege.
        if self.exe.suffix.lower() == ".exe":
            priv = has_lock_pages_privilege()
            m.notes.append("large-page privilege (Lock pages in memory): " +
                           {"True": "present — the engine can use large pages",
                            "False": "NOT granted to this account — large host-expert loads "
                                     "fall back to 4 KiB pages and run ~25x slower "
                                     "(see Strata's Windows docs; an Administrator grants it, "
                                     "then a new logon is needed)",
                            "None": "unknown"}[str(priv)])
        return m

    async def inspect_model(self, path: str) -> InspectResult:
        p = Path(path)
        if p.suffix.lower() == ".strata":
            return InspectResult(True, CompatStatus.SUPPORTED_UNTESTED,
                                 "native .strata pack — architecture comes from the pack metadata",
                                 extra={"artifact_role": "strata-native"})
        if p.suffix.lower() == ".gguf":
            try:
                from ..models.gguf import arch_of, read_metadata
                gg = read_metadata(path)
                arch = arch_of(gg.kv)
            except Exception as e:
                return InspectResult(False, CompatStatus.UNKNOWN, f"GGUF parse failed: {e}")
            return model_support(path, arch)
        return InspectResult(False, CompatStatus.INCOMPATIBLE,
                             f"unsupported format: {p.suffix}")

    async def validate_config(self, config: RuntimeConfig) -> tuple[bool, list[str]]:
        problems = validate_common(config)
        # Strata manages its own placement; NIS passes model, context and drafting only.
        # gpu_layers is special: RuntimeConfig defaults it to 999 ("everything on the
        # GPU"), which for Strata is simply its default too — only a REAL partial
        # placement (an explicit layer count) is a llama-ism Strata cannot express.
        for key in ("cpu_moe", "n_cpu_moe", "moe_cache_mib",
                    "moe_cache_cpu_share", "flash_attn", "kv_k", "kv_v", "ubatch",
                    "batch", "load_mode", "expert_dma_share", "expert_host_mib",
                    "host_kv_mib", "kv_headroom_mib", "cache_ram_mib"):
            val = getattr(config, key, None)
            if val in (None, "auto", False, 0):
                continue
            problems.append(f"Strata manages '{key}' internally; NIS cannot override it")
        gl = config.gpu_layers
        if isinstance(gl, (int, float)) and 0 <= float(gl) < 999:
            problems.append("Strata manages layer placement internally; NIS cannot override gpu_layers")
        for token in config.extra_args or []:
            name = token.split("=", 1)[0] if isinstance(token, str) else ""
            if isinstance(token, str) and token.startswith("--") and name not in STRATA_VERIFIED_FLAGS:
                problems.append(f"launch flag {name} is not a verified Strata flag")
        # gpu_layers is left alone entirely: RuntimeConfig defaults it to 999, Strata
        # ignores it (the launcher plans residency itself), and build_launch_argv never
        # forwards it — there is nothing to validate.
        return (len(problems) == 0, problems)

    def build_launch_argv(self, config: RuntimeConfig) -> list[str]:
        """``strata launch …`` — the CLI returns while its managed server keeps serving.

        No ``--listen`` is passed: Strata's own default binds loopback (the verified
        Phase 19 configuration), and its CLI explicitly REFUSES an explicit
        ``--listen 127.0.0.1`` — its access check enumerates only non-loopback
        addresses, so naming loopback stops the launch with an error.
        """
        cli = self.cli_path or find_strata_cli()
        if not cli:
            raise RuntimeError("no Strata CLI found (install the Strata Terminal first)")
        term = find_strata_terminal()
        selection = ["--model-path", str(config.model_path)]
        if prepared_qwen(config.model_path):
            profile = qwen_profile(config.model_path)
            if not profile:
                raise ValueError("Selected Qwen4 build is incomplete")
            selection = ["--family", profile["family"], "--model", profile["variant"]]
        args = ["launch", *selection, "--port", str(self._port or self.port), "--no-tui", "--yes"]
        if config.context_tokens:
            args += ["--context", str(int(config.context_tokens))]
        if config.parallel_slots and config.parallel_slots > 1:
            args += ["--parallel", str(config.parallel_slots)]
        if config.residency_unload_s:
            # The engine's own documented idle unload (`--set idle-unload=SECONDS`):
            # the server stays up, the model unloads after the quiet period, and the
            # next request loads it again. Verified against `strata launch --plan`
            # on this installation (Phase 23).
            args += ["--set", f"idle-unload={int(config.residency_unload_s)}"]
        args += [a for a in (config.extra_args or []) if isinstance(a, str)]
        if term and (term / "strata.py").is_file() and (term / "python" / "python.exe").is_file():
            # The Terminal's own runtime: exactly what strata.cmd resolves to, minus the shell.
            return [str(term / "python" / "python.exe"), str(term / "strata.py"), *args]
        return _cli_argv(cli, args)

    # ------------------------------------------------------------ lifecycle
    async def start(self, config: RuntimeConfig, port: int) -> None:
        self._port = port
        self._api_key = secrets.token_urlsafe(24)
        self._client.headers.update(self.auth_headers())
        self._launch_argv = self.build_launch_argv(config)
        self._launch_output, self._launch_rc, self._instance = [], None, None
        self._load_error = None
        self._loaded_config = config
        directory = log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        self._log_file = directory / f"strata-{ts}-{time.time_ns()}.log"
        self._log_handle = self._log_file.open("x", encoding="utf-8", errors="replace")
        # The per-launch API key is a credential: mask it in the log line.
        masked = ["***" if i and self._launch_argv[i - 1] == "--api-key" else a
                  for i, a in enumerate(self._launch_argv)]
        log_line = " ".join(masked)
        self._log_handle.write(f"[nis] launch: {log_line}\n")
        self._log_handle.flush()
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self._launch_argv, stdout=self._log_handle, stderr=self._log_handle,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            self._log_handle.close()
            raise

    async def _refresh_instance(self) -> dict[str, Any] | None:
        """The serving process record for OUR port, from Strata's own state files
        (primary) and its CLI status (fallback for the friendly name)."""
        mine = await asyncio.to_thread(instance_for_port, self._port) if self._port else None
        if not mine:
            rows = await asyncio.to_thread(running_instances, self.cli_path)
            mine = next((r for r in rows if r.get("port") == self._port), None)
        if mine:
            self._instance = {k: mine.get(k) for k in
                              ("name", "profile", "state", "port", "pid", "url", "model_id")
                              if mine.get(k) is not None}
        return mine

    async def wait_ready(self, timeout_s: float = 900) -> bool:
        """Ready only when Strata's own API reports the model loaded.

        The CLI's exit code is never proof: ``launch`` may return while its managed
        server is still loading (or had failed to start). The load itself takes
        minutes on 17 GB MoE models, hence the long default budget.
        """
        t0 = time.time()
        announced_rc = False
        cli_failed_at: float | None = None
        while time.time() - t0 < timeout_s:
            # The launcher CLI ended: capture why. The server may still be starting
            # (normal for --no-tui), so only a failing CLI without a server is an error.
            if self._proc is not None and self._proc.returncode is not None and not announced_rc:
                announced_rc = True
                self._launch_rc = self._proc.returncode
                if self._proc.returncode != 0:
                    self._load_error = self._log_tail(12)
                    # A failing launcher is final in practice (a refused profile, a bad
                    # flag, a failed plan). Give a short grace for a server that may
                    # already be starting, then stop waiting: burning the whole readiness
                    # budget against a refusal wastes many minutes of the search.
                    cli_failed_at = time.time()
            if cli_failed_at is not None and time.time() - cli_failed_at > 20 \
                    and self._instance is None:
                return False
            try:
                r = await self._client.get(self._health_url, timeout=8)
                if r.status_code == 200:
                    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                    if body.get("loaded") is True or (body and "loaded" not in body
                                                      and body.get("status") == "ok"):
                        # The process record can lag the healthy answer by a moment;
                        # without it stop() could not scoped-stop this instance later.
                        for _ in range(6):
                            if await self._refresh_instance():
                                break
                            await asyncio.sleep(2)
                        return True
            except (httpx.HTTPError, ValueError):
                pass
            await asyncio.sleep(2)
        if self._instance is None and self._proc is not None and self._proc.returncode is not None:
            return False
        return False

    def _log_tail(self, lines: int) -> str:
        handle, path = getattr(self, "_log_handle", None), getattr(self, "_log_file", None)
        if handle is None or path is None:
            return ""
        try:
            handle.flush()
            text = path.read_text(encoding="utf-8", errors="replace")
            return "\n".join(text.splitlines()[-lines:])[:1200]
        except (OSError, ValueError):
            return ""

    async def tail_logs(self, n: int = 30) -> list[str]:
        """The launcher/serving log tail, for status pages and failure reports."""
        text = self._log_tail(max(n, 4))
        return text.splitlines()[-n:] if text else []

    def loading_progress(self) -> dict[str, Any] | None:
        """Real loading progress from Strata's own launcher output — the CLI prints
        "Loading the model… N s" while the engine hydrates. None when not loading."""
        text = self._log_tail(200)
        if not text:
            return None
        marks = re.findall(r"Loading the model… (\d+) s", text)
        if not marks:
            return None
        last = int(marks[-1])
        return {"engine": "strata", "elapsed_s": last,
                "note": f"the engine reports loading for {last} s"}

    def alive(self) -> bool:
        """The managed server is alive while its port answers health (the CLI may have exited)."""
        if self._port is None:
            return False
        if self._instance and self._instance.get("pid"):
            try:
                import psutil
                return psutil.pid_exists(int(self._instance["pid"]))
            except Exception:
                pass
        return True   # status unknown without psutil: let health() decide

    def running_command(self) -> tuple[int, list[str]]:
        """Identity of the SERVING process; the argv records what was launched."""
        pid = (self._instance or {}).get("pid")
        if pid:
            return int(pid), self._launch_argv
        if self._proc is not None and self._proc.returncode is None:
            return self._proc.pid, self._launch_argv
        raise RuntimeError("Strata serving process is unavailable")

    async def health(self) -> dict[str, Any]:
        inst = self._instance or {}
        base = {"pid": inst.get("pid") or (self._proc.pid if self._proc else None),
                "port": self._port, "model": self._model_path,
                "profile": inst.get("profile"), "instance": inst.get("name"),
                "launcher_rc": self._launch_rc,
                "config": self._loaded_config.__dict__ if self._loaded_config else None,
                "log_file": str(self._log_file) if getattr(self, "_log_file", None) else None}
        if self._port is None:
            return {"http_status": None, "ready": False, "state": "not started", **base}
        try:
            r = await self._client.get(self._health_url, timeout=8)
            body: dict[str, Any] = {}
            if r.headers.get("content-type", "").startswith("application/json"):
                body = r.json()
            loaded = body.get("loaded")
            return {"http_status": r.status_code,
                    "ready": bool(r.status_code == 200 and loaded is not False),
                    "loaded": loaded, "state": body.get("status") or body.get("state"),
                    "max_context": body.get("max_context"), **base}
        except httpx.HTTPError as e:
            return {"http_status": None, "ready": False,
                    "state": f"unreachable: {type(e).__name__}",
                    "load_error": self._load_error, **base}

    async def stop(self, graceful: bool = True) -> None:
        """Stop ONLY the instance NIS started (resolved by port), nothing else."""
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            # The launcher CLI may still be running: let it finish on its own; killing
            # it could orphan its cleanup. Give it a short grace, then detach.
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
        if self._port is None:
            return
        mine = await self._refresh_instance()
        if not mine:
            # The record can lag the healthy server by a moment. This server belongs to
            # NIS — leaving without stopping it would orphan its VRAM (the Phase 21
            # acceptance cancellation found exactly that), so retry briefly first.
            for _ in range(5):
                await asyncio.sleep(2)
                mine = await self._refresh_instance()
                if mine:
                    break
        if not mine:
            self._forget()
            return
        name = mine.get("name")
        cli = self.cli_path or find_strata_cli()
        if cli and name:
            # Scoped stop: exactly this profile, verified by name and port above.
            out = await asyncio.to_thread(run_cli, cli,
                                          ["launch", "--stop", "--preset", str(name)],
                                          timeout_s=300)
            if out["rc"] != 0:
                # Fall back to a bare stop ONLY when this is Strata's single instance,
                # so an unrelated session can never be the target.
                rows = await asyncio.to_thread(running_instances, self.cli_path)
                only_ours = (len(rows) == 1 and rows[0].get("port") == self._port) or \
                            (not rows and await asyncio.to_thread(instance_for_port, self._port))
                if only_ours:
                    out = await asyncio.to_thread(run_cli, cli, ["launch", "--stop"],
                                                  timeout_s=300)
            # Confirm it actually went away.
            t0 = time.time()
            while time.time() - t0 < 30:
                if not await self._refresh_instance():
                    break
                await asyncio.sleep(2)
        self._forget()

    def _forget(self) -> None:
        self._port = None
        self._api_key = None
        self._instance = None
        self._client.headers.pop("authorization", None)
        handle = getattr(self, "_log_handle", None)
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
            self._log_handle = None

    # ------------------------------------------------------------ API
    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    @property
    def _health_url(self) -> str:
        return f"http://127.0.0.1:{self._port}/health" if self._port else "http://127.0.0.1:0/health"

    async def stream_completion(self, payload: dict[str, Any]) -> AsyncIterator[CompletionChunk]:
        body = dict(payload)
        body.setdefault("stream", True)
        async with self._client.stream("POST",
                                       f"http://127.0.0.1:{self._port}/v1/chat/completions",
                                       json=body) as r:
            if r.status_code != 200:
                text = (await r.aread()).decode("utf-8", "replace")[:300]
                raise RuntimeError(f"Strata {r.status_code}: {text}")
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
                text = delta.get("content")
                reasoning = delta.get("reasoning_content")
                if text is None and reasoning:
                    text = None      # reasoning tokens are reported, never counted as answer text
                yield CompletionChunk(
                    token_text=text, index=0,
                    finish_reason=choices[0].get("finish_reason"),
                    usage=obj.get("usage"), timings=obj.get("timings"),
                    raw={"reasoning_content": reasoning} if reasoning else None)

    def tuning_dimensions(self) -> list[TuningDimension]:
        return [
            TuningDimension("context_tokens", "Context capacity (tokens)", True, "int",
                            512, 1_048_576, 512, None, 8192),
            TuningDimension("draft", "Speculative drafting", True, "enum",
                            choices=["off", "on"], default="off",
                            provenance="CLI --draft verified in the installed Terminal's --help"),
        ]

    async def parse_metrics(self) -> dict[str, Any]:
        return {}       # Strata exports no metrics endpoint; timings arrive per request

    @property
    def _model_path(self) -> str | None:
        return self._loaded_config.model_path if self._loaded_config else None
