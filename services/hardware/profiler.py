"""Hardware profiling: real measurements only, unavailable fields are None.

NVML for NVIDIA fields; psutil + Windows APIs for OS resources. One-shot scan
produces a HardwareReport; the telemetry collector samples continuously.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

import psutil


@dataclass
class GpuInfo:
    index: int
    name: str | None = None
    architecture: str | None = None        # e.g. "Ampere sm_86" if derivable
    driver_version: str | None = None
    cuda_compute_major: int | None = None
    cuda_compute_minor: int | None = None
    vram_total_mib: int | None = None
    vram_free_mib: int | None = None
    vram_used_mib: int | None = None
    pcie_gen: int | None = None
    pcie_link_width: int | None = None
    pcie_link_gen_current: int | None = None
    pcie_link_width_current: int | None = None
    wddm: bool | None = None
    power_limit_w: float | None = None
    cuda_driver_version: str | None = None     # e.g. "13.5": newest CUDA runtime this driver supports


@dataclass
class HardwareReport:
    os_name: str | None = None
    os_version: str | None = None
    os_build: str | None = None
    wddm: bool | None = None
    cpu_model: str | None = None
    cpu_physical_cores: int | None = None
    cpu_logical_cores: int | None = None
    cpu_max_freq_mhz: int | None = None
    cpu_instructions: list[str] = field(default_factory=list)
    numa_nodes: int | None = None
    ram_total_mib: int | None = None
    ram_available_mib: int | None = None
    ram_used_pct: float | None = None           # share of installed RAM in use at scan time
    commit_total_mib: int | None = None
    commit_used_mib: int | None = None
    commit_available_mib: float | None = None   # commit charge still available
    pagefile_total_mib: int | None = None
    ram_modules: list[dict[str, Any]] = field(default_factory=list)   # SMBIOS: capacity, clock, type
    ram_bus_peak_gbps: float | None = None     # estimated peak memory bandwidth (decimal GB/s)
    ram_bus_peak_provenance: str | None = None
    gpus: list[GpuInfo] = field(default_factory=list)
    nvml_version: str | None = None
    cuda_driver_version: str | None = None      # NVML CUDA driver version (e.g. "13.5")
    storage: list[dict[str, Any]] = field(default_factory=list)
    shared_gpu_memory_mib: int | None = None    # Windows shared GPU memory (WDDM)
    errors: list[str] = field(default_factory=list)


_NVML = None


def _get_nvml():
    global _NVML
    if _NVML is False:
        return None
    if _NVML is None:
        try:
            import pynvml
            pynvml.nvmlInit()
            _NVML = pynvml
        except Exception:
            _NVML = False
    return _NVML or None


def _sm_arch(major: int, minor: int) -> str | None:
    known = {(8, 6): "Ampere", (8, 9): "Ada", (8, 0): "Ampere", (7, 5): "Turing",
             (9, 0): "Hopper", (12, 0): "Blackwell", (7, 0): "Volta"}
    name = known.get((major, minor))
    if name:
        return f"{name} sm_{major}{minor}"
    return f"sm_{major}{minor}"


def commit_mib() -> tuple[float | None, float | None]:
    if sys.platform != "win32":
        return None, None
    import ctypes
    from ctypes import wintypes

    class PerformanceInfo(ctypes.Structure):
        _fields_ = ([("size", wintypes.DWORD)]
                    + [(name, ctypes.c_size_t) for name in (
                        "committed", "limit", "peak", "physical", "available", "cache",
                        "kernel", "paged", "nonpaged", "page_size")]
                    + [(name, wintypes.DWORD) for name in ("handles", "processes", "threads")])

    info = PerformanceInfo()
    if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), ctypes.sizeof(info)):
        return info.committed * info.page_size / 1048576, info.limit * info.page_size / 1048576
    return None, None


def probe_gpus() -> tuple[list[GpuInfo], str | None, str | None, list[str]]:
    gpus: list[GpuInfo] = []
    errors: list[str] = []
    nvml = _get_nvml()
    nvml_version = None
    cuda_driver = None
    if nvml is None:
        errors.append("NVML unavailable: no NVIDIA driver or pynvml init failed")
        return gpus, nvml_version, cuda_driver, errors
    try:
        nvml_version = getattr(nvml, "nvmlSystemGetNVMLVersion",
                               getattr(nvml, "nvmlSystemGetNvmlVersion", lambda: None))()
        try:
            v = nvml.nvmlSystemGetCudaDriverVersion()
            cuda_driver = f"{v // 1000}.{(v % 1000) // 10}"
        except Exception:
            pass
        try:
            drv = nvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode()
            driver_version_sys = drv
        except Exception:
            driver_version_sys = None
    except Exception:
        driver_version_sys = None
    try:
        count = nvml.nvmlDeviceGetCount()
    except Exception as e:
        errors.append(f"nvmlDeviceGetCount failed: {e}")
        return gpus, nvml_version, cuda_driver, errors
    for i in range(count):
        try:
            h = nvml.nvmlDeviceGetHandleByIndex(i)
            name = nvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            mem = nvml.nvmlDeviceGetMemoryInfo(h)
            cc = nvml.nvmlDeviceGetCudaComputeCapability(h)
            g = GpuInfo(
                index=i, name=name,
                architecture=_sm_arch(*cc) if cc else None,
                driver_version=driver_version_sys,
                cuda_compute_major=cc[0], cuda_compute_minor=cc[1],
                vram_total_mib=int(mem.total) // (1024 * 1024),
                vram_free_mib=int(mem.free) // (1024 * 1024),
                vram_used_mib=int(mem.used) // (1024 * 1024),
            )
            try:
                pl = nvml.nvmlDeviceGetPowerManagementLimit(h)
                g.power_limit_w = pl / 1000.0
            except Exception:
                pass
            try:
                gen, width = nvml.nvmlDeviceGetMaxPcieLinkGeneration(h), nvml.nvmlDeviceGetMaxPcieLinkWidth(h)
                g.pcie_gen, g.pcie_link_width = int(gen), int(width)
                try:
                    g.pcie_link_width_current = int(nvml.nvmlDeviceGetCurrPcieLinkWidth(h))
                    g.pcie_link_gen_current = int(nvml.nvmlDeviceGetCurrPcieLinkGeneration(h))
                except Exception:
                    pass
            except Exception:
                pass
            if sys.platform == "win32":
                try:
                    g.wddm = nvml.nvmlDeviceGetCurrentDriverModel(h) == nvml.NVML_DRIVER_WDDM
                except Exception:
                    pass
            g.cuda_driver_version = cuda_driver   # system-wide: newest CUDA runtime this driver can run
            gpus.append(g)
        except Exception as e:
            errors.append(f"GPU {i} probe failed: {e}")
    return gpus, nvml_version, cuda_driver, errors


def _win_cpu_instructions() -> list[str]:
    """Instruction-set flags. The OS feature API is primary (no external tools);
    Sysinternals ``coreinfo`` on PATH is an optional, label-preserving fallback."""
    flags: list[str] = list(cpu_features())
    if sys.platform == "win32":
        try:
            out = subprocess.run(["coreinfo", "-f"], capture_output=True, text=True, timeout=10)
            for line in out.stdout.splitlines():
                m = re.match(r"\s*(AVX2|AVX512F|AVX_VNNI|F16C|FMA|SSE4_2)\s*:\s*\*", line, re.I)
                if m:
                    flags.append(m.group(1).lower().replace("avx-512", "avx512f"))
        except Exception:
            pass
    return sorted(set(flags))


def _cpu_model() -> str | None:
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                capture_output=True, text=True, timeout=15,
            ).stdout.strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or None


def scan_storage(paths: list[str] | None = None) -> list[dict[str, Any]]:
    out = []
    roots = paths or ["C:\\", "D:\\", os.path.expanduser("~")]
    seen = set()
    for root in roots:
        try:
            u = psutil.disk_usage(root)
            key = root.upper()[:3]
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "path": root,
                "total_gib": round(u.total / (1024 ** 3), 1),
                "free_gib": round(u.free / (1024 ** 3), 1),
            })
        except Exception:
            continue
    return out


def memory_modules() -> list[dict[str, Any]] | None:
    """Installed RAM modules: capacity and configured clock, from SMBIOS (Windows CIM).

    None when the OS does not report them; an empty list means none were reported.
    """
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "@(Get-CimInstance Win32_PhysicalMemory | ForEach-Object { "
             "'{0}|{1}|{2}' -f $_.Capacity, $_.ConfiguredClockSpeed, $_.SMBIOSMemoryDeviceType }) -join ';'"],
            capture_output=True, text=True, timeout=15)
    except Exception:
        return None
    modules = []
    for item in (out.stdout or "").strip().split(";"):
        parts = item.strip().split("|")
        if len(parts) != 3 or not parts[0].strip().isdigit():
            continue
        try:
            modules.append({"capacity_mib": int(parts[0]) // 1048576,
                            "clock_mhz": int(parts[1]) if parts[1].strip().isdigit() else None,
                            "smbios_type": parts[2].strip() or None})
        except ValueError:
            continue
    return modules


HIGH_CHANNEL_CPUS = re.compile(r"threadripper|epyc|xeon|ryzen\s+9\d{3}|core\s+i?9|w-\d{4}", re.I)


def ram_bus_peak(modules: list[dict[str, Any]] | None, cpu_model: str | None = None
                 ) -> tuple[float | None, str]:
    """Peak system-memory bandwidth in GB/s, estimated from the installed modules.

    Each module is taken to sit on its own channel up to two (four on processors
    known for quad-channel memory); more modules than channels share them. The
    estimate is labeled: it is derived from SMBIOS values, not measured.
    """
    if not modules:
        return None, "UNAVAILABLE(the OS did not report memory modules)"
    clocks = [m["clock_mhz"] for m in modules if m.get("clock_mhz")]
    if not clocks:
        return None, "UNAVAILABLE(the OS did not report a memory clock)"
    max_channels = 4 if HIGH_CHANNEL_CPUS.search(cpu_model or "") else 2
    channels = min(len(modules), max_channels)
    gbps = channels * 8 * max(clocks) / 1000.0
    return round(gbps, 1), (f"ESTIMATED(SMBIOS: {len(modules)} module(s) at {max(clocks)} MT/s, "
                            f"{channels} channel(s) assumed; not measured)")


def scan() -> HardwareReport:
    rep = HardwareReport()
    if sys.platform == "win32":
        rep.os_name = platform.system() + " " + (platform.win32_edition() or "")
        v = sys.getwindowsversion()
        rep.os_version = f"{v.major}.{v.minor}"
        rep.os_build = str(v.build)
    else:
        rep.os_name = platform.system()
        rep.os_version = platform.release()

    gpus, nvml_ver, cuda_drv, errors = probe_gpus()
    rep.gpus = gpus
    rep.nvml_version = nvml_ver
    rep.cuda_driver_version = cuda_drv
    rep.errors.extend(errors)
    rep.wddm = gpus[0].wddm if gpus else None

    p = psutil.cpu_freq()
    rep.cpu_model = _cpu_model()
    rep.cpu_logical_cores = psutil.cpu_count(logical=True)
    rep.cpu_physical_cores = psutil.cpu_count(logical=False)
    rep.cpu_max_freq_mhz = int(p.max) if p and p.max else None
    rep.cpu_instructions = _win_cpu_instructions()
    rep.numa_nodes = None
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "[math]::Round((Get-CimInstance Win32_ComputerSystem).NUMANodeCount)"],
                capture_output=True, text=True, timeout=15)
            rep.numa_nodes = int(out.stdout.strip() or 1)
        except Exception:
            rep.numa_nodes = None

    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    rep.ram_total_mib = int(vm.total // (1024 * 1024))
    rep.ram_available_mib = int(vm.available // (1024 * 1024))
    # How much of the installed memory is in use right now (0-100), and whether the
    # machine is under pressure: these are readings, separate from the installed total.
    rep.ram_used_pct = round(100.0 * (vm.total - vm.available) / vm.total, 1) if vm.total else None
    rep.commit_used_mib, rep.commit_total_mib = commit_mib()
    if rep.commit_total_mib is not None and rep.commit_used_mib is not None:
        rep.commit_available_mib = round(rep.commit_total_mib - rep.commit_used_mib, 1)
    rep.pagefile_total_mib = int((sm.total or 0) // (1024 * 1024))
    # Memory bandwidth input for the performance model (SMBIOS; labeled as an estimate).
    rep.ram_modules = memory_modules() or []
    rep.ram_bus_peak_gbps, rep.ram_bus_peak_provenance = ram_bus_peak(rep.ram_modules, rep.cpu_model)

    rep.storage = scan_storage(fixed_drives())
    return rep


def to_dict(rep: HardwareReport) -> dict[str, Any]:
    return asdict(rep)


def hardware_fingerprint(rep: HardwareReport | dict[str, Any]) -> str:
    """Stable identity of the hardware that determines inference performance.

    Only facts that change when the machine's compute or memory changes are
    hashed. Free/used memory, link state under load, clocks, storage and probe
    errors are excluded on purpose: they differ between two scans of the same
    machine, and a fingerprint that changes on every scan cannot invalidate or
    validate calibration evidence.
    """
    data = asdict(rep) if is_dataclass(rep) and not isinstance(rep, dict) else rep
    gpus = []
    for g in data.get("gpus") or []:
        g = asdict(g) if is_dataclass(g) else g
        gpus.append([
            g.get("name"), g.get("architecture"), g.get("vram_total_mib"),
            g.get("driver_version"), g.get("pcie_gen"), g.get("pcie_link_width"), g.get("wddm"),
        ])
    stable = {
        "v": 1,
        "os": [data.get("os_name"), data.get("os_build")],
        "cpu": [data.get("cpu_model"), data.get("cpu_physical_cores"),
                data.get("cpu_logical_cores"), sorted(data.get("cpu_instructions") or [])],
        "ram_total_mib": data.get("ram_total_mib"),
        "gpus": gpus,
    }
    return "hw-" + hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:16]


def fixed_drives() -> list[str]:
    """Roots of the machine's physical disks (the default storage scan targets)."""
    roots: list[str] = []
    seen: set[str] = set()
    for part in psutil.disk_partitions(all=False):
        key = part.mountpoint.upper()[:3]
        if key not in seen:
            seen.add(key)
            roots.append(part.mountpoint)
    return roots or ["C:\\"]


def cpu_features() -> list[str]:
    """Instruction sets the OS reports for this CPU (no external tools needed).

    ``IsProcessorFeaturePresent`` is authoritative for process-wide policy on
    Windows (xSAVE state is enabled before a feature is reported present).
    """
    if sys.platform != "win32":
        return []
    import ctypes

    features = {
        3: "mmx", 13: "sse3", 36: "ssse3", 37: "sse4.1", 38: "sse4.2", 12: "fma3",
        39: "avx", 40: "avx2", 41: "avx512f",
    }
    try:
        present = ctypes.windll.kernel32.IsProcessorFeaturePresent
    except AttributeError:
        return []
    return [name for flag, name in features.items() if present(flag)]
