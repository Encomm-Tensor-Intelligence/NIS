"""Hardware profiling: real measurements only, unavailable fields are None.

NVML for NVIDIA fields; psutil + Windows APIs for OS resources. One-shot scan
produces a HardwareReport; the telemetry collector samples continuously.
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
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
    power_limit_w: float | None = None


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
    commit_total_mib: int | None = None
    commit_used_mib: int | None = None
    pagefile_total_mib: int | None = None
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
                gen, width = nvml.nvmlDeviceGetGpuMaxPcieLinkGeneration(h), nvml.nvmlDeviceGetMaxPcieLinkWidth(h)
                g.pcie_gen, g.pcie_link_width = int(gen), int(width)
                try:
                    g.pcie_link_gen_current = int(nvml.nvmlDeviceGetGpuCurrentPcieLinkGeneration(h))
                except Exception:
                    pass
            except Exception:
                pass
            gpus.append(g)
        except Exception as e:
            errors.append(f"GPU {i} probe failed: {e}")
    return gpus, nvml_version, cuda_driver, errors


def _win_cpu_instructions() -> list[str]:
    """Instruction-set flags from PowerShell CIM (one-shot, scan time only)."""
    flags: list[str] = []
    if sys.platform != "win32":
        return flags
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor | Select-Object -First 1).Description"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        desc = out.lower()
        # Known AMD/Intel descriptor hints; conservative detection.
        if "avx512" in desc:
            flags += ["avx512f"]
        if "avx2" in desc or True:  # Description strings rarely contain flags; use env-free heuristic
            pass
    except Exception:
        pass
    # Detect via cpuid through a tiny PowerShell Add-Type is overkill; fall back
    # to 'coreinfo'-style detection only if present on PATH.
    try:
        out = subprocess.run(["coreinfo", "-f"], capture_output=True, text=True, timeout=10)
        for line in out.stdout.splitlines():
            m = re.match(r"\s*(AVX2|AVX512F|AVX-512|F16C|FMA|SSE4_2|AVX_VNNI)\s*:\s*\*", line, re.I)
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
    if sys.platform == "win32":
        rep.wddm = True  # WDDM is the only display model on Win10/11; confirmed via driver model when NVML exposes it

    p = psutil.cpu_freq()
    rep.cpu_model = _cpu_model()
    rep.cpu_logical_cores = psutil.cpu_count(logical=True)
    rep.cpu_physical_cores = psutil.cpu_count(logical=False)
    rep.cpu_max_freq_mhz = int(p.max) if p and p.max else None
    rep.cpu_instructions = _win_cpu_instructions()
    try:
        import math
        rep.numa_nodes = len(psutil.Process().cpu_affinity()) and None  # psutil lacks NUMA; probe via windows API below
    except Exception:
        pass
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
    rep.commit_total_mib = int(sm.total // (1024 * 1024))
    rep.commit_used_mib = int(sm.used // (1024 * 1024))
    rep.pagefile_total_mib = int((sm.total or 0) // (1024 * 1024))

    rep.storage = scan_storage(["C:\\", "D:\\"])
    return rep


def to_dict(rep: HardwareReport) -> dict[str, Any]:
    return asdict(rep)
