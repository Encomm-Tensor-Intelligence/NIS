"""Live telemetry collector: NVML + psutil sampling with provenance + freshness.

Ring buffers (capped) per signal; WS broadcast payloads carry sample timestamp,
unit, source, and status. Every unavailable sensor is null + reason — never 0.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import deque
from typing import Any

import psutil

from ..hardware.profiler import _get_nvml, commit_mib

log = logging.getLogger("nis.telemetry")

MAX_POINTS = 3600  # 30 min @ 500ms for main loop signals


class Signal:
    __slots__ = ("name", "unit", "source", "buf", "last", "last_ts", "status")

    def __init__(self, name: str, unit: str, source: str):
        self.name, self.unit, self.source = name, unit, source
        self.buf: deque[tuple[float, float]] = deque(maxlen=MAX_POINTS)
        self.last: float | None = None
        self.last_ts: float | None = None
        self.status = "unavailable"

    def push(self, t: float, v: float) -> None:
        self.buf.append((t, v))
        self.last, self.last_ts = v, t
        self.status = "live"

    def mark_unavailable(self, reason: str | None = None) -> None:
        self.status = "unavailable"
        self.last = None
        if reason:
            self.status = f"unavailable: {reason}"

    def snapshot(self) -> dict[str, Any]:
        return {
            "name": self.name, "unit": self.unit, "source": self.source,
            "value": self.last, "timestamp": self.last_ts,
            "status": self.status,
            "series": list(self.buf)[-120:],  # last 60s at 500ms
        }


class TelemetryCollector:
    def __init__(self, interval_s: float = 0.5):
        self.interval = interval_s
        self.signals: dict[str, Signal] = {}
        self._task: asyncio.Task | None = None
        self._subscribers: list[asyncio.Queue] = []
        self._proc = psutil.Process()
        self._net_base = psutil.net_io_counters()
        self._run_start = time.time()
        for name, unit, src in [
            ("gpu_util", "%", "nvml"),
            ("gpu_mem_bandwidth_util", "%", "nvml"),
            ("gpu_vram_used_mib", "MiB", "nvml"),
            ("gpu_vram_free_mib", "MiB", "nvml"),
            ("gpu_vram_total_mib", "MiB", "nvml"),
            ("gpu_shared_mem_used_mib", "MiB", "nvml"),
            ("gpu_temp_c", "C", "nvml"),
            ("gpu_power_w", "W", "nvml"),
            ("gpu_clock_mhz", "MHz", "nvml"),
            ("pcie_rx_mib_s", "MiB/s", "nvml"),
            ("pcie_tx_mib_s", "MiB/s", "nvml"),
            ("cpu_util", "%", "psutil"),
            ("ram_used_mib", "MiB", "psutil"),
            ("ram_available_mib", "MiB", "psutil"),
            ("commit_used_mib", "MiB", "os"),
            ("commit_total_mib", "MiB", "os"),
            ("backend_ram_mib", "MiB", "psutil"),
            ("backend_commit_mib", "MiB", "psutil"),
            ("proc_ram_mib", "MiB", "psutil"),
            ("disk_read_mib_s", "MiB/s", "psutil"),
            ("disk_write_mib_s", "MiB/s", "psutil"),
        ]:
            self.signals[name] = Signal(name, unit, src)
        self._backend_pid: int | None = None
        self._disk_base = psutil.disk_io_counters()
        self._disk_ts = time.time()
        self.per_core_util: list[float] | None = None
        # psutil's first cpu_percent(None) call is a baseline that would read as a fake 0%.
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_event_loop().create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                payload = await asyncio.to_thread(self.sample)
                self._broadcast(payload)
            except Exception as e:
                log.warning("telemetry sample failed: %s", e)
            await asyncio.sleep(self.interval)

    def set_backend_pid(self, pid: int | None) -> None:
        self._backend_pid = pid
        if pid is None:
            self.signals["backend_ram_mib"].mark_unavailable("no active backend")
            self.signals["backend_commit_mib"].mark_unavailable("no active backend")

    def sample(self) -> dict[str, Any]:
        t = time.time()
        nvml = _get_nvml()
        if nvml is not None:
            try:
                h = nvml.nvmlDeviceGetHandleByIndex(0)
                util = nvml.nvmlDeviceGetUtilizationRates(h)
                self.signals["gpu_util"].push(t, float(util.gpu))
                self.signals["gpu_mem_bandwidth_util"].push(t, float(util.memory))
                mem = nvml.nvmlDeviceGetMemoryInfo(h)
                self.signals["gpu_vram_used_mib"].push(t, mem.used / 1048576)
                self.signals["gpu_vram_free_mib"].push(t, mem.free / 1048576)
                self.signals["gpu_vram_total_mib"].push(t, mem.total / 1048576)
                self.signals["gpu_shared_mem_used_mib"].mark_unavailable("requires WDDM non-local segment counters")
                try:
                    self.signals["pcie_rx_mib_s"].push(
                        t, nvml.nvmlDeviceGetPcieThroughput(h, nvml.NVML_PCIE_UTIL_RX) / 1024.0)
                    self.signals["pcie_tx_mib_s"].push(
                        t, nvml.nvmlDeviceGetPcieThroughput(h, nvml.NVML_PCIE_UTIL_TX) / 1024.0)
                except Exception:
                    for n in ("pcie_rx_mib_s", "pcie_tx_mib_s"):
                        self.signals[n].mark_unavailable("PCIe counters unsupported on this driver/GPU")
                try:
                    self.signals["gpu_temp_c"].push(t, float(nvml.nvmlDeviceGetTemperature(h, nvml.NVML_TEMPERATURE_GPU)))
                except Exception:
                    self.signals["gpu_temp_c"].mark_unavailable("sensor read failed")
                try:
                    self.signals["gpu_power_w"].push(t, nvml.nvmlDeviceGetPowerUsage(h) / 1000.0)
                except Exception:
                    self.signals["gpu_power_w"].mark_unavailable("not supported")
                try:
                    clk = nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM)
                    self.signals["gpu_clock_mhz"].push(t, float(clk))
                except Exception:
                    self.signals["gpu_clock_mhz"].mark_unavailable("not supported")
            except Exception as e:
                for s in list(self.signals.values()):
                    if s.source == "nvml":
                        s.mark_unavailable(str(e)[:80])
        else:
            for s in self.signals.values():
                if s.source == "nvml":
                    s.mark_unavailable("NVML unavailable")

        try:
            self.signals["cpu_util"].push(t, psutil.cpu_percent(interval=None))
            self.per_core_util = psutil.cpu_percent(interval=None, percpu=True)
        except Exception:
            self.signals["cpu_util"].mark_unavailable()
            self.per_core_util = None
        vm = psutil.virtual_memory()
        used, limit = commit_mib()
        self.signals["ram_used_mib"].push(t, (vm.total - vm.available) / 1048576)
        self.signals["ram_available_mib"].push(t, vm.available / 1048576)
        for key, value in (("commit_used_mib", used), ("commit_total_mib", limit)):
            if value is None:
                self.signals[key].mark_unavailable("no OS commit counter")
            else:
                self.signals[key].push(t, value)
        try:
            rss = self._proc.memory_info().rss
            self.signals["proc_ram_mib"].push(t, rss / 1048576)
        except Exception:
            pass
        # supervised backend process: resident set and private commit (pinned/mlocked host
        # experts and expert caches show up in commit even before pages are resident)
        if self._backend_pid:
            try:
                bp = psutil.Process(self._backend_pid)
                info = bp.memory_info()
                self.signals["backend_ram_mib"].push(t, info.rss / 1048576)
                private = getattr(info, "private", None)
                if private is not None:
                    self.signals["backend_commit_mib"].push(t, private / 1048576)
            except psutil.NoSuchProcess:
                for name in ("backend_ram_mib", "backend_commit_mib"):
                    self.signals[name].mark_unavailable("backend process exited")
            except psutil.AccessDenied:
                for name in ("backend_ram_mib", "backend_commit_mib"):
                    self.signals[name].mark_unavailable("access denied")
        else:
            self.signals["backend_commit_mib"].mark_unavailable("no active backend")
        try:
            d = psutil.disk_io_counters()
            if d and self._disk_base:
                dt = max(t - self._disk_ts, 1e-3)
                rb = (d.read_bytes - self._disk_base.read_bytes) / 1048576 / dt
                wb = (d.write_bytes - self._disk_base.write_bytes) / 1048576 / dt
                self.signals["disk_read_mib_s"].push(t, max(rb, 0.0))
                self.signals["disk_write_mib_s"].push(t, max(wb, 0.0))
            self._disk_base, self._disk_ts = d or self._disk_base, t
        except Exception:
            pass

        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": "telemetry",
            "timestamp": time.time(),
            "uptime_s": time.time() - self._run_start,
            "signals": {name: s.snapshot() for name, s in self.signals.items()},
            # per-core utilization has no single scalar series; null when the OS cannot report it
            "cpu_per_core_util": {"unit": "%", "source": "psutil", "value": self.per_core_util,
                                  "provenance": "MEASURED" if self.per_core_util else "UNAVAILABLE"},
        }

    def window(self, start: float, end: float, names: list[str] | None = None) -> dict[str, dict[str, float]]:
        """Peak / mean / minimum per signal inside [start, end]. Empty when nothing was sampled."""
        summary = {}
        for name, signal in self.signals.items():
            if names is not None and name not in names:
                continue
            values = [v for ts, v in signal.buf if start <= ts <= end]
            if values:
                summary[name] = {"samples": len(values), "peak": max(values), "min": min(values),
                                 "mean": sum(values) / len(values),
                                 "provenance": "MEASURED(sampled; brief spikes between samples can be missed)"}
        return summary

    def history(self, name: str, points: int = 600) -> dict[str, Any] | None:
        s = self.signals.get(name)
        if not s:
            return None
        snap = s.snapshot()
        snap["series"] = list(s.buf)[-points:]
        return snap

    def _broadcast(self, payload: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass  # slow consumer: drop frame rather than block sampling
