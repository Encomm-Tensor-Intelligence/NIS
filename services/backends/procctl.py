"""Child-process containment.

A supervised inference backend can hold tens of GiB of RAM and VRAM. If the
control plane dies (crash, Task Manager, a killed desktop shell) the child
would otherwise keep running as an orphan. On Windows every backend NIS spawns
is placed in a job object with ``KILL_ON_JOB_CLOSE``: the kernel terminates the
whole tree as soon as the control plane's job handle goes away, even on an
abrupt exit. NIS only ever assigns processes it spawned itself — nothing here
touches unrelated processes.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes

log = logging.getLogger("nis.procctl")

_PROCESS_TERMINATE = 0x0001
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_SET_QUOTA = 0x0100
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

_job: int | None = None


class _BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _kernel32():
    if sys.platform != "win32":
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Default ctypes integers are 32-bit; HANDLEs must be declared or they truncate.
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32


def kill_on_close_job() -> int | None:
    """Process-wide job object whose members die with the control plane."""
    global _job
    if _job is not None:
        return _job
    k32 = _kernel32()
    if k32 is None:
        return None
    job = k32.CreateJobObjectW(None, None)
    if not job:
        log.warning("CreateJobObjectW failed: %s", ctypes.get_last_error())
        return None
    info = _EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        log.warning("SetInformationJobObject failed: %s", ctypes.get_last_error())
        k32.CloseHandle(job)
        return None
    _job = job
    return job


def release() -> int:
    """Close the job handle. The kernel terminates every process still in the job.

    Used by tests and by an orderly shutdown; after an abrupt exit the same thing
    happens implicitly when the process handle table is destroyed.
    """
    global _job
    job, _job = _job, None
    if job is None:
        return 0
    k32 = _kernel32()
    if k32 is not None:
        k32.CloseHandle(job)
    return 1


def contain(pid: int) -> bool:
    """Put a process NIS spawned into the kill-on-close job. False if unsupported."""
    job = kill_on_close_job()
    if job is None:
        return False
    k32 = _kernel32()
    handle = k32.OpenProcess(_PROCESS_TERMINATE | _PROCESS_SET_QUOTA, False, pid)
    if not handle:
        # The child already exited: nothing left to contain.
        return False
    try:
        if not k32.AssignProcessToJobObject(job, handle):
            log.warning("AssignProcessToJobObject(pid=%s) failed: %s", pid, ctypes.get_last_error())
            return False
    finally:
        k32.CloseHandle(handle)
    return True


def contains(pid: int) -> bool:
    """True when ``pid`` is a member of the control plane's job (i.e. NIS-owned)."""
    job = kill_on_close_job()
    if job is None:
        return False
    k32 = _kernel32()
    k32.IsProcessInJob.restype = wintypes.BOOL
    k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        result = wintypes.BOOL()
        return bool(k32.IsProcessInJob(handle, job, ctypes.byref(result)) and result.value)
    finally:
        k32.CloseHandle(handle)
