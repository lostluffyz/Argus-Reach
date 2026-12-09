"""Cross-platform subset of :mod:`resource` used by ARGUS diagnostics."""

from __future__ import annotations

import os
from typing import NamedTuple


if os.name == "nt":
    import ctypes
    import mmap

    class _FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _Usage(NamedTuple):
        ru_utime: float
        ru_stime: float
        ru_maxrss: int

    RUSAGE_SELF = 0

    def getrusage(who: int) -> _Usage:
        """Return this process's CPU seconds and peak resident memory in KiB."""
        if who != RUSAGE_SELF:
            raise ValueError("Windows compatibility supports RUSAGE_SELF only")

        kernel_time = _FileTime()
        user_time = _FileTime()
        creation_time = _FileTime()
        exit_time = _FileTime()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_times = kernel32.GetProcessTimes
        get_times.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
        ]
        get_times.restype = ctypes.c_int
        process = kernel32.GetCurrentProcess()
        if not get_times(
            process,
            ctypes.byref(creation_time),
            ctypes.byref(exit_time),
            ctypes.byref(kernel_time),
            ctypes.byref(user_time),
        ):
            raise ctypes.WinError(ctypes.get_last_error())

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_memory = psapi.GetProcessMemoryInfo
        get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_uint32]
        get_memory.restype = ctypes.c_int
        if not get_memory(process, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())

        def seconds(value: _FileTime) -> float:
            return ((value.high << 32) | value.low) / 10_000_000.0

        return _Usage(seconds(user_time), seconds(kernel_time), counters.PeakWorkingSetSize // 1024)

    def getpagesize() -> int:
        return mmap.PAGESIZE

else:
    import resource as _native_resource

    RUSAGE_SELF = _native_resource.RUSAGE_SELF
    getrusage = _native_resource.getrusage
    getpagesize = _native_resource.getpagesize
