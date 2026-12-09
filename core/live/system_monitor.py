"""Lightweight zero-dependency Windows system telemetry (CPU, RAM, NVIDIA GPU/VRAM).

Uses Win32 kernel32 APIs (GetSystemTimes, GlobalMemoryStatusEx) and direct NVML
(nvml.dll via ctypes) so polling takes < 0.1 ms with zero subprocess spawning.
Gracefully returns None for unavailable GPU metrics on non-NVIDIA hardware.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable

_GIB = 1024.0 ** 3


@dataclass(frozen=True)
class SystemSnapshot:
    cpu_percent: float | None = None
    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    ram_percent: float | None = None
    gpu_percent: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    vram_percent: float | None = None


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


def _filetime_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def _clamp_percent(value: float) -> float:
    return max(0.0, min(100.0, value))


class _NvmlReader:
    """Direct ctypes binding to NVIDIA NVML (nvml.dll) with zero subprocess overhead."""

    def __init__(self) -> None:
        self._lib = None
        self._handle = None
        self._initialized = False
        self._init()

    def _load_library(self):
        candidates: list[str] = ["nvml.dll"]
        sys_root = os.environ.get("SystemRoot")
        if sys_root:
            candidates.append(str(Path(sys_root) / "System32" / "nvml.dll"))
        prog_files = os.environ.get("ProgramFiles")
        if prog_files:
            candidates.append(str(Path(prog_files) / "NVIDIA Corporation" / "NVSMI" / "nvml.dll"))
        for candidate in candidates:
            try:
                return ctypes.WinDLL(candidate)
            except OSError:
                continue
        return None

    def _init(self) -> None:
        if os.name != "nt":
            return
        lib = self._load_library()
        if lib is None:
            return
        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
            count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(lib, "nvmlDeviceGetCount", None)
            handle_fn = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(lib, "nvmlDeviceGetHandleByIndex", None)
            mem_fn = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
            util_fn = getattr(lib, "nvmlDeviceGetUtilizationRates", None)
            if not all((init_fn, count_fn, handle_fn, mem_fn, util_fn)):
                return
            if init_fn() != 0:
                return
            self._lib = lib
            self._initialized = True
            count = ctypes.c_uint(0)
            if count_fn(ctypes.byref(count)) != 0 or count.value == 0:
                self.close()
                return
            # Select the GPU with the largest total VRAM (matches _nvidia_vram_mib policy).
            best_handle = None
            best_total = -1
            for index in range(count.value):
                handle = ctypes.c_void_p()
                if handle_fn(ctypes.c_uint(index), ctypes.byref(handle)) != 0:
                    continue
                mem = _NvmlMemory()
                if mem_fn(handle, ctypes.byref(mem)) == 0 and mem.total > best_total:
                    best_total = int(mem.total)
                    best_handle = handle
            if best_handle is None:
                self.close()
                return
            self._handle = best_handle
        except (OSError, AttributeError, ValueError):
            self.close()

    def sample(self) -> tuple[float | None, float | None, float | None, float | None]:
        if not self._initialized or self._lib is None or self._handle is None:
            return None, None, None, None
        gpu_pct: float | None = None
        vram_used: float | None = None
        vram_total: float | None = None
        vram_pct: float | None = None
        try:
            util = _NvmlUtilization()
            if self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util)) == 0:
                gpu_pct = _clamp_percent(float(util.gpu))
        except (OSError, AttributeError, ValueError):
            pass
        try:
            mem = _NvmlMemory()
            if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0 and mem.total > 0:
                vram_used = mem.used / _GIB
                vram_total = mem.total / _GIB
                vram_pct = _clamp_percent(100.0 * mem.used / mem.total)
        except (OSError, AttributeError, ValueError):
            pass
        return gpu_pct, vram_used, vram_total, vram_pct

    def close(self) -> None:
        if self._initialized and self._lib is not None:
            try:
                shutdown_fn = getattr(self._lib, "nvmlShutdown", None)
                if shutdown_fn is not None:
                    shutdown_fn()
            except (OSError, AttributeError, ValueError):
                pass
        self._initialized = False
        self._handle = None
        self._lib = None


class SystemMonitor:
    """Poll system CPU, RAM, GPU, and VRAM metrics with minimal overhead."""

    def __init__(
        self,
        *,
        cpu_times_reader: Callable[[], tuple[int, int, int] | None] | None = None,
        ram_reader: Callable[[], tuple[float, float] | None] | None = None,
        gpu_reader: Callable[[], tuple[float | None, float | None, float | None, float | None]] | None = None,
    ) -> None:
        self._cpu_times_reader = cpu_times_reader or self._win32_cpu_times
        self._ram_reader = ram_reader or self._win32_ram
        self._nvml: _NvmlReader | None = None
        if gpu_reader is not None:
            self._gpu_reader = gpu_reader
        else:
            self._nvml = _NvmlReader()
            self._gpu_reader = self._nvml.sample
        self._prev_cpu: tuple[int, int, int] | None = self._safe_cpu_times()

    @staticmethod
    def _win32_cpu_times() -> tuple[int, int, int] | None:
        if os.name != "nt":
            return None
        try:
            idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user),
            ):
                return None
            return _filetime_to_int(idle), _filetime_to_int(kernel), _filetime_to_int(user)
        except (OSError, AttributeError, ValueError):
            return None

    @staticmethod
    def _win32_ram() -> tuple[float, float] | None:
        if os.name != "nt":
            return None
        try:
            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            if status.ullTotalPhys <= 0:
                return None
            used = max(0, int(status.ullTotalPhys) - int(status.ullAvailPhys))
            return used / _GIB, int(status.ullTotalPhys) / _GIB
        except (OSError, AttributeError, ValueError):
            return None

    def _safe_cpu_times(self) -> tuple[int, int, int] | None:
        try:
            return self._cpu_times_reader()
        except Exception:
            return None

    def _sample_cpu_percent(self) -> float | None:
        current = self._safe_cpu_times()
        if current is None:
            return None
        previous = self._prev_cpu
        self._prev_cpu = current
        if previous is None:
            return 0.0
        idle_delta = current[0] - previous[0]
        kernel_delta = current[1] - previous[1]
        user_delta = current[2] - previous[2]
        total_delta = kernel_delta + user_delta
        if total_delta <= 0:
            return 0.0
        busy = total_delta - idle_delta
        return _clamp_percent(100.0 * busy / total_delta)

    def sample(self) -> SystemSnapshot:
        cpu_pct = self._sample_cpu_percent()
        ram_used = ram_total = ram_pct = None
        try:
            ram = self._ram_reader()
        except Exception:
            ram = None
        if ram is not None and ram[1] > 0:
            ram_used, ram_total = float(ram[0]), float(ram[1])
            ram_pct = _clamp_percent(100.0 * ram_used / ram_total)

        gpu_pct = vram_used = vram_total = vram_pct = None
        try:
            gpu_pct, vram_used, vram_total, vram_pct = self._gpu_reader()
        except Exception:
            pass

        return SystemSnapshot(
            cpu_percent=cpu_pct,
            ram_used_gb=ram_used,
            ram_total_gb=ram_total,
            ram_percent=ram_pct,
            gpu_percent=gpu_pct,
            vram_used_gb=vram_used,
            vram_total_gb=vram_total,
            vram_percent=vram_pct,
        )

    def close(self) -> None:
        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None
