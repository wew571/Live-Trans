"""Scoped 1 ms Windows multimedia timer lease for active live translation sessions."""

from __future__ import annotations

import atexit
import ctypes
import os
from threading import Lock

_LOCK = Lock()
_ACTIVE_LEASES = 0
_WINMM = None
_TIMER_DISABLED_ENV = "LIVE_WIN_HIRES_TIMER"

if os.name == "nt":
    try:
        _WINMM = ctypes.WinDLL("winmm")
        _WINMM.timeBeginPeriod.argtypes = [ctypes.c_uint]
        _WINMM.timeBeginPeriod.restype = ctypes.c_uint
        _WINMM.timeEndPeriod.argtypes = [ctypes.c_uint]
        _WINMM.timeEndPeriod.restype = ctypes.c_uint
    except (AttributeError, OSError):
        _WINMM = None


def _timer_enabled() -> bool:
    return _WINMM is not None and os.environ.get(_TIMER_DISABLED_ENV) != "0"


def active_lease_count() -> int:
    with _LOCK:
        return _ACTIVE_LEASES


def _cleanup_all() -> None:
    global _ACTIVE_LEASES
    with _LOCK:
        if _ACTIVE_LEASES > 0 and _WINMM is not None:
            _WINMM.timeEndPeriod(1)
        _ACTIVE_LEASES = 0


atexit.register(_cleanup_all)


class HighResTimerLease:
    """Idempotent per-owner lease around winmm.timeBeginPeriod(1) / timeEndPeriod(1)."""

    def __init__(self) -> None:
        self._held = False

    @property
    def held(self) -> bool:
        return self._held

    def acquire(self) -> bool:
        global _ACTIVE_LEASES
        with _LOCK:
            if self._held:
                return True
            if not _timer_enabled():
                return False
            if _ACTIVE_LEASES == 0:
                if _WINMM.timeBeginPeriod(1) != 0:
                    return False
            _ACTIVE_LEASES += 1
            self._held = True
            return True

    def release(self) -> None:
        global _ACTIVE_LEASES
        with _LOCK:
            if not self._held:
                return
            self._held = False
            if _ACTIVE_LEASES > 0:
                _ACTIVE_LEASES -= 1
                if _ACTIVE_LEASES == 0 and _WINMM is not None:
                    _WINMM.timeEndPeriod(1)

    def set_active(self, active: bool) -> None:
        if active:
            self.acquire()
        else:
            self.release()
