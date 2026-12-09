"""Capture one Windows window independently of the desktop subtitle layers."""

import ctypes
import sys
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from time import monotonic

import numpy as np
import win32con
import win32gui
import win32process


_EXTENDED_FRAME_BOUNDS = 9
_CLOAKED = 14
_FRAME_TIMEOUT_SECONDS = 5

if sys.platform == "win32":
    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    )
    _KERNEL32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _KERNEL32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _KERNEL32.CloseHandle.restype = wintypes.BOOL

    _DWMAPI = ctypes.WinDLL("dwmapi")
    _DWMAPI.DwmGetWindowAttribute.argtypes = (
        wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
    )
    _DWMAPI.DwmGetWindowAttribute.restype = ctypes.c_long
else:
    _KERNEL32 = None
    _DWMAPI = None


def window_executable(pid: int) -> Path | None:
    """Return the executable path for ``pid``, or ``None`` if inaccessible."""
    if _KERNEL32 is None:
        return None
    handle = _KERNEL32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        path = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(path))
        return Path(path.value) if _KERNEL32.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)) else None
    finally:
        _KERNEL32.CloseHandle(handle)


def _dwm_attribute(hwnd, attribute, value):
    if _DWMAPI is None:
        raise OSError("Could not read window bounds or visibility.")
    result = _DWMAPI.DwmGetWindowAttribute(hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value))
    if result < 0:
        raise OSError(f"Could not read window bounds or visibility (0x{result & 0xffffffff:08x}).")
    return value


@dataclass(frozen=True)
class WindowTarget:
    hwnd: int
    pid: int
    title: str

    def bounds(self):
        if not win32gui.IsWindow(self.hwnd):
            raise RuntimeError("The selected window has closed. Choose a window again.")
        if win32process.GetWindowThreadProcessId(self.hwnd)[1] != self.pid:
            raise RuntimeError("The selected window has changed. Choose a window again.")
        if not win32gui.IsWindowVisible(self.hwnd) or win32gui.IsIconic(self.hwnd):
            return None
        if _dwm_attribute(self.hwnd, _CLOAKED, wintypes.DWORD()).value:
            return None
        rect = _dwm_attribute(self.hwnd, _EXTENDED_FRAME_BOUNDS, wintypes.RECT())
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width > 0 and height > 0:
            return rect.left, rect.top, width, height
        return None

    def is_foreground(self):
        return win32gui.GetForegroundWindow() == self.hwnd

    def activate(self):
        win32gui.SetForegroundWindow(self.hwnd)


def list_windows(exclude_pid):
    windows = []

    def collect(hwnd, _):
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            if win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOOLWINDOW:
                return True
            pid = win32process.GetWindowThreadProcessId(hwnd)[1]
            title = win32gui.GetWindowText(hwnd).strip()
            if title and pid != exclude_pid and not _dwm_attribute(hwnd, _CLOAKED, wintypes.DWORD()).value:
                windows.append(WindowTarget(hwnd, pid, title))
        except (OSError, win32gui.error):
            # A window can disappear while EnumWindows is visiting it.
            pass
        return True

    win32gui.EnumWindows(collect, None)
    return sorted(windows, key=lambda window: window.title.casefold())


class _WindowFrames:
    def __init__(self):
        self._lock = Lock()
        self._latest = None
        self._closed = Event()
        self._frame_ready = Event()
        self._started_at = monotonic()
        self._received_frame = False

    def on_frame_arrived(self, frame, _control):
        with self._lock:
            self._latest = frame.frame_buffer
        self._frame_ready.set()

    def on_closed(self):
        self._closed.set()
        self._frame_ready.set()

    def wait_for_frame(self, timeout: float) -> bool:
        """Wait until a new WGC frame arrives (or capture closes) up to timeout seconds."""
        if self._closed.is_set():
            return True
        return self._frame_ready.wait(max(0.0, timeout))

    def grab(self, region, *, crop_box=None):
        if self._closed.is_set():
            raise RuntimeError("Windows stopped capturing the selected window.")
        with self._lock:
            frame, self._latest = self._latest, None
            self._frame_ready.clear()
        if frame is not None and frame.shape[:2] == (region[3], region[2]):
            self._received_frame = True
            # The native frame owns a mapped texture. Return independent BGR pixels.
            if crop_box is not None:
                left, top, right, bottom = crop_box
                return np.ascontiguousarray(frame[top:bottom, left:right, :3])
            return np.ascontiguousarray(frame[:, :, :3])
        # Frames from the previous size can arrive during a resize.
        if not self._received_frame and monotonic() - self._started_at > _FRAME_TIMEOUT_SECONDS:
            raise RuntimeError("No matching frames from the selected window. Try windowed or borderless mode.")
        return None


@contextmanager
def open_window_capture(hwnd):
    try:
        from windows_capture import WindowsCapture
    except ImportError as error:
        raise RuntimeError("Window capture requires windows-capture==2.0.1 in the app environment.") from error

    frames = _WindowFrames()
    capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)
    capture.event(frames.on_frame_arrived)
    capture.event(frames.on_closed)
    control = capture.start_free_threaded()
    try:
        yield frames
    finally:
        if not control.is_finished():
            control.stop()
