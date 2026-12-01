# SPDX-License-Identifier: GPL-3.0-only
# 2026-12-01: Adapted MangaLens's Text Hook worker into a standalone JSON program.
"""Read text from the selected Windows game with the bundled LunaHook."""

import ctypes as c
import json
import subprocess
import sys
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path
from struct import unpack
from threading import Event, Lock, Thread

_HOST = "LunaHook/LunaHost64.dll"
_HOST_RUNTIME = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
_MACHINES = {0x014C: 32, 0x8664: 64}
_OUTPUT_LOCK = Lock()


def _game_assets(directory, bits):
    return directory / f"LunaAttach{bits}.exe", directory / f"LunaHook/LunaHook{bits}.dll"


def _asset_directory(root):
    directory = root / "third_party" / "lunahook"
    files = (
        directory / _HOST,
        directory / "LunaHook/BakinClrHelper.dll",
        directory / "LunaHook/LunaTmpFontLoader.dll",
        *_game_assets(directory, 32),
        *_game_assets(directory, 64),
    )
    if not all(file.is_file() for file in files):
        raise RuntimeError("Text Hook files included with MangaLens are incomplete. Restore the app files.")
    return directory


def _missing_system_runtime():
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.GetSystemDirectoryW.argtypes = (wintypes.LPWSTR, wintypes.UINT)
    kernel.GetSystemDirectoryW.restype = wintypes.UINT
    directory = c.create_unicode_buffer(32768)
    length = kernel.GetSystemDirectoryW(directory, len(directory))
    if not 0 < length < len(directory):
        return ()
    return tuple(file for file in _HOST_RUNTIME if not (Path(directory.value) / file).is_file())


def _load_host(path):
    try:
        return c.CDLL(str(path))
    except OSError as error:
        code = getattr(error, "winerror", None)
        if path.is_file() and (isinstance(error, FileNotFoundError) or code in (126, 127)):
            if _missing_system_runtime():
                raise RuntimeError("LunaHook needs the Microsoft Visual C++ x64 Runtime. Install it in Setup.") from error
            if code == 127:
                raise RuntimeError(
                    f"LunaHook could not load {path.name}: {error}. Check Setup for a Visual C++ x64 Runtime update."
                ) from error
        raise RuntimeError(f"LunaHook could not load {path.name}: {error}") from error


def _image_machine(path):
    with path.open("rb") as image:
        if image.read(2) != b"MZ":
            raise RuntimeError(f"Invalid Text Hook executable: {path.name}")
        image.seek(0x3C)
        location = image.read(4)
        if len(location) != 4:
            raise RuntimeError(f"Invalid Text Hook executable: {path.name}")
        image.seek(unpack("<I", location)[0])
        header = image.read(6)
        if len(header) != 6 or header[:4] != b"PE\0\0":
            raise RuntimeError(f"Invalid Text Hook executable: {path.name}")
        return unpack("<H", header[4:])[0]


def _machine_bits(process_machine, native_machine):
    bits = _MACHINES.get(process_machine or native_machine)
    if bits is None:
        raise RuntimeError("Text Hook supports x86 and x64 Windows game architectures.")
    return bits


@contextmanager
def _open_game_process(pid):
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise c.WinError(c.get_last_error())
    try:
        yield kernel, handle
    finally:
        kernel.CloseHandle(handle)


def _window_executable(pid):
    with _open_game_process(pid) as (kernel, handle):
        kernel.QueryFullProcessImageNameW.argtypes = (
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, c.POINTER(wintypes.DWORD),
        )
        kernel.QueryFullProcessImageNameW.restype = wintypes.BOOL
        path = c.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(path))
        if not kernel.QueryFullProcessImageNameW(handle, 0, path, c.byref(size)):
            raise c.WinError(c.get_last_error())
        return Path(path.value).resolve()


def _target_bits(pid):
    with _open_game_process(pid) as (kernel, handle):
        kernel.IsWow64Process2.argtypes = (wintypes.HANDLE, c.POINTER(wintypes.USHORT), c.POINTER(wintypes.USHORT))
        kernel.IsWow64Process2.restype = wintypes.BOOL
        process, native = wintypes.USHORT(), wintypes.USHORT()
        if not kernel.IsWow64Process2(handle, c.byref(process), c.byref(native)):
            raise c.WinError(c.get_last_error())
        return _machine_bits(process.value, native.value)


class _ThreadParam(c.Structure):
    _fields_ = [("process_id", c.c_uint32), ("address", c.c_uint64),
                ("context", c.c_uint64), ("subcontext", c.c_uint64)]


_Callback = c.CFUNCTYPE
_Wide = c.c_wchar_p
_Name = c.c_char_p
_ProcessEvent = _Callback(None, c.c_uint32)
_ThreadCreated = _Callback(None, _Wide, _Name, _ThreadParam, c.c_bool)
_ThreadDestroyed = _Callback(None, _Wide, _Name, _ThreadParam)
_Output = _Callback(None, _Wide, _Name, _ThreadParam, _Wide)
_HostInfo = _Callback(None, c.c_int, _Wide)
_HookInserted = _Callback(None, c.c_uint32, c.c_uint64, _Wide)
_Embed = _Callback(None, _Wide, _ThreadParam)
_ResolveString = _Callback(c.c_void_p, _Wide)
_Emulator = _Callback(None, _Wide, _Wide, _Wide)


def _emit(**event):
    with _OUTPUT_LOCK:
        print(json.dumps(event), flush=True)


def _stream_event(code, name, thread, text):
    hook = name.decode("utf-8", errors="replace") if name else ""
    code = code or ""
    # Match LunaHost's saved stream identity without relying on its runtime address.
    context = f"{thread.context & 0xFFFF:x}:{thread.subcontext:x}"
    stream = f"{code or hook}|{context}"
    return dict(pid=thread.process_id, hook=hook, stream=stream,
                label=f"{hook or code} ({context})", text=text)


def _ignore(*_args):
    return None


def _run(root, pid, game):
    if pid == 0 or _window_executable(pid) != game:
        raise RuntimeError("The selected game process has changed or exited.")
    directory = _asset_directory(root)
    bits = _target_bits(pid)
    helper, hook_dll = _game_assets(directory, bits)
    if any(_machine_bits(_image_machine(file), 0) != bits for file in (helper, hook_dll)):
        raise RuntimeError("The bundled hook files do not match the game architecture.")
    stopping = Event()

    def wait_for_stop():
        sys.stdin.read()
        stopping.set()

    Thread(target=wait_for_stop, daemon=True).start()
    if stopping.is_set():
        return
    if _window_executable(pid) != game:
        raise RuntimeError("The game closed while preparing Text Hook.")
    host = _load_host(directory / _HOST)
    connected, disconnected = Event(), Event()

    def output(code, name, thread, text):
        if (code or name) and text and thread.process_id == pid and not stopping.is_set():
            _emit(**_stream_event(code, name, thread, text))

    def disconnect(process_id):
        if process_id == pid:
            disconnected.set()
            if not stopping.is_set():
                _emit(error="The game disconnected from Text Hook.")

    callbacks = (
        _ProcessEvent(lambda process_id: connected.set() if process_id == pid else None),
        _ProcessEvent(disconnect), _ThreadCreated(_ignore), _ThreadDestroyed(_ignore),
        _Output(output), _HostInfo(_ignore), _HookInserted(_ignore), _Embed(_ignore),
        _ResolveString(_ignore), _Emulator(_ignore),
    )
    host.Luna_Start.argtypes = tuple(type(callback) for callback in callbacks)
    host.Luna_Start.restype = None
    host.Luna_Settings.argtypes = (c.c_int, c.c_int, c.c_int, c.c_int, c.c_bool)
    host.Luna_Settings.restype = None
    host.Luna_ConnectProcess.argtypes = (c.c_uint32,)
    host.Luna_ConnectProcess.restype = None
    host.Luna_DetachProcess.argtypes = (c.c_uint32,)
    host.Luna_DetachProcess.restype = None
    host.Luna_CheckIfNeedInject.argtypes = (c.c_uint32,)
    host.Luna_CheckIfNeedInject.restype = c.c_bool
    host.Luna_Start(*callbacks)
    host.Luna_Settings(120, 932, 4096, 4096, False)
    if not host.Luna_CheckIfNeedInject(pid):
        raise RuntimeError("The game already has an active LunaHook. Close the other hook and reopen the game.")
    host.Luna_ConnectProcess(pid)
    try:
        result = subprocess.run(
            [str(helper), str(pid), str(game)],
            cwd=directory, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode != 0 or not connected.wait(4):
            raise RuntimeError("LunaHook could not connect to the selected game.")
        stopping.wait()
    finally:
        stopping.set()
        host.Luna_DetachProcess(pid)
        if connected.is_set():
            disconnected.wait(1.5)


if __name__ == "__main__":
    try:
        _run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), Path(sys.argv[3]).resolve())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        _emit(error=str(error))
        sys.exit(1)
