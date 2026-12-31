"""Passive anti-cheat, elevation, and architecture pre-flight checks for text hooking."""

from __future__ import annotations

from collections.abc import Iterable
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import struct
import sys
from typing import Literal

SafetyReason = Literal[
    "anti_cheat",
    "elevation_required",
    "invalid_process",
    "unsupported_arch",
]

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TH32CS_SNAPPROCESS = 0x00000002
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION_CLASS = 20

ERROR_ACCESS_DENIED = 5
ERROR_INSUFFICIENT_BUFFER = 122

IMAGE_FILE_MACHINE_I386 = 0x014C
IMAGE_FILE_MACHINE_AMD64 = 0x8664

_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_MSG_INVALID_PROCESS = "Tiến trình game đã chọn không còn hoạt động hoặc đã thay đổi."
_MSG_ELEVATION_REQUIRED = (
    "Game đang chạy quyền Administrator — hãy mở game ở quyền thường hoặc tắt Text Hook để dùng OCR."
)
_MSG_UNSUPPORTED_ARCH = "Text Hook chỉ hỗ trợ game Windows kiến trúc x86 và x64."

_INTERMEDIATE_BINARY_DIRS: frozenset[str] = frozenset(
    {
        "bin",
        "binaries",
        "win32",
        "win64",
        "x64",
        "x86",
        "system",
    }
)

_LIBRARY_STOP_DIRS: frozenset[str] = frozenset(
    {
        "common",
        "steamapps",
        "games",
        "program files",
        "program files (x86)",
    }
)

_AC_FILE_SIGNATURES: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (
    (
        "EasyAntiCheat",
        frozenset({"easyanticheat"}),
        frozenset(
            {
                "easyanticheat_eos.exe",
                "easyanticheat.exe",
                "easyanticheat_x64.dll",
                "easyanticheat_x86.dll",
            }
        ),
    ),
    (
        "BattlEye",
        frozenset({"battleye"}),
        frozenset(
            {
                "beservice.exe",
                "beservice_x64.exe",
                "beclient_x64.dll",
                "beclient.dll",
            }
        ),
    ),
    (
        "Tencent ACE",
        frozenset({"anticheatexpert"}),
        frozenset({"sguard64.exe", "sguardsvc64.exe", "ace-base.sys"}),
    ),
    (
        "Riot Vanguard",
        frozenset(),
        frozenset({"vgk.sys", "vgc.exe"}),
    ),
    (
        "nProtect GameGuard",
        frozenset({"gameguard"}),
        frozenset({"gamemon.des", "gamemon64.des"}),
    ),
    (
        "Xigncode3",
        frozenset(),
        frozenset({"x3.xem", "xnina.xem"}),
    ),
    (
        "HoYoKProtect",
        frozenset(),
        frozenset({"hoyokprotect.sys", "mhyprot2.sys", "mhyprot3.sys"}),
    ),
    (
        "EA AntiCheat",
        frozenset(),
        frozenset(
            {
                "eaanticheat.gameservicelauncher.exe",
                "eaanticheat.gameservice.exe",
            }
        ),
    ),
    (
        "PunkBuster",
        frozenset(),
        frozenset({"pbsvc.exe", "pbcl.dll"}),
    ),
)

_AC_PROCESS_SIGNATURES: dict[str, str] = {
    "easyanticheat.exe": "EasyAntiCheat",
    "easyanticheat_eos.exe": "EasyAntiCheat",
    "beservice.exe": "BattlEye",
    "beservice_x64.exe": "BattlEye",
    "vgc.exe": "Riot Vanguard",
    "sguard64.exe": "Tencent ACE",
    "sguardsvc64.exe": "Tencent ACE",
    "gamemon.des": "nProtect GameGuard",
    "gamemon64.des": "nProtect GameGuard",
    "eaanticheat.gameservice.exe": "EA AntiCheat",
    "eaanticheat.gameservicelauncher.exe": "EA AntiCheat",
}


class SafetyBlockError(RuntimeError):
    """Raised when pre-flight safety validation blocks attaching to a target process."""

    def __init__(self, reason_code: SafetyReason, message: str) -> None:
        self.reason_code: SafetyReason = reason_code
        super().__init__(message)


class PROCESSENTRY32W(ctypes.Structure):
    """Win32 PROCESSENTRY32W structure for Toolhelp32 process enumeration."""

    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


class TOKEN_ELEVATION(ctypes.Structure):
    """Win32 TOKEN_ELEVATION structure for TokenElevation queries."""

    _fields_ = [
        ("TokenIsElevated", wintypes.DWORD),
    ]


def _configure_win32_dlls() -> tuple[ctypes.WinDLL | None, ctypes.WinDLL | None]:
    if sys.platform != "win32":
        return None, None

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)

    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE

    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL

    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL

    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE

    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE

    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    k32.IsWow64Process2.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.USHORT),
        ctypes.POINTER(wintypes.USHORT),
    ]
    k32.IsWow64Process2.restype = wintypes.BOOL

    adv.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    adv.OpenProcessToken.restype = wintypes.BOOL

    adv.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    adv.GetTokenInformation.restype = wintypes.BOOL

    return k32, adv


kernel32, advapi32 = _configure_win32_dlls()
_real_kernel32, _real_advapi32 = kernel32, advapi32


def _collect_candidate_game_dirs(game_exe: Path) -> list[Path]:
    try:
        exe_path = Path(game_exe).resolve()
    except OSError:
        exe_path = Path(game_exe).absolute()

    current = exe_path.parent
    dirs_to_scan: list[Path] = [current]

    for _ in range(2):
        if current.name.casefold() not in _INTERMEDIATE_BINARY_DIRS:
            break
        parent = current.parent
        if parent == current or not parent.name:
            break
        if parent.name.casefold() in _LIBRARY_STOP_DIRS:
            break
        dirs_to_scan.append(parent)
        current = parent

    return dirs_to_scan


def _pe_has_crackproof_layout(exe_path: Path) -> bool:
    """Read-only PE header check for CrackProof stub traits (.fptable or stub .text section)."""
    try:
        with exe_path.open("rb") as fh:
            head = fh.read(65536)
    except OSError:
        return False

    if len(head) < 0x40 or head[:2] != b"MZ":
        return False
    pe_off = struct.unpack_from("<I", head, 0x3C)[0]
    if pe_off <= 0 or pe_off + 24 > len(head) or head[pe_off : pe_off + 4] != b"PE\x00\x00":
        return False

    num_sections = struct.unpack_from("<H", head, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", head, pe_off + 20)[0]
    sec_off = pe_off + 24 + opt_size
    if num_sections == 0 or num_sections > 96 or sec_off + num_sections * 40 > len(head):
        return False

    for i in range(num_sections):
        entry_off = sec_off + i * 40
        sec_name = head[entry_off : entry_off + 8].rstrip(b"\x00").lower()
        vsize = struct.unpack_from("<I", head, entry_off + 8)[0]
        raw_size = struct.unpack_from("<I", head, entry_off + 16)[0]
        if sec_name == b".fptable":
            return True
        if sec_name == b".text" and vsize >= 0x10000 and 0 < raw_size and vsize >= raw_size * 4:
            return True
    return False


def _has_crackproof_companion(game_exe: Path) -> bool:
    """Detect DNP CrackProof (encrypted `<exe>._` payload paired with protected stub PE)."""
    try:
        exe_path = Path(game_exe).resolve()
    except OSError:
        exe_path = Path(game_exe).absolute()

    companion_name = f"{exe_path.name}._".casefold()
    companion_path: Path | None = None
    try:
        with os.scandir(exe_path.parent) as entries:
            for entry in entries:
                try:
                    if entry.name.casefold() == companion_name and entry.is_file():
                        companion_path = Path(entry.path)
                        break
                except OSError:
                    continue
    except OSError:
        return False

    if companion_path is None:
        return False

    try:
        if companion_path.stat().st_size < 16:
            return False
        with companion_path.open("rb") as fh:
            head = fh.read(2)
        if head == b"MZ":
            return False
    except OSError:
        return False

    return _pe_has_crackproof_layout(exe_path)


def scan_anti_cheat_files(game_exe: Path) -> str | None:
    """Passively inspect the game folder (and safe binary ancestors) for anti-cheat files."""
    for scan_dir in _collect_candidate_game_dirs(game_exe):
        dir_names: set[str] = set()
        file_names: set[str] = set()
        try:
            with os.scandir(scan_dir) as entries:
                for entry in entries:
                    folded = entry.name.casefold()
                    try:
                        if entry.is_dir():
                            dir_names.add(folded)
                        elif entry.is_file():
                            file_names.add(folded)
                    except OSError:
                        continue
        except OSError:
            continue

        for display_name, expected_folders, expected_files in _AC_FILE_SIGNATURES:
            if (expected_folders & dir_names) or (expected_files & file_names):
                return display_name

    if _has_crackproof_companion(game_exe):
        return "CrackProof"

    return None


def _iter_snapshot_process_names() -> list[str]:
    if kernel32 is None:
        return []

    ctypes.set_last_error(0)
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, 0, -1, _INVALID_HANDLE_VALUE):
        return []

    names: list[str] = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        entry_ptr = ctypes.pointer(entry)
        if kernel32.Process32FirstW(snapshot, entry_ptr):
            while True:
                if entry.szExeFile:
                    names.append(entry.szExeFile)
                if not kernel32.Process32NextW(snapshot, entry_ptr):
                    break
    finally:
        kernel32.CloseHandle(snapshot)

    return names


def scan_anti_cheat_processes(running_names: Iterable[str] | None = None) -> str | None:
    """Check running process executable names for active anti-cheat daemons/services."""
    source = _iter_snapshot_process_names() if running_names is None else running_names
    for raw_name in source:
        if not raw_name:
            continue
        matched = _AC_PROCESS_SIGNATURES.get(raw_name.strip().casefold())
        if matched is not None:
            return matched
    return None


def _is_current_process_elevated() -> bool:
    if _real_kernel32 is None or _real_advapi32 is None:
        return False

    token_handle = wintypes.HANDLE()
    current_proc = _real_kernel32.GetCurrentProcess()
    if not _real_advapi32.OpenProcessToken(current_proc, TOKEN_QUERY, ctypes.pointer(token_handle)):
        return False
    if not token_handle.value:
        return False

    try:
        elevation = TOKEN_ELEVATION()
        ret_len = wintypes.DWORD(0)
        ok = _real_advapi32.GetTokenInformation(
            token_handle.value,
            TOKEN_ELEVATION_CLASS,
            ctypes.pointer(elevation),
            ctypes.sizeof(elevation),
            ctypes.pointer(ret_len),
        )
        return bool(ok and elevation.TokenIsElevated != 0)
    finally:
        _real_kernel32.CloseHandle(token_handle.value)


def _check_target_elevation(handle: int) -> None:
    assert advapi32 is not None and kernel32 is not None

    token_handle = wintypes.HANDLE()
    ctypes.set_last_error(0)
    try:
        ok = advapi32.OpenProcessToken(handle, TOKEN_QUERY, ctypes.pointer(token_handle))
    except OSError as exc:
        err = getattr(exc, "winerror", None) or ctypes.get_last_error()
        ok = 0
    else:
        err = ctypes.get_last_error() if not ok else 0

    if not ok or not token_handle.value:
        if err == ERROR_ACCESS_DENIED:
            raise SafetyBlockError("elevation_required", _MSG_ELEVATION_REQUIRED)
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

    raw_token = int(token_handle.value)
    try:
        elevation = TOKEN_ELEVATION()
        ret_len = wintypes.DWORD(0)
        ctypes.set_last_error(0)
        try:
            info_ok = advapi32.GetTokenInformation(
                raw_token,
                TOKEN_ELEVATION_CLASS,
                ctypes.pointer(elevation),
                ctypes.sizeof(elevation),
                ctypes.pointer(ret_len),
            )
        except OSError as exc:
            info_err = getattr(exc, "winerror", None) or ctypes.get_last_error()
            info_ok = 0
        else:
            info_err = ctypes.get_last_error() if not info_ok else 0

        if not info_ok:
            if info_err == ERROR_ACCESS_DENIED:
                raise SafetyBlockError("elevation_required", _MSG_ELEVATION_REQUIRED)
            raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

        if elevation.TokenIsElevated != 0 and not _is_current_process_elevated():
            raise SafetyBlockError("elevation_required", _MSG_ELEVATION_REQUIRED)
    finally:
        kernel32.CloseHandle(raw_token)


def _query_process_image_path(handle: int) -> Path:
    assert kernel32 is not None

    capacity = 4096
    raw_path = ""
    while True:
        buf = ctypes.create_unicode_buffer(capacity)
        size = wintypes.DWORD(capacity)
        ctypes.set_last_error(0)
        try:
            ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.pointer(size))
        except OSError as exc:
            err = getattr(exc, "winerror", None) or ctypes.get_last_error()
            ok = 0
        else:
            err = ctypes.get_last_error() if not ok else 0

        if ok:
            raw_path = buf.value[: size.value] if size.value else buf.value
            break
        if err == ERROR_INSUFFICIENT_BUFFER and capacity < 32768:
            capacity *= 2
            continue
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

    if not raw_path:
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

    try:
        return Path(raw_path).resolve()
    except OSError as exc:
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS) from exc


def _verify_process_image_path(handle: int, expected_exe: Path) -> None:
    actual_path = _query_process_image_path(handle)
    try:
        actual_norm = os.path.normcase(str(actual_path))
        expected_norm = os.path.normcase(str(Path(expected_exe).resolve()))
    except OSError as exc:
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS) from exc

    if actual_norm != expected_norm:
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)


def _verify_process_image_under_root(handle: int, allowed_root: Path) -> None:
    if not allowed_root or not str(allowed_root).strip():
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

    actual_path = _query_process_image_path(handle)
    try:
        root_resolved = Path(allowed_root).resolve()
    except OSError as exc:
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS) from exc

    actual_norm = Path(os.path.normcase(str(actual_path)))
    root_norm = Path(os.path.normcase(str(root_resolved)))
    if actual_norm == root_norm or not actual_norm.is_relative_to(root_norm):
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)


def _query_process_architecture(handle: int) -> int:
    assert kernel32 is not None

    process_machine = wintypes.USHORT(0)
    native_machine = wintypes.USHORT(0)
    ctypes.set_last_error(0)
    try:
        ok = kernel32.IsWow64Process2(
            handle,
            ctypes.pointer(process_machine),
            ctypes.pointer(native_machine),
        )
    except OSError as exc:
        err = getattr(exc, "winerror", None) or ctypes.get_last_error()
        ok = 0
    else:
        err = ctypes.get_last_error() if not ok else 0

    if not ok:
        if err == ERROR_ACCESS_DENIED:
            raise SafetyBlockError("elevation_required", _MSG_ELEVATION_REQUIRED)
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

    machine = process_machine.value or native_machine.value
    if machine == IMAGE_FILE_MACHINE_I386:
        return 32
    if machine == IMAGE_FILE_MACHINE_AMD64:
        return 64
    raise SafetyBlockError("unsupported_arch", _MSG_UNSUPPORTED_ARCH)


def verify_target_process(pid: int, expected_exe: Path) -> int:
    """Validate PID liveness, non-elevated privilege match, image path, and x86/x64 architecture."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or pid > 0xFFFFFFFF:
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)
    if kernel32 is None or advapi32 is None:
        raise SafetyBlockError("unsupported_arch", _MSG_UNSUPPORTED_ARCH)

    ctypes.set_last_error(0)
    try:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    except OSError as exc:
        err = getattr(exc, "winerror", None) or ctypes.get_last_error()
        handle = None
    else:
        err = ctypes.get_last_error() if not handle else 0

    if not handle:
        if err == ERROR_ACCESS_DENIED:
            raise SafetyBlockError("elevation_required", _MSG_ELEVATION_REQUIRED)
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

    raw_handle = int(handle)
    try:
        _check_target_elevation(raw_handle)
        _verify_process_image_path(raw_handle, expected_exe)
        return _query_process_architecture(raw_handle)
    finally:
        kernel32.CloseHandle(raw_handle)


def verify_child_process(child_pid: int, allowed_root: Path) -> int:
    """Validate child PID liveness, elevation parity, allowed_root containment, and x86/x64 arch."""
    if (
        isinstance(child_pid, bool)
        or not isinstance(child_pid, int)
        or child_pid <= 0
        or child_pid > 0xFFFFFFFF
    ):
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)
    if kernel32 is None or advapi32 is None:
        raise SafetyBlockError("unsupported_arch", _MSG_UNSUPPORTED_ARCH)

    ctypes.set_last_error(0)
    try:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(child_pid))
    except OSError as exc:
        err = getattr(exc, "winerror", None) or ctypes.get_last_error()
        handle = None
    else:
        err = ctypes.get_last_error() if not handle else 0

    if not handle:
        if err == ERROR_ACCESS_DENIED:
            raise SafetyBlockError("elevation_required", _MSG_ELEVATION_REQUIRED)
        raise SafetyBlockError("invalid_process", _MSG_INVALID_PROCESS)

    raw_handle = int(handle)
    try:
        _check_target_elevation(raw_handle)
        _verify_process_image_under_root(raw_handle, allowed_root)
        return _query_process_architecture(raw_handle)
    finally:
        kernel32.CloseHandle(raw_handle)


def preflight_check(pid: int, game_exe: Path) -> int:
    """Run passive file & daemon anti-cheat scans before validating target PID."""
    ac_file = scan_anti_cheat_files(game_exe)
    if ac_file is not None:
        raise SafetyBlockError(
            "anti_cheat",
            f"Phát hiện Anti-Cheat ({ac_file}) — Đã khóa Text Hook để bảo vệ tài khoản. Hãy tắt Text Hook để dùng OCR.",
        )

    ac_proc = scan_anti_cheat_processes()
    if ac_proc is not None:
        raise SafetyBlockError(
            "anti_cheat",
            f"Phát hiện Anti-Cheat ({ac_proc}) đang chạy — Đã khóa Text Hook để bảo vệ tài khoản. Hãy tắt Text Hook để dùng OCR.",
        )

    return verify_target_process(pid, game_exe)


__all__ = [
    "SafetyBlockError",
    "SafetyReason",
    "preflight_check",
    "scan_anti_cheat_files",
    "scan_anti_cheat_processes",
    "verify_child_process",
    "verify_target_process",
]
