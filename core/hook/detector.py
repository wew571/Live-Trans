"""Zero-touch passive game engine classifier, PE import/CLI probe, and Chromium renderer finder."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
import struct
import sys
from typing import BinaryIO, Literal

__all__ = [
    "EngineId",
    "EngineProfile",
    "detect_engine",
    "find_chromium_renderer_pids",
    "has_pe_cli_header",
    "has_pe_export",
    "has_win32_text_or_dynamic_imports",
    "resolve_nscripter_coff_symbols",
    "resolve_pe_coff_symbols",
]

EngineId = Literal[
    "renpy",
    "kirikiri",
    "artemis",
    "rgss",
    "nscripter",
    "softpal",
    "exhibit",
    "advhd",
    "bgi",
    "catsystem2",
    "siglus",
    "reallive",
    "yuris",
    "qlie",
    "majiro",
    "lucasystem",
    "nexas",
    "cmvs",
    "systemnnn",
    "unity",
    "dotnet",
    "webview",
    "unreal",
    "godot",
    "unknown_gdi",
    "unknown_native",
]


@dataclass(frozen=True)
class EngineProfile:
    engine_id: EngineId
    display_name: str
    scripts: tuple[str, ...]
    unsupported_reason: str | None = None
    use_child_renderer: bool = False


_LIBRARY_ROOTS = frozenset(
    {
        "common",
        "steamapps",
        "games",
        "program files",
        "program files (x86)",
    }
)

_TEXT_IMPORT_DLLS = frozenset(
    {
        "gdi32.dll",
        "user32.dll",
        "usp10.dll",
        "dwrite.dll",
        "gdiplus.dll",
        "sdl_ttf.dll",
        "sdl2_ttf.dll",
        "sdl3_ttf.dll",
    }
)

_DYNAMIC_LOADER_DLLS = frozenset(
    {
        "kernel32.dll",
        "kernelbase.dll",
    }
)

_DYNAMIC_LOADER_APIS = frozenset(
    {
        b"LoadLibraryA",
        b"LoadLibraryW",
        b"LoadLibraryExA",
        b"LoadLibraryExW",
        b"GetProcAddress",
    }
)

_UNITY_PROFILE = EngineProfile("unity", "Unity", ("unity.js", "auto_discover.js"), None, False)
_UNREAL_PROFILE = EngineProfile(
    "unreal", "Unreal Engine", ("unreal.js", "auto_discover.js"), None, False
)
_GODOT_PROFILE = EngineProfile("godot", "Godot", ("godot.js", "auto_discover.js"), None, False)
_GODOT_DOTNET_PROFILE = EngineProfile(
    "godot", "Godot", ("godot.js", "dotnet.js", "auto_discover.js"), None, False
)
_WEBVIEW_PROFILE = EngineProfile(
    "webview", "NW.js / Electron", ("webview.js", "auto_discover.js"), None, True
)
_RENPY_PROFILE = EngineProfile(
    "renpy", "Ren'Py", ("renpy.js", "auto_discover.js"), None, False
)
_ARTEMIS_PROFILE = EngineProfile(
    "artemis", "Artemis", ("artemis.js", "win32_gdi.js", "auto_discover.js"), None, False
)
_RGSS_PROFILE = EngineProfile(
    "rgss", "RPG Maker (RGSS)", ("rgss.js", "auto_discover.js"), None, False
)
_KIRIKIRI_PROFILE = EngineProfile(
    "kirikiri", "Kirikiri", ("kirikiri.js", "win32_gdi.js", "auto_discover.js"), None, False
)
_NSCRIPTER_PROFILE = EngineProfile(
    "nscripter",
    "NScripter / ONScripter",
    ("nscripter.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_SOFTPAL_PROFILE = EngineProfile(
    "softpal",
    "Softpal / Pal",
    ("softpal.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_EXHIBIT_PROFILE = EngineProfile(
    "exhibit",
    "ExHIBIT",
    ("exhibit.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_ADVHD_PROFILE = EngineProfile(
    "advhd",
    "AdvHD / WillPlus",
    ("advhd.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_BGI_PROFILE = EngineProfile(
    "bgi",
    "BGI / Ethornell",
    ("bgi.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_CATSYSTEM2_PROFILE = EngineProfile(
    "catsystem2",
    "CatSystem2",
    ("catsystem2.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_SIGLUS_PROFILE = EngineProfile(
    "siglus",
    "SiglusEngine",
    ("siglus.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_REALLIVE_PROFILE = EngineProfile(
    "reallive",
    "RealLive",
    ("reallive.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_YURIS_PROFILE = EngineProfile(
    "yuris",
    "YU-RIS",
    ("yuris.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_QLIE_PROFILE = EngineProfile(
    "qlie",
    "QLIE",
    ("qlie.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_MAJIRO_PROFILE = EngineProfile(
    "majiro",
    "Majiro",
    ("majiro.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_LUCASYSTEM_PROFILE = EngineProfile(
    "lucasystem",
    "LucaSystem",
    ("lucasystem.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_NEXAS_PROFILE = EngineProfile(
    "nexas",
    "NeXAS",
    ("nexas.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_CMVS_PROFILE = EngineProfile(
    "cmvs",
    "CMVS",
    ("cmvs.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_SYSTEMNNN_PROFILE = EngineProfile(
    "systemnnn",
    "SystemNNN",
    ("systemnnn.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_DOTNET_PROFILE = EngineProfile(
    "dotnet",
    ".NET / MonoGame",
    ("dotnet.js", "win32_gdi.js", "auto_discover.js"),
    None,
    False,
)
_UNKNOWN_GDI_PROFILE = EngineProfile(
    "unknown_gdi", "Win32 GDI Fallback", ("win32_gdi.js", "auto_discover.js"), None, False
)
_UNKNOWN_NATIVE_PROFILE = EngineProfile(
    "unknown_native", "Unknown Native", ("auto_discover.js",), None, False
)

_DOTNET_MARKER_FILES = (
    "coreclr.dll",
    "hostfxr.dll",
    "MonoGame.Framework.dll",
    "FNA.dll",
    "Microsoft.Xna.Framework.dll",
)

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TH32CS_SNAPPROCESS = 0x00000002
_PROCESS_COMMAND_LINE_INFORMATION = 60
_ERROR_INSUFFICIENT_BUFFER = 122
_STATUS_BUFFER_OVERFLOW = 0x80000005
_STATUS_INFO_LENGTH_MISMATCH = 0xC0000004
_STATUS_BUFFER_TOO_SMALL = 0xC0000023
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_RENDERER_FLAG_RE = re.compile(r"""(?:^|[\s"'])--type=renderer(?=$|[\s"'])""", re.IGNORECASE)
_EXTENSION_FLAG_RE = re.compile(r"""(?:^|[\s"'])--extension-process(?=$|[\s"'])""", re.IGNORECASE)
_EXCLUDED_CHROMIUM_TYPE_RE = re.compile(
    r"""(?:^|[\s"'])--type=(?:gpu-process|utility|crashpad-handler|broker)(?=$|[\s"'])""",
    re.IGNORECASE,
)


class _PROCESSENTRY32W(ctypes.Structure):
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


class _UNICODE_STRING(ctypes.Structure):
    _fields_ = [
        ("Length", wintypes.USHORT),
        ("MaximumLength", wintypes.USHORT),
        ("Buffer", ctypes.c_void_p),
    ]


def _configure_win32_process_apis() -> tuple[ctypes.WinDLL | None, ctypes.WinDLL | None]:
    if sys.platform != "win32":
        return None, None

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    nt = ctypes.WinDLL("ntdll")

    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE

    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL

    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL

    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE

    k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    nt.NtQueryInformationProcess.argtypes = [
        wintypes.HANDLE,
        wintypes.ULONG,
        wintypes.LPVOID,
        wintypes.ULONG,
        ctypes.POINTER(wintypes.ULONG),
    ]
    nt.NtQueryInformationProcess.restype = ctypes.c_long

    return k32, nt


kernel32, ntdll = _configure_win32_process_apis()


def _read_exact(fh: BinaryIO, offset: int, size: int) -> bytes | None:
    if offset < 0 or size < 0:
        return None
    fh.seek(offset)
    chunk = fh.read(size)
    return chunk if len(chunk) == size else None


def _read_cstring(fh: BinaryIO, offset: int, max_len: int = 256) -> bytes | None:
    if offset < 0:
        return None
    fh.seek(offset)
    chunk = fh.read(max_len)
    if not chunk:
        return None
    nul = chunk.find(b"\x00")
    if nul == -1:
        return None
    return chunk[:nul]


def _rva_to_offset(sections: list[tuple[int, int, int, int]], rva: int) -> int | None:
    if rva <= 0:
        return None
    for virtual_address, span, raw_size, raw_ptr in sections:
        if virtual_address <= rva < virtual_address + span:
            delta = rva - virtual_address
            if delta >= raw_size:
                return None
            return raw_ptr + delta
    return None


def _imports_dynamic_loader_api(
    fh: BinaryIO,
    sections: list[tuple[int, int, int, int]],
    oft_rva: int,
    ft_rva: int,
    *,
    pe32_plus: bool,
) -> bool:
    thunk_rvas: list[int] = []
    if oft_rva:
        thunk_rvas.append(oft_rva)
    if ft_rva and ft_rva != oft_rva:
        thunk_rvas.append(ft_rva)

    thunk_size = 8 if pe32_plus else 4
    thunk_fmt = "<Q" if pe32_plus else "<I"
    ordinal_flag = 0x8000000000000000 if pe32_plus else 0x80000000

    for thunk_rva in thunk_rvas:
        thunk_off = _rva_to_offset(sections, thunk_rva)
        if thunk_off is None:
            continue
        for step in range(16384):
            raw_thunk = _read_exact(fh, thunk_off + step * thunk_size, thunk_size)
            if raw_thunk is None:
                break
            (entry,) = struct.unpack(thunk_fmt, raw_thunk)
            if entry == 0:
                break
            if entry & ordinal_flag or entry > 0x7FFFFFFF:
                continue
            hn_off = _rva_to_offset(sections, int(entry))
            if hn_off is None:
                continue
            symbol = _read_cstring(fh, hn_off + 2)
            if symbol in _DYNAMIC_LOADER_APIS:
                return True
    return False


def has_win32_text_or_dynamic_imports(pe_path: Path) -> bool:
    """Return True if a PE32/PE32+ image imports Win32 text DLLs or dynamic loader APIs."""
    path = Path(pe_path)
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            dos = _read_exact(fh, 0, 0x40)
            if dos is None or dos[:2] != b"MZ":
                return False
            (pe_off,) = struct.unpack_from("<I", dos, 0x3C)
            nt_head = _read_exact(fh, pe_off, 24)
            if nt_head is None or nt_head[:4] != b"PE\x00\x00":
                return False

            _, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", nt_head, 4)
            if num_sections == 0 or num_sections > 1024 or opt_size < 112:
                return False

            opt_off = pe_off + 24
            opt = _read_exact(fh, opt_off, opt_size)
            if opt is None:
                return False

            (magic,) = struct.unpack_from("<H", opt, 0)
            if magic == 0x010B:
                pe32_plus = False
                rva_count_off = 92
                import_dir_off = 104
            elif magic == 0x020B:
                pe32_plus = True
                rva_count_off = 108
                import_dir_off = 120
            else:
                return False

            if opt_size < import_dir_off + 8:
                return False
            (num_rva_and_sizes,) = struct.unpack_from("<I", opt, rva_count_off)
            if num_rva_and_sizes < 2:
                return False

            import_rva, import_size = struct.unpack_from("<II", opt, import_dir_off)
            if import_rva == 0 or import_size == 0:
                return False

            sec_table = _read_exact(fh, opt_off + opt_size, num_sections * 40)
            if sec_table is None:
                return False

            sections: list[tuple[int, int, int, int]] = []
            for idx in range(num_sections):
                virtual_size, virtual_address, raw_size, raw_ptr = struct.unpack_from(
                    "<IIII", sec_table, idx * 40 + 8
                )
                span = max(virtual_size, raw_size)
                if span > 0:
                    sections.append((virtual_address, span, raw_size, raw_ptr))

            desc_off = _rva_to_offset(sections, import_rva)
            if desc_off is None:
                return False

            for idx in range(4096):
                raw_desc = _read_exact(fh, desc_off + idx * 20, 20)
                if raw_desc is None:
                    break
                oft_rva, _, _, name_rva, ft_rva = struct.unpack("<IIIII", raw_desc)
                if oft_rva == 0 and name_rva == 0 and ft_rva == 0:
                    break
                if name_rva == 0:
                    continue
                name_off = _rva_to_offset(sections, name_rva)
                if name_off is None:
                    continue
                raw_name = _read_cstring(fh, name_off)
                if not raw_name:
                    continue
                dll_name = raw_name.decode("ascii", errors="ignore").lower()
                if dll_name in _TEXT_IMPORT_DLLS or dll_name.startswith(
                    ("freetype", "libfreetype", "sdl_ttf", "sdl2_ttf", "sdl3_ttf")
                ):
                    return True
                if dll_name in _DYNAMIC_LOADER_DLLS and _imports_dynamic_loader_api(
                    fh, sections, oft_rva, ft_rva, pe32_plus=pe32_plus
                ):
                    return True
    except (OSError, struct.error, ValueError):
        return False
    return False


def has_pe_cli_header(pe_path: Path) -> bool:
    """Return True if a PE32/PE32+ image carries a valid CLR/CLI (COR20) Data Directory #14."""
    path = Path(pe_path)
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            dos = _read_exact(fh, 0, 0x40)
            if dos is None or dos[:2] != b"MZ":
                return False
            (pe_off,) = struct.unpack_from("<I", dos, 0x3C)
            nt_head = _read_exact(fh, pe_off, 24)
            if nt_head is None or nt_head[:4] != b"PE\x00\x00":
                return False

            _, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", nt_head, 4)
            if num_sections == 0 or num_sections > 1024 or opt_size < 112:
                return False

            opt_off = pe_off + 24
            opt = _read_exact(fh, opt_off, opt_size)
            if opt is None:
                return False

            (magic,) = struct.unpack_from("<H", opt, 0)
            if magic == 0x010B:
                rva_count_off = 92
                cli_dir_off = 208
            elif magic == 0x020B:
                rva_count_off = 108
                cli_dir_off = 224
            else:
                return False

            if opt_size < cli_dir_off + 8:
                return False
            (num_rva_and_sizes,) = struct.unpack_from("<I", opt, rva_count_off)
            if num_rva_and_sizes <= 14:
                return False

            cli_rva, cli_size = struct.unpack_from("<II", opt, cli_dir_off)
            if cli_rva == 0 or cli_size < 72:
                return False

            sec_table = _read_exact(fh, opt_off + opt_size, num_sections * 40)
            if sec_table is None:
                return False

            sections: list[tuple[int, int, int, int]] = []
            for idx in range(num_sections):
                virtual_size, virtual_address, raw_size, raw_ptr = struct.unpack_from(
                    "<IIII", sec_table, idx * 40 + 8
                )
                span = max(virtual_size, raw_size)
                if span > 0:
                    sections.append((virtual_address, span, raw_size, raw_ptr))

            cli_off = _rva_to_offset(sections, cli_rva)
            if cli_off is None or _rva_to_offset(sections, cli_rva + 71) is None:
                return False
            if _read_exact(fh, cli_off, 72) is None:
                return False
            return True
    except (OSError, struct.error, ValueError):
        return False


def _is_usable_root(path: Path) -> bool:
    if path == path.parent:
        return False
    return path.name.lower() not in _LIBRARY_ROOTS


def _iter_entries(directory: Path) -> list[Path]:
    try:
        return sorted(directory.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []


def _add_unique(roots: list[Path], candidate: Path) -> None:
    if _is_usable_root(candidate) and candidate not in roots:
        roots.append(candidate)


def _resolve_candidate_roots(game_exe: Path) -> list[Path]:
    game_dir = game_exe.parent
    roots: list[Path] = [game_dir]

    cur = game_dir
    for _ in range(5):
        if not _is_usable_root(cur):
            break
        cur_name = cur.name.lower()
        parent = cur.parent
        parent_usable = _is_usable_root(parent)
        parent_name = parent.name.lower() if parent_usable else ""

        if (cur_name.startswith("py") or cur_name.startswith("win")) and parent_name == "lib":
            _add_unique(roots, parent.parent)
        elif cur_name == "binaries":
            if parent_name == "engine":
                _add_unique(roots, parent.parent)
            elif parent_usable:
                _add_unique(roots, parent)
                outer = parent.parent
                if _is_usable_root(outer) and (
                    (outer / "Engine" / "Binaries").is_dir() or (outer / "renpy").is_dir()
                ):
                    _add_unique(roots, outer)

        cur = parent
    return roots


def _has_file_matching(directory: Path, predicate: Callable[[str], bool]) -> bool:
    for entry in _iter_entries(directory):
        try:
            if entry.is_file() and predicate(entry.name.lower()):
                return True
        except OSError:
            continue
    return False


def _is_unity(game_exe: Path, game_dir: Path) -> bool:
    if (game_dir / "UnityPlayer.dll").is_file() or (game_dir / "GameAssembly.dll").is_file():
        return True
    return (game_dir / f"{game_exe.stem}_Data" / "Managed").is_dir()


def _has_pak_files(paks_dir: Path) -> bool:
    return paks_dir.is_dir() and _has_file_matching(paks_dir, lambda n: n.endswith(".pak"))


def _root_has_unreal_paks(root: Path) -> bool:
    if _has_pak_files(root / "Content" / "Paks"):
        return True
    for child in _iter_entries(root):
        try:
            if child.is_dir() and child.name.lower() != "engine":
                if _has_pak_files(child / "Content" / "Paks"):
                    return True
        except OSError:
            continue
    return False


def _is_unreal(roots: list[Path], game_dir: Path) -> bool:
    for root in roots:
        if (root / "Engine" / "Binaries").is_dir() and _root_has_unreal_paks(root):
            return True
    if _has_pak_files(game_dir / "Content" / "Paks") and _is_usable_root(game_dir.parent):
        if (game_dir.parent / "Engine" / "Binaries").is_dir():
            return True
    return False


def _has_gdpc_magic(pck_path: Path) -> bool:
    try:
        with pck_path.open("rb") as fh:
            return fh.read(4) == b"GDPC"
    except OSError:
        return False


def _is_godot(game_exe: Path, game_dir: Path) -> bool:
    stem_pck = game_dir / f"{game_exe.stem}.pck"
    checked: set[Path] = set()
    if stem_pck.is_file():
        checked.add(stem_pck)
        if _has_gdpc_magic(stem_pck):
            return True
    for entry in _iter_entries(game_dir):
        if entry in checked:
            continue
        try:
            if entry.is_file() and entry.name.lower().endswith(".pck") and _has_gdpc_magic(entry):
                return True
        except OSError:
            continue
    return False


def _is_renpy_python_dll(lower_name: str) -> bool:
    return lower_name == "python27.dll" or (
        lower_name.startswith("python3") and lower_name.endswith(".dll")
    )


def _is_renpy(roots: list[Path]) -> bool:
    renpy_exts = (".rpa", ".rpy", ".rpyc")
    for root in roots:
        if (root / "renpy").is_dir():
            return True
        game_sub = root / "game"
        if game_sub.is_dir():
            if _has_file_matching(game_sub, lambda n: n.endswith(renpy_exts)):
                return True
            for sub in _iter_entries(game_sub):
                try:
                    if sub.is_dir() and _has_file_matching(sub, lambda n: n.endswith(renpy_exts)):
                        return True
                except OSError:
                    continue
        lib_sub = root / "lib"
        if lib_sub.is_dir():
            if _has_file_matching(lib_sub, _is_renpy_python_dll):
                return True
            for sub in _iter_entries(lib_sub):
                try:
                    if sub.is_dir() and _has_file_matching(sub, _is_renpy_python_dll):
                        return True
                except OSError:
                    continue
    return False


def _is_artemis(roots: list[Path]) -> bool:
    for root in roots:
        if (root / "root.pfs").is_file():
            return True
        if _has_file_matching(root, lambda n: n.endswith(".pfs") or n.endswith(".pfs.000")):
            return True
    return False


def _is_rgss_dll(lower_name: str) -> bool:
    return lower_name.endswith(".dll") and lower_name.startswith(("rgss1", "rgss2", "rgss3"))


def _is_rgss(roots: list[Path]) -> bool:
    rgss_archives = (".rgssad", ".rgss2a", ".rgss3a")
    for root in roots:
        if _has_file_matching(root, lambda n: n.endswith(rgss_archives)):
            return True
        if _has_file_matching(root, _is_rgss_dll):
            return True
        sys_dir = root / "System"
        if sys_dir.is_dir() and _has_file_matching(sys_dir, _is_rgss_dll):
            return True
    return False


def _is_kirikiri_plugin(lower_name: str) -> bool:
    if lower_name.startswith("tp_stub."):
        return True
    return lower_name.endswith(".dll") and lower_name.startswith(("krkr", "tvp"))


def _is_kirikiri(roots: list[Path]) -> bool:
    for root in roots:
        if _has_file_matching(root, lambda n: n.endswith(".xp3")):
            return True
        if _has_file_matching(root, _is_kirikiri_plugin):
            return True
        plugin_dir = root / "plugin"
        if plugin_dir.is_dir() and _has_file_matching(plugin_dir, _is_kirikiri_plugin):
            return True
    return False


_NSCRIPTER_EXACT_SCRIPTS = frozenset({"nscript.dat", "nscript.___", "0.utf"})
_NSCRIPTER_CFG_MARKERS = frozenset({"ons.cfg", "pns.cfg"})


def _is_nscripter(roots: list[Path], exe_path: Path) -> bool:
    exe_lower = exe_path.name.lower()
    exe_has_brand = any(tok in exe_lower for tok in ("onscripter", "ponscripter", "nscr"))
    for root in roots:
        names: set[str] = set()
        for entry in _iter_entries(root):
            try:
                if entry.is_file():
                    names.add(entry.name.lower())
            except OSError:
                continue
        if not names:
            continue
        if names & _NSCRIPTER_EXACT_SCRIPTS:
            return True
        if any(n.endswith((".nsa", ".sar")) for n in names):
            return True
        has_plain_script = "0.txt" in names or "00.txt" in names
        has_cfg = bool(names & _NSCRIPTER_CFG_MARKERS)
        if has_cfg and (has_plain_script or "default.ttf" in names or any(n.startswith("sdl") and n.endswith(".dll") for n in names)):
            return True
        if has_plain_script and (
            exe_has_brand
            or ("default.ttf" in names and any(n.startswith("sdl") and n.endswith(".dll") for n in names))
            or any(
                n.endswith((".exe", ".dll")) and any(tok in n for tok in ("onscripter", "ponscripter", "nscr"))
                for n in names
            )
        ):
            return True
    return False


def resolve_pe_coff_symbols(
    pe_path: Path,
    matchers: dict[str, Callable[[str], bool]],
) -> dict[str, int]:
    """Read standard PE/COFF `.text` symbol RVAs from disk (used for unstripped MinGW binaries)."""
    path = Path(pe_path)
    resolved: dict[str, int] = {}
    if not matchers:
        return resolved
    try:
        if not path.is_file():
            return resolved
        with path.open("rb") as fh:
            dos = _read_exact(fh, 0, 0x40)
            if dos is None or dos[:2] != b"MZ":
                return resolved
            (pe_off,) = struct.unpack_from("<I", dos, 0x3C)
            nt_head = _read_exact(fh, pe_off, 24)
            if nt_head is None or nt_head[:4] != b"PE\x00\x00":
                return resolved
            _, num_sections, _, ptr_sym, num_sym, opt_size, _ = struct.unpack_from(
                "<HHIIIHH", nt_head, 4
            )
            if ptr_sym == 0 or num_sym == 0 or num_sym > 500_000 or num_sections == 0 or num_sections > 256:
                return resolved

            sec_table = _read_exact(fh, pe_off + 24 + opt_size, num_sections * 40)
            if sec_table is None:
                return resolved
            sec_vaddrs: list[int] = []
            for idx in range(num_sections):
                (_, vaddr, _, _) = struct.unpack_from("<IIII", sec_table, idx * 40 + 8)
                sec_vaddrs.append(int(vaddr))

            sym_bytes_len = num_sym * 18
            sym_data = _read_exact(fh, ptr_sym, sym_bytes_len)
            if sym_data is None:
                return resolved

            strtab_off = ptr_sym + sym_bytes_len
            strtab_hdr = _read_exact(fh, strtab_off, 4)
            if strtab_hdr is None:
                return resolved
            (strtab_len,) = struct.unpack("<I", strtab_hdr)
            if strtab_len < 4 or strtab_len > 32 * 1024 * 1024:
                return resolved
            strtab = _read_exact(fh, strtab_off, strtab_len)
            if strtab is None:
                return resolved

            remaining = dict(matchers)
            idx = 0
            while idx < num_sym and remaining:
                rec_off = idx * 18
                raw_name = sym_data[rec_off : rec_off + 8]
                val, sec_num, _, storage_class, num_aux = struct.unpack_from(
                    "<IhHBB", sym_data, rec_off + 8
                )
                idx += 1 + num_aux
                if sec_num <= 0 or sec_num > len(sec_vaddrs) or storage_class not in (2, 3):
                    continue
                z, str_off = struct.unpack("<II", raw_name)
                if z == 0:
                    if str_off < 4 or str_off >= strtab_len:
                        continue
                    end = strtab.find(b"\x00", str_off)
                    if end == -1:
                        continue
                    sym_name = strtab[str_off:end].decode("ascii", errors="ignore")
                else:
                    sym_name = raw_name.rstrip(b"\x00").decode("ascii", errors="ignore")
                if not sym_name:
                    continue
                rva = sec_vaddrs[sec_num - 1] + int(val)
                if rva <= 0:
                    continue
                for role in list(remaining):
                    if remaining[role](sym_name):
                        resolved[role] = rva
                        del remaining[role]
    except (OSError, struct.error, ValueError):
        return resolved
    return resolved


def has_pe_export(pe_path: Path, export_names: frozenset[bytes] | set[bytes]) -> bool:
    """Return True if a PE32/PE32+ image exports any symbol name in export_names."""
    if not export_names:
        return False
    path = Path(pe_path)
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            dos = _read_exact(fh, 0, 0x40)
            if dos is None or dos[:2] != b"MZ":
                return False
            (pe_off,) = struct.unpack_from("<I", dos, 0x3C)
            nt_head = _read_exact(fh, pe_off, 24)
            if nt_head is None or nt_head[:4] != b"PE\x00\x00":
                return False

            _, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", nt_head, 4)
            if num_sections == 0 or num_sections > 1024 or opt_size < 104:
                return False

            opt_off = pe_off + 24
            opt = _read_exact(fh, opt_off, opt_size)
            if opt is None:
                return False

            (magic,) = struct.unpack_from("<H", opt, 0)
            if magic == 0x010B:
                rva_count_off = 92
                export_dir_off = 96
            elif magic == 0x020B:
                rva_count_off = 108
                export_dir_off = 112
            else:
                return False

            if opt_size < export_dir_off + 8:
                return False
            (num_rva_and_sizes,) = struct.unpack_from("<I", opt, rva_count_off)
            if num_rva_and_sizes < 1:
                return False

            export_rva, export_size = struct.unpack_from("<II", opt, export_dir_off)
            if export_rva == 0 or export_size < 40:
                return False

            sec_table = _read_exact(fh, opt_off + opt_size, num_sections * 40)
            if sec_table is None:
                return False

            sections: list[tuple[int, int, int, int]] = []
            for idx in range(num_sections):
                virtual_size, virtual_address, raw_size, raw_ptr = struct.unpack_from(
                    "<IIII", sec_table, idx * 40 + 8
                )
                span = max(virtual_size, raw_size)
                if span > 0:
                    sections.append((virtual_address, span, raw_size, raw_ptr))

            exp_off = _rva_to_offset(sections, export_rva)
            if exp_off is None:
                return False
            exp_hdr = _read_exact(fh, exp_off, 40)
            if exp_hdr is None:
                return False
            _, _, _, _, _, _, _, num_names, _, ent_rva, _ = struct.unpack_from(
                "<IIHHIIIIIII", exp_hdr, 0
            )
            if num_names <= 0 or num_names > 65536 or ent_rva == 0:
                return False
            ent_off = _rva_to_offset(sections, ent_rva)
            if ent_off is None:
                return False
            ent_bytes = _read_exact(fh, ent_off, num_names * 4)
            if ent_bytes is None:
                return False

            for idx in range(num_names):
                (name_rva,) = struct.unpack_from("<I", ent_bytes, idx * 4)
                name_off = _rva_to_offset(sections, name_rva)
                if name_off is None:
                    continue
                sym = _read_cstring(fh, name_off)
                if sym in export_names:
                    return True
    except (OSError, struct.error, ValueError):
        return False
    return False


_SOFTPAL_PAL_EXPORTS = frozenset(
    {
        b"PalFontDrawText",
        b"PalSpriteCreateText",
        b"PalSpriteCreateTextEx",
    }
)


def _find_case_insensitive_file(directory: Path, lower_name: str) -> Path | None:
    for entry in _iter_entries(directory):
        try:
            if entry.is_file() and entry.name.lower() == lower_name:
                return entry
        except OSError:
            continue
    return None


def _has_softpal_pac_magic(roots: list[Path]) -> bool:
    checked = 0
    for root in roots:
        for entry in _iter_entries(root):
            try:
                if not entry.is_file() or not entry.name.lower().endswith(".pac"):
                    continue
                with entry.open("rb") as fh:
                    if fh.read(4) == b"PAC ":
                        return True
                checked += 1
                if checked >= 8:
                    return False
            except OSError:
                continue
    return False


def _is_softpal(roots: list[Path]) -> bool:
    pal_dll: Path | None = None
    for root in roots:
        dll_dir = root / "dll"
        if dll_dir.is_dir():
            pal_dll = _find_case_insensitive_file(dll_dir, "pal.dll")
            if pal_dll is not None:
                break
        pal_dll = _find_case_insensitive_file(root, "pal.dll")
        if pal_dll is not None:
            break

    if pal_dll is None:
        return False

    if has_pe_export(pal_dll, _SOFTPAL_PAL_EXPORTS):
        return True
    if _has_softpal_pac_magic(roots):
        return True
    for root in roots:
        if (
            _find_case_insensitive_file(root, "script.src") is not None
            or _find_case_insensitive_file(root, "text.dat") is not None
        ):
            return True
    return False


_EXHIBIT_RESIDENT_EXPORTS = frozenset(
    {
        b"?setHistory@RetouchPrintManager@@QAEXHHPBD0K@Z",
        b"?setHistory@RetouchPrintManager@@QEAAXHHPBD0K@Z",
        b"?printSub@RetouchPrintManager@@AAEXPBDK@Z",
        b"?printEx@RetouchPrintManager@@QAEXHHPBD0KK@Z",
        b"?printEx@RetouchPrintManager@@QEAAXHHPBD0KK@Z",
        b"?printEx@RetouchPrintManager@@QAEXHHPBD0KK0@Z",
        b"?printEx@RetouchPrintManager@@QEAAXHHPBD0KK0@Z",
        b"?print@RetouchPrintManager@@QAEXHHPBD0_NK@Z",
    }
)


def _is_exhibit(roots: list[Path]) -> bool:
    resident_dll: Path | None = None
    for root in roots:
        resident_dll = _find_case_insensitive_file(root, "resident.dll")
        if resident_dll is not None:
            break
        dll_dir = root / "dll"
        if dll_dir.is_dir():
            resident_dll = _find_case_insensitive_file(dll_dir, "resident.dll")
            if resident_dll is not None:
                break

    if resident_dll is None:
        return False

    for root in roots:
        if _find_case_insensitive_file(root, "exhibit.ini") is not None:
            return True
        if _has_file_matching(root, lambda n: n.endswith((".rld", ".gyu", ".gy2"))):
            return True
        rld_dir = root / "rld"
        if rld_dir.is_dir() and _has_file_matching(rld_dir, lambda n: n.endswith(".rld")):
            return True
        res_dir = root / "res"
        if res_dir.is_dir() and _has_file_matching(res_dir, lambda n: n.endswith((".gyu", ".gy2"))):
            return True

    return has_pe_export(resident_dll, _EXHIBIT_RESIDENT_EXPORTS)


_ADVHD_COMPETING_ARC_MAGICS = (
    b"PackFile",
    b"BURIKO ARC20",
    b"MajiroArcV",
    b"ARCX",
    b"SARC",
    b"ARCV",
    b"GXP\x00",
)

_ADVHD_ARC_CANDIDATE_NAMES = (
    "rio.arc",
    "rio1.arc",
    "script.arc",
    "script2.arc",
    "chip1.arc",
    "sysgraphic.arc",
)

_ADVHD_ARCHIVE_INNER_EXTS = (
    ".ws2",
    ".wsc",
    ".lua",
    ".inc",
    ".pna",
    ".mos",
    ".ogg",
    ".wav",
    ".png",
    ".fx",
    ".wip",
    ".msk",
    ".txt",
    ".dat",
    ".bin",
)


def _is_advhd_v2_arc(path: Path) -> bool:
    """Validate AdvHD v2 .arc binary header (uint32 count, uint32 index_size, offset==0, UTF-16LE name)."""
    try:
        file_size = path.stat().st_size
        if file_size < 24:
            return False
        with path.open("rb") as fh:
            hdr = fh.read(512)
    except OSError:
        return False

    if len(hdr) < 24:
        return False
    for magic in _ADVHD_COMPETING_ARC_MAGICS:
        if hdr.startswith(magic):
            return False

    file_count, index_size = struct.unpack_from("<II", hdr, 0)
    if file_count < 1 or file_count > 200_000:
        return False
    if index_size < file_count * 10 or 8 + index_size > file_size:
        return False

    first_size, first_offset = struct.unpack_from("<II", hdr, 8)
    if first_offset != 0 or first_size == 0 or 8 + index_size + first_size > file_size:
        return False

    # First entry name is a NUL-terminated UTF-16LE filename starting at offset 16.
    end = 16
    limit = min(len(hdr) - 1, 16 + 256)
    found_nul = False
    while end < limit:
        if hdr[end] == 0 and hdr[end + 1] == 0:
            found_nul = True
            break
        end += 2
    if not found_nul or end <= 16:
        return False

    try:
        first_name = hdr[16:end].decode("utf-16-le")
    except UnicodeDecodeError:
        return False

    lower_name = first_name.strip().lower()
    if len(lower_name) < 3 or "." not in lower_name:
        return False
    if any(ord(ch) < 0x20 for ch in lower_name):
        return False
    return lower_name.endswith(_ADVHD_ARCHIVE_INNER_EXTS)


def _pe_has_advhd_markers(exe_path: Path) -> bool:
    """Read-only check for WillPlus / AdvHD version strings in executable metadata."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    markers = (
        b"A\x00d\x00v\x00H\x00D\x00",
        b"W\x00i\x00l\x00l\x00P\x00l\x00u\x00s\x00",
        b"LegacyGame__lua_",
    )
    return any(marker in data for marker in markers)


def _is_advhd(exe_path: Path, roots: list[Path]) -> bool:
    if exe_path.name.lower() == "advhd.exe":
        return True

    for root in roots:
        if _find_case_insensitive_file(root, "advhdlang.dll") is not None:
            return True
        if _find_case_insensitive_file(root, "advhd.ini") is not None:
            return True
        dll_dir = root / "dll"
        if dll_dir.is_dir() and _find_case_insensitive_file(dll_dir, "advhdlang.dll") is not None:
            return True

    for root in roots:
        for arc_name in _ADVHD_ARC_CANDIDATE_NAMES:
            arc = _find_case_insensitive_file(root, arc_name)
            if arc is not None and _is_advhd_v2_arc(arc):
                return True
        try:
            for entry in root.iterdir():
                if not entry.is_file():
                    continue
                low = entry.name.lower()
                if low.startswith("scn") and low.endswith(".arc") and _is_advhd_v2_arc(entry):
                    return True
        except OSError:
            pass

    # Legacy AdvHD v1 fallback (non-competing Rio.arc + Chip/Pna/SysGraphic.arc + PE marker)
    for root in roots:
        rio = _find_case_insensitive_file(root, "rio.arc")
        if rio is None:
            continue
        has_companion = any(
            _find_case_insensitive_file(root, nm) is not None
            for nm in ("chip.arc", "chip1.arc", "pna.arc", "sysgraphic.arc")
        )
        if not has_companion:
            continue
        try:
            with rio.open("rb") as fh:
                head = fh.read(16)
        except OSError:
            continue
        if any(head.startswith(m) for m in _ADVHD_COMPETING_ARC_MAGICS):
            continue
        if _pe_has_advhd_markers(exe_path):
            return True

    return False


_BGI_ARC_MAGICS = (b"BURIKO ARC20", b"PackFile    ")
_BGI_PRIORITY_ARC_NAMES = ("sysgrp.arc", "sysprg.arc", "system.arc", "data01000.arc")
_BGI_MARKER_FILES = ("bgi.gdb", "bgi.hvl", "bgi.itl")
_BGI_EXE_NAMES = ("bgi.exe", "ethornell.exe")


def _has_bgi_arc_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(12)
        return head in _BGI_ARC_MAGICS
    except OSError:
        return False


def _pe_has_bgi_markers(exe_path: Path) -> bool:
    """Read-only check for BGI / Ethornell signatures in executable metadata."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    markers = (
        b"Ethornell - BURIKO General Interpreter",
        b"BurikoGeneralInterpreter",
        b".?AVCProcDspMsgEx@@",
    )
    return any(marker in data for marker in markers)


def _is_bgi(exe_path: Path, roots: list[Path]) -> bool:
    if exe_path.name.lower() in _BGI_EXE_NAMES:
        return True

    for root in roots:
        for marker in _BGI_MARKER_FILES:
            if _find_case_insensitive_file(root, marker) is not None:
                return True

        checked: set[Path] = set()
        for arc_name in _BGI_PRIORITY_ARC_NAMES:
            arc = _find_case_insensitive_file(root, arc_name)
            if arc is not None:
                checked.add(arc)
                if _has_bgi_arc_magic(arc):
                    return True

        extra_checked = 0
        for entry in _iter_entries(root):
            if entry in checked:
                continue
            try:
                if not entry.is_file() or not entry.name.lower().endswith(".arc"):
                    continue
            except OSError:
                continue
            if _has_bgi_arc_magic(entry):
                return True
            extra_checked += 1
            if extra_checked >= 16:
                break

    return _pe_has_bgi_markers(exe_path)


_CS2_EXE_NAMES = ("cs2.exe", "cs2_debug.exe", "catsystem2.exe")
_CS2_MARKER_DLLS = ("cs2conf.dll", "cs2confx.dll")
_CS2_PRIORITY_INT_NAMES = ("scene.int", "config.int", "fes.int", "kcs.int")
_CS2_SUBDIRS = ("GameData", "data", "boot", "scene")


def _has_file_magic(path: Path, magic: bytes) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(len(magic)) == magic
    except OSError:
        return False


def _dir_has_catsystem2_files(directory: Path) -> bool:
    for dll_name in _CS2_MARKER_DLLS:
        if _find_case_insensitive_file(directory, dll_name) is not None:
            return True

    checked: set[Path] = set()
    for int_name in _CS2_PRIORITY_INT_NAMES:
        arc = _find_case_insensitive_file(directory, int_name)
        if arc is not None:
            checked.add(arc)
            if _has_file_magic(arc, b"KIF\x00"):
                return True

    int_checked = 0
    hg3_checked = 0
    cst_checked = 0
    for entry in _iter_entries(directory):
        if entry in checked:
            continue
        try:
            if not entry.is_file():
                continue
            low = entry.name.lower()
        except OSError:
            continue
        if low.endswith(".int") and int_checked < 16:
            int_checked += 1
            if _has_file_magic(entry, b"KIF\x00"):
                return True
        elif low.endswith(".hg3") and hg3_checked < 8:
            hg3_checked += 1
            if _has_file_magic(entry, b"HG-3"):
                return True
        elif low.endswith(".cst") and cst_checked < 8:
            cst_checked += 1
            if _has_file_magic(entry, b"CatScene"):
                return True
    return False


def _pe_has_catsystem2_markers(exe_path: Path) -> bool:
    """Read-only check for CatSystem2 / CoreSystem2 signatures in executable metadata."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    markers = (
        b"CoreSystem2",
        b"C\x00o\x00r\x00e\x00S\x00y\x00s\x00t\x00e\x00m\x002\x00",
        b".?AVkcTaskStringPlane2@@",
        b".?AVkcTaskStringPlaneUTF8@@",
        b".?AVkcFEScriptObjLogString@@",
    )
    return any(marker in data for marker in markers)


def _is_catsystem2(exe_path: Path, roots: list[Path]) -> bool:
    if exe_path.name.lower() in _CS2_EXE_NAMES:
        return True

    for root in roots:
        if _dir_has_catsystem2_files(root):
            return True
        for sub_name in _CS2_SUBDIRS:
            sub = root / sub_name
            if not sub.is_dir():
                continue
            if sub_name.lower() in ("gamedata", "data") and _find_case_insensitive_file(sub, "cs2.exe") is not None:
                return True
            if _dir_has_catsystem2_files(sub):
                return True

    return _pe_has_catsystem2_markers(exe_path)


_SIGLUS_SUBDIRS = (
    ("StartData", "GameData"),
    ("GameData",),
    ("StartData",),
)


def _dir_has_siglus_files(directory: Path) -> bool:
    if _find_case_insensitive_file(directory, "siglusengine.exe") is not None:
        return True
    scene_pck = _find_case_insensitive_file(directory, "scene.pck")
    if scene_pck is not None and not _has_file_magic(scene_pck, b"GDPC"):
        if _find_case_insensitive_file(directory, "gameexe.dat") is not None:
            return True
    return False


def _pe_has_siglus_markers(exe_path: Path) -> bool:
    """Read-only check for SiglusEngine metadata markers inside executable."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    if b".?AVC_elm_mwnd_list@@" in data:
        return True
    if b"S\x00i\x00g\x00l\x00u\x00s\x00E\x00n\x00g\x00i\x00n\x00e\x00" in data:
        return True
    if (
        b"S\x00c\x00e\x00n\x00e\x00.\x00p\x00c\x00k\x00" in data
        and b"G\x00a\x00m\x00e\x00e\x00x\x00e\x00.\x00d\x00a\x00t\x00" in data
    ):
        return True
    return False


def _is_siglus(exe_path: Path, roots: list[Path]) -> bool:
    low_name = exe_path.name.lower()
    if low_name == "siglusengine.exe" or low_name.startswith("siglusengine"):
        return True

    for root in roots:
        if _dir_has_siglus_files(root):
            return True
        for parts in _SIGLUS_SUBDIRS:
            sub = root.joinpath(*parts)
            if sub.is_dir() and _dir_has_siglus_files(sub):
                return True

    return _pe_has_siglus_markers(exe_path)


_REALLIVE_EXE_NAMES = ("reallive.exe", "reallivemax.exe", "kinetic.exe")
_REALLIVE_SUBDIRS = ("REALLIVEDATA", "GameData", "data")


def _dir_has_reallive_files(directory: Path) -> bool:
    for marker in ("reallive.exe", "reallivemax.exe", "rl_d3d.dll"):
        if _find_case_insensitive_file(directory, marker) is not None:
            return True
    if _find_case_insensitive_file(directory, "gameexe.ini") is not None:
        if _find_case_insensitive_file(directory, "seen.txt") is not None:
            return True
        for entry in _iter_entries(directory):
            try:
                if entry.is_dir() and entry.name.lower() == "dat":
                    if _find_case_insensitive_file(entry, "seen.txt") is not None:
                        return True
            except OSError:
                continue
    return False


def _pe_has_reallive_markers(exe_path: Path) -> bool:
    """Read-only check for RealLive metadata markers inside executable."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    if b"CCOM_MSGBK" in data:
        return True
    if b"R\x00e\x00a\x00l\x00L\x00i\x00v\x00e\x00" in data:
        return True
    if b"Gameexe.ini" in data and b"Seen.txt" in data:
        return True
    return False


def _is_reallive(exe_path: Path, roots: list[Path]) -> bool:
    low_name = exe_path.name.lower()
    if low_name in _REALLIVE_EXE_NAMES or low_name.startswith("reallive"):
        return True

    for root in roots:
        if _dir_has_reallive_files(root):
            return True
        for sub_name in _REALLIVE_SUBDIRS:
            sub = root / sub_name
            if sub.is_dir() and _dir_has_reallive_files(sub):
                return True

    return _pe_has_reallive_markers(exe_path)


_YURIS_PRIORITY_YPF_NAMES = ("ysbin.ypf", "sn.ypf", "bn.ypf", "cg.ypf", "cgsys.ypf")
_YURIS_YBN_MAGICS = (b"YSTB", b"YSCM", b"YSLB", b"YSVR", b"YSER")
_YURIS_SUBDIRS = ("pac", "ysbin", "data")


def _dir_has_yuris_files(directory: Path) -> bool:
    if (
        _find_case_insensitive_file(directory, "yscfg.dat") is not None
        and _find_case_insensitive_file(directory, "yssfs.dat") is not None
    ):
        return True

    checked: set[Path] = set()
    for ypf_name in _YURIS_PRIORITY_YPF_NAMES:
        arc = _find_case_insensitive_file(directory, ypf_name)
        if arc is not None:
            checked.add(arc)
            if _has_file_magic(arc, b"YPF\x00"):
                return True

    ypf_checked = 0
    ybn_checked = 0
    for entry in _iter_entries(directory):
        if entry in checked:
            continue
        try:
            if not entry.is_file():
                continue
            low = entry.name.lower()
        except OSError:
            continue
        if low.endswith(".ypf") and ypf_checked < 16:
            ypf_checked += 1
            if _has_file_magic(entry, b"YPF\x00"):
                return True
        elif low.endswith(".ybn") and ybn_checked < 16:
            ybn_checked += 1
            try:
                with entry.open("rb") as fh:
                    if fh.read(4) in _YURIS_YBN_MAGICS:
                        return True
            except OSError:
                continue
    return False


def _pe_has_yuris_markers(exe_path: Path) -> bool:
    """Read-only check for YU-RIS signatures inside executable metadata."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    markers = (
        b"YU-RIS Debug Info.",
        b"YU-RISCompilerFileMapObject",
        b"ysbin\\yst%05d.ybn",
        b"ysbin\\ysc.ybn",
    )
    return any(marker in data for marker in markers)


def _is_yuris(exe_path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if _dir_has_yuris_files(root):
            return True
        for sub_name in _YURIS_SUBDIRS:
            sub = root / sub_name
            if sub.is_dir() and _dir_has_yuris_files(sub):
                return True

    return _pe_has_yuris_markers(exe_path)


_QLIE_PRIORITY_PACK_NAMES = ("data0.pack", "data1.pack", "data2.pack", "data3.pack")
_QLIE_SUBDIRS = ("gamedata", "dll", "data")


def _has_qlie_pack_tail_magic(pack_path: Path) -> bool:
    """QLIE archives store a `FilePackVerX.Y` signature near the end of the file."""
    try:
        size = pack_path.stat().st_size
        if size < 16:
            return False
        read_len = min(512, size)
        with pack_path.open("rb") as fh:
            fh.seek(size - read_len)
            tail = fh.read(read_len)
        return b"FilePackVer" in tail
    except OSError:
        return False


def _dir_has_qlie_files(directory: Path) -> bool:
    fkey = _find_case_insensitive_file(directory, "key.fkey")
    if fkey is not None and _has_file_magic(fkey, b"KeyFile ver"):
        return True

    checked: set[Path] = set()
    for pack_name in _QLIE_PRIORITY_PACK_NAMES:
        pack = _find_case_insensitive_file(directory, pack_name)
        if pack is not None:
            checked.add(pack)
            if _has_qlie_pack_tail_magic(pack):
                return True

    pack_checked = 0
    for entry in _iter_entries(directory):
        if entry in checked:
            continue
        try:
            if not entry.is_file():
                continue
            low = entry.name.lower()
        except OSError:
            continue
        if low.endswith(".pack") and pack_checked < 16:
            pack_checked += 1
            if _has_qlie_pack_tail_magic(entry):
                return True
    return False


def _pe_has_qlie_markers(exe_path: Path) -> bool:
    """Read-only check for QLIE Delphi signatures inside executable metadata."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    if b"FilePackVer" in data:
        return True
    if b"\x0bTImoLogData" in data or b"\x0bTMessageLib" in data:
        return True
    if b"Q\x00L\x00I\x00E\x00" in data and (b"HashVer" in data or b"TImo" in data):
        return True
    return False


def _is_qlie(exe_path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if _dir_has_qlie_files(root):
            return True
        for entry in _iter_entries(root):
            try:
                if entry.is_dir() and entry.name.lower() in _QLIE_SUBDIRS:
                    if _dir_has_qlie_files(entry):
                        return True
            except OSError:
                continue

    return _pe_has_qlie_markers(exe_path)


_MAJIRO_PRIORITY_ARC_NAMES = (
    "scenario.arc",
    "scenario1.arc",
    "data.arc",
    "data1.arc",
    "fastdata.arc",
    "fastdata1.arc",
)
_MAJIRO_SUBDIRS = ("data", "gamedata")


def _dir_has_majiro_files(directory: Path) -> bool:
    if _find_case_insensitive_file(directory, "majiro.cfg") is not None:
        return True

    checked: set[Path] = set()
    for arc_name in _MAJIRO_PRIORITY_ARC_NAMES:
        arc = _find_case_insensitive_file(directory, arc_name)
        if arc is not None:
            checked.add(arc)
            if _has_file_magic(arc, b"MajiroArcV"):
                return True

    arc_checked = 0
    mjo_checked = 0
    for entry in _iter_entries(directory):
        if entry in checked:
            continue
        try:
            if not entry.is_file():
                continue
            low = entry.name.lower()
        except OSError:
            continue
        if low.endswith(".arc") and arc_checked < 16:
            arc_checked += 1
            if _has_file_magic(entry, b"MajiroArcV"):
                return True
        elif low.endswith(".mjo") and mjo_checked < 16:
            mjo_checked += 1
            try:
                with entry.open("rb") as fh:
                    head = fh.read(10)
                if head in (b"MajiroObjX", b"MajiroObjV"):
                    return True
            except OSError:
                continue
    return False


def _pe_has_majiro_markers(exe_path: Path) -> bool:
    """Read-only check for Majiro VM signatures inside executable metadata."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    markers = (
        b"MajiroArcV",
        b"MajiroObjX1.000",
        b"MajiroObjV1.000",
        b"MAJIRO_RUNTIME",
        b"MAJIRO_SYSTEM",
    )
    return any(marker in data for marker in markers)


def _is_majiro(exe_path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if _dir_has_majiro_files(root):
            return True
        for entry in _iter_entries(root):
            try:
                if entry.is_dir() and entry.name.lower() in _MAJIRO_SUBDIRS:
                    if _dir_has_majiro_files(entry):
                        return True
            except OSError:
                continue

    return _pe_has_majiro_markers(exe_path)


_LUCASYSTEM_SUBDIRS = ("files", "data")
_LUCASYSTEM_COMPANION_PAKS = frozenset(
    {
        "param.pak",
        "shader.pak",
        "sysse.pak",
        "parts.pak",
        "font__info.pak",
        "font16.pak",
    }
)
_LUCASYSTEM_SCRIPT_HEADER_MARKERS = (
    b"_varset_",
    b"_build_time",
    b"_arflag",
    b"_varstr",
    b"_varnum",
    b"_varname",
    b"_scr_label",
)
_LUCASYSTEM_COMPETING_PAK_MAGICS = (
    b"PACK",
    b"PAK ",
    b"FPK",
    b"KPK",
    b"CPK ",
    b"PK\x03\x04",
)


def _dir_has_lucasystem_font_info(directory: Path) -> bool:
    if _find_case_insensitive_file(directory, "font__info.pak") is not None:
        return True
    checked_dirs = 0
    for entry in _iter_entries(directory):
        try:
            if not entry.is_dir():
                continue
            low = entry.name.lower()
        except OSError:
            continue
        if low.startswith("font"):
            checked_dirs += 1
            if _find_case_insensitive_file(entry, "font__info.pak") is not None:
                return True
            if _find_case_insensitive_file(entry, "fontzc__info.pak") is not None:
                return True
            if _find_case_insensitive_file(entry, "fontzt__info.pak") is not None:
                return True
            if checked_dirs >= 8:
                break
    return False


def _dir_has_lucasystem_companion_pak(directory: Path) -> bool:
    if _dir_has_lucasystem_font_info(directory):
        return True
    for entry in _iter_entries(directory):
        try:
            if entry.is_file() and entry.name.lower() in _LUCASYSTEM_COMPANION_PAKS:
                return True
        except OSError:
            continue
    return False


def _is_lucasystem_script_pak(path: Path, sibling_dir: Path) -> bool:
    """Validate LucaSystem SCRIPT.PAK binary header without matching Unreal/NW.js .pak files."""
    try:
        file_size = path.stat().st_size
        if file_size < 0x30:
            return False
        with path.open("rb") as fh:
            head = fh.read(0x24)
            if len(head) < 0x24:
                return False
            for competing in _LUCASYSTEM_COMPETING_PAK_MAGICS:
                if head.startswith(competing):
                    return False
            hdr_size, file_count, id_start, block_size = struct.unpack_from("<IIII", head, 0)
            if hdr_size < 0x24 or hdr_size >= file_size:
                return False
            if file_count < 1 or file_count > 200_000:
                return False
            if id_start > 0x10000:
                return False
            if block_size < 1 or block_size > 0x10000 or (block_size & (block_size - 1)) != 0:
                return False
            if 0x24 + file_count * 8 > hdr_size:
                return False

            rest_len = min(hdr_size, 16384) - 0x24
            rest = fh.read(rest_len) if rest_len > 0 else b""
    except (OSError, struct.error):
        return False

    if len(rest) >= 8:
        first_blk_off, first_byte_sz = struct.unpack_from("<II", rest, 0)
        first_off = first_blk_off * block_size
        if first_off < hdr_size or first_off + first_byte_sz > file_size:
            return False

    if any(marker in rest for marker in _LUCASYSTEM_SCRIPT_HEADER_MARKERS):
        return True
    return _dir_has_lucasystem_companion_pak(sibling_dir)


def _dir_has_lucasystem_files(directory: Path) -> bool:
    script_pak = _find_case_insensitive_file(directory, "script.pak")
    if script_pak is not None and _is_lucasystem_script_pak(script_pak, directory):
        return True
    if _dir_has_lucasystem_font_info(directory):
        for entry in _iter_entries(directory):
            try:
                if entry.is_file() and entry.name.lower() in _LUCASYSTEM_COMPANION_PAKS:
                    return True
            except OSError:
                continue
    return False


def _pe_has_lucasystem_markers(exe_path: Path) -> bool:
    """Read-only check for LucaSystem .rdata strings/RTTI (works even on SteamStub binaries)."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    if (
        b"S\x00C\x00R\x00I\x00P\x00T\x00.\x00P\x00A\x00K\x00 \x00n\x00o\x00t\x00 \x00f\x00o\x00u\x00n\x00d\x00"
        in data
    ):
        return True
    if b"F\x00O\x00N\x00T\x00_\x00_\x00I\x00N\x00F\x00O\x00.\x00P\x00A\x00K\x00" in data:
        return True
    if b".?AVcMessageWin@task@@" in data and (
        b".?AVcText@@" in data
        or b".?AVcMessageLog@task@@" in data
        or b".?AVcScript@task@@" in data
    ):
        return True
    if b"SCRIPT.PAK" in data and b"FONT__INFO.PAK" in data:
        return True
    if (
        b"task::MessageWin" in data
        and b"task::Script" in data
        and (b"SCRIPT.PAK" in data or b"LUCA" in data or b"PROTOTYPE" in data)
    ):
        return True
    return False


def _is_lucasystem(exe_path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if _dir_has_lucasystem_files(root):
            return True
        for entry in _iter_entries(root):
            try:
                if entry.is_dir() and entry.name.lower() in _LUCASYSTEM_SUBDIRS:
                    if _dir_has_lucasystem_files(entry):
                        return True
            except OSError:
                continue

    return _pe_has_lucasystem_markers(exe_path)


_NEXAS_SUBDIRS = ("data", "gamedata")
_NEXAS_PRIORITY_PACS = (
    "script.pac",
    "config.pac",
    "system.pac",
    "update.pac",
    "voice.pac",
    "bgm.pac",
    "se.pac",
    "visual.pac",
    "stand.pac",
    "face.pac",
    "dat.pac",
    "bmp.pac",
    "effect.pac",
)


def _is_nexas_pac(path: Path) -> bool:
    """Validate NeXAS PAC\\x00 / PACw archive header without colliding with Softpal 'PAC '."""
    try:
        file_size = path.stat().st_size
        if file_size < 20:
            return False
        with path.open("rb") as fh:
            head = fh.read(12)
            if len(head) < 12:
                return False
            if head[:3] != b"PAC" or head[3:4] not in (b"\x00", b"w"):
                return False
            file_count, compress_type = struct.unpack_from("<II", head, 4)
            if file_count < 1 or file_count > 200_000 or compress_type > 16:
                return False
            fh.seek(file_size - 4)
            tail_raw = fh.read(4)
            if len(tail_raw) < 4:
                return False
            (tail_size,) = struct.unpack("<I", tail_raw)
            if compress_type > 0:
                if tail_size < 4 or tail_size >= file_size - 12:
                    return False
            else:
                if not (4 <= tail_size < file_size - 12 or file_size >= 12 + file_count * 32):
                    return False
        return True
    except (OSError, struct.error):
        return False


def _dir_has_nexas_files(directory: Path) -> bool:
    has_config_fnt = _find_case_insensitive_file(directory, "config.fnt") is not None
    script_pac = _find_case_insensitive_file(directory, "script.pac")
    if script_pac is not None and _is_nexas_pac(script_pac):
        return True

    valid_pacs = 0
    checked: set[Path] = set()
    if script_pac is not None:
        checked.add(script_pac)

    for pac_name in _NEXAS_PRIORITY_PACS:
        pac = _find_case_insensitive_file(directory, pac_name)
        if pac is not None and pac not in checked:
            checked.add(pac)
            if _is_nexas_pac(pac):
                valid_pacs += 1
                if valid_pacs >= 2 or (has_config_fnt and valid_pacs >= 1):
                    return True

    pac_checked = 0
    for entry in _iter_entries(directory):
        if entry in checked:
            continue
        try:
            if not entry.is_file() or not entry.name.lower().endswith(".pac"):
                continue
        except OSError:
            continue
        pac_checked += 1
        if _is_nexas_pac(entry):
            valid_pacs += 1
            if valid_pacs >= 2 or (has_config_fnt and valid_pacs >= 1):
                return True
        if pac_checked >= 12:
            break
    return False


def _pe_has_nexas_markers(exe_path: Path) -> bool:
    """Read-only check for NeXAS MSVC RTTI & engine metadata markers."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    if b".?AVCMessageWindow@@" in data and b".?AVCString@@" in data:
        if (
            b".?AVCNameWindow@@" in data
            or b".?AVCBackLog@@" in data
            or b".?AVCPack@@" in data
            or b".?AVCMessageLine@@" in data
        ):
            return True
    if b"CNeXASMovie" in data:
        return True
    if b"NeXAS" in data and (b"PAC\x00" in data or b"Script.pac" in data or b"Config.fnt" in data):
        return True
    if b"CGFont::Draw" in data and b"PAC\x00" in data:
        return True
    return False


def _is_nexas(exe_path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if _dir_has_nexas_files(root):
            return True
        for entry in _iter_entries(root):
            try:
                if entry.is_dir() and entry.name.lower() in _NEXAS_SUBDIRS:
                    if _dir_has_nexas_files(entry):
                        return True
            except OSError:
                continue

    return _pe_has_nexas_markers(exe_path)


_CMVS_SUBDIRS = ("data", "pack", "gamedata")
_CMVS_EXE_NAMES = frozenset({"cmvs.exe", "cmvs32.exe", "cmvs64.exe"})
_CMVS_PRIORITY_CPZS = (
    "script.cpz",
    "bg.cpz",
    "chip.cpz",
    "event.cpz",
    "stand.cpz",
    "voice.cpz",
    "se.cpz",
    "ps.cpz",
    "balloon.cpz",
    "system.cpz",
    "data.cpz",
    "image.cpz",
)
_CMVS_CPZ_MAGICS = frozenset(
    {b"CPZ1", b"CPZ2", b"CPZ3", b"CPZ4", b"CPZ5", b"CPZ6", b"CPZ7", b"CPZ8"}
)


def _is_cmvs_cpz(path: Path) -> bool:
    """Validate CMVS CPZ1..CPZ8 archive magic (CPZ5/CPZ6/CPZ7/CPZ8)."""
    try:
        if path.stat().st_size < 16:
            return False
        with path.open("rb") as fh:
            head = fh.read(4)
        return head in _CMVS_CPZ_MAGICS
    except OSError:
        return False


def _is_cmvs_ps(path: Path) -> bool:
    """Validate CMVS PS2/PS3 compiled script header (PS2A / PS3)."""
    try:
        if path.stat().st_size < 16:
            return False
        with path.open("rb") as fh:
            head = fh.read(4)
        return head == b"PS2A" or head[:3] == b"PS3"
    except OSError:
        return False


def _is_cmvs_cfg(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(64)
        return b"[CMVS_" in head
    except OSError:
        return False


def _dir_has_cmvs_files(directory: Path) -> bool:
    cmvs_cfg = _find_case_insensitive_file(directory, "cmvs.cfg")
    if cmvs_cfg is not None and _is_cmvs_cfg(cmvs_cfg):
        return True
    init_cfg = _find_case_insensitive_file(directory, "initial.cfg")
    if init_cfg is not None and _is_cmvs_cfg(init_cfg):
        return True

    checked: set[Path] = set()
    for cpz_name in _CMVS_PRIORITY_CPZS:
        cpz = _find_case_insensitive_file(directory, cpz_name)
        if cpz is not None and cpz not in checked:
            checked.add(cpz)
            if _is_cmvs_cpz(cpz):
                return True

    for ps_name in ("start.ps3", "start.ps2", "main.ps3", "main.ps2"):
        ps = _find_case_insensitive_file(directory, ps_name)
        if ps is not None and _is_cmvs_ps(ps):
            return True

    cpz_checked = 0
    ps_checked = 0
    for entry in _iter_entries(directory):
        if entry in checked:
            continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        lower = entry.name.lower()
        if lower.endswith(".cpz") and cpz_checked < 12:
            cpz_checked += 1
            if _is_cmvs_cpz(entry):
                return True
        elif lower.endswith((".ps2", ".ps3")) and ps_checked < 8:
            ps_checked += 1
            if _is_cmvs_ps(entry):
                return True
    return False


def _pe_has_cmvs_markers(exe_path: Path) -> bool:
    """Read-only check for CMVS MSVC RTTI & engine metadata markers."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    if b"Purple Software CMVS" in data:
        return True
    if b"CMVS_SYSTEM_MAIN" in data and b"CMVS_INIT_CFG" in data:
        return True
    if (
        b".?AVCMainScriptCtrl@@" in data
        and b".?AVCScriptCommand@@" in data
        and b".?AVCMainFrameDraw@@" in data
    ):
        return True
    return False


def _is_cmvs(exe_path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if _dir_has_cmvs_files(root):
            return True
        data_pack = root / "data" / "pack"
        if data_pack.is_dir() and _dir_has_cmvs_files(data_pack):
            return True
        for entry in _iter_entries(root):
            try:
                if entry.is_dir() and entry.name.lower() in _CMVS_SUBDIRS:
                    if _dir_has_cmvs_files(entry):
                        return True
                    sub_pack = entry / "pack"
                    if sub_pack.is_dir() and _dir_has_cmvs_files(sub_pack):
                        return True
            except OSError:
                continue

    if exe_path.name.lower() in _CMVS_EXE_NAMES:
        for root in roots:
            if (
                _find_case_insensitive_file(root, "cmvs.cfg") is not None
                or _find_case_insensitive_file(root, "initial.cfg") is not None
                or _find_case_insensitive_file(root, "mog2.dll") is not None
                or _find_case_insensitive_file(root, "mog3x32.dll") is not None
                or _find_case_insensitive_file(root, "mog3x64.dll") is not None
            ):
                return True

    return _pe_has_cmvs_markers(exe_path)


_SYSTEMNNN_COMPANION_DIRS = frozenset({"nnndir", "init2", "nya", "cdvaw", "wgq", "vaw"})


def _is_systemnnn_vpk(path: Path) -> bool:
    try:
        if path.stat().st_size < 16:
            return False
        with path.open("rb") as fh:
            head = fh.read(16)
        return head.startswith(b"IF PACKTYPE==")
    except OSError:
        return False


def _dir_has_systemnnn_files(directory: Path) -> bool:
    subdirs: dict[str, Path] = {}
    for entry in _iter_entries(directory):
        try:
            if entry.is_dir():
                subdirs[entry.name.lower()] = entry
        except OSError:
            continue

    has_nnndir = "nnndir" in subdirs
    has_spt = "spt" in subdirs
    has_dwq = "dwq" in subdirs
    has_init2 = "init2" in subdirs

    if has_nnndir and (has_spt or has_dwq or has_init2):
        return True

    if has_spt and has_dwq:
        if any(name in subdirs for name in _SYSTEMNNN_COMPANION_DIRS):
            return True
        if _has_file_matching(subdirs["spt"], lambda n: n.endswith(".spt")):
            return True

    if "cdvaw" in subdirs:
        checked = 0
        for entry in _iter_entries(subdirs["cdvaw"]):
            try:
                if not entry.is_file() or not entry.name.lower().endswith(".vpk"):
                    continue
            except OSError:
                continue
            checked += 1
            if _is_systemnnn_vpk(entry):
                return True
            if checked >= 6:
                break

    if has_init2:
        init2 = subdirs["init2"]
        if (
            _find_case_insensitive_file(init2, "printmessage.fxf") is not None
            and _find_case_insensitive_file(init2, "backlog.fxf") is not None
        ):
            return True

    return False


def _pe_has_systemnnn_markers(exe_path: Path) -> bool:
    """Read-only check for SystemNNN (nyanlib / tinyan) MSVC RTTI & engine markers."""
    try:
        size = exe_path.stat().st_size
        if size <= 0 or size > 32 * 1024 * 1024:
            return False
        data = exe_path.read_bytes()
    except OSError:
        return False

    if b".?AVCCommonPrintMessage@@" in data and b".?AVCCommonBackLog@@" in data:
        return True
    if b"nyanlib" in data and (
        b"CGameCallBack" in data or b"nnndir" in data or b"tinyan" in data
    ):
        return True
    return False


def _is_systemnnn(exe_path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if _dir_has_systemnnn_files(root):
            return True
    return _pe_has_systemnnn_markers(exe_path)


def resolve_nscripter_coff_symbols(pe_path: Path) -> dict[str, int]:
    """Resolve open-source Ponscripter / ONScripter text-drawing COFF symbol RVAs if present."""
    matchers: dict[str, Callable[[str], bool]] = {
        "ponscripter_draw_char": lambda s: "PonscripterLabel" in s and "8drawChar" in s and not s.startswith("."),
        "ponscripter_draw_glyph": lambda s: "PonscripterLabel" in s and "9drawGlyph" in s and not s.startswith("."),
        "ponscripter_draw_string": lambda s: "PonscripterLabel" in s and "10drawString" in s and not s.startswith("."),
        "onscripter_draw_char": lambda s: "ONScripter" in s and "8drawChar" in s and not s.startswith("."),
        "onscripter_draw_glyph": lambda s: "ONScripter" in s and "9drawGlyph" in s and not s.startswith("."),
        "ttf_glyph_metrics": lambda s: s in ("_TTF_GlyphMetrics", "TTF_GlyphMetrics"),
        "ft_load_char": lambda s: s in ("_FT_Load_Char", "FT_Load_Char"),
    }
    return resolve_pe_coff_symbols(pe_path, matchers)


def _is_godot_dotnet(game_dir: Path) -> bool:
    if (
        (game_dir / "coreclr.dll").is_file()
        or (game_dir / "hostfxr.dll").is_file()
        or (game_dir / "MonoBleedingEdge").is_dir()
        or (game_dir / "GodotSharp").is_dir()
    ):
        return True
    if _has_file_matching(game_dir, lambda n: "godotsharp" in n and n.endswith(".dll")):
        return True
    for entry in _iter_entries(game_dir):
        try:
            if not entry.is_dir() or not entry.name.lower().startswith("data_"):
                continue
            if (
                (entry / "coreclr.dll").is_file()
                or (entry / "hostfxr.dll").is_file()
                or (entry / "MonoBleedingEdge").is_dir()
                or (entry / "GodotSharp").exists()
            ):
                return True
            if _has_file_matching(entry, lambda n: "godotsharp" in n):
                return True
            for sub in _iter_entries(entry):
                try:
                    if sub.is_dir() and (
                        "godotsharp" in sub.name.lower()
                        or _has_file_matching(sub, lambda n: "godotsharp" in n)
                    ):
                        return True
                except OSError:
                    continue
        except OSError:
            continue
    return False


def _is_webview(roots: list[Path]) -> bool:
    for root in roots:
        if (root / "nw.dll").is_file() or (root / "nw_elf.dll").is_file():
            return True
        if (root / "nw.pak").is_file() and (root / "icudtl.dat").is_file():
            return True
        has_chromium_base = (
            (root / "v8_context_snapshot.bin").is_file()
            or (root / "chrome_100_percent.pak").is_file()
        )
        if has_chromium_base and (
            (root / "resources" / "app.asar").exists()
            or (root / "resources" / "app").is_dir()
            or (root / "LICENSE.electron.txt").is_file()
            or ((root / "locales").is_dir() and (root / "resources.pak").is_file())
            or ((root / "ffmpeg.dll").is_file() and (root / "resources.pak").is_file())
        ):
            return True
    return False


def _is_dotnet(exe_path: Path, game_dir: Path, roots: list[Path]) -> bool:
    runtimeconfig_name = f"{exe_path.stem}.runtimeconfig.json"
    for root in roots:
        if (root / runtimeconfig_name).is_file():
            return True
        if any((root / marker).is_file() for marker in _DOTNET_MARKER_FILES):
            return True
    if has_pe_cli_header(exe_path):
        return True
    if has_pe_cli_header(game_dir / f"{exe_path.stem}.dll"):
        return True
    return False


def _collect_descendant_pids(root_pid: int) -> list[int]:
    if kernel32 is None:
        return []

    ctypes.set_last_error(0)
    snapshot = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, 0, -1, _INVALID_HANDLE_VALUE):
        return []

    children_by_parent: dict[int, list[int]] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        entry_ptr = ctypes.pointer(entry)
        if kernel32.Process32FirstW(snapshot, entry_ptr):
            while True:
                proc_pid = int(entry.th32ProcessID)
                parent_pid = int(entry.th32ParentProcessID)
                if proc_pid > 0 and proc_pid != parent_pid:
                    children_by_parent.setdefault(parent_pid, []).append(proc_pid)
                if not kernel32.Process32NextW(snapshot, entry_ptr):
                    break
    finally:
        kernel32.CloseHandle(snapshot)

    visited: set[int] = {root_pid}
    queue: deque[int] = deque([root_pid])
    descendants: list[int] = []
    while queue:
        current = queue.popleft()
        for child_pid in children_by_parent.get(current, ()):
            if child_pid not in visited:
                visited.add(child_pid)
                descendants.append(child_pid)
                queue.append(child_pid)
    return descendants


def _query_handle_image_path(handle: int) -> Path | None:
    if kernel32 is None:
        return None
    capacity = 4096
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
            if not raw_path:
                return None
            try:
                return Path(raw_path).resolve()
            except OSError:
                return None
        if err == _ERROR_INSUFFICIENT_BUFFER and capacity < 32768:
            capacity *= 2
            continue
        return None


def _query_handle_command_line(handle: int) -> str | None:
    if ntdll is None:
        return None
    buf_size = 2048
    for _ in range(3):
        raw_buf = ctypes.create_string_buffer(buf_size)
        ret_len = wintypes.ULONG(0)
        try:
            status = ntdll.NtQueryInformationProcess(
                handle,
                _PROCESS_COMMAND_LINE_INFORMATION,
                raw_buf,
                buf_size,
                ctypes.pointer(ret_len),
            )
        except OSError:
            return None

        u_status = int(status) & 0xFFFFFFFF
        if u_status == 0:
            if buf_size < ctypes.sizeof(_UNICODE_STRING):
                return None
            us = _UNICODE_STRING.from_buffer(raw_buf)
            byte_len = int(us.Length)
            if byte_len == 0 or not us.Buffer:
                return ""
            char_count = byte_len // ctypes.sizeof(ctypes.c_wchar)
            if char_count <= 0:
                return ""
            buf_addr = ctypes.addressof(raw_buf)
            str_addr = int(us.Buffer)
            if buf_addr <= str_addr < buf_addr + buf_size:
                max_chars = (buf_addr + buf_size - str_addr) // ctypes.sizeof(ctypes.c_wchar)
                char_count = min(char_count, max_chars)
            try:
                return ctypes.wstring_at(str_addr, char_count)
            except (OSError, ValueError):
                return None

        if u_status in (
            _STATUS_INFO_LENGTH_MISMATCH,
            _STATUS_BUFFER_TOO_SMALL,
            _STATUS_BUFFER_OVERFLOW,
        ):
            needed = int(ret_len.value)
            next_size = max(needed + 64, buf_size * 2)
            if next_size > 1_048_576:
                return None
            buf_size = next_size
            continue
        return None
    return None


def find_chromium_renderer_pids(browser_pid: int, game_exe: Path) -> list[int]:
    """Find Chromium `--type=renderer` descendant PIDs inside game_exe's folder, or `[browser_pid]`."""
    if (
        isinstance(browser_pid, bool)
        or not isinstance(browser_pid, int)
        or browser_pid <= 0
        or browser_pid > 0xFFFFFFFF
    ):
        return []
    if kernel32 is None or ntdll is None:
        return [int(browser_pid)]

    try:
        allowed_root = Path(game_exe).resolve().parent
    except OSError:
        allowed_root = Path(game_exe).absolute().parent
    root_norm = Path(os.path.normcase(str(allowed_root)))

    descendants = _collect_descendant_pids(int(browser_pid))
    primary_renderers: list[int] = []
    extension_renderers: list[int] = []

    for child_pid in descendants:
        ctypes.set_last_error(0)
        try:
            handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(child_pid))
        except OSError:
            handle = None
        if not handle:
            continue

        raw_handle = int(handle)
        try:
            img_path = _query_handle_image_path(raw_handle)
            if img_path is None:
                continue
            img_norm = Path(os.path.normcase(str(img_path)))
            if img_norm == root_norm or not img_norm.is_relative_to(root_norm):
                continue

            cmd_line = _query_handle_command_line(raw_handle)
            if not cmd_line:
                continue
            if _EXCLUDED_CHROMIUM_TYPE_RE.search(cmd_line):
                continue
            if not _RENDERER_FLAG_RE.search(cmd_line):
                continue

            if _EXTENSION_FLAG_RE.search(cmd_line):
                extension_renderers.append(child_pid)
            else:
                primary_renderers.append(child_pid)
        finally:
            kernel32.CloseHandle(raw_handle)

    candidates = primary_renderers + extension_renderers
    return candidates if candidates else [int(browser_pid)]


def detect_engine(game_exe: Path) -> EngineProfile:
    """Classify a Windows game executable using zero-touch passive disk & PE inspection."""
    try:
        exe_path = Path(game_exe).resolve()
    except OSError:
        exe_path = Path(game_exe).absolute()
    game_dir = exe_path.parent
    roots = _resolve_candidate_roots(exe_path)

    # 1. Modern v2 engines
    if _is_unity(exe_path, game_dir):
        return _UNITY_PROFILE
    if _is_unreal(roots, game_dir):
        return _UNREAL_PROFILE
    if _is_godot(exe_path, game_dir):
        if _is_godot_dotnet(game_dir):
            return _GODOT_DOTNET_PROFILE
        return _GODOT_PROFILE
    if _is_webview(roots):
        return _WEBVIEW_PROFILE

    # 2. v1 classic engines
    if _is_renpy(roots):
        return _RENPY_PROFILE
    if _is_artemis(roots):
        return _ARTEMIS_PROFILE
    if _is_rgss(roots):
        return _RGSS_PROFILE
    if _is_kirikiri(roots):
        return _KIRIKIRI_PROFILE
    if _is_nscripter(roots, exe_path):
        return _NSCRIPTER_PROFILE
    if _is_softpal(roots):
        return _SOFTPAL_PROFILE
    if _is_exhibit(roots):
        return _EXHIBIT_PROFILE
    if _is_advhd(exe_path, roots):
        return _ADVHD_PROFILE
    if _is_bgi(exe_path, roots):
        return _BGI_PROFILE
    if _is_catsystem2(exe_path, roots):
        return _CATSYSTEM2_PROFILE
    if _is_siglus(exe_path, roots):
        return _SIGLUS_PROFILE
    if _is_reallive(exe_path, roots):
        return _REALLIVE_PROFILE
    if _is_yuris(exe_path, roots):
        return _YURIS_PROFILE
    if _is_qlie(exe_path, roots):
        return _QLIE_PROFILE
    if _is_majiro(exe_path, roots):
        return _MAJIRO_PROFILE
    if _is_lucasystem(exe_path, roots):
        return _LUCASYSTEM_PROFILE
    if _is_nexas(exe_path, roots):
        return _NEXAS_PROFILE
    if _is_cmvs(exe_path, roots):
        return _CMVS_PROFILE
    if _is_systemnnn(exe_path, roots):
        return _SYSTEMNNN_PROFILE

    # 3. Managed .NET / MonoGame / FNA / XNA / CLR assemblies
    if _is_dotnet(exe_path, game_dir, roots):
        return _DOTNET_PROFILE

    # 4. Unknown game: probe PE imports on executable and up to 16 sibling DLLs
    if has_win32_text_or_dynamic_imports(exe_path):
        return _UNKNOWN_GDI_PROFILE

    dlls: list[Path] = []
    for entry in _iter_entries(game_dir):
        try:
            if entry.is_file() and entry.name.lower().endswith(".dll"):
                dlls.append(entry)
                if len(dlls) == 16:
                    break
        except OSError:
            continue

    if any(has_win32_text_or_dynamic_imports(dll) for dll in dlls):
        return _UNKNOWN_GDI_PROFILE

    return _UNKNOWN_NATIVE_PROFILE
