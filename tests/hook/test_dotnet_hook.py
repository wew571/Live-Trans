from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import frida
import pytest

from core.hook.detector import has_pe_cli_header
from core.hook.text_cleaner import clean_hook_event

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
DOTNET_JS = SCRIPTS_DIR / "dotnet.js"

STARDEW_EXE = Path(r"D:\SteamLibrary\steamapps\common\Stardew Valley\Stardew Valley.exe")
TMOD_DOTNET_EXE = Path(r"D:\SteamLibrary\steamapps\common\tModLoader\dotnet\dotnet.exe")


def _strip_js_comments(source: str) -> str:
    pattern = re.compile(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\r\n]*)"""
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", source)


def _wait_for_predicate(
    predicate: Any,
    timeout: float = 4.0,
    interval: float = 0.02,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _build_pe64_test_dll(dll_path: Path, exports: dict[str, bytes]) -> Path:
    """Build a minimal valid PE32+ (x64) DLL with Frida-hookable exported functions."""
    assert struct.calcsize("P") == 8, "PE32+ test DLL builder requires 64-bit Python on Windows"
    sorted_items = sorted(exports.items(), key=lambda kv: kv[0].encode("ascii"))

    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 20) + b"\xc3"
    text_buf = bytearray(dll_main.ljust(64, b"\xcc"))
    func_rvas: list[int] = []
    for _name, code in sorted_items:
        assert len(code) <= 64, f"Export stub exceeds 64 bytes ({len(code)})"
        func_rvas.append(0x1000 + len(text_buf))
        text_buf.extend(code.ljust(64, b"\xcc"))

    text_vsize = len(text_buf)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")
    text_vspan = _align_up(text_vsize, 0x1000)

    rdata_rva = 0x1000 + text_vspan
    num_exports = len(sorted_items)
    eat_off = 40
    ent_off = eat_off + num_exports * 4
    eot_off = ent_off + num_exports * 4
    strings_off = eot_off + _align_up(num_exports * 2, 4)

    str_blob = bytearray()
    dll_name_rva = rdata_rva + strings_off + len(str_blob)
    str_blob.extend(dll_path.name.encode("ascii") + b"\x00")

    name_rvas: list[int] = []
    for sym_name, _code in sorted_items:
        name_rvas.append(rdata_rva + strings_off + len(str_blob))
        str_blob.extend(sym_name.encode("ascii") + b"\x00")

    export_dir = struct.pack(
        "<IIHHIIIIIII",
        0,
        0,
        0,
        0,
        dll_name_rva,
        1,
        num_exports,
        num_exports,
        rdata_rva + eat_off,
        rdata_rva + ent_off,
        rdata_rva + eot_off,
    )
    eat_bytes = b"".join(struct.pack("<I", rva) for rva in func_rvas)
    ent_bytes = b"".join(struct.pack("<I", rva) for rva in name_rvas)
    eot_bytes = b"".join(struct.pack("<H", idx) for idx in range(num_exports)).ljust(
        strings_off - eot_off, b"\x00"
    )
    rdata_payload = export_dir + eat_bytes + ent_bytes + eot_bytes + bytes(str_blob)
    rdata_vsize = len(rdata_payload)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_raw = rdata_payload.ljust(rdata_raw_size, b"\x00")
    rdata_vspan = _align_up(rdata_vsize, 0x1000)

    reloc_rva = rdata_rva + rdata_vspan
    reloc_payload = struct.pack("<IIHH", 0x1000, 12, 0, 0)
    reloc_vsize = len(reloc_payload)
    reloc_raw_size = _align_up(reloc_vsize, 0x200)
    reloc_raw = reloc_payload.ljust(reloc_raw_size, b"\x00")
    reloc_vspan = _align_up(reloc_vsize, 0x1000)

    size_of_headers = 0x200
    text_file_ptr = size_of_headers
    rdata_file_ptr = text_file_ptr + text_raw_size
    reloc_file_ptr = rdata_file_ptr + rdata_raw_size
    size_of_image = reloc_rva + reloc_vspan

    dos_header = bytearray(0x40)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<I", dos_header, 0x3C, 0x40)

    file_header = struct.pack(
        "<HHIIIHH",
        0x8664,
        3,
        0,
        0,
        0,
        240,
        0x2022,
    )

    opt_fixed = struct.pack(
        "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
        0x020B,
        14,
        0,
        text_raw_size,
        rdata_raw_size + reloc_raw_size,
        0,
        0x1000,
        0x1000,
        0x180000000,
        0x1000,
        0x200,
        6,
        0,
        0,
        0,
        6,
        0,
        0,
        size_of_image,
        size_of_headers,
        0,
        2,
        0x0160,
        0x100000,
        0x1000,
        0x100000,
        0x1000,
        0,
        16,
    )

    dirs = [(0, 0)] * 16
    dirs[0] = (rdata_rva, rdata_vsize)
    dirs[5] = (reloc_rva, reloc_vsize)
    opt_dirs = b"".join(struct.pack("<II", rva, sz) for rva, sz in dirs)

    sec_text = struct.pack(
        "<8sIIIIIIHHI",
        b".text\x00\x00\x00",
        text_vsize,
        0x1000,
        text_raw_size,
        text_file_ptr,
        0,
        0,
        0,
        0,
        0x60000020,
    )
    sec_rdata = struct.pack(
        "<8sIIIIIIHHI",
        b".rdata\x00\x00",
        rdata_vsize,
        rdata_rva,
        rdata_raw_size,
        rdata_file_ptr,
        0,
        0,
        0,
        0,
        0x40000040,
    )
    sec_reloc = struct.pack(
        "<8sIIIIIIHHI",
        b".reloc\x00\x00",
        reloc_vsize,
        reloc_rva,
        reloc_raw_size,
        reloc_file_ptr,
        0,
        0,
        0,
        0,
        0x42000040,
    )

    headers = (
        bytes(dos_header)
        + b"PE\x00\x00"
        + file_header
        + opt_fixed
        + opt_dirs
        + sec_text
        + sec_rdata
        + sec_reloc
    )
    assert len(headers) <= size_of_headers
    pe_bytes = headers.ljust(size_of_headers, b"\x00") + text_raw + rdata_raw + reloc_raw
    dll_path.write_bytes(pe_bytes)
    return dll_path


def _find_dotnet_host() -> tuple[Path, str, str] | None:
    """Locate a usable dotnet.exe and an installed Microsoft.NETCore.App (tfm, runtime_version)."""
    candidates: list[Path] = []
    which_dotnet = shutil.which("dotnet")
    if which_dotnet:
        candidates.append(Path(which_dotnet))
    if TMOD_DOTNET_EXE.is_file():
        candidates.append(TMOD_DOTNET_EXE)

    for exe in candidates:
        try:
            proc = subprocess.run(
                [str(exe), "--list-runtimes"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            continue
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            match = re.match(r"^Microsoft\.NETCore\.App\s+((\d+)\.\d+\.\S+)\s+\[", line.strip())
            if match:
                full_ver = match.group(1)
                major = int(match.group(2))
                if major >= 6:
                    return exe, f"net{major}.0", full_ver
    return None


def _alloc_dotnet_string(text: str, trailing_garbage: str = "GARBAGE") -> ctypes.Array[ctypes.c_char]:
    """Build an in-memory CLR System.String: [MethodTable*][int32 length][UTF-16LE chars...]."""
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    utf16 = text.encode("utf-16-le")
    extra = trailing_garbage.encode("utf-16-le") + b"\x00\x00"
    total = ptr_size + 4 + len(utf16) + len(extra)
    buf = ctypes.create_string_buffer(total)
    fake_mt = 0x123456789ABCDEF0 if ptr_size == 8 else 0x12345678
    fmt_ptr = "<Q" if ptr_size == 8 else "<I"
    struct.pack_into(fmt_ptr, buf, 0, fake_mt)
    struct.pack_into("<i", buf, ptr_size, len(text))
    buf[ptr_size + 4 : ptr_size + 4 + len(utf16)] = utf16
    buf[ptr_size + 4 + len(utf16) : total] = extra
    return buf


def _alloc_dotnet_char_array(chars: str, capacity: int) -> ctypes.Array[ctypes.c_char]:
    """Build an in-memory CLR SZArray char[]: [MethodTable*][int32 len][pad on x64][UTF-16LE...]."""
    assert capacity >= len(chars)
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    data_off = 2 * ptr_size
    padded_text = chars + ("X" * (capacity - len(chars)))
    utf16 = padded_text.encode("utf-16-le")
    buf = ctypes.create_string_buffer(data_off + len(utf16))
    fake_mt = 0x123456789ABC0010 if ptr_size == 8 else 0x12340010
    fmt_ptr = "<Q" if ptr_size == 8 else "<I"
    struct.pack_into(fmt_ptr, buf, 0, fake_mt)
    struct.pack_into("<i", buf, ptr_size, capacity)
    buf[data_off : data_off + len(utf16)] = utf16
    return buf


def _alloc_dotnet_stringbuilder(
    chunks: list[str],
) -> tuple[ctypes.Array[ctypes.c_char], list[Any]]:
    """Build a multi-chunk CLR System.Text.StringBuilder linked via m_ChunkPrevious."""
    assert chunks, "chunks must not be empty"
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    fmt_ptr = "<Q" if ptr_size == 8 else "<I"
    fake_mt = 0x123456789ABC0020 if ptr_size == 8 else 0x12340020

    keep_alive: list[Any] = []
    prev_addr = 0
    offset_acc = 0
    last_sb = None

    for chunk in chunks:
        char_arr = _alloc_dotnet_char_array(chunk, capacity=max(len(chunk) + 8, 16))
        keep_alive.append(char_arr)
        char_arr_addr = ctypes.addressof(char_arr)

        # Layout: [MT* (0)][m_ChunkChars (ptrSize)][m_ChunkPrevious (2*ptrSize)]
        #         [m_ChunkLength (3*ptrSize)][m_ChunkOffset (3*ptrSize+4)][m_MaxCapacity (3*ptrSize+8)]
        sb_buf = ctypes.create_string_buffer(3 * ptr_size + 12)
        struct.pack_into(fmt_ptr, sb_buf, 0, fake_mt)
        struct.pack_into(fmt_ptr, sb_buf, ptr_size, char_arr_addr)
        struct.pack_into(fmt_ptr, sb_buf, 2 * ptr_size, prev_addr)
        struct.pack_into("<iii", sb_buf, 3 * ptr_size, len(chunk), offset_acc, 0x7FFFFFFF)
        keep_alive.append(sb_buf)

        prev_addr = ctypes.addressof(sb_buf)
        offset_acc += len(chunk)
        last_sb = sb_buf

    assert last_sb is not None
    return last_sb, keep_alive


def test_dotnet_js_uses_only_frida17_compatible_apis() -> None:
    assert DOTNET_JS.is_file(), f"Missing {DOTNET_JS}"
    raw = DOTNET_JS.read_text(encoding="utf-8")
    assert raw.strip(), f"Empty script: {DOTNET_JS}"
    cleaned = _strip_js_comments(raw)

    forbidden_patterns = [
        ("Module.findExportByName(non-null, ...)", re.compile(r"\bModule\.findExportByName\s*\(\s*(?!null\b)")),
        ("Module.getExportByName(...)", re.compile(r"\bModule\.getExportByName\s*\(")),
        ("Module.findBaseAddress(...)", re.compile(r"\bModule\.findBaseAddress\s*\(")),
        ("Module.getBaseAddress(...)", re.compile(r"\bModule\.getBaseAddress\s*\(")),
        ("Memory.read*(...)", re.compile(r"\bMemory\.read\w*\s*\(")),
        ("Memory.write*(...)", re.compile(r"\bMemory\.write\w*\s*\(")),
    ]
    for label, regex in forbidden_patterns:
        match = regex.search(cleaned)
        assert match is None, f"Forbidden Frida <17 API {label} found in dotnet.js: {match.group(0)!r}"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows built-in csc.exe required")
def test_ensure_dotnet_probe_compiles_and_reuses_cached_anycpu_dll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.hook.dotnet_probe as dotnet_probe

    csc_path = dotnet_probe.find_csc_compiler()
    if csc_path is None:
        pytest.skip("Built-in Windows csc.exe not found on host")

    assert csc_path.is_file()
    cache_dir = tmp_path / "probe-cache"

    dll_path = dotnet_probe.ensure_dotnet_probe_binary(cache_dir)
    assert dll_path is not None
    assert dll_path.is_file()
    assert dll_path.parent == cache_dir
    assert dll_path.name.startswith("dotnet_probe_") and dll_path.suffix == ".dll"
    assert has_pe_cli_header(dll_path) is True

    # Ensure temp .cs and temp directories were cleaned up
    remaining = list(cache_dir.iterdir())
    assert remaining == [dll_path], f"Unexpected leftover temp files in cache_dir: {remaining}"

    # Second call MUST reuse cached DLL without invoking subprocess.run
    def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("csc.exe must not be spawned when valid cached probe DLL exists")

    orig_run = subprocess.run
    monkeypatch.setattr(dotnet_probe.subprocess, "run", _forbid_subprocess)
    cached_again = dotnet_probe.ensure_dotnet_probe_binary(cache_dir)
    assert cached_again == dll_path

    # Corrupt cached DLL -> has_pe_cli_header fails -> must recompile cleanly
    monkeypatch.setattr(dotnet_probe.subprocess, "run", orig_run)
    dll_path.write_bytes(b"NOT_A_VALID_PE_CLI_BINARY")
    assert has_pe_cli_header(dll_path) is False
    rebuilt = dotnet_probe.ensure_dotnet_probe_binary(cache_dir)
    assert rebuilt == dll_path
    assert has_pe_cli_header(rebuilt) is True

    # Missing csc.exe on uncached dir -> returns None gracefully
    monkeypatch.setattr(dotnet_probe, "find_csc_compiler", lambda: None)
    assert dotnet_probe.ensure_dotnet_probe_binary(tmp_path / "no-csc-cache") is None


def test_find_runtimeconfig_path_resolves_exact_stem_fallback_and_stardew(tmp_path: Path) -> None:
    from core.hook.dotnet_probe import find_runtimeconfig_path

    # 1. Exact stem match wins even when another runtimeconfig sits beside it
    dir_exact = tmp_path / "exact_game"
    dir_exact.mkdir()
    exe_exact = dir_exact / "MyMonoGame.exe"
    exe_exact.write_bytes(b"MZ")
    cfg_exact = dir_exact / "MyMonoGame.runtimeconfig.json"
    cfg_exact.write_text("{}", encoding="utf-8")
    (dir_exact / "HelperTool.runtimeconfig.json").write_text("{}", encoding="utf-8")
    assert find_runtimeconfig_path(exe_exact) == cfg_exact

    # 2. Single *.runtimeconfig.json fallback when stem differs (e.g. launcher wrapper)
    dir_single = tmp_path / "single_cfg"
    dir_single.mkdir()
    exe_single = dir_single / "Launcher.exe"
    exe_single.write_bytes(b"MZ")
    cfg_single = dir_single / "ActualGame.runtimeconfig.json"
    cfg_single.write_text("{}", encoding="utf-8")
    assert find_runtimeconfig_path(exe_single) == cfg_single

    # 3. Ambiguous multiple runtimeconfigs without stem match -> None; empty dir -> None
    dir_ambig = tmp_path / "ambig_cfg"
    dir_ambig.mkdir()
    (dir_ambig / "Alpha.runtimeconfig.json").write_text("{}", encoding="utf-8")
    (dir_ambig / "Beta.runtimeconfig.json").write_text("{}", encoding="utf-8")
    assert find_runtimeconfig_path(dir_ambig / "Launcher.exe") is None

    dir_empty = tmp_path / "empty_cfg"
    dir_empty.mkdir()
    assert find_runtimeconfig_path(dir_empty / "NativeGame.exe") is None

    # 4. Godot 4 .NET immediate data_* subdirectory lookup (exact stem & single-file fallback)
    dir_godot_exact = tmp_path / "godot4_exact"
    godot_data_exact = dir_godot_exact / "data_MyGodotVN_windows_x86_64"
    godot_data_exact.mkdir(parents=True)
    exe_godot_exact = dir_godot_exact / "MyGodotVN.exe"
    exe_godot_exact.write_bytes(b"MZ")
    cfg_godot_exact = godot_data_exact / "MyGodotVN.runtimeconfig.json"
    cfg_godot_exact.write_text("{}", encoding="utf-8")
    (godot_data_exact / "HelperTool.runtimeconfig.json").write_text("{}", encoding="utf-8")
    assert find_runtimeconfig_path(exe_godot_exact) == cfg_godot_exact

    dir_godot_single = tmp_path / "godot4_single"
    godot_data_single = dir_godot_single / "data_ProjectAssembly_windows_x86_64"
    godot_data_single.mkdir(parents=True)
    exe_godot_single = dir_godot_single / "RenamedLauncher.exe"
    exe_godot_single.write_bytes(b"MZ")
    cfg_godot_single = godot_data_single / "ProjectAssembly.runtimeconfig.json"
    cfg_godot_single.write_text("{}", encoding="utf-8")
    assert find_runtimeconfig_path(exe_godot_single) == cfg_godot_single

    dir_godot_ambig = tmp_path / "godot4_ambig"
    godot_data_ambig = dir_godot_ambig / "data_Ambig_windows_x86_64"
    godot_data_ambig.mkdir(parents=True)
    (godot_data_ambig / "One.runtimeconfig.json").write_text("{}", encoding="utf-8")
    (godot_data_ambig / "Two.runtimeconfig.json").write_text("{}", encoding="utf-8")
    assert find_runtimeconfig_path(dir_godot_ambig / "Launcher.exe") is None

    # 5. Local Stardew Valley check if installed
    if STARDEW_EXE.is_file():
        stardew_cfg = find_runtimeconfig_path(STARDEW_EXE)
        assert stardew_cfg is not None
        assert stardew_cfg.name == "Stardew Valley.runtimeconfig.json"
        assert stardew_cfg.is_file()


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="Windows x64 Frida CModule + PE64 clrjit harness test",
)
def test_dotnet_js_unwraps_precode_reads_string_and_stringbuilder_coalesces_typewriter_and_splits_callers(
    tmp_path: Path,
) -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert DOTNET_JS.is_file(), f"Missing {DOTNET_JS}"

    # Allocate executable memory in current process for our mock target functions,
    # E9 rel32 FixupPrecode stub, and mock ICorJitCompiler::compileMethod!
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
    k32.VirtualFree.restype = ctypes.c_int
    k32.LoadLibraryW.argtypes = [ctypes.c_wchar_p]
    k32.LoadLibraryW.restype = ctypes.c_void_p
    k32.FreeLibrary.argtypes = [ctypes.c_void_p]
    k32.FreeLibrary.restype = ctypes.c_int

    MEM_COMMIT_RESERVE = 0x3000
    MEM_RELEASE = 0x8000
    PAGE_EXECUTE_READWRITE = 0x40

    code_page = k32.VirtualAlloc(None, 0x2000, MEM_COMMIT_RESERVE, PAGE_EXECUTE_READWRITE)
    assert code_page, "VirtualAlloc failed"

    clrjit_handle = None
    session = None
    script = None
    try:
        # Layout inside code_page (all x64 machine code stubs with generous padding so Frida
        # Interceptor can safely relocate >= 16 bytes on every target body!):
        #
        # +0x000: 8-byte FixupPrecode stub: E9 <rel32 to +0x100> CC CC CC
        #         (Must NOT have its byte 0 overwritten by Interceptor — unwrapJitStub must follow E9 to +0x100!)
        # +0x100: DialogueBox_ctor(void* thisPtr, void* dotnetStr) -> returns 42
        # +0x200: DialogueBox_getCurrentString(void* thisPtr) -> returns rcx's stored string ptr ([rcx])
        # +0x300: SpriteText_drawString(void* batchPtr, void* dotnetStr) -> static (argIndex=1), returns 7
        # +0x400: SpriteBatch_DrawString_Str(void* thisPtr, void* fontPtr, void* dotnetStr) -> instance (argIndex=2)
        # +0x500: SpriteBatch_DrawString_SB(void* thisPtr, void* fontPtr, void* dotnetSb) -> instance (argIndex=2)
        # +0x600: Caller_HUD(void* fnPtr, void* thisPtr, void* fontPtr, void* textObj) -> calls fnPtr(thisPtr, fontPtr, textObj)
        # +0x700: Caller_NPC(void* fnPtr, void* thisPtr, void* fontPtr, void* textObj) -> calls fnPtr(thisPtr, fontPtr, textObj)
        # +0x800: Tier0_Method(void* thisPtr, void* dotnetStr) -> returns 10
        # +0x900: Tier1_Method(void* thisPtr, void* dotnetStr) -> returns 20 (promoted via compileMethod!)
        # +0xA00: mock_compileMethod(this, comp, info, flags, nativeEntryOut, nativeSizeOut):
        #         writes [rsp+0x28] (*nativeEntryOut) = rdx (we pass desired newCodeAddr in comp/rdx!) & returns 0 (CORJIT_OK)
        # +0xB00: mock_getJit() -> returns pointer to jit_instance at +0xC00
        # +0xC00: jit_instance { vtable_ptr -> +0xC10 }, +0xC10: vtable[0] = +0xA00 (mock_compileMethod)

        def _write_at(offset: int, payload: bytes) -> int:
            addr = code_page + offset
            ctypes.memmove(addr, payload, len(payload))
            return addr

        nop_sled = b"\x90" * 24

        # +0x100: DialogueBox_ctor: mov eax, 42; nop*24; ret
        dialogue_ctor_body = _write_at(0x100, b"\xb8\x2a\x00\x00\x00" + nop_sled + b"\xc3")

        # +0x000: 8-byte FixupPrecode E9 rel32 -> +0x100, padded with 0xCC int3 traps
        rel32_to_ctor = dialogue_ctor_body - (code_page + 0x000 + 5)
        precode_addr = _write_at(0x000, b"\xe9" + struct.pack("<i", rel32_to_ctor) + b"\xcc\xcc\xcc")

        # +0x200: DialogueBox_getCurrentString(void* boxPtr): mov rax, [rcx]; nop*24; ret
        get_current_str_addr = _write_at(0x200, b"\x48\x8b\x01" + nop_sled + b"\xc3")

        # +0x300: SpriteText_drawString(void* b, void* str): mov eax, 7; nop*24; ret
        sprite_text_addr = _write_at(0x300, b"\xb8\x07\x00\x00\x00" + nop_sled + b"\xc3")

        # +0x400: SpriteBatch_DrawString_Str(this, font, str): mov eax, 11; nop*24; ret
        sb_draw_str_addr = _write_at(0x400, b"\xb8\x0b\x00\x00\x00" + nop_sled + b"\xc3")

        # +0x500: SpriteBatch_DrawString_SB(this, font, sb): mov eax, 13; nop*24; ret
        sb_draw_sb_addr = _write_at(0x500, b"\xb8\x0d\x00\x00\x00" + nop_sled + b"\xc3")

        # Caller wrapper: sub rsp, 0x28; mov rax, rcx; mov rcx, rdx; mov rdx, r8; mov r8, r9; call rax; add rsp, 0x28; ret
        caller_code = (
            b"\x48\x83\xec\x28"
            b"\x48\x89\xc8"
            b"\x48\x89\xd1"
            b"\x4c\x89\xc2"
            b"\x4c\x89\xca"  # wait: r8 = r9 -> 4D 89 C8! Let's encode exact bytes below.
        )
        # Exact x64 bytes for caller(fn=rcx, a0=rdx, a1=r8, a2=r9) -> fn(a0, a1, a2):
        # 48 83 EC 28       sub rsp, 0x28
        # 48 8B C1          mov rax, rcx
        # 48 8B CA          mov rcx, rdx
        # 49 8B D0          mov rdx, r8
        # 4D 8B C1          mov r8, r9
        # FF D0             call rax
        # 48 83 C4 28       add rsp, 0x28
        # C3                ret
        caller_stub = (
            b"\x48\x83\xec\x28"
            b"\x48\x8b\xc1"
            b"\x48\x8b\xca"
            b"\x49\x8b\xd0"
            b"\x4d\x8b\xc1"
            b"\xff\xd0"
            b"\x48\x83\xc4\x28"
            b"\xc3"
        )
        del caller_code
        caller_hud_addr = _write_at(0x600, caller_stub)
        caller_npc_addr = _write_at(0x700, caller_stub)

        # +0x800: Tier0_Method(this, str) -> returns 10
        tier0_addr = _write_at(0x800, b"\xb8\x0a\x00\x00\x00" + nop_sled + b"\xc3")
        # +0x900: Tier1_Method(this, str) -> returns 20
        tier1_addr = _write_at(0x900, b"\xb8\x14\x00\x00\x00" + nop_sled + b"\xc3")

        # +0xA00: mock_compileMethod(this=rcx, comp=rdx, info=r8, flags=r9, nativeEntryOut=[rsp+0x28], nativeSizeOut=[rsp+0x30]):
        # Stores rdx (desired new native entry passed by test!) into *nativeEntryOut, stores 32 into *nativeSizeOut, returns 0 (CORJIT_OK):
        # 48 8B 44 24 28    mov rax, [rsp + 0x28]
        # 48 89 10          mov [rax], rdx
        # 48 8B 44 24 30    mov rax, [rsp + 0x30]
        # C7 00 20 00 00 00 mov dword ptr [rax], 0x20
        # 31 C0             xor eax, eax
        # 90 * 16
        # C3                ret
        compile_method_addr = _write_at(
            0xA00,
            b"\x48\x8b\x44\x24\x28"
            b"\x48\x89\x10"
            b"\x48\x8b\x44\x24\x30"
            b"\xc7\x00\x20\x00\x00\x00"
            b"\x31\xc0"
            + (b"\x90" * 16)
            + b"\xc3",
        )

        jit_instance_addr = code_page + 0xC00
        jit_vtable_addr = code_page + 0xC10
        _write_at(0xC00, struct.pack("<Q", jit_vtable_addr))
        _write_at(0xC10, struct.pack("<Q", compile_method_addr))

        # +0xB00: mock_getJit(): mov rax, jit_instance_addr; ret
        mock_get_jit_addr = _write_at(
            0xB00,
            b"\x48\xb8" + struct.pack("<Q", jit_instance_addr) + (b"\x90" * 16) + b"\xc3",
        )

        # Build and load a real PE64 DLL named clrjit.dll exporting getJit -> mock_get_jit_addr
        clrjit_dll_path = _build_pe64_test_dll(
            tmp_path / "clrjit.dll",
            {"getJit": b"\x48\xb8" + struct.pack("<Q", mock_get_jit_addr) + b"\xff\xe0"},
        )
        clrjit_handle = k32.LoadLibraryW(str(clrjit_dll_path))
        assert clrjit_handle, "Failed to load test clrjit.dll"

        # Attach Frida in-process and load runtime.js + dotnet.js
        bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + DOTNET_JS.read_text(encoding="utf-8")
        events: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "text_event":
                    with lock:
                        events.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(os.getpid())
        script = session.create_script(bundle_src)
        script.on("message", on_message)
        script.load()

        tier_method_handle = 0x7FF000ABCDEF1234

        descriptors = [
            {
                "stream": "dotnet:StardewValley.DialogueBox",
                "label": ".NET · Hộp thoại (DialogueBox)",
                "hook": "DialogueBox..ctor",
                "addr": hex(precode_addr),
                "methodHandle": "0x7ff0000000000001",
                "argIndex": 1,
                "isStatic": False,
                "argKind": "string",
                "returnKind": "",
                "splitByCaller": False,
                "priority": 98,
                "autoSelect": True,
            },
            {
                "stream": "dotnet:StardewValley.DialogueBox",
                "label": ".NET · Hộp thoại (DialogueBox)",
                "hook": "DialogueBox.getCurrentString",
                "addr": hex(get_current_str_addr),
                "methodHandle": "0x7ff0000000000002",
                "argIndex": -1,
                "isStatic": False,
                "argKind": "none",
                "returnKind": "string",
                "splitByCaller": False,
                "priority": 98,
                "autoSelect": True,
            },
            {
                "stream": "dotnet:SpriteText.drawString",
                "label": ".NET · Biểu ngữ (SpriteText)",
                "hook": "SpriteText.drawString",
                "addr": hex(sprite_text_addr),
                "methodHandle": "0x7ff0000000000003",
                "argIndex": 1,
                "isStatic": True,
                "argKind": "string",
                "returnKind": "",
                "splitByCaller": False,
                "priority": 96,
                "autoSelect": True,
            },
            {
                "stream": "dotnet:SpriteBatch.DrawString",
                "label": ".NET · Vẽ chữ (SpriteBatch)",
                "hook": "SpriteBatch.DrawString",
                "addr": hex(sb_draw_str_addr),
                "methodHandle": "0x7ff0000000000004",
                "argIndex": 2,
                "isStatic": False,
                "argKind": "string",
                "returnKind": "",
                "splitByCaller": True,
                "priority": 82,
                "autoSelect": False,
            },
            {
                "stream": "dotnet:SpriteBatch.DrawString",
                "label": ".NET · Vẽ chữ (SpriteBatch)",
                "hook": "SpriteBatch.DrawString",
                "addr": hex(sb_draw_sb_addr),
                "methodHandle": "0x7ff0000000000005",
                "argIndex": 2,
                "isStatic": False,
                "argKind": "stringbuilder",
                "returnKind": "",
                "splitByCaller": True,
                "priority": 82,
                "autoSelect": False,
            },
            {
                "stream": "dotnet:TieredDialogue",
                "label": ".NET · Tiered Dialogue",
                "hook": "TieredDialogue.Show",
                "addr": hex(tier0_addr),
                "methodHandle": hex(tier_method_handle),
                "argIndex": 1,
                "isStatic": False,
                "argKind": "string",
                "returnKind": "",
                "splitByCaller": False,
                "priority": 95,
                "autoSelect": True,
            },
        ]

        installed = script.exports_sync.install_dotnet_hooks(descriptors)
        assert installed == 6
        with lock:
            assert errors == [], f"Frida errors during installDotnetHooks: {errors}"

        # 1. Verify FixupPrecode byte 0 (0xE9) was NOT clobbered — unwrapJitStub attached to +0x100!
        first_precode_byte = ctypes.string_at(precode_addr, 1)
        assert first_precode_byte == b"\xe9", (
            f"FixupPrecode stub was overwritten instead of unwrapped! Byte0={first_precode_byte!r}"
        )

        fn_two_arg = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        fn_one_arg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        fn_caller = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        fn_compile_method = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )

        call_precode_ctor = fn_two_arg(precode_addr)
        call_get_cur_str = fn_one_arg_ptr(get_current_str_addr)
        call_sprite_text = fn_two_arg(sprite_text_addr)
        call_via_hud = fn_caller(caller_hud_addr)
        call_via_npc = fn_caller(caller_npc_addr)
        call_tier0 = fn_two_arg(tier0_addr)
        call_tier1 = fn_two_arg(tier1_addr)
        call_compile_method = fn_compile_method(compile_method_addr)

        # Invoke precode -> unwrapped DialogueBox..ctor
        s_ctor = _alloc_dotnet_string("Welcome to Pelican Town!$h")
        assert call_precode_ctor(0x11110000, ctypes.addressof(s_ctor)) == 42

        assert _wait_for_predicate(lambda: len(events) >= 1, timeout=2.0)
        with lock:
            ev_ctor = events[0]
        assert ev_ctor["stream"] == "dotnet:StardewValley.DialogueBox"
        assert ev_ctor["auto_select"] is True
        assert ev_ctor["priority"] == 98
        cleaned_ctor = clean_hook_event(ev_ctor, engine_id="dotnet")
        assert cleaned_ctor is not None
        assert cleaned_ctor.text == "Welcome to Pelican Town!"

        # 2. Invoke getCurrentString() 8 times at 60 FPS with same page string, then switch to page 2
        s_page1 = _alloc_dotnet_string("Spring has arrived in the valley.$h")
        s_page2 = _alloc_dotnet_string("Plant these parsnip seeds today!$u")
        box_slot = (ctypes.c_void_p * 1)(ctypes.addressof(s_page1))
        for _ in range(8):
            ret_ptr = call_get_cur_str(ctypes.addressof(box_slot))
            assert ret_ptr == ctypes.addressof(s_page1)
            time.sleep(0.01)

        assert _wait_for_predicate(lambda: len(events) >= 2, timeout=2.0)
        box_slot[0] = ctypes.addressof(s_page2)
        for _ in range(4):
            assert call_get_cur_str(ctypes.addressof(box_slot)) == ctypes.addressof(s_page2)
            time.sleep(0.01)

        assert _wait_for_predicate(lambda: len(events) >= 3, timeout=2.0)
        time.sleep(0.18)
        with lock:
            dbox_texts = [
                clean_hook_event(e, engine_id="dotnet").text
                for e in events
                if e["stream"] == "dotnet:StardewValley.DialogueBox"
                and clean_hook_event(e, engine_id="dotnet") is not None
            ]
        assert dbox_texts == [
            "Welcome to Pelican Town!",
            "Spring has arrived in the valley.",
            "Plant these parsnip seeds today!",
        ]

        # 3. Progressive typewriter calls on static SpriteText.drawString (including 1-char 60-FPS duplicate!)
        typewriter_steps = [
            _alloc_dotnet_string("G"),
            _alloc_dotnet_string("G"),
            _alloc_dotnet_string("Go"),
            _alloc_dotnet_string("Good "),
            _alloc_dotnet_string("Good morning, farmer!$h"),
            _alloc_dotnet_string("Good morning, farmer!$h"),
        ]
        for step_buf in typewriter_steps:
            assert call_sprite_text(0x22220000, ctypes.addressof(step_buf)) == 7
            time.sleep(0.015)

        assert _wait_for_predicate(
            lambda: any(e["stream"] == "dotnet:SpriteText.drawString" for e in events),
            timeout=2.0,
        )
        time.sleep(0.18)
        with lock:
            sprite_events = [e for e in events if e["stream"] == "dotnet:SpriteText.drawString"]
        assert len(sprite_events) == 1, f"Expected 1 coalesced SpriteText event, got {sprite_events}"
        cleaned_sprite = clean_hook_event(sprite_events[0], engine_id="dotnet")
        assert cleaned_sprite is not None
        assert cleaned_sprite.text == "Good morning, farmer!"
        assert cleaned_sprite.auto_select is True
        assert cleaned_sprite.priority == 96

        # 4. Per-caller stream splitting on SpriteBatch.DrawString (System.String & multi-chunk StringBuilder)
        s_hud = _alloc_dotnet_string("Day 1 - Spring")
        sb_npc, _sb_refs = _alloc_dotnet_stringbuilder(["The ocean breeze ", "feels wonderful today!$h"])

        assert call_via_hud(sb_draw_str_addr, 0x33330000, 0x44440000, ctypes.addressof(s_hud)) == 11
        assert call_via_npc(sb_draw_sb_addr, 0x33330000, 0x44440000, ctypes.addressof(sb_npc)) == 13

        assert _wait_for_predicate(
            lambda: sum(1 for e in events if e["stream"].startswith("dotnet:SpriteBatch.DrawString|")) >= 2,
            timeout=2.0,
        )
        with lock:
            sb_events = [e for e in events if e["stream"].startswith("dotnet:SpriteBatch.DrawString|")]
        assert len(sb_events) == 2
        assert sb_events[0]["stream"] != sb_events[1]["stream"], (
            f"Expected distinct per-caller streams for HUD vs NPC, got {sb_events}"
        )
        for sb_ev in sb_events:
            assert sb_ev["auto_select"] is False
            assert sb_ev["priority"] == 82
        sb_cleaned_texts = {
            clean_hook_event(e, engine_id="dotnet").text
            for e in sb_events
            if clean_hook_event(e, engine_id="dotnet") is not None
        }
        assert sb_cleaned_texts == {"Day 1 - Spring", "The ocean breeze feels wonderful today!"}

        # 5. Tier-0 -> Tier-1 clrjit!compileMethod promotion for tracked methodHandle
        s_tier0 = _alloc_dotnet_string("Hello from Tier-0 JIT!")
        assert call_tier0(0x55550000, ctypes.addressof(s_tier0)) == 10
        assert _wait_for_predicate(
            lambda: any(e["stream"] == "dotnet:TieredDialogue" for e in events),
            timeout=2.0,
        )

        # Simulate CoreCLR invoking ICorJitCompiler::compileMethod for tier_method_handle -> tier1_addr
        corinfo_method_info = (ctypes.c_uint64 * 4)(tier_method_handle, 0, 0, 0)
        native_entry_out = ctypes.c_uint64(0)
        native_size_out = ctypes.c_uint32(0)
        jit_rc = call_compile_method(
            jit_instance_addr,
            tier1_addr,  # mock_compileMethod writes comp (arg1) into *nativeEntryOut
            ctypes.addressof(corinfo_method_info),
            0,
            ctypes.addressof(native_entry_out),
            ctypes.addressof(native_size_out),
        )
        assert jit_rc == 0
        assert native_entry_out.value == tier1_addr

        s_tier1 = _alloc_dotnet_string("Promoted to Tier-1 Optimized JIT!$h")
        assert call_tier1(0x55550000, ctypes.addressof(s_tier1)) == 20
        assert _wait_for_predicate(
            lambda: sum(1 for e in events if e["stream"] == "dotnet:TieredDialogue") >= 2,
            timeout=2.0,
        )
        with lock:
            tiered_texts = [
                clean_hook_event(e, engine_id="dotnet").text
                for e in events
                if e["stream"] == "dotnet:TieredDialogue"
                and clean_hook_event(e, engine_id="dotnet") is not None
            ]
        assert tiered_texts == [
            "Hello from Tier-0 JIT!",
            "Promoted to Tier-1 Optimized JIT!",
        ]

        # 6. Clean dispose() detaches all hooks and emits nothing further
        assert script.exports_sync.dispose() is True
        with lock:
            count_before_after_dispose = len(events)

        s_after = _alloc_dotnet_string("Should not be captured after dispose")
        assert call_precode_ctor(0x11110000, ctypes.addressof(s_after)) == 42
        assert call_tier1(0x55550000, ctypes.addressof(s_after)) == 20
        time.sleep(0.20)

        with lock:
            assert errors == [], f"Unexpected Frida script errors: {errors}"
            assert len(events) == count_before_after_dispose
    finally:
        if script is not None:
            try:
                script.unload()
            except Exception:
                pass
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if clrjit_handle:
            k32.FreeLibrary(clrjit_handle)
        k32.VirtualFree(code_page, 0, MEM_RELEASE)


@pytest.mark.skipif(
    sys.platform != "win32" or _find_dotnet_host() is None,
    reason="Requires Windows host with dotnet CoreCLR runtime installed",
)
def test_dotnet_coreclr_live_subprocess_end_to_end(tmp_path: Path) -> None:
    from core.hook.dotnet_probe import ensure_dotnet_probe_binary, find_csc_compiler, find_runtimeconfig_path

    csc_path = find_csc_compiler()
    dotnet_info = _find_dotnet_host()
    if csc_path is None or dotnet_info is None:
        pytest.skip("Requires both Windows csc.exe and dotnet CoreCLR runtime")

    dotnet_exe, tfm, runtime_ver = dotnet_info
    probe_dll = ensure_dotnet_probe_binary(tmp_path / "cache")
    assert probe_dll is not None and probe_dll.is_file()

    # Compile a tiny managed CoreCLR target app defining StardewValley.Menus.DialogueBox
    # and Microsoft.Xna.Framework.Graphics.SpriteBatch, warming JIT BEFORE Frida attaches!
    app_dir = tmp_path / "live_coreclr_game"
    app_dir.mkdir()
    app_cs = app_dir / "FakeMonoGame.cs"
    app_dll = app_dir / "FakeMonoGame.dll"
    app_cfg = app_dir / "FakeMonoGame.runtimeconfig.json"

    app_cfg.write_text(
        json.dumps(
            {
                "runtimeOptions": {
                    "tfm": tfm,
                    "framework": {
                        "name": "Microsoft.NETCore.App",
                        "version": runtime_ver,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    app_cs.write_text(
        """
using System;
using System.Runtime.CompilerServices;
using System.Text;

namespace Microsoft.Xna.Framework.Graphics
{
    public class SpriteFont {}

    public class SpriteBatch
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public void DrawString(SpriteFont font, string text)
        {
            if (text == null) throw new ArgumentNullException("text");
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public void DrawString(SpriteFont font, StringBuilder text)
        {
            if (text == null) throw new ArgumentNullException("text");
        }
    }
}

namespace StardewValley.BellsAndWhistles
{
    public static class SpriteText
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static void drawString(Microsoft.Xna.Framework.Graphics.SpriteBatch b, string s)
        {
            if (s == null) throw new ArgumentNullException("s");
        }
    }
}

namespace StardewValley.Menus
{
    public class DialogueBox
    {
        private string _cur;

        [MethodImpl(MethodImplOptions.NoInlining)]
        public DialogueBox(string dialogue)
        {
            _cur = dialogue;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public string getCurrentString()
        {
            return _cur;
        }
    }
}

public static class Program
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DrawNpcOverlay(Microsoft.Xna.Framework.Graphics.SpriteBatch sb, Microsoft.Xna.Framework.Graphics.SpriteFont font)
    {
        StringBuilder builder = new StringBuilder(4);
        builder.Append("Real CoreCLR ");
        builder.Append("StringBuilder works!$h");
        sb.DrawString(font, builder);
    }

    public static int Main(string[] args)
    {
        if (args != null && args.Length > 0 && System.IO.File.Exists(args[0]))
        {
            // Load a broken mod assembly whose dependency DLL was deleted on purpose
            // to prove ReflectionTypeLoadException in GetTypes() never aborts discovery!
            System.Reflection.Assembly.LoadFrom(args[0]);
        }

        var font = new Microsoft.Xna.Framework.Graphics.SpriteFont();
        var sb = new Microsoft.Xna.Framework.Graphics.SpriteBatch();
        // Pre-JIT warm target methods BEFORE Frida attaches (1 call -> Tier-0 JIT)!
        var warmBox = new StardewValley.Menus.DialogueBox("Warmup");
        string w = warmBox.getCurrentString();
        sb.DrawString(font, w);
        sb.DrawString(font, new StringBuilder("WarmSB"));
        StardewValley.BellsAndWhistles.SpriteText.drawString(sb, "WarmSprite");

        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        var box = new StardewValley.Menus.DialogueBox("Hello from live CoreCLR!$h");
        for (int i = 0; i < 4; i++)
        {
            box.getCurrentString();
        }
        DrawNpcOverlay(sb, font);

        // Trigger real Tier-0 -> Tier-1 JIT promotion (>30 calls + brief pause for background JIT)
        for (int i = 0; i < 60; i++)
        {
            StardewValley.BellsAndWhistles.SpriteText.drawString(sb, "Tier warmup call");
        }
        System.Threading.Thread.Sleep(220);
        StardewValley.BellsAndWhistles.SpriteText.drawString(sb, "Survived real Tier-1 promotion!$h");

        Console.WriteLine("SPOKEN");
        Console.Out.Flush();
        Console.ReadLine();

        var postBox = new StardewValley.Menus.DialogueBox("After detach safe run");
        if (postBox.getCurrentString() != "After detach safe run") return 2;
        Console.WriteLine("DONE_OK");
        Console.Out.Flush();
        return 0;
    }
}
""",
        encoding="utf-8-sig",
    )

    compile_res = subprocess.run(
        [
            str(csc_path),
            "/nologo",
            "/optimize+",
            "/target:exe",
            "/platform:anycpu",
            f"/out:{app_dll}",
            str(app_cs),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert compile_res.returncode == 0, f"Failed compiling test app: {compile_res.stdout}\n{compile_res.stderr}"

    # Build a broken mod assembly referencing a deleted dependency DLL to verify
    # ReflectionTypeLoadException safety in AppDomain.CurrentDomain.GetAssemblies()
    dep_cs = app_dir / "MissingSmapiDep.cs"
    dep_dll = app_dir / "MissingSmapiDep.dll"
    dep_cs.write_text("namespace MissingMod { public class GhostBase {} }", encoding="utf-8-sig")
    dep_res = subprocess.run(
        [str(csc_path), "/nologo", "/target:library", f"/out:{dep_dll}", str(dep_cs)],
        capture_output=True,
        timeout=30,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert dep_res.returncode == 0

    mod_cs = app_dir / "BrokenMod.cs"
    mod_dll = app_dir / "BrokenMod.dll"
    mod_cs.write_text(
        "namespace BrokenSmapiMod { public class GoodHelper {} public class BadMod : MissingMod.GhostBase {} }",
        encoding="utf-8-sig",
    )
    mod_res = subprocess.run(
        [
            str(csc_path),
            "/nologo",
            "/target:library",
            f"/reference:{dep_dll}",
            f"/out:{mod_dll}",
            str(mod_cs),
        ],
        capture_output=True,
        timeout=30,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert mod_res.returncode == 0
    dep_dll.unlink()  # Delete dependency so BrokenMod.GetTypes() throws ReflectionTypeLoadException!

    resolved_cfg = find_runtimeconfig_path(app_dir / "FakeMonoGame.exe")
    assert resolved_cfg == app_cfg

    child = subprocess.Popen(
        [str(dotnet_exe), str(app_dll), str(mod_dll)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        ready_line = child.stdout.readline().strip()
        assert ready_line == "READY", f"Child failed to start: {ready_line!r}, stderr={child.stderr.read() if child.stderr else ''}"

        bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + DOTNET_JS.read_text(encoding="utf-8")
        events: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "text_event":
                    with lock:
                        events.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle_src)
        script.on("message", on_message)
        script.load()

        out_json = tmp_path / "probe_out.json"
        probe_ok = script.exports_sync.run_dotnet_probe(
            str(probe_dll),
            str(resolved_cfg),
            str(out_json),
        )
        assert probe_ok is True, f"runDotnetProbe returned {probe_ok!r}, errors={errors}"
        assert out_json.is_file(), "Probe output JSON was not written"

        descriptors = json.loads(out_json.read_text(encoding="utf-8"))
        assert isinstance(descriptors, list) and len(descriptors) >= 4, f"Unexpected descriptors: {descriptors}"

        hook_count = script.exports_sync.install_dotnet_hooks(descriptors)
        assert hook_count >= 4

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "SPOKEN"

        def _has_all_expected() -> bool:
            with lock:
                cleaned = [
                    clean_hook_event(e, engine_id="dotnet")
                    for e in events
                ]
            texts = {c.text for c in cleaned if c is not None}
            return (
                "Hello from live CoreCLR!" in texts
                and "Real CoreCLR StringBuilder works!" in texts
                and "Survived real Tier-1 promotion!" in texts
            )

        assert _wait_for_predicate(_has_all_expected, timeout=4.0), f"Missing live CoreCLR texts in {events}"

        assert script.exports_sync.dispose() is True
        script.unload()
        script = None
        session.detach()
        session = None
        time.sleep(0.20)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DONE_OK"
        assert child.wait(timeout=15.0) == 0
    finally:
        if script is not None:
            try:
                script.unload()
            except Exception:
                pass
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3.0)


@pytest.mark.skipif(sys.platform != "win32", reason="Requires Windows .NET Framework 4.x CLR")
def test_dotnet_framework_live_subprocess_end_to_end(tmp_path: Path) -> None:
    from core.hook.dotnet_probe import ensure_dotnet_probe_binary, find_csc_compiler

    csc_path = find_csc_compiler()
    if csc_path is None:
        pytest.skip("Requires Windows built-in csc.exe")

    probe_dll = ensure_dotnet_probe_binary(tmp_path / "fw_cache")
    assert probe_dll is not None and probe_dll.is_file()

    fw_dir = tmp_path / "fw_game"
    fw_dir.mkdir()
    fw_cs = fw_dir / "FrameworkGame.cs"
    fw_exe = fw_dir / "FrameworkGame.exe"
    fw_cs.write_text(
        """
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace StardewValley.Menus
{
    public class DialogueBox
    {
        private string _s;
        [MethodImpl(MethodImplOptions.NoInlining)]
        public DialogueBox(string s) { _s = s; }
        [MethodImpl(MethodImplOptions.NoInlining)]
        public string getCurrentString() { return _s; }
    }
}

public static class Program
{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr GetModuleHandleW(string lpModuleName);

    private static bool IsFridaAgentLoaded()
    {
        return GetModuleHandleW("frida-agent-64.dll") != IntPtr.Zero
            || GetModuleHandleW("frida-agent-32.dll") != IntPtr.Zero
            || GetModuleHandleW("frida-agent.dll") != IntPtr.Zero;
    }

    public static int Main()
    {
        var warm = new StardewValley.Menus.DialogueBox("Warm");
        warm.getCurrentString();
        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        var d = new StardewValley.Menus.DialogueBox("Hello from .NET Framework 4.8!$h");
        d.getCurrentString();
        Console.WriteLine("SPOKEN");
        Console.Out.Flush();
        Console.ReadLine();

        for (int i = 0; i < 100 && IsFridaAgentLoaded(); i++)
        {
            Thread.Sleep(15);
        }

        if (new StardewValley.Menus.DialogueBox("Post detach").getCurrentString() != "Post detach")
        {
            return 2;
        }
        Console.WriteLine("DONE_OK");
        Console.Out.Flush();
        return 0;
    }
}
""",
        encoding="utf-8-sig",
    )

    platform_flag = "/platform:x64" if struct.calcsize("P") == 8 else "/platform:x86"
    res = subprocess.run(
        [str(csc_path), "/nologo", "/optimize+", "/target:exe", platform_flag, f"/out:{fw_exe}", str(fw_cs)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert res.returncode == 0, f"Failed building .NET Framework test exe: {res.stdout}\n{res.stderr}"

    child = subprocess.Popen(
        [str(fw_exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

        bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + DOTNET_JS.read_text(encoding="utf-8")
        events: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "text_event":
                    with lock:
                        events.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle_src)
        script.on("message", on_message)
        script.load()

        out_json = tmp_path / "fw_probe_out.json"
        probe_ok = script.exports_sync.run_dotnet_probe(str(probe_dll), "", str(out_json))
        assert probe_ok is True, f".NET Framework runDotnetProbe failed: {errors}"
        descriptors = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(descriptors) >= 2

        assert script.exports_sync.install_dotnet_hooks(descriptors) >= 2

        child.stdin.write("GO\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "SPOKEN"

        assert _wait_for_predicate(
            lambda: any(
                (c := clean_hook_event(e, engine_id="dotnet")) is not None
                and c.text == "Hello from .NET Framework 4.8!"
                for e in events
            ),
            timeout=4.0,
        ), f"Expected .NET Framework dialogue event, got {events}"

        assert script.exports_sync.dispose() is True
        script.unload()
        script = None
        session.detach()
        session = None
        time.sleep(0.20)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DONE_OK"
        assert child.wait(timeout=15.0) == 0
    finally:
        if script is not None:
            try:
                script.unload()
            except Exception:
                pass
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3.0)


def _find_self_contained_coreclr_dir() -> tuple[Path, Path, Path | None, str] | None:
    """Locate (clr_dir, hostfxr_dll, deps_json_or_none, runtime_ver), preferring Stardew Valley."""
    stardew_dir = STARDEW_EXE.parent
    stardew_deps = stardew_dir / "Stardew Valley.deps.json"
    if (
        (stardew_dir / "coreclr.dll").is_file()
        and (stardew_dir / "hostfxr.dll").is_file()
        and (stardew_dir / "hostpolicy.dll").is_file()
        and stardew_deps.is_file()
    ):
        return stardew_dir, stardew_dir / "hostfxr.dll", stardew_deps, "6.0.32"

    dotnet_info = _find_dotnet_host()
    if dotnet_info is None:
        return None
    dotnet_exe, _tfm, runtime_ver = dotnet_info
    fx_dir = dotnet_exe.parent / "shared" / "Microsoft.NETCore.App" / runtime_ver
    hostfxr_dir = dotnet_exe.parent / "host" / "fxr"
    hostfxr_candidates = sorted(hostfxr_dir.glob("*/hostfxr.dll"), reverse=True) if hostfxr_dir.is_dir() else []
    if (fx_dir / "coreclr.dll").is_file() and hostfxr_candidates:
        return fx_dir, hostfxr_candidates[0], None, runtime_ver
    return None


@pytest.mark.skipif(
    sys.platform != "win32" or _find_self_contained_coreclr_dir() is None,
    reason="Requires Windows host with CoreCLR runtime DLLs installed",
)
def test_dotnet_self_contained_coreclr_direct_fallback_and_stardew_stream_isolation(
    tmp_path: Path,
) -> None:
    from core.hook.dotnet_probe import ensure_dotnet_probe_binary, find_csc_compiler

    csc_path = find_csc_compiler()
    clr_info = _find_self_contained_coreclr_dir()
    if csc_path is None or clr_info is None:
        pytest.skip("Requires Windows csc.exe and CoreCLR runtime directory")

    clr_dir, hostfxr_dll, deps_json, runtime_ver = clr_info
    probe_dll = ensure_dotnet_probe_binary(tmp_path / "sc_cache")
    assert probe_dll is not None and probe_dll.is_file()

    app_dir = tmp_path / "self_contained_stardew"
    app_dir.mkdir()
    app_cs = app_dir / "SelfContainedStardew.cs"
    app_dll = app_dir / "SelfContainedStardew.dll"
    sc_cfg = app_dir / "SelfContainedStardew.runtimeconfig.json"

    # Exact self-contained runtimeconfig schema used by Stardew Valley (.NET 6.0.32):
    # hostfxr_initialize_for_runtime_config rejects `includedFrameworks` with 0x80008093!
    major_ver = runtime_ver.split(".", 1)[0]
    sc_cfg.write_text(
        json.dumps(
            {
                "runtimeOptions": {
                    "tfm": f"net{major_ver}.0",
                    "includedFrameworks": [
                        {
                            "name": "Microsoft.NETCore.App",
                            "version": runtime_ver,
                        }
                    ],
                    "configProperties": {
                        "System.Runtime.TieredCompilation": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    app_cs.write_text(
        """
using System;
using System.Runtime.CompilerServices;

namespace Microsoft.Xna.Framework.Graphics
{
    public class SpriteBatch {}
}

namespace StardewValley
{
    public class Dialogue
    {
        private readonly string _line;
        [MethodImpl(MethodImplOptions.NoInlining)]
        public Dialogue(string line) { _line = line; }
        [MethodImpl(MethodImplOptions.NoInlining)]
        public string getCurrentDialogue() { return _line; }
    }
}

namespace StardewValley.BellsAndWhistles
{
    public static class SpriteText
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static void drawString(Microsoft.Xna.Framework.Graphics.SpriteBatch b, string s)
        {
            if (s == null) throw new ArgumentNullException("s");
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static void drawStringHorizontallyCenteredAt(Microsoft.Xna.Framework.Graphics.SpriteBatch b, string s)
        {
            drawString(b, s);
        }
    }
}

namespace StardewValley.Menus
{
    public class DialogueBox
    {
        private readonly StardewValley.Dialogue _characterDialogue;

        // NPC dialogue constructor (no string parameter — only Dialogue!), matching Krobus in Stardew Valley!
        [MethodImpl(MethodImplOptions.NoInlining)]
        public DialogueBox(StardewValley.Dialogue dialogue)
        {
            _characterDialogue = dialogue;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public string getCurrentString()
        {
            return _characterDialogue != null ? _characterDialogue.getCurrentDialogue() : "";
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public void drawPortrait(Microsoft.Xna.Framework.Graphics.SpriteBatch b)
        {
            StardewValley.BellsAndWhistles.SpriteText.drawStringHorizontallyCenteredAt(b, "Krobus");
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public void draw(Microsoft.Xna.Framework.Graphics.SpriteBatch b)
        {
            string cur = getCurrentString();
            StardewValley.BellsAndWhistles.SpriteText.drawString(b, cur);
            drawPortrait(b);
        }
    }
}

public static class Program
{
    public static int Main(string[] args)
    {
        var sb = new Microsoft.Xna.Framework.Graphics.SpriteBatch();
        // Open Krobus dialogue box BEFORE Frida even attaches (exactly like user opening dialogue then clicking Start!)
        var krobusDialogue = new StardewValley.Dialogue(
            "If you put your ear up to the right pipe, you can hear into any house from down here."
        );
        var openBox = new StardewValley.Menus.DialogueBox(krobusDialogue);
        openBox.draw(sb);

        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        // Simulate 6 consecutive 60-FPS render frames while Krobus's dialogue box sits open on screen:
        for (int frame = 0; frame < 6; frame++)
        {
            openBox.draw(sb);
            System.Threading.Thread.Sleep(16);
        }

        Console.WriteLine("FRAMES_DRAWN");
        Console.Out.Flush();
        Console.ReadLine();
        return 0;
    }
}
""",
        encoding="utf-8-sig",
    )

    compile_res = subprocess.run(
        [
            str(csc_path),
            "/nologo",
            "/optimize+",
            "/target:exe",
            "/platform:anycpu",
            f"/out:{app_dll}",
            str(app_cs),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert compile_res.returncode == 0, f"Failed compiling self-contained test app: {compile_res.stdout}\n{compile_res.stderr}"

    runner_py = tmp_path / "self_contained_host.py"
    runner_py.write_text(
        f"""
import ctypes, os, sys

clr_dir = r"{clr_dir}"
hostfxr_path = r"{hostfxr_dll}"
deps_path = r"{deps_json or ''}"
rt_cfg_path = r"{sc_cfg}"
app_dll = r"{app_dll}"

os.add_dll_directory(clr_dir)
if hostfxr_path and os.path.isfile(hostfxr_path):
    os.add_dll_directory(os.path.dirname(hostfxr_path))

if deps_path and os.path.isfile(deps_path):
    hf = ctypes.CDLL(hostfxr_path)
    hf.hostfxr_main.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_wchar_p)]
    hf.hostfxr_main.restype = ctypes.c_int
    fake_host = os.path.join(clr_dir, "dotnet.exe")
    argv = (ctypes.c_wchar_p * 7)(
        fake_host,
        "exec",
        "--runtimeconfig",
        rt_cfg_path,
        "--depsfile",
        deps_path,
        app_dll,
    )
    sys.exit(hf.hostfxr_main(7, argv))

if hostfxr_path and os.path.isfile(hostfxr_path):
    ctypes.CDLL(hostfxr_path)

cc = ctypes.CDLL(os.path.join(clr_dir, "coreclr.dll"))
cc.coreclr_initialize.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_uint),
]
cc.coreclr_initialize.restype = ctypes.c_int
cc.coreclr_execute_assembly.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_uint),
]
cc.coreclr_execute_assembly.restype = ctypes.c_int

tpa_files = [
    os.path.join(clr_dir, f)
    for f in os.listdir(clr_dir)
    if f.lower().endswith(".dll")
]
tpa_files.append(app_dll)
tpa = os.pathsep.join(tpa_files)

keys = (ctypes.c_char_p * 1)(b"TRUSTED_PLATFORM_ASSEMBLIES")
vals = (ctypes.c_char_p * 1)(tpa.encode("utf-8"))
host = ctypes.c_void_p()
domain_id = ctypes.c_uint()
rc = cc.coreclr_initialize(
    clr_dir.encode("utf-8"),
    b"SelfContainedStardew",
    1,
    keys,
    vals,
    ctypes.byref(host),
    ctypes.byref(domain_id),
)
if rc < 0:
    sys.stderr.write(f"coreclr_initialize failed: {{hex(rc & 0xffffffff)}}\\n")
    sys.exit(1)

exit_code = ctypes.c_uint(0)
rc_exec = cc.coreclr_execute_assembly(
    host,
    domain_id.value,
    0,
    None,
    app_dll.encode("utf-8"),
    ctypes.byref(exit_code),
)
if rc_exec < 0:
    sys.stderr.write(f"coreclr_execute_assembly failed: {{hex(rc_exec & 0xffffffff)}}\\n")
    sys.exit(2)
sys.exit(int(exit_code.value))
""",
        encoding="utf-8",
    )

    child = subprocess.Popen(
        [sys.executable, "-u", str(runner_py)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        ready = child.stdout.readline().strip()
        assert ready == "READY", f"Self-contained host failed: {ready!r}, stderr={child.stderr.read() if child.stderr else ''}"

        bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + DOTNET_JS.read_text(encoding="utf-8")
        events: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "text_event":
                    with lock:
                        events.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle_src)
        script.on("message", on_message)
        script.load()

        out_json = tmp_path / "sc_probe_out.json"
        probe_ok = script.exports_sync.run_dotnet_probe(
            str(probe_dll),
            str(sc_cfg),
            str(out_json),
        )
        assert probe_ok is True, f"Self-contained runDotnetProbe failed! errors={errors}"
        assert out_json.is_file()

        descriptors = json.loads(out_json.read_text(encoding="utf-8"))
        dbox_descs = [d for d in descriptors if d["stream"] == "dotnet:StardewValley.DialogueBox"]
        sprite_descs = [d for d in descriptors if d["stream"].startswith("dotnet:SpriteText")]
        assert len(dbox_descs) >= 1
        assert len(sprite_descs) >= 2
        for sd in sprite_descs:
            assert sd["autoSelect"] is False, f"SpriteText must not hijack autoSelect from DialogueBox: {sd}"
            assert sd["splitByCaller"] is True, f"SpriteText must splitByCaller to isolate Krobus nameplate vs dialogue: {sd}"

        installed = script.exports_sync.install_dotnet_hooks(descriptors)
        assert installed >= 3

        child.stdin.write("DRAW\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "FRAMES_DRAWN"

        expected_krobus_line = (
            "If you put your ear up to the right pipe, you can hear into any house from down here."
        )
        assert _wait_for_predicate(
            lambda: any(
                e["stream"] == "dotnet:StardewValley.DialogueBox"
                and (c := clean_hook_event(e, engine_id="dotnet")) is not None
                and c.text == expected_krobus_line
                for e in events
            ),
            timeout=3.0,
        ), f"Missing Krobus DialogueBox event in {events}"

        time.sleep(0.22)
        with lock:
            assert errors == [], f"Unexpected Frida errors: {errors}"
            dbox_events = [e for e in events if e["stream"] == "dotnet:StardewValley.DialogueBox"]
            sprite_streams = {
                e["stream"]: [
                    clean_hook_event(ev, engine_id="dotnet").text
                    for ev in events
                    if ev["stream"] == e["stream"] and clean_hook_event(ev, engine_id="dotnet") is not None
                ]
                for e in events
                if e["stream"].startswith("dotnet:SpriteText")
            }

        # DialogueBox emitted the Krobus sentence ONCE (60-FPS redraw deduplicated, zero "Krobus" collision!)
        assert len(dbox_events) == 1, f"Expected exactly 1 deduplicated DialogueBox event, got {dbox_events}"
        assert dbox_events[0]["auto_select"] is True
        assert dbox_events[0]["priority"] == 98

        # SpriteText isolated "Krobus" onto its own caller stream without mixing with expected_krobus_line!
        for stream_id, stream_texts in sprite_streams.items():
            assert not (
                "Krobus" in stream_texts and expected_krobus_line in stream_texts
            ), f"Stream {stream_id} mixed Krobus nameplate and dialogue body: {stream_texts}"

        assert script.exports_sync.dispose() is True
        script.unload()
        script = None
        session.detach()
        session = None
        time.sleep(0.20)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.wait(timeout=10.0) == 0
    finally:
        if script is not None:
            try:
                script.unload()
            except Exception:
                pass
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3.0)
