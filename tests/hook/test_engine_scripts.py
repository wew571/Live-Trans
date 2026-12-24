from __future__ import annotations

import ctypes
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import frida

from core.hook.text_cleaner import clean_hook_event

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
WIN32_GDI_JS = SCRIPTS_DIR / "win32_gdi.js"
RENPY_JS = SCRIPTS_DIR / "renpy.js"
ARTEMIS_JS = SCRIPTS_DIR / "artemis.js"
RGSS_JS = SCRIPTS_DIR / "rgss.js"
KIRIKIRI_JS = SCRIPTS_DIR / "kirikiri.js"

ENGINE_SCRIPT_PATHS = (RENPY_JS, ARTEMIS_JS, RGSS_JS, KIRIKIRI_JS)


def _strip_js_comments(source: str) -> str:
    pattern = re.compile(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\r\n]*)"""
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", source)


def _wait_for_count(
    events: list[dict[str, Any]],
    lock: threading.Lock,
    expected: int,
    timeout: float = 4.0,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with lock:
            if len(events) >= expected:
                return True
        time.sleep(0.015)
    with lock:
        return len(events) >= expected


def _align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _build_pe64_test_dll(dll_path: Path, exports: dict[str, bytes]) -> Path:
    """Build a minimal valid PE32+ (x64) DLL with Frida-hookable exported functions."""
    assert struct.calcsize("P") == 8, "PE32+ test DLL builder requires 64-bit Python on Windows"
    sorted_items = sorted(exports.items(), key=lambda kv: kv[0].encode("ascii"))

    # .text layout (RVA 0x1000): DllMain at +0x00, exports spaced by 64 bytes starting at +0x40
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

    # .rdata layout: IMAGE_EXPORT_DIRECTORY + EAT + ENT + EOT + DLL name + export symbol names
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
        0,  # Characteristics
        0,  # TimeDateStamp
        0,  # MajorVersion
        0,  # MinorVersion
        dll_name_rva,  # Name
        1,  # Base
        num_exports,  # NumberOfFunctions
        num_exports,  # NumberOfNames
        rdata_rva + eat_off,  # AddressOfFunctions
        rdata_rva + ent_off,  # AddressOfNames
        rdata_rva + eot_off,  # AddressOfNameOrdinals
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

    # .reloc layout: single no-op relocation block so ASLR / Mandatory ASLR always succeeds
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
        0x8664,  # IMAGE_FILE_MACHINE_AMD64
        3,  # NumberOfSections
        0,
        0,
        0,
        240,  # SizeOfOptionalHeader
        0x2022,  # EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL
    )

    opt_fixed = struct.pack(
        "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
        0x020B,  # PE32+
        14,
        0,
        text_raw_size,
        rdata_raw_size + reloc_raw_size,
        0,
        0x1000,  # AddressOfEntryPoint (DllMain)
        0x1000,  # BaseOfCode
        0x180000000,  # ImageBase
        0x1000,  # SectionAlignment
        0x200,  # FileAlignment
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
        2,  # IMAGE_SUBSYSTEM_WINDOWS_GUI
        0x0160,  # HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT
        0x100000,
        0x1000,
        0x100000,
        0x1000,
        0,
        16,  # NumberOfRvaAndSizes
    )

    dirs = [(0, 0)] * 16
    dirs[0] = (rdata_rva, rdata_vsize)  # EXPORT
    dirs[5] = (reloc_rva, reloc_vsize)  # BASERELOC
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


def test_all_engine_scripts_use_only_frida17_compatible_apis() -> None:
    for js_path in ENGINE_SCRIPT_PATHS:
        assert js_path.is_file(), f"Missing engine adapter script: {js_path}"

    all_js_paths = sorted(SCRIPTS_DIR.glob("*.js"))
    assert len(all_js_paths) >= len(ENGINE_SCRIPT_PATHS)

    forbidden_patterns = [
        ("Module.findExportByName(non-null, ...)", re.compile(r"\bModule\.findExportByName\s*\(\s*(?!null\b)")),
        ("Module.getExportByName(...)", re.compile(r"\bModule\.getExportByName\s*\(")),
        ("Module.findBaseAddress(...)", re.compile(r"\bModule\.findBaseAddress\s*\(")),
        ("Module.getBaseAddress(...)", re.compile(r"\bModule\.getBaseAddress\s*\(")),
        ("Memory.read*(...)", re.compile(r"\bMemory\.read\w*\s*\(")),
        ("Memory.write*(...)", re.compile(r"\bMemory\.write\w*\s*\(")),
    ]

    for js_path in all_js_paths:
        raw = js_path.read_text(encoding="utf-8")
        assert raw.strip(), f"Empty script: {js_path}"
        cleaned = _strip_js_comments(raw)
        for label, regex in forbidden_patterns:
            match = regex.search(cleaned)
            assert match is None, f"Forbidden Frida <17 API {label} found in {js_path.name}: {match.group(0)!r}"


def test_renpy_adapter_extracts_speaker_and_dialogue_from_live_python_vm() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert RENPY_JS.is_file(), f"Missing {RENPY_JS}"
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + RENPY_JS.read_text(encoding="utf-8")

    child_script = """
import sys
import types

renpy_mod = types.ModuleType("renpy")
exports_mod = types.ModuleType("renpy.exports")

class Character:
    def __init__(self, name):
        self.name = name

def say(who, what, *args, **kwargs):
    return (who, what)

orig_say = say
exports_mod.say = say
renpy_mod.exports = exports_mod
sys.modules["renpy"] = renpy_mod
sys.modules["renpy.exports"] = exports_mod

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

c1 = Character("アトリ")
res1 = exports_mod.say(c1, "高性能ですから！")
assert res1 == (c1, "高性能ですから！"), f"Unexpected return 1: {res1!r}"
res2 = exports_mod.say(None, "静かな朝だった。")
assert res2 == (None, "静かな朝だった。"), f"Unexpected return 2: {res2!r}"

sys.stdout.write("SPOKEN\\n")
sys.stdout.flush()
sys.stdin.readline()

assert exports_mod.say is orig_say, f"Expected say to unwrap back to orig_say, got {exports_mod.say!r}"
assert not hasattr(sys, "_mangalens_renpy_cb"), "Expected sys._mangalens_renpy_cb to be cleaned up"
c3 = Character("夏生")
res3 = exports_mod.say(c3, "解除後も安全に動作する。")
assert res3 == (c3, "解除後も安全に動作する。")
sys.stdout.write("RESTORED_OK\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "SPOKEN"
        assert _wait_for_count(events, lock, 2, timeout=3.0)
        time.sleep(0.08)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 2, f"Expected 2 renpy:say events, got {events}"
            ev1, ev2 = events

        assert ev1["stream"] == "renpy:say"
        assert ev1["hook"] == "RenPy"
        assert ev1["turn"] == ev2["turn"] == {"role": "dialogue"}
        assert ev1["label"] == "Ren'Py · Lời thoại (renpy:say)"
        assert ev1["auto_select"] is True
        assert ev1["priority"] == 100
        assert (ev1["speaker"], ev1["text"]) == ("アトリ", "高性能ですから！")

        assert ev2["stream"] == "renpy:say"
        assert ev2["auto_select"] is True
        assert ev2["priority"] == 100
        assert (ev2["speaker"], ev2["text"]) == ("", "静かな朝だった。")

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("VERIFY_UNWRAP\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "RESTORED_OK"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)


def test_renpy_adapter_polls_late_renpy_exports_and_handles_narrator_and_str_speaker() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert RENPY_JS.is_file(), f"Missing {RENPY_JS}"
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + RENPY_JS.read_text(encoding="utf-8")

    child_script = """
import sys
import time
import types

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# Simulate Ren'Py importing renpy.exports AFTER Frida attaches
time.sleep(0.15)
renpy_mod = types.ModuleType("renpy")
exports_mod = types.ModuleType("renpy.exports")

class Character:
    def __init__(self, name):
        self.name = name

def say(who, what, *args, **kwargs):
    return (who, what)

orig_say = say
exports_mod.say = say
renpy_mod.exports = exports_mod
sys.modules["renpy"] = renpy_mod
sys.modules["renpy.exports"] = exports_mod

# Wait for 500ms background poll in renpy.js to wrap say
deadline = time.monotonic() + 2.5
while exports_mod.say is orig_say and time.monotonic() < deadline:
    time.sleep(0.05)
assert exports_mod.say is not orig_say, "renpy.js failed to hook late-imported renpy.exports.say"

narrator = Character(None)
exports_mod.say(narrator, "夜の海が光っていた。")
exports_mod.say("夏生", "「見ろよ、アトリ！」")
exports_mod.say(who=Character("アトリ"), what="「キーワード引数も成功！」")

sys.stdout.write("LATE_SPOKEN\\n")
sys.stdout.flush()
sys.stdin.readline()
assert exports_mod.say is orig_say
sys.stdout.write("DONE_OK\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("START_LATE_IMPORT\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "LATE_SPOKEN"
        assert _wait_for_count(events, lock, 3, timeout=3.0)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 3, f"Expected 3 late renpy:say events, got {events}"
            ev1, ev2, ev3 = events

        assert (ev1["speaker"], ev1["text"]) == ("", "夜の海が光っていた。")
        assert (ev2["speaker"], ev2["text"]) == ("夏生", "「見ろよ、アトリ！」")
        assert (ev3["speaker"], ev3["text"]) == ("アトリ", "「キーワード引数も成功！」")

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DONE_OK"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)


def test_artemis_rgss_and_kirikiri_adapters_capture_mock_native_exports_on_frida17(tmp_path: Path) -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert ARTEMIS_JS.is_file(), f"Missing {ARTEMIS_JS}"
    assert RGSS_JS.is_file(), f"Missing {RGSS_JS}"
    assert KIRIKIRI_JS.is_file(), f"Missing {KIRIKIRI_JS}"

    # x64 stubs with >=24 bytes of relocatable instructions for Frida Interceptor
    ret_rcx = b"\x48\x89\xc8" + (b"\x90" * 24) + b"\xc3"  # mov rax, rcx; nop*24; ret
    ret_rdx = b"\x48\x89\xd0" + (b"\x90" * 24) + b"\xc3"  # mov rax, rdx; nop*24; ret
    ret_zero = b"\x31\xc0" + (b"\x90" * 24) + b"\xc3"  # xor eax, eax; nop*24; ret
    # rgss_call_textout(fn_ptr [rcx], hdc [rdx], wstr_ptr [r8], cch [r9]) -> fn_ptr(hdc, 0, 0, wstr_ptr, cch)
    rgss_call_textout = (
        b"\x48\x83\xec\x38"  # sub rsp, 0x38
        b"\x48\x89\xc8"  # mov rax, rcx
        b"\x48\x89\xd1"  # mov rcx, rdx
        b"\x4c\x89\x4c\x24\x20"  # mov [rsp+0x20], r9
        b"\x4d\x89\xc1"  # mov r9, r8
        b"\x31\xd2"  # xor edx, edx
        b"\x45\x31\xc0"  # xor r8d, r8d
        b"\xff\xd0"  # call rax
        b"\x48\x83\xc4\x38"  # add rsp, 0x38
        b"\xc3"  # ret
    )

    lua_dll = _build_pe64_test_dll(
        tmp_path / "lua54.dll",
        {
            "lua_tolstring": ret_rcx,
            "lua_pushlstring": ret_rdx,
            "lua_pushstring": ret_rdx,
        },
    )
    rgss_dll = _build_pe64_test_dll(
        tmp_path / "RGSS301.dll",
        {
            "RGSSEval": ret_zero,
            "rb_str_new": ret_rcx,
            "rb_str_new_cstr": ret_rcx,
            "rgss_call_textout": rgss_call_textout,
        },
    )
    krkr_dll = _build_pe64_test_dll(
        tmp_path / "krkr_freetype.dll",
        {
            "FT_Load_Char": ret_zero,
        },
    )

    # Sanity-verify ctypes can load our generated PE32+ DLLs locally
    test_handle = ctypes.WinDLL(str(lua_dll))
    ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(test_handle._handle))

    runtime_src = RUNTIME_JS.read_text(encoding="utf-8")
    win32_gdi_src = WIN32_GDI_JS.read_text(encoding="utf-8")
    artemis_bundle = runtime_src + "\n" + ARTEMIS_JS.read_text(encoding="utf-8") + "\n" + win32_gdi_src
    rgss_bundle = runtime_src + "\n" + RGSS_JS.read_text(encoding="utf-8")
    kirikiri_bundle = runtime_src + "\n" + KIRIKIRI_JS.read_text(encoding="utf-8") + "\n" + win32_gdi_src

    child_script = f"""
import ctypes
from ctypes import wintypes
import sys
import time

lua = ctypes.CDLL({str(lua_dll)!r})
rgss = ctypes.CDLL({str(rgss_dll)!r})
krkr = ctypes.CDLL({str(krkr_dll)!r})
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

lua.lua_tolstring.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
lua.lua_tolstring.restype = ctypes.c_void_p
lua.lua_pushlstring.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
lua.lua_pushlstring.restype = ctypes.c_void_p
lua.lua_pushstring.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lua.lua_pushstring.restype = ctypes.c_void_p

rgss.rb_str_new_cstr.argtypes = [ctypes.c_char_p]
rgss.rb_str_new_cstr.restype = ctypes.c_void_p
rgss.rb_str_new.argtypes = [ctypes.c_char_p, ctypes.c_long]
rgss.rb_str_new.restype = ctypes.c_void_p
rgss.RGSSEval.argtypes = [ctypes.c_char_p]
rgss.RGSSEval.restype = ctypes.c_int
rgss.rgss_call_textout.argtypes = [ctypes.c_void_p, wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int]
rgss.rgss_call_textout.restype = wintypes.BOOL

krkr.FT_Load_Char.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32]
krkr.FT_Load_Char.restype = ctypes.c_int

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.TextOutW.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int]
gdi32.TextOutW.restype = wintypes.BOOL

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GetProcAddress.argtypes = [wintypes.HMODULE, wintypes.LPCSTR]
kernel32.GetProcAddress.restype = ctypes.c_void_p

h_gdi = kernel32.GetModuleHandleW("gdi32full.dll") or kernel32.GetModuleHandleW("gdi32.dll")
textout_addr = kernel32.GetProcAddress(h_gdi, b"TextOutW")
assert textout_addr
hdc = gdi32.CreateCompatibleDC(0)
assert hdc

sys.stdout.write("READY\\n")
sys.stdout.flush()

# Phase 1: Artemis
cmd = sys.stdin.readline().strip()
assert cmd == "RUN_ARTEMIS"
for noisy in (b"script/01_01.ast", b"bg_sky.png", b"bgm_01.ogg", b"root.pfs", b"ident_key_01"):
    lua.lua_pushstring(None, noisy)

utf8_line = "「アルテミス成功！」".encode("utf-8")
sz = ctypes.c_size_t(len(utf8_line))
lua.lua_tolstring(utf8_line, -1, ctypes.byref(sz))
time.sleep(0.06)

sjis_line = "「ダメですよ、シフトJIS台詞！」".encode("cp932")
lua.lua_pushlstring(None, sjis_line, len(sjis_line))
sys.stdout.write("ARTEMIS_DONE\\n")
sys.stdout.flush()

# Phase 2: RGSS
cmd = sys.stdin.readline().strip()
assert cmd == "RUN_RGSS"
# Direct non-RGSS TextOutW call must be ignored by rgss.js
gdi32.TextOutW(hdc, 0, 0, "「非RGSS呼び出し」", 10)
# TextOutW called from inside RGSS301.dll address range must be captured
rgss_line = "「RGSS描画成功！」"
rgss.rgss_call_textout(textout_addr, hdc, rgss_line, len(rgss_line))
time.sleep(0.09)
# Ruby string export: filter asset path, capture dialogue, and deduplicate immediate GDI draw of same text
rgss.rb_str_new_cstr(b"Graphics/Pictures/standing_01.png")
ruby_str = "「ルビー文字列成功！」"
ruby_line = ruby_str.encode("utf-8")
rgss.rb_str_new(ruby_line, len(ruby_line))
rgss.rgss_call_textout(textout_addr, hdc, ruby_str, len(ruby_str))
time.sleep(0.09)
# 60 FPS (~18ms/char) per-character typewriter draw from inside RGSS301.dll
for ch in ("勇", "者", "よ", "！"):
    rgss.rgss_call_textout(textout_addr, hdc, ch, 1)
    time.sleep(0.018)
sys.stdout.write("RGSS_DONE\\n")
sys.stdout.flush()

# Phase 3: Kirikiri
cmd = sys.stdin.readline().strip()
assert cmd == "RUN_KIRIKIRI"
krkr.FT_Load_Char(None, 0x0A, 0)  # control char < 0x20 must be ignored
for ch in "「いいえ、吉里吉里！」":
    krkr.FT_Load_Char(None, ord(ch), 0)
sys.stdout.write("KIRIKIRI_DONE\\n")
sys.stdout.flush()

# Phase 4: Verify process health after all 3 scripts disposed & unloaded
cmd = sys.stdin.readline().strip()
assert cmd == "VERIFY_AFTER_DISPOSE"
lua.lua_pushstring(None, "「解除後」".encode("utf-8"))
rgss.rgss_call_textout(textout_addr, hdc, "「解除後」", 5)
krkr.FT_Load_Char(None, ord("あ"), 0)
gdi32.DeleteDC(hdc)
sys.stdout.write("ALL_ALIVE_OK\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    active_script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

        session = frida.attach(child.pid)

        def run_phase(bundle: str, trigger_cmd: str, done_token: str, expected_count: int) -> list[dict[str, Any]]:
            nonlocal active_script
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

            active_script = session.create_script(bundle)
            active_script.on("message", on_message)
            active_script.load()

            assert child.stdin is not None and child.stdout is not None
            child.stdin.write(trigger_cmd + "\n")
            child.stdin.flush()

            assert child.stdout.readline().strip() == done_token
            assert _wait_for_count(events, lock, expected_count, timeout=3.0), (
                f"Phase {trigger_cmd} timed out waiting for {expected_count} events; got {events}, errors={errors}"
            )
            time.sleep(0.24)

            with lock:
                assert errors == [], f"Frida script errors in {trigger_cmd}: {errors}"
                captured = list(events)

            active_script.exports_sync.dispose()
            active_script.unload()
            active_script = None
            return captured

        # 1. Verify Artemis
        artemis_events = run_phase(artemis_bundle, "RUN_ARTEMIS", "ARTEMIS_DONE", 2)
        assert len(artemis_events) == 2, f"Expected 2 Artemis events (noise filtered), got {artemis_events}"
        assert artemis_events[0]["stream"] == "artemis:ast_text"
        assert artemis_events[0]["hook"] == "Artemis"
        assert artemis_events[0]["label"] == "Artemis · Kịch bản Lua (artemis:ast_text)"
        assert artemis_events[0]["auto_select"] is True
        assert artemis_events[0]["priority"] == 100
        assert artemis_events[0]["text"] == "「アルテミス成功！」"

        assert artemis_events[1]["stream"] == "artemis:ast_text"
        assert artemis_events[1]["encoding"] == "auto"
        cleaned_sjis = clean_hook_event(artemis_events[1], engine_id="artemis")
        assert cleaned_sjis is not None
        assert cleaned_sjis.text == "「ダメですよ、シフトJIS台詞！」"

        # 2. Verify RGSS
        rgss_events = run_phase(rgss_bundle, "RUN_RGSS", "RGSS_DONE", 3)
        assert len(rgss_events) == 3, (
            f"Expected 3 RGSS events (full-line GDI, deduped Ruby+GDI, coalesced typewriter), got {rgss_events}"
        )
        for ev in rgss_events:
            assert ev["stream"] == "rgss:draw_text"
            assert ev["hook"] == "RGSS"
            assert ev["label"] == "RPG Maker · RGSS (rgss:draw_text)"
            assert ev["auto_select"] is True
            assert ev["priority"] == 95
        assert [ev["text"] for ev in rgss_events] == [
            "「RGSS描画成功！」",
            "「ルビー文字列成功！」",
            "勇者よ！",
        ]

        # 3. Verify Kirikiri
        krkr_events = run_phase(kirikiri_bundle, "RUN_KIRIKIRI", "KIRIKIRI_DONE", 1)
        assert len(krkr_events) == 1, f"Expected 1 coalesced Kirikiri event, got {krkr_events}"
        assert krkr_events[0]["stream"] == "krkr:tjs_text"
        assert krkr_events[0]["hook"] == "Kirikiri"
        assert krkr_events[0]["label"] == "Kirikiri · FreeType (krkr:tjs_text)"
        assert krkr_events[0]["auto_select"] is True
        assert krkr_events[0]["priority"] == 100
        assert krkr_events[0]["text"] == "「いいえ、吉里吉里！」"

        session.detach()
        session = None

        child.stdin.write("VERIFY_AFTER_DISPOSE\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "ALL_ALIVE_OK"
        assert child.wait(timeout=3.0) == 0
    finally:
        if active_script is not None:
            try:
                active_script.unload()
            except Exception:
                pass
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3.0)


def test_kirikiri_and_win32_gdi_bundle_claims_main_exe_calls_without_duplicates_and_avoids_ui_autolock() -> None:
    assert RUNTIME_JS.is_file()
    assert KIRIKIRI_JS.is_file()
    assert WIN32_GDI_JS.is_file()

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + KIRIKIRI_JS.read_text(encoding="utf-8")
        + "\n"
        + WIN32_GDI_JS.read_text(encoding="utf-8")
    )

    child_script = """
import ctypes
from ctypes import wintypes
import struct
import sys
import time

class FIXED(ctypes.Structure):
    _fields_ = [("fract", wintypes.WORD), ("value", ctypes.c_short)]

class MAT2(ctypes.Structure):
    _fields_ = [("eM11", FIXED), ("eM12", FIXED), ("eM21", FIXED), ("eM22", FIXED)]

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

class GLYPHMETRICS(ctypes.Structure):
    _fields_ = [
        ("gmBlackBoxX", wintypes.UINT),
        ("gmBlackBoxY", wintypes.UINT),
        ("gmptGlyphOrigin", POINT),
        ("gmCellIncX", ctypes.c_short),
        ("gmCellIncY", ctypes.c_short),
    ]

kernel32 = ctypes.windll.kernel32
gdi32 = ctypes.windll.gdi32

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetProcAddress.argtypes = [ctypes.c_void_p, wintypes.LPCSTR]
kernel32.GetProcAddress.restype = ctypes.c_void_p
kernel32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
kernel32.VirtualProtect.restype = wintypes.BOOL
kernel32.GetCurrentProcess.argtypes = []
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.FlushInstructionCache.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_size_t]
kernel32.FlushInstructionCache.restype = wintypes.BOOL

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.TextOutW.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int]
gdi32.TextOutW.restype = wintypes.BOOL

main_base = kernel32.GetModuleHandleW(None)
assert main_base

# Locate zero-padded page tail inside mainExe (modules[0]) so returnAddress lies within mainExe.
hdr = ctypes.string_at(main_base, 0x1000)
pe_off, = struct.unpack_from("<I", hdr, 0x3C)
_, nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", hdr, pe_off + 4)
sec_off = pe_off + 24 + opt_sz
cave_addr = 0
for idx in range(nsec):
    name, vsize, va, _rsize, _rptr, _, _, _, _, _chars = struct.unpack_from("<8sIIIIIIHHI", hdr, sec_off + idx * 40)
    used_end = (vsize + 15) & ~15
    page_end = ((vsize + 0xFFF) & ~0xFFF) or 0x1000
    if page_end - used_end >= 0xC0:
        cave_addr = main_base + va + used_end
        break
assert cave_addr, "No 192-byte page tail found in mainExe sections"

# Stub for TextOutW: stub(fn_ptr [rcx], hdc [rdx], wstr [r8], cch [r9]) -> fn_ptr(hdc, 0, 0, wstr, cch)
textout_stub = (
    b"\\x48\\x83\\xec\\x38"
    b"\\x48\\x89\\xc8"
    b"\\x48\\x89\\xd1"
    b"\\x4c\\x89\\x4c\\x24\\x20"
    b"\\x4d\\x89\\xc1"
    b"\\x31\\xd2"
    b"\\x45\\x31\\xc0"
    b"\\xff\\xd0"
    b"\\x48\\x83\\xc4\\x38"
    b"\\xc3"
)

# Stub for GetGlyphOutlineW: stub(fn_ptr [rcx], hdc [rdx], uChar [r8d], lpgm [r9], pvBuffer [rsp+0x28], lpmat2 [rsp+0x30])
# -> fn_ptr(hdc, uChar, 6 [GGO_GRAY8_BITMAP], lpgm, 256, pvBuffer, lpmat2)
ggo_stub = (
    b"\\x4c\\x8b\\x54\\x24\\x28"
    b"\\x4c\\x8b\\x5c\\x24\\x30"
    b"\\x48\\x83\\xec\\x48"
    b"\\x48\\x89\\xc8"
    b"\\x48\\x89\\xd1"
    b"\\x44\\x89\\xc2"
    b"\\x41\\xb8\\x06\\x00\\x00\\x00"
    b"\\x48\\xc7\\x44\\x24\\x20\\x00\\x01\\x00\\x00"
    b"\\x4c\\x89\\x54\\x24\\x28"
    b"\\x4c\\x89\\x5c\\x24\\x30"
    b"\\xff\\xd0"
    b"\\x48\\x83\\xc4\\x48"
    b"\\xc3"
)

old_prot = wintypes.DWORD(0)
assert kernel32.VirtualProtect(cave_addr, 0xC0, 0x40, ctypes.byref(old_prot))
ctypes.memmove(cave_addr + 0x00, textout_stub, len(textout_stub))
ctypes.memmove(cave_addr + 0x40, textout_stub, len(textout_stub))
ctypes.memmove(cave_addr + 0x80, ggo_stub, len(ggo_stub))
dummy_prot = wintypes.DWORD(0)
assert kernel32.VirtualProtect(cave_addr, 0xC0, 0x20, ctypes.byref(dummy_prot))
kernel32.FlushInstructionCache(kernel32.GetCurrentProcess(), cave_addr, 0xC0)

TEXTOUT_FN = ctypes.CFUNCTYPE(wintypes.BOOL, ctypes.c_void_p, wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int)
GGO_FN = ctypes.CFUNCTYPE(
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.HDC,
    wintypes.UINT,
    ctypes.POINTER(GLYPHMETRICS),
    ctypes.c_void_p,
    ctypes.POINTER(MAT2),
)
main_ui_textout = TEXTOUT_FN(cave_addr + 0x00)
main_dlg_textout = TEXTOUT_FN(cave_addr + 0x40)
main_glyph_ggo = GGO_FN(cave_addr + 0x80)

h_gdi = kernel32.GetModuleHandleW("gdi32full.dll") or kernel32.GetModuleHandleW("gdi32.dll")
textout_addr = kernel32.GetProcAddress(h_gdi, b"TextOutW")
ggo_addr = kernel32.GetProcAddress(h_gdi, b"GetGlyphOutlineW")
assert textout_addr and ggo_addr

hdc = gdi32.CreateCompatibleDC(0)
assert hdc
gm = GLYPHMETRICS()
mat = MAT2(FIXED(0, 1), FIXED(0, 0), FIXED(0, 0), FIXED(0, 1))
glyph_buf = ctypes.create_string_buffer(256)

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

# 1. Title-screen UI RVA inside mainExe
ui_label = "START"
main_ui_textout(textout_addr, hdc, ui_label, len(ui_label))

# 2. Dialogue TextOutW RVA inside mainExe redrawn across 12 60FPS frames
dlg_line = "「吉里吉里の台詞です！」"
for _ in range(12):
    main_dlg_textout(textout_addr, hdc, dlg_line, len(dlg_line))
    time.sleep(0.016)

# 3. GetGlyphOutlineW RVA inside mainExe redrawing "いいえ" (repeated 'い') for >650ms (>550ms window)
t0 = time.monotonic()
while time.monotonic() - t0 < 0.68:
    for ch in "いいえ":
        main_glyph_ggo(ggo_addr, hdc, ord(ch), ctypes.byref(gm), ctypes.cast(glyph_buf, ctypes.c_void_p), ctypes.byref(mat))
    time.sleep(0.016)

# 4. Non-mainExe call (via _ctypes.pyd) must NOT be claimed by kirikiri.js and still emit gdi:TextOutW
ext_line = "「外部DLL描画」"
gdi32.TextOutW(hdc, 0, 0, ext_line, len(ext_line))

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
gdi32.DeleteDC(hdc)
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 4, timeout=3.0), f"Expected 4 events, got {events}, errors={errors}"
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        # Claimed mainExe calls must emit ONLY krkr:glyph|* (zero duplicate gdi:* emissions)
        krkr_events = [ev for ev in captured if ev["stream"].startswith("krkr:glyph|")]
        gdi_events = [ev for ev in captured if ev["stream"].startswith("gdi:")]

        assert len(krkr_events) == 3, f"Expected 3 distinct krkr:glyph|* events, got {captured}"
        assert len(gdi_events) == 1, f"Expected only the 1 non-mainExe gdi:* event, got {captured}"
        assert gdi_events[0]["text"] == "「外部DLL描画」"

        by_text = {ev["text"]: ev for ev in krkr_events}
        assert set(by_text.keys()) == {"START", "「吉里吉里の台詞です！」", "いいえ"}
        assert len({ev["stream"] for ev in krkr_events}) == 3

        for ev in krkr_events:
            assert ev["auto_select"] is False, f"krkr:glyph fallback must not auto-select: {ev}"
            assert ev["priority"] == 0, f"krkr:glyph fallback must leave priority=0 for Python scoring: {ev}"

        cleaned_ui = clean_hook_event(by_text["START"], engine_id="kirikiri")
        cleaned_dlg = clean_hook_event(by_text["「吉里吉里の台詞です！」"], engine_id="kirikiri")
        assert cleaned_ui is not None and cleaned_dlg is not None
        assert cleaned_ui.auto_select is False and cleaned_dlg.auto_select is False
        assert cleaned_ui.priority == 5
        assert cleaned_dlg.priority > 50

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)



def test_kirikiri_getglyphoutline_3stage_pipeline_and_typewriter_dedup_without_tripling() -> None:
    assert RUNTIME_JS.is_file()
    assert KIRIKIRI_JS.is_file()
    assert WIN32_GDI_JS.is_file()

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + KIRIKIRI_JS.read_text(encoding="utf-8")
        + "\n"
        + WIN32_GDI_JS.read_text(encoding="utf-8")
    )

    child_script = """
import ctypes
from ctypes import wintypes
import struct
import sys
import time

class FIXED(ctypes.Structure):
    _fields_ = [("fract", wintypes.WORD), ("value", ctypes.c_short)]

class MAT2(ctypes.Structure):
    _fields_ = [("eM11", FIXED), ("eM12", FIXED), ("eM21", FIXED), ("eM22", FIXED)]

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

class GLYPHMETRICS(ctypes.Structure):
    _fields_ = [
        ("gmBlackBoxX", wintypes.UINT),
        ("gmBlackBoxY", wintypes.UINT),
        ("gmptGlyphOrigin", POINT),
        ("gmCellIncX", ctypes.c_short),
        ("gmCellIncY", ctypes.c_short),
    ]

kernel32 = ctypes.windll.kernel32
gdi32 = ctypes.windll.gdi32

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetProcAddress.argtypes = [ctypes.c_void_p, wintypes.LPCSTR]
kernel32.GetProcAddress.restype = ctypes.c_void_p
kernel32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
kernel32.VirtualProtect.restype = wintypes.BOOL
kernel32.GetCurrentProcess.argtypes = []
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.FlushInstructionCache.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_size_t]
kernel32.FlushInstructionCache.restype = wintypes.BOOL

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL

main_base = kernel32.GetModuleHandleW(None)
assert main_base

hdr = ctypes.string_at(main_base, 0x1000)
pe_off, = struct.unpack_from("<I", hdr, 0x3C)
_, nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", hdr, pe_off + 4)
sec_off = pe_off + 24 + opt_sz
cave_addr = 0
for idx in range(nsec):
    name, vsize, va, _rsize, _rptr, _, _, _, _, _chars = struct.unpack_from("<8sIIIIIIHHI", hdr, sec_off + idx * 40)
    used_end = (vsize + 15) & ~15
    page_end = ((vsize + 0xFFF) & ~0xFFF) or 0x1000
    if page_end - used_end >= 0x80:
        cave_addr = main_base + va + used_end
        break
assert cave_addr, "No 128-byte page tail found in mainExe sections"

# Full 7-arg GetGlyphOutlineW caller stub inside mainExe:
# stub(fn_ptr [rcx], hdc [rdx], uChar [r8d], fuFormat [r9d], lpgm [rsp+0x28], cjBuffer [rsp+0x30], pvBuffer [rsp+0x38], lpmat2 [rsp+0x40])
# -> fn_ptr(hdc [rcx], uChar [edx], fuFormat [r8d], lpgm [r9], cjBuffer [rsp+0x20], pvBuffer [rsp+0x28], lpmat2 [rsp+0x30])
ggo_full_stub = (
    b"\\x4c\\x8b\\x54\\x24\\x28"  # mov r10, [rsp+0x28] (lpgm)
    b"\\x4c\\x8b\\x5c\\x24\\x30"  # mov r11, [rsp+0x30] (cjBuffer)
    b"\\x48\\x83\\xec\\x38"        # sub rsp, 0x38 (16-byte aligned)
    b"\\x48\\x89\\xc8"              # mov rax, rcx (fn_ptr)
    b"\\x48\\x89\\xd1"              # mov rcx, rdx (hdc)
    b"\\x44\\x89\\xc2"              # mov edx, r8d (uChar)
    b"\\x45\\x89\\xc8"              # mov r8d, r9d (fuFormat)
    b"\\x4d\\x89\\xd1"              # mov r9, r10 (lpgm)
    b"\\x4c\\x89\\x5c\\x24\\x20"  # mov [rsp+0x20], r11 (cjBuffer)
    b"\\x4c\\x8b\\x54\\x24\\x70"  # mov r10, [rsp+0x70] (pvBuffer = orig rsp+0x38)
    b"\\x4c\\x89\\x54\\x24\\x28"  # mov [rsp+0x28], r10
    b"\\x4c\\x8b\\x54\\x24\\x78"  # mov r10, [rsp+0x78] (lpmat2 = orig rsp+0x40)
    b"\\x4c\\x89\\x54\\x24\\x30"  # mov [rsp+0x30], r10
    b"\\xff\\xd0"                    # call rax
    b"\\x48\\x83\\xc4\\x38"        # add rsp, 0x38
    b"\\xc3"                          # ret
)

old_prot = wintypes.DWORD(0)
assert kernel32.VirtualProtect(cave_addr, 0x80, 0x40, ctypes.byref(old_prot))
ctypes.memmove(cave_addr, ggo_full_stub, len(ggo_full_stub))
dummy_prot = wintypes.DWORD(0)
assert kernel32.VirtualProtect(cave_addr, 0x80, 0x20, ctypes.byref(dummy_prot))
kernel32.FlushInstructionCache(kernel32.GetCurrentProcess(), cave_addr, 0x80)

GGO_FULL_FN = ctypes.CFUNCTYPE(
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.HDC,
    wintypes.UINT,
    wintypes.UINT,
    ctypes.POINTER(GLYPHMETRICS),
    wintypes.DWORD,
    ctypes.c_void_p,
    ctypes.POINTER(MAT2),
)
main_ggo_full = GGO_FULL_FN(cave_addr)

h_gdi = kernel32.GetModuleHandleW("gdi32full.dll") or kernel32.GetModuleHandleW("gdi32.dll")
ggo_addr = kernel32.GetProcAddress(h_gdi, b"GetGlyphOutlineW")
assert ggo_addr

hdc = gdi32.CreateCompatibleDC(0)
assert hdc
gm = GLYPHMETRICS()
mat = MAT2(FIXED(0, 1), FIXED(0, 0), FIXED(0, 0), FIXED(0, 1))
glyph_buf = ctypes.create_string_buffer(256)
glyph_buf = ctypes.create_string_buffer(256)

def render_krkr_char(ch: str, *, cached_metrics: bool = False) -> None:
    code = ord(ch)
    if not cached_metrics:
        main_ggo_full(ggo_addr, hdc, code, 0, ctypes.byref(gm), 0, None, ctypes.byref(mat))
    main_ggo_full(ggo_addr, hdc, code, 6, ctypes.byref(gm), 0, None, ctypes.byref(mat))
    main_ggo_full(ggo_addr, hdc, code, 6, ctypes.byref(gm), 256, ctypes.cast(glyph_buf, ctypes.c_void_p), ctypes.byref(mat))

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

# 1. Exact ATRI repro: 13 chars do 3 calls (metrics + size probe + fetch), final '。' does 2 calls (cached metrics)
atri_line = "最初はその予定だったらしい。"
for ch in atri_line:
    render_krkr_char(ch, cached_metrics=(ch == "。"))

time.sleep(0.24)

# 2. Kirikiri persistent-bitmap typewriter (22ms/char > 8ms frame gap) with repeated chars ('あ', 'た') + "いいえ"
for ch in "あたしはあなた、いいえ。":
    render_krkr_char(ch)
    time.sleep(0.022)

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
gdi32.DeleteDC(hdc)
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 2, timeout=3.0), f"Expected 2 events, got {events}, errors={errors}"
        time.sleep(0.24)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        assert [ev["text"] for ev in captured] == [
            "最初はその予定だったらしい。",
            "あたしはあなた、いいえ。",
        ]

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)



def test_rgss_60fps_two_line_textoutw_redraw_past_dedup_window_emits_only_once(tmp_path: Path) -> None:
    assert RUNTIME_JS.is_file()
    assert RGSS_JS.is_file()

    rgss_call_textout = (
        b"\x48\x83\xec\x38"
        b"\x48\x89\xc8"
        b"\x48\x89\xd1"
        b"\x4c\x89\x4c\x24\x20"
        b"\x4d\x89\xc1"
        b"\x31\xd2"
        b"\x45\x31\xc0"
        b"\xff\xd0"
        b"\x48\x83\xc4\x38"
        b"\xc3"
    )
    ret_zero = b"\x31\xc0" + (b"\x90" * 24) + b"\xc3"
    rgss_dll = _build_pe64_test_dll(
        tmp_path / "RGSS301.dll",
        {
            "RGSSEval": ret_zero,
            "rgss_call_textout": rgss_call_textout,
        },
    )

    rgss_bundle = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + RGSS_JS.read_text(encoding="utf-8")

    child_script = f"""
import ctypes
from ctypes import wintypes
import sys
import time

rgss = ctypes.CDLL({str(rgss_dll)!r})
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

rgss.rgss_call_textout.argtypes = [ctypes.c_void_p, wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int]
rgss.rgss_call_textout.restype = wintypes.BOOL

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GetProcAddress.argtypes = [wintypes.HMODULE, wintypes.LPCSTR]
kernel32.GetProcAddress.restype = ctypes.c_void_p

h_gdi = kernel32.GetModuleHandleW("gdi32full.dll") or kernel32.GetModuleHandleW("gdi32.dll")
textout_addr = kernel32.GetProcAddress(h_gdi, b"TextOutW")
assert textout_addr
hdc = gdi32.CreateCompatibleDC(0)
assert hdc

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

line1 = "「一行目の台詞です。」"
line2 = "「二行目の台詞です。」"
t0 = time.monotonic()
while time.monotonic() - t0 < 0.76:
    rgss.rgss_call_textout(textout_addr, hdc, line1, len(line1))
    rgss.rgss_call_textout(textout_addr, hdc, line2, len(line2))
    time.sleep(0.016)

sys.stdout.write("LOOP_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
gdi32.DeleteDC(hdc)
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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
        script = session.create_script(rgss_bundle)
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "LOOP_DONE"
        assert _wait_for_count(events, lock, 1, timeout=2.0)
        time.sleep(0.22)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 1, (
                f"Expected static 2-line 60FPS redraw over ~760ms (>550ms window) to emit only once, got {events}"
            )
            ev = events[0]

        assert ev["stream"] == "rgss:draw_text"
        assert ev["text"] == "「一行目の台詞です。」「二行目の台詞です。」"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)



def test_rgss_getglyphoutline_3stage_pipeline_does_not_triple_characters(tmp_path: Path) -> None:
    assert RUNTIME_JS.is_file()
    assert RGSS_JS.is_file()

    # Full 7-arg GetGlyphOutlineW caller stub inside RGSS301.dll (<= 64 bytes)
    rgss_call_ggo = (
        b"\x4c\x8b\x54\x24\x28"
        b"\x4c\x8b\x5c\x24\x30"
        b"\x48\x83\xec\x38"
        b"\x48\x89\xc8"
        b"\x48\x89\xd1"
        b"\x44\x89\xc2"
        b"\x45\x89\xc8"
        b"\x4d\x89\xd1"
        b"\x4c\x89\x5c\x24\x20"
        b"\x4c\x8b\x54\x24\x70"
        b"\x4c\x89\x54\x24\x28"
        b"\x4c\x8b\x54\x24\x78"
        b"\x4c\x89\x54\x24\x30"
        b"\xff\xd0"
        b"\x48\x83\xc4\x38"
        b"\xc3"
    )
    ret_zero = b"\x31\xc0" + (b"\x90" * 24) + b"\xc3"
    rgss_dll = _build_pe64_test_dll(
        tmp_path / "RGSS301.dll",
        {
            "RGSSEval": ret_zero,
            "rgss_call_ggo": rgss_call_ggo,
        },
    )

    rgss_bundle = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + RGSS_JS.read_text(encoding="utf-8")

    child_script = f"""
import ctypes
from ctypes import wintypes
import sys
import time

class FIXED(ctypes.Structure):
    _fields_ = [("fract", wintypes.WORD), ("value", ctypes.c_short)]

class MAT2(ctypes.Structure):
    _fields_ = [("eM11", FIXED), ("eM12", FIXED), ("eM21", FIXED), ("eM22", FIXED)]

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

class GLYPHMETRICS(ctypes.Structure):
    _fields_ = [
        ("gmBlackBoxX", wintypes.UINT),
        ("gmBlackBoxY", wintypes.UINT),
        ("gmptGlyphOrigin", POINT),
        ("gmCellIncX", ctypes.c_short),
        ("gmCellIncY", ctypes.c_short),
    ]

rgss = ctypes.CDLL({str(rgss_dll)!r})
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

rgss.rgss_call_ggo.argtypes = [
    ctypes.c_void_p,
    wintypes.HDC,
    wintypes.UINT,
    wintypes.UINT,
    ctypes.POINTER(GLYPHMETRICS),
    wintypes.DWORD,
    ctypes.c_void_p,
    ctypes.POINTER(MAT2),
]
rgss.rgss_call_ggo.restype = wintypes.DWORD

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GetProcAddress.argtypes = [wintypes.HMODULE, wintypes.LPCSTR]
kernel32.GetProcAddress.restype = ctypes.c_void_p

h_gdi = kernel32.GetModuleHandleW("gdi32full.dll") or kernel32.GetModuleHandleW("gdi32.dll")
ggo_addr = kernel32.GetProcAddress(h_gdi, b"GetGlyphOutlineW")
assert ggo_addr
hdc = gdi32.CreateCompatibleDC(0)
assert hdc
gm = GLYPHMETRICS()
mat = MAT2(FIXED(0, 1), FIXED(0, 0), FIXED(0, 0), FIXED(0, 1))
glyph_buf = ctypes.create_string_buffer(256)
glyph_buf = ctypes.create_string_buffer(256)

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

for ch in "いいえ、勇者よ！":
    code = ord(ch)
    rgss.rgss_call_ggo(ggo_addr, hdc, code, 0, ctypes.byref(gm), 0, None, ctypes.byref(mat))
    rgss.rgss_call_ggo(ggo_addr, hdc, code, 6, ctypes.byref(gm), 0, None, ctypes.byref(mat))
    rgss.rgss_call_ggo(ggo_addr, hdc, code, 6, ctypes.byref(gm), 256, ctypes.cast(glyph_buf, ctypes.c_void_p), ctypes.byref(mat))

sys.stdout.write("LOOP_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
gdi32.DeleteDC(hdc)
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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
        script = session.create_script(rgss_bundle)
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "LOOP_DONE"
        assert _wait_for_count(events, lock, 1, timeout=2.0)
        time.sleep(0.24)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 1, f"Expected 1 clean RGSS glyph event, got {events}"
            ev = events[0]

        assert ev["stream"] == "rgss:draw_text"
        assert ev["text"] == "いいえ、勇者よ！"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)



def test_kirikiri_tjs_layer_drawtext_captures_full_cached_lines_pairs_speaker_and_suppresses_gdi_cache_misses(
    tmp_path: Path,
) -> None:
    assert RUNTIME_JS.is_file()
    assert KIRIKIRI_JS.is_file()
    assert WIN32_GDI_JS.is_file()

    # Build a PE64 Kirikiri engine test module whose .rdata holds UTF-16LE L"Layer\0" (RVA 0x2200)
    # and L"drawText\0" (RVA 0x2210), and whose .text registers NCM_Layer_drawText (RVA 0x1040)
    # via RIP-relative LEAs at RVA 0x1080.
    ncm_drawtext = b"\x31\xc0" + (b"\x90" * 24) + b"\xc3"
    reg_stub = (
        b"\x48\x8d\x0d" + struct.pack("<i", 0x1040 - 0x1087)
        + b"\x48\x8d\x15" + struct.pack("<i", 0x2210 - 0x108E)
        + b"\x4c\x8d\x0d" + struct.pack("<i", 0x2200 - 0x1095)
        + b"\xc3"
    )
    krkr_dll = _build_pe64_test_dll(
        tmp_path / "krkrz_tjs_test.dll",
        {
            "NCM_Layer_drawText": ncm_drawtext,
            "register_ncm": reg_stub,
        },
    )
    # Inject UTF-16LE L"Layer\0" at RVA 0x2200 and L"drawText\0" at RVA 0x2210 inside .rdata
    # (headers=0x200, .text raw=0x200 -> .rdata file offset starts at 0x400; ensure .rdata spans >= 0x240)
    raw_pe = bytearray(krkr_dll.read_bytes())
    # Expand .rdata VirtualSize (at header section #2) and raw bytes if needed so RVA 0x2200..0x2230 is mapped r--
    pe_off, = struct.unpack_from("<I", raw_pe, 0x3C)
    _, _nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", raw_pe, pe_off + 4)
    sec_rdata_off = pe_off + 24 + opt_sz + 40  # section index 1 = .rdata
    sec_reloc_off = sec_rdata_off + 40
    rdata_vsize, rdata_rva, rdata_rsize, rdata_fptr = struct.unpack_from("<IIII", raw_pe, sec_rdata_off + 8)
    assert rdata_rva == 0x2000 and rdata_rsize == 0x200
    # Grow .rdata raw size from 0x200 -> 0x400 and shift .reloc file pointer by +0x200
    extra_rdata = bytearray(0x200)
    layer_w = "Layer\x00".encode("utf-16-le")
    drawtext_w = "drawText\x00".encode("utf-16-le")
    extra_rdata[0x00 : len(layer_w)] = layer_w
    extra_rdata[0x10 : 0x10 + len(drawtext_w)] = drawtext_w
    struct.pack_into("<I", raw_pe, sec_rdata_off + 8, 0x240)  # VirtualSize
    struct.pack_into("<I", raw_pe, sec_rdata_off + 16, 0x400)  # SizeOfRawData
    reloc_fptr, = struct.unpack_from("<I", raw_pe, sec_reloc_off + 20)
    struct.pack_into("<I", raw_pe, sec_reloc_off + 20, reloc_fptr + 0x200)
    # Also add +0x200 to SizeOfInitializedData in OptionalHeader (+8 from OptionalHeader start)
    opt_off = pe_off + 24
    init_data_sz, = struct.unpack_from("<I", raw_pe, opt_off + 8)
    struct.pack_into("<I", raw_pe, opt_off + 8, init_data_sz + 0x200)
    patched_pe = bytes(raw_pe[:reloc_fptr]) + bytes(extra_rdata) + bytes(raw_pe[reloc_fptr:])
    krkr_dll.write_bytes(patched_pe)

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + KIRIKIRI_JS.read_text(encoding="utf-8")
        + "\n"
        + WIN32_GDI_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
from ctypes import wintypes
import struct
import sys
import time

class TJSVariantString(ctypes.Structure):
    _fields_ = [
        ("RefCount", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("LongString", ctypes.c_void_p),
        ("ShortString", ctypes.c_uint16 * 22),
        ("Length", ctypes.c_int32),
        ("HeapFlag", ctypes.c_uint32),
        ("Hint", ctypes.c_uint32),
    ]

class TJSVariant(ctypes.Structure):
    _fields_ = [
        ("p0", ctypes.c_uint64),
        ("p1", ctypes.c_uint64),
        ("vt", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]

class FIXED(ctypes.Structure):
    _fields_ = [("fract", wintypes.WORD), ("value", ctypes.c_short)]

class MAT2(ctypes.Structure):
    _fields_ = [("eM11", FIXED), ("eM12", FIXED), ("eM21", FIXED), ("eM22", FIXED)]

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

class GLYPHMETRICS(ctypes.Structure):
    _fields_ = [
        ("gmBlackBoxX", wintypes.UINT),
        ("gmBlackBoxY", wintypes.UINT),
        ("gmptGlyphOrigin", POINT),
        ("gmCellIncX", ctypes.c_short),
        ("gmCellIncY", ctypes.c_short),
    ]

krkr = ctypes.CDLL({str(krkr_dll)!r})
krkr.NCM_Layer_drawText.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(TJSVariant)), ctypes.c_void_p]
krkr.NCM_Layer_drawText.restype = ctypes.c_int

kernel32 = ctypes.windll.kernel32
gdi32 = ctypes.windll.gdi32
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetProcAddress.argtypes = [ctypes.c_void_p, wintypes.LPCSTR]
kernel32.GetProcAddress.restype = ctypes.c_void_p
kernel32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
kernel32.VirtualProtect.restype = wintypes.BOOL
kernel32.GetCurrentProcess.argtypes = []
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.FlushInstructionCache.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_size_t]
kernel32.FlushInstructionCache.restype = wintypes.BOOL
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL

# Also prepare a mainExe GetGlyphOutlineW caller stub to simulate ATRI's TVPFontCache misses ("ゃど？")
main_base = kernel32.GetModuleHandleW(None)
hdr = ctypes.string_at(main_base, 0x1000)
pe_off, = struct.unpack_from("<I", hdr, 0x3C)
_, nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", hdr, pe_off + 4)
sec_off = pe_off + 24 + opt_sz
cave_addr = 0
for idx in range(nsec):
    _nm, vsize, va, *_ = struct.unpack_from("<8sIIIIIIHHI", hdr, sec_off + idx * 40)
    used_end = (vsize + 15) & ~15
    page_end = ((vsize + 0xFFF) & ~0xFFF) or 0x1000
    if page_end - used_end >= 0x80:
        cave_addr = main_base + va + used_end
        break
assert cave_addr

ggo_stub = (
    b"\\x4c\\x8b\\x54\\x24\\x28"
    b"\\x4c\\x8b\\x5c\\x24\\x30"
    b"\\x48\\x83\\xec\\x48"
    b"\\x48\\x89\\xc8"
    b"\\x48\\x89\\xd1"
    b"\\x44\\x89\\xc2"
    b"\\x41\\xb8\\x06\\x00\\x00\\x00"
    b"\\x48\\xc7\\x44\\x24\\x20\\x00\\x01\\x00\\x00"
    b"\\x4c\\x89\\x54\\x24\\x28"
    b"\\x4c\\x89\\x5c\\x24\\x30"
    b"\\xff\\xd0"
    b"\\x48\\x83\\xc4\\x48"
    b"\\xc3"
)
old_p = wintypes.DWORD(0)
assert kernel32.VirtualProtect(cave_addr, 0x80, 0x40, ctypes.byref(old_p))
ctypes.memmove(cave_addr, ggo_stub, len(ggo_stub))
assert kernel32.VirtualProtect(cave_addr, 0x80, 0x20, ctypes.byref(old_p))
kernel32.FlushInstructionCache(kernel32.GetCurrentProcess(), cave_addr, 0x80)
GGO_FN = ctypes.CFUNCTYPE(wintypes.DWORD, ctypes.c_void_p, wintypes.HDC, wintypes.UINT, ctypes.POINTER(GLYPHMETRICS), ctypes.c_void_p, ctypes.POINTER(MAT2))
main_ggo = GGO_FN(cave_addr)
h_gdi = kernel32.GetModuleHandleW("gdi32full.dll") or kernel32.GetModuleHandleW("gdi32.dll")
ggo_addr = kernel32.GetProcAddress(h_gdi, b"GetGlyphOutlineW")
hdc = gdi32.CreateCompatibleDC(0)
gm = GLYPHMETRICS()
mat = MAT2(FIXED(0, 1), FIXED(0, 0), FIXED(0, 0), FIXED(0, 1))
gbuf = ctypes.create_string_buffer(256)

keepalive = []

def make_int_var(val: int) -> TJSVariant:
    v = TJSVariant()
    v.p0 = val & 0xFFFFFFFFFFFFFFFF
    v.vt = 4  # tvtInteger
    keepalive.append(v)
    return v

def make_str_var(s: str) -> TJSVariant:
    vs = TJSVariantString()
    vs.RefCount = 1
    u16 = [ord(c) for c in s]
    vs.Length = len(u16)
    if len(u16) <= 21:
        vs.LongString = None
        for i, code in enumerate(u16):
            vs.ShortString[i] = code
        vs.ShortString[len(u16)] = 0
    else:
        wbuf = (ctypes.c_uint16 * (len(u16) + 1))(*u16, 0)
        keepalive.append(wbuf)
        vs.LongString = ctypes.cast(wbuf, ctypes.c_void_p).value
    keepalive.append(vs)
    v = TJSVariant()
    v.p0 = ctypes.addressof(vs)
    v.vt = 2  # tvtString
    keepalive.append(v)
    return v

def call_layer_drawtext(layer_id: int, x: int, y: int, text: str, color: int = 0xFFFFFF) -> None:
    vx = make_int_var(x)
    vy = make_int_var(y)
    vt = make_str_var(text)
    vc = make_int_var(color)
    arr = (ctypes.POINTER(TJSVariant) * 4)(
        ctypes.pointer(vx), ctypes.pointer(vy), ctypes.pointer(vt), ctypes.pointer(vc)
    )
    krkr.NCM_Layer_drawText(None, 4, arr, ctypes.c_void_p(layer_id))

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

# Turn 1: Speaker layer (0x1111) draws "キャサリン", while Fore layer (0x2222) and Back layer (0x3333)
# draw shadow + fill for "「アトリちゃんはどれやりたい？」" (including double 'いい' test in Turn 2),
# and GDI GetGlyphOutlineW only fires for cache-miss glyphs 'ゃ', 'ど', '？'.
call_layer_drawtext(0x1111, 40, 10, "キャサリン", 0xFFFFFF)
line1 = "「アトリちゃんはどれやりたい？」"
for idx, ch in enumerate(line1):
    px = 100 + idx * 28
    # Shadow pass + Main fill pass on Fore layer (0x2222)
    call_layer_drawtext(0x2222, px + 2, 42, ch, 0x000000)
    call_layer_drawtext(0x2222, px, 40, ch, 0xFFFFFF)
    # Mirrored draw on Back layer (0x3333)
    call_layer_drawtext(0x3333, px, 40, ch, 0xFFFFFF)
    if ch in ("ゃ", "ど", "？"):
        main_ggo(ggo_addr, hdc, ord(ch), ctypes.byref(gm), ctypes.cast(gbuf, ctypes.c_void_p), ctypes.byref(mat))
    time.sleep(0.008)

time.sleep(0.24)

# Turn 2: Long heap tTJSVariantString (>21 chars) with genuine repeated kana ("いいえ") passed as whole string
long_line = "「いいえ、キャッシュ済みの文字も一文字も欠けずに全部取れます！」"
call_layer_drawtext(0x2222, 100, 40, long_line, 0xFFFFFF)

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
gdi32.DeleteDC(hdc)
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 2, timeout=3.0), f"Expected 2 TJS events, got {events}, errors={errors}"
        time.sleep(0.24)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        # Must emit zero partial krkr:glyph|* ("ゃど？") fragments!
        assert all(ev["stream"] == "krkr:tjs_text" for ev in captured), f"Unexpected GDI fragment events: {captured}"
        assert len(captured) == 2, f"Expected exactly 2 clean dialogue turns, got {captured}"

        ev1, ev2 = captured
        assert ev1["hook"] == "Kirikiri"
        assert ev1["auto_select"] is True
        assert ev1["priority"] == 100
        assert ev1["speaker"] == "キャサリン"
        assert ev1["text"] == "「アトリちゃんはどれやりたい？」"

        assert ev2["stream"] == "krkr:tjs_text"
        assert ev2["speaker"] == ""
        assert ev2["text"] == "「いいえ、キャッシュ済みの文字も一文字も欠けずに全部取れます！」"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)


def _build_pe32_krkr_ia32_test_exe(exe_path: Path, long_line: str) -> Path:
    """Build a minimal 32-bit (ia32 / WoW64) KirikiriZ test EXE reproducing ATRI's exact x86 NCM pattern."""
    img_base = 0x00400000
    text_rva = 0x1000
    rdata_rva = 0x2000
    data_rva = 0x3000

    text_buf = bytearray(0x400)
    ncm_cb = b"\x55\x8b\xec\x31\xc0" + (b"\x90" * 24) + b"\x5d\xc3"
    text_buf[0x100 : 0x100 + len(ncm_cb)] = ncm_cb
    text_buf[0x140 : 0x143] = b"\x31\xc0\xc3"

    # Exact ATRI-MyDearMoments-.exe (ia32) tTJSNC_Layer registration sequence:
    #   c7 47 0c <NCM_drawText_VA>   ; mov dword ptr [edi + 0xc], 0x00401100
    #   6a 00                        ; push 0
    #   6a 01                        ; push 1
    #   68 <VA of L"Layer\0">        ; push 0x00402100
    #   57                           ; push edi
    #   68 <VA of L"drawText\0">     ; push 0x00402120
    #   8b ce                        ; mov ecx, esi
    #   e8 <rel32>                   ; call TJSNativeClassRegisterNCM
    reg_seq = (
        b"\xc7\x47\x0c" + struct.pack("<I", img_base + text_rva + 0x100)
        + b"\x6a\x00"
        + b"\x6a\x01"
        + b"\x68" + struct.pack("<I", img_base + rdata_rva + 0x100)
        + b"\x57"
        + b"\x68" + struct.pack("<I", img_base + rdata_rva + 0x120)
        + b"\x8b\xce"
        + b"\xe8\xbe\xff\xff\xff"
        + b"\xc3"
    )
    text_buf[0x160 : 0x160 + len(reg_seq)] = reg_seq

    iat_sleep_va = img_base + data_rva + 0x010
    iat_exit_va = img_base + data_rva + 0x014
    flag_state_va = img_base + data_rva + 0x000
    flag_done_va = img_base + data_rva + 0x004
    ncm_va = img_base + text_rva + 0x100

    def emit_call_ncm(param_va: int, objthis_val: int) -> bytes:
        return (
            b"\x68" + struct.pack("<I", objthis_val)
            + b"\x68" + struct.pack("<I", param_va)
            + b"\x6a\x04"
            + b"\x6a\x00"
            + b"\xb8" + struct.pack("<I", ncm_va)
            + b"\xff\xd0"
            + b"\x83\xc4\x10"
        )

    entry = bytearray()
    loop1_top = len(entry)
    entry += b"\x83\x3d" + struct.pack("<I", flag_state_va) + b"\x01"
    entry += b"\x74\x0a"
    entry += b"\x6a\x0a"
    entry += b"\xff\x15" + struct.pack("<I", iat_sleep_va)
    jmp1_rel = loop1_top - (len(entry) + 2)
    entry += b"\xeb" + struct.pack("<b", jmp1_rel)

    entry += emit_call_ncm(img_base + data_rva + 0x100, 0x1111)
    entry += emit_call_ncm(img_base + data_rva + 0x110, 0x2222)
    entry += emit_call_ncm(img_base + data_rva + 0x120, 0x2222)
    entry += emit_call_ncm(img_base + data_rva + 0x120, 0x3333)

    entry += b"\x68" + struct.pack("<I", 240)
    entry += b"\xff\x15" + struct.pack("<I", iat_sleep_va)

    entry += emit_call_ncm(img_base + data_rva + 0x130, 0x2222)
    entry += b"\xc7\x05" + struct.pack("<II", flag_done_va, 1)

    loop2_top = len(entry)
    entry += b"\x83\x3d" + struct.pack("<I", flag_state_va) + b"\x02"
    entry += b"\x74\x0a"
    entry += b"\x6a\x0a"
    entry += b"\xff\x15" + struct.pack("<I", iat_sleep_va)
    jmp2_rel = loop2_top - (len(entry) + 2)
    entry += b"\xeb" + struct.pack("<b", jmp2_rel)

    entry += b"\x6a\x00"
    entry += b"\xff\x15" + struct.pack("<I", iat_exit_va)
    assert len(entry) < 0x100
    text_buf[0 : len(entry)] = entry

    rdata_buf = bytearray(0x400)
    struct.pack_into(
        "<IIIII",
        rdata_buf,
        0x000,
        rdata_rva + 0x030,
        0,
        0,
        rdata_rva + 0x040,
        data_rva + 0x010,
    )
    struct.pack_into("<III", rdata_buf, 0x030, rdata_rva + 0x050, rdata_rva + 0x058, 0)
    rdata_buf[0x040 : 0x040 + 13] = b"KERNEL32.dll\x00"
    rdata_buf[0x050 : 0x050 + 8] = b"\x00\x00Sleep\x00"
    rdata_buf[0x058 : 0x058 + 14] = b"\x00\x00ExitProcess\x00"

    layer_w = "Layer\x00".encode("utf-16-le")
    drawtext_w = "drawText\x00".encode("utf-16-le")
    long_w = (long_line + "\x00").encode("utf-16-le")
    rdata_buf[0x100 : 0x100 + len(layer_w)] = layer_w
    rdata_buf[0x120 : 0x120 + len(drawtext_w)] = drawtext_w
    rdata_buf[0x200 : 0x200 + len(long_w)] = long_w

    data_buf = bytearray(0x600)
    struct.pack_into("<III", data_buf, 0x010, rdata_rva + 0x050, rdata_rva + 0x058, 0)

    def pack_vs32(off: int, s: str, long_ptr_va: int = 0) -> int:
        u16 = [ord(c) for c in s]
        short_bytes = bytearray(44)
        if long_ptr_va == 0:
            assert len(u16) <= 21
            for idx, code in enumerate(u16):
                struct.pack_into("<H", short_bytes, idx * 2, code)
        struct.pack_into(
            "<iI44siII",
            data_buf,
            off,
            1,
            long_ptr_va,
            bytes(short_bytes),
            len(u16),
            0,
            0,
        )
        return img_base + data_rva + off

    vs_spk_va = pack_vs32(0x200, "キャサリン")
    vs_line1_va = pack_vs32(0x240, "「アトリちゃんはどれやりたい？」")
    vs_long_va = pack_vs32(0x280, long_line, long_ptr_va=img_base + rdata_rva + 0x200)

    var_cursor = 0x300

    def pack_var_int(val: int) -> int:
        nonlocal var_cursor
        va = img_base + data_rva + var_cursor
        struct.pack_into("<qi", data_buf, var_cursor, val, 4)
        var_cursor += 16
        return va

    def pack_var_str(vs_va: int) -> int:
        nonlocal var_cursor
        va = img_base + data_rva + var_cursor
        struct.pack_into("<IIi", data_buf, var_cursor, vs_va, 0, 2)
        var_cursor += 16
        return va

    vx_100 = pack_var_int(100)
    vy_40 = pack_var_int(40)
    vx_102 = pack_var_int(102)
    vy_42 = pack_var_int(42)
    vc_black = pack_var_int(0x000000)
    vc_white = pack_var_int(0xFFFFFF)
    vt_spk = pack_var_str(vs_spk_va)
    vt_line1 = pack_var_str(vs_line1_va)
    vt_long = pack_var_str(vs_long_va)

    struct.pack_into("<IIII", data_buf, 0x100, vx_100, vy_40, vt_spk, vc_white)
    struct.pack_into("<IIII", data_buf, 0x110, vx_102, vy_42, vt_line1, vc_black)
    struct.pack_into("<IIII", data_buf, 0x120, vx_100, vy_40, vt_line1, vc_white)
    struct.pack_into("<IIII", data_buf, 0x130, vx_100, vy_40, vt_long, vc_white)

    dos_header = bytearray(0x40)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<I", dos_header, 0x3C, 0x40)

    file_header = struct.pack(
        "<HHIIIHH",
        0x014C,
        3,
        0,
        0,
        0,
        224,
        0x0103,
    )

    opt_fixed = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x010B,
        14,
        0,
        len(text_buf),
        len(rdata_buf) + len(data_buf),
        0,
        text_rva,
        text_rva,
        rdata_rva,
        img_base,
        0x1000,
        0x200,
        6,
        0,
        0,
        0,
        6,
        0,
        0,
        0x4000,
        0x200,
        0,
        3,
        0x0100,
        0x100000,
        0x1000,
        0x100000,
        0x1000,
        0,
        16,
    )

    dirs = [(0, 0)] * 16
    dirs[1] = (rdata_rva, 40)
    dirs[12] = (data_rva + 0x10, 12)
    opt_dirs = b"".join(struct.pack("<II", rva, sz) for rva, sz in dirs)
    opt_header = opt_fixed + opt_dirs
    assert len(opt_header) == 224

    def pack_sec(name: bytes, vsize: int, rva: int, rsize: int, fptr: int, chars: int) -> bytes:
        return struct.pack("<8sIIIIIIHHI", name.ljust(8, b"\x00"), vsize, rva, rsize, fptr, 0, 0, 0, 0, chars)

    sections = (
        pack_sec(b".text", len(text_buf), text_rva, len(text_buf), 0x200, 0x60000020)
        + pack_sec(b".rdata", len(rdata_buf), rdata_rva, len(rdata_buf), 0x600, 0x40000040)
        + pack_sec(b".data", len(data_buf), data_rva, len(data_buf), 0xA00, 0xC0000040)
    )
    headers = (bytes(dos_header) + b"PE\x00\x00" + file_header + opt_header + sections).ljust(0x200, b"\x00")
    exe_path.write_bytes(headers + bytes(text_buf) + bytes(rdata_buf) + bytes(data_buf))
    return exe_path


def test_kirikiri_ia32_tjs_layer_drawtext_matches_atri_x86_pattern_and_32bit_variant_layout(
    tmp_path: Path,
) -> None:
    long_line = "「いいえ、32ビットia32環境でも一文字も欠けずに全部取れます！」"
    exe_path = _build_pe32_krkr_ia32_test_exe(tmp_path / "ATRI-ia32-sim.exe", long_line)

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + KIRIKIRI_JS.read_text(encoding="utf-8")
        + "\n"
        + WIN32_GDI_JS.read_text(encoding="utf-8")
    )
    ctrl_src = """
    rpc.exports = {
      arch() { return Process.arch; },
      ptrSize() { return Process.pointerSize; },
      setState(v) { ptr("0x00403000").writeS32(v); return true; },
      getDone() { return ptr("0x00403004").readS32(); }
    };
    """

    child = subprocess.Popen([str(exe_path)])
    session = None
    script = None
    ctrl = None
    try:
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
        ctrl = session.create_script(ctrl_src)
        ctrl.load()
        assert ctrl.exports_sync.arch() == "ia32"
        assert ctrl.exports_sync.ptrSize() == 4

        script = session.create_script(bundle_src)
        script.on("message", on_message)
        script.load()

        ctrl.exports_sync.setState(1)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and ctrl.exports_sync.getDone() == 0:
            time.sleep(0.015)
        assert ctrl.exports_sync.getDone() == 1
        assert _wait_for_count(events, lock, 2, timeout=3.0), f"Expected 2 ia32 TJS events, got {events}, errors={errors}"
        time.sleep(0.20)

        with lock:
            assert errors == [], f"Frida ia32 script errors: {errors}"
            captured = list(events)

        assert len(captured) == 2, f"Expected 2 clean ia32 dialogue turns, got {captured}"
        assert captured[0]["stream"] == "krkr:tjs_text"
        assert captured[0]["speaker"] == "キャサリン"
        assert captured[0]["text"] == "「アトリちゃんはどれやりたい？」"
        assert captured[1]["stream"] == "krkr:tjs_text"
        assert captured[1]["speaker"] == ""
        assert captured[1]["text"] == long_line

        script.exports_sync.dispose()
        script.unload()
        script = None
        ctrl.exports_sync.setState(2)
        ctrl.unload()
        ctrl = None
        session.detach()
        session = None
        assert child.wait(timeout=3.0) == 0
    finally:
        for s in (script, ctrl):
            if s is not None:
                try:
                    s.unload()
                except Exception:
                    pass
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3.0)


def test_kirikiri_tjs_60fps_progressive_frame_redraw_typewriter_collapses_prefixes_cleanly(
    tmp_path: Path,
) -> None:
    """Reproduce ATRI (KAGEX textrender.dll) redrawing 0..showCount-1 chars 1-by-1 every 60FPS frame."""
    ncm_drawtext = b"\x31\xc0" + (b"\x90" * 24) + b"\xc3"
    reg_stub = (
        b"\x48\x8d\x0d" + struct.pack("<i", 0x1040 - 0x1087)
        + b"\x48\x8d\x15" + struct.pack("<i", 0x2210 - 0x108E)
        + b"\x4c\x8d\x0d" + struct.pack("<i", 0x2200 - 0x1095)
        + b"\xc3"
    )
    krkr_dll = _build_pe64_test_dll(
        tmp_path / "krkrz_kagex_redraw.dll",
        {
            "NCM_Layer_drawText": ncm_drawtext,
            "register_ncm": reg_stub,
        },
    )
    raw_pe = bytearray(krkr_dll.read_bytes())
    pe_off, = struct.unpack_from("<I", raw_pe, 0x3C)
    _, _nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", raw_pe, pe_off + 4)
    sec_rdata_off = pe_off + 24 + opt_sz + 40
    sec_reloc_off = sec_rdata_off + 40
    extra_rdata = bytearray(0x200)
    layer_w = "Layer\x00".encode("utf-16-le")
    drawtext_w = "drawText\x00".encode("utf-16-le")
    extra_rdata[0x00 : len(layer_w)] = layer_w
    extra_rdata[0x10 : 0x10 + len(drawtext_w)] = drawtext_w
    struct.pack_into("<I", raw_pe, sec_rdata_off + 8, 0x240)
    struct.pack_into("<I", raw_pe, sec_rdata_off + 16, 0x400)
    reloc_fptr, = struct.unpack_from("<I", raw_pe, sec_reloc_off + 20)
    struct.pack_into("<I", raw_pe, sec_reloc_off + 20, reloc_fptr + 0x200)
    opt_off = pe_off + 24
    init_data_sz, = struct.unpack_from("<I", raw_pe, opt_off + 8)
    struct.pack_into("<I", raw_pe, opt_off + 8, init_data_sz + 0x200)
    krkr_dll.write_bytes(bytes(raw_pe[:reloc_fptr]) + bytes(extra_rdata) + bytes(raw_pe[reloc_fptr:]))

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + KIRIKIRI_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import sys
import time

class TJSVariantString(ctypes.Structure):
    _fields_ = [
        ("RefCount", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("LongString", ctypes.c_void_p),
        ("ShortString", ctypes.c_uint16 * 22),
        ("Length", ctypes.c_int32),
        ("HeapFlag", ctypes.c_uint32),
        ("Hint", ctypes.c_uint32),
    ]

class TJSVariant(ctypes.Structure):
    _fields_ = [
        ("p0", ctypes.c_uint64),
        ("p1", ctypes.c_uint64),
        ("vt", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]

krkr = ctypes.CDLL({str(krkr_dll)!r})
krkr.NCM_Layer_drawText.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(TJSVariant)), ctypes.c_void_p]
krkr.NCM_Layer_drawText.restype = ctypes.c_int

keepalive = []

def make_int_var(val: int) -> TJSVariant:
    v = TJSVariant()
    v.p0 = val & 0xFFFFFFFFFFFFFFFF
    v.vt = 4
    keepalive.append(v)
    return v

def make_str_var(s: str) -> TJSVariant:
    vs = TJSVariantString()
    vs.RefCount = 1
    u16 = [ord(c) for c in s]
    vs.Length = len(u16)
    vs.LongString = None
    for i, code in enumerate(u16):
        vs.ShortString[i] = code
    vs.ShortString[len(u16)] = 0
    keepalive.append(vs)
    v = TJSVariant()
    v.p0 = ctypes.addressof(vs)
    v.vt = 2
    keepalive.append(v)
    return v

def draw_char(layer_id: int, x: int, y: int, ch: str, color: int = 0xFFFFFF) -> None:
    vx = make_int_var(x)
    vy = make_int_var(y)
    vt = make_str_var(ch)
    vc = make_int_var(color)
    arr = (ctypes.POINTER(TJSVariant) * 4)(
        ctypes.pointer(vx), ctypes.pointer(vy), ctypes.pointer(vt), ctypes.pointer(vc)
    )
    krkr.NCM_Layer_drawText(None, 4, arr, ctypes.c_void_p(layer_id))

def render_kagex_progressive_line(layer_id: int, line: str, start_count: int = 1) -> None:
    # Simulate KAGEX TextRender 60FPS loop: 2 frames per revealed character + 4 static frames at full length,
    # including line-wise shadow pass (x+2, y+2) + main pass (x, y) on each frame!
    for show_count in range(start_count, len(line) + 1):
        frames = 4 if show_count == len(line) else 2
        prefix = line[:show_count]
        for _ in range(frames):
            for idx, ch in enumerate(prefix):
                draw_char(layer_id, 100 + idx * 28 + 2, 42, ch, 0x000000)
            for idx, ch in enumerate(prefix):
                draw_char(layer_id, 100 + idx * 28, 40, ch, 0xFFFFFF)
            time.sleep(0.015)

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

# Exact 3 utterances from live ATRI screenshot:
draw_char(0x1111, 40, 10, "アトリ", 0xFFFFFF)
render_kagex_progressive_line(0x2222, "「いくぞ、3……」", start_count=2)
time.sleep(0.24)

render_kagex_progressive_line(0x2222, "「いーーち」", start_count=2)
time.sleep(0.24)

render_kagex_progressive_line(0x2222, "ジジジ……", start_count=1)

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 3, timeout=3.0), f"Expected 3 events, got {events}, errors={errors}"
        time.sleep(0.22)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        assert len(captured) == 3, f"Expected 3 clean dialogue turns, got {captured}"
        assert [(ev["speaker"], ev["text"]) for ev in captured] == [
            ("アトリ", "「いくぞ、3……」"),
            ("", "「いーーち」"),
            ("", "ジジジ……"),
        ]

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)


def test_kirikiri_tjs_holds_unclosed_leading_ellipsis_pause_and_preserves_speaker(
    tmp_path: Path,
) -> None:
    """When ATRI pauses 250-300ms after '「……' or '、' inside an unclosed quote, do not flush early or drop speaker."""
    ncm_drawtext = b"\x31\xc0" + (b"\x90" * 24) + b"\xc3"
    reg_stub = (
        b"\x48\x8d\x0d" + struct.pack("<i", 0x1040 - 0x1087)
        + b"\x48\x8d\x15" + struct.pack("<i", 0x2210 - 0x108E)
        + b"\x4c\x8d\x0d" + struct.pack("<i", 0x2200 - 0x1095)
        + b"\xc3"
    )
    krkr_dll = _build_pe64_test_dll(
        tmp_path / "krkrz_hesitation_pause.dll",
        {
            "NCM_Layer_drawText": ncm_drawtext,
            "register_ncm": reg_stub,
        },
    )
    raw_pe = bytearray(krkr_dll.read_bytes())
    pe_off, = struct.unpack_from("<I", raw_pe, 0x3C)
    _, _nsec, _, _, _, opt_sz, _ = struct.unpack_from("<HHIIIHH", raw_pe, pe_off + 4)
    sec_rdata_off = pe_off + 24 + opt_sz + 40
    sec_reloc_off = sec_rdata_off + 40
    extra_rdata = bytearray(0x200)
    layer_w = "Layer\x00".encode("utf-16-le")
    drawtext_w = "drawText\x00".encode("utf-16-le")
    extra_rdata[0x00 : len(layer_w)] = layer_w
    extra_rdata[0x10 : 0x10 + len(drawtext_w)] = drawtext_w
    struct.pack_into("<I", raw_pe, sec_rdata_off + 8, 0x240)
    struct.pack_into("<I", raw_pe, sec_rdata_off + 16, 0x400)
    reloc_fptr, = struct.unpack_from("<I", raw_pe, sec_reloc_off + 20)
    struct.pack_into("<I", raw_pe, sec_reloc_off + 20, reloc_fptr + 0x200)
    opt_off = pe_off + 24
    init_data_sz, = struct.unpack_from("<I", raw_pe, opt_off + 8)
    struct.pack_into("<I", raw_pe, opt_off + 8, init_data_sz + 0x200)
    krkr_dll.write_bytes(bytes(raw_pe[:reloc_fptr]) + bytes(extra_rdata) + bytes(raw_pe[reloc_fptr:]))

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + KIRIKIRI_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import sys
import time

class TJSVariantString(ctypes.Structure):
    _fields_ = [
        ("RefCount", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("LongString", ctypes.c_void_p),
        ("ShortString", ctypes.c_uint16 * 22),
        ("Length", ctypes.c_int32),
        ("HeapFlag", ctypes.c_uint32),
        ("Hint", ctypes.c_uint32),
    ]

class TJSVariant(ctypes.Structure):
    _fields_ = [
        ("p0", ctypes.c_uint64),
        ("p1", ctypes.c_uint64),
        ("vt", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]

krkr = ctypes.CDLL({str(krkr_dll)!r})
krkr.NCM_Layer_drawText.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(TJSVariant)), ctypes.c_void_p]
krkr.NCM_Layer_drawText.restype = ctypes.c_int

keepalive = []

def make_int_var(val: int) -> TJSVariant:
    v = TJSVariant()
    v.p0 = val & 0xFFFFFFFFFFFFFFFF
    v.vt = 4
    keepalive.append(v)
    return v

def make_str_var(s: str) -> TJSVariant:
    vs = TJSVariantString()
    vs.RefCount = 1
    u16 = [ord(c) for c in s]
    vs.Length = len(u16)
    vs.LongString = None
    for i, code in enumerate(u16):
        vs.ShortString[i] = code
    vs.ShortString[len(u16)] = 0
    keepalive.append(vs)
    v = TJSVariant()
    v.p0 = ctypes.addressof(vs)
    v.vt = 2
    keepalive.append(v)
    return v

def draw_char(layer_id: int, x: int, y: int, ch: str) -> None:
    vx = make_int_var(x)
    vy = make_int_var(y)
    vt = make_str_var(ch)
    vc = make_int_var(0xFFFFFF)
    arr = (ctypes.POINTER(TJSVariant) * 4)(
        ctypes.pointer(vx), ctypes.pointer(vy), ctypes.pointer(vt), ctypes.pointer(vc)
    )
    krkr.NCM_Layer_drawText(None, 4, arr, ctypes.c_void_p(layer_id))

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

full_line = "「……お別れって、ただたんに悲しいものと思ってました」"
draw_char(0x1111, 40, 10, "アトリ")

for show_count in range(1, len(full_line) + 1):
    prefix = full_line[:show_count]
    for idx, ch in enumerate(prefix):
        draw_char(0x2222, 100 + idx * 24, 40, ch)
    if prefix == "「……":
        time.sleep(0.28)
    elif prefix.endswith("、"):
        time.sleep(0.22)
    else:
        time.sleep(0.015)

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 1, timeout=3.0), f"Expected 1 event, got {events}, errors={errors}"
        time.sleep(0.22)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        assert len(captured) == 1, f"Expected 1 unsplit dialogue turn, got {captured}"
        assert captured[0]["speaker"] == "アトリ"
        assert captured[0]["text"] == "「……お別れって、ただたんに悲しいものと思ってました」"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)


def _build_static_lua_pe64_dll(dll_path: Path) -> Path:
    """Build a PE32+ (x64) DLL with ZERO Lua exports and real static Lua 5.1 .rdata/.pdata/.text layout."""
    assert struct.calcsize("P") == 8
    text_buf = bytearray(b"\xcc" * 0x380)

    # 0x1000 (+0x00): DllMain -> mov eax, 1; nop*16; ret
    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 16) + b"\xc3"
    text_buf[0x00 : len(dll_main)] = dll_main

    # 0x1040 (+0x40): static_index2adr -> sub rsp, 0x28; mov rax, rdx; nop*12; add rsp, 0x28; ret
    idx2adr = b"\x48\x83\xec\x28\x48\x8b\xc2" + (b"\x90" * 12) + b"\x48\x83\xc4\x28\xc3"
    text_buf[0x40 : 0x40 + len(idx2adr)] = idx2adr

    # 0x1080 (+0x80): static_lua_tolstring(L=rcx, ret_str=rdx, len_ptr=r8) -> returns ret_str in rax
    tol_code = (
        b"\x48\x89\x5c\x24\x08"
        + b"\x48\x83\xec\x20"
        + b"\x48\x8b\xda"
        + b"\xe8" + struct.pack("<i", 0x1040 - 0x1091)
        + b"\x83\xf8\x00"
        + (b"\x90" * 8)
        + b"\x48\x8b\xc3"
        + b"\x48\x8b\x5c\x24\x28"
        + b"\x48\x83\xc4\x20"
        + b"\xc3"
    )
    text_buf[0x80 : 0x80 + len(tol_code)] = tol_code

    # 0x1100 (+0x100): static_lua_pushlstring(L=rcx, str=rdx, len=r8) -> calls static_luaS_newlstr (0x1200)
    pushl_code = (
        b"\x48\x89\x5c\x24\x08"
        + b"\x48\x83\xec\x20"
        + b"\xe8" + struct.pack("<i", 0x1200 - 0x110E)
        + b"\xc7\x44\x24\x10\x04\x00\x00\x00"
        + (b"\x90" * 6)
        + b"\x48\x8b\x5c\x24\x28"
        + b"\x48\x83\xc4\x20"
        + b"\xc3"
    )
    text_buf[0x100 : 0x100 + len(pushl_code)] = pushl_code

    lua51_str_rva = 0x2180
    slice_str_rva = 0x21A0

    # 0x1160 (+0x160): static_base_open -> lea rdx, [rip+"Lua 5.1"]; mov r8d, 7; call 0x1200
    base_open_code = (
        b"\x48\x83\xec\x28"
        + b"\x48\x8d\x15" + struct.pack("<i", lua51_str_rva - 0x116B)
        + b"\x41\xb8\x07\x00\x00\x00"
        + b"\xe8" + struct.pack("<i", 0x1200 - 0x1176)
        + b"\x48\x83\xc4\x28\xc3"
    )
    text_buf[0x160 : 0x160 + len(base_open_code)] = base_open_code

    # 0x1200 (+0x200): static_luaS_newlstr(L=rcx, str=rdx, len=r8)
    newlstr_code = b"\x48\x83\xec\x28\x48\x8b\xc2" + (b"\x90" * 16) + b"\x48\x83\xc4\x28\xc3"
    text_buf[0x200 : 0x200 + len(newlstr_code)] = newlstr_code

    # 0x1240 (+0x240): static_str_sub -> calls static_lua_tolstring (0x1080), xrefs "string slice too long"
    str_sub_code = (
        b"\x48\x83\xec\x28"
        + b"\xe8" + struct.pack("<i", 0x1080 - 0x1249)
        + b"\x48\x8d\x15" + struct.pack("<i", slice_str_rva - 0x1250)
        + b"\x48\x83\xc4\x28\xc3"
    )
    text_buf[0x240 : 0x240 + len(str_sub_code)] = str_sub_code

    # 0x12A0 (+0x2A0): DriveStaticLua(rcx=push_ptr, rdx=push_len, r8=tol_ptr, r9=tol_len)
    drive_prefix = (
        b"\x48\x89\x4c\x24\x08"
        + b"\x48\x89\x54\x24\x10"
        + b"\x4c\x89\x44\x24\x18"
        + b"\x4c\x89\x4c\x24\x20"
        + b"\x48\x83\xec\x38"
        + b"\x48\x8b\x44\x24\x48"
        + b"\x48\x85\xc0"
        + b"\x74\x12"
        + b"\x4c\x8b\xc0"
        + b"\x48\x8b\x54\x24\x40"
        + b"\xb9\x01\x00\x00\x00"
    )
    call_push_end = 0x12A0 + len(drive_prefix) + 5
    drive_mid = (
        b"\xe8" + struct.pack("<i", 0x1100 - call_push_end)
        + b"\x48\x8b\x44\x24\x58"
        + b"\x48\x85\xc0"
        + b"\x74\x14"
        + b"\x4c\x8d\x44\x24\x58"
        + b"\x48\x8b\x54\x24\x50"
        + b"\xb9\x01\x00\x00\x00"
    )
    call_tol_end = 0x12A0 + len(drive_prefix) + len(drive_mid) + 5
    drive_code = (
        drive_prefix
        + drive_mid
        + b"\xe8" + struct.pack("<i", 0x1080 - call_tol_end)
        + b"\x31\xc0\x48\x83\xc4\x38\xc3"
    )
    text_buf[0x2A0 : 0x2A0 + len(drive_code)] = drive_code

    # 0x1300 (+0x300): minimal static_luaH_get shape. The first bytes reproduce the
    # Lua 5.1 MSVC x64 key-type dispatch used by the production signature. For a
    # string key (type 4) control falls through to an epilogue returning the key
    # TValue pointer preserved in r9, so tests do not need a real Lua hash table.
    hget_code = (
        bytes.fromhex(
            "48 89 5c 24 08 57 48 83 ec 20 "
            "4c 8b ca "
            "8b 7a 08 48 8b da 4c 8b c1 8b d7 85 ff 74 4c "
            "83 ea 03 74 59 83 fa 01 75 77"
        )
        # Mirror the real Lua 5.1 epilogue before returning; the prologue above
        # pushes rdi and reserves 0x20 bytes, so a bare ret would corrupt the stack.
        + b"\x48\x8b\x5c\x24\x30\x48\x83\xc4\x20\x5f"
        + b"\x4c\x89\xc8\xc3"
    )
    text_buf[0x300 : 0x300 + len(hget_code)] = hget_code

    # 0x1340 (+0x340): DriveLuaHGet(rcx=table, rdx=key_tvalue) -> tail-calls the
    # synthetic luaH_get above and returns its TValue pointer in rax.
    hget_drive_prefix = b"\x48\x83\xec\x28"
    hget_call_end = 0x1340 + len(hget_drive_prefix) + 5
    hget_drive_code = (
        hget_drive_prefix
        + b"\xe8" + struct.pack("<i", 0x1300 - hget_call_end)
        + b"\x48\x83\xc4\x28\xc3"
    )
    text_buf[0x340 : 0x340 + len(hget_drive_code)] = hget_drive_code

    text_raw_size = _align_up(len(text_buf), 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")
    rdata_rva = 0x2000

    rdata_buf = bytearray(0x240)
    dll_name_bytes = dll_path.name.encode("ascii") + b"\x00"
    hget_name_bytes = b"DriveLuaHGet\x00"
    static_name_bytes = b"DriveStaticLua\x00"
    eat_off = 40
    ent_off = 48
    eot_off = 56
    str_off = 60
    rdata_buf[str_off : str_off + len(dll_name_bytes)] = dll_name_bytes
    hget_str_off = str_off + len(dll_name_bytes)
    rdata_buf[hget_str_off : hget_str_off + len(hget_name_bytes)] = hget_name_bytes
    static_str_off = hget_str_off + len(hget_name_bytes)
    rdata_buf[static_str_off : static_str_off + len(static_name_bytes)] = static_name_bytes
    struct.pack_into(
        "<IIHHIIIIIII",
        rdata_buf,
        0,
        0, 0, 0, 0,
        rdata_rva + str_off,
        1, 2, 2,
        rdata_rva + eat_off,
        rdata_rva + ent_off,
        rdata_rva + eot_off,
    )
    struct.pack_into("<II", rdata_buf, eat_off, 0x1340, 0x12A0)
    struct.pack_into(
        "<II",
        rdata_buf,
        ent_off,
        rdata_rva + hget_str_off,
        rdata_rva + static_str_off,
    )
    struct.pack_into("<HH", rdata_buf, eot_off, 0, 1)

    unwind_rva = 0x2140
    struct.pack_into("<BBBB", rdata_buf, 0x140, 0x01, 0x04, 0x00, 0x00)
    rdata_buf[0x180 : 0x180 + 8] = b"Lua 5.1\x00"
    slice_lit = b"string slice too long\x00"
    rdata_buf[0x1A0 : 0x1A0 + len(slice_lit)] = slice_lit

    rdata_raw_size = _align_up(len(rdata_buf), 0x200)
    rdata_raw = bytes(rdata_buf).ljust(rdata_raw_size, b"\x00")

    pdata_rva = 0x3000
    pdata_entries = [
        (0x1040, 0x1060, unwind_rva),
        (0x1080, 0x10D0, unwind_rva),
        (0x1100, 0x1148, unwind_rva),
        (0x1160, 0x1190, unwind_rva),
        (0x1200, 0x1230, unwind_rva),
        (0x1240, 0x1280, unwind_rva),
        (0x12A0, 0x1300, unwind_rva),
        (0x1300, 0x1338, unwind_rva),
        (0x1340, 0x1360, unwind_rva),
    ]
    pdata_payload = b"".join(struct.pack("<III", b_rva, e_rva, u_rva) for b_rva, e_rva, u_rva in pdata_entries)
    pdata_raw_size = _align_up(len(pdata_payload), 0x200)
    pdata_raw = pdata_payload.ljust(pdata_raw_size, b"\x00")

    reloc_rva = 0x4000
    reloc_payload = struct.pack("<IIHH", 0x1000, 12, 0, 0)
    reloc_raw_size = _align_up(len(reloc_payload), 0x200)
    reloc_raw = reloc_payload.ljust(reloc_raw_size, b"\x00")

    size_of_headers = 0x400
    text_fptr = size_of_headers
    rdata_fptr = text_fptr + text_raw_size
    pdata_fptr = rdata_fptr + rdata_raw_size
    reloc_fptr = pdata_fptr + pdata_raw_size
    size_of_image = 0x5000

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    fh = struct.pack("<HHIIIHH", 0x8664, 4, 0x65700001, 0, 0, 240, 0x2022)
    opt_fixed = struct.pack(
        "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
        0x020B, 14, 0,
        text_raw_size, rdata_raw_size + pdata_raw_size + reloc_raw_size, 0,
        0x1000, 0x1000, 0x180000000,
        0x1000, 0x200,
        6, 0, 0, 0, 6, 0, 0,
        size_of_image, size_of_headers, 0,
        2, 0x0160,
        0x100000, 0x1000, 0x100000, 0x1000,
        0, 16,
    )
    dirs = [(0, 0)] * 16
    dirs[0] = (rdata_rva, len(rdata_buf))
    dirs[3] = (pdata_rva, len(pdata_payload))
    dirs[5] = (reloc_rva, len(reloc_payload))
    opt = opt_fixed + b"".join(struct.pack("<II", r, s) for r, s in dirs)

    def _sec(name: bytes, vsize: int, rva: int, rsize: int, fptr: int, chars: int) -> bytes:
        return struct.pack("<8sIIIIIIHHI", name.ljust(8, b"\x00"), vsize, rva, rsize, fptr, 0, 0, 0, 0, chars)

    secs = (
        _sec(b".text", len(text_buf), 0x1000, text_raw_size, text_fptr, 0x60000020)
        + _sec(b".rdata", len(rdata_buf), rdata_rva, rdata_raw_size, rdata_fptr, 0x40000040)
        + _sec(b".pdata", len(pdata_payload), pdata_rva, pdata_raw_size, pdata_fptr, 0x40000040)
        + _sec(b".reloc", len(reloc_payload), reloc_rva, reloc_raw_size, reloc_fptr, 0x42000040)
    )
    headers = (bytes(dos) + b"PE\x00\x00" + fh + opt + secs).ljust(size_of_headers, b"\x00")
    dll_path.write_bytes(headers + text_raw + rdata_raw + pdata_raw + reloc_raw)
    return dll_path


def test_artemis_hooks_statically_linked_x64_lua_without_lua_exports(tmp_path: Path) -> None:
    """Artemis x64 binaries with 0 Lua exports must hook static lua_pushlstring & lua_tolstring via .rdata xrefs."""
    static_dll = _build_static_lua_pe64_dll(tmp_path / "StellaStaticArtemis.dll")
    test_cfg_js = (
        f"globalThis.__MGL_ARTEMIS_TEST_CONFIG = {{ targetModuleNames: [{static_dll.name!r}] }};\n"
    )
    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + test_cfg_js
        + ARTEMIS_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import struct
import sys

dll = ctypes.CDLL({str(static_dll)!r})
dll.DriveStaticLua.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
dll.DriveStaticLua.restype = ctypes.c_int
dll.DriveLuaHGet.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
dll.DriveLuaHGet.restype = ctypes.c_void_p


def make_lua51_string_tvalue(text):
    data = text.encode("utf-8")
    obj = ctypes.create_string_buffer(0x18 + len(data) + 1)
    ctypes.memset(obj, 0, 0x18 + len(data) + 1)
    struct.pack_into("<Q", obj, 0x10, len(data))
    ctypes.memmove(ctypes.addressof(obj) + 0x18, data, len(data))
    tv = ctypes.create_string_buffer(16)
    ctypes.memset(tv, 0, 16)
    struct.pack_into("<Q", tv, 0, ctypes.addressof(obj))
    struct.pack_into("<I", tv, 8, 4)
    return obj, tv

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

noise_asset = b"bg/wasteland_01.png"
noise_code = b"function on_tick() local x = 1; return x end"
dll.DriveStaticLua(noise_asset, len(noise_asset), noise_code, len(noise_code))

jp_line = "「星々の終わりに、君と出会った。」".encode("utf-8")
en_line = "She looked across the quiet wasteland.".encode("utf-8")
dll.DriveStaticLua(jp_line, len(jp_line), en_line, len(en_line))

sjis_line = "「旅を続けよう、フィリア。」".encode("cp932")
dll.DriveStaticLua(None, 0, sjis_line, len(sjis_line))

table_line = "A dialogue line fetched from a Lua table."
table_obj, table_tv = make_lua51_string_tvalue(table_line)
hget_ret = dll.DriveLuaHGet(None, ctypes.cast(ctypes.addressof(table_tv), ctypes.c_void_p))
assert hget_ret == ctypes.addressof(table_tv)

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "FINISH"
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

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

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 4, timeout=3.0), (
            f"Expected 4 static Lua Artemis events, got {events}, errors={errors}"
        )

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        assert len(captured) == 4, f"Expected 4 clean dialogue events, got {captured}"
        assert captured[0]["stream"] == "artemis:ast_text"
        assert captured[0]["text"] == "「星々の終わりに、君と出会った。」"
        assert captured[1]["text"] == "She looked across the quiet wasteland."
        cleaned_sjis = clean_hook_event(captured[2], engine_id="artemis")
        assert cleaned_sjis is not None
        assert cleaned_sjis.text == "「旅を続けよう、フィリア。」"
        assert captured[3]["text"] == "A dialogue line fetched from a Lua table."

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("FINISH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)


_STELLA_STEAM_EXE = Path(r"D:\SteamLibrary\steamapps\common\Stella of The End\Stella_of_The_End.exe")


import pytest


@pytest.mark.skipif(
    not _STELLA_STEAM_EXE.is_file(),
    reason="Local Stella of The End Steam installation not present",
)
def test_static_lua_xref_resolves_real_stella_of_the_end_binary() -> None:
    """Passively map Stella_of_The_End.exe (DONT_RESOLVE_DLL_REFERENCES) and verify exact static Lua RVAs."""
    probe_js = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + f"globalThis.__MGL_ARTEMIS_TEST_CONFIG = {{ targetModuleNames: [{_STELLA_STEAM_EXE.name!r}], skipAttach: true }};\n"
        + ARTEMIS_JS.read_text(encoding="utf-8")
        + "\n"
        + "rpc.exports.getStaticLuaRvas = function () { return globalThis.__MGL_ARTEMIS_STATIC_RESOLVED || null; };\n"
    )

    child_script = f"""
import ctypes
from ctypes import wintypes
import sys

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
k32.LoadLibraryExW.restype = wintypes.HMODULE
k32.FreeLibrary.argtypes = [wintypes.HMODULE]
k32.FreeLibrary.restype = wintypes.BOOL

hmod = k32.LoadLibraryExW({str(_STELLA_STEAM_EXE)!r}, None, 0x00000001)
assert hmod, f"LoadLibraryExW failed: {{ctypes.get_last_error()}}"
try:
    sys.stdout.write("MAPPED\\n")
    sys.stdout.flush()
    assert sys.stdin.readline().strip() == "DONE"
finally:
    k32.FreeLibrary(hmod)
sys.stdout.write("CLEAN_EXIT\\n")
sys.stdout.flush()
"""

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "MAPPED"

        session = frida.attach(child.pid)
        script = session.create_script(probe_js)
        script.load()
        resolved = script.exports_sync.get_static_lua_rvas()
        assert isinstance(resolved, dict), f"Expected resolved static Lua RVA dict, got {resolved}"
        assert resolved.get("tolstringRva") == 0x19DD10
        assert resolved.get("pushlstringRva") == 0x19DE30
        assert resolved.get("tableGetRva") == 0x1BC270
        assert resolved.get("luaVersion") == 51

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("DONE\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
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
            child.terminate()
            child.wait(timeout=3.0)
