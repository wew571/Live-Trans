from __future__ import annotations

import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import threading
import time
from typing import Any

import frida
import pytest

from core.hook.auto_hook_store import is_valid_auto_hook_spec
from core.hook.dotnet_probe import find_csc_compiler
from core.hook.text_cleaner import clean_hook_event

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
AUTO_DISCOVER_JS = SCRIPTS_DIR / "auto_discover.js"


def _strip_js_comments(source: str) -> str:
    pattern = re.compile(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\r\n]*)"""
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", source)


def _wait_for_predicate(
    predicate: Any,
    timeout: float = 5.0,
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


def _build_pe64_pdata_test_dll(dll_path: Path) -> Path:
    """Build a valid PE32+ (x64) DLL with real .pdata RUNTIME_FUNCTION & chained UNWIND_INFO.

    Exports:
      - RenderDirectW(const wchar_t* text) at RVA 0x1040..0x1088:
          Primary .pdata block: [0x1040, 0x1058)
          Chained .pdata block: [0x1058, 0x1088) with UNW_FLAG_CHAININFO (0x4) -> [0x1040, 0x1058)
          Memory read instruction `movzx eax, word ptr [rcx]` sits at RVA 0x1064 (inside chained block!).
      - RenderStructUtf32(void* ctx, void* wrapper) at RVA 0x10C0..0x1100:
          Primary .pdata block: [0x10C0, 0x1100)
          `rdx` points to `{ uint64_t flags; const uint32_t* utf32Ptr; }`.
          Memory read instruction `mov eax, [rax]` sits at RVA 0x10DC (`+0x1C` past prologue).
    """
    assert struct.calcsize("P") == 8, "PE32+ test DLL builder requires 64-bit Python on Windows"

    text_buf = bytearray(0x200)
    for i in range(len(text_buf)):
        text_buf[i] = 0xCC

    # DllMain at RVA 0x1000 (+0x00): mov eax, 1; nop*20; ret
    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 20) + b"\xc3"
    text_buf[0x00 : 0x00 + len(dll_main)] = dll_main

    # RenderDirectW at RVA 0x1040 (+0x40):
    # +0x40 (RVA 0x1040): 48 83 EC 28       sub rsp, 0x28
    # +0x44..+0x63      : 90 * 32           nop sled crossing into chained block [0x1058, 0x1088)
    # +0x64 (RVA 0x1064): 0F B7 01          movzx eax, word ptr [rcx]  <-- faults PAGE_GUARD here!
    # +0x67 (RVA 0x1067): 48 83 C4 28       add rsp, 0x28
    # +0x6B (RVA 0x106B): C3                ret
    render_direct_w = (
        b"\x48\x83\xec\x28"
        + (b"\x90" * 32)
        + b"\x0f\xb7\x01"
        + b"\x48\x83\xc4\x28"
        + b"\xc3"
    )
    text_buf[0x40 : 0x40 + len(render_direct_w)] = render_direct_w

    # RenderStructUtf32 at RVA 0x10C0 (+0xC0):
    # +0xC0 (RVA 0x10C0): 48 83 EC 28       sub rsp, 0x28
    # +0xC4..+0xD7      : 90 * 20           nop sled
    # +0xD8 (RVA 0x10D8): 48 8B 42 08       mov rax, qword ptr [rdx + 8]
    # +0xDC (RVA 0x10DC): 8B 00             mov eax, dword ptr [rax]   <-- faults PAGE_GUARD here!
    # +0xDE (RVA 0x10DE): 48 83 C4 28       add rsp, 0x28
    # +0xE2 (RVA 0x10E2): C3                ret
    render_struct_utf32 = (
        b"\x48\x83\xec\x28"
        + (b"\x90" * 20)
        + b"\x48\x8b\x42\x08"
        + b"\x8b\x00"
        + b"\x48\x83\xc4\x28"
        + b"\xc3"
    )
    text_buf[0xC0 : 0xC0 + len(render_struct_utf32)] = render_struct_utf32

    text_vsize = len(text_buf)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")
    text_vspan = _align_up(text_vsize, 0x1000)

    # .rdata layout at RVA 0x2000: Export Directory + UNWIND_INFO structs
    rdata_rva = 0x1000 + text_vspan
    exports = [
        ("RenderDirectW", 0x1040),
        ("RenderStructUtf32", 0x10C0),
    ]
    num_exports = len(exports)
    eat_off = 40
    ent_off = eat_off + num_exports * 4
    eot_off = ent_off + num_exports * 4
    strings_off = eot_off + _align_up(num_exports * 2, 4)

    str_blob = bytearray()
    dll_name_rva = rdata_rva + strings_off + len(str_blob)
    str_blob.extend(dll_path.name.encode("ascii") + b"\x00")

    name_rvas: list[int] = []
    for sym_name, _rva in exports:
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
    eat_bytes = b"".join(struct.pack("<I", rva) for _name, rva in exports)
    ent_bytes = b"".join(struct.pack("<I", rva) for rva in name_rvas)
    eot_bytes = b"".join(struct.pack("<H", idx) for idx in range(num_exports)).ljust(
        strings_off - eot_off, b"\x00"
    )
    export_blob = export_dir + eat_bytes + ent_bytes + eot_bytes + bytes(str_blob)
    unwind_base_off = _align_up(len(export_blob), 8)
    rdata_buf = bytearray(export_blob.ljust(unwind_base_off, b"\x00"))

    # UNWIND_INFO #0 (primary for 0x1040..0x1058 and 0x10C0..0x1100):
    # Version=1, Flags=0 -> byte0=0x01, SizeOfProlog=4, CountOfCodes=1, FrameReg=0
    # Code[0]: CodeOffset=4, UnwindOp=2 (UWOP_ALLOC_SMALL), OpInfo=4 ((0x28 - 8)/8 = 4) -> 0x4204
    # Pad to even CountOfCodes (2 USHORTs = 4 bytes)
    unwind_primary_rva = rdata_rva + len(rdata_buf)
    rdata_buf.extend(struct.pack("<BBBBHH", 0x01, 0x04, 0x01, 0x00, 0x4204, 0x0000))

    # UNWIND_INFO #1 (chained for 0x1058..0x1088 -> parent [0x1040, 0x1058, unwind_primary_rva]):
    # Version=1, Flags=UNW_FLAG_CHAININFO (0x4) -> byte0 = 1 | (4 << 3) = 0x21
    # SizeOfProlog=0, CountOfCodes=1 (odd count to verify 4-byte alignment padding!), FrameReg=0
    # Code[0]=0x0000, Pad=0x0000, followed by parent RUNTIME_FUNCTION (12 bytes)
    unwind_chained_rva = rdata_rva + len(rdata_buf)
    rdata_buf.extend(
        struct.pack(
            "<BBBBHHIII",
            0x21,
            0x00,
            0x01,
            0x00,
            0x0000,
            0x0000,
            0x1040,
            0x1058,
            unwind_primary_rva,
        )
    )

    rdata_vsize = len(rdata_buf)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_raw = bytes(rdata_buf).ljust(rdata_raw_size, b"\x00")
    rdata_vspan = _align_up(rdata_vsize, 0x1000)

    # .pdata section at RVA 0x3000: sorted 12-byte RUNTIME_FUNCTION entries
    pdata_rva = rdata_rva + rdata_vspan
    pdata_payload = b"".join(
        [
            struct.pack("<III", 0x1040, 0x1058, unwind_primary_rva),
            struct.pack("<III", 0x1058, 0x1088, unwind_chained_rva),
            struct.pack("<III", 0x10C0, 0x1100, unwind_primary_rva),
        ]
    )
    pdata_vsize = len(pdata_payload)
    pdata_raw_size = _align_up(pdata_vsize, 0x200)
    pdata_raw = pdata_payload.ljust(pdata_raw_size, b"\x00")
    pdata_vspan = _align_up(pdata_vsize, 0x1000)

    # .reloc section at RVA 0x4000
    reloc_rva = pdata_rva + pdata_vspan
    reloc_payload = struct.pack("<IIHH", 0x1000, 12, 0, 0)
    reloc_vsize = len(reloc_payload)
    reloc_raw_size = _align_up(reloc_vsize, 0x200)
    reloc_raw = reloc_payload.ljust(reloc_raw_size, b"\x00")
    reloc_vspan = _align_up(reloc_vsize, 0x1000)

    size_of_headers = 0x400
    text_file_ptr = size_of_headers
    rdata_file_ptr = text_file_ptr + text_raw_size
    pdata_file_ptr = rdata_file_ptr + rdata_raw_size
    reloc_file_ptr = pdata_file_ptr + pdata_raw_size
    size_of_image = reloc_rva + reloc_vspan

    dos_header = bytearray(0x40)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<I", dos_header, 0x3C, 0x40)

    file_header = struct.pack(
        "<HHIIIHH",
        0x8664,
        4,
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
        rdata_raw_size + pdata_raw_size + reloc_raw_size,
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
    dirs[0] = (rdata_rva, len(export_blob))
    dirs[3] = (pdata_rva, pdata_vsize)  # IMAGE_DIRECTORY_ENTRY_EXCEPTION (.pdata)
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
    sec_pdata = struct.pack(
        "<8sIIIIIIHHI",
        b".pdata\x00\x00",
        pdata_vsize,
        pdata_rva,
        pdata_raw_size,
        pdata_file_ptr,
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
        + sec_pdata
        + sec_reloc
    )
    assert len(headers) <= size_of_headers
    pe_bytes = (
        headers.ljust(size_of_headers, b"\x00")
        + text_raw
        + rdata_raw
        + pdata_raw
        + reloc_raw
    )
    dll_path.write_bytes(pe_bytes)
    return dll_path


def test_auto_discover_and_runtime_js_use_only_frida17_compatible_apis() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert AUTO_DISCOVER_JS.is_file(), f"Missing {AUTO_DISCOVER_JS}"

    forbidden_patterns = [
        (
            "Module.findExportByName(non-null, ...)",
            re.compile(r"\bModule\.findExportByName\s*\(\s*(?!null\b)"),
        ),
        ("Module.getExportByName(...)", re.compile(r"\bModule\.getExportByName\s*\(")),
        ("Module.findBaseAddress(...)", re.compile(r"\bModule\.findBaseAddress\s*\(")),
        ("Module.getBaseAddress(...)", re.compile(r"\bModule\.getBaseAddress\s*\(")),
        ("Memory.read*(...)", re.compile(r"\bMemory\.read\w*\s*\(")),
        ("Memory.write*(...)", re.compile(r"\bMemory\.write\w*\s*\(")),
    ]

    for js_path in (RUNTIME_JS, AUTO_DISCOVER_JS):
        raw = js_path.read_text(encoding="utf-8")
        assert raw.strip(), f"Empty script: {js_path}"
        cleaned = _strip_js_comments(raw)
        for label, regex in forbidden_patterns:
            match = regex.search(cleaned)
            assert match is None, (
                f"Forbidden Frida <17 API {label} found in {js_path.name}: {match.group(0)!r}"
            )


def test_hook_package_exports_v2_symbols() -> None:
    import core.hook as hook_pkg

    expected_exports = (
        "SavedHookConfig",
        "load_game_hook_config",
        "save_hook_config",
        "has_pe_cli_header",
        "find_chromium_renderer_pids",
        "verify_child_process",
        "EngineProfile",
        "detect_engine",
        "SafetyBlockError",
        "preflight_check",
    )
    for sym in expected_exports:
        assert hasattr(hook_pkg, sym), f"core.hook missing public symbol {sym!r}"


def test_encode_discovery_patterns_generates_utf16le_utf8_utf32le_and_cp932() -> None:
    from core.hook.worker import encode_discovery_samples

    # 1. Trims outer quotes/brackets/whitespace, skips < 4 non-whitespace samples, deduplicates
    cjk_patterns = encode_discovery_samples(
        [
            "   ",
            "Hi",
            "「あ！」",  # 2 chars inside quotes -> skipped
            "  「おはよう！」  ",
            "『おはよう！』",  # deduplicates to same normalized "おはよう！"
        ]
    )
    assert [p["encoding"] for p in cjk_patterns] == [
        "utf-16-le",
        "utf-8",
        "utf-32-le",
        "cp932",
    ]
    for p in cjk_patterns:
        expected_bytes = "おはよう！".encode(p["encoding"])
        expected_hex = " ".join(f"{b:02x}" for b in expected_bytes)
        assert p["hex"] == expected_hex
        assert p["byteLen"] == len(expected_bytes)

    # 2. Latin sample produces all 4 encodings cleanly
    latin_patterns = encode_discovery_samples(['  “Good morning!”  '])
    assert [p["encoding"] for p in latin_patterns] == [
        "utf-16-le",
        "utf-8",
        "utf-32-le",
        "cp932",
    ]
    for p in latin_patterns:
        expected_bytes = "Good morning!".encode(p["encoding"])
        assert p["hex"] == " ".join(f"{b:02x}" for b in expected_bytes)
        assert p["byteLen"] == len(expected_bytes)

    # 3. Non-CP932 Unicode (e.g. Vietnamese) skips cp932 gracefully without raising
    vi_patterns = encode_discovery_samples(["[Xin chào buổi sáng]"])
    assert [p["encoding"] for p in vi_patterns] == [
        "utf-16-le",
        "utf-8",
        "utf-32-le",
    ]

    # 4. Caps at at most 3 distinct samples (3 * 4 = 12 patterns max)
    many = encode_discovery_samples(
        ["SampleAlpha", "SampleBravo", "SampleCharlie", "SampleDelta", "SampleEcho"]
    )
    assert len(many) == 12


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="Windows x64 Frida child-process MemoryAccessMonitor + .pdata test",
)
def test_auto_discover_js_finds_heap_string_monitors_max_16_pages_locks_pdata_rva_and_replays_spec(
    tmp_path: Path,
) -> None:
    from core.hook.worker import encode_discovery_samples

    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert AUTO_DISCOVER_JS.is_file(), f"Missing {AUTO_DISCOVER_JS}"

    dll_path = _build_pe64_pdata_test_dll(tmp_path / "MockNativeGame.dll")

    u16_ints = list("おはよう！今日もいい天気ですね。".encode("utf-16-le") + b"\x00\x00")
    u32_ints = list("世界のみなさん、こんにちは！".encode("utf-32-le") + b"\x00\x00\x00\x00")
    replay_ints = list(
        "【アトリ】「再接続しても０ミリ秒で捕捉！」".encode("utf-16-le") + b"\x00\x00"
    )
    init_json = json.dumps({"u16": u16_ints, "u32": u32_ints, "replay": replay_ints})

    child_code = """
import ctypes
import json
import struct
import sys
import time

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.LoadLibraryW.argtypes = [ctypes.c_wchar_p]
k32.LoadLibraryW.restype = ctypes.c_void_p
k32.FreeLibrary.argtypes = [ctypes.c_void_p]
k32.FreeLibrary.restype = ctypes.c_int
k32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
k32.GetProcAddress.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
k32.VirtualFree.restype = ctypes.c_int

class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", ctypes.c_ulong),
        ("PartitionId", ctypes.c_ushort),
        ("RegionSize", ctypes.c_size_t),
        ("State", ctypes.c_ulong),
        ("Protect", ctypes.c_ulong),
        ("Type", ctypes.c_ulong),
    ]

k32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(MEMORY_BASIC_INFORMATION), ctypes.c_size_t]
k32.VirtualQuery.restype = ctypes.c_size_t

def write_ints(addr: int, vals: list[int]) -> None:
    arr = (ctypes.c_ubyte * len(vals)).from_address(addr)
    for idx, v in enumerate(vals):
        arr[idx] = v

cfg = json.loads(sys.stdin.readline())
dll_handle = k32.LoadLibraryW(sys.argv[1])
assert dll_handle, "LoadLibraryW failed"

render_w_addr = k32.GetProcAddress(dll_handle, b"RenderDirectW")
render_u32_addr = k32.GetProcAddress(dll_handle, b"RenderStructUtf32")
assert render_w_addr and render_u32_addr

render_w = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(render_w_addr)
render_u32 = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(render_u32_addr)

# Allocate 20 distinct 4 KB RW pages containing the UTF-16LE sample to test MAX_MONITOR_PAGES=16 cap!
pages_u16 = []
for _ in range(20):
    p = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x04)
    assert p
    write_ints(p + 0x100, cfg["u16"])
    pages_u16.append(p)

# Allocate a dedicated RW page for UTF-32LE + wrapper struct { uint64_t flags; uint32_t* ptr; }
page_u32 = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x04)
assert page_u32
u32_str_addr = page_u32 + 0x200
write_ints(u32_str_addr, cfg["u32"])
wrapper_addr = page_u32 + 0x80
ctypes.memmove(wrapper_addr, struct.pack("<QQ", 0x99887766, u32_str_addr), 16)

replay_page = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x04)
assert replay_page
write_ints(replay_page + 0x40, cfg["replay"])
del cfg

sys.stdout.write("READY\\n")
sys.stdout.flush()

for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "CALL_W_DISCOVER":
        # Touch all 20 pages so whichever 16 pages were guarded triggers onAccess,
        # then sleep 40ms for deferred setTimeout(..., 0) Interceptor.attach and call again!
        for p in pages_u16:
            render_w(p + 0x100)
        time.sleep(0.04)
        render_w(pages_u16[0] + 0x100)
        sys.stdout.write("OK_W_DISCOVER\\n")
        sys.stdout.flush()
    elif cmd == "CHECK_GUARDS":
        guarded = 0
        mbi = MEMORY_BASIC_INFORMATION()
        for p in pages_u16 + [page_u32]:
            res = k32.VirtualQuery(p, ctypes.byref(mbi), ctypes.sizeof(mbi))
            assert res > 0
            if mbi.Protect & 0x100:
                guarded += 1
        sys.stdout.write(f"GUARDED:{guarded}\\n")
        sys.stdout.flush()
    elif cmd == "CALL_W_REPLAY":
        render_w(replay_page + 0x40)
        sys.stdout.write("OK_W_REPLAY\\n")
        sys.stdout.flush()
    elif cmd == "CALL_U32_DISCOVER":
        render_u32(0x1234, wrapper_addr)
        time.sleep(0.04)
        render_u32(0x1234, wrapper_addr)
        sys.stdout.write("OK_U32_DISCOVER\\n")
        sys.stdout.flush()
    elif cmd == "EXIT":
        break

for p in pages_u16 + [page_u32, replay_page]:
    k32.VirtualFree(p, 0, 0x8000)
k32.FreeLibrary(dll_handle)
sys.stdout.write("BYE\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code, str(dll_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script1 = None
    script2 = None
    try:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(init_json + "\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "READY"

        bundle_src = (
            RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )

        messages1: list[dict[str, Any]] = []
        errors1: list[Any] = []
        lock = threading.Lock()

        def on_msg1(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages1.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors1.append(message)

        session = frida.attach(child.pid)
        script1 = session.create_script(bundle_src)
        script1.on("message", on_msg1)
        script1.load()

        # 1. Discover UTF-16LE across 20 matching pages -> capped at MAX_MONITOR_PAGES = 16!
        patterns_u16 = encode_discovery_samples(["「おはよう！今日もいい天気ですね。」"])
        scan_res = script1.exports_sync.discover_hooks(patterns_u16, 5000)
        assert scan_res == {"ok": True, "pages": 16}

        child.stdin.write("CALL_W_DISCOVER\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "OK_W_DISCOVER"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages1)
            and any(m.get("type") == "text_event" for m in messages1),
            timeout=3.0,
        ), f"Expected auto_hook_found + text_event, got messages={messages1}, errors={errors1}"
        assert errors1 == []

        # Verify ALL page guards were disabled immediately upon code hit!
        child.stdin.write("CHECK_GUARDS\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "GUARDED:0"

        found_msg = next(m for m in messages1 if m.get("type") == "auto_hook_found")
        spec_w = found_msg["spec"]
        assert is_valid_auto_hook_spec(spec_w), f"Invalid spec emitted: {spec_w!r}"
        # Chained .pdata [0x1058, 0x1088) at fault RVA 0x1064 MUST unwrap to primary entry 0x1040!
        assert spec_w.lower() == "auto:mocknativegame.dll+0x1040|rcx|utf-16-le"

        text_ev1 = next(m for m in messages1 if m.get("type") == "text_event")
        assert text_ev1["stream"] == spec_w
        assert text_ev1["auto_select"] is True
        assert text_ev1["priority"] == 94
        cleaned1 = clean_hook_event(text_ev1, engine_id="unknown_native")
        assert cleaned1 is not None
        assert cleaned1.text == "おはよう！今日もいい天気ですね。"

        # 2. Also test UTF-32LE + 1-level struct deref (`rdx+0x8`) discovery!
        with lock:
            messages1.clear()
        patterns_u32 = encode_discovery_samples(["世界のみなさん、こんにちは！"])
        scan_u32 = script1.exports_sync.discover_hooks(patterns_u32, 5000)
        assert scan_u32["ok"] is True and scan_u32["pages"] >= 1

        child.stdin.write("CALL_U32_DISCOVER\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "OK_U32_DISCOVER"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages1)
            and any(m.get("type") == "text_event" for m in messages1),
            timeout=3.0,
        ), f"Expected UTF-32LE auto_hook_found + text_event, got {messages1}, errors={errors1}"

        found_u32 = next(m for m in messages1 if m.get("type") == "auto_hook_found")
        spec_u32 = found_u32["spec"]
        assert is_valid_auto_hook_spec(spec_u32)
        assert spec_u32.lower() == "auto:mocknativegame.dll+0x10c0|rdx+0x8|utf-32-le"

        ev_u32 = next(m for m in messages1 if m.get("type") == "text_event")
        cleaned_u32 = clean_hook_event(ev_u32, engine_id="godot")
        assert cleaned_u32 is not None
        assert cleaned_u32.text == "世界のみなさん、こんにちは！"

        # 3. Dispose script1 and replay `[spec_w]` on a fresh script2 load (0 ms startup replay!)
        assert script1.exports_sync.dispose() is True
        script1.unload()
        script1 = None

        messages2: list[dict[str, Any]] = []
        errors2: list[Any] = []

        def on_msg2(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages2.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors2.append(message)

        script2 = session.create_script(bundle_src)
        script2.on("message", on_msg2)
        script2.load()

        applied = script2.exports_sync.apply_auto_hooks([spec_w, "invalid:spec"])
        assert applied == 1

        child.stdin.write("CALL_W_REPLAY\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "OK_W_REPLAY"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "text_event" for m in messages2),
            timeout=3.0,
        ), f"Expected replayed auto-hook text_event, got {messages2}, errors={errors2}"
        assert errors2 == []

        replay_ev = next(m for m in messages2 if m.get("type") == "text_event")
        assert replay_ev["stream"] == spec_w
        assert replay_ev["auto_select"] is True
        assert replay_ev["priority"] == 94
        cleaned_replay = clean_hook_event(replay_ev, engine_id="unknown_native")
        assert cleaned_replay is not None
        assert cleaned_replay.speaker == "アトリ"
        assert cleaned_replay.text == "「再接続しても０ミリ秒で捕捉！」"

        assert script2.exports_sync.dispose() is True
        script2.unload()
        script2 = None
        session.detach()
        session = None
        # Allow frida-agent-32.dll async FreeLibraryAndExitThread to finish before WoW64 process exit.
        time.sleep(0.4)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
        assert child.wait(timeout=15.0) == 0
    finally:
        if script2 is not None:
            try:
                script2.exports_sync.dispose()
            except Exception:
                pass
            try:
                script2.unload()
            except Exception:
                pass
        if script1 is not None:
            try:
                script1.exports_sync.dispose()
            except Exception:
                pass
            try:
                script1.unload()
            except Exception:
                pass
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Frida MemoryAccessMonitor test")
def test_auto_discover_js_auto_disables_monitor_on_timeout_and_dispose() -> None:
    from core.hook.worker import encode_discovery_samples

    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert AUTO_DISCOVER_JS.is_file(), f"Missing {AUTO_DISCOVER_JS}"

    timeout_ints = list("タイムアウト検証用の台詞です".encode("utf-16-le") + b"\x00\x00")
    timeout_init_json = json.dumps({"u16": timeout_ints})

    child_code = """
import ctypes
import json
import sys

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
k32.VirtualFree.restype = ctypes.c_int

class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", ctypes.c_ulong),
        ("PartitionId", ctypes.c_ushort),
        ("RegionSize", ctypes.c_size_t),
        ("State", ctypes.c_ulong),
        ("Protect", ctypes.c_ulong),
        ("Type", ctypes.c_ulong),
    ]

k32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(MEMORY_BASIC_INFORMATION), ctypes.c_size_t]
k32.VirtualQuery.restype = ctypes.c_size_t

def write_ints(addr: int, vals: list[int]) -> None:
    arr = (ctypes.c_ubyte * len(vals)).from_address(addr)
    for idx, v in enumerate(vals):
        arr[idx] = v

cfg = json.loads(sys.stdin.readline())
p1 = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x04)
p2 = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x04)
assert p1 and p2
write_ints(p1 + 0x80, cfg["u16"])
write_ints(p2 + 0x180, cfg["u16"])
del cfg

sys.stdout.write("READY\\n")
sys.stdout.flush()

for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "CHECK_GUARDS":
        guarded = 0
        mbi = MEMORY_BASIC_INFORMATION()
        for p in (p1, p2):
            res = k32.VirtualQuery(p, ctypes.byref(mbi), ctypes.sizeof(mbi))
            assert res > 0
            if mbi.Protect & 0x100:
                guarded += 1
        sys.stdout.write(f"GUARDED:{guarded}\\n")
        sys.stdout.flush()
    elif cmd == "EXIT":
        break

k32.VirtualFree(p1, 0, 0x8000)
k32.VirtualFree(p2, 0, 0x8000)
sys.stdout.write("BYE\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(timeout_init_json + "\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "READY"

        bundle_src = (
            RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )
        messages: list[dict[str, Any]] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages.append(message["payload"])

        session = frida.attach(child.pid)
        script = session.create_script(bundle_src)
        script.on("message", on_msg)
        script.load()

        # 0-match scan returns {ok: False, pages: 0} immediately
        miss = script.exports_sync.discover_hooks(
            encode_discovery_samples(["存在しない文字列パターン"]), 500
        )
        assert miss == {"ok": False, "pages": 0}

        # 1. Timeout test (200 ms): guards arm on 2 pages, then clear automatically on timeout!
        patterns = encode_discovery_samples(["タイムアウト検証用の台詞です"])
        armed = script.exports_sync.discover_hooks(patterns, 200)
        assert armed == {"ok": True, "pages": 2}

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_discover_timeout" for m in messages),
            timeout=2.5,
        ), f"Expected auto_discover_timeout, got {messages}"

        child.stdin.write("CHECK_GUARDS\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "GUARDED:0"

        # 2. Dispose test while active: guards arm on 2 pages, then clear immediately on dispose()!
        with lock:
            messages.clear()
        armed2 = script.exports_sync.discover_hooks(patterns, 5000)
        assert armed2 == {"ok": True, "pages": 2}

        child.stdin.write("CHECK_GUARDS\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "GUARDED:2"

        assert script.exports_sync.dispose() is True

        child.stdin.write("CHECK_GUARDS\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "GUARDED:0"

        script.unload()
        script = None
        session.detach()
        session = None
        # Allow frida-agent-32.dll async FreeLibraryAndExitThread to finish before WoW64 process exit.
        time.sleep(0.4)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
        assert child.wait(timeout=15.0) == 0
    finally:
        if script is not None:
            try:
                script.exports_sync.dispose()
            except Exception:
                pass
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
            child.wait(timeout=3)


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="Windows x64 fallback prologue + CP932 + typewriter coalescing test",
)
def test_auto_discover_js_fallback_prologue_cp932_and_typewriter_coalescing() -> None:
    from core.hook.worker import encode_discovery_samples

    cp932_ints = list("新しい朝が来ました。".encode("cp932") + b"\x00")
    step1_ints = list("お".encode("cp932") + b"\x00")
    step2_ints = list("おは".encode("cp932") + b"\x00")
    step3_ints = list("おはよう！".encode("cp932") + b"\x00")
    init_json = json.dumps(
        {
            "cp932": cp932_ints,
            "s1": step1_ints,
            "s2": step2_ints,
            "s3": step3_ints,
        }
    )

    child_code = """
import ctypes
import json
import sys
import time

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
k32.VirtualFree.restype = ctypes.c_int

def write_ints(addr: int, vals: list[int]) -> None:
    arr = (ctypes.c_ubyte * len(vals)).from_address(addr)
    for idx, v in enumerate(vals):
        arr[idx] = v

cfg = json.loads(sys.stdin.readline())

# Anonymous RWX page (NO PE header / NO .pdata!) to test backward prologue scan + __MGL_AUTO_DISCOVER_TEST_CONFIG:
# +0x00..+0x1F: 0xCC padding
# +0x20       : 48 89 5C 24 08 (mov [rsp+8], rbx) + nop*20 + 0F B6 01 (movzx eax, byte ptr [rcx]) + 48 8B 5C 24 08 + C3
code_page = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x40)
assert code_page
ctypes.memset(code_page, 0xCC, 0x100)
fn_bytes = (
    b"\\x48\\x89\\x5c\\x24\\x08"
    + (b"\\x90" * 20)
    + b"\\x0f\\xb6\\x01"
    + b"\\x48\\x8b\\x5c\\x24\\x08"
    + b"\\xc3"
)
fn_addr = code_page + 0x20
ctypes.memmove(fn_addr, fn_bytes, len(fn_bytes))
draw_cp932 = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(fn_addr)

data_page = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x04)
assert data_page
write_ints(data_page + 0x100, cfg["cp932"])

tw_page = k32.VirtualAlloc(None, 0x1000, 0x3000, 0x04)
assert tw_page
write_ints(tw_page + 0x00, cfg["s1"])
write_ints(tw_page + 0x40, cfg["s2"])
write_ints(tw_page + 0x80, cfg["s3"])
del cfg

sys.stdout.write(f"READY:{hex(code_page)}\\n")
sys.stdout.flush()

for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "DISCOVER":
        draw_cp932(data_page + 0x100)
        time.sleep(0.04)
        draw_cp932(data_page + 0x100)
        sys.stdout.write("OK_DISCOVER\\n")
        sys.stdout.flush()
    elif cmd == "TYPEWRITER":
        # Progressive typewriter prefix calls + 60-FPS duplicate redraws
        draw_cp932(tw_page + 0x00)
        time.sleep(0.01)
        draw_cp932(tw_page + 0x40)
        draw_cp932(tw_page + 0x40)
        time.sleep(0.01)
        for _ in range(5):
            draw_cp932(tw_page + 0x80)
            time.sleep(0.01)
        sys.stdout.write("OK_TYPEWRITER\\n")
        sys.stdout.flush()
    elif cmd == "EXIT":
        break

k32.VirtualFree(data_page, 0, 0x8000)
k32.VirtualFree(tw_page, 0, 0x8000)
k32.VirtualFree(code_page, 0, 0x8000)
sys.stdout.write("BYE\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(init_json + "\n")
        child.stdin.flush()
        ready_line = child.stdout.readline().strip()
        assert ready_line.startswith("READY:")
        code_base_hex = ready_line.split(":", 1)[1]

        test_cfg_prefix = (
            "globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG = "
            + json.dumps(
                {
                    "allowCodeRanges": [
                        {
                            "base": code_base_hex,
                            "size": 4096,
                            "moduleName": "CustomEngine.exe",
                            "isPeModule": False,
                        }
                    ]
                }
            )
            + ";\n"
        )
        bundle_src = (
            test_cfg_prefix
            + RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )

        messages: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle_src)
        script.on("message", on_msg)
        script.load()

        patterns = encode_discovery_samples(["新しい朝が来ました。"])
        res = script.exports_sync.discover_hooks(patterns, 5000)
        assert res == {"ok": True, "pages": 1}

        child.stdin.write("DISCOVER\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "OK_DISCOVER"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages)
            and any(m.get("type") == "text_event" for m in messages),
            timeout=3.0,
        ), f"Expected CP932 fallback discovery, got {messages}, errors={errors}"
        assert errors == []

        found = next(m for m in messages if m.get("type") == "auto_hook_found")
        assert found["spec"] == "auto:CustomEngine.exe+0x20|rcx|cp932"
        assert is_valid_auto_hook_spec(found["spec"])

        ev1 = next(m for m in messages if m.get("type") == "text_event")
        cleaned1 = clean_hook_event(ev1, engine_id="unknown_native")
        assert cleaned1 is not None
        assert cleaned1.text == "新しい朝が来ました。"

        # Verify progressive typewriter coalescing + 60-FPS redraw deduplication
        with lock:
            messages.clear()
        child.stdin.write("TYPEWRITER\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "OK_TYPEWRITER"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "text_event" for m in messages),
            timeout=2.0,
        )
        time.sleep(0.18)
        with lock:
            tw_events = [
                clean_hook_event(m, engine_id="unknown_native")
                for m in messages
                if m.get("type") == "text_event"
            ]
        tw_texts = [c.text for c in tw_events if c is not None]
        assert tw_texts == ["おはよう！"]

        assert script.exports_sync.dispose() is True
        script.unload()
        script = None
        session.detach()
        session = None
        # Allow frida-agent-32.dll async FreeLibraryAndExitThread to finish before WoW64 process exit.
        time.sleep(0.4)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
        assert child.wait(timeout=15.0) == 0
    finally:
        if script is not None:
            try:
                script.exports_sync.dispose()
            except Exception:
                pass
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
            child.wait(timeout=3)


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="Windows x64 large >128MB heap chunking and PAGE_NOCACHE resilience test",
)
def test_auto_discover_scans_chunked_large_rw_heap_and_skips_unguardable_nocache_pages() -> None:
    from core.hook.worker import encode_discovery_samples

    sample_line = "If you put your ear up to the right pipe, you can hear into any house."
    utf16_bytes = sample_line.encode("utf-16-le") + b"\x00\x00"
    init_json = json.dumps({"utf16Hex": utf16_bytes.hex()})

    child_code = """
import ctypes, json, sys, time

cfg = json.loads(sys.stdin.readline())
raw_buf = bytearray.fromhex(cfg["utf16Hex"])
del cfg

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
k32.VirtualFree.restype = ctypes.c_int

MEM_COMMIT_RESERVE = 0x3000
PAGE_READWRITE = 0x04
PAGE_READWRITE_NOCACHE = 0x204  # Listed as 'rw-' by Frida, but VirtualProtect(PAGE_GUARD) fails with ERROR_INVALID_PARAMETER!
PAGE_EXECUTE_READWRITE = 0x40

# 1. Allocate a 160 MB contiguous RW range (> 128 MB old MAX_SINGLE_RANGE_BYTES!)
big_size = 160 * 1024 * 1024
big_heap = k32.VirtualAlloc(None, big_size, MEM_COMMIT_RESERVE, PAGE_READWRITE)
assert big_heap, "Failed allocating 160 MB RW heap"

# Place the string straddling the exact 64 MB chunk boundary so chunk overlap is required!
boundary_offset = (64 * 1024 * 1024) - 14
target_str_addr = big_heap + boundary_offset
buf_arr = (ctypes.c_char * len(raw_buf)).from_buffer(raw_buf)
ctypes.memmove(target_str_addr, buf_arr, len(raw_buf))

# 2. Allocate a smaller 4 KB PAGE_READWRITE | PAGE_NOCACHE page with the SAME string (sorts ahead of 160 MB range!)
nocache_page = k32.VirtualAlloc(None, 0x1000, MEM_COMMIT_RESERVE, PAGE_READWRITE_NOCACHE)
assert nocache_page, "Failed allocating PAGE_NOCACHE RW page"
ctypes.memmove(nocache_page + 0x100, buf_arr, len(raw_buf))

# Wipe raw_buf in Python's small heap so ONLY nocache_page + big_heap contain the UTF-16LE bytes!
for idx in range(len(raw_buf)):
    raw_buf[idx] = 0
del buf_arr, raw_buf

# 3. Allocate executable reader stub at +0x20 preceded by 0xCC compiler inter-function padding
code_page = k32.VirtualAlloc(None, 0x1000, MEM_COMMIT_RESERVE, PAGE_EXECUTE_READWRITE)
assert code_page
ctypes.memset(code_page, 0xCC, 0x100)
fn_code = b"\\x48\\x83\\xec\\x28" + (b"\\x90" * 20) + b"\\x0f\\xb7\\x01\\x48\\x83\\xc4\\x28\\xc3"
ctypes.memmove(code_page + 0x20, fn_code, len(fn_code))
read_fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(code_page + 0x20)

sys.stdout.write(f"READY:{hex(code_page)}\\n")
sys.stdout.flush()

for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "READ":
        read_fn(target_str_addr)
        time.sleep(0.04)
        read_fn(target_str_addr)
        sys.stdout.write("OK_READ\\n")
        sys.stdout.flush()
    elif cmd == "EXIT":
        break

k32.VirtualFree(big_heap, 0, 0x8000)
k32.VirtualFree(nocache_page, 0, 0x8000)
k32.VirtualFree(code_page, 0, 0x8000)
sys.stdout.write("BYE\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(init_json + "\n")
        child.stdin.flush()
        ready_line = child.stdout.readline().strip()
        assert ready_line.startswith("READY:"), f"Child failed: {ready_line!r}, stderr={child.stderr.read() if child.stderr else ''}"
        code_base_hex = ready_line.split(":", 1)[1]

        # Do NOT pass scanRanges — exercise real Process.enumerateRanges('rw-') + >128MB chunking!
        test_cfg_prefix = (
            "globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG = "
            + json.dumps(
                {
                    "allowCodeRanges": [
                        {
                            "base": code_base_hex,
                            "size": 4096,
                            "moduleName": "BigHeapGame.exe",
                            "isPeModule": False,
                        }
                    ]
                }
            )
            + ";\n"
        )
        bundle_src = (
            test_cfg_prefix
            + RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )

        messages: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle_src)
        script.on("message", on_msg)
        script.load()

        patterns = encode_discovery_samples(["If you put your ear up to the right pipe"])
        res = script.exports_sync.discover_hooks(patterns, 5000)
        assert res["ok"] is True and res["pages"] >= 1, f"Expected resilient discovery on >128MB heap + NOCACHE page, got {res}"

        child.stdin.write("READ\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "OK_READ"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages)
            and any(m.get("type") == "text_event" for m in messages),
            timeout=3.0,
        ), f"Expected auto_hook_found from 160MB boundary string, got {messages}, errors={errors}"
        assert errors == []

        ev = next(m for m in messages if m.get("type") == "text_event")
        cleaned = clean_hook_event(ev, engine_id="unknown_native")
        assert cleaned is not None
        assert cleaned.text == sample_line

        assert script.exports_sync.dispose() is True
        script.unload()
        script = None
        session.detach()
        session = None
        # Allow frida-agent-32.dll async FreeLibraryAndExitThread to finish before WoW64 process exit.
        time.sleep(0.4)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
        assert child.wait(timeout=15.0) == 0
    finally:
        if script is not None:
            try:
                script.exports_sync.dispose()
            except Exception:
                pass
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
            child.wait(timeout=3)


def _build_pe64_v2_stack_and_slots_dll(dll_path: Path) -> Path:
    """Build a PE32+ (x64) DLL with real .pdata entries exercising v2 stack unwind, TString, SSO, and spam."""
    assert struct.calcsize("P") == 8
    text_buf = bytearray(b"\xcc" * 0x300)

    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 16) + b"\xc3"
    text_buf[0x00 : len(dll_main)] = dll_main

    # 0x1040 (+0x40): DecoyGcReader(void* addr)
    decoy = b"\x48\x83\xec\x28" + (b"\x90" * 16) + b"\x0f\xb6\x01\x48\x83\xc4\x28\xc3"
    text_buf[0x40 : 0x40 + len(decoy)] = decoy

    # 0x1080 (+0x80): InnerLeafCursorRead(const char* mid_ptr)
    leaf = b"\x48\x83\xec\x28" + (b"\x90" * 16) + b"\x0f\xb6\x01\x48\x83\xc4\x28\xc3"
    text_buf[0x80 : 0x80 + len(leaf)] = leaf

    # 0x10C0 (+0xC0): OuterDialogueEmit(void* ctx, const char* full_utf8) -> calls InnerLeafCursorRead(rdx + 9)
    outer_pre = b"\x48\x83\xec\x28" + (b"\x90" * 12) + b"\x48\x8d\x4a\x09"
    outer_call_end = 0x10C0 + len(outer_pre) + 5
    outer = outer_pre + b"\xe8" + struct.pack("<i", 0x1080 - outer_call_end) + b"\x48\x83\xc4\x28\xc3"
    text_buf[0xC0 : 0xC0 + len(outer)] = outer

    # 0x1120 (+0x120): OnLuaTString(void* L, void* tstring_ptr) -> reads [rdx + 0x18]
    tstr_fn = b"\x48\x83\xec\x28" + (b"\x90" * 16) + b"\x0f\xb6\x42\x18\x48\x83\xc4\x28\xc3"
    text_buf[0x120 : 0x120 + len(tstr_fn)] = tstr_fn

    # 0x1180 (+0x180): OnMsvcStdString(const void* sso_ptr)
    sso_fn = (
        b"\x48\x83\xec\x28"
        + (b"\x90" * 12)
        + b"\x48\x8b\xc1\x48\x83\x79\x18\x10\x72\x03\x48\x8b\x00\x0f\xb6\x00\x48\x83\xc4\x28\xc3"
    )
    text_buf[0x180 : 0x180 + len(sso_fn)] = sso_fn

    # 0x11E0 (+0x1E0): GlyphRenderSpam(const wchar_t* s)
    spam_fn = b"\x48\x83\xec\x28" + (b"\x90" * 16) + b"\x0f\xb7\x01\x48\x83\xc4\x28\xc3"
    text_buf[0x1E0 : 0x1E0 + len(spam_fn)] = spam_fn

    # 0x1240 (+0x240): CleanDialogueW(const wchar_t* s)
    clean_w_fn = b"\x48\x83\xec\x28" + (b"\x90" * 16) + b"\x0f\xb7\x01\x48\x83\xc4\x28\xc3"
    text_buf[0x240 : 0x240 + len(clean_w_fn)] = clean_w_fn

    text_raw_size = _align_up(len(text_buf), 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")

    rdata_rva = 0x2000
    exports = [
        ("CleanDialogueW", 0x1240),
        ("DecoyGcReader", 0x1040),
        ("GlyphRenderSpam", 0x11E0),
        ("InnerLeafCursorRead", 0x1080),
        ("OnLuaTString", 0x1120),
        ("OnMsvcStdString", 0x1180),
        ("OuterDialogueEmit", 0x10C0),
    ]
    num_exp = len(exports)
    eat_off = 40
    ent_off = eat_off + num_exp * 4
    eot_off = ent_off + num_exp * 4
    str_off = eot_off + _align_up(num_exp * 2, 4)
    str_blob = bytearray()
    dll_name_rva = rdata_rva + str_off
    str_blob.extend(dll_path.name.encode("ascii") + b"\x00")
    name_rvas = []
    for sym, _r in exports:
        name_rvas.append(rdata_rva + str_off + len(str_blob))
        str_blob.extend(sym.encode("ascii") + b"\x00")
    exp_dir = struct.pack(
        "<IIHHIIIIIII",
        0, 0, 0, 0,
        dll_name_rva, 1, num_exp, num_exp,
        rdata_rva + eat_off, rdata_rva + ent_off, rdata_rva + eot_off,
    )
    eat_b = b"".join(struct.pack("<I", r) for _s, r in exports)
    ent_b = b"".join(struct.pack("<I", r) for r in name_rvas)
    eot_b = b"".join(struct.pack("<H", idx) for idx in range(num_exp)).ljust(str_off - eot_off, b"\x00")
    exp_blob = exp_dir + eat_b + ent_b + eot_b + bytes(str_blob)
    unwind_off = _align_up(len(exp_blob), 8)
    rdata_buf = bytearray(exp_blob.ljust(unwind_off, b"\x00"))
    unwind_rva = rdata_rva + len(rdata_buf)
    rdata_buf.extend(struct.pack("<BBBBHH", 0x01, 0x04, 0x01, 0x00, 0x4204, 0x0000))
    rdata_raw_size = _align_up(len(rdata_buf), 0x200)
    rdata_raw = bytes(rdata_buf).ljust(rdata_raw_size, b"\x00")

    pdata_rva = 0x3000
    pdata_entries = [
        (0x1040, 0x1070, unwind_rva),
        (0x1080, 0x10B0, unwind_rva),
        (0x10C0, 0x1110, unwind_rva),
        (0x1120, 0x1170, unwind_rva),
        (0x1180, 0x11D0, unwind_rva),
        (0x11E0, 0x1230, unwind_rva),
        (0x1240, 0x1290, unwind_rva),
    ]
    pdata_payload = b"".join(struct.pack("<III", b_r, e_r, u_r) for b_r, e_r, u_r in pdata_entries)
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
    fh = struct.pack("<HHIIIHH", 0x8664, 4, 0x65700002, 0, 0, 240, 0x2022)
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


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="Windows x64 PAGE_GUARD radius filter and caller-chain unwinding test",
)
def test_auto_discover_v2_ignores_out_of_radius_page_noise_and_climbs_caller_chain(
    tmp_path: Path,
) -> None:
    """Out-of-radius 4KB page accesses must not kill monitor early, and leaf mid-cursor reads must unwind to parent caller."""
    from core.hook.worker import encode_discovery_samples

    dll_path = _build_pe64_v2_stack_and_slots_dll(tmp_path / "StackClimbV2.dll")
    seed_line = "「遠い空の果てで、もう一度君の声を聞きたい。」"
    next_line = "「約束だよ、どんなに長い夜でも歩き続けよう。」"
    seed_utf8_nul = seed_line.encode("utf-8") + b"\x00"
    next_utf8_nul = next_line.encode("utf-8") + b"\x00"

    child_code = f"""
import ctypes, json, sys, time

dll = ctypes.CDLL({str(dll_path)!r})
dll.DecoyGcReader.argtypes = [ctypes.c_void_p]
dll.DecoyGcReader.restype = ctypes.c_int
dll.OuterDialogueEmit.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
dll.OuterDialogueEmit.restype = ctypes.c_int

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
k32.VirtualFree.restype = ctypes.c_int

page = k32.VirtualAlloc(None, 0x2000, 0x3000, 0x04)
assert page
seed_b = {seed_utf8_nul!r}
next_b = {next_utf8_nul!r}
ctypes.memmove(page + 0x80, seed_b, len(seed_b))
ctypes.memset(page + 0x900, 0x42, 32)
ctypes.memmove(page + 0x1100, next_b, len(next_b))

sys.stdout.write(json.dumps({{"page": hex(page)}}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "FAULT_WITH_NOISE_THEN_CALLER":
        dll.DecoyGcReader(page + 0x900)
        time.sleep(0.05)
        dll.OuterDialogueEmit(0x1234, page + 0x80)
        time.sleep(0.06)
        dll.OuterDialogueEmit(0x1234, page + 0x1100)
        sys.stdout.write("DONE_STEP\\n")
        sys.stdout.flush()
    elif cmd == "EXIT":
        break

k32.VirtualFree(page, 0, 0x8000)
sys.stdout.write("BYE\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdin is not None and child.stdout is not None
        meta = json.loads(child.stdout.readline().strip())
        test_cfg = {
            "allowModuleNames": [dll_path.name],
            "scanRanges": [{"base": meta["page"], "size": 0x1000}],
        }
        bundle = (
            f"globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG = {json.dumps(test_cfg)};\n"
            + RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )

        messages: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle)
        script.on("message", on_msg)
        script.load()

        patterns = encode_discovery_samples([seed_line])
        res = script.exports_sync.discover_hooks(patterns, 5000)
        assert res["ok"] is True and res["pages"] == 1

        child.stdin.write("FAULT_WITH_NOISE_THEN_CALLER\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DONE_STEP"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages)
            and any(m.get("type") == "text_event" for m in messages),
            timeout=3.0,
        ), f"Expected parent caller discovery, got messages={messages}, errors={errors}"
        assert errors == []

        found = next(m for m in messages if m.get("type") == "auto_hook_found")
        spec = found["spec"]
        assert is_valid_auto_hook_spec(spec), f"Invalid spec emitted: {spec}"
        assert "+0x10c0|rdx|utf-8" in spec.lower(), f"Expected parent OuterDialogueEmit +0x10c0|rdx, got {spec}"

        texts = [
            clean_hook_event(m, engine_id="unknown_native").text
            for m in messages
            if m.get("type") == "text_event" and clean_hook_event(m, engine_id="unknown_native") is not None
        ]
        assert next_line in texts, f"Expected full untruncated sentence {next_line!r}, got {texts}"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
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
            child.terminate()
            child.wait(timeout=3)


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="Windows x64 Lua TString (+off0x18) and MSVC std::string (+sso8 inline & heap) test",
)
def test_auto_discover_v2_decodes_lua_tstring_offset_and_msvc_sso_inline_and_heap(
    tmp_path: Path,
) -> None:
    """Declarative SLOT_READERS must discover and replay Lua TString (+off0x18) and MSVC std::string (+sso8 inline/heap)."""
    from core.hook.worker import encode_discovery_samples

    dll_path = _build_pe64_v2_stack_and_slots_dll(tmp_path / "SlotReadersV2.dll")
    tstr_seed = "「星々の終わりに、フィリアは静かに微笑んだ。」"
    tstr_next = "「次の街まであと少しだよ、急ごう。」"
    sso_seed_heap = "「遠い空の向こうまで一緒に歩いていこう。」"
    sso_short_inline = "「またね！」"
    sso_long_heap = "「長い旅の果てに見つけた大切な記憶。」"

    child_code = f"""
import ctypes, json, struct, sys, time

dll = ctypes.CDLL({str(dll_path)!r})
dll.OnLuaTString.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
dll.OnLuaTString.restype = ctypes.c_int
dll.OnMsvcStdString.argtypes = [ctypes.c_void_p]
dll.OnMsvcStdString.restype = ctypes.c_int

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
k32.VirtualFree.restype = ctypes.c_int

tstr_page = k32.VirtualAlloc(None, 0x2000, 0x3000, 0x04)
sso_page = k32.VirtualAlloc(None, 0x2000, 0x3000, 0x04)
assert tstr_page and sso_page

def write_tstring(addr: int, text: str) -> None:
    enc = text.encode("utf-8") + b"\\x00"
    hdr = struct.pack("<QBBHIQ", 0, 4, 0, 0, 0x12345678, len(enc) - 1)
    assert len(hdr) == 24
    ctypes.memmove(addr, hdr + enc, 24 + len(enc))

def write_msvc_sso(obj_addr: int, heap_addr: int, text: str) -> None:
    enc = text.encode("utf-8")
    if len(enc) < 16:
        inline_buf = (enc + b"\\x00").ljust(16, b"\\x00")
        raw = inline_buf + struct.pack("<QQ", len(enc), 15)
    else:
        ctypes.memmove(heap_addr, enc + b"\\x00", len(enc) + 1)
        cap = (len(enc) | 15)
        raw = struct.pack("<QQQQ", heap_addr, 0, len(enc), cap)
    ctypes.memmove(obj_addr, raw, 32)

write_tstring(tstr_page + 0x100, {tstr_seed!r})
write_tstring(tstr_page + 0x1100, {tstr_next!r})

sso_obj = sso_page + 0x1200
write_msvc_sso(sso_obj, sso_page + 0x100, {sso_seed_heap!r})

sys.stdout.write(json.dumps({{"tstrPage": hex(tstr_page), "ssoPage": hex(sso_page)}}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "RUN_TSTRING":
        dll.OnLuaTString(0x1, tstr_page + 0x100)
        time.sleep(0.05)
        dll.OnLuaTString(0x1, tstr_page + 0x1100)
        sys.stdout.write("TSTRING_OK\\n")
        sys.stdout.flush()
    elif cmd == "RUN_SSO_DISCOVER":
        dll.OnMsvcStdString(sso_obj)
        time.sleep(0.05)
        dll.OnMsvcStdString(sso_obj)
        sys.stdout.write("SSO_DISC_OK\\n")
        sys.stdout.flush()
    elif cmd == "RUN_SSO_INLINE_AND_HEAP":
        write_msvc_sso(sso_obj, sso_page + 0x400, {sso_short_inline!r})
        dll.OnMsvcStdString(sso_obj)
        time.sleep(0.16)
        write_msvc_sso(sso_obj, sso_page + 0x600, {sso_long_heap!r})
        dll.OnMsvcStdString(sso_obj)
        sys.stdout.write("SSO_BOTH_OK\\n")
        sys.stdout.flush()
    elif cmd == "EXIT":
        break

k32.VirtualFree(tstr_page, 0, 0x8000)
k32.VirtualFree(sso_page, 0, 0x8000)
sys.stdout.write("BYE\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdin is not None and child.stdout is not None
        meta = json.loads(child.stdout.readline().strip())

        cfg_tstr = {
            "allowModuleNames": [dll_path.name],
            "scanRanges": [{"base": meta["tstrPage"], "size": 0x1000}],
        }
        bundle = (
            f"globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG = {json.dumps(cfg_tstr)};\n"
            + RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )
        messages: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle)
        script.on("message", on_msg)
        script.load()

        res1 = script.exports_sync.discover_hooks(encode_discovery_samples([tstr_seed]), 5000)
        assert res1["ok"] is True
        child.stdin.write("RUN_TSTRING\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "TSTRING_OK"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages)
            and any(
                m.get("type") == "text_event"
                and (clean_hook_event(m, engine_id="unknown_native") or type("X", (), {"text": ""})).text == tstr_next
                for m in messages
            ),
            timeout=3.0,
        ), f"Expected TString +off0x18 discovery, got {messages}, errors={errors}"
        tstr_spec = next(m["spec"] for m in messages if m.get("type") == "auto_hook_found")
        assert is_valid_auto_hook_spec(tstr_spec)
        assert "+off0x18|utf-8" in tstr_spec.lower(), f"Expected +off0x18 spec, got {tstr_spec}"

        script.exports_sync.dispose()
        script.unload()

        messages.clear()
        cfg_sso = {
            "allowModuleNames": [dll_path.name],
            "scanRanges": [{"base": meta["ssoPage"], "size": 0x1000}],
        }
        bundle_sso = (
            f"globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG = {json.dumps(cfg_sso)};\n"
            + RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )
        script = session.create_script(bundle_sso)
        script.on("message", on_msg)
        script.load()

        res2 = script.exports_sync.discover_hooks(encode_discovery_samples([sso_seed_heap]), 5000)
        assert res2["ok"] is True
        child.stdin.write("RUN_SSO_DISCOVER\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "SSO_DISC_OK"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages),
            timeout=3.0,
        ), f"Expected MSVC SSO discovery, got {messages}, errors={errors}"
        sso_spec = next(m["spec"] for m in messages if m.get("type") == "auto_hook_found")
        assert is_valid_auto_hook_spec(sso_spec)
        assert "+sso8|utf-8" in sso_spec.lower(), f"Expected +sso8 spec, got {sso_spec}"

        child.stdin.write("RUN_SSO_INLINE_AND_HEAP\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "SSO_BOTH_OK"

        def _has_both_sso_turns() -> bool:
            with lock:
                texts = [
                    c.text
                    for m in messages
                    if m.get("type") == "text_event"
                    for c in [clean_hook_event(m, engine_id="unknown_native")]
                    if c is not None
                ]
            return sso_short_inline in texts and sso_long_heap in texts

        assert _wait_for_predicate(_has_both_sso_turns, timeout=3.0), (
            f"Expected both inline SSO ({sso_short_inline!r}) and heap ({sso_long_heap!r}), got {messages}"
        )
        assert errors == []

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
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
            child.terminate()
            child.wait(timeout=3)


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="Windows x64 render-loop spam rejection and .pdata mid-instruction replay guard test",
)
def test_auto_discover_v2_detaches_render_loop_spammer_and_guards_mid_instruction_pdata_replay(
    tmp_path: Path,
) -> None:
    """High-frequency 1-char glyph spammers must be detached, and stale mid-instruction RVAs must not be patched."""
    from core.hook.worker import encode_discovery_samples

    dll_path = _build_pe64_v2_stack_and_slots_dll(tmp_path / "SpamAndGuardV2.dll")
    seed_w = "「静かな夜の森を抜けて進もう。」"
    next_w = "「夜明けの光が見えてきたよ。」"
    seed_u16_nul = seed_w.encode("utf-16-le") + b"\x00\x00"
    next_u16_nul = next_w.encode("utf-16-le") + b"\x00\x00"
    one_ch_u16_nul = "あ".encode("utf-16-le") + b"\x00\x00"

    child_code = f"""
import ctypes, json, sys, time

dll = ctypes.CDLL({str(dll_path)!r})
dll.GlyphRenderSpam.argtypes = [ctypes.c_void_p]
dll.GlyphRenderSpam.restype = ctypes.c_int
dll.CleanDialogueW.argtypes = [ctypes.c_void_p]
dll.CleanDialogueW.restype = ctypes.c_int

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
k32.VirtualFree.restype = ctypes.c_int

page = k32.VirtualAlloc(None, 0x3000, 0x3000, 0x04)
assert page
seed_b = {seed_u16_nul!r}
next_b = {next_u16_nul!r}
one_ch = {one_ch_u16_nul!r}
ctypes.memmove(page + 0x100, seed_b, len(seed_b))
ctypes.memmove(page + 0x1100, seed_b, len(seed_b))
ctypes.memmove(page + 0x2100, next_b, len(next_b))
ctypes.memmove(page + 0x2200, one_ch, len(one_ch))

sys.stdout.write(json.dumps({{"page": hex(page)}}) + "\\n")
sys.stdout.flush()

for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "CALL_CLEAN_ONLY":
        dll.CleanDialogueW(page + 0x2100)
        sys.stdout.write("CLEAN_CALLED\\n")
        sys.stdout.flush()
    elif cmd == "FAULT_BOTH_THEN_SPAM_AND_CLEAN":
        dll.GlyphRenderSpam(page + 0x102)
        dll.CleanDialogueW(page + 0x1102)
        time.sleep(0.05)
        for _ in range(45):
            dll.GlyphRenderSpam(page + 0x2200)
        dll.CleanDialogueW(page + 0x2100)
        sys.stdout.write("SPAM_DONE\\n")
        sys.stdout.flush()
    elif cmd == "EXIT":
        break

k32.VirtualFree(page, 0, 0x8000)
sys.stdout.write("BYE\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    session = None
    script = None
    try:
        assert child.stdin is not None and child.stdout is not None
        meta = json.loads(child.stdout.readline().strip())

        cfg = {
            "allowModuleNames": [dll_path.name],
            "scanRanges": [{"base": meta["page"], "size": 0x2000}],
        }
        bundle = (
            f"globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG = {json.dumps(cfg)};\n"
            + RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )
        messages: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle)
        script.on("message", on_msg)
        script.load()

        stale_spec = f"auto:{dll_path.name}+0x1247|rcx|utf-16-le"
        valid_spec = f"auto:{dll_path.name}+0x1240|rcx|utf-16-le"
        applied = script.exports_sync.apply_auto_hooks([stale_spec, valid_spec])
        assert applied == 1, f"Expected stale mid-instruction RVA +0x1247 to be rejected (applied=1), got {applied}"

        child.stdin.write("CALL_CLEAN_ONLY\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_CALLED"
        assert _wait_for_predicate(
            lambda: any(m.get("type") == "text_event" and m.get("text") == next_w for m in messages),
            timeout=3.0,
        ), f"Expected valid +0x1240 replay event, got {messages}"

        script.exports_sync.dispose()
        script.unload()
        messages.clear()

        script = session.create_script(bundle)
        script.on("message", on_msg)
        script.load()

        res = script.exports_sync.discover_hooks(encode_discovery_samples([seed_w]), 5000)
        assert res["ok"] is True
        child.stdin.write("FAULT_BOTH_THEN_SPAM_AND_CLEAN\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "SPAM_DONE"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages),
            timeout=3.0,
        ), f"Expected CleanDialogueW promotion after spammer rejection, got {messages}, errors={errors}"
        assert errors == []
        promoted = next(m["spec"] for m in messages if m.get("type") == "auto_hook_found")
        assert "+0x1240|rcx|utf-16-le" in promoted.lower(), (
            f"Expected CleanDialogueW (+0x1240) to win over GlyphRenderSpam (+0x11e0), got {promoted}"
        )

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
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
            child.terminate()
            child.wait(timeout=3)


def _build_pe32_delphi_eax_test_dll(dll_path: Path) -> Path:
    """Build a valid PE32 (x86) DLL simulating Borland/Delphi `register` (`EAX`) calling convention."""
    text_buf = bytearray(0x180)
    for i in range(len(text_buf)):
        text_buf[i] = 0xCC

    dll_main = b"\xb8\x01\x00\x00\x00\xc2\x0c\x00"
    text_buf[0x00 : 0x00 + len(dll_main)] = dll_main

    # CallDelphiDirectA (RVA 0x1040, cdecl): takes holder ptr where [holder+0x40] = strPtr,
    # loads EAX = [holder+0x40], calls DelphiDirectEax (RVA 0x1080). Because +0x40 is not a
    # probed slot on CallDelphiDirectA, live discovery must promote DelphiDirectEax via `eax`.
    call_dir_pre = b"\x55\x89\xe5\x8b\x45\x08\x8b\x40\x40"
    rel_dir = 0x1080 - (0x1040 + len(call_dir_pre) + 5)
    call_dir = call_dir_pre + b"\xe8" + struct.pack("<i", rel_dir) + b"\x5d\xc3"
    text_buf[0x40 : 0x40 + len(call_dir)] = call_dir

    delphi_dir = b"\x55\x89\xe5" + (b"\x90" * 16) + b"\x0f\xb6\x08\x31\xc0\x5d\xc3"
    text_buf[0x80 : 0x80 + len(delphi_dir)] = delphi_dir

    call_obj_pre = b"\x55\x89\xe5\x8b\x45\x08"
    rel_obj = 0x1100 - (0x10C0 + len(call_obj_pre) + 5)
    call_obj = call_obj_pre + b"\xe8" + struct.pack("<i", rel_obj) + b"\x5d\xc3"
    text_buf[0xC0 : 0xC0 + len(call_obj)] = call_obj

    delphi_obj = b"\x55\x89\xe5" + (b"\x90" * 16) + b"\x8b\x48\x04\x0f\xb6\x09\x31\xc0\x5d\xc3"
    text_buf[0x100 : 0x100 + len(delphi_obj)] = delphi_obj

    exports = sorted(
        [
            ("CallDelphiDirectA", 0x1040),
            ("CallDelphiSelfObjA", 0x10C0),
            ("DelphiDirectEax", 0x1080),
            ("DelphiSelfObjEax", 0x1100),
        ],
        key=lambda kv: kv[0].encode("ascii"),
    )

    text_vsize = len(text_buf)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")
    text_vspan = _align_up(text_vsize, 0x1000)

    rdata_rva = 0x1000 + text_vspan
    num_exports = len(exports)
    eat_off = 40
    ent_off = eat_off + num_exports * 4
    eot_off = ent_off + num_exports * 4
    strings_off = eot_off + _align_up(num_exports * 2, 4)

    str_blob = bytearray()
    dll_name_rva = rdata_rva + strings_off
    str_blob.extend(dll_path.name.encode("ascii") + b"\x00")
    name_rvas: list[int] = []
    for sym_name, _ in exports:
        name_rvas.append(rdata_rva + strings_off + len(str_blob))
        str_blob.extend(sym_name.encode("ascii") + b"\x00")

    export_dir = struct.pack(
        "<IIHHIIIIIII",
        0, 0, 0, 0,
        dll_name_rva,
        1,
        num_exports,
        num_exports,
        rdata_rva + eat_off,
        rdata_rva + ent_off,
        rdata_rva + eot_off,
    )
    eat_bytes = b"".join(struct.pack("<I", rva) for _, rva in exports)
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
    reloc_raw = reloc_payload.ljust(0x200, b"\x00")
    size_of_image = reloc_rva + 0x1000

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

    file_hdr = struct.pack("<HHIIIHH", 0x014C, 3, 0, 0, 0, 224, 0x2102)
    opt_fixed = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x010B, 14, 0,
        text_raw_size, rdata_raw_size + 0x200, 0,
        0x1000, 0x1000, rdata_rva,
        0x10000000,
        0x1000, 0x200,
        6, 0, 0, 0, 6, 0,
        0, size_of_image, 0x200, 0,
        3, 0x0140,
        0x100000, 0x1000, 0x100000, 0x1000,
        0, 16,
    )
    data_dirs = bytearray(16 * 8)
    struct.pack_into("<II", data_dirs, 0, rdata_rva, len(rdata_payload))
    struct.pack_into("<II", data_dirs, 5 * 8, reloc_rva, len(reloc_payload))

    def _sec(name: bytes, vsize: int, vaddr: int, rsize: int, rptr: int, chars: int) -> bytes:
        return struct.pack("<8sIIIIIIHHI", name.ljust(8, b"\x00"), vsize, vaddr, rsize, rptr, 0, 0, 0, 0, chars)

    text_ptr = 0x200
    rdata_ptr = text_ptr + text_raw_size
    reloc_ptr = rdata_ptr + rdata_raw_size
    secs = (
        _sec(b".text", text_vsize, 0x1000, text_raw_size, text_ptr, 0x60000020)
        + _sec(b".rdata", rdata_vsize, rdata_rva, rdata_raw_size, rdata_ptr, 0x40000040)
        + _sec(b".reloc", len(reloc_payload), reloc_rva, 0x200, reloc_ptr, 0x42000040)
    )
    headers = (bytes(dos) + b"PE\x00\x00" + file_hdr + opt_fixed + bytes(data_dirs) + secs).ljust(0x200, b"\x00")
    dll_path.write_bytes(headers + text_raw + rdata_raw + reloc_raw)
    return dll_path


def test_auto_discover_ia32_delphi_eax_register_replay_and_probe(tmp_path: Path) -> None:
    """Verify x86 Delphi `register` (`eax` & `eax+0x4`) replay and live PAGE_GUARD discovery on WoW64."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x86 Delphi test target")

    from core.hook.worker import encode_discovery_samples

    dll_path = _build_pe32_delphi_eax_test_dll(tmp_path / "mock_delphi_ia32.dll")
    seed_line = "これはデルファイのテスト文字列です。"
    next_line = "次のセリフも正常に取得できました！"
    obj_line = "オブジェクト経由のセリフも取得完了。"

    seed_hex = seed_line.encode("cp932").hex()
    next_hex = next_line.encode("cp932").hex()
    obj_hex = obj_line.encode("cp932").hex()

    cs_src = f"""
using System;
using System.Runtime.InteropServices;

static class Program
{{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr LoadLibraryW(string path);

    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    static extern IntPtr GetProcAddress(IntPtr hMod, string name);

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern IntPtr VirtualAlloc(IntPtr addr, uint size, uint type, uint prot);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate void CallPtrDelegate(IntPtr ptr);

    static byte[] FromHex(string hex)
    {{
        byte[] outBytes = new byte[hex.Length / 2 + 1];
        for (int i = 0; i < hex.Length / 2; i++)
            outBytes[i] = Convert.ToByte(hex.Substring(i * 2, 2), 16);
        outBytes[outBytes.Length - 1] = 0;
        return outBytes;
    }}

    static void Main()
    {{
        IntPtr hMod = LoadLibraryW(@"{dll_path}");
        if (hMod == IntPtr.Zero) Environment.Exit(11);
        var callDirect = (CallPtrDelegate)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(hMod, "CallDelphiDirectA"), typeof(CallPtrDelegate));
        var callObj = (CallPtrDelegate)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(hMod, "CallDelphiSelfObjA"), typeof(CallPtrDelegate));

        IntPtr page = VirtualAlloc(IntPtr.Zero, 0x2000, 0x3000, 0x04);
        byte[] seedBytes = FromHex("{seed_hex}");
        byte[] nextBytes = FromHex("{next_hex}");
        byte[] objBytes = FromHex("{obj_hex}");

        IntPtr seedPtr = IntPtr.Add(page, 0x100);
        IntPtr nextPtr = IntPtr.Add(page, 0x300);
        IntPtr objStrPtr = IntPtr.Add(page, 0x500);
        IntPtr objStruct = IntPtr.Add(page, 0x1100);
        IntPtr seedHolder = IntPtr.Add(page, 0x1200);
        IntPtr nextHolder = IntPtr.Add(page, 0x1300);
        Marshal.Copy(seedBytes, 0, seedPtr, seedBytes.Length);
        Marshal.Copy(nextBytes, 0, nextPtr, nextBytes.Length);
        Marshal.Copy(objBytes, 0, objStrPtr, objBytes.Length);
        Marshal.WriteInt32(objStruct, 0, 0x12345678);
        Marshal.WriteInt32(objStruct, 4, objStrPtr.ToInt32());
        Marshal.WriteInt32(seedHolder, 0x40, seedPtr.ToInt32());
        Marshal.WriteInt32(nextHolder, 0x40, nextPtr.ToInt32());

        Console.WriteLine("READY|0x" + ((uint)page.ToInt32()).ToString("x"));
        Console.Out.Flush();

        string cmd;
        while ((cmd = Console.ReadLine()) != null)
        {{
            if (cmd == "REPLAY")
            {{
                callDirect(nextHolder);
                callObj(objStruct);
                Console.WriteLine("REPLAY_DONE");
                Console.Out.Flush();
            }}
            else if (cmd == "DISCOVER")
            {{
                callDirect(seedHolder);
                Console.WriteLine("DISCOVER_STEP1");
                Console.Out.Flush();
            }}
            else if (cmd == "CONFIRM")
            {{
                callDirect(nextHolder);
                Console.WriteLine("DISCOVER_STEP2");
                Console.Out.Flush();
            }}
            else if (cmd == "EXIT")
            {{
                callDirect(nextHolder);
                Console.WriteLine("BYE");
                Console.Out.Flush();
                break;
            }}
        }}
    }}
}}
"""
    cs_path = tmp_path / "delphi_x86_host.cs"
    exe_path = tmp_path / "delphi_x86_host.exe"
    cs_path.write_text(cs_src, encoding="utf-8")
    comp = subprocess.run(
        [str(csc), "/nologo", "/optimize+", "/target:exe", "/platform:x86", f"/out:{exe_path}", str(cs_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert comp.returncode == 0, f"csc x86 compile failed: {comp.stdout}\n{comp.stderr}"

    child = subprocess.Popen(
        [str(exe_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    session = None
    script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        ready = child.stdout.readline().strip()
        assert ready.startswith("READY|0x"), f"Unexpected host ready output: {ready!r}"
        page_hex = ready.split("|", 1)[1]

        cfg = {
            "allowModuleNames": [dll_path.name],
            "scanRanges": [{"base": page_hex, "size": 0x2000}],
        }
        bundle = (
            f"globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG = {json.dumps(cfg)};\n"
            + RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + AUTO_DISCOVER_JS.read_text(encoding="utf-8")
        )
        messages: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send" and isinstance(message.get("payload"), dict):
                with lock:
                    messages.append(message["payload"])
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(bundle)
        script.on("message", on_msg)
        script.load()

        spec_direct = f"auto:{dll_path.name}+0x1080|eax|cp932"
        spec_obj = f"auto:{dll_path.name}+0x1100|eax+0x4|cp932"
        assert is_valid_auto_hook_spec(spec_direct)
        assert is_valid_auto_hook_spec(spec_obj)
        applied = script.exports_sync.apply_auto_hooks([spec_direct, spec_obj])
        assert applied == 2, f"Expected both Delphi eax specs to apply, got {applied}"

        child.stdin.write("REPLAY\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "REPLAY_DONE"
        assert _wait_for_predicate(
            lambda: len([m for m in messages if m.get("type") == "text_event"]) >= 2,
            timeout=3.0,
        ), f"Expected 2 Delphi replay events, got {messages}, errors={errors}"
        assert errors == []

        replay_texts = set()
        for m in messages:
            if m.get("type") == "text_event":
                cleaned = clean_hook_event(m, engine_id="unknown_native")
                assert cleaned is not None
                replay_texts.add(cleaned.text)
        assert replay_texts == {next_line, obj_line}

        script.exports_sync.dispose()
        script.unload()
        messages.clear()

        script = session.create_script(bundle)
        script.on("message", on_msg)
        script.load()

        res = script.exports_sync.discover_hooks(encode_discovery_samples([seed_line]), 5000)
        assert res["ok"] is True

        child.stdin.write("DISCOVER\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DISCOVER_STEP1"
        time.sleep(0.15)
        child.stdin.write("CONFIRM\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DISCOVER_STEP2"

        assert _wait_for_predicate(
            lambda: any(m.get("type") == "auto_hook_found" for m in messages),
            timeout=3.0,
        ), f"Expected Delphi eax auto_hook_found, got {messages}, errors={errors}"
        assert errors == []
        promoted = next(m["spec"] for m in messages if m.get("type") == "auto_hook_found")
        assert is_valid_auto_hook_spec(promoted)
        assert "|eax|cp932" in promoted.lower(), f"Expected eax|cp932 promotion, got {promoted}"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        # Allow frida-agent-32.dll async FreeLibraryAndExitThread to finish before WoW64 process exit.
        time.sleep(0.4)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BYE"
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
            child.terminate()
            child.wait(timeout=3)
