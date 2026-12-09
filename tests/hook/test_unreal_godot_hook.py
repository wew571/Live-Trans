from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import frida

from core.hook.text_cleaner import clean_hook_event

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
UNREAL_JS = SCRIPTS_DIR / "unreal.js"
GODOT_JS = SCRIPTS_DIR / "godot.js"

IMAGE_BASE = 0x180000000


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


def _lea_rip(prefix_3b: bytes, instr_rva: int, target_rva: int) -> bytes:
    assert len(prefix_3b) == 3
    return prefix_3b + struct.pack("<i", target_rva - (instr_rva + 7))


def _call_rel32(instr_rva: int, target_rva: int) -> bytes:
    return b"\xe8" + struct.pack("<i", target_rva - (instr_rva + 5))


def _build_pe64_reflection_test_dll(
    dll_path: Path,
    func_slots: list[tuple[str, int, bytes | Callable[[dict[str, int], int, int], bytes]]],
    build_extra_rdata: Callable[[dict[str, int], int], tuple[bytes, list[int]]] | None = None,
) -> tuple[Path, dict[str, int], int]:
    """Build a valid x64 PE32+ DLL with custom .text code, .rdata tables, and DIR64 ASLR relocations."""
    assert struct.calcsize("P") == 8, "PE32+ test DLL builder requires 64-bit Python on Windows"

    # Layout .text (RVA 0x1000): DllMain at +0x00 (64 bytes), then each named function slot
    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 20) + b"\xc3"
    cur_text_off = 64
    func_rva_map: dict[str, int] = {}
    slot_offsets: list[tuple[str, int, int, bytes | Callable[[dict[str, int], int, int], bytes]]] = []
    for name, slot_size, builder in func_slots:
        aligned_slot = _align_up(max(slot_size, 32), 16)
        rva = 0x1000 + cur_text_off
        func_rva_map[name] = rva
        slot_offsets.append((name, cur_text_off, aligned_slot, builder))
        cur_text_off += aligned_slot

    text_vsize = cur_text_off
    text_vspan = _align_up(text_vsize, 0x1000)
    rdata_rva = 0x1000 + text_vspan

    # Pre-calculate export directory size in .rdata so extra_rdata_rva is exact before assembling .text
    sorted_exports = sorted((name, func_rva_map[name]) for name, _, _ in func_slots)
    num_exports = len(sorted_exports)
    eat_off = 40
    ent_off = eat_off + num_exports * 4
    eot_off = ent_off + num_exports * 4
    strings_off = eot_off + _align_up(num_exports * 2, 4)

    str_blob = bytearray()
    dll_name_rva = rdata_rva + strings_off + len(str_blob)
    str_blob.extend(dll_path.name.encode("ascii") + b"\x00")

    name_rvas: list[int] = []
    for sym_name, _rva in sorted_exports:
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
    eat_bytes = b"".join(struct.pack("<I", rva) for _name, rva in sorted_exports)
    ent_bytes = b"".join(struct.pack("<I", rva) for rva in name_rvas)
    eot_bytes = b"".join(struct.pack("<H", idx) for idx in range(num_exports)).ljust(
        strings_off - eot_off, b"\x00"
    )
    base_rdata = export_dir + eat_bytes + ent_bytes + eot_bytes + bytes(str_blob)
    extra_rdata_off = _align_up(len(base_rdata), 16)
    extra_rdata_rva = rdata_rva + extra_rdata_off

    extra_bytes = b""
    reloc_extra_offsets: list[int] = []
    if build_extra_rdata is not None:
        extra_bytes, reloc_extra_offsets = build_extra_rdata(func_rva_map, extra_rdata_rva)

    # Assemble .text now that func_rva_map and extra_rdata_rva are known
    text_buf = bytearray(dll_main.ljust(64, b"\xcc"))
    for name, expected_off, aligned_slot, builder in slot_offsets:
        assert len(text_buf) == expected_off
        fn_rva = 0x1000 + expected_off
        code = builder(func_rva_map, fn_rva, extra_rdata_rva) if callable(builder) else builder
        # Leave >= 4 trailing 0xCC int3 padding bytes between functions
        assert len(code) <= aligned_slot - 4, f"Function {name} code ({len(code)}B) exceeds slot ({aligned_slot - 4}B)"
        text_buf.extend(code.ljust(aligned_slot, b"\xcc"))

    text_raw_size = _align_up(len(text_buf), 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")

    rdata_payload = base_rdata.ljust(extra_rdata_off, b"\x00") + extra_bytes
    rdata_vsize = len(rdata_payload)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_raw = rdata_payload.ljust(rdata_raw_size, b"\x00")
    rdata_vspan = _align_up(rdata_vsize, 0x1000)

    # Build .reloc blocks (IMAGE_REL_BASED_DIR64 = 10)
    reloc_rva = rdata_rva + rdata_vspan
    if not reloc_extra_offsets:
        reloc_payload = struct.pack("<IIHH", 0x1000, 12, 0, 0)
    else:
        by_page: dict[int, list[int]] = {}
        for rel_off in sorted(reloc_extra_offsets):
            abs_rva = extra_rdata_rva + rel_off
            assert abs_rva % 8 == 0, f"Unaligned DIR64 relocation RVA: 0x{abs_rva:x}"
            page_rva = abs_rva & ~0xFFF
            in_page = abs_rva & 0xFFF
            by_page.setdefault(page_rva, []).append((10 << 12) | in_page)
        blocks = bytearray()
        for page_rva in sorted(by_page):
            entries = list(by_page[page_rva])
            if len(entries) % 2 == 1:
                entries.append(0)
            block_size = 8 + 2 * len(entries)
            blocks.extend(struct.pack("<II", page_rva, block_size))
            for entry in entries:
                blocks.extend(struct.pack("<H", entry))
        reloc_payload = bytes(blocks)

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
        IMAGE_BASE,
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
    dirs[0] = (rdata_rva, len(base_rdata))  # EXPORT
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
    dll_path.write_bytes(headers.ljust(size_of_headers, b"\x00") + text_raw + rdata_raw + reloc_raw)
    return dll_path, func_rva_map, extra_rdata_rva


def test_unreal_and_godot_scripts_use_only_frida17_compatible_apis() -> None:
    for js_path in (UNREAL_JS, GODOT_JS):
        assert js_path.is_file(), f"Missing engine adapter script: {js_path}"

    forbidden_patterns = [
        ("Module.findExportByName(non-null, ...)", re.compile(r"\bModule\.findExportByName\s*\(\s*(?!null\b)")),
        ("Module.getExportByName(...)", re.compile(r"\bModule\.getExportByName\s*\(")),
        ("Module.findBaseAddress(...)", re.compile(r"\bModule\.findBaseAddress\s*\(")),
        ("Module.getBaseAddress(...)", re.compile(r"\bModule\.getBaseAddress\s*\(")),
        ("Memory.read*(...)", re.compile(r"\bMemory\.read\w*\s*\(")),
        ("Memory.write*(...)", re.compile(r"\bMemory\.write\w*\s*\(")),
        ("autoSelect: true hijack", re.compile(r"\b(?:autoSelect|auto_select)\s*:\s*true\b")),
    ]

    for js_path in (UNREAL_JS, GODOT_JS):
        raw = js_path.read_text(encoding="utf-8")
        assert raw.strip(), f"Empty script: {js_path}"
        cleaned = _strip_js_comments(raw)
        for label, regex in forbidden_patterns:
            match = regex.search(cleaned)
            assert match is None, f"Forbidden pattern {label} found in {js_path.name}: {match.group(0)!r}"


def test_unreal_js_discovers_fnativefunctionlookup_table_and_reads_fstring_ftext(
    tmp_path: Path,
) -> None:
    """Verify Path B UHT FNativeFunctionLookup neighbor verification, preceding-byte check, FString/FText/FFrame reads, per-caller streams, and clean detach."""
    stub_noop = b"\x31\xc0" + (b"\x90" * 22) + b"\xc3"
    stub_umg_set_text = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"
    stub_on_set_text = b"\xb8\x02\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"
    stub_decoy_set_text = b"\xb8\x03\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"
    stub_conv_str_to_text = b"\xb8\x04\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"

    def _make_caller(target_name: str) -> Callable[[dict[str, int], int, int], bytes]:
        def _asm(fn_rvas: dict[str, int], my_rva: int, _extra_rva: int) -> bytes:
            # sub rsp, 0x28; call target; add rsp, 0x28; ret
            return (
                b"\x48\x83\xec\x28"
                + _call_rel32(my_rva + 4, fn_rvas[target_name])
                + b"\x48\x83\xc4\x28\xc3"
            )

        return _asm

    def _build_ue_rdata(fn_rvas: dict[str, int], base_rva: int) -> tuple[bytes, list[int]]:
        buf = bytearray(0x600)
        str_offsets: dict[str, int] = {}
        cursor = 0
        for lit in (
            "GetText",
            "SetColorAndOpacity",
            "OnSetText",
            "SetText",
            "OtherMethod",
            "RefreshLayout",
            "Conv_TextToString",
            "Conv_StringToText",
        ):
            str_offsets[lit] = cursor
            raw = lit.encode("ascii") + b"\x00"
            buf[cursor : cursor + len(raw)] = raw
            cursor += len(raw)

        relocs: list[int] = []

        def _put_lookup_table(table_off: int, entries: list[tuple[str, str]]) -> None:
            off = table_off
            for lit_name, fn_name in entries:
                str_rva = base_rva + str_offsets[lit_name]
                fn_rva = fn_rvas[fn_name]
                struct.pack_into("<QQ", buf, off, IMAGE_BASE + str_rva, IMAGE_BASE + fn_rva)
                relocs.append(off)
                relocs.append(off + 8)
                off += 16

        # Table 1 (+0x100): Real UMG UTextBlock FNativeFunctionLookup table (including OnSetText trap!)
        _put_lookup_table(
            0x100,
            [
                ("GetText", "fn_umg_get_text"),
                ("SetColorAndOpacity", "fn_umg_set_color"),
                ("OnSetText", "fn_on_set_text"),
                ("SetText", "fn_umg_set_text"),
            ],
        )

        # Table 2 (+0x240): Kismet UKismetTextLibrary FNativeFunctionLookup table
        _put_lookup_table(
            0x240,
            [
                ("Conv_TextToString", "fn_kismet_text_to_str"),
                ("Conv_StringToText", "fn_kismet_str_to_text"),
            ],
        )

        # Table 3 (+0x480): Far-away non-UMG decoy table (>= 35 slots away from UMG table, zero UMG neighbors)
        _put_lookup_table(
            0x480,
            [
                ("OtherMethod", "fn_decoy_other"),
                ("RefreshLayout", "fn_decoy_other"),
                ("SetText", "fn_decoy_set_text"),
            ],
        )

        return bytes(buf), relocs

    ue_dll, _, _ = _build_pe64_reflection_test_dll(
        tmp_path / "ue_shipping_mock.dll",
        [
            ("fn_umg_get_text", 48, stub_noop),
            ("fn_umg_set_color", 48, stub_noop),
            ("fn_umg_set_text", 48, stub_umg_set_text),
            ("fn_on_set_text", 48, stub_on_set_text),
            ("fn_decoy_other", 48, stub_noop),
            ("fn_decoy_set_text", 48, stub_decoy_set_text),
            ("fn_kismet_text_to_str", 48, stub_noop),
            ("fn_kismet_str_to_text", 48, stub_conv_str_to_text),
            ("call_dialogue_widget", 48, _make_caller("fn_umg_set_text")),
            ("call_speaker_widget", 48, _make_caller("fn_umg_set_text")),
            ("call_decoy_widget", 48, _make_caller("fn_decoy_set_text")),
            ("call_onsettext_trap", 48, _make_caller("fn_on_set_text")),
            ("call_kismet_conv", 48, _make_caller("fn_kismet_str_to_text")),
        ],
        build_extra_rdata=_build_ue_rdata,
    )

    test_cfg = json.dumps({"targetModule": ue_dll.name})
    bundle_src = (
        f"globalThis.__MGL_UNREAL_TEST_CONFIG = {test_cfg};\n"
        + RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + UNREAL_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import sys
import time

class FString(ctypes.Structure):
    _fields_ = [
        ("Data", ctypes.c_void_p),
        ("ArrayNum", ctypes.c_int32),
        ("ArrayMax", ctypes.c_int32),
    ]

class FakeITextData(ctypes.Structure):
    _fields_ = [
        ("VTable", ctypes.c_void_p),
        ("Flags0", ctypes.c_uint64),
        ("Flags1", ctypes.c_uint64),
        ("DisplayString", FString),  # +0x18 inside ITextData
    ]

class FText(ctypes.Structure):
    _fields_ = [
        ("TextData", ctypes.c_void_p),
        ("SharedRefCtrl", ctypes.c_void_p),
        ("Flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]

class FFrame(ctypes.Structure):
    _fields_ = [
        ("VTable", ctypes.c_void_p),      # +0x00
        ("Node", ctypes.c_void_p),        # +0x08
        ("Object", ctypes.c_void_p),      # +0x10
        ("Code", ctypes.c_void_p),        # +0x18
        ("Locals", ctypes.c_void_p),      # +0x20 (x64 Stack.Locals)
    ]

class FakeSharedPtrITextData(ctypes.Structure):
    _fields_ = [
        ("VTable", ctypes.c_void_p),
        ("LocalizedStringPtr", ctypes.c_void_p),  # UE4 TSharedPtr<FString> at +0x08
        ("RefCtrl", ctypes.c_void_p),
    ]

class FFramePadded(ctypes.Structure):
    _fields_ = [
        ("VTable", ctypes.c_void_p),      # +0x00
        ("OutputFlags", ctypes.c_uint64), # +0x08 (padded FOutputDevice)
        ("Node", ctypes.c_void_p),        # +0x10
        ("Object", ctypes.c_void_p),      # +0x18
        ("Code", ctypes.c_void_p),        # +0x20 (points to bytecode bytes)
        ("Locals", ctypes.c_void_p),      # +0x28 (x64 padded Stack.Locals)
    ]

keepalive = []

def make_fstring(s: str) -> FString:
    raw = s.encode("utf-16-le") + b"\\x00\\x00"
    buf = ctypes.create_string_buffer(raw, len(raw))
    keepalive.append(buf)
    fs = FString()
    fs.Data = ctypes.addressof(buf)
    fs.ArrayNum = len(s) + 1
    fs.ArrayMax = len(s) + 8
    keepalive.append(fs)
    return fs

def make_ftext(s: str) -> FText:
    td = FakeITextData()
    td.VTable = 0x12340000
    td.Flags0 = 0
    td.Flags1 = 0
    td.DisplayString = make_fstring(s)
    keepalive.append(td)
    ft = FText()
    ft.TextData = ctypes.addressof(td)
    ft.SharedRefCtrl = 0
    ft.Flags = 0
    keepalive.append(ft)
    return ft

def make_fframe_with_ftext(s: str) -> FFrame:
    ft = make_ftext(s)
    frame = FFrame()
    frame.VTable = 0
    frame.Node = 0
    frame.Object = 0
    frame.Code = 0
    frame.Locals = ctypes.addressof(ft)
    keepalive.append(frame)
    return frame

def make_padded_fframe_with_shared_ftext(s: str) -> FFramePadded:
    fs = make_fstring(s)
    td = FakeSharedPtrITextData()
    td.VTable = 0x56780000
    td.LocalizedStringPtr = ctypes.addressof(fs)
    td.RefCtrl = 0
    keepalive.append(td)
    ft = FText()
    ft.TextData = ctypes.addressof(td)
    ft.SharedRefCtrl = 0
    ft.Flags = 0
    keepalive.append(ft)
    bytecode = ctypes.create_string_buffer(b"\\x1f\\x24\\x0b\\x00\\x00\\x00\\x00\\x00", 8)
    keepalive.append(bytecode)
    frame = FFramePadded()
    frame.VTable = 0
    frame.OutputFlags = 1
    frame.Node = 0
    frame.Object = 0
    frame.Code = ctypes.addressof(bytecode)
    frame.Locals = ctypes.addressof(ft)
    keepalive.append(frame)
    return frame

ue = ctypes.CDLL({str(ue_dll)!r})
for fn_name in (
    "call_dialogue_widget",
    "call_speaker_widget",
    "call_decoy_widget",
    "call_onsettext_trap",
    "call_kismet_conv",
):
    fn = getattr(ue, fn_name)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

# 1. Traps that MUST NOT fire: decoy SetText (no UMG neighbors) and OnSetText (preceding ident char)
decoy_ft = make_ftext("DECOY_NON_UMG_TEXT")
ue.call_decoy_widget(ctypes.c_void_p(0x9001), ctypes.byref(decoy_ft), None)

trap_ft = make_ftext("TRAP_ONSETTEXT_DELEGATE")
ue.call_onsettext_trap(ctypes.c_void_p(0x9002), ctypes.byref(trap_ft), None)

# 2. Speaker nameplate widget called via Blueprint FFrame (Stack.Locals at +0x20 -> FText)
spk_frame = make_fframe_with_ftext("アトリ")
ue.call_speaker_widget(ctypes.c_void_p(0xA001), ctypes.byref(spk_frame), None)

# 3. Dialogue widget called via C++ SetText(this, const FText&) with progressive rich-text typewriter frames
for prefix in (
    "<color=#ffdd88>「お</color>",
    "<color=#ffdd88>「おは</color>",
    "<color=#ffdd88>「おはよう！」</color>",
):
    dlg_ft = make_ftext(prefix)
    ue.call_dialogue_widget(ctypes.c_void_p(0xB002), ctypes.byref(dlg_ft), None)
    time.sleep(0.015)

# 4. Kismet Conv_StringToText(outResult, const FString&)
kismet_fs = make_fstring("高性能ですから！")
out_dummy = FText()
ue.call_kismet_conv(ctypes.byref(out_dummy), ctypes.byref(kismet_fs), None)

time.sleep(0.18)

# 5. UE4/UE5 padded FFrame (+0x28 Locals with active +0x20 Code bytecode) + TSharedPtr<FString> ITextData
padded_frame = make_padded_fframe_with_shared_ftext("「今日もいい天気ですね！」")
ue.call_dialogue_widget(ctypes.c_void_p(0xB003), ctypes.byref(padded_frame), None)

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "POST_DISPOSE"

# After dispose(), calling hooked UMG SetText must emit nothing and must not crash
after_ft = make_ftext("「切断後のテキスト」")
ue.call_dialogue_widget(ctypes.c_void_p(0xB002), ctypes.byref(after_ft), None)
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
        time.sleep(0.20)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        cleaned_events = [clean_hook_event(ev, engine_id="unreal") for ev in captured]
        assert all(ce is not None for ce in cleaned_events), f"Unexpected None cleaned event in {captured}"
        valid_cleaned = [ce for ce in cleaned_events if ce is not None]

        texts = [ce.text for ce in valid_cleaned]
        assert "DECOY_NON_UMG_TEXT" not in texts
        assert "TRAP_ONSETTEXT_DELEGATE" not in texts
        assert texts == ["アトリ", "「おはよう！」", "高性能ですから！", "「今日もいい天気ですね！」"]

        for ce in valid_cleaned:
            assert ce.stream.startswith("unreal:umg_text|")
            assert ce.auto_select is False

        # Speaker widget caller and dialogue widget caller MUST be split onto distinct stream IDs
        speaker_ev, dialogue_ev, kismet_ev, dialogue_ev2 = valid_cleaned
        assert speaker_ev.stream != dialogue_ev.stream
        assert dialogue_ev.stream != kismet_ev.stream
        assert dialogue_ev.stream == dialogue_ev2.stream

        # Verify clean detach on dispose()
        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("POST_DISPOSE\n")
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


def test_unreal_js_path_a_hooks_modular_umg_dll_exports(tmp_path: Path) -> None:
    """Verify Path A hooks mangled UTextBlock::SetText & FText::FromString exports on modular UE DLLs."""
    stub_fn = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"

    def _make_caller(target_name: str) -> Callable[[dict[str, int], int, int], bytes]:
        def _asm(fn_rvas: dict[str, int], my_rva: int, _extra_rva: int) -> bytes:
            return (
                b"\x48\x83\xec\x28"
                + _call_rel32(my_rva + 4, fn_rvas[target_name])
                + b"\x48\x83\xc4\x28\xc3"
            )

        return _asm

    mangled_set_text = "?SetText@UTextBlock@@UEAAXVFText@@@Z"
    mangled_from_str = "?FromString@FText@@SA?AV1@AEBVFString@@@Z"

    umg_dll, _, _ = _build_pe64_reflection_test_dll(
        tmp_path / "UnrealEditor-UMG.dll",
        [
            (mangled_set_text, 48, stub_fn),
            (mangled_from_str, 48, stub_fn),
            ("call_modular_set_text", 48, _make_caller(mangled_set_text)),
            ("call_modular_from_string", 48, _make_caller(mangled_from_str)),
        ],
    )

    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + UNREAL_JS.read_text(encoding="utf-8")

    child_script = f"""
import ctypes
import sys

class FString(ctypes.Structure):
    _fields_ = [
        ("Data", ctypes.c_void_p),
        ("ArrayNum", ctypes.c_int32),
        ("ArrayMax", ctypes.c_int32),
    ]

keepalive = []

def make_fstring(s: str) -> FString:
    raw = s.encode("utf-16-le") + b"\\x00\\x00"
    buf = ctypes.create_string_buffer(raw, len(raw))
    keepalive.append(buf)
    fs = FString()
    fs.Data = ctypes.addressof(buf)
    fs.ArrayNum = len(s) + 1
    fs.ArrayMax = len(s) + 4
    keepalive.append(fs)
    return fs

umg = ctypes.CDLL({str(umg_dll)!r})
umg.call_modular_set_text.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
umg.call_modular_set_text.restype = ctypes.c_int
umg.call_modular_from_string.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
umg.call_modular_from_string.restype = ctypes.c_int

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

fs1 = make_fstring("<b>夏生</b>")
umg.call_modular_set_text(ctypes.c_void_p(0x1001), ctypes.byref(fs1))

fs2 = make_fstring("「地球を救うんです！」")
umg.call_modular_from_string(ctypes.c_void_p(0x2002), ctypes.byref(fs2))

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
        assert _wait_for_count(events, lock, 2, timeout=3.0), f"Expected 2 events, got {events}, errors={errors}"

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        cleaned = [clean_hook_event(ev, engine_id="unreal") for ev in captured]
        assert [ce.text for ce in cleaned if ce is not None] == ["夏生", "「地球を救うんです！」"]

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


def test_godot_js_decodes_utf32le_cowdata_godot4_and_utf16le_cowdata_godot3(
    tmp_path: Path,
) -> None:
    """Verify ClassDB::_bind_methods RIP-relative LEA xref discovery, Godot 4 UTF-32LE CowData<char32_t>, Godot 3 UTF-16LE CowData<wchar_t>, BBCode stripping, and clean detach."""
    stub_label_set_text = b"\xb8\x10\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"
    stub_rich_append_text = b"\xb8\x11\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"
    stub_button_decoy_set_text = b"\xb8\x12\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"
    stub_item_set_text = b"\xb8\x13\x00\x00\x00" + (b"\x90" * 19) + b"\xc3"
    stub_classdb_bind = b"\x31\xc0\xc3"

    str_offsets: dict[str, int] = {}

    def _build_godot_rdata(_fn_rvas: dict[str, int], _base_rva: int) -> tuple[bytes, list[int]]:
        buf = bytearray(0x200)
        cursor = 0
        for lit in (
            "item_set_text",
            "set_text",
            "append_text",
            "autowrap_mode",
            "bbcode_enabled",
            "flat",
        ):
            str_offsets[lit] = cursor
            raw = lit.encode("ascii") + b"\x00"
            buf[cursor : cursor + len(raw)] = raw
            cursor += len(raw)
        return bytes(buf), []

    def _asm_label_bind_methods(fn_rvas: dict[str, int], my_rva: int, extra_rva: int) -> bytes:
        # Mimic Label::_bind_methods() with LEA rdx, "set_text"; LEA rcx, &Label::set_text; CALL bind;
        # plus "item_set_text" substring trap and "autowrap_mode" Label property anchor
        out = bytearray()
        out.extend(_lea_rip(b"\x48\x8d\x15", my_rva + len(out), extra_rva + str_offsets["set_text"]))
        out.extend(_lea_rip(b"\x48\x8d\x0d", my_rva + len(out), fn_rvas["fn_label_set_text"]))
        out.extend(_call_rel32(my_rva + len(out), fn_rvas["fn_classdb_bind"]))
        out.extend(_lea_rip(b"\x48\x8d\x15", my_rva + len(out), extra_rva + str_offsets["item_set_text"]))
        out.extend(_lea_rip(b"\x48\x8d\x0d", my_rva + len(out), fn_rvas["fn_item_set_text"]))
        out.extend(_call_rel32(my_rva + len(out), fn_rvas["fn_classdb_bind"]))
        out.extend(_lea_rip(b"\x4c\x8d\x05", my_rva + len(out), extra_rva + str_offsets["autowrap_mode"]))
        out.append(0xC3)
        return bytes(out)

    def _asm_richtext_bind_methods(fn_rvas: dict[str, int], my_rva: int, extra_rva: int) -> bytes:
        # Mimic RichTextLabel::_bind_methods() with LEA rdx, "append_text"; LEA rcx, &RichTextLabel::append_text;
        # plus "bbcode_enabled" RichTextLabel property anchor
        out = bytearray()
        out.extend(_lea_rip(b"\x48\x8d\x15", my_rva + len(out), extra_rva + str_offsets["append_text"]))
        out.extend(_lea_rip(b"\x48\x8d\x0d", my_rva + len(out), fn_rvas["fn_rich_append_text"]))
        out.extend(_call_rel32(my_rva + len(out), fn_rvas["fn_classdb_bind"]))
        out.extend(_lea_rip(b"\x4c\x8d\x0d", my_rva + len(out), extra_rva + str_offsets["bbcode_enabled"]))
        out.append(0xC3)
        return bytes(out)

    def _asm_button_decoy_bind_methods(fn_rvas: dict[str, int], my_rva: int, extra_rva: int) -> bytes:
        # Mimic Button::_bind_methods() with "set_text" + "flat" (NO Label / RichTextLabel property anchor!)
        out = bytearray()
        out.extend(_lea_rip(b"\x48\x8d\x15", my_rva + len(out), extra_rva + str_offsets["set_text"]))
        out.extend(_lea_rip(b"\x48\x8d\x0d", my_rva + len(out), fn_rvas["fn_button_decoy_set_text"]))
        out.extend(_call_rel32(my_rva + len(out), fn_rvas["fn_classdb_bind"]))
        out.extend(_lea_rip(b"\x48\x8d\x15", my_rva + len(out), extra_rva + str_offsets["flat"]))
        out.append(0xC3)
        return bytes(out)

    def _make_caller(target_name: str) -> Callable[[dict[str, int], int, int], bytes]:
        def _asm(fn_rvas: dict[str, int], my_rva: int, _extra_rva: int) -> bytes:
            return (
                b"\x48\x83\xec\x28"
                + _call_rel32(my_rva + 4, fn_rvas[target_name])
                + b"\x48\x83\xc4\x28\xc3"
            )

        return _asm

    godot_dll, _, _ = _build_pe64_reflection_test_dll(
        tmp_path / "godot_template_mock.dll",
        [
            ("fn_classdb_bind", 32, stub_classdb_bind),
            ("fn_label_set_text", 48, stub_label_set_text),
            ("fn_rich_append_text", 48, stub_rich_append_text),
            ("fn_button_decoy_set_text", 48, stub_button_decoy_set_text),
            ("fn_item_set_text", 48, stub_item_set_text),
            ("Label_bind_methods", 96, _asm_label_bind_methods),
            ("RichTextLabel_bind_methods", 80, _asm_richtext_bind_methods),
            ("Button_bind_methods", 80, _asm_button_decoy_bind_methods),
            ("call_speaker_label", 48, _make_caller("fn_label_set_text")),
            ("call_dialogue_richtext", 48, _make_caller("fn_rich_append_text")),
            ("call_button_decoy", 48, _make_caller("fn_button_decoy_set_text")),
            ("call_item_trap", 48, _make_caller("fn_item_set_text")),
        ],
        build_extra_rdata=_build_godot_rdata,
    )

    test_cfg = json.dumps({"targetModule": godot_dll.name})
    bundle_src = (
        f"globalThis.__MGL_GODOT_TEST_CONFIG = {test_cfg};\n"
        + RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + GODOT_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import struct
import sys
import time

class GodotString(ctypes.Structure):
    _fields_ = [("_cowdata_ptr", ctypes.c_void_p)]

keepalive = []

def make_godot4_utf32_string(s: str) -> GodotString:
    # Godot 4 CowData<char32_t>: [uint64 refc][uint64 size][char32_t codepoints...][0x00000000]
    body = s.encode("utf-32-le") + b"\\x00\\x00\\x00\\x00"
    char_count_with_nul = len(body) // 4
    header = struct.pack("<QQ", 1, char_count_with_nul)
    buf = ctypes.create_string_buffer(header + body, len(header) + len(body))
    keepalive.append(buf)
    gs = GodotString()
    gs._cowdata_ptr = ctypes.addressof(buf) + 16
    keepalive.append(gs)
    return gs

def make_godot3_utf16_string(s: str) -> GodotString:
    # Godot 3 CowData<wchar_t>: [uint32 refc][uint32 size][wchar_t code_units...][0x0000]
    body = s.encode("utf-16-le") + b"\\x00\\x00"
    unit_count_with_nul = len(body) // 2
    header = struct.pack("<II", 1, unit_count_with_nul)
    buf = ctypes.create_string_buffer(header + body, len(header) + len(body))
    keepalive.append(buf)
    gs = GodotString()
    gs._cowdata_ptr = ctypes.addressof(buf) + 8
    keepalive.append(gs)
    return gs

gd = ctypes.CDLL({str(godot_dll)!r})
for fn_name in (
    "call_speaker_label",
    "call_dialogue_richtext",
    "call_button_decoy",
    "call_item_trap",
):
    fn = getattr(gd, fn_name)
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(GodotString)]
    fn.restype = ctypes.c_int

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

# 1. Decoys that MUST NOT fire (Button::set_text without Label anchor, and item_set_text substring trap)
decoy_s1 = make_godot4_utf32_string("BUTTON_DECOY_TEXT")
gd.call_button_decoy(ctypes.c_void_p(0x3001), ctypes.byref(decoy_s1))

decoy_s2 = make_godot4_utf32_string("ITEM_TRAP_TEXT")
gd.call_item_trap(ctypes.c_void_p(0x3002), ctypes.byref(decoy_s2))

# 2. Godot 3 UTF-16LE CowData<wchar_t> passed to Label::set_text
g3_speaker = make_godot3_utf16_string("アトリ")
gd.call_speaker_label(ctypes.c_void_p(0x4001), ctypes.byref(g3_speaker))

# 3. Godot 4 UTF-32LE CowData<char32_t> progressive BBCode typewriter frames passed to RichTextLabel::append_text
for g4_prefix in (
    "[color=yellow]「お[/color]",
    "[color=yellow]「おは[/color]",
    "[color=yellow]「おはよう！」[/color]",
):
    g4_dialogue = make_godot4_utf32_string(g4_prefix)
    gd.call_dialogue_richtext(ctypes.c_void_p(0x5001), ctypes.byref(g4_dialogue))
    time.sleep(0.015)

time.sleep(0.18)

# 4. Godot 4 UTF-32LE with Vietnamese diacritics + non-BMP emoji + BBCode wave
g4_vi = make_godot4_utf32_string("[wave amp=30]Xin chào thế giới! 🌟[/wave]")
gd.call_dialogue_richtext(ctypes.c_void_p(0x5002), ctypes.byref(g4_vi))

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "POST_DISPOSE"

after_s = make_godot4_utf32_string("「切断後」")
gd.call_dialogue_richtext(ctypes.c_void_p(0x5001), ctypes.byref(after_s))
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
        time.sleep(0.20)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        assert len(captured) == 3, f"Expected 3 events, got {captured}"

        raw_g3, raw_g4_jp, raw_g4_vi = captured
        assert raw_g3["encoding"] == "utf-16-le"
        assert raw_g3["stream"].startswith("godot:label|")
        assert raw_g4_jp["encoding"] == "utf-32-le"
        assert raw_g4_jp["rawHex"]
        assert raw_g4_jp["stream"].startswith("godot:rich_text|")
        assert raw_g4_vi["encoding"] == "utf-32-le"
        assert raw_g4_vi["stream"].startswith("godot:rich_text|")

        c_g3 = clean_hook_event(raw_g3, engine_id="godot")
        c_g4_jp = clean_hook_event(raw_g4_jp, engine_id="godot")
        c_g4_vi = clean_hook_event(raw_g4_vi, engine_id="godot")

        assert c_g3 is not None and c_g4_jp is not None and c_g4_vi is not None
        assert c_g3.text == "アトリ"
        assert c_g3.auto_select is False
        assert c_g4_jp.text == "「おはよう！」"
        assert c_g4_jp.auto_select is False
        assert c_g4_vi.text == "Xin chào thế giới! 🌟"
        assert c_g4_vi.auto_select is False

        # Verify clean detach on dispose()
        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("POST_DISPOSE\n")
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


def test_godot_js_path_a_hooks_gdextension_string_exports(tmp_path: Path) -> None:
    """Verify Path A hooks gdextension_interface_string_new_with_utf32_chars and _utf8_chars_and_len."""
    stub_fn = b"\x31\xc0" + (b"\x90" * 20) + b"\xc3"

    def _make_caller(target_name: str) -> Callable[[dict[str, int], int, int], bytes]:
        def _asm(fn_rvas: dict[str, int], my_rva: int, _extra_rva: int) -> bytes:
            return (
                b"\x48\x83\xec\x28"
                + _call_rel32(my_rva + 4, fn_rvas[target_name])
                + b"\x48\x83\xc4\x28\xc3"
            )

        return _asm

    gdext_dll, _, _ = _build_pe64_reflection_test_dll(
        tmp_path / "godot_gdext_mock.dll",
        [
            ("gdextension_interface_string_new_with_utf32_chars", 48, stub_fn),
            ("gdextension_interface_string_new_with_utf8_chars_and_len", 48, stub_fn),
            ("call_gdext_u32", 48, _make_caller("gdextension_interface_string_new_with_utf32_chars")),
            ("call_gdext_u8_len", 48, _make_caller("gdextension_interface_string_new_with_utf8_chars_and_len")),
        ],
    )

    test_cfg = json.dumps({"targetModule": gdext_dll.name})
    bundle_src = (
        f"globalThis.__MGL_GODOT_TEST_CONFIG = {test_cfg};\n"
        + RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + GODOT_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import sys

gd = ctypes.CDLL({str(gdext_dll)!r})
gd.call_gdext_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
gd.call_gdext_u32.restype = ctypes.c_int
gd.call_gdext_u8_len.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
gd.call_gdext_u8_len.restype = ctypes.c_int

sys.stdout.write("READY\\n")
sys.stdout.flush()
assert sys.stdin.readline().strip() == "GO"

u32_raw = "[b]「また明日ね！」[/b]".encode("utf-32-le") + b"\\x00\\x00\\x00\\x00"
u32_buf = ctypes.create_string_buffer(u32_raw, len(u32_raw))
gd.call_gdext_u32(ctypes.c_void_p(0x7001), ctypes.addressof(u32_buf))

u8_body = "セーブしました。".encode("utf-8")
u8_trailing = u8_body + "TRAILING_IGNORED".encode("utf-8")
u8_buf = ctypes.create_string_buffer(u8_trailing, len(u8_trailing))
gd.call_gdext_u8_len(ctypes.c_void_p(0x7002), ctypes.addressof(u8_buf), len(u8_body))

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
        assert _wait_for_count(events, lock, 2, timeout=3.0), f"Expected 2 events, got {events}, errors={errors}"

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        cleaned = [clean_hook_event(ev, engine_id="godot") for ev in captured]
        assert [ce.text for ce in cleaned if ce is not None] == ["「また明日ね！」", "セーブしました。"]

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
