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
UNITY_JS = SCRIPTS_DIR / "unity.js"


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


def _build_pe64_unity_test_dll(
    dll_path: Path,
    *,
    slot_exports: list[str],
    target_exports: list[str],
    caller_exports: list[str],
) -> Path:
    """Build a valid PE32+ (x64) test DLL with slot-dispatched C-API exports, hookable targets, and distinct caller stubs."""
    assert struct.calcsize("P") == 8, "PE32+ test DLL builder requires 64-bit Python on Windows"

    slot_index = {name: idx for idx, name in enumerate(slot_exports)}
    target_set = set(target_exports)
    caller_set = set(caller_exports)

    all_names = sorted(
        ["set_slot", *slot_exports, *target_exports, *caller_exports],
        key=lambda s: s.encode("ascii"),
    )
    assert len(all_names) == 1 + len(slot_exports) + len(target_exports) + len(caller_exports)

    num_exports = len(all_names)
    text_vsize = 64 * (1 + num_exports)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_vspan = _align_up(text_vsize, 0x1000)

    rdata_rva = 0x1000 + text_vspan
    eat_off = 40
    ent_off = eat_off + num_exports * 4
    eot_off = ent_off + num_exports * 4
    strings_off = eot_off + _align_up(num_exports * 2, 4)

    str_blob = bytearray()
    dll_name_rva = rdata_rva + strings_off + len(str_blob)
    str_blob.extend(dll_path.name.encode("ascii") + b"\x00")

    name_rvas: list[int] = []
    for sym_name in all_names:
        name_rvas.append(rdata_rva + strings_off + len(str_blob))
        str_blob.extend(sym_name.encode("ascii") + b"\x00")

    rdata_vsize = strings_off + len(str_blob)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_vspan = _align_up(rdata_vsize, 0x1000)

    data_rva = rdata_rva + rdata_vspan
    data_vsize = max(8, len(slot_exports) * 8)
    data_raw_size = _align_up(data_vsize, 0x200)
    data_raw = b"\x00" * data_raw_size
    data_vspan = _align_up(data_vsize, 0x1000)

    reloc_rva = data_rva + data_vspan
    reloc_payload = struct.pack("<IIHH", 0x1000, 12, 0, 0)
    reloc_vsize = len(reloc_payload)
    reloc_raw_size = _align_up(reloc_vsize, 0x200)
    reloc_raw = reloc_payload.ljust(reloc_raw_size, b"\x00")
    reloc_vspan = _align_up(reloc_vsize, 0x1000)

    # Assemble .text now that data_rva is fixed
    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 20) + b"\xc3"
    text_buf = bytearray(dll_main.ljust(64, b"\xcc"))
    func_rvas: list[int] = []

    for sym_name in all_names:
        func_rva = 0x1000 + len(text_buf)
        func_rvas.append(func_rva)
        if sym_name == "set_slot":
            # set_slot(uint32_t idx [ecx], void* fn [rdx]) -> data_table[idx] = fn
            disp = data_rva - (func_rva + 9)
            code = b"\x89\xc9\x48\x8d\x05" + struct.pack("<i", disp) + b"\x48\x89\x14\xc8\xc3"
        elif sym_name in slot_index:
            slot_rva = data_rva + slot_index[sym_name] * 8
            disp = slot_rva - (func_rva + 6)
            code = b"\xff\x25" + struct.pack("<i", disp)
        elif sym_name in target_set:
            # Hookable set_text(this_ptr [rcx], str_ptr [rdx]) -> returns str_ptr
            code = b"\x48\x89\xd0" + (b"\x90" * 28) + b"\xc3"
        elif sym_name in caller_set:
            # caller_stub(fn_ptr [rcx], widget_this [rdx], str_ptr [r8]) -> fn_ptr(widget_this, str_ptr)
            code = (
                b"\x48\x83\xec\x28"  # sub rsp, 0x28
                b"\x48\x89\xc8"  # mov rax, rcx
                b"\x48\x89\xd1"  # mov rcx, rdx
                b"\x4c\x89\xc2"  # mov rdx, r8
                b"\xff\xd0"  # call rax
                b"\x48\x83\xc4\x28"  # add rsp, 0x28
                b"\xc3"  # ret
            )
        else:
            raise AssertionError(f"Unhandled symbol {sym_name}")

        assert len(code) <= 64
        text_buf.extend(code.ljust(64, b"\xcc"))

    assert len(text_buf) == text_vsize
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")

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
    assert len(rdata_payload) == rdata_vsize
    rdata_raw = rdata_payload.ljust(rdata_raw_size, b"\x00")

    size_of_headers = 0x200
    text_file_ptr = size_of_headers
    rdata_file_ptr = text_file_ptr + text_raw_size
    data_file_ptr = rdata_file_ptr + rdata_raw_size
    reloc_file_ptr = data_file_ptr + data_raw_size
    size_of_image = reloc_rva + reloc_vspan

    dos_header = bytearray(0x40)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<I", dos_header, 0x3C, 0x40)

    file_header = struct.pack(
        "<HHIIIHH",
        0x8664,
        4,  # 4 sections: .text, .rdata, .data, .reloc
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
        rdata_raw_size + data_raw_size + reloc_raw_size,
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
    sec_data = struct.pack(
        "<8sIIIIIIHHI",
        b".data\x00\x00\x00",
        data_vsize,
        data_rva,
        data_raw_size,
        data_file_ptr,
        0,
        0,
        0,
        0,
        0xC0000040,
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
        + sec_data
        + sec_reloc
    )
    assert len(headers) <= size_of_headers
    pe_bytes = (
        headers.ljust(size_of_headers, b"\x00")
        + text_raw
        + rdata_raw
        + data_raw
        + reloc_raw
    )
    dll_path.write_bytes(pe_bytes)
    return dll_path


def test_unity_script_uses_only_frida17_compatible_apis() -> None:
    assert UNITY_JS.is_file(), f"Missing Unity adapter script: {UNITY_JS}"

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

    raw = UNITY_JS.read_text(encoding="utf-8")
    assert raw.strip(), f"Empty script: {UNITY_JS}"
    cleaned = _strip_js_comments(raw)
    for label, regex in forbidden_patterns:
        match = regex.search(cleaned)
        assert (
            match is None
        ), f"Forbidden Frida <17 API {label} found in {UNITY_JS.name}: {match.group(0)!r}"


def test_unity_il2cpp_discovers_methods_coalesces_typewriter_and_splits_caller_streams(
    tmp_path: Path,
) -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert UNITY_JS.is_file(), f"Missing {UNITY_JS}"

    il2cpp_slots = [
        "il2cpp_domain_get",
        "il2cpp_thread_attach",
        "il2cpp_domain_get_assemblies",
        "il2cpp_assembly_get_image",
        "il2cpp_class_from_name",
        "il2cpp_class_get_method_from_name",
    ]
    game_assembly = _build_pe64_unity_test_dll(
        tmp_path / "GameAssembly.dll",
        slot_exports=il2cpp_slots,
        target_exports=["native_tmp_set_text", "native_ui_set_text"],
        caller_exports=["caller_hud", "caller_speaker", "caller_dialogue"],
    )

    sanity_handle = ctypes.WinDLL(str(game_assembly))
    ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(sanity_handle._handle))

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + UNITY_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import struct
import sys
import time

dll = ctypes.CDLL({str(game_assembly)!r})
kernel32 = ctypes.windll.kernel32
kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
kernel32.GetProcAddress.restype = ctypes.c_void_p

h_mod = kernel32.GetModuleHandleW("GameAssembly.dll")
assert h_mod, "Failed to get GameAssembly.dll handle"

addr_tmp_set_text = kernel32.GetProcAddress(h_mod, b"native_tmp_set_text")
addr_ui_set_text = kernel32.GetProcAddress(h_mod, b"native_ui_set_text")
assert addr_tmp_set_text and addr_ui_set_text

dll.set_slot.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
dll.set_slot.restype = None

CALLER_FN = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
caller_hud = CALLER_FN(kernel32.GetProcAddress(h_mod, b"caller_hud"))
caller_speaker = CALLER_FN(kernel32.GetProcAddress(h_mod, b"caller_speaker"))
caller_dialogue = CALLER_FN(kernel32.GetProcAddress(h_mod, b"caller_dialogue"))

keep_alive = []

def alloc_ptr_struct(raw_bytes: bytes) -> int:
    buf = ctypes.create_string_buffer(raw_bytes)
    keep_alive.append(buf)
    return ctypes.addressof(buf)

def make_il2cpp_string(text: str, override_len: int | None = None) -> int:
    u16 = text.encode("utf-16-le")
    char_len = (len(u16) // 2) if override_len is None else override_len
    payload = struct.pack("<QQi", 0x77001100, 0, char_len) + u16 + b"\\x00\\x00"
    return alloc_ptr_struct(payload)

DOMAIN_PTR = 0x50001000
ASM_TMP = 0x50002001
ASM_UI = 0x50002002
IMG_TMP = 0x50003001
IMG_UI = 0x50003002
CLS_TMP_BASE = 0x50004001
CLS_TMP_UGUI = 0x50004002
CLS_UI_TEXT = 0x50004003

# MethodInfo struct: offset 0 is Il2CppMethodPointer
method_info_tmp = alloc_ptr_struct(struct.pack("<QQ", addr_tmp_set_text, 0))
# TextMeshProUGUI inherits the exact same native methodPointer to verify hook deduplication
method_info_tmp_ugui = alloc_ptr_struct(struct.pack("<QQ", addr_tmp_set_text, 0))
method_info_ui = alloc_ptr_struct(struct.pack("<QQ", addr_ui_set_text, 0))
assemblies_array = alloc_ptr_struct(struct.pack("<QQ", ASM_TMP, ASM_UI))

FN_DOMAIN_GET = ctypes.CFUNCTYPE(ctypes.c_void_p)
FN_THREAD_ATTACH = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
FN_GET_ASSEMBLIES = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t))
FN_GET_IMAGE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
FN_CLASS_FROM_NAME = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p)
FN_METHOD_FROM_NAME = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int)

@FN_DOMAIN_GET
def py_domain_get():
    return DOMAIN_PTR

@FN_THREAD_ATTACH
def py_thread_attach(domain):
    return 0x50009999 if domain == DOMAIN_PTR else 0

@FN_GET_ASSEMBLIES
def py_get_assemblies(domain, size_out):
    if domain != DOMAIN_PTR:
        return 0
    size_out[0] = 2
    return assemblies_array

@FN_GET_IMAGE
def py_get_image(assembly):
    if assembly == ASM_TMP:
        return IMG_TMP
    if assembly == ASM_UI:
        return IMG_UI
    return 0

@FN_CLASS_FROM_NAME
def py_class_from_name(image, ns, name):
    ns_s = (ns or b"").decode("utf-8", "ignore")
    name_s = (name or b"").decode("utf-8", "ignore")
    if image == IMG_TMP and ns_s == "TMPro":
        if name_s == "TMP_Text":
            return CLS_TMP_BASE
        if name_s == "TextMeshProUGUI":
            return CLS_TMP_UGUI
    if image == IMG_UI and ns_s == "UnityEngine.UI" and name_s == "Text":
        return CLS_UI_TEXT
    return 0

@FN_METHOD_FROM_NAME
def py_method_from_name(klass, name, args_count):
    name_s = (name or b"").decode("utf-8", "ignore")
    if name_s != "set_text" or args_count != 1:
        return 0
    if klass == CLS_TMP_BASE:
        return method_info_tmp
    if klass == CLS_TMP_UGUI:
        return method_info_tmp_ugui
    if klass == CLS_UI_TEXT:
        return method_info_ui
    return 0

callbacks = [
    py_domain_get,
    py_thread_attach,
    py_get_assemblies,
    py_get_image,
    py_class_from_name,
    py_method_from_name,
]
keep_alive.extend(callbacks)
for idx, cb in enumerate(callbacks):
    dll.set_slot(idx, ctypes.cast(cb, ctypes.c_void_p).value)

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

WIDGET_HUD = 0x60000100
WIDGET_SPEAKER = 0x60000200
WIDGET_DIALOGUE = 0x60000300

# 1) Safety checks: NULL, empty len=0, and out-of-bounds len=99999 should be safely ignored
caller_dialogue(addr_tmp_set_text, WIDGET_DIALOGUE, 0)
caller_dialogue(addr_tmp_set_text, WIDGET_DIALOGUE, make_il2cpp_string(""))
caller_dialogue(addr_tmp_set_text, WIDGET_DIALOGUE, make_il2cpp_string("bad", override_len=99999))

# 2) Title/HUD UI.Text label (must emit unity:ui_text|<rva> with auto_select=False)
caller_hud(addr_ui_set_text, WIDGET_HUD, make_il2cpp_string("Press Any Key"))

# 3) Speaker nameplate TMP_Text from caller_speaker
caller_speaker(addr_tmp_set_text, WIDGET_SPEAKER, make_il2cpp_string("<color=#ff99cc>アトリ</color>"))

# 4) Dialogue TMP_Text typewriter with closing tags + 60-FPS identical redraws on WIDGET_DIALOGUE
for frame_str in (
    "<b>「お</b>",
    "<b>「おは</b>",
    "<b>「おはよう！」</b>",
    "<b>「おはよう！」</b>",
    "<b>「おはよう！」</b>",
):
    ret = caller_dialogue(addr_tmp_set_text, WIDGET_DIALOGUE, s_ptr := make_il2cpp_string(frame_str))
    assert ret == s_ptr
    time.sleep(0.02)

sys.stdout.write("EMITTED\\n")
sys.stdout.flush()
sys.stdin.readline()

# After dispose(), calling native_tmp_set_text must work cleanly and emit 0 events
s_after = make_il2cpp_string("解除後のテキスト")
assert caller_dialogue(addr_tmp_set_text, WIDGET_DIALOGUE, s_after) == s_after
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

        child.stdin.write("RUN\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "EMITTED"
        assert _wait_for_count(events, lock, 3, timeout=3.0)
        time.sleep(0.18)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert (
                len(events) == 3
            ), f"Expected exactly 3 coalesced events (HUD, Speaker, Dialogue), got {events}"
            captured = list(events)

        cleaned_events = [
            clean_hook_event(ev, engine_id="unity") for ev in captured
        ]
        assert all(c is not None for c in cleaned_events)
        by_text = {c.text: (ev, c) for ev, c in zip(captured, cleaned_events) if c is not None}

        assert set(by_text.keys()) == {"Press Any Key", "アトリ", "「おはよう！」"}

        hud_raw, hud_clean = by_text["Press Any Key"]
        spk_raw, spk_clean = by_text["アトリ"]
        dlg_raw, dlg_clean = by_text["「おはよう！」"]

        assert hud_raw["auto_select"] is False and hud_clean.auto_select is False
        assert spk_raw["auto_select"] is False and spk_clean.auto_select is False
        assert dlg_raw["auto_select"] is False and dlg_clean.auto_select is False

        assert re.fullmatch(
            r"unity:ui_text\|GameAssembly\.dll\+0x[0-9a-f]+", hud_clean.stream
        ), f"Unexpected UI.Text stream ID: {hud_clean.stream}"
        assert re.fullmatch(
            r"unity:tmp_text\|GameAssembly\.dll\+0x[0-9a-f]+", spk_clean.stream
        ), f"Unexpected Speaker TMP stream ID: {spk_clean.stream}"
        assert re.fullmatch(
            r"unity:tmp_text\|GameAssembly\.dll\+0x[0-9a-f]+", dlg_clean.stream
        ), f"Unexpected Dialogue TMP stream ID: {dlg_clean.stream}"

        assert spk_clean.stream != dlg_clean.stream, (
            "Speaker and Dialogue caller sites must split onto distinct ASLR-stable streams"
        )
        assert dlg_clean.priority > hud_clean.priority

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("AFTER_DISPOSE\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
        with lock:
            assert len(events) == 3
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


def test_unity_mono_compiles_methods_formats_pmip_and_isolates_concurrent_widgets(
    tmp_path: Path,
) -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert UNITY_JS.is_file(), f"Missing {UNITY_JS}"

    mono_slots = [
        "mono_get_root_domain",
        "mono_thread_attach",
        "mono_assembly_foreach",
        "mono_assembly_get_image",
        "mono_class_from_name",
        "mono_class_get_method_from_name",
        "mono_compile_method",
        "mono_pmip",
    ]
    mono_dll = _build_pe64_unity_test_dll(
        tmp_path / "mono-2.0-bdwgc.dll",
        slot_exports=mono_slots,
        target_exports=["jitted_tmp_set_text"],
        caller_exports=["caller_speaker_jit", "caller_dialogue_jit", "caller_unknown_jit"],
    )

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + UNITY_JS.read_text(encoding="utf-8")
    )

    child_script = f"""
import ctypes
import struct
import sys
import threading
import time

sys.stdout.write("READY_BEFORE_MONO\\n")
sys.stdout.flush()
sys.stdin.readline()

# Simulate delayed Mono module readiness (~200ms after Frida script loads) to test 500ms startup retry
time.sleep(0.20)
dll = ctypes.CDLL({str(mono_dll)!r})
kernel32 = ctypes.windll.kernel32
kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
kernel32.GetProcAddress.restype = ctypes.c_void_p

h_mod = kernel32.GetModuleHandleW("mono-2.0-bdwgc.dll")
assert h_mod

addr_jitted_tmp = kernel32.GetProcAddress(h_mod, b"jitted_tmp_set_text")
addr_caller_speaker = kernel32.GetProcAddress(h_mod, b"caller_speaker_jit")
addr_caller_dialogue = kernel32.GetProcAddress(h_mod, b"caller_dialogue_jit")
addr_caller_unknown = kernel32.GetProcAddress(h_mod, b"caller_unknown_jit")
assert addr_jitted_tmp and addr_caller_speaker and addr_caller_dialogue and addr_caller_unknown

dll.set_slot.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
dll.set_slot.restype = None

CALLER_FN = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
caller_speaker = CALLER_FN(addr_caller_speaker)
caller_dialogue = CALLER_FN(addr_caller_dialogue)
caller_unknown = CALLER_FN(addr_caller_unknown)

keep_alive = []

def make_cstr(raw: bytes) -> int:
    buf = ctypes.create_string_buffer(raw)
    keep_alive.append(buf)
    return ctypes.addressof(buf)

def make_mono_string(text: str) -> int:
    u16 = text.encode("utf-16-le")
    payload = struct.pack("<QQi", 0x88002200, 0, len(u16) // 2) + u16 + b"\\x00\\x00"
    buf = ctypes.create_string_buffer(payload)
    keep_alive.append(buf)
    return ctypes.addressof(buf)

PMIP_SPEAKER = make_cstr(
    b" VN.DialogueController:UpdateSpeaker (string) + 0x1c [0x000001d2f000 - Unity Root Domain]"
)
PMIP_DIALOGUE = make_cstr(b"VN.DialogueController:RenderLine + 0x34")

ROOT_DOMAIN = 0x71001000
MONO_ASM_TMP = 0x71002001
MONO_IMG_TMP = 0x71003001
MONO_CLS_TMP = 0x71004001
MONO_METHOD_TMP = 0x71005001

compile_calls = 0
thread_attached = False
compiled_ready = threading.Event()

GFUNC = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)
FN_ROOT_DOMAIN = ctypes.CFUNCTYPE(ctypes.c_void_p)
FN_THREAD_ATTACH = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
FN_ASM_FOREACH = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)
FN_ASM_GET_IMAGE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
FN_CLASS_FROM_NAME = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p)
FN_METHOD_FROM_NAME = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int)
FN_COMPILE_METHOD = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
FN_PMIP = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)

@FN_ROOT_DOMAIN
def py_root_domain():
    return ROOT_DOMAIN

@FN_THREAD_ATTACH
def py_thread_attach(domain):
    global thread_attached
    if domain == ROOT_DOMAIN:
        thread_attached = True
        return 0x71009999
    return 0

@FN_ASM_FOREACH
def py_asm_foreach(func_ptr, user_data):
    if func_ptr:
        cb = GFUNC(func_ptr)
        cb(MONO_ASM_TMP, user_data)

@FN_ASM_GET_IMAGE
def py_asm_get_image(asm):
    return MONO_IMG_TMP if asm == MONO_ASM_TMP else 0

@FN_CLASS_FROM_NAME
def py_class_from_name(image, ns, name):
    ns_s = (ns or b"").decode("utf-8", "ignore")
    name_s = (name or b"").decode("utf-8", "ignore")
    if image == MONO_IMG_TMP and ns_s == "TMPro" and name_s == "TMP_Text":
        return MONO_CLS_TMP
    return 0

@FN_METHOD_FROM_NAME
def py_method_from_name(klass, name, param_count):
    name_s = (name or b"").decode("utf-8", "ignore")
    if klass == MONO_CLS_TMP and name_s == "set_text" and param_count == 1:
        return MONO_METHOD_TMP
    return 0

@FN_COMPILE_METHOD
def py_compile_method(method):
    global compile_calls
    if method == MONO_METHOD_TMP:
        compile_calls += 1
        compiled_ready.set()
        return addr_jitted_tmp
    return 0

@FN_PMIP
def py_pmip(ip):
    if not ip:
        return 0
    if addr_caller_speaker <= ip < addr_caller_speaker + 64:
        return PMIP_SPEAKER
    if addr_caller_dialogue <= ip < addr_caller_dialogue + 64:
        return PMIP_DIALOGUE
    return 0

callbacks = [
    py_root_domain,
    py_thread_attach,
    py_asm_foreach,
    py_asm_get_image,
    py_class_from_name,
    py_method_from_name,
    py_compile_method,
    py_pmip,
]
keep_alive.extend(callbacks)
for idx, cb in enumerate(callbacks):
    dll.set_slot(idx, ctypes.cast(cb, ctypes.c_void_p).value)

assert compiled_ready.wait(timeout=3.0), "unity.js did not discover/compile Mono TMP_Text::set_text"
assert thread_attached, "unity.js must attach thread via mono_thread_attach during init"
init_compile_calls = compile_calls
# Allow Interceptor.attach to finish immediately after mono_compile_method returns
time.sleep(0.08)

WIDGET_SPEAKER = 0x72000100
WIDGET_DIALOGUE = 0x72000200
WIDGET_SUBTITLE_B = 0x72000300
WIDGET_FALLBACK = 0x72000400

# 1) Concurrent Speaker TMP_Text + Dialogue TMP_Text in the exact same millisecond across 2 callers
caller_speaker(addr_jitted_tmp, WIDGET_SPEAKER, make_mono_string("アトリ"))
caller_dialogue(addr_jitted_tmp, WIDGET_DIALOGUE, make_mono_string("「高性能ですから！」"))

# Wait for first pair to flush, then test two DIFFERENT widgets called concurrently from the SAME Mono method!
time.sleep(0.22)
caller_dialogue(addr_jitted_tmp, WIDGET_SPEAKER, make_mono_string("夏生"))
caller_dialogue(addr_jitted_tmp, WIDGET_SUBTITLE_B, make_mono_string("「朝ごはんの時間だ。」"))

# 3) Unmapped JIT frame where mono_pmip returns NULL -> must fall back to unity:tmp_text|mono_jit
caller_unknown(addr_jitted_tmp, WIDGET_FALLBACK, make_mono_string("「未知のJITフレーム」"))

assert compile_calls == init_compile_calls, "mono_compile_method must NEVER be called inside hot onEnter!"

sys.stdout.write("MONO_EMITTED\\n")
sys.stdout.flush()
if sys.stdin.readline().strip() == "CLEAR":
    caller_dialogue(addr_jitted_tmp, WIDGET_SUBTITLE_B, make_mono_string("Pending redraw"))
    caller_dialogue(addr_jitted_tmp, WIDGET_SUBTITLE_B, make_mono_string(""))
    caller_dialogue(addr_jitted_tmp, WIDGET_SUBTITLE_B, make_mono_string(""))
    caller_dialogue(addr_jitted_tmp, WIDGET_SUBTITLE_B, make_mono_string("Reused widget"))
    sys.stdin.readline()

s_after = make_mono_string("解除後のMono文字列")
assert caller_dialogue(addr_jitted_tmp, WIDGET_DIALOGUE, s_after) == s_after
sys.stdout.write("MONO_CLEAN_EXIT\\n")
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
        assert child.stdout.readline().strip() == "READY_BEFORE_MONO"

        events: list[dict[str, Any]] = []
        clears = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "widget_clear":
                    with lock:
                        clears.append(payload)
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

        child.stdin.write("LOAD_MONO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "MONO_EMITTED"
        assert _wait_for_count(events, lock, 5, timeout=3.5)
        time.sleep(0.18)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert (
                len(events) == 5
            ), f"Expected 5 clean unmerged Mono events, got {events}"
            captured = list(events)

        cleaned = [clean_hook_event(ev, engine_id="unity") for ev in captured]
        assert all(c is not None for c in cleaned)
        pairs = [(c.stream, c.text, c.auto_select) for c in cleaned if c is not None]

        assert (
            "unity:tmp_text|VN.DialogueController:UpdateSpeaker",
            "アトリ",
            False,
        ) in pairs
        assert (
            "unity:tmp_text|VN.DialogueController:RenderLine",
            "「高性能ですから！」",
            False,
        ) in pairs
        assert (
            "unity:tmp_text|VN.DialogueController:RenderLine",
            "夏生",
            False,
        ) in pairs
        assert (
            "unity:tmp_text|VN.DialogueController:RenderLine",
            "「朝ごはんの時間だ。」",
            False,
        ) in pairs
        assert (
            "unity:tmp_text|mono_jit",
            "「未知のJITフレーム」",
            False,
        ) in pairs

        shared = {ev["text"]: ev["source"] for ev in captured if ev["stream"].endswith(":RenderLine")}
        assert len({source["object_id"] for source in shared.values()}) == 3
        assert all("0x" not in source["object_id"] for source in shared.values())
        original = shared["「朝ごはんの時間だ。」"]
        child.stdin.write("CLEAR\n")
        child.stdin.flush()
        assert _wait_for_count(events, lock, 6, timeout=2)
        with lock:
            assert len(clears) == 1 and not errors
            cleared = clears[0]["source"]
            assert cleared["op"] == "clear" and cleared["seq"] > original["seq"]
            assert events[-1]["text"] == "Reused widget"
            newer = events[-1]["source"]
            assert newer["object_id"] == cleared["object_id"] == original["object_id"]
            assert newer["generation"] > cleared["generation"] == original["generation"]

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("AFTER_DISPOSE\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "MONO_CLEAN_EXIT"
        assert child.wait(timeout=3.0) == 0
        with lock:
            assert len(events) == 6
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


def test_unity_cmodule_test_config_override_reentrancy_and_retry_cleanup() -> None:
    """Verify Frida 17 CModule + __MGL_UNITY_TEST_CONFIG, base.set_text re-entrancy guard, and retry timer cleanup."""
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert UNITY_JS.is_file(), f"Missing {UNITY_JS}"

    runtime_src = RUNTIME_JS.read_text(encoding="utf-8")
    unity_src = UNITY_JS.read_text(encoding="utf-8")

    child_script = """
import sys
sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()
sys.stdout.write("DONE\\n")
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
    retry_script = None
    cm_script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

        errors: list[Any] = []
        events: list[dict[str, Any]] = []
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

        # Part A: Load unity.js when neither IL2CPP nor Mono exists, then dispose() immediately
        # to verify the 500 ms startup retry timer cancels cleanly without errors.
        retry_script = session.create_script(runtime_src + "\n" + unity_src)
        retry_script.on("message", on_message)
        retry_script.load()
        time.sleep(0.10)
        assert retry_script.exports_sync.dispose() is True
        retry_script.unload()
        retry_script = None

        # Part B: CModule + globalThis.__MGL_UNITY_TEST_CONFIG testing:
        # 1) mono_domain_assembly_open fallback (no mono_assembly_foreach)
        # 2) TextMeshProUGUI::set_text synchronously calling base TMP_Text::set_text (re-entrancy guard!)
        # 3) UnityEngine.TextMesh::set_text -> unity:ui_text|* and non-tag '<3' preservation
        harness_js = r"""
(function () {
  const cm = new CModule(`
    #include <stdint.h>
    #include <string.h>

    #define NOP16() __asm__ __volatile__( \
      "nop; nop; nop; nop; nop; nop; nop; nop;" \
      "nop; nop; nop; nop; nop; nop; nop; nop;" \
    )

    void base_tmp_set_text(void *self, void *str) {
      NOP16();
      NOP16();
      (void)self;
      (void)str;
    }

    void sub_tmp_ugui_set_text(void *self, void *str) {
      NOP16();
      NOP16();
      base_tmp_set_text(self, str);
    }

    void legacy_textmesh_set_text(void *self, void *str) {
      NOP16();
      NOP16();
      (void)self;
      (void)str;
    }

    void invoke_ugui_from_story(void *self, void *str) {
      sub_tmp_ugui_set_text(self, str);
    }

    void invoke_textmesh_from_world(void *self, void *str) {
      legacy_textmesh_set_text(self, str);
    }

    void *cm_root_domain(void) { return (void *)(uintptr_t)0x9001; }
    void *cm_thread_attach(void *d) { return d; }

    void *cm_domain_asm_open(void *d, const char *name) {
      (void)d;
      if (!name) return 0;
      if (strcmp(name, "Unity.TextMeshPro") == 0) return (void *)(uintptr_t)0x9101;
      if (strcmp(name, "UnityEngine.TextRenderingModule") == 0) return (void *)(uintptr_t)0x9102;
      return 0;
    }

    void *cm_asm_get_image(void *a) {
      if (a == (void *)(uintptr_t)0x9101) return (void *)(uintptr_t)0x9201;
      if (a == (void *)(uintptr_t)0x9102) return (void *)(uintptr_t)0x9202;
      return 0;
    }

    void *cm_class_from_name(void *img, const char *ns, const char *cls) {
      if (!ns || !cls) return 0;
      if (img == (void *)(uintptr_t)0x9201 && strcmp(ns, "TMPro") == 0) {
        if (strcmp(cls, "TMP_Text") == 0) return (void *)(uintptr_t)0x9301;
        if (strcmp(cls, "TextMeshProUGUI") == 0) return (void *)(uintptr_t)0x9302;
      }
      if (img == (void *)(uintptr_t)0x9202 && strcmp(ns, "UnityEngine") == 0 && strcmp(cls, "TextMesh") == 0) {
        return (void *)(uintptr_t)0x9303;
      }
      return 0;
    }

    void *cm_method_from_name(void *k, const char *m, int argc) {
      if (!m || argc != 1 || strcmp(m, "set_text") != 0) return 0;
      if (k == (void *)(uintptr_t)0x9301) return (void *)(uintptr_t)0x9401;
      if (k == (void *)(uintptr_t)0x9302) return (void *)(uintptr_t)0x9402;
      if (k == (void *)(uintptr_t)0x9303) return (void *)(uintptr_t)0x9403;
      return 0;
    }

    void *cm_compile_method(void *method) {
      if (method == (void *)(uintptr_t)0x9401) return (void *)&base_tmp_set_text;
      if (method == (void *)(uintptr_t)0x9402) return (void *)&sub_tmp_ugui_set_text;
      if (method == (void *)(uintptr_t)0x9403) return (void *)&legacy_textmesh_set_text;
      return 0;
    }

    const char *cm_pmip(void *ip) {
      uintptr_t addr = (uintptr_t)ip;
      uintptr_t s0 = (uintptr_t)&invoke_ugui_from_story;
      uintptr_t w0 = (uintptr_t)&invoke_textmesh_from_world;
      if (addr >= s0 && addr < s0 + 64) {
        return "(wrapper dynamic-method) Story.DialogBox:SetBody (string) + 0x12";
      }
      if (addr >= w0 && addr < w0 + 64) {
        return "World.Signpost:Render3DText + 0x08 [0x11223344]";
      }
      return 0;
    }
  `);

  globalThis.__MGL_KEEP_CM = cm;
  globalThis.__MGL_UNITY_TEST_CONFIG = {
    coalesceMs: 40,
    monoExports: {
      mono_get_root_domain: cm.cm_root_domain,
      mono_thread_attach: cm.cm_thread_attach,
      mono_domain_assembly_open: cm.cm_domain_asm_open,
      mono_assembly_get_image: cm.cm_asm_get_image,
      mono_class_from_name: cm.cm_class_from_name,
      mono_class_get_method_from_name: cm.cm_method_from_name,
      mono_compile_method: cm.cm_compile_method,
      mono_pmip: cm.cm_pmip,
    },
  };

  globalThis.__mglTriggerCalls = function () {
    function allocMonoStr(jsStr) {
      const pSize = Process.pointerSize;
      const buf = Memory.alloc(pSize * 2 + 4 + (jsStr.length + 1) * 2);
      buf.add(pSize * 2).writeS32(jsStr.length);
      buf.add(pSize * 2 + 4).writeUtf16String(jsStr);
      return buf;
    }
    const callStory = new NativeFunction(cm.invoke_ugui_from_story, "void", ["pointer", "pointer"]);
    const callWorld = new NativeFunction(cm.invoke_textmesh_from_world, "void", ["pointer", "pointer"]);

    const s1 = allocMonoStr("<b>I <3 アトリ！</b>");
    const s2 = allocMonoStr("海岸の看板");
    callStory(ptr("0x810010"), s1);
    callWorld(ptr("0x810020"), s2);
    return true;
  };
})();
"""
        cm_bundle = (
            harness_js
            + "\n"
            + runtime_src
            + "\n"
            + unity_src
            + "\nrpc.exports.triggerUnityCalls = function () { return globalThis.__mglTriggerCalls(); };\n"
        )
        cm_script = session.create_script(cm_bundle)
        cm_script.on("message", on_message)
        cm_script.load()

        assert cm_script.exports_sync.trigger_unity_calls() is True
        assert _wait_for_count(events, lock, 2, timeout=3.0)
        time.sleep(0.12)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert (
                len(events) == 2
            ), f"Expected 2 events (re-entrant base TMP_Text::set_text must NOT duplicate!), got {events}"
            captured = list(events)

        cleaned = [clean_hook_event(ev, engine_id="unity") for ev in captured]
        assert all(c is not None for c in cleaned)
        pairs = {(c.stream, c.text, c.auto_select) for c in cleaned if c is not None}
        assert pairs == {
            ("unity:tmp_text|Story.DialogBox:SetBody", "I <3 アトリ！", False),
            ("unity:ui_text|World.Signpost:Render3DText", "海岸の看板", False),
        }

        cm_script.exports_sync.dispose()
        cm_script.unload()
        cm_script = None
        session.detach()
        session = None

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DONE"
        assert child.wait(timeout=3.0) == 0
    finally:
        for sc in (retry_script, cm_script):
            if sc is not None:
                try:
                    sc.unload()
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


def test_unity_widget_ids_evict_inactive_lru_without_dropping_source_or_emitting_clear() -> None:
    """Exceeding widgetIds capacity without set_text('') clears must still assign source IDs via LRU eviction."""
    runtime_src = RUNTIME_JS.read_text(encoding="utf-8")
    unity_src = UNITY_JS.read_text(encoding="utf-8")

    child_script = """
import sys
sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()
sys.stdout.write("DONE\\n")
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
    cm_script = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

        errors: list[Any] = []
        events: list[dict[str, Any]] = []
        clears: list[dict[str, Any]] = []
        lock = threading.Lock()

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict):
                    if payload.get("type") == "text_event":
                        with lock:
                            events.append(payload)
                    elif payload.get("type") == "widget_clear":
                        with lock:
                            clears.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        harness_js = r"""
(function () {
  const cm = new CModule(`
    #include <stdint.h>
    #include <string.h>

    #define NOP16() __asm__ __volatile__( \
      "nop; nop; nop; nop; nop; nop; nop; nop;" \
      "nop; nop; nop; nop; nop; nop; nop; nop;" \
    )

    void ui_text_set_text(void *self, void *str) {
      NOP16();
      NOP16();
      (void)self;
      (void)str;
    }

    void invoke_story_ui(void *self, void *str) {
      ui_text_set_text(self, str);
    }

    void *cm_root_domain(void) { return (void *)(uintptr_t)0x9001; }
    void *cm_thread_attach(void *d) { return d; }

    void *cm_domain_asm_open(void *d, const char *name) {
      (void)d;
      if (name && strcmp(name, "UnityEngine.UI") == 0) return (void *)(uintptr_t)0x9101;
      return 0;
    }

    void *cm_asm_get_image(void *a) {
      return a == (void *)(uintptr_t)0x9101 ? (void *)(uintptr_t)0x9201 : 0;
    }

    void *cm_class_from_name(void *img, const char *ns, const char *cls) {
      if (img == (void *)(uintptr_t)0x9201 && ns && cls
          && strcmp(ns, "UnityEngine.UI") == 0 && strcmp(cls, "Text") == 0) {
        return (void *)(uintptr_t)0x9301;
      }
      return 0;
    }

    void *cm_method_from_name(void *k, const char *m, int argc) {
      if (k == (void *)(uintptr_t)0x9301 && m && argc == 1 && strcmp(m, "set_text") == 0) {
        return (void *)(uintptr_t)0x9401;
      }
      return 0;
    }

    void *cm_compile_method(void *method) {
      return method == (void *)(uintptr_t)0x9401 ? (void *)&ui_text_set_text : 0;
    }

    const char *cm_pmip(void *ip) {
      uintptr_t addr = (uintptr_t)ip;
      uintptr_t s0 = (uintptr_t)&invoke_story_ui;
      if (addr >= s0 && addr < s0 + 64) {
        return "Story.DialogBox:SetText";
      }
      return 0;
    }
  `);

  globalThis.__MGL_KEEP_CM_LRU = cm;
  globalThis.__MGL_UNITY_TEST_CONFIG = {
    coalesceMs: 10,
    monoExports: {
      mono_get_root_domain: cm.cm_root_domain,
      mono_thread_attach: cm.cm_thread_attach,
      mono_domain_assembly_open: cm.cm_domain_asm_open,
      mono_assembly_get_image: cm.cm_asm_get_image,
      mono_class_from_name: cm.cm_class_from_name,
      mono_class_get_method_from_name: cm.cm_method_from_name,
      mono_compile_method: cm.cm_compile_method,
      mono_pmip: cm.cm_pmip,
    },
  };

  const callStory = new NativeFunction(cm.invoke_story_ui, "void", ["pointer", "pointer"]);
  const pSize = Process.pointerSize;
  const sharedBuf = Memory.alloc(pSize * 2 + 4 + 32);
  globalThis.__MGL_KEEP_SHARED_STR = sharedBuf;
  const text = "Line";
  sharedBuf.add(pSize * 2).writeS32(text.length);
  sharedBuf.add(pSize * 2 + 4).writeUtf16String(text);

  globalThis.__mglBurstWidgets = function (startIdx, count) {
    for (let i = 0; i < count; i++) {
      const widgetPtr = ptr(0x810000 + (startIdx + i) * 16);
      callStory(widgetPtr, sharedBuf);
    }
    return true;
  };
})();
"""
        cm_bundle = (
            harness_js
            + "\n"
            + runtime_src
            + "\n"
            + unity_src
            + "\nrpc.exports.burstWidgets = function (s, c) { return globalThis.__mglBurstWidgets(s, c); };\n"
        )
        cm_script = session.create_script(cm_bundle)
        cm_script.on("message", on_message)
        cm_script.load()

        total = 4120
        chunk = 515
        for offset in range(0, total, chunk):
            assert cm_script.exports_sync.burst_widgets(offset, chunk) is True
            assert _wait_for_count(events, lock, offset + chunk, timeout=5.0)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert clears == [], f"Capacity eviction must never emit widget_clear: {clears}"
            assert len(events) == total
            missing_source = [idx for idx, ev in enumerate(events) if not isinstance(ev.get("source"), dict)]
            assert missing_source == [], (
                f"Widgets past capacity lost source metadata (first at {missing_source[0]}): "
                f"{len(missing_source)}/{total} missing"
            )
            tail_sources = [ev["source"] for ev in events[-10:]]
            assert all(
                s.get("op") == "update" and s.get("generation") == 1 and s.get("seq") == 1 and s.get("object_id")
                for s in tail_sources
            )

        cm_script.exports_sync.dispose()
        cm_script.unload()
        cm_script = None
        session.detach()
        session = None

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DONE"
        assert child.wait(timeout=3.0) == 0
    finally:
        if cm_script is not None:
            try:
                cm_script.unload()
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


