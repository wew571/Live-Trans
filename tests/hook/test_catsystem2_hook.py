"""Tests for CatSystem2 detection, tag/ruby cleaning, and Frida 17 hooks."""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import threading
import time
from typing import Any

import frida
import pytest

from core.hook.detector import EngineProfile, detect_engine
from core.hook.text_cleaner import clean_hook_event, strip_engine_tags

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
CATSYSTEM2_JS = SCRIPTS_DIR / "catsystem2.js"
WIN32_GDI_JS = SCRIPTS_DIR / "win32_gdi.js"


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
        time.sleep(0.02)
    with lock:
        return len(events) >= expected


def _align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def test_detects_catsystem2_variants_and_avoids_magic_collisions(tmp_path: Path) -> None:
    expected = EngineProfile(
        "catsystem2",
        "CatSystem2",
        ("catsystem2.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Standard executable names
    for exe_name in ("cs2.exe", "CatSystem2.exe"):
        d = tmp_path / f"exe_{exe_name}"
        d.mkdir()
        exe = d / exe_name
        exe.write_bytes(b"stub")
        assert detect_engine(exe) == expected

    # 2. Renamed exe + cs2conf.dll / cs2confx.dll
    for dll_name in ("cs2conf.dll", "cs2confx.dll"):
        d = tmp_path / f"dll_{dll_name}"
        d.mkdir()
        exe = d / "game.exe"
        exe.write_bytes(b"stub")
        (d / dll_name).write_bytes(b"stub")
        assert detect_engine(exe) == expected

    # 3. Outer launcher + GameData/scene.int (KIF\x00 magic) and data/cs2.exe
    d_gd = tmp_path / "cs2_gamedata"
    (d_gd / "GameData").mkdir(parents=True)
    launcher1 = d_gd / "trial.exe"
    launcher1.write_bytes(b"stub")
    (d_gd / "GameData" / "scene.int").write_bytes(b"KIF\x00\x0e\x00\x00\x00__key__.")
    assert detect_engine(launcher1) == expected

    d_data = tmp_path / "cs2_data"
    (d_data / "data").mkdir(parents=True)
    launcher2 = d_data / "trial.exe"
    launcher2.write_bytes(b"stub")
    (d_data / "data" / "cs2.exe").write_bytes(b"stub")
    assert detect_engine(launcher2) == expected

    # 4. HG-3 image / CatScene script magic
    d_hg3 = tmp_path / "cs2_hg3"
    (d_hg3 / "boot").mkdir(parents=True)
    exe_hg3 = d_hg3 / "vn.exe"
    exe_hg3.write_bytes(b"stub")
    (d_hg3 / "boot" / "boot.hg3").write_bytes(b"HG-3\x0c\x00\x00\x00")
    assert detect_engine(exe_hg3) == expected

    d_cst = tmp_path / "cs2_cst"
    (d_cst / "scene").mkdir(parents=True)
    exe_cst = d_cst / "vn.exe"
    exe_cst.write_bytes(b"stub")
    (d_cst / "scene" / "01.cst").write_bytes(b"CatScene\x00\x00\x00\x00")
    assert detect_engine(exe_cst) == expected

    # 5. Unpacked exe with CoreSystem2 / kcTaskStringPlane2 PE marker
    d_pe = tmp_path / "cs2_pe"
    d_pe.mkdir()
    exe_pe = d_pe / "unpacked.exe"
    exe_pe.write_bytes(b"MZ" + b"\x00" * 64 + b"CoreSystem2\x00")
    assert detect_engine(exe_pe) == expected

    # 6. Negative: .int / .hg3 / .cst files WITHOUT CatSystem2 magic must NOT match
    d_neg = tmp_path / "not_cs2"
    d_neg.mkdir()
    exe_neg = d_neg / "other.exe"
    exe_neg.write_bytes(b"stub")
    (d_neg / "data.int").write_bytes(b"NOTKIF00" + b"\x00" * 32)
    (d_neg / "img.hg3").write_bytes(b"PNG\x00" + b"\x00" * 32)
    (d_neg / "scr.cst").write_bytes(b"TEXT" + b"\x00" * 32)
    assert detect_engine(exe_neg).engine_id != "catsystem2"


def test_catsystem2_tag_ruby_stripping_and_cp932_utf16_cleaning() -> None:
    # Real live samples from harumina (2016) and ana (2018)
    assert (
        strip_engine_tags("「（ああ、やっぱり[木霊/こだま]さんか）」", "catsystem2")
        == "「（ああ、やっぱり木霊さんか）」"
    )
    assert (
        strip_engine_tags(
            "机の上のスマホを確認すると、[渚沙/なぎさ]からメッセージが届いてる。",
            "catsystem2",
        )
        == "机の上のスマホを確認すると、渚沙からメッセージが届いてる。"
    )
    assert strip_engine_tags("今のは――\\@", "catsystem2") == "今のは――"
    assert strip_engine_tags("\\pc涼太", "catsystem2") == "涼太"
    assert (
        strip_engine_tags(
            "\\fn\\f24\\fcff0000「おはよう\\n[世界/せかい]！」\\w100\\@\\k\\p\uffff",
            "catsystem2",
        )
        == "「おはよう\n世界！」"
    )
    # Plain [brackets] without '/' remain untouched
    assert strip_engine_tags("[player]さん、「テスト」", "catsystem2") == "[player]さん、「テスト」"

    # CP932 event with speakerHex
    ev_cp932 = {
        "stream": "catsystem2:text",
        "hook": "CatSystem2",
        "label": "CatSystem2 · Lời thoại (catsystem2:text)",
        "speaker": "",
        "speakerHex": "立貴".encode("cp932").hex(),
        "rawHex": "「（ああ、やっぱり[木霊/こだま]さんか）」\\@".encode("cp932").hex(),
        "encoding": "auto",
        "auto_select": True,
        "priority": 100,
    }
    cleaned_cp932 = clean_hook_event(ev_cp932, engine_id="catsystem2")
    assert cleaned_cp932 is not None
    assert cleaned_cp932.speaker == "立貴"
    assert cleaned_cp932.text == "「（ああ、やっぱり木霊さんか）」"
    assert cleaned_cp932.auto_select is True
    assert cleaned_cp932.priority == 100

    # UTF-16LE event with \pc speaker prefix
    ev_utf16 = {
        "stream": "catsystem2:text",
        "hook": "CatSystem2",
        "label": "CatSystem2 · Lời thoại (catsystem2:text)",
        "speaker": "\\pc涼太",
        "text": "「ん？　メッセージか」\\@",
        "encoding": "utf-16le",
        "auto_select": True,
        "priority": 100,
    }
    cleaned_utf16 = clean_hook_event(ev_utf16, engine_id="catsystem2")
    assert cleaned_utf16 is not None
    assert cleaned_utf16.speaker == "涼太"
    assert cleaned_utf16.text == "「ん？　メッセージか」"


def _build_pe32_catsystem2_test_exe(
    exe_path: Path,
    *,
    wide_mode: bool,
    scenario: list[tuple[str, Any]],
) -> Path:
    """Build a minimal native x86 PE32 exe mirroring CatSystem2's kcTaskStringPlane2/UTF8 RTTI & switch layout."""
    image_base = 0x00400000
    text_rva = 0x1000
    rdata_rva = 0x2000
    data_rva = 0x3000

    rdata = bytearray()

    def rdata_cur_rva() -> int:
        return rdata_rva + len(rdata)

    def rdata_align(align: int = 4) -> None:
        rem = len(rdata) % align
        if rem:
            rdata.extend(b"\x00" * (align - rem))

    def rdata_add_bytes(blob: bytes, align: int = 4) -> int:
        rdata_align(align)
        rva = rdata_cur_rva()
        rdata.extend(blob)
        return rva

    k32_funcs = ["GetStdHandle", "WriteFile", "ReadFile", "Sleep", "ExitProcess"]

    import_dir_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * 40)
    int_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * ((len(k32_funcs) + 1) * 4))
    iat_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * ((len(k32_funcs) + 1) * 4))

    dll_name_rva = rdata_add_bytes(b"KERNEL32.dll\x00", 2)
    iat_vas: dict[str, int] = {}
    for idx, fn_name in enumerate(k32_funcs):
        hn_rva = rdata_add_bytes(struct.pack("<H", 0) + fn_name.encode("ascii") + b"\x00", 2)
        struct.pack_into("<I", rdata, (int_rva - rdata_rva) + idx * 4, hn_rva)
        struct.pack_into("<I", rdata, (iat_rva - rdata_rva) + idx * 4, hn_rva)
        iat_vas[fn_name] = image_base + iat_rva + idx * 4

    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva, int_rva, 0, 0, dll_name_rva, iat_rva)

    ready_rva = rdata_add_bytes(b"READY\n", 4)
    done_rva = rdata_add_bytes(b"DONE\n", 4)

    payload_vas: list[int] = []
    for kind, val in scenario:
        if kind in ("live", "backlog"):
            raw = val[1]
            rva = rdata_add_bytes(raw + (b"\x00\x00" if wide_mode else b"\x00"), 4)
            payload_vas.append(image_base + rva)
        else:
            payload_vas.append(0)

    # MSVC x86 RTTI for kcTaskStringPlane2 (CP932) or kcTaskStringPlaneUTF8 (UTF-16LE)
    cls_name = b".?AVkcTaskStringPlaneUTF8@@\x00" if wide_mode else b".?AVkcTaskStringPlane2@@\x00"
    rdata_align(4)
    td_rva = rdata_cur_rva()
    rdata.extend(struct.pack("<II", 0, 0) + cls_name)
    rdata_align(4)
    col_rva = rdata_cur_rva()
    rdata.extend(struct.pack("<IIIII", 0, 0, 0, image_base + td_rva, 0))

    # vtable[-1] = col_va, vtable[0..7] = 8 slots
    rdata_align(4)
    rdata.extend(struct.pack("<I", image_base + col_rva))
    vt_slots_off = len(rdata)
    rdata.extend(b"\x00" * (8 * 4))

    # Reserve 4-entry upper switch jump table in .rdata
    rdata_align(4)
    jt_rva = rdata_cur_rva()
    jt_off = len(rdata)
    rdata.extend(b"\x00" * (4 * 4))

    # Reserve two fake object structs in .data (at +0x100 and +0x120) whose [obj+8] points to inner renderer
    # so `mov ecx, [ecx+8]; test ecx, ecx; jnz ...` works identically to real CatSystem2!
    obj_a_va = image_base + data_rva + 0x100
    obj_b_va = image_base + data_rva + 0x120
    inner_a_va = image_base + data_rva + 0x200
    inner_b_va = image_base + data_rva + 0x220
    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10

    # --- Assemble .text ---
    text = bytearray()

    def text_cur_rva() -> int:
        return text_rva + len(text)

    def emit_rel_call(target_rva: int) -> None:
        next_rva = text_cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    # Dummy virtual slot
    dummy_rva = text_cur_rva()
    text.extend(b"\x31\xc0" + b"\x90" * 16 + b"\xc3")
    text.extend(b"\xcc" * (32 - (len(text) % 32)))

    # Core_Set (A or W): __thiscall void Core_Set(const char/wchar_t *str) -> ret 4
    core_set_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec" + b"\x90" * 16 + b"\xb8\x01\x00\x00\x00\x5d\xc2\x04\x00")
    text.extend(b"\xcc" * (32 - (len(text) % 32)))

    # Wrapper SP2_Set / SPU8_SetW (exact CatSystem2 28-byte shape!):
    #   mov ecx, [ecx+8]; test ecx, ecx; jnz +5; xor eax, eax; ret 4
    #   push [esp+4]; call Core_Set; mov eax, 1; ret 4
    wrapper_rva = text_cur_rva()
    text.extend(b"\x8b\x49\x08\x85\xc9\x75\x05\x33\xc0\xc2\x04\x00\xff\x74\x24\x04")
    emit_rel_call(core_set_rva)
    text.extend(b"\xb8\x01\x00\x00\x00\xc2\x04\x00")
    text.extend(b"\xcc" * (32 - (len(text) % 32)))

    # slot[7] dispatcher with upper switch `cmp ecx, 0x1bd/0x1d5; jg jg_dest` -> `jmp [eax*4 + jt_va]`
    slot7_rva = text_cur_rva()
    cmp_val = 0x1D5 if wide_mode else 0x1BD
    text.extend(b"\x55\x8b\xec")
    text.extend(b"\x81\xf9" + struct.pack("<I", cmp_val))  # cmp ecx, cmp_val
    text.extend(b"\x0f\x8f" + struct.pack("<i", 8))  # jg +8
    text.extend(b"\x31\xc0\x5d\xc2\x18\x00\x90\x90")  # 8 bytes before jg_dest
    # jg_dest:
    text.extend(b"\xff\x24\x85" + struct.pack("<I", image_base + jt_rva))  # jmp [eax*4 + jt_va]
    # case 2 target (immediately after jmp table dispatch):
    case2_rva = text_cur_rva()
    text.extend(b"\x56")  # push esi
    emit_rel_call(wrapper_rva)
    text.extend(b"\x31\xc0\x5d\xc2\x18\x00")
    text.extend(b"\xcc" * (32 - (len(text) % 32)))

    # Patch vtable[0..7] and jt[0..3]
    for s in range(8):
        struct.pack_into("<I", rdata, vt_slots_off + s * 4, image_base + (slot7_rva if s == 7 else dummy_rva))
    for c in range(4):
        struct.pack_into("<I", rdata, jt_off + c * 4, image_base + (case2_rva if c == 2 else dummy_rva))

    # Entry point (_start)
    entry_rva = text_cur_rva()
    # Initialize obj_a->inner (+8) = inner_a_va, obj_b->inner (+8) = inner_b_va
    text.extend(b"\xc7\x05" + struct.pack("<II", obj_a_va + 8, inner_a_va))
    text.extend(b"\xc7\x05" + struct.pack("<II", obj_b_va + 8, inner_b_va))

    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc3")
    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc6")

    # Write "READY\n" and wait for "GO\r\n"
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x06"
        + b"\x68" + struct.pack("<I", image_base + ready_rva)
        + b"\x53"
        + b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"])
    )
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x10"
        + b"\x68" + struct.pack("<I", read_buf_va)
        + b"\x56"
        + b"\xff\x15" + struct.pack("<I", iat_vas["ReadFile"])
    )

    for idx, (kind, val) in enumerate(scenario):
        if kind == "live":
            which_obj = obj_a_va if val[0] == "A" else obj_b_va
            text.extend(b"\x68" + struct.pack("<I", payload_vas[idx]))
            text.extend(b"\xb9" + struct.pack("<I", which_obj))
            emit_rel_call(wrapper_rva)
        elif kind == "backlog":
            text.extend(b"\x68" + struct.pack("<I", payload_vas[idx]))
            text.extend(b"\xb9" + struct.pack("<I", inner_b_va))
            emit_rel_call(core_set_rva)
        elif kind == "sleep":
            text.extend(
                b"\x68" + struct.pack("<I", int(val))
                + b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"])
            )

    # Write "DONE\n" and wait for "EXIT\r\n"
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x05"
        + b"\x68" + struct.pack("<I", image_base + done_rva)
        + b"\x53"
        + b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"])
    )
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x10"
        + b"\x68" + struct.pack("<I", read_buf_va)
        + b"\x56"
        + b"\xff\x15" + struct.pack("<I", iat_vas["ReadFile"])
    )
    text.extend(b"\x6a\x00\xff\x15" + struct.pack("<I", iat_vas["ExitProcess"]))

    # --- Build PE32 headers ---
    text_vsize = len(text)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text).ljust(text_raw_size, b"\x00")
    assert text_vsize <= 0x1000

    rdata_vsize = len(rdata)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_raw = bytes(rdata).ljust(rdata_raw_size, b"\x00")
    assert rdata_vsize <= 0x1000

    data_vsize = 0x800
    data_raw_size = 0x200
    data_raw = b"\x00" * data_raw_size

    size_of_headers = 0x200
    text_file_ptr = size_of_headers
    rdata_file_ptr = text_file_ptr + text_raw_size
    data_file_ptr = rdata_file_ptr + rdata_raw_size
    size_of_image = data_rva + 0x1000

    dos_header = bytearray(0x40)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<I", dos_header, 0x3C, 0x40)

    file_header = struct.pack("<HHIIIHH", 0x014C, 3, 0, 0, 0, 224, 0x0103)
    opt_fixed = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x010B, 14, 0, text_raw_size, rdata_raw_size + data_raw_size, 0,
        entry_rva, text_rva, rdata_rva, image_base, 0x1000, 0x200,
        6, 0, 0, 0, 6, 0, 0, size_of_image, size_of_headers, 0,
        3, 0, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16,
    )
    dirs = [(0, 0)] * 16
    dirs[1] = (import_dir_rva, 40)
    dirs[12] = (iat_rva, (len(k32_funcs) + 1) * 4)
    opt_dirs = b"".join(struct.pack("<II", rva, sz) for rva, sz in dirs)

    sec_text = struct.pack("<8sIIIIIIHHI", b".text\x00\x00\x00", text_vsize, text_rva, text_raw_size, text_file_ptr, 0, 0, 0, 0, 0x60000020)
    sec_rdata = struct.pack("<8sIIIIIIHHI", b".rdata\x00\x00", rdata_vsize, rdata_rva, rdata_raw_size, rdata_file_ptr, 0, 0, 0, 0, 0x40000040)
    sec_data = struct.pack("<8sIIIIIIHHI", b".data\x00\x00\x00", data_vsize, data_rva, data_raw_size, data_file_ptr, 0, 0, 0, 0, 0xC0000040)

    headers = bytes(dos_header) + b"PE\x00\x00" + file_header + opt_fixed + opt_dirs + sec_text + sec_rdata + sec_data
    assert len(headers) <= size_of_headers
    exe_path.write_bytes(headers.ljust(size_of_headers, b"\x00") + text_raw + rdata_raw + data_raw)
    return exe_path


def _run_cs2_frida_scenario(exe_path: Path, expected_count: int) -> list[tuple[str, str]]:
    bundle_src = "\n".join(
        [
            RUNTIME_JS.read_text(encoding="utf-8"),
            CATSYSTEM2_JS.read_text(encoding="utf-8"),
            WIN32_GDI_JS.read_text(encoding="utf-8"),
        ]
    )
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
        assert child.stdout.readline().strip() == "READY"

        events: list[dict[str, Any]] = []
        errors: list[Any] = []
        lock = threading.Lock()

        def on_msg(message: dict[str, Any], _data: Any) -> None:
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
        script.on("message", on_msg)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "DONE"
        assert _wait_for_count(events, lock, expected_count, timeout=3.0)
        time.sleep(0.2)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        primary: list[tuple[str, str]] = []
        for ev in captured:
            assert ev["stream"] == "catsystem2:text"
            assert ev["auto_select"] is True
            assert ev["priority"] == 100
            cleaned = clean_hook_event(ev, engine_id="catsystem2")
            assert cleaned is not None
            primary.append((cleaned.speaker, cleaned.text))

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        time.sleep(0.2)
        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.wait(timeout=5.0) == 0
        return primary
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


def test_catsystem2_live_cp932_sp2_and_backlog_speaker_on_ia32(tmp_path: Path) -> None:
    """Verify Path A (kcTaskStringPlane2 CP932 + backlog speaker pairing + ruby + wait marker filtering)."""
    d1 = "「（ああ、やっぱり[木霊/こだま]さんか）」"
    d2 = "妹にならともかく、俺にまで木の精霊が姿を見せるのは珍しい。"
    d3 = "今のは――\\@"
    scenario: list[tuple[str, Any]] = [
        # 1. Spoken line with backlog speaker + live display + 0xff wait marker + chapter title noise
        ("live", ("A", b"")),
        ("backlog", ("B", "立貴".encode("cp932"))),
        ("backlog", ("B", d1.encode("cp932"))),
        ("live", ("A", d1.encode("cp932"))),
        ("live", ("A", b"\xff")),
        ("backlog", ("B", "プロローグ".encode("cp932"))),
        ("sleep", 80),
        # 2. Narration: empty clear resets backlog speaker ('プロローグ' must NOT leak!)
        ("live", ("A", b"")),
        ("backlog", ("B", d2.encode("cp932"))),
        ("live", ("A", d2.encode("cp932"))),
        ("live", ("A", b"\xff")),
        ("sleep", 80),
        # 3. Short narration with \@ wait tag (must NOT self-pair as speaker!)
        ("live", ("A", b"")),
        ("backlog", ("B", d3.encode("cp932"))),
        ("live", ("A", d3.encode("cp932"))),
        ("sleep", 100),
    ]
    exe = _build_pe32_catsystem2_test_exe(tmp_path / "cs2_cp932.exe", wide_mode=False, scenario=scenario)
    primary = _run_cs2_frida_scenario(exe, expected_count=3)
    assert primary == [
        ("立貴", "「（ああ、やっぱり木霊さんか）」"),
        ("", d2),
        ("", "今のは――"),
    ]


def test_catsystem2_live_utf16_spu8_nameplate_and_ruby_on_ia32(tmp_path: Path) -> None:
    """Verify Path B (kcTaskStringPlaneUTF8 UTF-16LE + separate-this \\pc nameplate + \\uffff filtering)."""
    d1 = "「ん？　メッセージか」"
    d2 = "机の上のスマホを確認すると、[渚沙/なぎさ]からメッセージが届いてる。"
    scenario: list[tuple[str, Any]] = [
        # 1. Separate nameplate instance ("B") sends \pc涼太 right before dialogue instance ("A")
        ("live", ("A", "".encode("utf-16-le"))),
        ("live", ("B", "\\pc涼太".encode("utf-16-le"))),
        ("sleep", 5),
        ("live", ("A", d1.encode("utf-16-le"))),
        ("live", ("A", "\uffff".encode("utf-16-le"))),
        ("sleep", 80),
        # 2. Narration with bare \pc tag on nameplate + ruby in dialogue
        ("live", ("A", "".encode("utf-16-le"))),
        ("live", ("B", "\\pc".encode("utf-16-le"))),
        ("live", ("A", d2.encode("utf-16-le"))),
        ("live", ("A", "\uffff".encode("utf-16-le"))),
        ("sleep", 100),
    ]
    exe = _build_pe32_catsystem2_test_exe(tmp_path / "cs2_utf16.exe", wide_mode=True, scenario=scenario)
    primary = _run_cs2_frida_scenario(exe, expected_count=2)
    assert primary == [
        ("涼太", d1),
        ("", "机の上のスマホを確認すると、渚沙からメッセージが届いてる。"),
    ]


_ENGINE_DIR = ROOT_DIR / "tests" / "engine"
_HARUMINA_LAUNCHER = _ENGINE_DIR / "harumina_web_trial" / "harumina_trial.exe"
_HARUMINA_CS2 = _ENGINE_DIR / "harumina_web_trial" / "GameData" / "cs2.exe"
_ANA_LAUNCHER = _ENGINE_DIR / "VJ011842_ana_trial" / "–ñ‘©‚Ì‰Ä_A‚Ü‚Ù‚ë‚Î‚Ì–²‘ÌŒ±”Å.exe"
_ANA_CS2 = _ENGINE_DIR / "VJ011842_ana_trial" / "data" / "cs2.exe"


@pytest.mark.skipif(not _HARUMINA_CS2.is_file(), reason="Local harumina 2016 CatSystem2 sample not present")
def test_detects_local_harumina_2016_catsystem2_sample() -> None:
    expected = EngineProfile(
        "catsystem2",
        "CatSystem2",
        ("catsystem2.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    assert detect_engine(_HARUMINA_CS2) == expected
    if _HARUMINA_LAUNCHER.is_file():
        assert detect_engine(_HARUMINA_LAUNCHER) == expected


@pytest.mark.skipif(not _ANA_CS2.is_file(), reason="Local ana 2018 CatSystem2 sample not present")
def test_detects_local_ana_2018_catsystem2_sample() -> None:
    expected = EngineProfile(
        "catsystem2",
        "CatSystem2",
        ("catsystem2.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    assert detect_engine(_ANA_CS2) == expected
    if _ANA_LAUNCHER.is_file():
        assert detect_engine(_ANA_LAUNCHER) == expected
