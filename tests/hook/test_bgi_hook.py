"""Tests for BGI / Ethornell detection, tag/ruby cleaning, and Frida 17 hooks."""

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
BGI_JS = SCRIPTS_DIR / "bgi.js"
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


def _build_advhd_v2_arc(path: Path, entries: list[tuple[str, bytes]]) -> Path:
    idx_blob = bytearray()
    data_blob = bytearray()
    offset = 0
    for name, payload in entries:
        idx_blob.extend(struct.pack("<II", len(payload), offset))
        idx_blob.extend(name.encode("utf-16-le") + b"\x00\x00")
        data_blob.extend(payload)
        offset += len(payload)
    header = struct.pack("<II", len(entries), len(idx_blob))
    path.write_bytes(header + bytes(idx_blob) + bytes(data_blob))
    return path


def test_detects_bgi_variants_and_avoids_advhd_majiro_arc_collisions(tmp_path: Path) -> None:
    expected = EngineProfile(
        "bgi",
        "BGI / Ethornell",
        ("bgi.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Standard BGI.exe / Ethornell.exe
    for exe_name in ("BGI.exe", "Ethornell.exe"):
        d = tmp_path / f"exe_{exe_name}"
        d.mkdir()
        exe = d / exe_name
        exe.write_bytes(b"stub")
        assert detect_engine(exe) == expected

    # 2. Renamed executable with BGI.gdb / BGI.hvl / BGI.itl marker
    for marker in ("BGI.gdb", "BGI.hvl", "BGI.itl"):
        d = tmp_path / f"marker_{marker}"
        d.mkdir()
        exe = d / "game.exe"
        exe.write_bytes(b"stub")
        (d / marker).write_bytes(b"stub")
        assert detect_engine(exe) == expected

    # 3. Renamed executable with BURIKO ARC20 archive (BGI ARC v2) + dummy 10B data99000.arc
    d_arc2 = tmp_path / "bgi_arc20"
    d_arc2.mkdir()
    exe_arc2 = d_arc2 / "arcana_trial.exe"
    exe_arc2.write_bytes(b"stub")
    (d_arc2 / "data99000.arc").write_bytes(b"0123456789")
    (d_arc2 / "sysgrp.arc").write_bytes(b"BURIKO ARC20" + b"\x00" * 64)
    assert detect_engine(exe_arc2) == expected

    # 4. Renamed executable with PackFile archive (BGI ARC v1)
    d_arc1 = tmp_path / "bgi_packfile"
    d_arc1.mkdir()
    exe_arc1 = d_arc1 / "eustia.exe"
    exe_arc1.write_bytes(b"stub")
    (d_arc1 / "data01000.arc").write_bytes(b"PackFile    " + b"\x00" * 64)
    assert detect_engine(exe_arc1) == expected

    # 5. Unpacked executable carrying Ethornell metadata string (no .arc files)
    d_pe = tmp_path / "bgi_pe_marker"
    d_pe.mkdir()
    exe_pe = d_pe / "unpacked_vn.exe"
    exe_pe.write_bytes(b"MZ" + b"\x00" * 64 + b"Ethornell - BURIKO General Interpreter\x00")
    assert detect_engine(exe_pe) == expected

    # 6. Negative: AdvHD v2 Rio.arc must classify as advhd, NOT bgi
    d_adv = tmp_path / "advhd_v2"
    d_adv.mkdir()
    exe_adv = d_adv / "RenamedAdv.exe"
    exe_adv.write_bytes(b"stub")
    _build_advhd_v2_arc(d_adv / "Rio.arc", [("co_01.ws2", b"\x01\x02\x03\x04")])
    assert detect_engine(exe_adv).engine_id == "advhd"

    # 7. Negative: Majiro .arc and generic .arc must NOT classify as bgi
    d_maj = tmp_path / "majiro_arc"
    d_maj.mkdir()
    exe_maj = d_maj / "majiro.exe"
    exe_maj.write_bytes(b"stub")
    (d_maj / "data.arc").write_bytes(b"MajiroArcV3.000\x00" + b"\x00" * 64)
    assert detect_engine(exe_maj).engine_id != "bgi"


def test_bgi_tag_ruby_stripping_and_utf8_cp932_cleaning() -> None:
    # Real ArcanaAlchemia ruby syntax (<Rreading>base</R>) + lowercase & <ruby>
    assert (
        strip_engine_tags("「ど、どうしよう、<Rいお>唯央</R>ちゃん……」", "bgi")
        == "「ど、どうしよう、唯央ちゃん……」"
    )
    assert (
        strip_engine_tags("<rせん>千</r>の<ruby はとう>波濤</ruby>", "bgi")
        == "千の波濤"
    )
    # Formatting / control / break tags verified from BGI .rdata tables
    assert (
        strip_engine_tags(
            "<cFF0000><2x><L>重要</L></2x></c><cr>次<t500>の<fs32>行</fs><ev1>",
            "bgi",
        )
        == "重要\n次の行"
    )
    # Nested style inside ruby and ruby inside style
    assert strip_engine_tags("<Rいお><b>唯央</b></R>", "bgi") == "唯央"
    assert strip_engine_tags("<c#ff88aa><Rいお>唯央</R></c>", "bgi") == "唯央"
    # Plain prose with < / > comparisons or English words must stay intact
    prose = "a < b and c > d <event> <the> <cat>"
    assert strip_engine_tags(prose, "bgi") == prose

    # UTF-8 event with VM-paired speaker + ruby
    ev_utf8 = {
        "stream": "bgi:text",
        "hook": "BGI",
        "label": "BGI / Ethornell · Lời thoại (bgi:text)",
        "speaker": "？？？",
        "rawHex": "「ど、どうしよう、<Rいお>唯央</R>ちゃん……」".encode("utf-8").hex(),
        "encoding": "auto",
        "auto_select": True,
        "priority": 100,
    }
    cleaned_utf8 = clean_hook_event(ev_utf8, engine_id="bgi")
    assert cleaned_utf8 is not None
    assert cleaned_utf8.speaker == "？？？"
    assert cleaned_utf8.text == "「ど、どうしよう、唯央ちゃん……」"
    assert cleaned_utf8.auto_select is True
    assert cleaned_utf8.priority == 100

    # CP932 event with separate-instance speakerHex
    ev_cp932 = {
        "stream": "bgi:text",
        "hook": "BGI",
        "label": "BGI / Ethornell · Lời thoại (bgi:text)",
        "speaker": "",
        "speakerHex": "ティア".encode("cp932").hex(),
        "rawHex": "「シフトJISの<Rゆめ>夢</R>だよ！」".encode("cp932").hex(),
        "encoding": "auto",
        "auto_select": True,
        "priority": 100,
    }
    cleaned_cp932 = clean_hook_event(ev_cp932, engine_id="bgi")
    assert cleaned_cp932 is not None
    assert cleaned_cp932.speaker == "ティア"
    assert cleaned_cp932.text == "「シフトJISの夢だよ！」"


def _build_pe32_bgi_test_exe(
    exe_path: Path,
    *,
    with_rtti: bool,
    scenario: list[tuple[str, Any]],
) -> Path:
    """Build a minimal native x86 PE32 executable mirroring BGI's CProcDspMsgEx vtable layout.

    Supports both Tier 1 (MSVC x86 RTTI TypeDescriptor -> CompleteObjectLocator -> vtable[13])
    and Tier 2 (stripped RTTI, <L> tag xref inside vtable[15] -> vtable[13] ret 0x34).
    """
    image_base = 0x00400000
    text_rva = 0x1000
    rdata_rva = 0x2000
    data_rva = 0x3000

    # --- 1. Lay out .rdata (imports + strings + optional MSVC RTTI + 16-slot vtable) ---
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

    k32_funcs = [
        "GetStdHandle",
        "WriteFile",
        "ReadFile",
        "MultiByteToWideChar",
        "Sleep",
        "ExitProcess",
    ]

    # Reserve Import Directory (2 * 20 bytes) + INT + IAT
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

    struct.pack_into(
        "<IIIII",
        rdata,
        import_dir_rva - rdata_rva,
        int_rva,
        0,
        0,
        dll_name_rva,
        iat_rva,
    )

    ready_rva = rdata_add_bytes(b"READY\n", 4)
    done_rva = rdata_add_bytes(b"DONE\n", 4)
    l_tag_rva = rdata_add_bytes(b"<L>\x00</L>\x00", 4)

    # Store scenario byte payloads in .rdata
    payload_vas: list[int] = []
    for kind, val in scenario:
        if kind in ("mb932", "slot13"):
            raw = val if kind == "mb932" else val[1]
            rva = rdata_add_bytes(raw + b"\x00", 4)
            payload_vas.append(image_base + rva)
        else:
            payload_vas.append(0)

    # Optional MSVC x86 RTTI TypeDescriptor + CompleteObjectLocator
    col_va = 0
    if with_rtti:
        rdata_align(4)
        td_rva = rdata_cur_rva()
        rdata.extend(struct.pack("<II", 0, 0) + b".?AVCProcDspMsgEx@@\x00")
        rdata_align(4)
        col_rva = rdata_cur_rva()
        rdata.extend(struct.pack("<IIIII", 0, 0, 0, image_base + td_rva, 0))
        col_va = image_base + col_rva

    # Reserve vtable[-1] (COL pointer) + vtable[0..15] (16 slots)
    rdata_align(4)
    vt_meta_off = len(rdata)
    rdata.extend(struct.pack("<I", col_va))
    vt_slots_off = len(rdata)
    rdata.extend(b"\x00" * (16 * 4))

    # --- 2. Assemble .text ---
    text = bytearray()

    def text_cur_rva() -> int:
        return text_rva + len(text)

    def emit_rel_call(target_rva: int) -> None:
        next_rva = text_cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    # Generic dummy virtual slot stub
    dummy_slot_rva = text_cur_rva()
    text.extend(b"\x31\xc0" + b"\x90" * 16 + b"\xc3")
    text.extend(b"\xcc" * (32 - (len(text) % 32)))

    # slot[13]: CProcDspMsgEx::DisplayMessage (13 stack args, ret 0x34)
    slot13_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec" + b"\x90" * 16 + b"\xb8\x01\x00\x00\x00\x5d\xc2\x34\x00")
    text.extend(b"\xcc" * (32 - (len(text) % 32)))

    # slot[15]: tag parser referencing "<L>" via x86 push imm32
    slot15_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec\x68" + struct.pack("<I", image_base + l_tag_rva) + b"\x58\x5d\xc3")
    text.extend(b"\xcc" * (32 - (len(text) % 32)))

    # Helper: convert_cp932(const char *src) -> calls MultiByteToWideChar(932, 0, src, -1, wide_buf, 256)
    wide_buf_va = image_base + data_rva + 0x100
    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10

    convert_cp932_rva = text_cur_rva()
    text.extend(
        b"\x68" + struct.pack("<I", 256)  # push 256
        + b"\x68" + struct.pack("<I", wide_buf_va)  # push wide_buf
        + b"\x6a\xff"  # push -1
        + b"\xff\x74\x24\x10"  # push [esp+16] (src arg)
        + b"\x6a\x00"  # push 0
        + b"\x68" + struct.pack("<I", 932)  # push 932
        + b"\xff\x15" + struct.pack("<I", iat_vas["MultiByteToWideChar"])
        + b"\xc3"
    )
    text.extend(b"\xcc" * (16 - (len(text) % 16)))

    # Patch vtable[0..15] in .rdata
    for s in range(16):
        if s == 13:
            fn_rva = slot13_rva
        elif s == 15:
            fn_rva = slot15_rva
        else:
            fn_rva = dummy_slot_rva
        struct.pack_into("<I", rdata, vt_slots_off + s * 4, image_base + fn_rva)

    # Entry point (_start)
    entry_rva = text_cur_rva()
    # ebx = GetStdHandle(-11), esi = GetStdHandle(-10)
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc3")
    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc6")

    # WriteFile(hOut, "READY\n", 6, &written, 0)
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x06"
        + b"\x68" + struct.pack("<I", image_base + ready_rva)
        + b"\x53"
        + b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"])
    )
    # ReadFile(hIn, read_buf, 16, &written, 0) -> consumes full "GO\r\n" line
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x10"
        + b"\x68" + struct.pack("<I", read_buf_va)
        + b"\x56"
        + b"\xff\x15" + struct.pack("<I", iat_vas["ReadFile"])
    )

    for idx, (kind, val) in enumerate(scenario):
        if kind == "mb932":
            text.extend(b"\x68" + struct.pack("<I", payload_vas[idx]))
            emit_rel_call(convert_cp932_rva)
            text.extend(b"\x83\xc4\x04")  # add esp, 4
        elif kind == "slot13":
            this_val = int(val[0]) & 0xFFFFFFFF
            text_va = payload_vas[idx]
            # Push 13 args in reverse order (a12..a0), with a2 = text_va
            for a_idx in range(12, -1, -1):
                arg_val = text_va if a_idx == 2 else a_idx
                text.extend(b"\x68" + struct.pack("<I", arg_val))
            text.extend(b"\xb9" + struct.pack("<I", this_val))  # mov ecx, this_val
            emit_rel_call(slot13_rva)
        elif kind == "sleep":
            text.extend(
                b"\x68" + struct.pack("<I", int(val))
                + b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"])
            )

    # WriteFile(hOut, "DONE\n", 5, &written, 0)
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x05"
        + b"\x68" + struct.pack("<I", image_base + done_rva)
        + b"\x53"
        + b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"])
    )
    # Wait for "EXIT\n" before terminating so Frida detaches cleanly
    text.extend(
        b"\x6a\x00"
        + b"\x68" + struct.pack("<I", written_va)
        + b"\x6a\x05"
        + b"\x68" + struct.pack("<I", read_buf_va)
        + b"\x56"
        + b"\xff\x15" + struct.pack("<I", iat_vas["ReadFile"])
    )
    # ExitProcess(0)
    text.extend(b"\x6a\x00\xff\x15" + struct.pack("<I", iat_vas["ExitProcess"]))

    # --- 3. Build PE32 headers ---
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

    file_header = struct.pack(
        "<HHIIIHH",
        0x014C,  # IMAGE_FILE_MACHINE_I386
        3,  # NumberOfSections
        0,
        0,
        0,
        224,  # SizeOfOptionalHeader (PE32)
        0x0103,  # RELOCS_STRIPPED | EXECUTABLE_IMAGE | 32BIT_MACHINE
    )

    opt_fixed = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x010B,  # PE32
        14,
        0,
        text_raw_size,
        rdata_raw_size + data_raw_size,
        0,
        entry_rva,
        text_rva,
        rdata_rva,
        image_base,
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
        3,  # IMAGE_SUBSYSTEM_WINDOWS_CUI
        0,  # DllCharacteristics (fixed base 0x00400000)
        0x100000,
        0x1000,
        0x100000,
        0x1000,
        0,
        16,
    )

    dirs = [(0, 0)] * 16
    dirs[1] = (import_dir_rva, 40)  # IMPORT
    dirs[12] = (iat_rva, (len(k32_funcs) + 1) * 4)  # IAT
    opt_dirs = b"".join(struct.pack("<II", rva, sz) for rva, sz in dirs)

    sec_text = struct.pack(
        "<8sIIIIIIHHI",
        b".text\x00\x00\x00",
        text_vsize,
        text_rva,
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

    headers = (
        bytes(dos_header)
        + b"PE\x00\x00"
        + file_header
        + opt_fixed
        + opt_dirs
        + sec_text
        + sec_rdata
        + sec_data
    )
    assert len(headers) <= size_of_headers
    exe_path.write_bytes(headers.ljust(size_of_headers, b"\x00") + text_raw + rdata_raw + data_raw)
    return exe_path


def _run_bgi_frida_scenario(exe_path: Path, expected_count: int) -> list[tuple[str, str]]:
    bundle_src = "\n".join(
        [
            RUNTIME_JS.read_text(encoding="utf-8"),
            BGI_JS.read_text(encoding="utf-8"),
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
            assert ev["stream"] == "bgi:text"
            assert ev["auto_select"] is True
            assert ev["priority"] == 100
            cleaned = clean_hook_event(ev, engine_id="bgi")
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


def test_bgi_live_msvc_rtti_discovery_utf8_cp932_and_speakers_on_ia32(tmp_path: Path) -> None:
    """Verify Tier 1 (MSVC RTTI) on real x86 WoW64 PE32: UTF-8 + MB932 speaker, narration reset, CP932 nameplate, short narration."""
    line1 = "「ど、どうしよう、<Rいお>唯央</R>ちゃん……」"
    line2 = "皆が皆、想像もしていなかった事態に狼狽する。"
    line3 = "「シフトJISの<Rゆめ>夢</R>だよ！」"
    line4 = "まさか俺たちは――"

    scenario: list[tuple[str, Any]] = [
        # 1. UTF-8 dialogue paired with MB932 speaker + empty clear + duplicate redraw
        ("mb932", line1.encode("cp932")),
        ("mb932", "？？？".encode("cp932")),
        ("slot13", (0x11110001, line1.encode("utf-8"))),
        ("slot13", (0x11110001, b"")),
        ("slot13", (0x11110001, line1.encode("utf-8"))),
        ("sleep", 80),
        # 2. Narration without speaker (must NOT inherit '？？？')
        ("mb932", line2.encode("cp932")),
        ("slot13", (0x11110001, line2.encode("utf-8"))),
        ("sleep", 80),
        # 3. Separate-this CP932 nameplate + CP932 dialogue (older BGI 1.6x layout)
        ("slot13", (0x22220002, "ティア".encode("cp932"))),
        ("sleep", 5),
        ("slot13", (0x11110001, line3.encode("cp932"))),
        ("sleep", 80),
        # 4. Short punctuation-free narration (must flush after nameplate pair window)
        ("slot13", (0x11110001, line4.encode("utf-8"))),
        ("sleep", 120),
    ]
    exe = _build_pe32_bgi_test_exe(tmp_path / "BGI_rtti.exe", with_rtti=True, scenario=scenario)
    primary = _run_bgi_frida_scenario(exe, expected_count=4)
    assert primary == [
        ("？？？", "「ど、どうしよう、唯央ちゃん……」"),
        ("", line2),
        ("ティア", "「シフトJISの夢だよ！」"),
        ("", line4),
    ]


def test_bgi_live_pre_rtti_tag_vtable_discovery_on_ia32(tmp_path: Path) -> None:
    """Verify Tier 2 (no RTTI, <L> tag xref -> slot[15] -> slot[13] ret 0x34) mirroring BGI 1.5x (eustia)."""
    line1 = "「ルビー<rせいえい>精鋭</r>だ！」"
    scenario: list[tuple[str, Any]] = [
        ("slot13", (0x11110001, line1.encode("cp932"))),
        ("sleep", 100),
    ]
    exe = _build_pe32_bgi_test_exe(tmp_path / "BGI_nortti.exe", with_rtti=False, scenario=scenario)
    primary = _run_bgi_frida_scenario(exe, expected_count=1)
    assert primary == [("", "「ルビー精鋭だ！」")]


_ENGINE_DIR = ROOT_DIR / "tests" / "engine"
_EUSTIA_EXE = (
    _ENGINE_DIR
    / "eustia_webtrial0408"
    / "âq—ƒ‚Ìƒ†_[ƒXƒeƒBƒA_yWeb‘ÌŒ±”Å_z"
    / "âq—ƒ‚Ìƒ†_[ƒXƒeƒBƒA‘ÌŒ±”Å.exe"
)
_SENMOMO_EXE = _ENGINE_DIR / "senmomo_trial" / "senmomo_trial" / "BGI.exe"
_ARCANA_EXE = _ENGINE_DIR / "ArcanaAlchemia_trial" / "ArcanaAlchemia_trial" / "arcana_trial.exe"


@pytest.mark.skipif(not _EUSTIA_EXE.is_file(), reason="Local eustia 1.519.6 BGI sample not present")
def test_detects_local_eustia_2011_bgi_sample() -> None:
    assert detect_engine(_EUSTIA_EXE) == EngineProfile(
        "bgi",
        "BGI / Ethornell",
        ("bgi.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


@pytest.mark.skipif(not _SENMOMO_EXE.is_file(), reason="Local senmomo 1.626 BGI sample not present")
def test_detects_local_senmomo_2016_bgi_sample() -> None:
    assert detect_engine(_SENMOMO_EXE) == EngineProfile(
        "bgi",
        "BGI / Ethornell",
        ("bgi.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


@pytest.mark.skipif(not _ARCANA_EXE.is_file(), reason="Local ArcanaAlchemia 1.667.1 BGI sample not present")
def test_detects_local_arcana_2022_bgi_sample() -> None:
    assert detect_engine(_ARCANA_EXE) == EngineProfile(
        "bgi",
        "BGI / Ethornell",
        ("bgi.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
