"""Tests for SiglusEngine & RealLive detection, text cleaning, and Frida 17 hooks."""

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
SIGLUS_JS = SCRIPTS_DIR / "siglus.js"
REALLIVE_JS = SCRIPTS_DIR / "reallive.js"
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


def test_detects_siglus_variants_and_avoids_godot_collision(tmp_path: Path) -> None:
    expected = EngineProfile(
        "siglus",
        "SiglusEngine",
        ("siglus.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Standard executable names
    for exe_name in ("SiglusEngine.exe", "SiglusEngine_Steam.exe"):
        d = tmp_path / f"exe_{exe_name}"
        d.mkdir()
        exe = d / exe_name
        exe.write_bytes(b"stub")
        assert detect_engine(exe) == expected

    # 2. Outer Start.exe launcher above StartData/GameData/{SiglusEngine.exe, Scene.pck, Gameexe.dat}
    d_launcher = tmp_path / "siglus_launcher"
    gd = d_launcher / "StartData" / "GameData"
    gd.mkdir(parents=True)
    launcher = d_launcher / "Start.exe"
    launcher.write_bytes(b"stub")
    inner_exe = gd / "SiglusEngine.exe"
    inner_exe.write_bytes(b"stub")
    (gd / "Scene.pck").write_bytes(b"\x01\x02\x03\x04siglus")
    (gd / "Gameexe.dat").write_bytes(b"gameexe")
    assert detect_engine(launcher) == expected
    assert detect_engine(inner_exe) == expected

    # 3. Renamed executable + Scene.pck (non-GDPC) + Gameexe.dat
    d_renamed = tmp_path / "siglus_renamed"
    d_renamed.mkdir()
    renamed = d_renamed / "Loopers.exe"
    renamed.write_bytes(b"stub")
    (d_renamed / "Scene.pck").write_bytes(b"\x10\x20\x30\x40scene")
    (d_renamed / "Gameexe.dat").write_bytes(b"cfg")
    assert detect_engine(renamed) == expected

    # 4. PE metadata markers (UTF-16LE SiglusEngine / RTTI)
    d_pe = tmp_path / "siglus_pe"
    d_pe.mkdir()
    pe_exe = d_pe / "game.exe"
    pe_exe.write_bytes(b"MZ" + b"\x00" * 64 + b".?AVC_elm_mwnd_list@@\x00")
    assert detect_engine(pe_exe) == expected

    # 5. CRITICAL: Godot Scene.pck with b"GDPC" magic must classify as Godot, never Siglus
    d_godot = tmp_path / "godot_scene_pck"
    d_godot.mkdir()
    godot_exe = d_godot / "Game.exe"
    godot_exe.write_bytes(b"stub")
    (d_godot / "Scene.pck").write_bytes(b"GDPC\x03\x00\x00\x00payload")
    (d_godot / "Gameexe.dat").write_bytes(b"unrelated")
    assert detect_engine(godot_exe).engine_id == "godot"

    # 6. Negative: lone Scene.pck without Gameexe.dat and non-Siglus exe must NOT classify as Siglus
    d_neg = tmp_path / "not_siglus"
    d_neg.mkdir()
    neg_exe = d_neg / "other.exe"
    neg_exe.write_bytes(b"stub")
    (d_neg / "Scene.pck").write_bytes(b"\x00\x01\x02\x03other")
    assert detect_engine(neg_exe).engine_id != "siglus"


def test_detects_reallive_variants_and_avoids_false_positives(tmp_path: Path) -> None:
    expected = EngineProfile(
        "reallive",
        "RealLive",
        ("reallive.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Standard executable names
    for exe_name in ("RealLive.exe", "RealLiveMax.exe", "Kinetic.exe"):
        d = tmp_path / f"exe_{exe_name}"
        d.mkdir()
        exe = d / exe_name
        exe.write_bytes(b"stub")
        assert detect_engine(exe) == expected

    # 2. Outer Start.exe + REALLIVEDATA/{Gameexe.ini, Seen.txt, rl_d3d.dll}
    d_rl = tmp_path / "reallive_trial"
    rld = d_rl / "REALLIVEDATA"
    rld.mkdir(parents=True)
    launcher = d_rl / "Start.exe"
    launcher.write_bytes(b"stub")
    (rld / "Gameexe.ini").write_bytes(b'#CAPTION="Test"\r\n')
    (rld / "Seen.txt").write_bytes(b"\x00\x00\x00\x00seen")
    assert detect_engine(launcher) == expected

    # 3. Renamed exe + Gameexe.ini + DAT/Seen.txt
    d_dat = tmp_path / "reallive_dat"
    (d_dat / "DAT").mkdir(parents=True)
    exe_dat = d_dat / "game.exe"
    exe_dat.write_bytes(b"stub")
    (d_dat / "Gameexe.ini").write_bytes(b"#CAPTION=test")
    (d_dat / "DAT" / "Seen.txt").write_bytes(b"seen")
    assert detect_engine(exe_dat) == expected

    # 4. PE metadata marker
    d_pe = tmp_path / "reallive_pe"
    d_pe.mkdir()
    exe_pe = d_pe / "vn.exe"
    exe_pe.write_bytes(b"MZ" + b"\x00" * 64 + b"CCOM_MSGBK_START_READY\x00")
    assert detect_engine(exe_pe) == expected

    # 5. Negative: lone Gameexe.ini without Seen.txt or rl_d3d.dll must NOT classify as RealLive
    d_neg = tmp_path / "not_reallive"
    d_neg.mkdir()
    exe_neg = d_neg / "other.exe"
    exe_neg.write_bytes(b"stub")
    (d_neg / "Gameexe.ini").write_bytes(b"[Settings]\nfoo=bar\n")
    assert detect_engine(exe_neg).engine_id != "reallive"


def test_siglus_and_reallive_tag_cleaning_and_speaker_handling() -> None:
    assert strip_engine_tags("「うーん、すごいなー！\\nほんとにあるのかなー」\uffff", "siglus") == (
        "「うーん、すごいなー！\nほんとにあるのかなー」"
    )
    assert strip_engine_tags("「おはよう――」\\n元気？\x02", "reallive") == "「おはよう――」\n元気？"

    siglus_ev = clean_hook_event(
        {
            "stream": "siglus:text",
            "hook": "SiglusEngine",
            "label": "SiglusEngine · Lời thoại (siglus:text)",
            "speaker": "少年",
            "text": "「うーん、すごいなー！\n　ほんとにあるのかなー」",
            "encoding": "utf-16le",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="siglus",
    )
    assert siglus_ev is not None
    assert siglus_ev.speaker == "少年"
    assert siglus_ev.text == "「うーん、すごいなー！\n　ほんとにあるのかなー」"
    assert siglus_ev.auto_select is True
    assert siglus_ev.priority == 100

    # RealLive separate nameplate (`speakerHex`) + CP932 dialogue with Shift-JIS em-dash 0x815c ('―')
    rl_ev = clean_hook_event(
        {
            "stream": "reallive:text",
            "hook": "RealLive",
            "label": "RealLive · Lời thoại (reallive:text)",
            "speaker": "",
            "speakerHex": "美汐".encode("cp932").hex(),
            "rawHex": "「おはよう――」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="reallive",
    )
    assert rl_ev is not None
    assert rl_ev.speaker == "美汐"
    assert rl_ev.text == "「おはよう――」"
    assert rl_ev.auto_select is True
    assert rl_ev.priority == 100

    # RealLive inline 【Speaker】 format (NAME_MOD=0)
    rl_inline = clean_hook_event(
        {
            "stream": "reallive:text",
            "hook": "RealLive",
            "rawHex": "【主人公】「ただいま！」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="reallive",
    )
    assert rl_inline is not None
    assert rl_inline.speaker == "主人公"
    assert rl_inline.text == "「ただいま！」"


def _finish_pe32_exe(
    exe_path: Path,
    *,
    image_base: int,
    entry_rva: int,
    text: bytearray,
    rdata: bytearray,
    import_dir_rva: int,
    import_dir_size: int,
    data_vsize: int = 0x800,
    data_raw_bytes: bytes | None = None,
) -> Path:
    text_vsize = len(text)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text).ljust(text_raw_size, b"\x00")
    assert text_vsize <= 0x1000

    rdata_vsize = len(rdata)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_raw = bytes(rdata).ljust(rdata_raw_size, b"\x00")
    assert rdata_vsize <= 0x1000

    data_raw_size = _align_up(len(data_raw_bytes) if data_raw_bytes else 0x200, 0x200)
    data_raw = (data_raw_bytes or b"").ljust(data_raw_size, b"\x00")

    size_of_headers = 0x200
    text_file_ptr = size_of_headers
    rdata_file_ptr = text_file_ptr + text_raw_size
    data_file_ptr = rdata_file_ptr + rdata_raw_size
    size_of_image = 0x4000

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

    file_hdr = struct.pack(
        "<HHIIIHH",
        0x014C,  # IMAGE_FILE_MACHINE_I386
        3,
        0,
        0,
        0,
        0xE0,
        0x0102,  # EXECUTABLE_IMAGE | 32BIT_MACHINE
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
        0x1000,
        0x2000,
        image_base,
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
        3,  # IMAGE_SUBSYSTEM_WINDOWS_CUI
        0x0100,  # NX_COMPAT (no DYNAMIC_BASE for fixed-address test binary)
        0x100000,
        0x1000,
        0x100000,
        0x1000,
        0,
        16,
    )
    dirs = [(0, 0)] * 16
    dirs[1] = (import_dir_rva, import_dir_size)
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
        0x2000,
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
        0x3000,
        data_raw_size,
        data_file_ptr,
        0,
        0,
        0,
        0,
        0xC0000040,
    )

    headers = bytes(dos) + b"PE\x00\x00" + file_hdr + opt_fixed + opt_dirs + sec_text + sec_rdata + sec_data
    assert len(headers) <= size_of_headers
    exe_path.write_bytes(headers.ljust(size_of_headers, b"\x00") + text_raw + rdata_raw + data_raw)
    return exe_path


def _pack_msvc_wstring(text: str, heap_va: int) -> tuple[bytes, bytes | None]:
    """Pack a 24-byte MSVC x86 std::wstring (SSO if len < 8 else heap pointer)."""
    utf16 = text.encode("utf-16-le") + b"\x00\x00"
    nchars = len(text)
    if nchars < 8:
        buf = utf16.ljust(16, b"\x00")
        return buf + struct.pack("<II", nchars, 7), None
    cap = max(15, nchars)
    struct_bytes = struct.pack("<I12xII", heap_va, nchars, cap)
    return struct_bytes, utf16


def _build_pe32_siglus_test_exe(
    exe_path: Path,
    *,
    prologue_style: str,
    scenario: list[tuple[str, Any]],
) -> Path:
    """Build a native x86 PE32 exe mirroring SiglusEngine's overflow anchor, print_msg, and set_namae."""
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

    def rdata_add(blob: bytes, align: int = 4) -> int:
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

    dll_name_rva = rdata_add(b"KERNEL32.dll\x00", 2)
    iat_vas: dict[str, int] = {}
    for idx, fn_name in enumerate(k32_funcs):
        hn_rva = rdata_add(struct.pack("<H", 0) + fn_name.encode("ascii") + b"\x00", 2)
        struct.pack_into("<I", rdata, (int_rva - rdata_rva) + idx * 4, hn_rva)
        struct.pack_into("<I", rdata, (iat_rva - rdata_rva) + idx * 4, hn_rva)
        iat_vas[fn_name] = image_base + iat_rva + idx * 4
    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva, int_rva, 0, 0, dll_name_rva, iat_rva)

    ready_rva = rdata_add(b"READY\n", 4)
    done_rva = rdata_add(b"DONE\n", 4)

    # UTF-16LE SiglusEngine overflow message anchor
    anchor_rva = rdata_add("メッセージがオーバーフローしました。\x00".encode("utf-16-le"), 4)
    anchor_va = image_base + anchor_rva

    # Pre-pack 24-byte std::wstring structs in .rdata for every scenario string
    wstr_struct_dwords: list[tuple[int, ...]] = []
    for kind, val in scenario:
        if kind in ("namae", "msg"):
            # Reserve heap buffer first if len >= 8
            s = str(val)
            if len(s) >= 8:
                heap_rva = rdata_add(s.encode("utf-16-le") + b"\x00\x00", 4)
                ws_bytes, _ = _pack_msvc_wstring(s, image_base + heap_rva)
            else:
                ws_bytes, _ = _pack_msvc_wstring(s, 0)
            wstr_struct_dwords.append(struct.unpack("<6I", ws_bytes))
        else:
            wstr_struct_dwords.append(())

    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10
    wnd_obj_va = image_base + data_rva + 0x100

    text = bytearray()

    def text_cur_rva() -> int:
        return text_rva + len(text)

    def pad16() -> None:
        rem = len(text) % 16
        if rem:
            text.extend(b"\xcc" * (16 - rem))
        text.extend(b"\xcc" * 16)

    def emit_call(target_rva: int) -> None:
        next_rva = text_cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    # Helper prologues/epilogues matching 2018 (55 8b ec) vs 2024 (53 8b dc)
    if prologue_style == "vs2022_ebx":
        prologue = b"\x53\x8b\xdc\x83\xec\x08\x90\x90\x90\x90\x90\x90"
        epilogue = b"\x8b\xe5\x5b\xc3"
        # Actually use `mov esp, ebx; pop ebx; ret` -> 8b e3 5b c3
        epilogue = b"\x8b\xe3\x5b\xc3"
    else:
        prologue = b"\x55\x8b\xec\x83\xec\x08\x90\x90\x90\x90\x90\x90"
        epilogue = b"\x8b\xe5\x5d\xc3"

    # Pad start of .text with 16x 0xCC so function start finder always sees preceding cc cc
    text.extend(b"\xcc" * 16)

    # 1. set_namae (placed shortly before print_msg, just like real SiglusEngine!)
    #    __thiscall with caller cleanup `add esp, 0x18`; std::wstring at [esp+4]
    set_namae_rva = text_cur_rva()
    text.extend(prologue + b"\x90" * 16 + epilogue)
    pad16()

    # 2. print_msg: __thiscall with caller cleanup `add esp, 0x20`; std::wstring at [esp+12]
    #    Contains a conditional (never-taken) call to ov_fn so static discovery finds the unique call!
    print_msg_rva = text_cur_rva()
    text.extend(prologue)
    text.extend(b"\x31\xc0\x85\xc0\x74\x05")  # xor eax,eax; test eax,eax; jz +5 (skip call ov_fn)
    ov_call_patch_off = len(text)
    text.extend(b"\xe8\x00\x00\x00\x00")
    text.extend(b"\x90" * 12 + epilogue)
    pad16()

    # 3. ov_fn: references UTF-16LE anchor string via `push anchor_va`
    ov_fn_rva = text_cur_rva()
    text.extend(prologue)
    text.extend(b"\x68" + struct.pack("<I", anchor_va))
    text.extend(b"\x58")  # pop eax
    text.extend(b"\x90" * 12 + epilogue)
    pad16()

    # Patch `call ov_fn` inside print_msg
    ov_call_next = text_rva + ov_call_patch_off + 5
    struct.pack_into("<i", text, ov_call_patch_off + 1, ov_fn_rva - ov_call_next)

    # 4. c_wnd: single-call caller containing `call set_namae; add esp, 0x18` followed by `call print_msg; add esp, 0x20`
    c_wnd_rva = text_cur_rva()
    text.extend(prologue)
    text.extend(b"\x31\xc0\x85\xc0\x74\x16")  # never-taken static template block (22 bytes)
    text.extend(b"\x83\xec\x18")  # sub esp, 0x18 (3)
    emit_call(set_namae_rva)  # (5)
    text.extend(b"\x83\xc4\x18")  # add esp, 0x18 (3)
    text.extend(b"\x83\xec\x20")  # sub esp, 0x20 (3)
    emit_call(print_msg_rva)  # (5)
    text.extend(b"\x83\xc4\x20")  # add esp, 0x20 (3)  -> total = 22 bytes
    text.extend(epilogue)
    pad16()

    # 5. Entry point (_start)
    entry_rva = text_cur_rva()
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
        if kind == "namae":
            dwords = wstr_struct_dwords[idx]
            # Push 6 dwords in reverse so [esp+4] inside set_namae is the 24-byte std::wstring
            for dw in reversed(dwords):
                text.extend(b"\x68" + struct.pack("<I", dw))
            text.extend(b"\xb9" + struct.pack("<I", wnd_obj_va))
            emit_call(set_namae_rva)
            text.extend(b"\x83\xc4\x18")
        elif kind == "msg":
            dwords = wstr_struct_dwords[idx]
            # Push 6 dwords for std::wstring at [esp+12], then 2 dummy dwords (8 bytes) at [esp+4], [esp+8]
            for dw in reversed(dwords):
                text.extend(b"\x68" + struct.pack("<I", dw))
            text.extend(b"\x6a\x00\x6a\x00")
            text.extend(b"\xb9" + struct.pack("<I", wnd_obj_va))
            emit_call(print_msg_rva)
            text.extend(b"\x83\xc4\x20")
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

    return _finish_pe32_exe(
        exe_path,
        image_base=image_base,
        entry_rva=entry_rva,
        text=text,
        rdata=rdata,
        import_dir_rva=import_dir_rva,
        import_dir_size=40,
    )


def _encode_cp932_uchars(text: str) -> list[int]:
    raw = text.encode("cp932")
    out: list[int] = []
    i = 0
    while i < len(raw):
        b0 = raw[i]
        if (0x81 <= b0 <= 0x9F) or (0xE0 <= b0 <= 0xFC):
            out.append((b0 << 8) | raw[i + 1])
            i += 2
        else:
            out.append(b0)
            i += 1
    return out


def _build_pe32_reallive_test_exe(
    exe_path: Path,
    *,
    scenario: list[tuple[str, Any]],
) -> Path:
    """Build a native x86 PE32 exe mirroring RealLive's GDI32!GetGlyphOutlineA IAT -> glyphDraw -> charDraw chain."""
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

    def rdata_add(blob: bytes, align: int = 4) -> int:
        rdata_align(align)
        rva = rdata_cur_rva()
        rdata.extend(blob)
        return rva

    k32_funcs = ["GetStdHandle", "WriteFile", "ReadFile", "Sleep", "ExitProcess"]
    gdi_funcs = ["GetGlyphOutlineA"]

    import_dir_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * 60)  # 2 descriptors + null terminator

    k32_int_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * ((len(k32_funcs) + 1) * 4))
    k32_iat_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * ((len(k32_funcs) + 1) * 4))

    gdi_int_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * ((len(gdi_funcs) + 1) * 4))
    gdi_iat_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * ((len(gdi_funcs) + 1) * 4))

    k32_dll_rva = rdata_add(b"KERNEL32.dll\x00", 2)
    gdi_dll_rva = rdata_add(b"GDI32.dll\x00", 2)

    iat_vas: dict[str, int] = {}
    for idx, fn_name in enumerate(k32_funcs):
        hn_rva = rdata_add(struct.pack("<H", 0) + fn_name.encode("ascii") + b"\x00", 2)
        struct.pack_into("<I", rdata, (k32_int_rva - rdata_rva) + idx * 4, hn_rva)
        struct.pack_into("<I", rdata, (k32_iat_rva - rdata_rva) + idx * 4, hn_rva)
        iat_vas[fn_name] = image_base + k32_iat_rva + idx * 4

    for idx, fn_name in enumerate(gdi_funcs):
        hn_rva = rdata_add(struct.pack("<H", 0) + fn_name.encode("ascii") + b"\x00", 2)
        struct.pack_into("<I", rdata, (gdi_int_rva - rdata_rva) + idx * 4, hn_rva)
        struct.pack_into("<I", rdata, (gdi_iat_rva - rdata_rva) + idx * 4, hn_rva)
        iat_vas[fn_name] = image_base + gdi_iat_rva + idx * 4

    struct.pack_into("<IIIII", rdata, (import_dir_rva - rdata_rva), k32_int_rva, 0, 0, k32_dll_rva, k32_iat_rva)
    struct.pack_into("<IIIII", rdata, (import_dir_rva - rdata_rva) + 20, gdi_int_rva, 0, 0, gdi_dll_rva, gdi_iat_rva)

    ready_rva = rdata_add(b"READY\n", 4)
    done_rva = rdata_add(b"DONE\n", 4)

    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10

    text = bytearray()

    def text_cur_rva() -> int:
        return text_rva + len(text)

    def pad16() -> None:
        rem = len(text) % 16
        if rem:
            text.extend(b"\xcc" * (16 - rem))
        text.extend(b"\xcc" * 16)

    def emit_call(target_rva: int) -> None:
        next_rva = text_cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    text.extend(b"\xcc" * 16)

    # 1. glyph_raster_fn (exact RealLive pattern: `mov edi, [iat_GetGlyphOutlineA]`)
    glyph_raster_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec\x57")
    text.extend(b"\x8b\x3d" + struct.pack("<I", iat_vas["GetGlyphOutlineA"]))  # mov edi, [iat]
    text.extend(b"\x31\xc0\x5f\x5d\xc3")
    pad16()

    # 2. glyph_draw_fn (exact RealLive 0xa4fa0 prologue: `sub esp, 0x10; push ebx; mov ebx, [esp+0x28]; cmp ebx, 0x815c`)
    #    cdecl 12 args (caller does `add esp, 0x30`), uChar = args[4], glyphWidth = args[2]
    glyph_draw_rva = text_cur_rva()
    text.extend(b"\x83\xec\x10\x53\x8b\x5c\x24\x28")
    text.extend(b"\x81\xfb\x5c\x81\x00\x00")  # cmp ebx, 0x815c
    text.extend(b"\x75\x00")  # jnz +0
    text.extend(b"\x31\xc0\x85\xc0\x74\x05")  # never-taken call to glyph_raster_fn
    emit_call(glyph_raster_rva)
    text.extend(b"\x5b\x83\xc4\x10\xc3")
    pad16()

    # 3. char_draw_fn: cdecl(uChar, glyphWidth) -> pushes 12 args to glyph_draw_fn with args[4]=uChar, args[2]=glyphWidth
    char_draw_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec")
    # push args[11..5] = 0 (7 pushes)
    text.extend(b"\x6a\x00" * 7)
    # push args[4] = [ebp+8] (uChar)
    text.extend(b"\xff\x75\x08")
    # push args[3] = [ebp+12] (glyphHeight)
    text.extend(b"\xff\x75\x0c")
    # push args[2] = [ebp+12] (glyphWidth)
    text.extend(b"\xff\x75\x0c")
    # push args[1] = 0, args[0] = 0
    text.extend(b"\x6a\x00\x6a\x00")
    emit_call(glyph_draw_rva)
    text.extend(b"\x83\xc4\x30")
    text.extend(b"\x5d\xc3")
    pad16()

    # 4. Nameplate drawer helper (`add edi, 0x48; call char_draw_fn`)
    name_drawer_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec\x57")
    text.extend(b"\xff\x75\x0c\xff\x75\x08")  # push width, push uChar
    text.extend(b"\x83\xc7\x48")  # add edi, 0x48 -> nameplate site!
    emit_call(char_draw_rva)
    text.extend(b"\x83\xc4\x08\x5f\x5d\xc3")
    pad16()

    # 5. Dialogue drawer helper (`add edi, 0x20; call char_draw_fn`)
    dlg_drawer_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec\x57")
    text.extend(b"\xff\x75\x0c\xff\x75\x08")  # push width, push uChar
    text.extend(b"\x83\xc7\x20")  # add edi, 0x20 -> dialogue site!
    emit_call(char_draw_rva)
    text.extend(b"\x83\xc4\x08\x5f\x5d\xc3")
    pad16()

    # 6. Extra two static callers of char_draw_fn so fan-in == 4 (matching real RealLive >= 4)
    dummy_callers_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec\x31\xc0\x85\xc0\x74\x0a")
    emit_call(char_draw_rva)
    emit_call(char_draw_rva)
    text.extend(b"\x5d\xc3")
    pad16()

    # 7. UI drawer calling glyph_draw_fn directly (not via char_draw_fn)
    ui_drawer_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec")
    text.extend(b"\x6a\x00" * 7)
    text.extend(b"\xff\x75\x08")  # args[4] = uChar
    text.extend(b"\x6a\x18\x6a\x18\x6a\x00\x6a\x00")
    emit_call(glyph_draw_rva)
    text.extend(b"\x83\xc4\x30\x5d\xc3")
    pad16()

    # 8. Entry point (_start)
    entry_rva = text_cur_rva()
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc3")
    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc6")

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

    for kind, val in scenario:
        if kind == "name":
            for uch in _encode_cp932_uchars(val):
                text.extend(b"\x6a\x1b")  # width = 27
                text.extend(b"\x68" + struct.pack("<I", uch))
                emit_call(name_drawer_rva)
                text.extend(b"\x83\xc4\x08")
        elif kind == "dlg":
            txt, width = val
            for uch in _encode_cp932_uchars(txt):
                text.extend(b"\x6a" + bytes([width & 0xFF]))
                text.extend(b"\x68" + struct.pack("<I", uch))
                emit_call(dlg_drawer_rva)
                text.extend(b"\x83\xc4\x08")
        elif kind == "ui":
            for uch in _encode_cp932_uchars(val):
                text.extend(b"\x68" + struct.pack("<I", uch))
                emit_call(ui_drawer_rva)
                text.extend(b"\x83\xc4\x04")
        elif kind == "sleep":
            text.extend(
                b"\x68" + struct.pack("<I", int(val))
                + b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"])
            )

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

    return _finish_pe32_exe(
        exe_path,
        image_base=image_base,
        entry_rva=entry_rva,
        text=text,
        rdata=rdata,
        import_dir_rva=import_dir_rva,
        import_dir_size=60,
    )


def _run_pe32_frida_session(
    exe_path: Path,
    script_paths: tuple[Path, ...],
    expected_count: int,
) -> list[dict[str, Any]]:
    proc = subprocess.Popen(
        [str(exe_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    session = None
    script = None
    events: list[dict[str, Any]] = []
    errors: list[str] = []
    lock = threading.Lock()
    try:
        assert proc.stdout is not None and proc.stdin is not None
        assert proc.stdout.readline().strip() == b"READY"

        session = frida.attach(proc.pid)
        source = "\n;\n".join(p.read_text(encoding="utf-8") for p in script_paths)
        script = session.create_script(source)

        def _on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "text_event":
                    with lock:
                        events.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(str(message.get("description") or message))

        script.on("message", _on_message)
        script.load()

        proc.stdin.write(b"GO\r\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == b"DONE"
        assert _wait_for_count(events, lock, expected_count, timeout=4.0), f"events={events}, errors={errors}"
        time.sleep(0.20)
        assert not errors, f"Frida script errors: {errors}"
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
        if proc.stdin is not None:
            try:
                proc.stdin.write(b"EXIT\r\n")
                proc.stdin.flush()
            except Exception:
                pass
        try:
            proc.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)

    return events


@pytest.mark.parametrize("prologue_style", ["vs2015_ebp", "vs2022_ebx"])
def test_siglus_js_live_pe32_discovery_sso_multiline_and_speaker_reset(
    tmp_path: Path,
    prologue_style: str,
) -> None:
    scenario: list[tuple[str, Any]] = [
        # 1. SSO speaker (<8 chars) + SSO short dialogue (<8 chars)
        ("namae", "少年"),
        ("msg", "「うーん」"),
        ("sleep", 90),
        # 2. SSO speaker + multi-line heap dialogue (>=8 chars) coalesced within 25ms
        ("namae", "母親"),
        ("msg", "「そんなの、おとぎ話よ。"),
        ("msg", "　そろそろ寝ないと」"),
        ("sleep", 90),
        # 3. Exact redraw within 1100ms (must be deduplicated)
        ("namae", "母親"),
        ("msg", "「そんなの、おとぎ話よ。"),
        ("msg", "　そろそろ寝ないと」"),
        ("sleep", 90),
        # 4. Narration without set_namae (speaker must reset to "")
        ("msg", "そこは６台のベッドが並ぶ、病院の一般病室。"),
        ("sleep", 90),
    ]
    exe = _build_pe32_siglus_test_exe(
        tmp_path / f"siglus_{prologue_style}.exe",
        prologue_style=prologue_style,
        scenario=scenario,
    )
    raw_events = _run_pe32_frida_session(exe, (RUNTIME_JS, SIGLUS_JS, WIN32_GDI_JS), expected_count=3)
    cleaned = [clean_hook_event(ev, engine_id="siglus") for ev in raw_events]
    siglus_events = [c for c in cleaned if c is not None and c.stream == "siglus:text"]

    assert len(siglus_events) == 3, f"Unexpected events: {siglus_events}"
    assert siglus_events[0].speaker == "少年"
    assert siglus_events[0].text == "「うーん」"
    assert siglus_events[0].auto_select is True
    assert siglus_events[0].priority == 100

    assert siglus_events[1].speaker == "母親"
    assert siglus_events[1].text == "「そんなの、おとぎ話よ。\n　そろそろ寝ないと」"

    assert siglus_events[2].speaker == ""
    assert siglus_events[2].text == "そこは６台のベッドが並ぶ、病院の一般病室。"


def test_reallive_js_live_pe32_iat_discovery_nameplate_ruby_filter_and_ui_split(
    tmp_path: Path,
) -> None:
    scenario: list[tuple[str, Any]] = [
        # 1. Nameplate (`add edi, 0x48`) + typewriter dialogue (`add edi, 0x20`) with Shift-JIS 0x815c ('―')
        #    and interleaved small ruby glyph (width=12 vs dialogue width=31) that must be filtered out
        ("name", "美汐"),
        ("dlg", ("「おはよう", 31)),
        ("sleep", 15),
        ("dlg", ("ふり", 12)),  # furigana ruby -> filtered out!
        ("dlg", ("――」", 31)),
        ("sleep", 120),
        # 2. Exact redraw within 1100ms -> deduplicated
        ("name", "美汐"),
        ("dlg", ("「おはよう――」", 31)),
        ("sleep", 120),
        # 3. Inline 【Speaker】 dialogue without separate nameplate
        ("dlg", ("【主人公】「ただいま！」", 31)),
        ("sleep", 120),
        # 4. Plain narration
        ("dlg", ("静かな朝だった。", 31)),
        ("sleep", 120),
        # 5. Non-charDraw UI caller -> isolated on reallive:ui|* (auto_select=False)
        ("ui", "ロード画面"),
        ("sleep", 120),
    ]
    exe = _build_pe32_reallive_test_exe(tmp_path / "reallive_mock.exe", scenario=scenario)
    raw_events = _run_pe32_frida_session(exe, (RUNTIME_JS, REALLIVE_JS, WIN32_GDI_JS), expected_count=4)
    cleaned = [c for c in (clean_hook_event(ev, engine_id="reallive") for ev in raw_events) if c is not None]

    primary = [c for c in cleaned if c.stream == "reallive:text"]
    ui = [c for c in cleaned if c.stream.startswith("reallive:ui|")]

    assert len(primary) == 3, f"Unexpected primary events: {primary}"
    assert primary[0].speaker == "美汐"
    assert primary[0].text == "「おはよう――」"
    assert primary[0].auto_select is True
    assert primary[0].priority == 100

    assert primary[1].speaker == "主人公"
    assert primary[1].text == "「ただいま！」"

    assert primary[2].speaker == ""
    assert primary[2].text == "静かな朝だった。"

    assert len(ui) == 1
    assert ui[0].text == "ロード画面"
    assert ui[0].auto_select is False
    assert ui[0].priority == 40


_LOCAL_SIGLUS_2018 = ROOT_DIR / "tests" / "engine" / "VJ012598_ana_trial"
_LOCAL_SIGLUS_2024 = ROOT_DIR / "tests" / "engine" / "trial-loopers-plus"
_LOCAL_REALLIVE_2009 = ROOT_DIR / "tests" / "engine" / "NATUYUMENAGISA_Trial"


@pytest.mark.skipif(not _LOCAL_SIGLUS_2018.is_dir(), reason="Local SiglusEngine 2018 sample absent")
def test_local_siglus_2018_sample_detection() -> None:
    assert detect_engine(_LOCAL_SIGLUS_2018 / "Start.exe").engine_id == "siglus"
    assert detect_engine(_LOCAL_SIGLUS_2018 / "StartData" / "GameData" / "SiglusEngine.exe").engine_id == "siglus"


@pytest.mark.skipif(not _LOCAL_SIGLUS_2024.is_dir(), reason="Local SiglusEngine 2024 sample absent")
def test_local_siglus_2024_sample_detection() -> None:
    assert detect_engine(_LOCAL_SIGLUS_2024 / "Start.exe").engine_id == "siglus"
    assert detect_engine(_LOCAL_SIGLUS_2024 / "StartData" / "GameData" / "SiglusEngine.exe").engine_id == "siglus"


@pytest.mark.skipif(not _LOCAL_REALLIVE_2009.is_dir(), reason="Local RealLive 2009 sample absent")
def test_local_reallive_2009_sample_detection() -> None:
    assert detect_engine(_LOCAL_REALLIVE_2009 / "Start.exe").engine_id == "reallive"
    assert detect_engine(_LOCAL_REALLIVE_2009 / "RealLive.exe").engine_id == "reallive"
