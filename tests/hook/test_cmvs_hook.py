"""Tests for CMVS (CPZ5/CPZ6/CPZ7, x86 & x64) detection, tag/ruby/speaker cleaning, and Frida 17 hooks."""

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
CMVS_JS = SCRIPTS_DIR / "cmvs.js"
WIN32_GDI_JS = SCRIPTS_DIR / "win32_gdi.js"


def _wait_for_count(
    events: list[dict[str, Any]],
    lock: threading.Lock,
    expected: int,
    timeout: float = 5.0,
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


def test_detects_cmvs_variants_and_avoids_false_positives(tmp_path: Path) -> None:
    expected = EngineProfile(
        "cmvs",
        "CMVS",
        ("cmvs.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. CPZ5 / CPZ6 / CPZ7 / CPZ8 under data/pack/
    for magic in (b"CPZ5", b"CPZ6", b"CPZ7", b"CPZ8"):
        d = tmp_path / f"cmvs_{magic.decode()}"
        (d / "data" / "pack").mkdir(parents=True)
        exe = d / "cmvs32.exe"
        exe.write_bytes(b"stub")
        (d / "data" / "pack" / "script.cpz").write_bytes(magic + b"\x00" * 32)
        assert detect_engine(exe) == expected

    # 2. PS2 / PS3 compiled script headers
    for fname, magic in (("start.ps2", b"PS2A"), ("start.ps3", b"PS3\x00")):
        d = tmp_path / f"cmvs_{fname}"
        (d / "data" / "pack").mkdir(parents=True)
        exe = d / "game.exe"
        exe.write_bytes(b"stub")
        (d / "data" / "pack" / fname).write_bytes(magic + b"\x00" * 32)
        assert detect_engine(exe) == expected

    # 3. cmvs.cfg / initial.cfg header markers
    for cfg_name, hdr in (("cmvs.cfg", b"[CMVS_SYSTEM_MAIN]\r\n"), ("initial.cfg", b"[CMVS_INIT_CFG]\r\n")):
        d = tmp_path / f"cmvs_{cfg_name}"
        d.mkdir()
        exe = d / "game.exe"
        exe.write_bytes(b"stub")
        (d / cfg_name).write_bytes(hdr)
        assert detect_engine(exe) == expected

    # 4. cmvs64.exe + mog3x64.dll companion
    d_mog = tmp_path / "cmvs_mog"
    d_mog.mkdir()
    exe_mog = d_mog / "cmvs64.exe"
    exe_mog.write_bytes(b"stub")
    (d_mog / "mog3x64.dll").write_bytes(b"MZ" + b"\x00" * 32)
    assert detect_engine(exe_mog) == expected

    # 5. PE metadata & MSVC RTTI fallback
    for idx, marker in enumerate(
        (
            b"Purple Software CMVS INTERFACE\x00",
            b"CMVS_SYSTEM_MAIN\x00CMVS_INIT_CFG\x00",
            b".?AVCMainScriptCtrl@@\x00.?AVCScriptCommand@@\x00.?AVCMainFrameDraw@@\x00",
        )
    ):
        d = tmp_path / f"cmvs_pe_{idx}"
        d.mkdir()
        exe = d / "game.exe"
        exe.write_bytes(b"MZ" + b"\x00" * 64 + marker)
        assert detect_engine(exe) == expected

    # 6. Anti-collision: HARUKAZE ACV1 and bogus .cpz/.ps2/cmvs.cfg must NOT match cmvs
    d_acv = tmp_path / "harukaze_acv1"
    d_acv.mkdir()
    exe_acv = d_acv / "nora2.exe"
    exe_acv.write_bytes(b"stub")
    (d_acv / "arc0.dat").write_bytes(b"ACV1" + b"\x00" * 64)
    (d_acv / "script.dat").write_bytes(b"ACV1" + b"\x00" * 64)
    assert detect_engine(exe_acv).engine_id != "cmvs"

    d_bad = tmp_path / "bogus_cpz"
    d_bad.mkdir()
    exe_bad = d_bad / "other.exe"
    exe_bad.write_bytes(b"stub")
    (d_bad / "script.cpz").write_bytes(b"NOT_CPZ_HEADER_0000000")
    (d_bad / "start.ps2").write_bytes(b"NOT_PS2_HEADER_0000000")
    (d_bad / "cmvs.cfg").write_bytes(b"[UNRELATED_CONFIG]\r\n")
    assert detect_engine(exe_bad).engine_id != "cmvs"


def test_cmvs_tags_ruby_escapes_and_speaker_normalization() -> None:
    # 1. Ruby & bouten {base/reading} while keeping regular {braces} without '/'
    assert (
        strip_engine_tags(
            "『約束は、{相手/あなた}の未来を信じるからこそ成立しますものね』",
            "cmvs",
        )
        == "『約束は、相手の未来を信じるからこそ成立しますものね』"
    )
    assert (
        strip_engine_tags(
            "生まれて初めて目にした世界は、美しく、{逆さま/・・・}だった。{普通の括弧}",
            "cmvs",
        )
        == "生まれて初めて目にした世界は、美しく、逆さまだった。{普通の括弧}"
    )

    # 2. Escaped literals (\{, \}, \", \%, \@ -> \) and control tags (\n, \wc, \ws, \c, \t)
    assert (
        strip_engine_tags(
            r'\{a/b\} \"引用\" 100\% パス\@dir\n\wc強調\ws\c次\t行 C:\temp\cat.txt',
            "cmvs",
        )
        == '{a/b} "引用" 100% パス\\dir\n強調次行 C:\\temp\\cat.txt'
    )

    # 3. Speaker normalization (\wc...\ws, 【】, ruby inside name)
    for raw_sp, expected_sp in (
        (r"\wc？？？\ws", "？？？"),
        (r"\wc陸\ws", "陸"),
        (r"\wc春　姫\ws", "春　姫"),
        ("【春姫】", "春姫"),
        (r"\wc{春姫/はるひめ}\ws", "春姫"),
    ):
        ev = clean_hook_event(
            {
                "stream": "cmvs:text",
                "hook": "CMVS",
                "speaker": raw_sp,
                "text": "「わたしは、春姫」",
                "encoding": "cp932",
                "autoSelect": True,
                "priority": 100,
            },
            engine_id="cmvs",
        )
        assert ev is not None
        assert ev.speaker == expected_sp
        assert ev.text == "「わたしは、春姫」"


def _build_mock_cmvs_pe32(exe_path: Path, scenario: list[tuple[str, Any]]) -> None:
    """Build a runnable PE32 (x86 WoW64) executable mirroring classic CMVS 2008 (`cmvs.exe`):
    GDI32!GetGlyphOutlineA IAT -> L0 -> L1 (`ret 4` boundary!) -> L2 -> DrawMessageText (depth=3, 3 callers, \\{/}cs)
    + DrawName sibling right before DrawMessageText (2 callers, \\{/}) + internal helper callee (excluded).
    """
    image_base = 0x00400000
    text_rva = 0x1000
    rdata_rva = 0x2000
    data_rva = 0x3000

    rdata = bytearray()

    def rdata_add(blob: bytes, align: int = 4) -> int:
        rem = len(rdata) % align
        if rem:
            rdata.extend(b"\x00" * (align - rem))
        off = len(rdata)
        rdata.extend(blob)
        return rdata_rva + off

    k32_funcs = ["GetStdHandle", "WriteFile", "ReadFile", "Sleep", "ExitProcess"]
    gdi_funcs = ["GetGlyphOutlineA"]

    iat_rvas: dict[str, int] = {}
    import_dir_rva = rdata_add(b"\x00" * 60, 4)
    k32_name_rva = rdata_add(b"kernel32.dll\x00", 2)
    gdi_name_rva = rdata_add(b"gdi32.dll\x00", 2)

    k32_hn_rvas = [rdata_add(b"\x00\x00" + fn.encode("ascii") + b"\x00", 2) for fn in k32_funcs]
    gdi_hn_rvas = [rdata_add(b"\x00\x00" + fn.encode("ascii") + b"\x00", 2) for fn in gdi_funcs]

    k32_ilt_rva = rdata_add(b"".join(struct.pack("<I", r) for r in k32_hn_rvas) + b"\x00\x00\x00\x00", 4)
    gdi_ilt_rva = rdata_add(b"".join(struct.pack("<I", r) for r in gdi_hn_rvas) + b"\x00\x00\x00\x00", 4)
    k32_iat_rva = rdata_add(b"".join(struct.pack("<I", r) for r in k32_hn_rvas) + b"\x00\x00\x00\x00", 4)
    gdi_iat_rva = rdata_add(b"".join(struct.pack("<I", r) for r in gdi_hn_rvas) + b"\x00\x00\x00\x00", 4)

    for idx, fn in enumerate(k32_funcs):
        iat_rvas[fn] = k32_iat_rva + idx * 4
    for idx, fn in enumerate(gdi_funcs):
        iat_rvas[fn] = gdi_iat_rva + idx * 4

    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva, k32_ilt_rva, 0, 0, k32_name_rva, k32_iat_rva)
    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva + 20, gdi_ilt_rva, 0, 0, gdi_name_rva, gdi_iat_rva)

    ready_rva = rdata_add(b"READY\n\x00", 4)
    done_str_rva = rdata_add(b"DONE\n\x00", 4)

    encoded_ops: list[tuple[str, Any]] = []
    for kind, val in scenario:
        if kind in ("name", "text"):
            slot_idx, txt = val
            raw = str(txt).encode("cp932")
            s_va = image_base + rdata_add(raw + b"\x00", 4)
            encoded_ops.append((kind, (slot_idx, s_va)))
        elif kind == "ggo":
            encoded_ops.append(("ggo", int(val)))
        elif kind == "sleep":
            encoded_ops.append(("sleep", int(val)))

    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10
    gm_va = image_base + data_rva + 0x40
    mat2_va = image_base + data_rva + 0x80
    data_sec = bytearray(0x1000)

    def obj_va(slot_idx: int) -> int:
        return image_base + data_rva + 0x200 + slot_idx * 0x100

    text = bytearray()

    def cur_rva() -> int:
        return text_rva + len(text)

    def pad_cc16() -> None:
        rem = len(text) % 16
        if rem:
            text.extend(b"\xcc" * (16 - rem))

    def emit_call(target_rva: int) -> None:
        next_rva = cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    text.extend(b"\xcc" * 16)

    # L0: wraps GetGlyphOutlineA(NULL, uChar, 1, &gm, 0, NULL, &mat2)
    l0_rva = cur_rva()
    text.extend(b"\x55\x8b\xec")  # push ebp; mov ebp, esp
    text.extend(b"\x68" + struct.pack("<I", mat2_va))
    text.extend(b"\x6a\x00\x6a\x00")
    text.extend(b"\x68" + struct.pack("<I", gm_va))
    text.extend(b"\x6a\x01")
    text.extend(b"\xff\x75\x08")  # push [ebp+8]
    text.extend(b"\x6a\x00")
    text.extend(b"\xff\x15" + struct.pack("<I", image_base + iat_rvas["GetGlyphOutlineA"]))
    text.extend(b"\x5d\xc2\x04\x00")  # pop ebp; ret 4
    # Pad so next function (L1) lands on a 16-byte boundary IMMEDIATELY after `ret 4` (C2 04 00) like Haruiro 0x35d10!
    pad_cc16()
    text.extend(b"\x90" * 13 + b"\xc2\x04\x00")

    # L1: calls L0
    l1_rva = cur_rva()
    assert (l1_rva & 0xF) == 0
    text.extend(b"\x55\x8b\xec\xff\x75\x08")
    emit_call(l0_rva)
    text.extend(b"\x5d\xc2\x04\x00")
    pad_cc16()

    # L2: calls L1
    l2_rva = cur_rva()
    text.extend(b"\x55\x8b\xec\xff\x75\x08")
    emit_call(l1_rva)
    text.extend(b"\x5d\xc2\x04\x00")
    pad_cc16()

    # Helper (called by DrawMessageText -> must be excluded from DrawName!)
    helper_rva = cur_rva()
    text.extend(b"\x55\x8b\xec\x8b\x45\x08\x8a\x00")
    text.extend(b"\x3c\x5c\x3c\x7b\x3c\x2f\x3c\x7d")  # compares \, {, /, }
    text.extend(b"\x33\xc0\x5d\xc2\x04\x00")
    text.extend(b"\x90" * 0x60)
    pad_cc16()

    # DrawName sibling (before DrawMessageText, parses \{/}, NOT called by DrawMessageText, 2+ callers!)
    draw_name_rva = cur_rva()
    text.extend(b"\x55\x8b\xec\x8b\x45\x08\x8a\x00")
    text.extend(b"\x3c\x5c\x3c\x7b\x3c\x2f\x3c\x7d")  # compares \, {, /, }
    text.extend(b"\x33\xc0\x5d\xc2\x04\x00")
    text.extend(b"\x90" * 0x60)
    pad_cc16()

    # DrawMessageText (depth 3 above L0 via L2, parses \{/}cs, calls helper + L2, 3+ callers!)
    draw_text_rva = cur_rva()
    text.extend(b"\x55\x8b\xec\x8b\x45\x08\x8a\x00")
    text.extend(b"\x3c\x5c\x3c\x7b\x3c\x2f\x3c\x7d\x3c\x63\x3c\x73")  # compares \, {, /, }, c, s
    # Unexecuted branch referencing helper & L2 (ensures clean E8 edges without calling GetGlyphOutlineA on every text op)
    text.extend(b"\x33\xc0\x85\xc0\x74\x0d")
    text.extend(b"\x6a\x41")
    emit_call(l2_rva)
    text.extend(b"\x50")
    emit_call(helper_rva)
    text.extend(b"\x33\xc0\x5d\xc2\x04\x00")
    text.extend(b"\x90" * 0x80)
    pad_cc16()

    # Dummy extra caller stubs so DrawText has >=3 callers and DrawName has >=2 callers
    stub_rva = cur_rva()
    text.extend(b"\x6a\x00")
    emit_call(draw_text_rva)
    text.extend(b"\x6a\x00")
    emit_call(draw_text_rva)
    text.extend(b"\x6a\x00")
    emit_call(draw_name_rva)
    text.extend(b"\xc3")
    pad_cc16()

    # Entry point (includes an unexecuted E8 ref to stub_rva so stub_rva is a real MSVC function boundary!)
    entry_rva = cur_rva()
    text.extend(b"\x33\xc0\x85\xc0\x74\x05")
    emit_call(stub_rva)
    # WriteFile(GetStdHandle(-11), "READY\n", 6, &written, NULL)
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", image_base + iat_rvas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x06")
    text.extend(b"\x68" + struct.pack("<I", image_base + ready_rva) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", image_base + iat_rvas["WriteFile"]))

    # ReadFile(GetStdHandle(-10), &read_buf, 1, &written, NULL)
    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", image_base + iat_rvas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x01")
    text.extend(b"\x68" + struct.pack("<I", read_buf_va) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", image_base + iat_rvas["ReadFile"]))

    for kind, val in encoded_ops:
        if kind == "name":
            slot_idx, s_va = val
            text.extend(b"\xb9" + struct.pack("<I", obj_va(slot_idx)))
            text.extend(b"\x68" + struct.pack("<I", s_va))
            emit_call(draw_name_rva)
        elif kind == "text":
            slot_idx, s_va = val
            text.extend(b"\xb9" + struct.pack("<I", obj_va(slot_idx)))
            text.extend(b"\x68" + struct.pack("<I", s_va))
            emit_call(draw_text_rva)
        elif kind == "ggo":
            text.extend(b"\x68" + struct.pack("<I", val))
            emit_call(l0_rva)
        elif kind == "sleep":
            text.extend(b"\x68" + struct.pack("<I", val))
            text.extend(b"\xff\x15" + struct.pack("<I", image_base + iat_rvas["Sleep"]))

    # WriteFile(GetStdHandle(-11), "DONE\n", 5, &written, NULL)
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", image_base + iat_rvas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x05")
    text.extend(b"\x68" + struct.pack("<I", image_base + done_str_rva) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", image_base + iat_rvas["WriteFile"]))

    # Sleep(80); ExitProcess(0)
    text.extend(b"\x6a\x50\xff\x15" + struct.pack("<I", image_base + iat_rvas["Sleep"]))
    text.extend(b"\x6a\x00\xff\x15" + struct.pack("<I", image_base + iat_rvas["ExitProcess"]))

    file_align = 0x200
    sec_align = 0x1000
    headers_size = 0x400

    text_raw_sz = _align_up(len(text), file_align)
    rdata_raw_sz = _align_up(len(rdata), file_align)
    data_raw_sz = _align_up(len(data_sec), file_align)
    size_of_image = data_rva + _align_up(len(data_sec), sec_align)

    pe_off = 0x80
    opt_size = 0xE0
    hdr = bytearray(headers_size)
    hdr[0:2] = b"MZ"
    struct.pack_into("<I", hdr, 0x3C, pe_off)
    hdr[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", hdr, pe_off + 4, 0x014C, 3, 0, 0, 0, opt_size, 0x0102)

    opt_off = pe_off + 24
    struct.pack_into(
        "<HBBIIIIIII",
        hdr,
        opt_off,
        0x010B,
        14,
        0,
        text_raw_sz,
        rdata_raw_sz + data_raw_sz,
        0,
        entry_rva,
        text_rva,
        rdata_rva,
        image_base,
    )
    struct.pack_into(
        "<IIHHHHHHIIIIHH",
        hdr,
        opt_off + 32,
        sec_align,
        file_align,
        5,
        1,
        0,
        0,
        5,
        1,
        0,
        size_of_image,
        headers_size,
        0,
        3,
        0,
    )
    struct.pack_into("<IIIIII", hdr, opt_off + 72, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)
    struct.pack_into("<II", hdr, opt_off + 96 + 8, import_dir_rva, 60)

    sec_off = opt_off + opt_size
    sec_specs = [
        (b".text\x00\x00\x00", len(text), text_rva, text_raw_sz, 0x60000020),
        (b".rdata\x00\x00", len(rdata), rdata_rva, rdata_raw_sz, 0x40000040),
        (b".data\x00\x00\x00", len(data_sec), data_rva, data_raw_sz, 0xC0000040),
    ]
    raw_cursor = headers_size
    for idx, (sname, vsz, rva, rsz, chars) in enumerate(sec_specs):
        s = sec_off + idx * 40
        hdr[s : s + 8] = sname
        struct.pack_into("<IIIIIIHHI", hdr, s + 8, vsz, rva, rsz, raw_cursor, 0, 0, 0, 0, chars)
        raw_cursor += rsz

    exe_path.write_bytes(
        bytes(hdr)
        + bytes(text).ljust(text_raw_sz, b"\x00")
        + bytes(rdata).ljust(rdata_raw_sz, b"\x00")
        + bytes(data_sec).ljust(data_raw_sz, b"\x00")
    )


def _build_mock_cmvs_pe64(exe_path: Path, scenario: list[tuple[str, Any]]) -> None:
    """Build a runnable PE64 (x64) executable mirroring modern CMVS 2021 (`cmvs64.exe`):
    .pdata RUNTIME_FUNCTION table + RIP-relative GDI32!GetGlyphOutlineA IAT -> L0 -> L1 ->
    DrawMessageText (depth=2, 3 callers, \\{/}cs) + DrawName/Choice sibling right AFTER DrawMessageText (2 callers, \\{/}).
    """
    image_base = 0x140000000
    text_rva = 0x1000
    rdata_rva = 0x2000
    pdata_rva = 0x3000
    data_rva = 0x4000

    rdata = bytearray()

    def rdata_add(blob: bytes, align: int = 8) -> int:
        rem = len(rdata) % align
        if rem:
            rdata.extend(b"\x00" * (align - rem))
        off = len(rdata)
        rdata.extend(blob)
        return rdata_rva + off

    k32_funcs = ["GetStdHandle", "WriteFile", "ReadFile", "Sleep", "ExitProcess"]
    gdi_funcs = ["GetGlyphOutlineA"]

    iat_rvas: dict[str, int] = {}
    import_dir_rva = rdata_add(b"\x00" * 60, 8)
    k32_name_rva = rdata_add(b"kernel32.dll\x00", 2)
    gdi_name_rva = rdata_add(b"gdi32.dll\x00", 2)

    k32_hn_rvas = [rdata_add(b"\x00\x00" + fn.encode("ascii") + b"\x00", 2) for fn in k32_funcs]
    gdi_hn_rvas = [rdata_add(b"\x00\x00" + fn.encode("ascii") + b"\x00", 2) for fn in gdi_funcs]

    k32_ilt_rva = rdata_add(b"".join(struct.pack("<Q", r) for r in k32_hn_rvas) + b"\x00" * 8, 8)
    gdi_ilt_rva = rdata_add(b"".join(struct.pack("<Q", r) for r in gdi_hn_rvas) + b"\x00" * 8, 8)
    k32_iat_rva = rdata_add(b"".join(struct.pack("<Q", r) for r in k32_hn_rvas) + b"\x00" * 8, 8)
    gdi_iat_rva = rdata_add(b"".join(struct.pack("<Q", r) for r in gdi_hn_rvas) + b"\x00" * 8, 8)

    for idx, fn in enumerate(k32_funcs):
        iat_rvas[fn] = k32_iat_rva + idx * 8
    for idx, fn in enumerate(gdi_funcs):
        iat_rvas[fn] = gdi_iat_rva + idx * 8

    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva, k32_ilt_rva, 0, 0, k32_name_rva, k32_iat_rva)
    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva + 20, gdi_ilt_rva, 0, 0, gdi_name_rva, gdi_iat_rva)

    ready_rva = rdata_add(b"READY\n\x00", 8)
    done_str_rva = rdata_add(b"DONE\n\x00", 8)
    unwind_rva = rdata_add(b"\x01\x00\x00\x00", 4)

    encoded_ops: list[tuple[str, Any]] = []
    for kind, val in scenario:
        if kind in ("name", "text"):
            slot_idx, txt = val
            raw = str(txt).encode("cp932")
            s_rva = rdata_add(raw + b"\x00", 8)
            encoded_ops.append((kind, (slot_idx, s_rva)))
        elif kind == "ggo":
            encoded_ops.append(("ggo", int(val)))
        elif kind == "sleep":
            encoded_ops.append(("sleep", int(val)))

    written_rva = data_rva + 0x00
    read_buf_rva = data_rva + 0x10
    gm_rva = data_rva + 0x40
    mat2_rva = data_rva + 0x80
    data_sec = bytearray(0x1000)

    def obj_rva(slot_idx: int) -> int:
        return data_rva + 0x200 + slot_idx * 0x100

    text = bytearray()
    pdata_entries: list[tuple[int, int]] = []

    def cur_rva() -> int:
        return text_rva + len(text)

    def pad_cc16() -> None:
        rem = len(text) % 16
        if rem:
            text.extend(b"\xcc" * (16 - rem))

    def emit_call(target_rva: int) -> None:
        next_rva = cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    def emit_call_iat(fn_name: str) -> None:
        next_rva = cur_rva() + 6
        text.extend(b"\xff\x15" + struct.pack("<i", iat_rvas[fn_name] - next_rva))

    def emit_lea_reg(reg_code: int, target_rva: int) -> None:
        # lea r64, [rip + disp32]; reg_code: 0=rax, 1=rcx, 2=rdx, 8=r8, 9=r9
        rex = 0x4C if reg_code >= 8 else 0x48
        modrm = ((reg_code & 7) << 3) | 5
        next_rva = cur_rva() + 7
        text.extend(bytes([rex, 0x8D, modrm]) + struct.pack("<i", target_rva - next_rva))

    text.extend(b"\xcc" * 16)

    # L0: calls [rip + GetGlyphOutlineA] with 7 Win64 args (safe NULL HDC)
    l0_rva = cur_rva()
    text.extend(b"\x48\x83\xec\x48")  # sub rsp, 0x48
    emit_lea_reg(0, mat2_rva)
    text.extend(b"\x48\x89\x44\x24\x30")  # [rsp+0x30] = &mat2
    text.extend(b"\x48\xc7\x44\x24\x28\x00\x00\x00\x00")  # [rsp+0x28] = NULL
    text.extend(b"\xc7\x44\x24\x20\x00\x00\x00\x00")  # [rsp+0x20] = 0
    emit_lea_reg(9, gm_rva)  # r9 = &gm
    text.extend(b"\x41\xb8\x01\x00\x00\x00")  # r8d = 1
    text.extend(b"\x8b\xd1")  # mov edx, ecx (uChar)
    text.extend(b"\x33\xc9")  # xor ecx, ecx (NULL hdc)
    emit_call_iat("GetGlyphOutlineA")
    text.extend(b"\x48\x83\xc4\x48\xc3")
    pdata_entries.append((l0_rva, cur_rva()))
    pad_cc16()

    # L1: calls L0
    l1_rva = cur_rva()
    text.extend(b"\x48\x83\xec\x28")
    emit_call(l0_rva)
    text.extend(b"\x48\x83\xc4\x28\xc3")
    pdata_entries.append((l1_rva, cur_rva()))
    pad_cc16()

    # Helper (called by DrawMessageText -> excluded from DrawName)
    helper_rva = cur_rva()
    text.extend(b"\x8a\x02\x3c\x5c\x3c\x7b\x3c\x2f\x3c\x7d\x33\xc0\xc3")
    text.extend(b"\x90" * 0x50)
    pdata_entries.append((helper_rva, cur_rva()))
    pad_cc16()

    # DrawMessageText (depth 2 above L0 via L1, 3+ callers, parses \{/}cs, calls L1 & helper)
    draw_text_rva = cur_rva()
    text.extend(b"\x48\x83\xec\x28")
    text.extend(b"\x8a\x02\x3c\x5c\x3c\x7b\x3c\x2f\x3c\x7d\x3c\x63\x3c\x73")
    text.extend(b"\x33\xc0\x85\xc0\x74\x0a")
    emit_call(l1_rva)
    emit_call(helper_rva)
    text.extend(b"\x48\x83\xc4\x28\xc3")
    text.extend(b"\x90" * 0x80)
    pdata_entries.append((draw_text_rva, cur_rva()))
    pad_cc16()

    # DrawName/Choice sibling right AFTER DrawMessageText (2+ callers, parses \{/})
    draw_name_rva = cur_rva()
    text.extend(b"\x48\x83\xec\x28")
    text.extend(b"\x8a\x02\x3c\x5c\x3c\x7b\x3c\x2f\x3c\x7d")
    text.extend(b"\x48\x83\xc4\x28\xc3")
    text.extend(b"\x90" * 0x60)
    pdata_entries.append((draw_name_rva, cur_rva()))
    pad_cc16()

    # Extra caller stub so DrawMessageText has >=3 callers and DrawName has >=2 callers
    stub_rva = cur_rva()
    text.extend(b"\x48\x83\xec\x28")
    emit_call(draw_text_rva)
    emit_call(draw_text_rva)
    emit_call(draw_name_rva)
    text.extend(b"\x48\x83\xc4\x28\xc3")
    pdata_entries.append((stub_rva, cur_rva()))
    pad_cc16()

    # Entry point
    entry_rva = cur_rva()
    text.extend(b"\x48\x83\xec\x38")  # sub rsp, 0x38 (keeps 16-byte stack alignment + 5th arg slot)

    # WriteFile(GetStdHandle(-11), "READY\n", 6, &written, NULL)
    text.extend(b"\xb9\xf5\xff\xff\xff")  # mov ecx, -11
    emit_call_iat("GetStdHandle")
    text.extend(b"\x48\x89\xc1")  # mov rcx, rax
    emit_lea_reg(2, ready_rva)  # rdx = "READY\n"
    text.extend(b"\x41\xb8\x06\x00\x00\x00")  # r8d = 6
    emit_lea_reg(9, written_rva)  # r9 = &written
    text.extend(b"\x48\xc7\x44\x24\x20\x00\x00\x00\x00")  # [rsp+0x20] = NULL
    emit_call_iat("WriteFile")

    # ReadFile(GetStdHandle(-10), &read_buf, 1, &written, NULL)
    text.extend(b"\xb9\xf6\xff\xff\xff")  # mov ecx, -10
    emit_call_iat("GetStdHandle")
    text.extend(b"\x48\x89\xc1")
    emit_lea_reg(2, read_buf_rva)
    text.extend(b"\x41\xb8\x01\x00\x00\x00")
    emit_lea_reg(9, written_rva)
    text.extend(b"\x48\xc7\x44\x24\x20\x00\x00\x00\x00")
    emit_call_iat("ReadFile")

    for kind, val in encoded_ops:
        if kind == "name":
            slot_idx, s_rva = val
            emit_lea_reg(1, obj_rva(slot_idx))  # rcx = self
            emit_lea_reg(2, s_rva)  # rdx = text
            emit_call(draw_name_rva)
        elif kind == "text":
            slot_idx, s_rva = val
            emit_lea_reg(1, obj_rva(slot_idx))  # rcx = self
            emit_lea_reg(2, s_rva)  # rdx = text
            emit_call(draw_text_rva)
        elif kind == "ggo":
            text.extend(b"\xb9" + struct.pack("<I", val))
            emit_call(l0_rva)
        elif kind == "sleep":
            text.extend(b"\xb9" + struct.pack("<I", val))
            emit_call_iat("Sleep")

    # WriteFile(GetStdHandle(-11), "DONE\n", 5, &written, NULL)
    text.extend(b"\xb9\xf5\xff\xff\xff")
    emit_call_iat("GetStdHandle")
    text.extend(b"\x48\x89\xc1")
    emit_lea_reg(2, done_str_rva)
    text.extend(b"\x41\xb8\x05\x00\x00\x00")
    emit_lea_reg(9, written_rva)
    text.extend(b"\x48\xc7\x44\x24\x20\x00\x00\x00\x00")
    emit_call_iat("WriteFile")

    # Sleep(100); ExitProcess(0)
    text.extend(b"\xb9\x64\x00\x00\x00")
    emit_call_iat("Sleep")
    text.extend(b"\x33\xc9")
    emit_call_iat("ExitProcess")
    pdata_entries.append((entry_rva, cur_rva()))

    pdata = bytearray()
    for b, e in sorted(pdata_entries):
        pdata.extend(struct.pack("<III", b, e, unwind_rva))

    file_align = 0x200
    sec_align = 0x1000
    headers_size = 0x400

    text_raw_sz = _align_up(len(text), file_align)
    rdata_raw_sz = _align_up(len(rdata), file_align)
    pdata_raw_sz = _align_up(len(pdata), file_align)
    data_raw_sz = _align_up(len(data_sec), file_align)
    size_of_image = data_rva + _align_up(len(data_sec), sec_align)

    pe_off = 0x80
    opt_size = 0xF0
    hdr = bytearray(headers_size)
    hdr[0:2] = b"MZ"
    struct.pack_into("<I", hdr, 0x3C, pe_off)
    hdr[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", hdr, pe_off + 4, 0x8664, 4, 0, 0, 0, opt_size, 0x0022)

    opt_off = pe_off + 24
    struct.pack_into(
        "<HBBIIIIIQ",
        hdr,
        opt_off,
        0x020B,
        14,
        0,
        text_raw_sz,
        rdata_raw_sz + pdata_raw_sz + data_raw_sz,
        0,
        entry_rva,
        text_rva,
        image_base,
    )
    struct.pack_into(
        "<IIHHHHHHIIIIHH",
        hdr,
        opt_off + 32,
        sec_align,
        file_align,
        6,
        0,
        0,
        0,
        6,
        0,
        0,
        size_of_image,
        headers_size,
        0,
        3,
        0,
    )
    struct.pack_into("<QQQQII", hdr, opt_off + 72, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)
    dd_off = opt_off + 112
    struct.pack_into("<II", hdr, dd_off + 8, import_dir_rva, 60)
    struct.pack_into("<II", hdr, dd_off + 24, pdata_rva, len(pdata))

    sec_off = opt_off + opt_size
    sec_specs = [
        (b".text\x00\x00\x00", len(text), text_rva, text_raw_sz, 0x60000020),
        (b".rdata\x00\x00", len(rdata), rdata_rva, rdata_raw_sz, 0x40000040),
        (b".pdata\x00\x00", len(pdata), pdata_rva, pdata_raw_sz, 0x40000040),
        (b".data\x00\x00\x00", len(data_sec), data_rva, data_raw_sz, 0xC0000040),
    ]
    raw_cursor = headers_size
    for idx, (sname, vsz, rva, rsz, chars) in enumerate(sec_specs):
        s = sec_off + idx * 40
        hdr[s : s + 8] = sname
        struct.pack_into("<IIIIIIHHI", hdr, s + 8, vsz, rva, rsz, raw_cursor, 0, 0, 0, 0, chars)
        raw_cursor += rsz

    exe_path.write_bytes(
        bytes(hdr)
        + bytes(text).ljust(text_raw_sz, b"\x00")
        + bytes(rdata).ljust(rdata_raw_sz, b"\x00")
        + bytes(pdata).ljust(pdata_raw_sz, b"\x00")
        + bytes(data_sec).ljust(data_raw_sz, b"\x00")
    )


def _run_cmvs_scenario(exe_path: Path, expected_events: int) -> list[dict[str, Any]]:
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

    def on_message(message: dict[str, Any], _data: Any) -> None:
        if message.get("type") == "send":
            payload = message.get("payload")
            if isinstance(payload, dict) and payload.get("type") == "text_event":
                with lock:
                    events.append(payload)
        elif message.get("type") == "error":
            errors.append(str(message.get("stack") or message.get("description") or message))

    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        assert ready_line.strip() == b"READY", f"Mock PE did not signal READY: {ready_line!r}"

        session = frida.attach(proc.pid)
        bundle = "\n;\n".join(
            [
                RUNTIME_JS.read_text(encoding="utf-8"),
                CMVS_JS.read_text(encoding="utf-8"),
                WIN32_GDI_JS.read_text(encoding="utf-8"),
            ]
        )
        script = session.create_script(bundle)
        script.on("message", on_message)
        script.load()

        assert proc.stdin is not None
        proc.stdin.write(b"\n")
        proc.stdin.flush()

        done_line = proc.stdout.readline()
        assert done_line.strip() == b"DONE", f"Mock PE did not signal DONE: {done_line!r}"

        _wait_for_count(events, lock, expected_events, timeout=4.0)
        time.sleep(0.15)
        assert not errors, f"Frida errors: {errors}"
        with lock:
            return list(events)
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
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def test_cmvs_frida17_classic_x86_pe32(tmp_path: Path) -> None:
    exe = tmp_path / "mock_cmvs_2008.exe"
    scenario: list[tuple[str, Any]] = [
        # 1. Spoken line with \wc...\ws speaker + GetGlyphOutlineA GDI call (must be suppressed!)
        ("name", (0, r"\wc陸\ws")),
        ("text", (0, "「ぬわっ！？」")),
        ("ggo", 0x97A4),
        ("sleep", 60),
        # 2. Narration line (no DrawName -> speaker resets to "")
        ("text", (0, "突然の轟音に、俺はベッドから飛び起きる。")),
        ("sleep", 60),
        # 3. Redraw duplicate of same line within 1100ms (must be suppressed!)
        ("text", (0, "突然の轟音に、俺はベッドから飛び起きる。")),
        ("sleep", 60),
        # 4. Two consecutive spoken lines by same speaker (both must keep speaker!)
        ("name", (0, r"\wc女の子\ws")),
        ("text", (0, r"「お兄ちゃん、まだ寝てたの？\n昨日約束してたのに！」")),
        ("sleep", 60),
        ("name", (0, r"\wc女の子\ws")),
        ("text", (0, "「どうりでなかなか下に来ないと思ったよ、まったくー」")),
        ("sleep", 80),
    ]
    _build_mock_cmvs_pe32(exe, scenario)

    raw_events = _run_cmvs_scenario(exe, expected_events=4)
    cleaned = [
        ev for raw in raw_events if (ev := clean_hook_event(raw, engine_id="cmvs")) is not None
    ]

    assert all(ev.stream == "cmvs:text" for ev in cleaned), cleaned
    assert len(cleaned) == 4, cleaned

    assert cleaned[0].auto_select is True
    assert cleaned[0].priority == 100
    assert cleaned[0].speaker == "陸"
    assert cleaned[0].text == "「ぬわっ！？」"

    assert cleaned[1].speaker == ""
    assert cleaned[1].text == "突然の轟音に、俺はベッドから飛び起きる。"

    assert cleaned[2].speaker == "女の子"
    assert cleaned[2].text == "「お兄ちゃん、まだ寝てたの？\n昨日約束してたのに！」"

    assert cleaned[3].speaker == "女の子"
    assert cleaned[3].text == "「どうりでなかなか下に来ないと思ったよ、まったくー」"


def test_cmvs_frida17_modern_x64_pe64(tmp_path: Path) -> None:
    exe = tmp_path / "mock_cmvs_2021_x64.exe"
    scenario: list[tuple[str, Any]] = [
        # 1. Floating-mode dialogue with CMVS ruby {base/reading}
        ("text", (0, "『約束は、{相手/あなた}の未来を信じるからこそ成立しますものね』")),
        ("ggo", 0x8C95),
        ("sleep", 60),
        # 2. Choice buttons on separate object slot (2) -> isolated to cmvs:choice, NOT speaker!
        ("name", (2, "はい")),
        ("name", (2, "いいえ")),
        ("sleep", 100),
        # 3. Dialogue right after choices (must NOT inherit 'いいえ' as speaker!)
        ("text", (0, "生まれて初めて目にした世界は、美しく、{逆さま/・・・}だった。")),
        ("sleep", 60),
        # 4. Fixed ADV box mode switch (slot 1) with speaker nameplate + narration reset
        ("name", (1, r"\wc春　姫\ws")),
        ("text", (1, "「わたしは、春姫」")),
        ("sleep", 60),
        ("text", (1, "丁寧だが古風な挨拶に、返事はしておく。")),
        ("sleep", 80),
    ]
    _build_mock_cmvs_pe64(exe, scenario)

    raw_events = _run_cmvs_scenario(exe, expected_events=6)
    cleaned = [
        ev for raw in raw_events if (ev := clean_hook_event(raw, engine_id="cmvs")) is not None
    ]

    text_evs = [ev for ev in cleaned if ev.stream == "cmvs:text"]
    choice_evs = [ev for ev in cleaned if ev.stream == "cmvs:choice"]
    other_evs = [ev for ev in cleaned if ev.stream not in ("cmvs:text", "cmvs:choice")]

    assert not other_evs, f"Unexpected GDI/other stream events: {other_evs}"
    assert [ev.text for ev in choice_evs] == ["はい", "いいえ"]
    assert all(ev.auto_select is False and ev.priority == 85 for ev in choice_evs)

    assert len(text_evs) == 4, text_evs
    assert text_evs[0].speaker == ""
    assert text_evs[0].text == "『約束は、相手の未来を信じるからこそ成立しますものね』"

    assert text_evs[1].speaker == ""
    assert text_evs[1].text == "生まれて初めて目にした世界は、美しく、逆さまだった。"

    assert text_evs[2].speaker == "春　姫"
    assert text_evs[2].text == "「わたしは、春姫」"

    assert text_evs[3].speaker == ""
    assert text_evs[3].text == "丁寧だが古風な挨拶に、返事はしておく。"


def test_detects_real_cmvs_samples_and_excludes_nora2_when_present() -> None:
    cmvs_samples = [
        ROOT_DIR / "tests" / "engine" / "haruiro_tv2" / "cmvs.exe",
        ROOT_DIR / "tests" / "engine" / "kunado_taikenban_20211224" / "cmvs32.exe",
        ROOT_DIR / "tests" / "engine" / "kunado_taikenban_20211224" / "cmvs64.exe",
    ]
    existing = [p for p in cmvs_samples if p.is_file()]
    if not existing:
        pytest.skip("Real CMVS samples not present under tests/engine")

    expected = EngineProfile(
        "cmvs",
        "CMVS",
        ("cmvs.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    for exe in existing:
        assert detect_engine(exe) == expected, f"{exe} -> {detect_engine(exe)}"

    nora2_dir = ROOT_DIR / "tests" / "engine" / "nora2_trial_1.00"
    if nora2_dir.is_dir():
        for exe in nora2_dir.rglob("*.exe"):
            assert detect_engine(exe).engine_id != "cmvs", f"False positive CMVS on {exe}"
