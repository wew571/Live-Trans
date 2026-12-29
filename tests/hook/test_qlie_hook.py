"""Tests for QLIE (Delphi) detection, tag/ruby/speaker cleaning, and Frida 17 hooks."""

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
QLIE_JS = SCRIPTS_DIR / "qlie.js"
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


def test_detects_qlie_variants_and_avoids_false_positives(tmp_path: Path) -> None:
    expected = EngineProfile(
        "qlie",
        "QLIE",
        ("qlie.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. GameData/data0.pack with FilePackVer3.0 tail magic (>2 KB payload)
    d_v30 = tmp_path / "qlie_v30"
    (d_v30 / "GameData").mkdir(parents=True)
    exe_v30 = d_v30 / "game_trial.exe"
    exe_v30.write_bytes(b"stub")
    (d_v30 / "GameData" / "data0.pack").write_bytes(
        b"\x00" * 2048 + b"FilePackVer3.0\x00\x00" + b"\x00" * 32
    )
    assert detect_engine(exe_v30) == expected

    # 2. GameData/data1.pack with FilePackVer3.1 tail magic
    d_v31 = tmp_path / "qlie_v31"
    (d_v31 / "GameData").mkdir(parents=True)
    exe_v31 = d_v31 / "HappyLive.exe"
    exe_v31.write_bytes(b"stub")
    (d_v31 / "GameData" / "data1.pack").write_bytes(
        b"\x11" * 1024 + b"FilePackVer3.1\x00\x00" + b"\x00" * 12
    )
    assert detect_engine(exe_v31) == expected

    # 3. DLL/key.fkey with KeyFile ver1.0 header magic
    d_key = tmp_path / "qlie_key"
    (d_key / "DLL").mkdir(parents=True)
    exe_key = d_key / "vn.exe"
    exe_key.write_bytes(b"stub")
    (d_key / "DLL" / "key.fkey").write_bytes(b"KeyFile ver1.0\x00\x00" + b"\x00" * 64)
    assert detect_engine(exe_key) == expected

    # 4. PE Delphi class / FilePackVer marker fallback
    for idx, marker in enumerate(
        (
            b"\x0bTImoLogData",
            b"\x0bTMessageLib",
            b"FilePackVer3.1",
            b"Q\x00L\x00I\x00E\x00" + b"\x00" * 8 + b"HashVer",
        )
    ):
        d_pe = tmp_path / f"qlie_pe_{idx}"
        d_pe.mkdir()
        exe_pe = d_pe / "game.exe"
        exe_pe.write_bytes(b"MZ" + b"\x00" * 64 + marker)
        assert detect_engine(exe_pe) == expected

    # 5. Negatives: unrelated .pack / .fkey without QLIE magics or lone QLIE string
    d_neg = tmp_path / "not_qlie"
    (d_neg / "GameData").mkdir(parents=True)
    (d_neg / "DLL").mkdir(parents=True)
    exe_neg = d_neg / "other.exe"
    exe_neg.write_bytes(b"MZ" + b"\x00" * 64 + b"Q\x00L\x00I\x00E\x00")
    (d_neg / "GameData" / "data0.pack").write_bytes(b"RANDOM_PACK_PAYLOAD" * 64)
    (d_neg / "DLL" / "key.fkey").write_bytes(b"NOT_A_QLIE_KEY_FILE")
    assert detect_engine(exe_neg).engine_id != "qlie"


def test_qlie_tags_ruby_and_speaker_normalization() -> None:
    # Real captured tsuki_2013 ruby lines
    assert (
        strip_engine_tags(
            "\u3000闘病生活の長かった母が旅立って[rb,一月,ひとつき]が経ちました。[n]",
            "qlie",
        )
        == "\u3000闘病生活の長かった母が旅立って一月が経ちました。\n"
    )
    assert (
        strip_engine_tags(
            "この大蔵[rb,遊星,ユウセイ]という不肖の子[n,10]二行目[nn,4]三行目",
            "qlie",
        )
        == "この大蔵遊星という不肖の子\n二行目\n三行目"
    )

    # Full TMessageLib / TImoLogData inline tag set stripped while preserving plain brackets
    assert (
        strip_engine_tags(
            "[f,0][rf,0][s,40,40][c,$FFFFFFFF][rc,$FFFFFFFF][pi,0,8][rp,0,-8]"
            "[rs,10,10][rpi,0,0][p,10,20][w,100][spd,20][st,1][cc,$0041][lim,ico.png]"
            "[c,$FFffd87b][pc,中央][c] [テスト]と[1]と[Note]",
            "qlie",
        )
        == "中央 [テスト]と[1]と[Note]"
    )

    # Real tsuki_2013 speaker `Internal＠Display` -> exposes only visible Display name (no spoiler)
    ev1 = clean_hook_event(
        {
            "stream": "qlie:text",
            "hook": "QLIE",
            "rawHex": "「ふぅーッ、おっかねぇー……！」[n]".encode("cp932").hex(),
            "speakerHex": "スタンレー＠フランス語の声".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="qlie",
    )
    assert ev1 is not None
    assert ev1.speaker == "フランス語の声"
    assert ev1.text == "「ふぅーッ、おっかねぇー……！」"
    assert ev1.auto_select is True
    assert ev1.priority == 100

    # Half-width '@' and bracketed speaker variants
    ev2 = clean_hook_event(
        {
            "stream": "qlie:text",
            "hook": "QLIE",
            "rawHex": "「おはよう」".encode("utf-16le").hex(),
            "speakerHex": "internal@【アキト】".encode("utf-16le").hex(),
            "encoding": "utf-16le",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="qlie",
    )
    assert ev2 is not None
    assert ev2.speaker == "アキト"
    assert ev2.text == "「おはよう」"

    # Narration reset (empty speaker) + ruby cleanup
    ev3 = clean_hook_event(
        {
            "stream": "qlie:text",
            "hook": "QLIE",
            "rawHex": "\u3000闘病生活の長かった母が旅立って[rb,一月,ひとつき]が経ちました。[n]".encode(
                "cp932"
            ).hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="qlie",
    )
    assert ev3 is not None
    assert ev3.speaker == ""
    assert ev3.text == "闘病生活の長かった母が旅立って一月が経ちました。"


def _encode_delphi_string_blob(text: str, *, is_unicode: bool) -> tuple[bytes, int]:
    """Return `(blob_bytes, payload_offset_within_blob)` for a Delphi AnsiString / UnicodeString."""
    if is_unicode:
        payload = text.encode("utf-16le") + b"\x00\x00"
        # Header: codePage(u16)=1200, elemSize(u16)=2, refCount(s32)=-1, len(u32)=charLen
        header = struct.pack("<HHiI", 1200, 2, -1, len(text))
        return header + payload, 12
    payload = text.encode("cp932") + b"\x00"
    # Delphi 7/2007 AnsiString header: refCount(s32)=-1, len(u32)=byteLen
    header = struct.pack("<iI", -1, len(payload) - 1)
    return header + payload, 8


def _build_pe32_qlie_test_exe(
    exe_path: Path,
    *,
    mode: str,
    scenario: list[tuple[str, Any]],
) -> Path:
    """Build a native x86 PE32 exe mirroring QLIE's Delphi VMT / Extended RTTI layouts.

    Supported modes:
      - `unicode_rtti`: Delphi 10.x Unicode (`selfOff=0x58`, `methodTblOff=0x40`, `nameOff=0x38`),
        Extended RTTI `TImoLogData::AddText(edx=speaker, ecx=text)` (Favorite 2021 ABI).
      - `ansi_vmt`: Delphi 7/2007 ANSI (`selfOff=0x4c`, `nameOff=0x2c`, no Extended RTTI),
        `TImoLogData` VMT..Destroy code-range `AddText(edx=text, ecx=speaker)` with `edx` null-guard
        (Navel 2013 ABI).
      - `messagelib_fallback`: No `TImoLogData`, only `TMessageLib` ANSI VMT + `Init`/`TimeMove`
        vslots + `[p,%d,%d]`/`[n,%d]` Delphi string xrefs calling `TMessageLib::AddText(eax=Self, edx=text)`.
    """
    assert mode in ("unicode_rtti", "ansi_vmt", "messagelib_fallback")
    is_unicode = mode == "unicode_rtti"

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
    gdi_funcs = ["ExtTextOutW" if is_unicode else "ExtTextOutA"]

    import_dir_rva = rdata_cur_rva()
    rdata.extend(b"\x00" * 60)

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

    struct.pack_into(
        "<IIIII",
        rdata,
        (import_dir_rva - rdata_rva),
        k32_int_rva,
        0,
        0,
        k32_dll_rva,
        k32_iat_rva,
    )
    struct.pack_into(
        "<IIIII",
        rdata,
        (import_dir_rva - rdata_rva) + 20,
        gdi_int_rva,
        0,
        0,
        gdi_dll_rva,
        gdi_iat_rva,
    )

    ready_rva = rdata_add(b"READY\n", 4)
    done_rva = rdata_add(b"DONE\n", 4)
    gdi_noise_text = "GDIノイズ"
    if is_unicode:
        gdi_noise_rva = rdata_add(gdi_noise_text.encode("utf-16le") + b"\x00\x00", 4)
    else:
        gdi_noise_rva = rdata_add(gdi_noise_text.encode("cp932") + b"\x00", 4)
    gdi_noise_va = image_base + gdi_noise_rva

    # Embed scenario Delphi strings in .rdata
    encoded_calls: list[tuple[str, int, int]] = []
    for kind, val in scenario:
        if kind == "log":
            s1, s2 = val
            va1 = 0
            va2 = 0
            if s1 is not None:
                blob, pay_off = _encode_delphi_string_blob(str(s1), is_unicode=is_unicode)
                rva = rdata_add(blob, 4)
                va1 = image_base + rva + pay_off
            if s2 is not None:
                blob, pay_off = _encode_delphi_string_blob(str(s2), is_unicode=is_unicode)
                rva = rdata_add(blob, 4)
                va2 = image_base + rva + pay_off
            encoded_calls.append(("log", va1, va2))
        elif kind == "msg":
            blob, pay_off = _encode_delphi_string_blob(str(val), is_unicode=is_unicode)
            rva = rdata_add(blob, 4)
            encoded_calls.append(("msg", image_base + rva + pay_off, 0))
        elif kind == "gdi":
            encoded_calls.append(("gdi", 0, 0))
        elif kind == "sleep":
            encoded_calls.append(("sleep", int(val), 0))

    # For messagelib_fallback: embed `[p,%d,%d]` and `[n,%d]` Delphi literals in .rdata
    p_lit_va = 0
    n_lit_va = 0
    if mode == "messagelib_fallback":
        p_blob, p_off = _encode_delphi_string_blob("[p,%d,%d]", is_unicode=False)
        n_blob, n_off = _encode_delphi_string_blob("[n,%d]", is_unicode=False)
        p_lit_va = image_base + rdata_add(p_blob, 4) + p_off
        n_lit_va = image_base + rdata_add(n_blob, 4) + n_off

    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10
    fake_self_va = image_base + data_rva + 0x100

    # Build .text sequentially just like Delphi compiler output (VMT + RTTI/ShortString + methods + main)
    text = bytearray()

    def text_cur_rva() -> int:
        return text_rva + len(text)

    def text_cur_va() -> int:
        return image_base + text_cur_rva()

    def pad4() -> None:
        rem = len(text) % 4
        if rem:
            text.extend(b"\x90" * (4 - rem))

    def pad16() -> None:
        rem = len(text) % 16
        if rem:
            text.extend(b"\x90" * (16 - rem))

    def emit_call(target_rva: int) -> None:
        next_rva = text_cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    text.extend(b"\x90" * 16)

    target_fn_rva = 0

    if mode == "unicode_rtti":
        # Delphi 10.x VMT for TImoLogData: selfOff=0x58, methodTblOff=0x40, nameOff=0x38, destroyOff=0x04
        vmt_hdr_start = len(text)
        text.extend(b"\x00" * 0x58)
        vmt_rva = text_cur_rva()
        vmt_va = image_base + vmt_rva
        # Reserve 4 bytes at vmt_va
        text.extend(b"\x00" * 4)

        # ShortString "\x0bTImoLogData"
        cname_va = text_cur_va()
        text.extend(b"\x0bTImoLogData")
        pad4()

        # Extended RTTI MethodInfo record for "AddText": u16 size, u32 codeVa, ShortString "AddText"
        info_rec_off = len(text)
        info_va = text_cur_va()
        text.extend(struct.pack("<HI", 14, 0) + b"\x07AddText")
        pad4()

        # MethodTable: u16 pubCnt=0, u16 exCnt=1, [u32 infoVa, u16 flags, u16 vmtIdx]
        mt_va = text_cur_va()
        text.extend(struct.pack("<HHIHH", 0, 1, info_va, 0x42, 65524))
        pad16()

        # TImoLogData::AddText(Self=eax, s1=edx, s2=ecx): simple Delphi register stub
        target_fn_rva = text_cur_rva()
        target_fn_va = image_base + target_fn_rva
        text.extend(
            b"\x55\x8b\xec"  # push ebp; mov ebp, esp
            b"\x53\x56\x57"  # push ebx; push esi; push edi
            b"\x8b\xf0\x8b\xfa\x8b\xd9"  # mov esi, eax; mov edi, edx; mov ebx, ecx
            b"\x5f\x5e\x5b"  # pop edi; pop esi; pop ebx
            b"\x5d\xc3"  # pop ebp; ret
        )
        pad16()

        # TImoLogData::Destroy
        destroy_va = text_cur_va()
        text.extend(b"\x55\x8b\xec\x5d\xc3")
        pad16()

        # Patch VMT header and MethodInfo codeVa
        struct.pack_into("<I", text, vmt_hdr_start + 0x00, vmt_va)  # vmtSelfPtr (-0x58)
        struct.pack_into("<I", text, vmt_hdr_start + 0x18, mt_va)  # vmtMethodTable (-0x40)
        struct.pack_into("<I", text, vmt_hdr_start + 0x20, cname_va)  # vmtClassName (-0x38)
        struct.pack_into("<I", text, vmt_hdr_start + 0x54, destroy_va)  # vmtDestroy (-0x04)
        struct.pack_into("<I", text, info_rec_off + 2, target_fn_va)

    elif mode == "ansi_vmt":
        # Delphi 7/2007 VMT for TImoLogData: selfOff=0x4c, methodTbl=0, nameOff=0x2c, destroyOff=0x04
        vmt_hdr_start = len(text)
        text.extend(b"\x00" * 0x4c)
        vmt_rva = text_cur_rva()
        vmt_va = image_base + vmt_rva
        text.extend(b"\x00" * 4)

        cname_va = text_cur_va()
        text.extend(b"\x0bTImoLogData")
        pad4()

        # Create & Init (register stubs without `55 8b ec`, matching tsuki_2013!)
        text.extend(b"\x53\x56\x5e\x5b\xc3")
        pad4()
        text.extend(b"\x53\x56\x8b\xf0\x5e\x5b\xc3")
        pad16()

        # TImoLogData::AddText(Self=eax, text=edx, speaker=ecx) with `mov esi, edx; test esi, esi; jz`
        target_fn_rva = text_cur_rva()
        text.extend(
            b"\x55\x8b\xec"  # push ebp; mov ebp, esp
            b"\x6a\x00\x53\x56\x57"  # push 0; push ebx; push esi; push edi
            b"\x8b\xf9\x8b\xf2\x8b\xd8"  # mov edi, ecx; mov esi, edx; mov ebx, eax
            b"\x85\xf6\x74\x02"  # test esi, esi; jz +2
            b"\x90\x90"
            b"\x5f\x5e\x5b\x59"  # pop edi; pop esi; pop ebx; pop ecx
            b"\x5d\xc3"  # pop ebp; ret
        )
        pad16()

        destroy_va = text_cur_va()
        text.extend(b"\x55\x8b\xec\x5d\xc3")
        pad16()

        struct.pack_into("<I", text, vmt_hdr_start + 0x00, vmt_va)  # vmtSelfPtr (-0x4c)
        struct.pack_into("<I", text, vmt_hdr_start + 0x20, cname_va)  # vmtClassName (-0x2c)
        struct.pack_into("<I", text, vmt_hdr_start + 0x48, destroy_va)  # vmtDestroy (-0x04)

    else:
        # messagelib_fallback: Delphi 7/2007 VMT for TMessageLib (NO TImoLogData!)
        vmt_hdr_start = len(text)
        text.extend(b"\x00" * 0x4c)
        vmt_rva = text_cur_rva()
        vmt_va = image_base + vmt_rva
        vslots_off = len(text)
        text.extend(b"\x00" * 16)  # vslots[0..3]

        cname_va = text_cur_va()
        text.extend(b"\x0bTMessageLib")
        pad16()

        # vslot[1] = TMessageLib::Init
        init_va = text_cur_va()
        text.extend(b"\x55\x8b\xec\x90\x5d\xc3")
        pad16()

        # TMessageLib::AddText(Self=eax, text=edx) strictly between Init and TimeMove!
        target_fn_rva = text_cur_rva()
        text.extend(
            b"\x55\x8b\xec"
            b"\x6a\x00\x53\x56"
            b"\x8b\xf2\x8b\xd8"
            b"\x5e\x5b\x59\x5d\xc3"
        )
        pad16()

        # vslot[2] = TMessageLib::TimeMove
        timemove_va = text_cur_va()
        text.extend(b"\x55\x8b\xec\x90\x5d\xc3")
        pad16()

        # Helper script emitters referencing `[p,%d,%d]` and `[n,%d]` and calling TMessageLib::AddText
        dummy_fmt_rva = text_cur_rva()
        text.extend(b"\x33\xc0\xc3")
        pad16()

        # Uninvoked code referencing [p,%d,%d] -> call Format -> call TMessageLib::AddText
        text.extend(b"\xb8" + struct.pack("<I", p_lit_va))
        emit_call(dummy_fmt_rva)
        emit_call(target_fn_rva)
        text.extend(b"\xc3")
        pad16()

        # Uninvoked code referencing [n,%d] -> call Format -> call TMessageLib::AddText
        text.extend(b"\xb8" + struct.pack("<I", n_lit_va))
        emit_call(dummy_fmt_rva)
        emit_call(target_fn_rva)
        text.extend(b"\xc3")
        pad16()

        struct.pack_into("<I", text, vmt_hdr_start + 0x00, vmt_va)
        struct.pack_into("<I", text, vmt_hdr_start + 0x20, cname_va)
        struct.pack_into("<I", text, vslots_off + 4, init_va)
        struct.pack_into("<I", text, vslots_off + 8, timemove_va)

    # Entrypoint: print READY\n, wait for 1 byte on stdin, run scenario calls, print DONE\n, exit
    entry_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec")

    # WriteFile(GetStdHandle(-11), "READY\n", 6, &written, NULL)
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(
        b"\x6a\x00\x68"
        + struct.pack("<I", written_va)
        + b"\x6a\x06\x68"
        + struct.pack("<I", image_base + ready_rva)
        + b"\x50\xff\x15"
        + struct.pack("<I", iat_vas["WriteFile"])
    )

    # ReadFile(GetStdHandle(-10), &read_buf, 1, &written, NULL)
    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(
        b"\x6a\x00\x68"
        + struct.pack("<I", written_va)
        + b"\x6a\x01\x68"
        + struct.pack("<I", read_buf_va)
        + b"\x50\xff\x15"
        + struct.pack("<I", iat_vas["ReadFile"])
    )

    for kind, a1, a2 in encoded_calls:
        if kind == "log":
            text.extend(b"\xb8" + struct.pack("<I", fake_self_va))
            text.extend(b"\xba" + struct.pack("<I", a1))
            text.extend(b"\xb9" + struct.pack("<I", a2))
            emit_call(target_fn_rva)
        elif kind == "msg":
            text.extend(b"\xb8" + struct.pack("<I", fake_self_va))
            text.extend(b"\xba" + struct.pack("<I", a1))
            emit_call(target_fn_rva)
        elif kind == "gdi":
            # ExtTextOutW/A(NULL, 0, 0, 0, NULL, gdi_noise_va, len, NULL)
            gdi_api = "ExtTextOutW" if is_unicode else "ExtTextOutA"
            gdi_len = len(gdi_noise_text) if is_unicode else len(gdi_noise_text.encode("cp932"))
            text.extend(
                b"\x6a\x00"
                + b"\x6a"
                + bytes([gdi_len])
                + b"\x68"
                + struct.pack("<I", gdi_noise_va)
                + b"\x6a\x00\x6a\x00\x6a\x00\x6a\x00\x6a\x00"
                + b"\xff\x15"
                + struct.pack("<I", iat_vas[gdi_api])
            )
        elif kind == "sleep":
            text.extend(b"\x68" + struct.pack("<I", a1))
            text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"]))

    # WriteFile(GetStdHandle(-11), "DONE\n", 5, &written, NULL)
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(
        b"\x6a\x00\x68"
        + struct.pack("<I", written_va)
        + b"\x6a\x05\x68"
        + struct.pack("<I", image_base + done_rva)
        + b"\x50\xff\x15"
        + struct.pack("<I", iat_vas["WriteFile"])
    )
    text.extend(b"\x68" + struct.pack("<I", 120) + b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"]))
    text.extend(b"\x6a\x00\xff\x15" + struct.pack("<I", iat_vas["ExitProcess"]))

    data = bytearray(0x400)

    text_vsize = len(text)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text).ljust(text_raw_size, b"\x00")
    assert text_rva + _align_up(text_vsize, 0x1000) <= rdata_rva

    rdata_vsize = len(rdata)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_raw = bytes(rdata).ljust(rdata_raw_size, b"\x00")
    assert rdata_rva + _align_up(rdata_vsize, 0x1000) <= data_rva

    data_vsize = len(data)
    data_raw_size = _align_up(data_vsize, 0x200)
    data_raw = bytes(data).ljust(data_raw_size, b"\x00")

    size_of_headers = 0x200
    text_ptr = size_of_headers
    rdata_ptr = text_ptr + text_raw_size
    data_ptr = rdata_ptr + rdata_raw_size
    size_of_image = data_rva + _align_up(data_vsize, 0x1000)

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

    file_hdr = struct.pack("<HHIIIHH", 0x014C, 3, 0, 0, 0, 0xE0, 0x0102)
    opt_fixed = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x010B,
        14,
        0,
        text_raw_size,
        rdata_raw_size + data_raw_size,
        0,
        entry_rva,
        text_rva,
        rdata_rva,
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
        3,
        0x0100,
        0x100000,
        0x1000,
        0x100000,
        0x1000,
        0,
        16,
    )
    data_dirs = bytearray(16 * 8)
    struct.pack_into("<II", data_dirs, 1 * 8, import_dir_rva, 60)
    opt_hdr = opt_fixed + bytes(data_dirs)

    sec_text = struct.pack(
        "<8sIIIIIIHHI", b".text\x00\x00\x00", text_vsize, text_rva, text_raw_size, text_ptr, 0, 0, 0, 0, 0x60000020
    )
    sec_rdata = struct.pack(
        "<8sIIIIIIHHI", b".rdata\x00\x00", rdata_vsize, rdata_rva, rdata_raw_size, rdata_ptr, 0, 0, 0, 0, 0x40000040
    )
    sec_data = struct.pack(
        "<8sIIIIIIHHI", b".data\x00\x00\x00", data_vsize, data_rva, data_raw_size, data_ptr, 0, 0, 0, 0, 0xC0000040
    )

    headers = (bytes(dos) + b"PE\x00\x00" + file_hdr + opt_hdr + sec_text + sec_rdata + sec_data).ljust(
        size_of_headers, b"\x00"
    )
    exe_path.write_bytes(headers + text_raw + rdata_raw + data_raw)
    return exe_path


def _run_qlie_frida_scenario(
    exe_path: Path,
    expected_count: int,
) -> list[Any]:
    proc = subprocess.Popen(
        [str(exe_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    session = None
    script = None
    raw_events: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    lock = threading.Lock()
    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready = proc.stdout.readline().decode("ascii", errors="ignore").strip()
        assert ready == "READY", f"Target did not signal READY (got {ready!r})"

        session = frida.attach(proc.pid)
        bundle = "\n;\n".join(
            [
                RUNTIME_JS.read_text(encoding="utf-8"),
                QLIE_JS.read_text(encoding="utf-8"),
                WIN32_GDI_JS.read_text(encoding="utf-8"),
            ]
        )
        script = session.create_script(bundle)

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "text_event":
                    with lock:
                        raw_events.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        script.on("message", on_message)
        script.load()

        proc.stdin.write(b"\n")
        proc.stdin.flush()

        done = proc.stdout.readline().decode("ascii", errors="ignore").strip()
        assert done == "DONE", f"Target did not finish cleanly (got {done!r})"
        assert _wait_for_count(raw_events, lock, expected_count, timeout=4.0), (
            f"Expected >= {expected_count} events, got {len(raw_events)}; errors={errors}"
        )
        time.sleep(0.08)
        assert not errors, f"Frida script errors: {errors}"
    finally:
        if script is not None:
            try:
                script.exports_sync.dispose()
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
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    cleaned = []
    for ev in raw_events:
        item = clean_hook_event(ev, engine_id="qlie")
        if item is not None:
            cleaned.append(item)
    return cleaned


def test_qlie_frida17_delphi_unicode_rtti_log_addtext(tmp_path: Path) -> None:
    """Native x86 Frida 17 test for Delphi 10.x Unicode Extended RTTI (`edx=speaker, ecx=text`)."""
    exe = _build_pe32_qlie_test_exe(
        tmp_path / "qlie_uni.exe",
        mode="unicode_rtti",
        scenario=[
            ("log", (None, "朝、心地よい風が街を包むように吹いていく。")),
            ("gdi", None),
            ("sleep", 45),
            ("log", ("アキト", "「はぁ……はぁ……」")),
            ("sleep", 45),
            # Redraw duplicate within 1100 ms must be suppressed
            ("log", ("アキト", "「はぁ……はぁ……」")),
            ("sleep", 45),
            # Narration resets speaker + strips [rb,...] ruby
            ("log", (None, "旅立って[rb,一月,ひとつき]が経ちました。")),
            ("sleep", 45),
        ],
    )

    events = _run_qlie_frida_scenario(exe, expected_count=3)
    assert all(ev.stream == "qlie:text" for ev in events), f"Unexpected GDI/extra stream: {events}"
    assert [(ev.speaker, ev.text) for ev in events] == [
        ("", "朝、心地よい風が街を包むように吹いていく。"),
        ("アキト", "「はぁ……はぁ……」"),
        ("", "旅立って一月が経ちました。"),
    ]
    assert all(ev.auto_select and ev.priority == 100 for ev in events)


def test_qlie_frida17_delphi_ansi_vmt_range_log_addtext(tmp_path: Path) -> None:
    """Native x86 Frida 17 test for Delphi 7/2007 ANSI VMT-range (`edx=text, ecx=speaker`, spoken first)."""
    exe = _build_pe32_qlie_test_exe(
        tmp_path / "qlie_ansi.exe",
        mode="ansi_vmt",
        scenario=[
            # First line is spoken BEFORE any narration (verifies spoken-first disambiguation + ＠ display name!)
            ("log", ("「ふぅーッ、おっかねぇー……！」[n]", "スタンレー＠フランス語の声")),
            ("gdi", None),
            ("sleep", 45),
            # Narration resets speaker + strips [rb,...] & [n]
            ("log", ("\u3000この大蔵[rb,遊星,ユウセイ]という不肖の子です。[n]", None)),
            ("sleep", 45),
            # Redraw duplicate suppressed
            ("log", ("\u3000この大蔵[rb,遊星,ユウセイ]という不肖の子です。[n]", None)),
            ("sleep", 45),
            ("log", ("「もう一度テストだ」[n]", "ルナ＠謎の少女")),
            ("sleep", 45),
        ],
    )

    events = _run_qlie_frida_scenario(exe, expected_count=3)
    assert all(ev.stream == "qlie:text" for ev in events), f"Unexpected GDI/extra stream: {events}"
    assert [(ev.speaker, ev.text) for ev in events] == [
        ("フランス語の声", "「ふぅーッ、おっかねぇー……！」"),
        ("", "この大蔵遊星という不肖の子です。"),
        ("謎の少女", "「もう一度テストだ」"),
    ]


def test_qlie_frida17_tier2_messagelib_fallback(tmp_path: Path) -> None:
    """Native x86 Frida 17 test for Tier 2 `TMessageLib::AddText` fallback via `[p,%d,%d]`/`[n,%d]` xrefs."""
    exe = _build_pe32_qlie_test_exe(
        tmp_path / "qlie_msg_fallback.exe",
        mode="messagelib_fallback",
        scenario=[
            # Tag-only & placeholder startup noise must be ignored
            ("msg", "[f,0][s,24,24][c,$FFFFFFFF]"),
            ("msg", "[n]"),
            ("msg", "none"),
            ("sleep", 45),
            ("msg", "[f,0][s,24,24][c,$FFFFFFFF]【フランス語の声】[c][n]「ふぅーッ！」[n]"),
            ("gdi", None),
            ("sleep", 45),
            ("msg", "\u3000闘病生活の長かった母が旅立って[rb,一月,ひとつき]が経ちました。[n]"),
            ("sleep", 45),
        ],
    )

    events = _run_qlie_frida_scenario(exe, expected_count=2)
    assert all(ev.stream == "qlie:text" for ev in events), f"Unexpected GDI/extra stream: {events}"
    assert [(ev.speaker, ev.text) for ev in events] == [
        ("フランス語の声", "「ふぅーッ！」"),
        ("", "闘病生活の長かった母が旅立って一月が経ちました。"),
    ]


_LOCAL_TSUKI_EXE = (
    ROOT_DIR
    / "tests"
    / "engine"
    / "tsuki-append_trial"
    / "月に寄りそう乙女の作法アペンド版_trial.exe"
)
_LOCAL_HAPPYLIVE_EXE = (
    ROOT_DIR / "tests" / "engine" / "HappyLive_trial" / "HappyLiveShowup_trial.exe"
)


@pytest.mark.skipif(
    not (_LOCAL_TSUKI_EXE.is_file() or _LOCAL_HAPPYLIVE_EXE.is_file()),
    reason="Local QLIE trial samples not present",
)
def test_real_local_qlie_samples_detected_if_present() -> None:
    for sample in (_LOCAL_TSUKI_EXE, _LOCAL_HAPPYLIVE_EXE):
        if sample.is_file():
            prof = detect_engine(sample)
            assert prof.engine_id == "qlie"
            assert prof.scripts == ("qlie.js", "win32_gdi.js", "auto_discover.js")
