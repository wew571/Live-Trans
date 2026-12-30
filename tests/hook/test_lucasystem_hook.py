"""Tests for LucaSystem detection, tag/ruby/speaker cleaning, and Frida 17 PE64 hooks."""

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
LUCASYSTEM_JS = SCRIPTS_DIR / "lucasystem.js"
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


def _build_minimal_script_pak(
    *,
    include_markers: bool = True,
    file_count: int = 2,
    block_size: int = 4,
) -> bytes:
    """Build a structurally valid LucaSystem SCRIPT.PAK binary header."""
    names = b"_varset_\x00_build_time\x00" if include_markers else b"scene00\x00scene01\x00"
    hdr_size = _align_up(0x24 + file_count * 8 + len(names), block_size)
    head = bytearray(hdr_size)
    struct.pack_into("<IIII", head, 0, hdr_size, file_count, 1, block_size)
    payload_a = b"\x00" * 32
    payload_b = b"\x00" * 32
    off_a = hdr_size // block_size
    off_b = (hdr_size + len(payload_a)) // block_size
    struct.pack_into("<II", head, 0x24, off_a, len(payload_a))
    if file_count >= 2:
        struct.pack_into("<II", head, 0x2C, off_b, len(payload_b))
    names_off = 0x24 + file_count * 8
    head[names_off : names_off + len(names)] = names
    return bytes(head) + payload_a + payload_b


def test_detects_lucasystem_and_avoids_unreal_webview_pak_collisions(tmp_path: Path) -> None:
    expected = EngineProfile(
        "lucasystem",
        "LucaSystem",
        ("lucasystem.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Modern Steam Remaster layout: files/SCRIPT.PAK with internal table markers
    d1 = tmp_path / "luca_steam"
    (d1 / "files").mkdir(parents=True)
    exe1 = d1 / "planetarian_SnowGlobe.exe"
    exe1.write_bytes(b"stub")
    (d1 / "files" / "SCRIPT.PAK").write_bytes(_build_minimal_script_pak(include_markers=True))
    assert detect_engine(exe1) == expected

    # 2. SCRIPT.PAK without table names but with companion PARAM.PAK
    d2 = tmp_path / "luca_companion"
    (d2 / "files").mkdir(parents=True)
    exe2 = d2 / "game.exe"
    exe2.write_bytes(b"stub")
    (d2 / "files" / "SCRIPT.PAK").write_bytes(_build_minimal_script_pak(include_markers=False))
    (d2 / "files" / "PARAM.PAK").write_bytes(b"\x00" * 64)
    assert detect_engine(exe2) == expected

    # 3. FONT__INFO.PAK inside files/font_win32_1280/ + SHADER.PAK
    d3 = tmp_path / "luca_font"
    (d3 / "files" / "font_win32_1280").mkdir(parents=True)
    exe3 = d3 / "game.exe"
    exe3.write_bytes(b"stub")
    (d3 / "files" / "font_win32_1280" / "FONT__INFO.PAK").write_bytes(b"\x00" * 64)
    (d3 / "files" / "SHADER.PAK").write_bytes(b"\x00" * 64)
    assert detect_engine(exe3) == expected

    # 4. PE .rdata fallback markers (works even when SteamStub encrypts .text)
    pe_samples = (
        "SCRIPT.PAK not found".encode("utf-16-le"),
        "FONT__INFO.PAK".encode("utf-16-le"),
        b".?AVcMessageWin@task@@\x00.?AVcText@@\x00",
        b"SCRIPT.PAK\x00FONT__INFO.PAK\x00",
        b"task::MessageWin\x00task::Script\x00PROTOTYPE\x00",
    )
    for idx, marker in enumerate(pe_samples):
        dp = tmp_path / f"luca_pe_{idx}"
        dp.mkdir()
        exep = dp / "game.exe"
        exep.write_bytes(b"MZ" + b"\x00" * 64 + marker)
        assert detect_engine(exep) == expected

    # 5. Anti-collision: Unreal Engine Content/Paks/*.pak MUST stay unreal
    d_ue = tmp_path / "unreal_game"
    (d_ue / "Engine" / "Binaries").mkdir(parents=True)
    (d_ue / "Game" / "Content" / "Paks").mkdir(parents=True)
    exe_ue = d_ue / "Game.exe"
    exe_ue.write_bytes(b"stub")
    (d_ue / "Game" / "Content" / "Paks" / "Game-WindowsNoEditor.pak").write_bytes(b"\x00" * 128)
    assert detect_engine(exe_ue).engine_id == "unreal"

    # 6. Anti-collision: NW.js nw.pak + icudtl.dat MUST stay webview
    d_nw = tmp_path / "nwjs_game"
    d_nw.mkdir()
    exe_nw = d_nw / "nw.exe"
    exe_nw.write_bytes(b"stub")
    (d_nw / "nw.pak").write_bytes(b"\x04\x00\x00\x00" + b"\x00" * 64)
    (d_nw / "icudtl.dat").write_bytes(b"\x00" * 16)
    assert detect_engine(exe_nw).engine_id == "webview"

    # 7. Anti-collision: unrelated / corrupt SCRIPT.PAK must NOT match lucasystem
    d_neg = tmp_path / "not_luca"
    (d_neg / "files").mkdir(parents=True)
    exe_neg = d_neg / "other.exe"
    exe_neg.write_bytes(b"stub")
    (d_neg / "files" / "SCRIPT.PAK").write_bytes(b"PACK\x00\x00\x00\x00" + b"\x00" * 64)
    assert detect_engine(exe_neg).engine_id != "lucasystem"


def test_lucasystem_tags_ruby_currency_quotes_and_speakers() -> None:
    # 1. Ruby $[base$/reading$], nested $b/$A4, and no-break group $[$b...$]
    assert (
        strip_engine_tags(
            "$[休止状態$/サスペンド$]から目覚めた$[$b情報送信装置$/テレメーター$]と$[位置把握端末$/$A4＿イーポス＿$]。",
            "lucasystem",
        )
        == "休止状態から目覚めた情報送信装置と位置把握端末。"
    )
    assert (
        strip_engine_tags(
            "入り口は$[$b一箇所$]と$[休止状態$/サスペンド$]しかない。",
            "lucasystem",
        )
        == "入り口は一箇所と休止状態しかない。"
    )

    # 2. Inline formatting tags, line breaks, and currency/percentage preservation
    assert (
        strip_engine_tags(
            "$A1[$lang(en)]My First Partner [$S(20,,-2)]-Days Gone by-$d$C(255,0,0)Important$C[]$lang()$I2%k",
            "lucasystem",
        )
        == "My First Partner -Days Gone by-\nImportant"
    )
    assert (
        strip_engine_tags(
            "It costs $100 and 50% off! ($5.50 each)",
            "lucasystem",
        )
        == "It costs $100 and 50% off! ($5.50 each)"
    )

    # 3. Prototype bitmap-font punctuation normalization
    assert (
        strip_engine_tags(
            "❝Yes. Of course, but she's not a new ❛person❜.❞",
            "lucasystem",
        )
        == "“Yes. Of course, but she's not a new ‘person’.”"
    )
    assert (
        strip_engine_tags(
            "﹣ Hakushu Kitahara$n≪\xa0Je t'ai écoutée.\xa0≫",
            "lucasystem",
        )
        == "- Hakushu Kitahara\n≪ Je t'ai écoutée. ≫"
    )

    # 4. Speaker extraction (@【Speaker】 and 【Speaker】 and separate speaker field)
    ev_inline = clean_hook_event(
        {
            "stream": "lucasystem:text",
            "hook": "LucaSystem",
            "text": "@【倉橋里美】「$[雪圏球$/スノーグローブ$]なんてどうでしょう？」",
            "encoding": "utf-16le",
            "autoSelect": True,
            "priority": 100,
        },
        engine_id="lucasystem",
    )
    assert ev_inline is not None
    assert ev_inline.speaker == "倉橋里美"
    assert ev_inline.text == "「雪圏球なんてどうでしょう？」"

    ev_sep = clean_hook_event(
        {
            "stream": "lucasystem:text",
            "hook": "LucaSystem",
            "speaker": "@【ゆめみ】",
            "text": "「ようこそ、プラネタリウムへ」",
            "encoding": "utf-16le",
            "autoSelect": True,
            "priority": 100,
        },
        engine_id="lucasystem",
    )
    assert ev_sep is not None
    assert ev_sep.speaker == "ゆめみ"
    assert ev_sep.text == "「ようこそ、プラネタリウムへ」"


def _build_mock_lucasystem_pe64(
    exe_path: Path,
    *,
    include_draw_and_rtti: bool = True,
) -> dict[str, int]:
    """Build a minimal runnable Windows PE64 binary matching LucaSystem's RTTI/.pdata/cText layout.

    The EXE sleeps in a short wait loop via kernel32!Sleep(10) until the test triggers
    scenarios by patching control flags in `.data` or calling functions via Frida NativeFunction,
    Wait: even simpler — we include a tiny Win64 entry point that calls Sleep(3000) in a loop,
    while the test drives real calls to `cText::ParseW`, `cMessageWin::Render`, and `cOptions::Draw`
    via Frida `NativeFunction` (real native x64 execution with real stack frames & return addresses!).
    """
    image_base = 0x140000000
    sec_align = 0x1000
    file_align = 0x200

    # Sections:
    # 0: .text   RVA 0x1000, size 0x1000 (code)
    # 1: .rdata  RVA 0x2000, size 0x1000 (UTF-16LE anchors, MSVC x64 RTTI, IAT, import tables)
    # 2: .data   RVA 0x3000, size 0x1000 (5 cText objects + 2 nameplate/options cText + UTF-16LE strings)
    # 3: .pdata  RVA 0x4000, size 0x1000 (RUNTIME_FUNCTION entries for every function in .text)
    text_rva = 0x1000
    rdata_rva = 0x2000
    data_rva = 0x3000
    pdata_rva = 0x4000

    text = bytearray(0x1000)
    rdata = bytearray(0x1000)
    data_sec = bytearray(0x1000)
    pdata = bytearray(0x1000)

    # --- .rdata layout ---
    # 0x000..0x0FF: Import Directory + ILT + IAT for kernel32.dll!Sleep & ExitProcess
    # ILT at rdata+0x40, IAT at rdata+0x60, hint/names at rdata+0x80
    iat_rva = rdata_rva + 0x60
    sleep_iat_rva = iat_rva + 0
    exit_iat_rva = iat_rva + 8

    dll_name_off = 0x80
    rdata[dll_name_off : dll_name_off + 13] = b"KERNEL32.dll\x00"
    hn_sleep_off = 0x90
    rdata[hn_sleep_off : hn_sleep_off + 8] = b"\x00\x00Sleep\x00"
    hn_exit_off = 0xA0
    rdata[hn_exit_off : hn_exit_off + 14] = b"\x00\x00ExitProcess\x00"

    ilt_off = 0x40
    struct.pack_into("<QQQ", rdata, ilt_off, rdata_rva + hn_sleep_off, rdata_rva + hn_exit_off, 0)
    struct.pack_into("<QQQ", rdata, 0x60, rdata_rva + hn_sleep_off, rdata_rva + hn_exit_off, 0)
    # IMAGE_IMPORT_DESCRIPTOR at rdata+0x00
    struct.pack_into(
        "<IIIII",
        rdata,
        0x00,
        rdata_rva + ilt_off,  # OriginalFirstThunk
        0,
        0,
        rdata_rva + dll_name_off,  # Name
        iat_rva,  # FirstThunk
    )

    # UTF-16LE anchor strings in .rdata (2-byte aligned, preceded by >=2 zero bytes)
    def put_wstr(off: int, s: str) -> int:
        raw = s.encode("utf-16-le") + b"\x00\x00"
        rdata[off : off + len(raw)] = raw
        return rdata_rva + off

    w_ang_rva = put_wstr(0x100, "ang(")
    w_cbr_rva = put_wstr(0x120, "C[]")
    w_rub_rva = put_wstr(0x140, "$]")
    w_dd_rva = put_wstr(0x160, "$d")
    w_cfmt_rva = put_wstr(0x180, "$C(%d,%d,%d)")

    # --- .text function layout ---
    # 0x000: entry_point (loops Sleep(20) until data[0] != 0, then ExitProcess(0))
    # 0x100: cText::ParseW(rcx=this, rdx=wchar_t*)
    # 0x180: cText::ConvertUtf8(rcx=this, rdx=wchar_t*)  [refs $C(%d,%d,%d) + $d, calls ParseW]
    # 0x200: cText::FlushAsync(rcx=this)                 [calls ParseW]
    # 0x240: cText::Draw(rcx=this, edx=alpha)            [calls FlushAsync]
    # 0x300: cText::dtor(rcx=this)                       [vslot 0]
    # 0x400: cMessageWin::vslot0 (stub)
    # 0x440: cMessageWin::RenderSingle(rcx=cText*)       [calls cText::Draw at site 1]
    # 0x480: cMessageWin::RenderDual(rcx=cText2*, rdx=cText1*) [calls cText::Draw at site A then site B]
    # 0x900: cOptions::DrawUI(rcx=cText*)                [OUTSIDE cMessageWin? Wait: 0x900 is within +0x8000!
    #        Put cOptions::DrawUI in a separate .text2 or put cMessageWin at 0x800 and cOptions at 0x100?
    #        Even cleaner: put cText at 0x100..0x300, cOptions at 0x340 (NOT inside cMessageWin if we put
    #        cMessageWin at 0x3000? No, keep .text size 0x10000 so cMessageWin is at 0x8000 and cOptions at 0x0380!)]
    text = bytearray(0xA000)

    def emit_lea_rip(buf: bytearray, pos: int, reg_modrm: int, target_rva: int) -> int:
        # 48 8d <reg_modrm> <disp32>  (7 bytes)
        instr_rva = text_rva + pos
        disp = target_rva - (instr_rva + 7)
        buf[pos] = 0x48
        buf[pos + 1] = 0x8D
        buf[pos + 2] = reg_modrm
        struct.pack_into("<i", buf, pos + 3, disp)
        return pos + 7

    def emit_call_rel(buf: bytearray, pos: int, target_rva: int) -> int:
        instr_rva = text_rva + pos
        disp = target_rva - (instr_rva + 5)
        buf[pos] = 0xE8
        struct.pack_into("<i", buf, pos + 1, disp)
        return pos + 5

    # Function RVAs
    entry_rva = text_rva + 0x000
    parse_w_rva = text_rva + 0x100
    conv_rva = text_rva + 0x180
    flush_rva = text_rva + 0x200
    draw_rva = text_rva + 0x240
    ctext_v0_rva = text_rva + 0x2C0
    options_draw_rva = text_rva + 0x300
    # Put cMessageWin cluster far enough (> 0x2000) from cOptions so msgWinRange excludes cOptions!
    msgwin_v0_rva = text_rva + 0x6000
    msgwin_render_single_rva = text_rva + 0x6040
    msgwin_render_dual_rva = text_rva + 0x6080

    # NOTE: Because .text is 0xA000 bytes (RVA 0x1000..0xB000), shift .rdata/.data/.pdata RVAs!
    rdata_rva = 0xB000
    data_rva = 0xC000
    pdata_rva = 0xD000

    # Rebuild .rdata with updated rdata_rva
    rdata = bytearray(0x1000)
    iat_rva = rdata_rva + 0x60
    sleep_iat_rva = iat_rva + 0
    exit_iat_rva = iat_rva + 8
    rdata[dll_name_off : dll_name_off + 13] = b"KERNEL32.dll\x00"
    rdata[hn_sleep_off : hn_sleep_off + 8] = b"\x00\x00Sleep\x00"
    rdata[hn_exit_off : hn_exit_off + 14] = b"\x00\x00ExitProcess\x00"
    struct.pack_into("<QQQ", rdata, ilt_off, rdata_rva + hn_sleep_off, rdata_rva + hn_exit_off, 0)
    struct.pack_into("<QQQ", rdata, 0x60, rdata_rva + hn_sleep_off, rdata_rva + hn_exit_off, 0)
    struct.pack_into(
        "<IIIII",
        rdata,
        0x00,
        rdata_rva + ilt_off,
        0,
        0,
        rdata_rva + dll_name_off,
        iat_rva,
    )
    w_ang_rva = put_wstr(0x100, "ang(")
    w_cbr_rva = put_wstr(0x120, "C[]")
    w_rub_rva = put_wstr(0x140, "$]")
    w_dd_rva = put_wstr(0x160, "$d")
    w_cfmt_rva = put_wstr(0x180, "$C(%d,%d,%d)")

    ctext_vtable_rva = 0
    if include_draw_and_rtti:
        # MSVC x64 RTTI helper in .rdata:
        # TypeDescriptor: [pVFTable(8), spare(8), name\0]
        # COL (24 bytes): [sig=1, offset=0, cdOffset=0, pTD(rva), pCHD(rva), pSelf(colRva)]
        # Vtable: [vtable[-1] = image_base + colRva, vtable[0..] = image_base + slotRva]
        def write_x64_rtti(td_off: int, col_off: int, vt_off: int, name: bytes, slots: list[int]) -> int:
            rdata[td_off + 16 : td_off + 16 + len(name) + 1] = name + b"\x00"
            td_rva = rdata_rva + td_off
            col_rva = rdata_rva + col_off
            struct.pack_into("<IIIIII", rdata, col_off, 1, 0, 0, td_rva, 0, col_rva)
            struct.pack_into("<Q", rdata, vt_off, image_base + col_rva)
            for idx, srva in enumerate(slots):
                struct.pack_into("<Q", rdata, vt_off + 8 + idx * 8, image_base + srva)
            return rdata_rva + vt_off + 8

        ctext_vtable_rva = write_x64_rtti(
            0x200, 0x260, 0x2A0, b".?AVcText@@", [ctext_v0_rva]
        )
        write_x64_rtti(
            0x300,
            0x360,
            0x3A0,
            b".?AVcMessageWin@task@@",
            [msgwin_v0_rva, msgwin_render_single_rva, msgwin_render_dual_rva],
        )

    # 0x000: entry_point:
    # sub rsp, 0x28
    # loop: mov eax, [rip + (data_rva - cur)] ; test eax, eax ; jnz done
    # mov ecx, 20 ; call [rip + sleep_iat] ; jmp loop
    # done: xor ecx, ecx ; call [rip + exit_iat]
    p = 0x000
    text[p : p + 4] = b"\x48\x83\xec\x28"
    p += 4
    loop_pos = p
    # mov eax, dword ptr [rip + disp] (8b 05 disp32)
    text[p] = 0x8B
    text[p + 1] = 0x05
    struct.pack_into("<i", text, p + 2, data_rva - (text_rva + p + 6))
    p += 6
    # test eax, eax; jne done (+16 bytes later)
    text[p : p + 4] = b"\x85\xc0\x75\x0d"
    p += 4
    # mov ecx, 20 (b9 14 00 00 00)
    text[p : p + 5] = b"\xb9\x14\x00\x00\x00"
    p += 5
    # call qword ptr [rip + disp] (ff 15 disp32)
    text[p] = 0xFF
    text[p + 1] = 0x15
    struct.pack_into("<i", text, p + 2, sleep_iat_rva - (text_rva + p + 6))
    p += 6
    # jmp short loop_pos
    rel_loop = loop_pos - (p + 2)
    text[p : p + 2] = struct.pack("<Bb", 0xEB, rel_loop)
    p += 2
    # done: xor ecx, ecx; call [rip + exit_iat]
    text[p : p + 2] = b"\x31\xc9"
    p += 2
    text[p] = 0xFF
    text[p + 1] = 0x15
    struct.pack_into("<i", text, p + 2, exit_iat_rva - (text_rva + p + 6))
    p += 6
    text[p] = 0xC3
    entry_end_rva = text_rva + p + 1

    # 0x100: cText::ParseW(rcx=this, rdx=wchar_t*)
    # Frame padding so Frida Interceptor inline trampoline (14 bytes on x64) fits cleanly!
    p = 0x100
    text[p : p + 4] = b"\x48\x83\xec\x28"  # sub rsp, 0x28
    p += 4
    p = emit_lea_rip(text, p, 0x05, w_ang_rva)  # lea rax, [rip+ang(]
    p = emit_lea_rip(text, p, 0x05, w_cbr_rva)  # lea rax, [rip+C[]]
    p = emit_lea_rip(text, p, 0x05, w_rub_rva)  # lea rax, [rip+$]]
    p = emit_lea_rip(text, p, 0x05, w_dd_rva)   # lea rax, [rip+$d]
    text[p : p + 7] = b"\x31\xc0\x48\x83\xc4\x28\xc3"  # xor eax,eax; add rsp,0x28; ret
    parse_w_end_rva = text_rva + p + 7

    # 0x180: cText::ConvertUtf8 (converter referencing $C(%d,%d,%d) and $d, calling ParseW)
    p = 0x180
    text[p : p + 4] = b"\x48\x83\xec\x28"
    p += 4
    p = emit_lea_rip(text, p, 0x05, w_cfmt_rva)
    p = emit_lea_rip(text, p, 0x05, w_dd_rva)
    p = emit_call_rel(text, p, parse_w_rva)
    text[p : p + 5] = b"\x48\x83\xc4\x28\xc3"
    conv_end_rva = text_rva + p + 5

    # 0x200: cText::FlushAsync(rcx=this) -> dummy check then skips or calls ParseW
    # Keep actual call to ParseW in an unreachable branch so calling FlushAsync(this) doesn't re-invoke ParseW with junk rdx!
    p = 0x200
    text[p : p + 4] = b"\x48\x83\xec\x28"
    p += 4
    # xor eax, eax; test eax, eax; jz +7 (skip call ParseW)
    text[p : p + 6] = b"\x31\xc0\x85\xc0\x74\x05"
    p += 6
    p = emit_call_rel(text, p, parse_w_rva)
    text[p : p + 5] = b"\x48\x83\xc4\x28\xc3"
    flush_end_rva = text_rva + p + 5

    # 0x240: cText::Draw(rcx=this, edx=alpha) -> calls FlushAsync, returns
    p = 0x240
    text[p : p + 4] = b"\x48\x83\xec\x28"
    p += 4
    text[p : p + 8] = b"\x90" * 8  # ample prologue bytes for x64 hook trampoline
    p += 8
    p = emit_call_rel(text, p, flush_rva)
    text[p : p + 5] = b"\x48\x83\xc4\x28\xc3"
    draw_end_rva = text_rva + p + 5

    # 0x2C0: cText::v0 stub
    p = 0x2C0
    text[p : p + 5] = b"\x48\x83\xec\x28\x90"
    p += 5
    text[p : p + 5] = b"\x48\x83\xc4\x28\xc3"
    ctext_v0_end_rva = text_rva + p + 5

    # 0x300: cOptions::DrawUI(rcx=cText*) -> calls cText::Draw from OUTSIDE cMessageWin cluster!
    p = 0x300
    text[p : p + 4] = b"\x48\x83\xec\x28"
    p += 4
    p = emit_call_rel(text, p, draw_rva)
    text[p : p + 5] = b"\x48\x83\xc4\x28\xc3"
    options_draw_end_rva = text_rva + p + 5

    # 0x6000: cMessageWin::v0 stub
    p = 0x6000
    text[p : p + 5] = b"\x48\x83\xec\x28\x90"
    p += 5
    text[p : p + 5] = b"\x48\x83\xc4\x28\xc3"
    msgwin_v0_end_rva = text_rva + p + 5

    # 0x6040: cMessageWin::RenderSingle(rcx=cText*) -> calls cText::Draw
    p = 0x6040
    text[p : p + 4] = b"\x48\x83\xec\x28"
    p += 4
    p = emit_call_rel(text, p, draw_rva)
    text[p : p + 5] = b"\x48\x83\xc4\x28\xc3"
    msgwin_render_single_end_rva = text_rva + p + 5

    # 0x6080: cMessageWin::RenderDual(rcx=cTextFirst*, rdx=cTextSecond*)
    # Calls cText::Draw(rcx) at site 1, then calls cText::Draw(rdx) at site 2 (higher RVA = Text1!)
    p = 0x6080
    text[p : p + 5] = b"\x53\x48\x83\xec\x20"  # push rbx; sub rsp, 0x20
    p += 5
    text[p : p + 3] = b"\x48\x89\xd3"  # mov rbx, rdx
    p += 3
    p = emit_call_rel(text, p, draw_rva)
    text[p : p + 3] = b"\x48\x89\xd9"  # mov rcx, rbx
    p += 3
    p = emit_call_rel(text, p, draw_rva)
    text[p : p + 6] = b"\x48\x83\xc4\x20\x5b\xc3"  # add rsp, 0x20; pop rbx; ret
    msgwin_render_dual_end_rva = text_rva + p + 6

    # --- .pdata (sorted RUNTIME_FUNCTION table) ---
    pfuncs = [
        (entry_rva, entry_end_rva),
        (parse_w_rva, parse_w_end_rva),
        (conv_rva, conv_end_rva),
        (flush_rva, flush_end_rva),
        (draw_rva, draw_end_rva),
        (ctext_v0_rva, ctext_v0_end_rva),
        (options_draw_rva, options_draw_end_rva),
        (msgwin_v0_rva, msgwin_v0_end_rva),
        (msgwin_render_single_rva, msgwin_render_single_end_rva),
        (msgwin_render_dual_rva, msgwin_render_dual_end_rva),
    ]
    for idx, (b_rva, e_rva) in enumerate(pfuncs):
        struct.pack_into("<III", pdata, idx * 12, b_rva, e_rva, 0)
    pdata_valid_size = len(pfuncs) * 12

    # --- Assemble PE64 headers ---
    headers_size = 0x400
    pe_off = 0x80
    num_sections = 4
    opt_size = 0xF0

    hdr = bytearray(headers_size)
    hdr[0:2] = b"MZ"
    struct.pack_into("<I", hdr, 0x3C, pe_off)
    hdr[pe_off : pe_off + 4] = b"PE\x00\x00"
    # COFF File Header: Machine=AMD64 (0x8664), Characteristics=EXECUTABLE|LARGE_ADDRESS_AWARE
    struct.pack_into("<HHIIIHH", hdr, pe_off + 4, 0x8664, num_sections, 0, 0, 0, opt_size, 0x0022)

    opt_off = pe_off + 24
    # Optional Header PE32+ (magic 0x20B)
    struct.pack_into("<HBBIIIII", hdr, opt_off, 0x020B, 14, 0, len(text), 0x3000, 0, entry_rva, text_rva)
    struct.pack_into("<QII", hdr, opt_off + 24, image_base, sec_align, file_align)
    struct.pack_into("<HHHHHH", hdr, opt_off + 40, 6, 0, 0, 0, 6, 0)
    size_of_image = pdata_rva + sec_align
    # DllCharacteristics = 0 (fixed base, no ASLR needed, matches static vtable VAs cleanly)
    struct.pack_into("<IIIIHH", hdr, opt_off + 52, 0, size_of_image, headers_size, 0, 3, 0)
    struct.pack_into("<QQQQII", hdr, opt_off + 72, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)

    # Data Directories (start at opt_off + 112)
    dd_off = opt_off + 112
    # [1] Import Table
    struct.pack_into("<II", hdr, dd_off + 1 * 8, rdata_rva, 40)
    # [3] Exception Table (.pdata)
    struct.pack_into("<II", hdr, dd_off + 3 * 8, pdata_rva, pdata_valid_size)
    # [12] IAT
    struct.pack_into("<II", hdr, dd_off + 12 * 8, iat_rva, 24)

    # Section Headers
    sec_off = opt_off + opt_size
    sec_specs = [
        (b".text\x00\x00\x00", len(text), text_rva, len(text), 0x60000020),
        (b".rdata\x00\x00", len(rdata), rdata_rva, len(rdata), 0x40000040),
        (b".data\x00\x00\x00", len(data_sec), data_rva, len(data_sec), 0xC0000040),
        (b".pdata\x00\x00", pdata_valid_size, pdata_rva, len(pdata), 0x40000040),
    ]
    raw_cursor = headers_size
    for idx, (sname, vsz, rva, rsz, chars) in enumerate(sec_specs):
        s = sec_off + idx * 40
        hdr[s : s + 8] = sname
        struct.pack_into("<IIIIIIHHI", hdr, s + 8, vsz, rva, rsz, raw_cursor, 0, 0, 0, 0, chars)
        raw_cursor += rsz

    exe_path.write_bytes(bytes(hdr) + bytes(text) + bytes(rdata) + bytes(data_sec) + bytes(pdata))
    return {
        "parse_w_rva": parse_w_rva,
        "draw_rva": draw_rva,
        "options_draw_rva": options_draw_rva,
        "render_single_rva": msgwin_render_single_rva,
        "render_dual_rva": msgwin_render_dual_rva,
        "ctext_vtable_rva": ctext_vtable_rva,
        "data_rva": data_rva,
    }


def _drive_mock_pe64(
    exe_path: Path,
    driver_js: str,
    step_names_and_waits: list[tuple[str, float]],
    expected_events: int,
) -> list[dict[str, Any]]:
    """Launch mock PE64, load runtime.js + lucasystem.js + win32_gdi.js + driver, collect events."""
    proc = subprocess.Popen(
        [str(exe_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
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
        time.sleep(0.2)
        session = frida.attach(proc.pid)
        bundle = "\n;\n".join(
            [
                RUNTIME_JS.read_text(encoding="utf-8"),
                LUCASYSTEM_JS.read_text(encoding="utf-8"),
                WIN32_GDI_JS.read_text(encoding="utf-8"),
                driver_js,
            ]
        )
        script = session.create_script(bundle)
        script.on("message", on_message)
        script.load()

        for step_name, wait_sec in step_names_and_waits:
            getattr(script.exports_sync, step_name)()
            if wait_sec > 0:
                time.sleep(wait_sec)
        _wait_for_count(events, lock, expected_events, timeout=4.0)
        # Allow any unwanted extra/duplicate timers to settle before asserting exact counts
        time.sleep(0.15)
        assert not errors, f"Frida script errors: {errors}"
        with lock:
            return list(events)
    finally:
        if script is not None:
            try:
                script.exports_sync.stop_target()
            except Exception:
                pass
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


def test_lucasystem_frida17_multilang_live_switch_and_filter_pe64(tmp_path: Path) -> None:
    exe = tmp_path / "mock_lucasystem_x64.exe"
    info = _build_mock_lucasystem_pe64(exe, include_draw_and_rtti=True)

    driver_js = f"""
    const _base = Process.enumerateModules()[0].base;
    const _parseW = new NativeFunction(_base.add({info["parse_w_rva"]}), 'void', ['pointer', 'pointer']);
    const _renderSingle = new NativeFunction(_base.add({info["render_single_rva"]}), 'void', ['pointer']);
    const _renderDual = new NativeFunction(_base.add({info["render_dual_rva"]}), 'void', ['pointer', 'pointer']);
    const _optionsDraw = new NativeFunction(_base.add({info["options_draw_rva"]}), 'void', ['pointer']);
    const _vt = _base.add({info["ctext_vtable_rva"]});
    const _slots = [];
    for (let i = 0; i < 7; i++) {{
      const obj = Memory.alloc(0x40);
      obj.writePointer(_vt);
      _slots.push(obj);
    }}
    const _keep = [];
    function _mkW(s) {{
      const p = Memory.allocUtf16String(s);
      _keep.push(p);
      return p;
    }}
    globalThis._lucaMockKeep = [_slots, _keep];

    rpc.exports.stopTarget = function () {{
      _base.add({info["data_rva"]}).writeU32(1);
    }};
    rpc.exports.step1MultiLangBurst = function () {{
      // 5-language burst -> cMessageWin draws ONLY English (slot 1) + 5 redundant frames
      _parseW(_slots[0], _mkW("「$[休止状態$/サスペンド$]から目覚めたばかりだ」"));
      _parseW(_slots[1], _mkW("❝Yes. Of course, but she's not a new ❛person❜.❞"));
      _parseW(_slots[2], _mkW("≪\xa0C'est vrai, mais...\xa0≫"));
      _parseW(_slots[3], _mkW("“确实是这样。”"));
      _parseW(_slots[4], _mkW("「確實是這樣。」"));
      for (let f = 0; f < 5; f++) {{
        _renderSingle(_slots[1]);
      }}
      // Also draw an Options UI cText from OUTSIDE cMessageWin -> must be ignored!
      _parseW(_slots[6], _mkW("Options Menu Preview Text"));
      _optionsDraw(_slots[6]);
    }};
    rpc.exports.step2LiveLangSwitch = function () {{
      // Live language switch ('L' key) -> switches to Japanese (slot 0) WITHOUT calling ParseW!
      for (let f = 0; f < 4; f++) {{
        _renderSingle(_slots[0]);
      }}
    }};
    rpc.exports.step3DualLang = function () {{
      // Dual-Language mode (Text2=EN slot[1], Text1=JP slot[0] drawn in same frame)
      _parseW(_slots[0], _mkW("「$[$b情報送信装置$/テレメーター$]を確認して」"));
      _parseW(_slots[1], _mkW("❝Please check the telemeter.❞"));
      _renderDual(_slots[1], _slots[0]);
    }};
    rpc.exports.step4AdvSpeaker = function () {{
      // ADV separate speaker nameplate + dialogue body
      _parseW(_slots[5], _mkW("倉橋里美"));
      _parseW(_slots[0], _mkW("「入り口は$[$b一箇所$]しかない。」"));
      _renderDual(_slots[5], _slots[0]);
    }};
    rpc.exports.step5SameSpeaker = function () {{
      // Consecutive line by SAME speaker (nameplate still rendered, body changes)
      _parseW(_slots[0], _mkW("「だから私が確認します」"));
      _renderDual(_slots[5], _slots[0]);
    }};
    rpc.exports.step6NarrationReset = function () {{
      // Narration line (only body drawn, nameplate hidden > 80ms -> speaker resets to "")
      _parseW(_slots[0], _mkW("星々が静かに輝いていた。"));
      _renderSingle(_slots[0]);
    }};
    """

    raw_events = _drive_mock_pe64(
        exe,
        driver_js,
        [
            ("step1_multi_lang_burst", 0.08),
            ("step2_live_lang_switch", 0.08),
            ("step3_dual_lang", 0.08),
            ("step4_adv_speaker", 0.08),
            ("step5_same_speaker", 0.14),
            ("step6_narration_reset", 0.08),
        ],
        expected_events=7,
    )
    cleaned = [
        ev
        for raw in raw_events
        if (ev := clean_hook_event(raw, engine_id="lucasystem")) is not None
    ]

    # Zero GDI events, zero Options UI leaks, zero 5-language burst spam!
    assert all(ev.stream.startswith("lucasystem:") for ev in cleaned), cleaned
    assert all("Options Menu" not in ev.text for ev in cleaned), cleaned

    primary = [ev for ev in cleaned if ev.stream == "lucasystem:text"]
    secondary = [ev for ev in cleaned if ev.stream == "lucasystem:text2"]

    assert len(primary) == 6, primary
    assert primary[0].auto_select is True
    assert primary[0].priority == 100
    assert primary[0].speaker == ""
    assert primary[0].text == "“Yes. Of course, but she's not a new ‘person’.”"

    # Live 'L' switch emitted Japanese immediately with ruby stripped
    assert primary[1].speaker == ""
    assert primary[1].text == "「休止状態から目覚めたばかりだ」"

    # Dual-language: Text1 (JP) on primary, Text2 (EN) on secondary (non-auto-select)
    assert primary[2].text == "「情報送信装置を確認して」"
    assert len(secondary) == 1, secondary
    assert secondary[0].auto_select is False
    assert secondary[0].priority == 70
    assert secondary[0].text == "“Please check the telemeter.”"

    # ADV separate nameplate -> consecutive same speaker -> narration speaker reset
    assert primary[3].speaker == "倉橋里美"
    assert primary[3].text == "「入り口は一箇所しかない。」"
    assert primary[4].speaker == "倉橋里美"
    assert primary[4].text == "「だから私が確認します」"
    assert primary[5].speaker == ""
    assert primary[5].text == "星々が静かに輝いていた。"


def test_lucasystem_frida17_fallback_without_draw_hook_pe64(tmp_path: Path) -> None:
    exe = tmp_path / "mock_lucasystem_legacy_x64.exe"
    info = _build_mock_lucasystem_pe64(exe, include_draw_and_rtti=False)

    driver_js = f"""
    const _base = Process.enumerateModules()[0].base;
    const _parseW = new NativeFunction(_base.add({info["parse_w_rva"]}), 'void', ['pointer', 'pointer']);
    const _obj0 = Memory.alloc(0x40);
    const _obj1 = Memory.alloc(0x40);
    const _s0 = Memory.allocUtf16String("「$[雪圏球$/スノーグローブ$]なんてどうでしょう？」");
    const _s1 = Memory.allocUtf16String("❝How about Snow Globe?❞");
    globalThis._lucaFallbackKeep = [_obj0, _obj1, _s0, _s1];

    rpc.exports.stopTarget = function () {{
      _base.add({info["data_rva"]}).writeU32(1);
    }};
    rpc.exports.step1Burst = function () {{
      // Multi-slot burst without cText::Draw -> fallback emits slot 0 only (no 2x spam)
      _parseW(_obj0, _s0);
      _parseW(_obj1, _s1);
    }};
    """

    raw_events = _drive_mock_pe64(
        exe,
        driver_js,
        [("step1_burst", 0.10)],
        expected_events=1,
    )
    cleaned = [
        ev
        for raw in raw_events
        if (ev := clean_hook_event(raw, engine_id="lucasystem")) is not None
    ]
    assert len(cleaned) == 1, cleaned
    assert cleaned[0].stream == "lucasystem:text"
    assert cleaned[0].auto_select is True
    assert cleaned[0].text == "「雪圏球なんてどうでしょう？」"


def test_detects_real_planetarian_snow_globe_when_present() -> None:
    exe = Path(r"D:\SteamLibrary\steamapps\common\planetarian Snow Globe\planetarian_SnowGlobe.exe")
    if not exe.is_file():
        pytest.skip("Real planetarian: Snow Globe binary not present")
    prof = detect_engine(exe)
    assert prof == EngineProfile(
        "lucasystem",
        "LucaSystem",
        ("lucasystem.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
