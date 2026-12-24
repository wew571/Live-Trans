"""Tests for NScripter / ONScripter / Ponscripter detection, cleaning, COFF symbols, and Frida 17 hooks."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from typing import Any

import frida
import pytest

from core.hook.detector import (
    EngineProfile,
    detect_engine,
    resolve_nscripter_coff_symbols,
)
from core.hook.dotnet_probe import find_csc_compiler
from core.hook.text_cleaner import clean_hook_event, strip_engine_tags

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
NSCRIPTER_JS = SCRIPTS_DIR / "nscripter.js"
WIN32_GDI_JS = SCRIPTS_DIR / "win32_gdi.js"


def _align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _wait_for_count(
    events: list[dict[str, Any]],
    lock: threading.Lock,
    expected: int,
    timeout: float = 3.0,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with lock:
            if len(events) >= expected:
                return True
        time.sleep(0.015)
    with lock:
        return len(events) >= expected


def test_detects_nscripter_onscripter_and_ponscripter_layouts(tmp_path: Path) -> None:
    expected = EngineProfile(
        "nscripter",
        "NScripter / ONScripter",
        ("nscripter.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Classic NScripter / ONScripter (`nscript.dat` + `arc.nsa`)
    ons_dir = tmp_path / "tsukihime_like"
    ons_dir.mkdir()
    ons_exe = ons_dir / "Tsukihime.exe"
    ons_exe.write_bytes(b"stub")
    (ons_dir / "nscript.dat").write_bytes(b"\xbf\xa4\xa0")
    (ons_dir / "arc.nsa").write_bytes(b"\x00\xd3")
    assert detect_engine(ons_exe) == expected

    # 2. Ponscripter (`0.utf` + `pns.cfg`)
    pns_dir = tmp_path / "narcissu_like"
    pns_dir.mkdir()
    pns_exe = pns_dir / "narci2.exe"
    pns_exe.write_bytes(b"stub")
    (pns_dir / "0.utf").write_text(";mode800, -*- ponscripter -*-\n", encoding="utf-8")
    (pns_dir / "pns.cfg").write_text("", encoding="utf-8")
    assert detect_engine(pns_exe) == expected

    # 3. Open-source ONScripter with plain `0.txt` + `ons.cfg`
    plain_dir = tmp_path / "ons_plain"
    plain_dir.mkdir()
    plain_exe = plain_dir / "game.exe"
    plain_exe.write_bytes(b"stub")
    (plain_dir / "0.txt").write_text("*define\ngame\n", encoding="utf-8")
    (plain_dir / "ons.cfg").write_text("window-width=800\n", encoding="utf-8")
    assert detect_engine(plain_exe) == expected

    # 4. Random non-VN directory with only `0.txt` must NOT false-positive as nscripter
    unrelated_dir = tmp_path / "unrelated"
    unrelated_dir.mkdir()
    unrelated_exe = unrelated_dir / "app.exe"
    unrelated_exe.write_bytes(b"stub")
    (unrelated_dir / "0.txt").write_text("not a game\n", encoding="utf-8")
    assert detect_engine(unrelated_exe).engine_id != "nscripter"


def test_nscripter_tag_stripping_preserves_meaning_and_strips_inline_markup() -> None:
    assert strip_engine_tags("^!s0~i %120 x-20 y-40~Narcissu~i =0~!sd", "nscripter") == "Narcissu"
    assert strip_engine_tags("^(月姫/つきひめ)の世界へようこそ。^@^", "nscripter") == "月姫の世界へようこそ。"
    assert strip_engine_tags("#EEFCFDおはよう！\\@", "nscripter") == "おはよう！"
    assert strip_engine_tags("#FF0000Hello #FFFFFFAlice", "nscripter") == "Hello Alice"
    assert strip_engine_tags("In front of the \ufb01rst \ufb02oor o\ufb03ce.", "nscripter") == "In front of the first floor office."
    # Non-ruby parentheticals, 7+ hex IDs, and wave dashes stay intact
    assert strip_engine_tags("Choose (yes/no) #1234567 #deadbeef or 1/2 〜 3/4", "nscripter") == (
        "Choose (yes/no) #1234567 #deadbeef or 1/2 〜 3/4"
    )


def _build_pe64_onscripter_mock_dll(dll_path: Path) -> Path:
    """Build a PE32+ DLL mimicking ONScripter::drawChar calling drawGlyph twice (shadow + fg) -> TTF_GlyphMetrics.

    Exports:
      - TTF_GlyphMetrics(font, ch, minx, maxx, miny, maxy, adv) at RVA 0x1040
      - TTF_RenderGlyph_Shaded(font, ch, fg, bg) at RVA 0x1080
      - DrawGlyph(font, ch, cacheHit) at RVA 0x10C0 -> calls TTF_GlyphMetrics; if !cacheHit calls TTF_RenderGlyph_Shaded
      - DrawCharShadowed(font, ch, cacheHit) at RVA 0x1140 -> calls DrawGlyph twice (shadow site + fg site)
      - DrawCharUnshadowed(font, ch, cacheHit) at RVA 0x11C0 -> calls DrawGlyph once
    """
    assert struct.calcsize("P") == 8
    text_buf = bytearray(0x240)
    for i in range(len(text_buf)):
        text_buf[i] = 0xCC

    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 16) + b"\xc3"
    text_buf[0x00 : 0x00 + len(dll_main)] = dll_main

    stub_ret = b"\x48\x83\xec\x28" + (b"\x90" * 16) + b"\x31\xc0\x48\x83\xc4\x28\xc3"
    text_buf[0x40 : 0x40 + len(stub_ret)] = stub_ret  # TTF_GlyphMetrics (0x1040)
    text_buf[0x80 : 0x80 + len(stub_ret)] = stub_ret  # TTF_RenderGlyph_Shaded (0x1080)

    # DrawGlyph(rcx=font, edx=ch, r8d=cacheHit) at RVA 0x10C0:
    #   push rbx; push rsi; push rdi; sub rsp, 0x20
    #   mov rbx, rcx; mov esi, edx; mov edi, r8d
    #   call TTF_GlyphMetrics (0x1040)
    #   test edi, edi; jnz .skip
    #   mov rcx, rbx; mov edx, esi; call TTF_RenderGlyph_Shaded (0x1080)
    # .skip: add rsp, 0x20; pop rdi; pop rsi; pop rbx; ret
    dg = bytearray(b"\x53\x56\x57\x48\x83\xec\x20\x48\x89\xcb\x89\xd6\x44\x89\xc7")
    call1_rva = 0x10C0 + len(dg)
    dg += b"\xe8" + struct.pack("<i", 0x1040 - (call1_rva + 5))
    dg += b"\x85\xff\x75\x0a"  # test edi, edi; jnz +10 (skip mov+mov+call = 3+2+5 = 10)
    dg += b"\x48\x89\xd9\x89\xf2"
    call2_rva = 0x10C0 + len(dg)
    dg += b"\xe8" + struct.pack("<i", 0x1080 - (call2_rva + 5))
    dg += b"\x48\x83\xc4\x20\x5f\x5e\x5b\xc3"
    text_buf[0xC0 : 0xC0 + len(dg)] = dg

    # DrawCharShadowed(rcx=font, edx=ch, r8d=cacheHit) at RVA 0x1140:
    #   push rbx; push rsi; push rdi; sub rsp, 0x20
    #   mov rbx, rcx; mov esi, edx; mov edi, r8d
    #   call DrawGlyph (0x10C0)  [shadow pass -> return addr A]
    #   mov rcx, rbx; mov edx, esi; mov r8d, edi
    #   call DrawGlyph (0x10C0)  [foreground pass -> return addr B]
    #   add rsp, 0x20; pop rdi; pop rsi; pop rbx; ret
    dcs = bytearray(b"\x53\x56\x57\x48\x83\xec\x20\x48\x89\xcb\x89\xd6\x44\x89\xc7")
    s1_rva = 0x1140 + len(dcs)
    dcs += b"\xe8" + struct.pack("<i", 0x10C0 - (s1_rva + 5))
    dcs += b"\x48\x89\xd9\x89\xf2\x41\x89\xf8"
    s2_rva = 0x1140 + len(dcs)
    dcs += b"\xe8" + struct.pack("<i", 0x10C0 - (s2_rva + 5))
    dcs += b"\x48\x83\xc4\x20\x5f\x5e\x5b\xc3"
    text_buf[0x140 : 0x140 + len(dcs)] = dcs

    # DrawCharUnshadowed(rcx=font, edx=ch, r8d=cacheHit) at RVA 0x11C0:
    dcu = bytearray(b"\x48\x83\xec\x28")
    u1_rva = 0x11C0 + len(dcu)
    dcu += b"\xe8" + struct.pack("<i", 0x10C0 - (u1_rva + 5))
    dcu += b"\x48\x83\xc4\x28\xc3"
    text_buf[0x1C0 : 0x1C0 + len(dcu)] = dcu

    exports = sorted(
        [
            ("DrawCharShadowed", 0x1140),
            ("DrawCharUnshadowed", 0x11C0),
            ("DrawGlyph", 0x10C0),
            ("TTF_GlyphMetrics", 0x1040),
            ("TTF_RenderGlyph_Shaded", 0x1080),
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

    file_hdr = struct.pack("<HHIIIHH", 0x8664, 3, 0, 0, 0, 240, 0x2022)
    opt_fixed = struct.pack(
        "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
        0x020B, 14, 0,
        text_raw_size, rdata_raw_size + 0x200, 0,
        0x1000, 0x1000,
        0x180000000,
        0x1000, 0x200,
        6, 0, 0, 0, 6, 0,
        0, size_of_image, 0x200, 0,
        3, 0x0160,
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


def test_nscripter_onscripter_ttf_glyph_metrics_dedups_shadow_preserves_cache_hits_and_blocks_gdi_dup(
    tmp_path: Path,
) -> None:
    """Verify ONScripter TTF_GlyphMetrics captures cache hits + misses, collapses shadow+fg twins, and suppresses win32_gdi."""
    dll_path = _build_pe64_onscripter_mock_dll(tmp_path / "mock_onscripter.dll")
    bundle_src = "\n".join(
        [
            RUNTIME_JS.read_text(encoding="utf-8"),
            NSCRIPTER_JS.read_text(encoding="utf-8"),
            WIN32_GDI_JS.read_text(encoding="utf-8"),
        ]
    )

    child_script = f"""
import ctypes
import sys
import time

lib = ctypes.CDLL(r"{dll_path}")
lib.DrawCharShadowed.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_int]
lib.DrawCharShadowed.restype = None
lib.DrawCharUnshadowed.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_int]
lib.DrawCharUnshadowed.restype = None

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# 1. Shadowed Japanese dialogue with glyph cache misses + genuine double 'い'
for ch in "いいえ、月姫です。":
    lib.DrawCharShadowed(0x1000, ord(ch), 0)
time.sleep(0.24)

# 2. Second line with 100% glyph cache hits (TTF_RenderGlyph_Shaded NOT called!) + spaces + double letters
for ch in "The book looked good.":
    lib.DrawCharShadowed(0x1000, ord(ch), 1)
time.sleep(0.24)

# 3. Unshadowed line (only 1 DrawGlyph call per char) with genuine double 'い'
for ch in "いいえ":
    lib.DrawCharUnshadowed(0x1000, ord(ch), 1)

sys.stdout.write("DONE\\n")
sys.stdout.flush()
sys.stdin.readline()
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
        assert _wait_for_count(events, lock, 3, timeout=3.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        assert len(captured) == 3, f"Expected exactly 3 nscripter:text events (0 win32_gdi dupes), got {captured}"
        texts = []
        for ev in captured:
            assert ev["stream"] == "nscripter:text"
            assert ev["auto_select"] is True
            assert ev["priority"] == 100
            cleaned = clean_hook_event(ev, engine_id="nscripter")
            assert cleaned is not None
            texts.append(cleaned.text)

        assert texts == [
            "いいえ、月姫です。",
            "The book looked good.",
            "いいえ",
        ]

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        child.stdin.write("EXIT\n")
        child.stdin.flush()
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


def _build_pe32_ponscripter_mock_dll(dll_path: Path) -> Path:
    """Build a PE32 (x86) DLL with MinGW __thiscall/cdecl-stack-compatible Ponscripter draw hooks.

    Exports:
      - DrawGlyph(dst, fi, color, Uint16 text, x, y, shadow) at RVA 0x1040 (args[3] = [ebp+0x14])
      - DrawChar(const char *s, fi, flushFlag, lookbackFlag) at RVA 0x1080 (skips '~'/' ', calls DrawGlyph x2)
      - DrawString(const char *str) at RVA 0x1140 (calls DrawGlyph('M') internally to verify drawStringDepth gating)
    """
    text_buf = bytearray(0x200)
    for i in range(len(text_buf)):
        text_buf[i] = 0xCC

    # DllMain(hInst, reason, reserved) -> __stdcall ret 0x0c
    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 8) + b"\xc2\x0c\x00"
    text_buf[0x00 : 0x00 + len(dll_main)] = dll_main

    # DrawGlyph at RVA 0x1040: push ebp; mov ebp, esp; mov eax, [ebp+0x14]; movzx eax, ax; nop*12; pop ebp; ret
    dg = b"\x55\x89\xe5\x8b\x45\x14\x0f\xb7\xc0" + (b"\x90" * 12) + b"\x5d\xc3"
    text_buf[0x40 : 0x40 + len(dg)] = dg

    # DrawChar at RVA 0x1080:
    dc = bytearray()
    dc += b"\x55\x89\xe5\x53\x56"  # push ebp; mov ebp, esp; push ebx; push esi
    dc += b"\x8b\x75\x08"          # mov esi, [ebp+8] (sPtr)
    dc += b"\x0f\xb6\x06"          # movzx eax, byte [esi]
    dc += b"\x3c\x7e"              # cmp al, '~'
    je_tilde = len(dc)
    dc += b"\x74\x00"              # je .ret0 (patched)
    dc += b"\x3c\x20"              # cmp al, ' '
    je_space = len(dc)
    dc += b"\x74\x00"              # je .ret0 (patched)
    dc += b"\x3c\x80"              # cmp al, 0x80
    jb_ascii = len(dc)
    dc += b"\x72\x00"              # jb .have_cp (patched)
    # 3-byte UTF-8 -> UCS-2 codepoint in eax
    dc += b"\x83\xe0\x0f\xc1\xe0\x0c"          # and eax, 0x0f; shl eax, 12
    dc += b"\x0f\xb6\x5e\x01\x83\xe3\x3f\xc1\xe3\x06\x09\xd8"  # b1
    dc += b"\x0f\xb6\x5e\x02\x83\xe3\x3f\x09\xd8"              # b2
    have_cp = len(dc)
    dc[jb_ascii + 1] = have_cp - (jb_ascii + 2)
    dc += b"\x89\xc3"              # mov ebx, eax
    # Call 1 (shadow pass): DrawGlyph(0, 0, 0, ebx, 0, 0, 1)
    dc += b"\x6a\x01\x6a\x00\x6a\x00\x53\x6a\x00\x6a\x00\x6a\x00"
    c1_rva = 0x1080 + len(dc)
    dc += b"\xe8" + struct.pack("<i", 0x1040 - (c1_rva + 5))
    dc += b"\x83\xc4\x1c"          # add esp, 28
    # Call 2 (foreground pass): DrawGlyph(0, 0, 0, ebx, 0, 0, 0)
    dc += b"\x6a\x00\x6a\x00\x6a\x00\x53\x6a\x00\x6a\x00\x6a\x00"
    c2_rva = 0x1080 + len(dc)
    dc += b"\xe8" + struct.pack("<i", 0x1040 - (c2_rva + 5))
    dc += b"\x83\xc4\x1c"          # add esp, 28
    dc += b"\xeb\x02"              # jmp .done
    ret0 = len(dc)
    dc[je_tilde + 1] = ret0 - (je_tilde + 2)
    dc[je_space + 1] = ret0 - (je_space + 2)
    dc += b"\x31\xc0"              # xor eax, eax
    dc += b"\x5e\x5b\x5d\xc3"      # pop esi; pop ebx; pop ebp; ret
    assert len(dc) <= 0xC0
    text_buf[0x80 : 0x80 + len(dc)] = dc

    # DrawString at RVA 0x1140: push ebp; mov ebp, esp; DrawGlyph(0,0,0,'M',0,0,0); pop ebp; ret
    ds = bytearray(b"\x55\x89\xe5\x6a\x00\x6a\x00\x6a\x00\x6a\x4d\x6a\x00\x6a\x00\x6a\x00")
    cs_rva = 0x1140 + len(ds)
    ds += b"\xe8" + struct.pack("<i", 0x1040 - (cs_rva + 5))
    ds += b"\x83\xc4\x1c\x5d\xc3"
    text_buf[0x140 : 0x140 + len(ds)] = ds

    exports = sorted(
        [
            ("DrawChar", 0x1080),
            ("DrawGlyph", 0x1040),
            ("DrawString", 0x1140),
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

    # PE32 (0x014C) with 224-byte Optional Header (0x010B)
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


def test_nscripter_ponscripter_coff_drawchar_drawglyph_and_drawstring_on_ia32(tmp_path: Path) -> None:
    """Verify COFF symbol resolution + live Frida 17 x86 Ponscripter drawChar+drawGlyph+drawString hooks."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x86 Ponscripter test target")

    # 1. Verify synthetic PE32 COFF symbol parser extracts exact Ponscripter RVAs
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

    sym_names = [
        b"__ZN16PonscripterLabel9drawGlyphEP11SDL_SurfaceP8FontinfoR9SDL_ColortfibP13AnimationInfoP8SDL_RectRS8_",
        b"__ZN16PonscripterLabel8drawCharEPKcP8FontinfobbP11SDL_SurfaceP13AnimationInfoP8SDL_Rect",
        b"__ZN16PonscripterLabel10drawStringEPKc5rgb_tP8FontinfobP11SDL_SurfaceP8SDL_RectP13AnimationInfob",
        b"_FT_Load_Char",
    ]
    sym_vals = [0x36410, 0x36730, 0x36A80, 0x17D1F9]
    strtab = bytearray(4)
    sym_table = bytearray()
    for name, val in zip(sym_names, sym_vals):
        off = len(strtab)
        strtab.extend(name + b"\x00")
        sym_table.extend(struct.pack("<IIIhHBB", 0, off, val, 1, 0x20, 2, 0))
    struct.pack_into("<I", strtab, 0, len(strtab))

    ptr_sym = 0x400
    file_hdr = struct.pack("<HHIIIHH", 0x014C, 1, 0, ptr_sym, len(sym_names), 224, 0x0102)
    opt_hdr = bytearray(224)
    struct.pack_into("<H", opt_hdr, 0, 0x010B)
    sec_hdr = struct.pack("<8sIIIIIIHHI", b".text\x00\x00\x00", 0x200000, 0x1000, 0x200, 0x200, 0, 0, 0, 0, 0x60000020)
    pe_bytes = (
        (bytes(dos) + b"PE\x00\x00" + file_hdr + bytes(opt_hdr) + sec_hdr).ljust(0x200, b"\x00")
        + (b"\x90" * 0x200)
        + bytes(sym_table)
        + bytes(strtab)
    )
    fake_pns = tmp_path / "fake_ponscripter.exe"
    fake_pns.write_bytes(pe_bytes)

    resolved = resolve_nscripter_coff_symbols(fake_pns)
    assert resolved == {
        "ponscripter_draw_glyph": 0x37410,
        "ponscripter_draw_char": 0x37730,
        "ponscripter_draw_string": 0x37A80,
        "ft_load_char": 0x17E1F9,
    }

    # 2. Live Frida 17 x86 execution test of coordinated drawChar + drawGlyph*2 + slow typewriter + drawString isolation
    dll_path = _build_pe32_ponscripter_mock_dll(tmp_path / "mock_ponscripter_x86.dll")
    dll_escaped = str(dll_path).replace("\\", "\\\\")
    cs_src = f"""
using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

static class PonscripterHost
{{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr LoadLibrary(string path);

    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    static extern IntPtr GetProcAddress(IntPtr hMod, string procName);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int DrawCharFn(IntPtr sPtr, IntPtr fi, int flushFlag, int lookbackFlag);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int DrawStringFn(IntPtr strPtr);

    static void Main()
    {{
        IntPtr mod = LoadLibrary("{dll_escaped}");
        if (mod == IntPtr.Zero) throw new Exception("LoadLibrary failed: " + Marshal.GetLastWin32Error());
        var drawChar = (DrawCharFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "DrawChar"), typeof(DrawCharFn));
        var drawString = (DrawStringFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "DrawString"), typeof(DrawStringFn));

        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        // Slow typewriter (45 ms/char): "~" tag skipped, space preserved, doubled 'い' preserved, shadow collapsed
        string[] tokens = new string[] {{ "~", "H", "i", " ", "い", "い", "え", "~" }};
        foreach (string tok in tokens)
        {{
            byte[] b = Encoding.UTF8.GetBytes(tok + "\\0");
            IntPtr p = Marshal.AllocHGlobal(b.Length);
            Marshal.Copy(b, 0, p, b.Length);
            drawChar(p, IntPtr.Zero, 1, 1);
            Marshal.FreeHGlobal(p);
            Thread.Sleep(45);
        }}

        // Menu label via DrawString calls DrawGlyph('M') internally -> must stay isolated on nscripter:string
        byte[] menuBytes = Encoding.UTF8.GetBytes("Menu Label\\0");
        IntPtr mp = Marshal.AllocHGlobal(menuBytes.Length);
        Marshal.Copy(menuBytes, 0, mp, menuBytes.Length);
        drawString(mp);
        Marshal.FreeHGlobal(mp);

        Console.WriteLine("DONE");
        Console.Out.Flush();
        Console.ReadLine();
    }}
}}
"""
    cs_path = tmp_path / "pns_host_x86.cs"
    exe_path = tmp_path / "pns_host_x86.exe"
    cs_path.write_text(cs_src, encoding="utf-8")
    comp = subprocess.run(
        [str(csc), "/nologo", "/optimize+", "/target:exe", "/platform:x86", f"/out:{exe_path}", str(cs_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert comp.returncode == 0, f"csc x86 compile failed: {comp.stdout}\n{comp.stderr}"

    bundle_src = "\n".join(
        [
            RUNTIME_JS.read_text(encoding="utf-8"),
            NSCRIPTER_JS.read_text(encoding="utf-8"),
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

        installed = script.exports_sync.apply_engine_symbols(
            {
                "moduleName": dll_path.name,
                "ponscripter_draw_glyph": 0x1040,
                "ponscripter_draw_char": 0x1080,
                "ponscripter_draw_string": 0x1140,
            }
        )
        assert installed == 3

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "DONE"
        assert _wait_for_count(events, lock, 2, timeout=3.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        by_stream: dict[str, list[str]] = {}
        for ev in captured:
            cleaned = clean_hook_event(ev, engine_id="nscripter")
            assert cleaned is not None
            by_stream.setdefault(ev["stream"], []).append(cleaned.text)

        assert by_stream.get("nscripter:text") == ["Hi いいえ"], f"Got events: {captured}"
        assert by_stream.get("nscripter:string") == ["Menu Label"], f"Got events: {captured}"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        time.sleep(0.4)
        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.wait(timeout=5.0) == 0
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


def test_worker_applies_nscripter_coff_symbols_on_attach(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify worker.py resolves COFF symbols and passes them via apply_engine_symbols for nscripter."""
    import io
    from core.hook import detector as detector_mod
    from core.hook import safety as safety_mod
    from core.hook import worker as worker_mod

    fake_exe = tmp_path / "narci2.exe"
    fake_exe.write_bytes(b"stub")
    (tmp_path / "0.utf").write_text(";mode800\n", encoding="utf-8")
    (tmp_path / "pns.cfg").write_text("", encoding="utf-8")

    applied: list[dict[str, int]] = []

    class _FakeExports:
        def apply_engine_symbols(self, syms: dict[str, int]) -> int:
            applied.append(dict(syms))
            return len(syms)

        def dispose(self) -> bool:
            return True

    class _FakeScript:
        def __init__(self) -> None:
            self.exports_sync = _FakeExports()

        def on(self, _ev: str, _cb: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def unload(self) -> None:
            pass

    class _FakeSession:
        def on(self, _ev: str, _cb: Any) -> None:
            pass

        def create_script(self, _src: str) -> _FakeScript:
            return _FakeScript()

        def detach(self) -> None:
            pass

    class _FakeFrida:
        class PermissionDeniedError(Exception):
            pass

        class ProcessNotFoundError(Exception):
            pass

        def attach(self, _pid: int) -> _FakeSession:
            return _FakeSession()

    monkeypatch.setattr(safety_mod, "preflight_check", lambda _pid, _exe: None)
    monkeypatch.setattr(
        detector_mod,
        "resolve_nscripter_coff_symbols",
        lambda _exe: {"ponscripter_draw_char": 0x37730, "ponscripter_draw_glyph": 0x37410},
    )
    monkeypatch.setattr(worker_mod, "_import_frida", lambda: _FakeFrida())

    stdin = io.StringIO('{"cmd": "shutdown"}\n')
    stdout = io.StringIO()
    rc = worker_mod.run_worker(
        ROOT_DIR,
        12345,
        fake_exe,
        stdin=stdin,
        stdout=stdout,
        poll_step_seconds=0.05,
    )
    assert rc == 0
    assert applied == [{"ponscripter_draw_char": 0x37730, "ponscripter_draw_glyph": 0x37410}]


_TSUKIHIME_SAMPLE = ROOT_DIR / "tests" / "engine" / "Tsukihime" / "Game" / "Tsukihime.exe"
_NARCISSU2_SAMPLE = ROOT_DIR / "tests" / "engine" / "narcissu2" / "narci2.exe"


@pytest.mark.skipif(not _TSUKIHIME_SAMPLE.is_file(), reason="Local Tsukihime sample not present")
def test_detects_local_tsukihime_onscripter_sample() -> None:
    assert detect_engine(_TSUKIHIME_SAMPLE) == EngineProfile(
        "nscripter",
        "NScripter / ONScripter",
        ("nscripter.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


@pytest.mark.skipif(not _NARCISSU2_SAMPLE.is_file(), reason="Local Narcissu2 sample not present")
def test_detects_local_narcissu2_ponscripter_sample_and_resolves_coff_symbols() -> None:
    assert detect_engine(_NARCISSU2_SAMPLE) == EngineProfile(
        "nscripter",
        "NScripter / ONScripter",
        ("nscripter.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    syms = resolve_nscripter_coff_symbols(_NARCISSU2_SAMPLE)
    assert syms.get("ponscripter_draw_char") == 0x37730
    assert syms.get("ponscripter_draw_glyph") == 0x37410
    assert syms.get("ponscripter_draw_string") == 0x37A80
