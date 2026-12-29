"""Tests for YU-RIS detection, ruby/speaker cleaning, and Frida 17 hooks."""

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
YURIS_JS = SCRIPTS_DIR / "yuris.js"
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


def test_detects_yuris_variants_and_avoids_magic_collisions(tmp_path: Path) -> None:
    expected = EngineProfile(
        "yuris",
        "YU-RIS",
        ("yuris.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. pac/*.ypf with YPF\0 magic (ClockUp / standard YU-RIS layout)
    d_pac = tmp_path / "yuris_pac"
    (d_pac / "pac").mkdir(parents=True)
    exe_pac = d_pac / "game_trial.exe"
    exe_pac.write_bytes(b"stub")
    (d_pac / "pac" / "sn.ypf").write_bytes(b"YPF\x00\xf4\x01\x00\x00\x10\x00\x00\x00")
    assert detect_engine(exe_pac) == expected

    # 2. Root ysbin.ypf with YPF\0 magic
    d_root = tmp_path / "yuris_root"
    d_root.mkdir()
    exe_root = d_root / "game.exe"
    exe_root.write_bytes(b"stub")
    (d_root / "ysbin.ypf").write_bytes(b"YPF\x00\xea\x01\x00\x00\x04\x00\x00\x00")
    assert detect_engine(exe_root) == expected

    # 3. Unpacked ysbin/*.ybn with YSTB / YSCM magic
    for magic in (b"YSTB", b"YSCM"):
        d_ybn = tmp_path / f"yuris_{magic.decode()}"
        (d_ybn / "ysbin").mkdir(parents=True)
        exe_ybn = d_ybn / "vn.exe"
        exe_ybn.write_bytes(b"stub")
        (d_ybn / "ysbin" / "yst00001.ybn").write_bytes(magic + b"\xf4\x01\x00\x00" + b"\x00" * 16)
        assert detect_engine(exe_ybn) == expected

    # 4. yscfg.dat + yssfs.dat companion pair
    d_cfg = tmp_path / "yuris_cfg"
    d_cfg.mkdir()
    exe_cfg = d_cfg / "game.exe"
    exe_cfg.write_bytes(b"stub")
    (d_cfg / "yscfg.dat").write_bytes(b"\x00" * 128)
    (d_cfg / "yssfs.dat").write_bytes(b"\x00" * 128)
    assert detect_engine(exe_cfg) == expected

    # 5. PE metadata marker
    d_pe = tmp_path / "yuris_pe"
    d_pe.mkdir()
    exe_pe = d_pe / "game.exe"
    exe_pe.write_bytes(b"MZ" + b"\x00" * 64 + b"YU-RIS Debug Info.\x00")
    assert detect_engine(exe_pe) == expected

    # 6. Negatives: non-YPF magic .ypf (e.g. raw MPEG op.ypf), invalid .ybn, or lone yscfg.dat
    d_neg = tmp_path / "not_yuris"
    (d_neg / "pac").mkdir(parents=True)
    exe_neg = d_neg / "other.exe"
    exe_neg.write_bytes(b"stub")
    (d_neg / "pac" / "op.ypf").write_bytes(b"\x00\x00\x01\xba\x21\x00\x01\x00")
    (d_neg / "other.ybn").write_bytes(b"NOPE\x00\x00\x00\x00")
    (d_neg / "yscfg.dat").write_bytes(b"\x00" * 128)
    assert detect_engine(exe_neg).engine_id != "yuris"


def test_yuris_ruby_bouten_and_speaker_splitting() -> None:
    # Real live bouten line from DEAD DAYS (v0.500)
    assert (
        strip_engine_tags(
            "ん？\u3000≪俺／・≫≪は／・≫≪と／・≫≪も／・≫≪か／・≫≪く／・≫……？",
            "yuris",
        )
        == "ん？\u3000俺はともかく……？"
    )
    # Standard YU-RIS ruby variants (full-width ／, half-width /, double-angle 《》), preserving plain titles
    assert strip_engine_tags("≪漢字／かんじ≫と≪秘密/ひみつ≫と《魔法／まほう》", "yuris") == "漢字と秘密と魔法"
    assert strip_engine_tags("《タイトル》はそのまま\\n改行\x02", "yuris") == "《タイトル》はそのまま\n改行"

    # DisplayName／InternalName「Dialogue」 -> displays only DisplayName (no spoiler!)
    ev1 = clean_hook_event(
        {
            "stream": "yuris:text",
            "hook": "YU-RIS",
            "rawHex": "？？？／あいら「お、こいつ目が覚めるっぽい」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="yuris",
    )
    assert ev1 is not None
    assert ev1.speaker == "？？？"
    assert ev1.text == "「お、こいつ目が覚めるっぽい」"
    assert ev1.auto_select is True
    assert ev1.priority == 100

    ev2 = clean_hook_event(
        {
            "stream": "yuris:text",
            "hook": "YU-RIS",
            "rawHex": "危なそうな野郎／天願「そいつにも訊いてみたらどうだ？」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="yuris",
    )
    assert ev2 is not None
    assert ev2.speaker == "危なそうな野郎"
    assert ev2.text == "「そいつにも訊いてみたらどうだ？」"

    ev3 = clean_hook_event(
        {
            "stream": "yuris:text",
            "hook": "YU-RIS",
            "rawHex": "照「もう一人……？」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="yuris",
    )
    assert ev3 is not None
    assert ev3.speaker == "照"
    assert ev3.text == "「もう一人……？」"

    # Bracketed speaker with internal name
    ev4 = clean_hook_event(
        {
            "stream": "yuris:text",
            "hook": "YU-RIS",
            "rawHex": "【？？？／麻奈美】「最後の一人ね……」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="yuris",
    )
    assert ev4 is not None
    assert ev4.speaker == "？？？"
    assert ev4.text == "「最後の一人ね……」"

    # Narration & non-speaker quoted sentences must NOT falsely extract a speaker
    for narration in (
        "後ろの奴が言うと、ギャルっぽいのがうなずいた。",
        "彼は「おはよう」と言った。",
        "彼は言った。「おはよう」",
        "あれ？「うん」",
    ):
        ev_n = clean_hook_event(
            {
                "stream": "yuris:text",
                "hook": "YU-RIS",
                "rawHex": narration.encode("cp932").hex(),
                "encoding": "cp932",
                "auto_select": True,
                "priority": 100,
            },
            engine_id="yuris",
        )
        assert ev_n is not None
        assert ev_n.speaker == "", f"False speaker on narration {narration!r}: {ev_n.speaker!r}"
        assert ev_n.text == narration


def _build_pe32_yuris_test_exe(
    exe_path: Path,
    *,
    buf_off: int,
    len_off: int,
    opcode: int,
    scenario: list[tuple[str, Any]],
) -> Path:
    """Build a native x86 PE32 exe mirroring YU-RIS v0.490/v0.500 TextOutA + g_SjisTable + WORD handler."""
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
    gdi_funcs = ["TextOutA"]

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

    struct.pack_into("<IIIII", rdata, (import_dir_rva - rdata_rva), k32_int_rva, 0, 0, k32_dll_rva, k32_iat_rva)
    struct.pack_into("<IIIII", rdata, (import_dir_rva - rdata_rva) + 20, gdi_int_rva, 0, 0, gdi_dll_rva, gdi_iat_rva)

    ready_rva = rdata_add(b"READY\n", 4)
    done_rva = rdata_add(b"DONE\n", 4)

    # Embed 256-byte Shift-JIS lead-byte table in .rdata
    sjis_tbl = bytes(1 if ((0x81 <= b <= 0x9F) or (0xE0 <= b <= 0xFC)) else 0 for b in range(256))
    sjis_tbl_rva = rdata_add(sjis_tbl, 16)
    sjis_tbl_va = image_base + sjis_tbl_rva

    # Embed CP932 dialogue lines in .rdata
    line_specs: list[tuple[int, int]] = []
    for kind, val in scenario:
        if kind == "word":
            raw = str(val).encode("cp932")
            rva = rdata_add(raw + b"\x00", 4)
            line_specs.append((image_base + rva, len(raw)))
        else:
            line_specs.append((0, 0))

    # Layout in .data (0x403000..0x404000):
    #   +0x000: written dword
    #   +0x010: read_buf
    #   +0x040: g_WordBufPtr (points to g_WordBufStruct at +0x100)
    #   +0x044: g_MemcpyPtr (points to mini_memcpy in .text)
    #   +0x048: g_CurSrcPtr (current CP932 line pointer)
    #   +0x04c: g_CurSrcLen (current CP932 line byte length)
    #   +0x100: g_WordBufStruct (size >= 0x80; [buf_off] -> +0x200, [len_off] = uint32 len)
    #   +0x200: g_WordCharBuf (1536 bytes CP932 buffer)
    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10
    word_struct_ptr_va = image_base + data_rva + 0x40
    memcpy_ptr_va = image_base + data_rva + 0x44
    cur_src_ptr_va = image_base + data_rva + 0x48
    cur_src_len_va = image_base + data_rva + 0x4C
    word_struct_va = image_base + data_rva + 0x100
    word_char_buf_va = image_base + data_rva + 0x200

    text = bytearray()

    def text_cur_rva() -> int:
        return text_rva + len(text)

    def pad16() -> None:
        rem = len(text) % 16
        if rem:
            text.extend(b"\x90" * (16 - rem))

    def emit_call(target_rva: int) -> None:
        next_rva = text_cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    text.extend(b"\x90" * 16)

    # 1. mini_memcpy(dst, src, len) cdecl
    memcpy_rva = text_cur_rva()
    text.extend(
        b"\x57\x56"  # push edi; push esi
        b"\x8b\x7c\x24\x0c"  # mov edi, [esp+12] (dst)
        b"\x8b\x74\x24\x10"  # mov esi, [esp+16] (src)
        b"\x8b\x4c\x24\x14"  # mov ecx, [esp+20] (len)
        b"\xf3\xa4"  # rep movsb
        b"\x5e\x5f\xc3"  # pop esi; pop edi; ret
    )
    pad16()

    # 2. EvalCmdArgs dummy (returns al=0 = ok)
    eval_rva = text_cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad16()

    # 3. glyphRasterFn referencing g_SjisTable right before `call [TextOutA]` (exact YU-RIS pattern!)
    glyph_raster_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec\x33\xc9")
    text.extend(b"\x0f\xb6\x89" + struct.pack("<I", sjis_tbl_va))  # movzx ecx, byte ptr [ecx+g_SjisTable]
    text.extend(b"\x31\xc0\x85\xc0\x74\x10")  # skip actual TextOutA call unless needed (16 bytes)
    text.extend(b"\x6a\x02\x68" + struct.pack("<I", word_char_buf_va))  # 7 bytes
    text.extend(b"\x6a\x00\x6a\x00\x6a\x00")  # 6 -> wait: 7+6+6=19 bytes -> patch jz!
    # Fix jz offset cleanly:
    text[-14] = 19
    text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["TextOutA"]))  # 6 bytes
    text.extend(b"\x5d\xc3")
    pad16()

    # 4. YU-RIS WORD opcode handler (exact structural match to v0.490 0x52928 & v0.500 0x58708!)
    word_fn_rva = text_cur_rva()
    text.extend(b"\x56\x53\x83\xec\x0c")  # push esi; push ebx; sub esp, 0x0c
    text.extend(b"\xb8" + struct.pack("<I", opcode))  # mov eax, opcode
    emit_call(eval_rva)  # call EvalCmdArgs
    text.extend(b"\x8b\x1d" + struct.pack("<I", cur_src_len_va))  # mov ebx, [g_CurSrcLen]
    text.extend(b"\x8b\x15" + struct.pack("<I", word_struct_ptr_va))  # mov edx, [g_WordBufPtr]
    text.extend(b"\x8b\x42" + bytes([len_off]))  # mov eax, [edx + len_off]
    text.extend(b"\x8d\x4c\x18\xff")  # lea ecx, [eax+ebx-1]
    text.extend(b"\x81\xf9\xfe\x1f\x00\x00")  # cmp ecx, 0x1ffe
    text.extend(b"\x7d\x34")  # jge done (skip to epilogue)
    text.extend(b"\x8b\x35" + struct.pack("<I", cur_src_ptr_va))  # mov esi, [g_CurSrcPtr]
    text.extend(b"\x8b\x52" + bytes([buf_off]))  # mov edx, [edx + buf_off]
    text.extend(b"\x03\xd0")  # add edx, eax
    text.extend(b"\x53\x56\x52")  # push ebx; push esi; push edx
    text.extend(b"\xff\x15" + struct.pack("<I", memcpy_ptr_va))  # call [g_MemcpyPtr]
    text.extend(b"\x83\xc4\x0c")  # add esp, 0x0c
    text.extend(b"\xa1" + struct.pack("<I", word_struct_ptr_va))  # mov eax, [g_WordBufPtr]
    text.extend(b"\x8b\x50" + bytes([len_off]))  # mov edx, [eax + len_off]
    text.extend(b"\x03\xd3")  # add edx, ebx
    text.extend(b"\x89\x50" + bytes([len_off]))  # mov [eax + len_off], edx
    text.extend(b"\x8b\x48" + bytes([buf_off]))  # mov ecx, [eax + buf_off]
    text.extend(b"\xc6\x04\x0a\x00")  # mov byte ptr [edx+ecx], 0
    # Reference g_SjisTable right after copy (exact YU-RIS char-width loop marker!)
    text.extend(b"\x33\xc9\x0f\xb6\x89" + struct.pack("<I", sjis_tbl_va))
    # Epilogue (fix jge offset dynamically!)
    epilogue_pos = len(text)
    jge_idx = text.rfind(b"\x7d\x34")
    text[jge_idx + 1] = epilogue_pos - (jge_idx + 2)
    text.extend(b"\x33\xc0\x83\xc4\x0c\x5b\x5e\xc3")
    pad16()

    # 5. Entry point (_start)
    entry_rva = text_cur_rva()
    # Initialize globals: g_WordBufPtr = word_struct_va, g_MemcpyPtr = image_base + memcpy_rva, struct[buf_off] = word_char_buf_va
    text.extend(b"\xc7\x05" + struct.pack("<II", word_struct_ptr_va, word_struct_va))
    text.extend(b"\xc7\x05" + struct.pack("<II", memcpy_ptr_va, image_base + memcpy_rva))
    text.extend(b"\xc7\x05" + struct.pack("<II", word_struct_va + buf_off, word_char_buf_va))
    text.extend(b"\xc7\x05" + struct.pack("<II", word_struct_va + len_off, 0))

    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc3")
    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]) + b"\x89\xc6")

    # Write READY\n and wait for GO\r\n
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
        if kind == "word":
            src_va, src_len = line_specs[idx]
            # Reset word_struct[len_off] = 0 (new dialogue turn), set cur_src_ptr/len, call WORD handler!
            text.extend(b"\xc7\x05" + struct.pack("<II", word_struct_va + len_off, 0))
            text.extend(b"\xc7\x05" + struct.pack("<II", cur_src_ptr_va, src_va))
            text.extend(b"\xc7\x05" + struct.pack("<II", cur_src_len_va, src_len))
            emit_call(word_fn_rva)
        elif kind == "sleep":
            text.extend(
                b"\x68" + struct.pack("<I", int(val))
                + b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"])
            )

    # Write DONE\n and wait for EXIT\r\n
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

    # Emit PE32 image
    text_vsize = len(text)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text).ljust(text_raw_size, b"\x00")
    assert text_vsize <= 0x1000

    rdata_vsize = len(rdata)
    rdata_raw_size = _align_up(rdata_vsize, 0x200)
    rdata_raw = bytes(rdata).ljust(rdata_raw_size, b"\x00")
    assert rdata_vsize <= 0x1000

    data_vsize = 0x1000
    data_raw_size = 0x200
    data_raw = b"\x00" * data_raw_size

    size_of_headers = 0x200
    text_file_ptr = size_of_headers
    rdata_file_ptr = text_file_ptr + text_raw_size
    data_file_ptr = rdata_file_ptr + rdata_raw_size
    size_of_image = 0x4000

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

    file_hdr = struct.pack("<HHIIIHH", 0x014C, 3, 0, 0, 0, 0xE0, 0x0102)
    opt_fixed = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x010B, 14, 0, text_raw_size, rdata_raw_size + data_raw_size, 0,
        entry_rva, 0x1000, 0x2000, image_base, 0x1000, 0x200,
        6, 0, 0, 0, 6, 0, 0, size_of_image, size_of_headers, 0,
        3, 0x0100, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16,
    )
    dirs = [(0, 0)] * 16
    dirs[1] = (import_dir_rva, 60)
    opt_dirs = b"".join(struct.pack("<II", rva, sz) for rva, sz in dirs)

    sec_text = struct.pack("<8sIIIIIIHHI", b".text\x00\x00\x00", text_vsize, 0x1000, text_raw_size, text_file_ptr, 0, 0, 0, 0, 0x60000020)
    sec_rdata = struct.pack("<8sIIIIIIHHI", b".rdata\x00\x00", rdata_vsize, 0x2000, rdata_raw_size, rdata_file_ptr, 0, 0, 0, 0, 0x40000040)
    sec_data = struct.pack("<8sIIIIIIHHI", b".data\x00\x00\x00", data_vsize, 0x3000, data_raw_size, data_file_ptr, 0, 0, 0, 0, 0xC0000040)

    headers = bytes(dos) + b"PE\x00\x00" + file_hdr + opt_fixed + opt_dirs + sec_text + sec_rdata + sec_data
    assert len(headers) <= size_of_headers
    exe_path.write_bytes(headers.ljust(size_of_headers, b"\x00") + text_raw + rdata_raw + data_raw)
    return exe_path


@pytest.mark.parametrize(
    ("layout_name", "buf_off", "len_off", "opcode"),
    [
        ("v490", 0x38, 0x60, 0x5F),
        ("v500", 0x18, 0x20, 0x6C),
    ],
)
def test_yuris_js_live_pe32_word_discovery_speaker_ruby_and_dedup(
    tmp_path: Path,
    layout_name: str,
    buf_off: int,
    len_off: int,
    opcode: int,
) -> None:
    scenario: list[tuple[str, Any]] = [
        ("word", "？？？／あいら「お、こいつ目が覚めるっぽい」"),
        ("sleep", 60),
        ("word", "照「もう一人……？」"),
        ("sleep", 60),
        # Exact redraw within 1100ms -> deduplicated
        ("word", "照「もう一人……？」"),
        ("sleep", 60),
        # Narration with bouten/ruby -> speaker resets to "" and bouten stripped
        ("word", "ん？\u3000≪俺／・≫≪は／・≫≪と／・≫≪も／・≫≪か／・≫≪く／・≫……？"),
        ("sleep", 60),
    ]
    exe = _build_pe32_yuris_test_exe(
        tmp_path / f"yuris_{layout_name}.exe",
        buf_off=buf_off,
        len_off=len_off,
        opcode=opcode,
        scenario=scenario,
    )

    proc = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    session = None
    script = None
    events: list[dict[str, Any]] = []
    errors: list[str] = []
    lock = threading.Lock()
    try:
        assert proc.stdout is not None and proc.stdin is not None
        assert proc.stdout.readline().strip() == b"READY"

        session = frida.attach(proc.pid)
        source = "\n;\n".join(p.read_text(encoding="utf-8") for p in (RUNTIME_JS, YURIS_JS, WIN32_GDI_JS))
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
        assert _wait_for_count(events, lock, 3, timeout=4.0), f"events={events}, errors={errors}"
        time.sleep(0.18)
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

    cleaned = [c for c in (clean_hook_event(ev, engine_id="yuris") for ev in events) if c is not None]
    yuris_events = [c for c in cleaned if c.stream == "yuris:text"]
    gdi_events = [c for c in cleaned if c.stream.startswith("gdi:")]

    assert gdi_events == []
    assert len(yuris_events) == 3, f"Unexpected events: {yuris_events}"

    assert yuris_events[0].speaker == "？？？"
    assert yuris_events[0].text == "「お、こいつ目が覚めるっぽい」"
    assert yuris_events[0].auto_select is True
    assert yuris_events[0].priority == 100

    assert yuris_events[1].speaker == "照"
    assert yuris_events[1].text == "「もう一人……？」"

    assert yuris_events[2].speaker == ""
    assert yuris_events[2].text == "ん？\u3000俺はともかく……？"


_LOCAL_ENGINE_ROOT = ROOT_DIR / "tests" / "engine"
_LOCAL_DEADDAYS = next(_LOCAL_ENGINE_ROOT.glob("DEADDAYS*/deaddays_trial.exe"), None) if _LOCAL_ENGINE_ROOT.is_dir() else None
_LOCAL_FRATERNITE = next(_LOCAL_ENGINE_ROOT.glob("*Vol2/fraternite_trial2.exe"), None) if _LOCAL_ENGINE_ROOT.is_dir() else None


@pytest.mark.skipif(_LOCAL_DEADDAYS is None, reason="Local YU-RIS v0.500 (DEAD DAYS) sample absent")
def test_local_yuris_v500_sample_detection() -> None:
    assert _LOCAL_DEADDAYS is not None
    assert detect_engine(_LOCAL_DEADDAYS).engine_id == "yuris"


@pytest.mark.skipif(_LOCAL_FRATERNITE is None, reason="Local YU-RIS v0.490 (Fraternite) sample absent")
def test_local_yuris_v490_sample_detection() -> None:
    assert _LOCAL_FRATERNITE is not None
    assert detect_engine(_LOCAL_FRATERNITE).engine_id == "yuris"
