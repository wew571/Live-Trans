"""Tests for Majiro (V1/V2/V3) detection, tag/speaker cleaning, and Frida 17 hooks."""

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
MAJIRO_JS = SCRIPTS_DIR / "majiro.js"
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


def test_detects_majiro_variants_and_avoids_arc_collisions(tmp_path: Path) -> None:
    expected = EngineProfile(
        "majiro",
        "Majiro",
        ("majiro.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. MajiroArcV1.000 / V2.000 / V3.000 archives
    for ver in (b"MajiroArcV1.000\x00", b"MajiroArcV2.000\x00", b"MajiroArcV3.000\x00"):
        d = tmp_path / f"majiro_{ver.decode().strip(chr(0))}"
        d.mkdir()
        exe = d / "game.exe"
        exe.write_bytes(b"stub")
        (d / "scenario.arc").write_bytes(ver + b"\x01\x00\x00\x00" + b"\x00" * 32)
        assert detect_engine(exe) == expected

    # 2. majiro.cfg marker file
    d_cfg = tmp_path / "majiro_cfg"
    d_cfg.mkdir()
    exe_cfg = d_cfg / "vn.exe"
    exe_cfg.write_bytes(b"stub")
    (d_cfg / "majiro.cfg").write_bytes(b"[MAJIRO]\r\n")
    assert detect_engine(exe_cfg) == expected

    # 3. Unpacked .mjo files with MajiroObjX / MajiroObjV magic
    for magic in (b"MajiroObjX1.000\x00", b"MajiroObjV1.000\x00"):
        d_mjo = tmp_path / f"majiro_{magic[:10].decode()}"
        (d_mjo / "data").mkdir(parents=True)
        exe_mjo = d_mjo / "game.exe"
        exe_mjo.write_bytes(b"stub")
        (d_mjo / "data" / "start.mjo").write_bytes(magic + b"\x00" * 32)
        assert detect_engine(exe_mjo) == expected

    # 4. PE marker fallback
    for idx, marker in enumerate(
        (b"MajiroArcV3.000", b"MajiroObjX1.000", b"MAJIRO_RUNTIME", b"MAJIRO_SYSTEM")
    ):
        d_pe = tmp_path / f"majiro_pe_{idx}"
        d_pe.mkdir()
        exe_pe = d_pe / "game.exe"
        exe_pe.write_bytes(b"MZ" + b"\x00" * 64 + marker)
        assert detect_engine(exe_pe) == expected

    # 5. Anti-collision: BGI BURIKO ARC20 must stay bgi; unrelated .arc/.mjo must NOT match majiro
    d_bgi = tmp_path / "bgi_arc"
    d_bgi.mkdir()
    exe_bgi = d_bgi / "game.exe"
    exe_bgi.write_bytes(b"stub")
    (d_bgi / "sysgrp.arc").write_bytes(b"BURIKO ARC20" + b"\x00" * 32)
    assert detect_engine(exe_bgi).engine_id == "bgi"

    d_neg = tmp_path / "not_majiro"
    d_neg.mkdir()
    exe_neg = d_neg / "other.exe"
    exe_neg.write_bytes(b"stub")
    (d_neg / "scenario.arc").write_bytes(b"UNKNOWN_ARCHIVE_FORMAT")
    (d_neg / "other.mjo").write_bytes(b"NOT_A_MAJIRO_OBJ")
    assert detect_engine(exe_neg).engine_id != "majiro"


def test_majiro_tags_and_speaker_splitting() -> None:
    # Escape / hex control cleanup while preserving plain text
    assert (
        strip_engine_tags(
            "一行目\\n二行目\\w\\k\\p c0xFFFFFFFF0x00000000t0x00000064 100%",
            "majiro",
        )
        == "一行目\n二行目  100%"
    )

    # bg_taiken V2 spoiler-protected speaker `【Display】※Internal` -> strips `※Internal`!
    ev1 = clean_hook_event(
        {
            "stream": "majiro:text",
            "hook": "Majiro",
            "rawHex": "【女生徒（女）】※麗華「くっ……離せ、このバカ者が！」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="majiro",
    )
    assert ev1 is not None
    assert ev1.speaker == "女生徒（女）"
    assert ev1.text == "「くっ……離せ、このバカ者が！」"
    assert ev1.auto_select is True
    assert ev1.priority == 100

    # NoR V3 multi-line bracketed speaker
    ev2 = clean_hook_event(
        {
            "stream": "majiro:text",
            "hook": "Majiro",
            "rawHex": "【僕（主人公）】「横を通ったときは気づかなかったけど、\n\u3000じつは迷路園になってたんだね」".encode(
                "cp932"
            ).hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="majiro",
    )
    assert ev2 is not None
    assert ev2.speaker == "僕（主人公）"
    assert ev2.text == "「横を通ったときは気づかなかったけど、\n\u3000じつは迷路園になってたんだね」"

    # katahane V1 inline speaker (real captured live line!)
    ev3 = clean_hook_event(
        {
            "stream": "majiro:text",
            "hook": "Majiro",
            "rawHex": "アンジ「『――わたくしには、天使の加護がある』」".encode("cp932").hex(),
            "encoding": "cp932",
            "auto_select": True,
            "priority": 100,
        },
        engine_id="majiro",
    )
    assert ev3 is not None
    assert ev3.speaker == "アンジ"
    assert ev3.text == "「『――わたくしには、天使の加護がある』」"

    # Narration & mid-sentence quotes must NOT falsely extract a speaker
    for narration in (
        "私は浮かれすぎて、セロに大切なことを聞くのを忘れていた。",
        "彼は「おはよう」と言った。",
        "彼は言った。「おはよう」",
        "あれ？「うん」",
    ):
        ev_n = clean_hook_event(
            {
                "stream": "majiro:text",
                "hook": "Majiro",
                "rawHex": narration.encode("cp932").hex(),
                "encoding": "cp932",
                "auto_select": True,
                "priority": 100,
            },
            engine_id="majiro",
        )
        assert ev_n is not None
        assert ev_n.speaker == "", f"False speaker on narration {narration!r}: {ev_n.speaker!r}"
        assert ev_n.text == narration


def _build_pe32_majiro_test_exe(
    exe_path: Path,
    *,
    abi_style: str,
    scenario: list[tuple[str, Any]],
) -> Path:
    """Build a native x86 PE32 exe mirroring Majiro V1/V2/V3 MJO VM dispatch.

    - `"v1_eax"`: `op_841` loads `g_PendingTextPtr` via `a1 <va>` (`mov eax, [gPending]`),
      mirroring `katahane` (2006 V1.000).
    - `"v23_esi"`: `op_841` opens stack frame then loads `g_PendingTextPtr` via `8b 35 <va>`
      (`mov esi, [gPending]`), mirroring `bg_taiken` (2008 V2.000) & `NoR` (2013 V3.000).
    """
    assert abi_style in ("v1_eax", "v23_esi")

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
    # Unique Majiro op_842 anchor string `"t0x%08x"` (NUL-bounded in .rdata)
    t_anchor_rva = rdata_add(b"t0x%08x\x00", 4)
    t_anchor_va = image_base + t_anchor_rva

    gdi_noise_raw = "GDIノイズ".encode("cp932")
    gdi_noise_va = image_base + rdata_add(gdi_noise_raw + b"\x00", 4)

    # Encode scenario chunks and MJO ctrl bytecode packets ([u16 2][byte ch][byte 0]) in .rdata
    encoded_ops: list[tuple[str, int, int]] = []
    for kind, val in scenario:
        if kind == "proc":
            # val = (text_str, repeat_frames)
            txt, repeats = val
            str_va = image_base + rdata_add(str(txt).encode("cp932") + b"\x00", 4)
            encoded_ops.append(("proc", str_va, int(repeats)))
        elif kind == "ctrl":
            ch = str(val).encode("ascii")[0]
            pkt_va = image_base + rdata_add(struct.pack("<HBB", 2, ch, 0), 4)
            encoded_ops.append(("ctrl", pkt_va, 0))
        elif kind == "gdi":
            encoded_ops.append(("gdi", 0, 0))
        elif kind == "sleep":
            encoded_ops.append(("sleep", int(val), 0))

    # .data layout (0x403000..0x403400):
    #   +0x00: written dword
    #   +0x10: read_buf
    #   +0x40: g_PendingTextPtr (points to current CP932 NUL-terminated string)
    #   +0x44: g_VmCtx (points to g_VmCtxObj at +0x80)
    #   +0x80: g_VmCtxObj ([0] = ip pointer to current MJO ctrl packet)
    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10
    g_pending_va = image_base + data_rva + 0x40
    g_vmctx_va = image_base + data_rva + 0x44
    vmctx_obj_va = image_base + data_rva + 0x80

    text = bytearray()

    def text_cur_rva() -> int:
        return text_rva + len(text)

    def pad_cc16() -> None:
        rem = len(text) % 16
        if rem:
            text.extend(b"\xcc" * (16 - rem))

    def emit_call(target_rva: int) -> None:
        next_rva = text_cur_rva() + 5
        text.extend(b"\xe8" + struct.pack("<i", target_rva - next_rva))

    text.extend(b"\xcc" * 16)

    # 1. op_841(mode): mirrors katahane V1 (`a1 <g_pending>`) or bg_taiken/NoR V2/V3 (`sub esp; mov esi, [g_pending]`)
    op841_rva = text_cur_rva()
    if abi_style == "v1_eax":
        text.extend(b"\xa1" + struct.pack("<I", g_pending_va))  # mov eax, [g_PendingTextPtr]
        text.extend(b"\x83\xec\x10\x53\x55\x85\xc0\x74\x02\x90\x90\x5d\x5b\x83\xc4\x10\xc3")
    else:
        text.extend(b"\x81\xec\x50\x01\x00\x00\x53\x55\x56")
        text.extend(b"\x8b\x35" + struct.pack("<I", g_pending_va))  # mov esi, [g_PendingTextPtr]
        text.extend(b"\x57\x85\xf6\x74\x02\x90\x90\x5f\x5e\x5d\x5b\x81\xc4\x50\x01\x00\x00\xc3")
    pad_cc16()

    # 2. op_842(): mirrors Majiro ctrl handler loading `[g_VmCtx]` and referencing `"t0x%08x"`!
    dummy_helper_rva = text_cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()

    op842_rva = text_cur_rva()
    text.extend(b"\x81\xec\x84\x00\x00\x00\x53\x55\x56\x57")
    emit_call(dummy_helper_rva)
    text.extend(b"\x8b\xd8")
    emit_call(dummy_helper_rva)
    text.extend(b"\x8b\x15" + struct.pack("<I", g_vmctx_va))  # mov edx, [g_VmCtx]
    # Unexecuted branch referencing `"t0x%08x"` (matches Majiro's `case 't': sprintf(..., "t0x%08x")`)
    text.extend(b"\x31\xc0\x85\xc0\x74\x06\x68" + struct.pack("<I", t_anchor_va) + b"\x58")
    text.extend(b"\x5f\x5e\x5d\x5b\x81\xc4\x84\x00\x00\x00\xc3")
    pad_cc16()

    # 3. VM opcode switch helper: dispatches `mode==0` -> `push 2; call op_841; add esp, 4`, `mode==1` -> `call op_842`
    # Exact Majiro switch layout: `6a 02 e8 <op_841> 83 c4 04 eb 05 e8 <op_842>`!
    vm_dispatch_rva = text_cur_rva()
    text.extend(b"\x85\xc0\x75\x0c")  # test eax, eax; jnz call_op842 (+12 bytes: 2+5+3+2=12)
    text.extend(b"\x6a\x02")  # push 2
    emit_call(op841_rva)  # call op_841
    text.extend(b"\x83\xc4\x04")  # add esp, 4
    text.extend(b"\xeb\x05")  # jmp done (+5 bytes)
    emit_call(op842_rva)  # call op_842
    text.extend(b"\xc3")
    pad_cc16()

    # 4. Entrypoint: initialize g_VmCtx -> vmctx_obj, signal READY\n, wait 1 byte, run scenario, signal DONE\n
    entry_rva = text_cur_rva()
    text.extend(b"\x55\x8b\xec")
    # mov dword ptr [g_VmCtx], vmctx_obj_va
    text.extend(b"\xc7\x05" + struct.pack("<II", g_vmctx_va, vmctx_obj_va))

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

    for kind, a1, a2 in encoded_ops:
        if kind == "proc":
            # mov dword ptr [g_PendingTextPtr], str_va; call vm_dispatch(eax=0) `repeats` times
            text.extend(b"\xc7\x05" + struct.pack("<II", g_pending_va, a1))
            for _ in range(a2):
                text.extend(b"\x33\xc0")
                emit_call(vm_dispatch_rva)
        elif kind == "ctrl":
            # mov dword ptr [vmctx_obj_va], pkt_va; call vm_dispatch(eax=1)
            text.extend(b"\xc7\x05" + struct.pack("<II", vmctx_obj_va, a1))
            text.extend(b"\xb8\x01\x00\x00\x00")
            emit_call(vm_dispatch_rva)
        elif kind == "gdi":
            # TextOutA(NULL, 0, 0, gdi_noise_va, len)
            text.extend(
                b"\x6a"
                + bytes([len(gdi_noise_raw)])
                + b"\x68"
                + struct.pack("<I", gdi_noise_va)
                + b"\x6a\x00\x6a\x00\x6a\x00"
                + b"\xff\x15"
                + struct.pack("<I", iat_vas["TextOutA"])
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


@pytest.mark.parametrize("abi_style", ["v1_eax", "v23_esi"])
def test_majiro_frida17_mjo_multiline_ruby_speaker_and_idle_flush(
    tmp_path: Path,
    abi_style: str,
) -> None:
    """Native x86 Frida 17 test covering both V1 (`eax`) and V2/V3 (`esi`) Majiro VM layouts."""
    scenario: list[tuple[str, Any]] = [
        # 1. Multi-line bg_taiken/NoR dialogue with repeated per-frame op_841 ticks + spoiler speaker + GDI noise
        ("proc", ("【女生徒（女）】※麗華「この間も、深夜に", 4)),
        ("gdi", None),
        ("ctrl", "n"),
        ("proc", ("安らかに眠る俺を強引に起こしてさ」", 3)),
        ("ctrl", "p"),
        ("ctrl", "w"),
        ("sleep", 55),
        # 2. katahane V1 ruby/bouten sequence: op_842('r') drops ruby chunk 'ぜーったい' cleanly!
        ("proc", ("ワカバ「（――怒った！\u3000絶対、", 2)),
        ("ctrl", "o"),
        ("ctrl", "f"),
        ("proc", ("ぜーったい", 1)),
        ("ctrl", "r"),
        ("ctrl", "s"),
        ("ctrl", "f"),
        ("proc", ("絶対ライトなんかに声かけない」", 2)),
        ("ctrl", "p"),
        ("ctrl", "w"),
        ("sleep", 55),
        # Exact redraw duplicate within 1100 ms must be suppressed
        ("proc", ("ワカバ「（――怒った！\u3000絶対、", 1)),
        ("proc", ("絶対ライトなんかに声かけない」", 1)),
        ("ctrl", "p"),
        ("sleep", 55),
        # 3. NoR V3 narration with dynamic op_842('d') ruby base text resetting speaker to ""
        ("proc", ("\u3000通称", 1)),
        ("ctrl", "d"),
        ("proc", ("｢舞踏館｣", 1)),
        ("proc", ("と呼ばれる館のバルコニー", 1)),
        ("ctrl", "p"),
        ("sleep", 55),
        # 4. Idle-timer fallback flush when op_841 fires without op_842('p')
        ("proc", ("アンジ「『――わたくしには、天使の加護がある』」", 2)),
        ("sleep", 460),
    ]

    exe = _build_pe32_majiro_test_exe(
        tmp_path / f"majiro_{abi_style}.exe",
        abi_style=abi_style,
        scenario=scenario,
    )

    proc = subprocess.Popen(
        [str(exe)],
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
                MAJIRO_JS.read_text(encoding="utf-8"),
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
        assert _wait_for_count(raw_events, lock, 4, timeout=4.0), (
            f"Expected >= 4 events, got {len(raw_events)}; errors={errors}"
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

    cleaned = [ev for raw in raw_events if (ev := clean_hook_event(raw, engine_id="majiro")) is not None]
    assert all(ev.stream == "majiro:text" for ev in cleaned), f"Unexpected GDI/extra stream: {cleaned}"
    assert [(ev.speaker, ev.text) for ev in cleaned] == [
        ("女生徒（女）", "「この間も、深夜に\n安らかに眠る俺を強引に起こしてさ」"),
        ("ワカバ", "「（――怒った！\u3000絶対、絶対ライトなんかに声かけない」"),
        ("", "通称｢舞踏館｣と呼ばれる館のバルコニー"),
        ("アンジ", "「『――わたくしには、天使の加護がある』」"),
    ]
    assert all(ev.auto_select and ev.priority == 100 for ev in cleaned)


_LOCAL_MAJIRO_DIRS = (
    ROOT_DIR / "tests" / "engine" / "katahane_trial061222",
    ROOT_DIR / "tests" / "engine" / "bg_taiken",
    ROOT_DIR / "tests" / "engine" / "NoR_trial",
)


@pytest.mark.skipif(
    not any(d.is_dir() for d in _LOCAL_MAJIRO_DIRS),
    reason="Local Majiro trial samples not present",
)
def test_real_local_majiro_samples_detected_if_present() -> None:
    checked = 0
    for sample_dir in _LOCAL_MAJIRO_DIRS:
        if not sample_dir.is_dir():
            continue
        exes = [
            p
            for p in sample_dir.glob("*.exe")
            if p.stat().st_size < 20 * 1024 * 1024 and "uninst" not in p.name.lower()
        ]
        for exe in exes:
            prof = detect_engine(exe)
            assert prof.engine_id == "majiro", f"{exe} -> {prof}"
            assert prof.scripts == ("majiro.js", "win32_gdi.js", "auto_discover.js")
            checked += 1
    assert checked >= 1
