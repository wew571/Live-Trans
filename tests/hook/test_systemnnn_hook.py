"""Tests for SystemNNN (nyanlib / tinyan, 2010-2024) detection, tag/ruby/speaker cleaning, and Frida 17 x86 hook."""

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
SYSTEMNNN_JS = SCRIPTS_DIR / "systemnnn.js"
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


def test_detects_systemnnn_variants_and_avoids_false_positives(tmp_path: Path) -> None:
    expected = EngineProfile(
        "systemnnn",
        "SystemNNN",
        ("systemnnn.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Classic nnndir/ + spt/ + dwq/
    d1 = tmp_path / "snnn_classic"
    (d1 / "nnndir").mkdir(parents=True)
    (d1 / "spt").mkdir()
    (d1 / "dwq").mkdir()
    exe1 = d1 / "game.exe"
    exe1.write_bytes(b"stub")
    assert detect_engine(exe1) == expected

    # 2. Modern spt/ + dwq/ + init2/ (no nnndir/)
    d2 = tmp_path / "snnn_modern"
    (d2 / "spt").mkdir(parents=True)
    (d2 / "dwq").mkdir()
    (d2 / "init2").mkdir()
    exe2 = d2 / "DeadendAegis.exe"
    exe2.write_bytes(b"stub")
    assert detect_engine(exe2) == expected

    # 3. cdvaw/*.vpk with IF PACKTYPE== magic
    d3 = tmp_path / "snnn_vpk"
    (d3 / "cdvaw").mkdir(parents=True)
    (d3 / "cdvaw" / "aa.vpk").write_bytes(b"IF PACKTYPE==2  " + b"\x00" * 32)
    exe3 = d3 / "game.exe"
    exe3.write_bytes(b"stub")
    assert detect_engine(exe3) == expected

    # 4. init2/printmessage.fxf + backlog.fxf
    d4 = tmp_path / "snnn_init2"
    (d4 / "init2").mkdir(parents=True)
    (d4 / "init2" / "printmessage.fxf").write_bytes(b"\x92\x90\x9b\x9a")
    (d4 / "init2" / "backlog.fxf").write_bytes(b"\x92\x90\x9b\x9a")
    exe4 = d4 / "game.exe"
    exe4.write_bytes(b"stub")
    assert detect_engine(exe4) == expected

    # 5. PE RTTI & nyanlib fallback
    for idx, marker in enumerate(
        (
            b".?AVCCommonPrintMessage@@\x00.?AVCCommonBackLog@@\x00",
            b"nyanlib\x00CGameCallBack\x00",
            b"nyanlib\x00tinyan\x00",
        )
    ):
        dp = tmp_path / f"snnn_pe_{idx}"
        dp.mkdir()
        exep = dp / "game.exe"
        exep.write_bytes(b"MZ" + b"\x00" * 64 + marker)
        assert detect_engine(exep) == expected

    # 6. Anti-collision: bogus vpk magic, lone spt/, or unrelated init2/ must NOT match systemnnn
    d_neg_vpk = tmp_path / "other_vpk"
    (d_neg_vpk / "cdvaw").mkdir(parents=True)
    (d_neg_vpk / "cdvaw" / "aa.vpk").write_bytes(b"NOT_VPK_HEADER_0000")
    exe_neg_vpk = d_neg_vpk / "other.exe"
    exe_neg_vpk.write_bytes(b"stub")
    assert detect_engine(exe_neg_vpk).engine_id != "systemnnn"

    d_neg_spt = tmp_path / "other_spt"
    (d_neg_spt / "spt").mkdir(parents=True)
    (d_neg_spt / "init2").mkdir()
    exe_neg_spt = d_neg_spt / "other.exe"
    exe_neg_spt.write_bytes(b"stub")
    assert detect_engine(exe_neg_spt).engine_id != "systemnnn"


def test_systemnnn_tags_ruby_and_speaker_normalization() -> None:
    # 1. SystemNNN ruby #［<count><reading>］ keeps preceding base kanji cleanly
    assert (
        strip_engine_tags("飯塚#［２いいづか］みのりは心細く感じていた。", "systemnnn")
        == "飯塚みのりは心細く感じていた。"
    )

    # 2. Named/numeric color & style tags, #改 newline, escaped ##, and preservation of ASCII #1 / #hashtag
    assert (
        strip_engine_tags(
            "#橙警告#０：#赤炎#白#改#大全力#元で戦え！ ##1 #100 #C++",
            "systemnnn",
        )
        == "警告：炎\n全力で戦え！ #1 #100 #C++"
    )

    # 3. Speaker normalization
    for raw_sp, expected_sp in (
        ("英雄", "英雄"),
        ("？？", "？？"),
        ("？？？", "？？？"),
        ("#橙王子#白", "王子"),
        ("【魔女】", "魔女"),
        ("飯塚#［２いいづか］", "飯塚"),
    ):
        ev = clean_hook_event(
            {
                "stream": "systemnnn:text",
                "hook": "SystemNNN",
                "speaker": raw_sp,
                "text": "「そうだ。この物語には王子が必要だからね。」",
                "encoding": "cp932",
                "autoSelect": True,
                "priority": 100,
            },
            engine_id="systemnnn",
        )
        assert ev is not None
        assert ev.speaker == expected_sp
        assert ev.text == "「そうだ。この物語には王子が必要だからね。」"


def _build_mock_systemnnn_pe32(exe_path: Path, scenario: list[tuple[str, Any]]) -> None:
    """Build a runnable PE32 (x86 WoW64) executable mirroring SystemNNN (2010/2021/2024):
    - Real MSVC x86 RTTI vtables for CCommonBackLog, CCommonPrintMessage, CCommonSelectMessage, CGameCallBack.
    - CCommonBackLog::AddMessage called 2x inside CCommonBackLog (internal banner/separator -> filtered!)
      and 1x from CGameCallBack::AddBackLogMessage (real dialogue -> emitted!).
    - Also invokes GDI32!TextOutA to verify 0 GDI noise.
    """
    image_base = 0x00400000
    text_rva = 0x1000
    rdata_rva = 0x5000  # .text spans 0x1000..0x4FFF (0x4000 bytes)
    data_rva = 0x6000

    rdata = bytearray()

    def rdata_add(blob: bytes, align: int = 4) -> int:
        rem = len(rdata) % align
        if rem:
            rdata.extend(b"\x00" * (align - rem))
        off = len(rdata)
        rdata.extend(blob)
        return rdata_rva + off

    k32_funcs = ["GetStdHandle", "WriteFile", "ReadFile", "Sleep", "ExitProcess"]
    gdi_funcs = ["TextOutA"]

    iat_vas: dict[str, int] = {}
    import_dir_rva = rdata_add(b"\x00" * 60, 4)
    k32_name_rva = rdata_add(b"kernel32.dll\x00", 2)
    gdi_name_rva = rdata_add(b"gdi32.dll\x00", 2)

    k32_hn = [rdata_add(b"\x00\x00" + fn.encode("ascii") + b"\x00", 2) for fn in k32_funcs]
    gdi_hn = [rdata_add(b"\x00\x00" + fn.encode("ascii") + b"\x00", 2) for fn in gdi_funcs]

    k32_ilt = rdata_add(b"".join(struct.pack("<I", r) for r in k32_hn) + b"\x00\x00\x00\x00", 4)
    gdi_ilt = rdata_add(b"".join(struct.pack("<I", r) for r in gdi_hn) + b"\x00\x00\x00\x00", 4)
    k32_iat = rdata_add(b"".join(struct.pack("<I", r) for r in k32_hn) + b"\x00\x00\x00\x00", 4)
    gdi_iat = rdata_add(b"".join(struct.pack("<I", r) for r in gdi_hn) + b"\x00\x00\x00\x00", 4)

    for i, fn in enumerate(k32_funcs):
        iat_vas[fn] = image_base + k32_iat + i * 4
    for i, fn in enumerate(gdi_funcs):
        iat_vas[fn] = image_base + gdi_iat + i * 4

    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva, k32_ilt, 0, 0, k32_name_rva, k32_iat)
    struct.pack_into("<IIIII", rdata, import_dir_rva - rdata_rva + 20, gdi_ilt, 0, 0, gdi_name_rva, gdi_iat)

    ready_rva = rdata_add(b"READY\n\x00", 4)
    done_str_rva = rdata_add(b"DONE\n\x00", 4)
    gdi_raw = "ノイズ".encode("cp932")
    gdi_va = image_base + rdata_add(gdi_raw + b"\x00", 4)

    def alloc_rtti_vtable(cls_name: bytes, n_slots: int) -> int:
        td_rva = rdata_add(b"\x00" * 8 + cls_name + b"\x00", 4)
        col_rva = rdata_add(struct.pack("<IIIII", 0, 0, 0, image_base + td_rva, 0), 4)
        vt_holder = rdata_add(struct.pack("<I", image_base + col_rva) + b"\x00" * (4 * n_slots) + b"\x00\x00\x00\x00", 4)
        return (vt_holder + 4) - rdata_rva

    bl_vt_off = alloc_rtti_vtable(b".?AVCCommonBackLog@@", 4)
    pm_vt_off = alloc_rtti_vtable(b".?AVCCommonPrintMessage@@", 4)
    sm_vt_off = alloc_rtti_vtable(b".?AVCCommonSelectMessage@@", 4)
    gc_vt_off = alloc_rtti_vtable(b".?AVCGameCallBack@@", 3)

    encoded_ops: list[tuple[str, Any]] = []
    for kind, val in scenario:
        if kind in ("game_msg", "internal_banner", "internal_sep"):
            raw = str(val).encode("cp932")
            s_va = image_base + rdata_add(raw + b"\x00", 4)
            encoded_ops.append((kind, s_va))
        elif kind == "gdi":
            encoded_ops.append(("gdi", None))
        elif kind == "sleep":
            encoded_ops.append(("sleep", int(val)))

    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10
    bl_obj_va = image_base + data_rva + 0x100
    data_sec = bytearray(0x1000)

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

    shared_slot = cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()
    pm_slot = cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()
    sm_slot = cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()

    while len(text) < 0x400:
        text.extend(b"\xcc")

    bl_vslot1 = cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()
    bl_vslot2 = cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()

    add_msg_rva = cur_rva()
    text.extend(b"\x55\x8b\xec\x8b\x45\x08\x33\xc0\x5d\xc2\x04\x00")
    pad_cc16()

    bl_internal_banner = cur_rva()
    text.extend(b"\x55\x8b\xec\xff\x75\x08")
    emit_call(add_msg_rva)
    text.extend(b"\x5d\xc2\x04\x00")
    pad_cc16()

    bl_internal_sep = cur_rva()
    text.extend(b"\x55\x8b\xec\xff\x75\x08")
    emit_call(add_msg_rva)
    text.extend(b"\x5d\xc2\x04\x00")
    pad_cc16()

    # Place CGameCallBack at +0x3500 inside .text (outside blMax = bl_vslot2 + 0x2000 = 0x3410)
    while len(text) < 0x3500:
        text.extend(b"\xcc")

    gc_vslot0 = cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()
    gc_vslot1 = cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()

    gc_add_backlog = cur_rva()
    text.extend(b"\x55\x8b\xec\xb9" + struct.pack("<I", bl_obj_va) + b"\xff\x75\x08")
    emit_call(add_msg_rva)
    text.extend(b"\x5d\xc2\x04\x00")
    pad_cc16()

    struct.pack_into(
        "<IIII",
        rdata,
        bl_vt_off,
        image_base + shared_slot,
        image_base + bl_vslot1,
        image_base + bl_vslot2,
        image_base + shared_slot,
    )
    struct.pack_into(
        "<IIII",
        rdata,
        pm_vt_off,
        image_base + shared_slot,
        image_base + pm_slot,
        image_base + pm_slot,
        image_base + shared_slot,
    )
    struct.pack_into(
        "<IIII",
        rdata,
        sm_vt_off,
        image_base + shared_slot,
        image_base + sm_slot,
        image_base + sm_slot,
        image_base + shared_slot,
    )
    struct.pack_into(
        "<III",
        rdata,
        gc_vt_off,
        image_base + gc_vslot0,
        image_base + gc_vslot1,
        image_base + gc_add_backlog,
    )

    entry_rva = cur_rva()
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x06")
    text.extend(b"\x68" + struct.pack("<I", image_base + ready_rva) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"]))

    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x01")
    text.extend(b"\x68" + struct.pack("<I", read_buf_va) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["ReadFile"]))

    for kind, val in encoded_ops:
        if kind == "game_msg":
            text.extend(b"\x68" + struct.pack("<I", val))
            emit_call(gc_add_backlog)
        elif kind == "internal_banner":
            text.extend(b"\xb9" + struct.pack("<I", bl_obj_va) + b"\x68" + struct.pack("<I", val))
            emit_call(bl_internal_banner)
        elif kind == "internal_sep":
            text.extend(b"\xb9" + struct.pack("<I", bl_obj_va) + b"\x68" + struct.pack("<I", val))
            emit_call(bl_internal_sep)
        elif kind == "gdi":
            text.extend(
                b"\x68" + struct.pack("<I", len(gdi_raw))
                + b"\x68" + struct.pack("<I", gdi_va)
                + b"\x6a\x00\x6a\x00\x6a\x00"
            )
            text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["TextOutA"]))
        elif kind == "sleep":
            text.extend(b"\x68" + struct.pack("<I", val))
            text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"]))

    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x05")
    text.extend(b"\x68" + struct.pack("<I", image_base + done_str_rva) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"]))

    text.extend(b"\x6a\x50\xff\x15" + struct.pack("<I", iat_vas["Sleep"]))
    text.extend(b"\x6a\x00\xff\x15" + struct.pack("<I", iat_vas["ExitProcess"]))

    file_align = 0x200
    sec_align = 0x1000
    headers_size = 0x400

    assert 0x3000 < len(text) <= 0x4000
    assert len(rdata) <= 0x1000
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


def _run_systemnnn_pe32(exe_path: Path, expected_events: int) -> list[dict[str, Any]]:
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
        assert ready_line.strip() == b"READY", f"Mock PE32 did not signal READY: {ready_line!r}"

        session = frida.attach(proc.pid)
        bundle = "\n;\n".join(
            [
                RUNTIME_JS.read_text(encoding="utf-8"),
                SYSTEMNNN_JS.read_text(encoding="utf-8"),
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
        assert done_line.strip() == b"DONE", f"Mock PE32 did not signal DONE: {done_line!r}"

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


def test_systemnnn_frida17_backlog_addmessage_pe32(tmp_path: Path) -> None:
    exe = tmp_path / "mock_systemnnn.exe"
    scenario: list[tuple[str, Any]] = [
        # 0. Internal CCommonBackLog title banner & separator -> MUST BE FILTERED!
        ("internal_banner", "#橙\u3000\u3000屍メイドちゃんと鬼畜なご主人様"),
        ("internal_sep", "#橙――――――――――――――――"),
        ("sleep", 60),
        # 1. Multi-line narration burst with SystemNNN ruby + GDI TextOutA (suppressed!)
        ("game_msg", "何度も待ち合わせをした場所なのに、"),
        ("game_msg", "飯塚#［２いいづか］みのりは心細く感じていた。"),
        ("gdi", None),
        ("sleep", 80),
        # 2. Speaker + 2-line dialogue burst
        ("game_msg", "英雄"),
        ("game_msg", "「なにかあったらこれを握って、ヒーロー助けて！って呼べば、"),
        ("game_msg", "\u3000ぼくがどこからでも駆けつけるから！」"),
        ("sleep", 80),
        # 3. Redraw duplicate of same burst within 1100ms -> suppressed!
        ("game_msg", "英雄"),
        ("game_msg", "「なにかあったらこれを握って、ヒーロー助けて！って呼べば、"),
        ("game_msg", "\u3000ぼくがどこからでも駆けつけるから！」"),
        ("sleep", 80),
        # 4. Narration right after speaker -> speaker resets cleanly to ""
        ("game_msg", "雨が、降っていた。"),
        ("sleep", 80),
        # 5. Bracketed speaker 【魔女】 + unquoted line
        ("game_msg", "【魔女】"),
        ("game_msg", "待ってばかりで自分で何もつかまないやつを助ける必要があるものか！"),
        ("sleep", 80),
    ]
    _build_mock_systemnnn_pe32(exe, scenario)

    raw_events = _run_systemnnn_pe32(exe, expected_events=4)
    cleaned = [
        ev for raw in raw_events if (ev := clean_hook_event(raw, engine_id="systemnnn")) is not None
    ]

    assert all(ev.stream == "systemnnn:text" for ev in cleaned), cleaned
    assert len(cleaned) == 4, cleaned

    assert cleaned[0].auto_select is True
    assert cleaned[0].priority == 100
    assert cleaned[0].speaker == ""
    assert cleaned[0].text == "何度も待ち合わせをした場所なのに、\n飯塚みのりは心細く感じていた。"

    assert cleaned[1].speaker == "英雄"
    assert cleaned[1].text == "「なにかあったらこれを握って、ヒーロー助けて！って呼べば、\n　ぼくがどこからでも駆けつけるから！」"

    assert cleaned[2].speaker == ""
    assert cleaned[2].text == "雨が、降っていた。"

    assert cleaned[3].speaker == "魔女"
    assert cleaned[3].text == "待ってばかりで自分で何もつかまないやつを助ける必要があるものか！"


def test_detects_real_systemnnn_samples_when_present() -> None:
    samples = [
        ROOT_DIR / "tests" / "engine" / "RJ062004_trial" / "Žrƒ_ƒCƒh‚¿‚á‚ñ‚Æ‹S’{‚È‚²Žå_l—l_E‘ÌŒ±”Å.exe",
        ROOT_DIR / "tests" / "engine" / "魔法少女消耗戦線DEADΩAEGIS体験版" / "DeadendAegis_trial.exe",
        ROOT_DIR / "tests" / "engine" / "Minagoroshi_trial" / "鏖殺ノ乙女.体験版" / "MNG_trial.exe",
    ]
    existing = [p for p in samples if p.is_file()]
    if not existing:
        pytest.skip("Real SystemNNN samples not present under tests/engine")

    expected = EngineProfile(
        "systemnnn",
        "SystemNNN",
        ("systemnnn.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    for exe in existing:
        assert detect_engine(exe) == expected, f"{exe} -> {detect_engine(exe)}"
