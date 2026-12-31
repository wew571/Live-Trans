"""Tests for NeXAS (2006/2011/2012) detection, tag/ruby/speaker cleaning, and Frida 17 x86 hooks."""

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
NEXAS_JS = SCRIPTS_DIR / "nexas.js"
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


def _build_minimal_nexas_pac(
    *,
    magic: bytes = b"PAC\x00",
    count: int = 10,
    ctype: int = 3,
    payload_len: int = 64,
    tail_idx_len: int = 16,
) -> bytes:
    return (
        magic
        + struct.pack("<II", count, ctype)
        + (b"\x78\x9c" + b"\x00" * (payload_len - 2))
        + (b"\xaa" * tail_idx_len)
        + struct.pack("<I", tail_idx_len)
    )


def test_detects_nexas_variants_and_avoids_softpal_pac_collisions(tmp_path: Path) -> None:
    expected = EngineProfile(
        "nexas",
        "NeXAS",
        ("nexas.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Classic PAC\x00 Script.pac
    d1 = tmp_path / "nexas_classic"
    d1.mkdir()
    exe1 = d1 / "Aozora.exe"
    exe1.write_bytes(b"stub")
    (d1 / "Script.pac").write_bytes(_build_minimal_nexas_pac(magic=b"PAC\x00", ctype=3))
    assert detect_engine(exe1) == expected

    # 2. Modern PACw archives (2 companion .pac files without Script.pac)
    d2 = tmp_path / "nexas_pacw"
    d2.mkdir()
    exe2 = d2 / "MaterialBrave.exe"
    exe2.write_bytes(b"stub")
    (d2 / "Config.pac").write_bytes(_build_minimal_nexas_pac(magic=b"PACw", ctype=4))
    (d2 / "Voice.pac").write_bytes(_build_minimal_nexas_pac(magic=b"PACw", ctype=4))
    assert detect_engine(exe2) == expected

    # 3. Config.fnt + single valid NeXAS .pac inside data/
    d3 = tmp_path / "nexas_fnt"
    (d3 / "data").mkdir(parents=True)
    exe3 = d3 / "game.exe"
    exe3.write_bytes(b"stub")
    (d3 / "data" / "Config.fnt").write_bytes(b"\x00" * 32)
    (d3 / "data" / "System.pac").write_bytes(_build_minimal_nexas_pac(magic=b"PAC\x00", ctype=0))
    assert detect_engine(exe3) == expected

    # 4. PE RTTI & metadata fallback
    pe_markers = (
        b".?AVCMessageWindow@@\x00.?AVCString@@\x00.?AVCNameWindow@@\x00",
        b".?AVCMessageWindow@@\x00.?AVCString@@\x00.?AVCBackLog@@\x00",
        b".?AVCNeXASMovie@@\x00",
        b"NeXAS\x00PAC\x00",
        b"CGFont::Draw\x00PAC\x00",
    )
    for idx, marker in enumerate(pe_markers):
        dp = tmp_path / f"nexas_pe_{idx}"
        dp.mkdir()
        exep = dp / "game.exe"
        exep.write_bytes(b"MZ" + b"\x00" * 64 + marker)
        assert detect_engine(exep) == expected

    # 5. Anti-collision: Softpal Pal.dll + 'PAC ' (0x20) MUST stay softpal
    d_sp = tmp_path / "softpal_game"
    (d_sp / "dll").mkdir(parents=True)
    exe_sp = d_sp / "game.exe"
    exe_sp.write_bytes(b"stub")
    (d_sp / "dll" / "Pal.dll").write_bytes(b"stub")
    (d_sp / "SCRIPT.PAC").write_bytes(b"PAC " + b"\x00" * 64)
    assert detect_engine(exe_sp).engine_id == "softpal"

    # 6. Anti-collision: unrelated 'PAC ' or bogus .pac without Pal.dll must NOT match nexas
    d_neg = tmp_path / "other_pac"
    d_neg.mkdir()
    exe_neg = d_neg / "other.exe"
    exe_neg.write_bytes(b"stub")
    (d_neg / "Script.pac").write_bytes(b"PAC " + b"\x00" * 64)
    (d_neg / "Config.pac").write_bytes(b"NOT_PAC_HEADER_1234567890")
    assert detect_engine(exe_neg).engine_id != "nexas"


def test_nexas_tags_ruby_emails_and_speaker_normalization() -> None:
    # 1. Ruby @r<base>@<reading>@ including consecutive rubies & fullwidth readings
    assert (
        strip_engine_tags(
            "@v11010053「わ、わたし、@r羽@は@@r山@やま@@r海@う@@r己@み@。こっちは@r星@ほし@@r野@の@@r航@わたる@。」",
            "nexas",
        )
        == "「わ、わたし、羽山海己。こっちは星野航。」"
    )
    assert (
        strip_engine_tags(
            "@rアンリーシュト・ナーセリー@Ｕｎｌｅａｓｈｅｄ\u3000ｏｆ\u3000ｎｕｒｓｅｒｙ@、通称ＵＮ",
            "nexas",
        )
        == "アンリーシュト・ナーセリー、通称ＵＮ"
    )

    # 2. Control tags (@v/@h/@t/@s/@m/@f/@w/@i/@c/@k/@e/@g/@n) & escaped @@
    assert (
        strip_engine_tags(
            "@v11010016「約束したから。@n@t0314@hUMI_A101KWね？@n@m00@f20@g－@g－@g－藤村静。」@k@e",
            "nexas",
        )
        == "「約束したから。\nね？\n－－－藤村静。」"
    )
    assert (
        strip_engine_tags(
            "@v01000017@s6060マテリアルアクト！@n圧壊せよ、@r重全重美@パーフェクトグラビティ@！@e",
            "nexas",
        )
        == "マテリアルアクト！\n圧壊せよ、重全重美！"
    )
    assert (
        strip_engine_tags(
            "連絡先: user@@example.com / foo@hotmail.com / bar@gmail.com / baz@verizon.net (50%)",
            "nexas",
        )
        == "連絡先: user@example.com / foo@hotmail.com / bar@gmail.com / baz@verizon.net (50%)"
    )

    # 3. Speaker normalization (【？？？】, Internal@Display, Internal@Victor, ruby in speaker)
    for raw_sp, expected_sp in (
        ("【？？？】", "？？？"),
        ("久信@おとん", "おとん"),
        ("クッキー４@謎の声", "謎の声"),
        ("燕@３年生？", "３年生？"),
        ("Internal@Victor", "Victor"),
        ("海己（うみ）", "海己（うみ）"),
        ("@r海己@うみ@", "海己"),
    ):
        ev = clean_hook_event(
            {
                "stream": "nexas:text",
                "hook": "NeXAS",
                "speaker": raw_sp,
                "text": "@vS050_A1_0001「おはよう！」",
                "encoding": "cp932",
                "autoSelect": True,
                "priority": 100,
            },
            engine_id="nexas",
        )
        assert ev is not None
        assert ev.speaker == expected_sp
        assert ev.text == "「おはよう！」"


def _build_mock_nexas_pe32(
    exe_path: Path,
    *,
    mode: str,
    scenario: list[tuple[str, Any]],
) -> None:
    """Build a runnable PE32 x86 WoW64 binary mirroring NeXAS 2006 or 2011/2012 ABI.

    - `"classic_2006"`: `CString::ParseTags` receives `this` in `ecx`, loads `char*` from `[esi+0x68]`,
      uses `cmp al, 0x40; add eax, -0x61; cmp eax, 0x16; jmp [eax*4 + jmpTbl]`.
    - `"modern_2011_2012"`: `CString::ParseTags` receives `this` on stack (`[ebp+8]` = `args[0]`,
      like MajiKoi S LTCG), reads MSVC `std::string` SSO/heap at `[ebx+0x1b4]` (`cmp eax, 0x10`),
      uses `cmp byte ptr [ecx+edi], 0x40; add ecx, -0x2b; cmp ecx, 0x4c; movzx ecx, [ecx+idxTbl]; jmp [ecx*4+jmpTbl]`,
      and includes both `CString` and `CBalloonString` RTTI vtables!
    """
    assert mode in ("classic_2006", "modern_2011_2012")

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

    struct.pack_into(
        "<IIIII", rdata, (import_dir_rva - rdata_rva), k32_int_rva, 0, 0, k32_dll_rva, k32_iat_rva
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
    gdi_noise_raw = "GDIモジバケ".encode("cp932")
    gdi_noise_va = image_base + rdata_add(gdi_noise_raw + b"\x00", 4)

    # Reserve MSVC x86 RTTI for .?AVCString@@ (and .?AVCBalloonString@@ for modern mode)
    def alloc_rtti_x86(name: bytes) -> tuple[int, int]:
        # TypeDescriptor: [pVFTable(4), spare(4), name\0]
        td_rva = rdata_add(b"\x00" * 8 + name + b"\x00", 4)
        # COL: [sig=0, offset=0, cdOffset=0, pTD=va, pCHD=0]
        col_rva = rdata_add(struct.pack("<IIIII", 0, 0, 0, image_base + td_rva, 0), 4)
        # Vtable: [vtable[-1]=col_va, slot0, slot1] (slot VAs patched once .text RVAs are known)
        vt_holder_rva = rdata_add(struct.pack("<III", image_base + col_rva, 0, 0), 4)
        vt_rva = vt_holder_rva + 4
        return vt_rva, (vt_rva - rdata_rva)

    cstr_vt_rva, cstr_vt_off = alloc_rtti_x86(b".?AVCString@@")
    cstr_vt_va = image_base + cstr_vt_rva
    balloon_vt_va = cstr_vt_va
    balloon_vt_off = -1
    if mode == "modern_2011_2012":
        b_vt_rva, balloon_vt_off = alloc_rtti_x86(b".?AVCBalloonString@@")
        balloon_vt_va = image_base + b_vt_rva

    # Pre-encode scenario strings in .rdata (and build CString object layouts in .data!)
    # .data layout:
    #   +0x00: written dword
    #   +0x10: read_buf
    #   +0x100 + slot_idx * 0x200: CString objects (up to 6 reusable object slots!)
    written_va = image_base + data_rva + 0x00
    read_buf_va = image_base + data_rva + 0x10
    data_sec = bytearray(0x1000)

    def obj_va(slot_idx: int) -> int:
        return image_base + data_rva + 0x100 + slot_idx * 0x200

    # Pre-encode each string buffer in .rdata and store scenario actions
    encoded_ops: list[tuple[str, Any]] = []
    for kind, val in scenario:
        if kind == "parse":
            # val = (slot_idx, is_balloon, text_str)
            slot_idx, is_balloon, txt = val
            raw = str(txt).encode("cp932")
            s_va = image_base + rdata_add(raw + b"\x00", 4)
            encoded_ops.append(("parse", (slot_idx, is_balloon, s_va, raw)))
        elif kind == "gdi":
            encoded_ops.append(("gdi", None))
        elif kind == "sleep":
            encoded_ops.append(("sleep", int(val)))

    # --- Build .text ---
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

    # Dummy vtable slot functions for CString / CBalloonString
    vslot0_rva = text_cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()
    vslot1_rva = text_cur_rva()
    text.extend(b"\x33\xc0\xc3")
    pad_cc16()

    # Patch vtable slots in .rdata
    struct.pack_into("<II", rdata, cstr_vt_off, image_base + vslot0_rva, image_base + vslot1_rva)
    if balloon_vt_off >= 0:
        struct.pack_into(
            "<II", rdata, balloon_vt_off, image_base + vslot0_rva, image_base + vslot1_rva
        )

    # CString::ParseTags + embedded 16-entry switch jump table
    parse_rva = text_cur_rva()
    if mode == "classic_2006":
        # Mirrors Aozora.exe (0x2f5b0):
        # push ebp; mov ebp, esp; push esi; mov esi, ecx; mov edx, [esi+0x68];
        # mov al, [edx]; cmp al, 0x40; jne done; movsx eax, [edx+1]; add eax, -0x61;
        # cmp eax, 0x16; ja done; jmp dword ptr [eax*4 + jmpTbl]
        # done: pop esi; pop ebp; ret
        text.extend(b"\x55\x8b\xec\x56\x8b\xf1")  # push ebp; mov ebp,esp; push esi; mov esi,ecx
        text.extend(b"\x8b\x56\x68")  # mov edx, [esi + 0x68]
        text.extend(b"\x8a\x02")  # mov al, [edx]
        text.extend(b"\x3c\x40")  # cmp al, 0x40 ('@')
        jne_pos = len(text)
        text.extend(b"\x75\x00")  # jne done (patched below)
        text.extend(b"\x0f\xbe\x42\x01")  # movsx eax, byte ptr [edx+1]
        text.extend(b"\x83\xc0\x9f")  # add eax, -0x61
        text.extend(b"\x83\xf8\x16")  # cmp eax, 0x16
        ja_pos = len(text)
        text.extend(b"\x77\x00")  # ja done (patched below)
        # Never actually jump into jmpTbl during mock calls because we want clean fast return:
        # Still emit real `ff 24 85 <jmpTblVa>` right after `ja`! (On `@v...`, case 'v' jumps straight to done!)
        jmp_tbl_patch_off = len(text) + 3
        text.extend(b"\xff\x24\x85\x00\x00\x00\x00")  # jmp dword ptr [eax*4 + jmpTbl]
        epilogue_rva = text_cur_rva()
        epilogue_pos = len(text)
        text[jne_pos + 1] = (epilogue_pos - (jne_pos + 2)) & 0xFF
        text[ja_pos + 1] = (epilogue_pos - (ja_pos + 2)) & 0xFF
        text.extend(b"\x5e\x5d\xc3")  # pop esi; pop ebp; ret
        pad_cc16()
        jmp_tbl_rva = text_cur_rva()
        struct.pack_into("<I", text, jmp_tbl_patch_off, image_base + jmp_tbl_rva)
        for _ in range(23):
            text.extend(struct.pack("<I", image_base + epilogue_rva))
    else:
        # Mirrors MajiKoi S (0x100030) & MaterialBrave (0x2068b0):
        # push ebp; mov ebp, esp; push ebx; push esi; push edi;
        # mov ebx, [ebp+8] (stack-passed `this`, LTCG!);
        # mov eax, [ebx+0x1c8]; lea esi, [ebx+0x1b4]; cmp eax, 0x10; jb short sso; mov ecx, [esi]; jmp short loaded;
        # sso: mov ecx, esi;
        # loaded: xor edi, edi; cmp byte ptr [ecx+edi], 0x40; jne done;
        # mov cl, [ecx+edi+1]; movsx ecx, cl; add ecx, -0x2b; cmp ecx, 0x4c; ja done;
        # xor ecx, ecx; jmp dword ptr [ecx*4 + jmpTbl]
        text.extend(b"\x55\x8b\xec\x53\x56\x57")  # push ebp; mov ebp,esp; push ebx;esi;edi
        text.extend(b"\x8b\x5d\x08")  # mov ebx, [ebp+8]
        text.extend(b"\x8b\x83\xc8\x01\x00\x00")  # mov eax, [ebx+0x1c8]
        text.extend(b"\x8d\xb3\xb4\x01\x00\x00")  # lea esi, [ebx+0x1b4]
        text.extend(b"\x83\xf8\x10")  # cmp eax, 0x10
        text.extend(b"\x72\x04\x8b\x0e\xeb\x02\x8b\xce")  # jb +4; mov ecx,[esi]; jmp +2; mov ecx,esi
        text.extend(b"\x33\xff")  # xor edi, edi
        text.extend(b"\x80\x3c\x39\x40")  # cmp byte ptr [ecx+edi], 0x40
        jne_pos = len(text)
        text.extend(b"\x75\x00")
        text.extend(b"\x8a\x4c\x39\x01\x0f\xbe\xc9")  # mov cl,[ecx+edi+1]; movsx ecx,cl
        text.extend(b"\x83\xc1\xd5\x83\xf9\x4c")  # add ecx, -0x2b; cmp ecx, 0x4c
        ja_pos = len(text)
        text.extend(b"\x77\x00")
        text.extend(b"\x33\xc9")  # xor ecx, ecx (index 0 -> epilogue_rva!)
        jmp_tbl_patch_off = len(text) + 3
        text.extend(b"\xff\x24\x8d\x00\x00\x00\x00")  # jmp dword ptr [ecx*4 + jmpTbl]
        epilogue_rva = text_cur_rva()
        epilogue_pos = len(text)
        text[jne_pos + 1] = (epilogue_pos - (jne_pos + 2)) & 0xFF
        text[ja_pos + 1] = (epilogue_pos - (ja_pos + 2)) & 0xFF
        text.extend(b"\x5f\x5e\x5b\x5d\xc3")  # pop edi;esi;ebx;ebp; ret (cdecl!)
        pad_cc16()
        jmp_tbl_rva = text_cur_rva()
        struct.pack_into("<I", text, jmp_tbl_patch_off, image_base + jmp_tbl_rva)
        for _ in range(24):
            text.extend(struct.pack("<I", image_base + epilogue_rva))
    pad_cc16()

    # Entry point: print READY\n, wait 1 byte on stdin, run scenario, print DONE\n, Sleep(80), ExitProcess(0)
    entry_rva = text_cur_rva()

    # WriteFile(GetStdHandle(-11), "READY\n", 6, &written, NULL)
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x06")
    text.extend(b"\x68" + struct.pack("<I", image_base + ready_rva) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"]))

    # ReadFile(GetStdHandle(-10), &read_buf, 1, &written, NULL)
    text.extend(b"\x6a\xf6\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x01")
    text.extend(b"\x68" + struct.pack("<I", read_buf_va) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["ReadFile"]))

    # Execute scenario operations
    for kind, val in encoded_ops:
        if kind == "parse":
            slot_idx, is_balloon, s_va, raw = val
            ova = obj_va(slot_idx)
            vt = balloon_vt_va if is_balloon else cstr_vt_va
            # mov dword ptr [ova], vt
            text.extend(b"\xc7\x05" + struct.pack("<II", ova, vt))
            if mode == "classic_2006":
                # mov dword ptr [ova + 0x68], s_va
                text.extend(b"\xc7\x05" + struct.pack("<II", ova + 0x68, s_va))
                # mov ecx, ova; call ParseTags
                text.extend(b"\xb9" + struct.pack("<I", ova))
                emit_call(parse_rva)
            else:
                # Populate MSVC std::string at ova + 0x1b4!
                fva = ova + 0x1b4
                slen = len(raw)
                if slen <= 15:
                    # Inline SSO buffer (cap = 15, len = slen, copy raw + NUL in 4-byte dwords)
                    padded = raw + b"\x00" * (16 - slen)
                    for dw_i in range(4):
                        dw = struct.unpack_from("<I", padded, dw_i * 4)[0]
                        text.extend(b"\xc7\x05" + struct.pack("<II", fva + dw_i * 4, dw))
                    text.extend(b"\xc7\x05" + struct.pack("<II", fva + 16, slen))
                    text.extend(b"\xc7\x05" + struct.pack("<II", fva + 20, 15))
                else:
                    # Heap buffer (cap = max(31, slen), ptr at fva + 0)
                    text.extend(b"\xc7\x05" + struct.pack("<II", fva + 0, s_va))
                    text.extend(b"\xc7\x05" + struct.pack("<II", fva + 16, slen))
                    text.extend(b"\xc7\x05" + struct.pack("<II", fva + 20, max(31, slen)))
                # LTCG stack-passed `this`: xor ecx, ecx; push ova; call ParseTags; add esp, 4
                text.extend(b"\x33\xc9\x68" + struct.pack("<I", ova))
                emit_call(parse_rva)
                text.extend(b"\x83\xc4\x04")
        elif kind == "gdi":
            # TextOutA(NULL, 0, 0, gdi_noise_va, len)
            text.extend(
                b"\x68"
                + struct.pack("<I", len(gdi_noise_raw))
                + b"\x68"
                + struct.pack("<I", gdi_noise_va)
                + b"\x6a\x00\x6a\x00\x6a\x00"
            )
            text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["TextOutA"]))
        elif kind == "sleep":
            text.extend(b"\x68" + struct.pack("<I", val))
            text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["Sleep"]))

    # WriteFile(GetStdHandle(-11), "DONE\n", 5, &written, NULL)
    text.extend(b"\x6a\xf5\xff\x15" + struct.pack("<I", iat_vas["GetStdHandle"]))
    text.extend(b"\x6a\x00\x68" + struct.pack("<I", written_va) + b"\x6a\x05")
    text.extend(b"\x68" + struct.pack("<I", image_base + done_rva) + b"\x50")
    text.extend(b"\xff\x15" + struct.pack("<I", iat_vas["WriteFile"]))

    # Sleep(80); ExitProcess(0)
    text.extend(b"\x6a\x50\xff\x15" + struct.pack("<I", iat_vas["Sleep"]))
    text.extend(b"\x6a\x00\xff\x15" + struct.pack("<I", iat_vas["ExitProcess"]))

    # --- Assemble PE32 headers ---
    file_align = 0x200
    sec_align = 0x1000
    headers_size = 0x400

    text_raw_sz = _align_up(len(text), file_align)
    rdata_raw_sz = _align_up(len(rdata), file_align)
    data_raw_sz = _align_up(len(data_sec), file_align)

    text_pad = bytes(text) + b"\x00" * (text_raw_sz - len(text))
    rdata_pad = bytes(rdata) + b"\x00" * (rdata_raw_sz - len(rdata))
    data_pad = bytes(data_sec) + b"\x00" * (data_raw_sz - len(data_sec))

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
    struct.pack_into("<IIHHHHHHIIIIHH", hdr, opt_off + 32, sec_align, file_align, 5, 1, 0, 0, 5, 1, 0, size_of_image, headers_size, 0, 3, 0)
    struct.pack_into("<IIIIII", hdr, opt_off + 72, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)

    dd_off = opt_off + 96
    struct.pack_into("<II", hdr, dd_off + 1 * 8, import_dir_rva, 60)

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

    exe_path.write_bytes(bytes(hdr) + text_pad + rdata_pad + data_pad)


def _run_nexas_pe32_scenario(exe_path: Path, expected_events: int) -> list[dict[str, Any]]:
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
                NEXAS_JS.read_text(encoding="utf-8"),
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


def test_nexas_frida17_classic_2006_cstr_ptr_and_append_pe32(tmp_path: Path) -> None:
    exe = tmp_path / "mock_nexas_2006.exe"
    scenario: list[tuple[str, Any]] = [
        # 1. Dialogue with ruby -> immediate speaker (4ms)
        ("parse", (0, False, "@v11010000「@r航@わたる@？\u3000おはよう…」")),
        ("parse", (1, False, "海己（うみ）")),
        ("gdi", None),
        ("sleep", 80),
        # 2. Narration (no speaker follows -> speaker resets to "")
        ("parse", (0, False, "窓の外には青い空が広がっていた。")),
        ("sleep", 90),
        # 3. Progressive @k/@e continuation: initial + speaker -> duplicate resume skipped -> extended preserves speaker!
        ("parse", (2, False, "@v11010003「ご、ごめん、開けるよ？@n@t0247@k")),
        ("parse", (3, False, "海己")),
        ("sleep", 80),
        ("parse", (2, False, "@v11010003「ご、ごめん、開けるよ？@n@t0247@k")),
        ("sleep", 60),
        ("parse", (2, False, "@v11010003「ご、ごめん、開けるよ？@n@t0247@kおはよう、わた…」@e")),
        ("sleep", 90),
    ]
    _build_mock_nexas_pe32(exe, mode="classic_2006", scenario=scenario)

    raw_events = _run_nexas_pe32_scenario(exe, expected_events=4)
    cleaned = [
        ev for raw in raw_events if (ev := clean_hook_event(raw, engine_id="nexas")) is not None
    ]

    assert all(ev.stream == "nexas:text" for ev in cleaned), cleaned
    assert len(cleaned) == 4, cleaned

    assert cleaned[0].auto_select is True
    assert cleaned[0].priority == 100
    assert cleaned[0].speaker == "海己（うみ）"
    assert cleaned[0].text == "「航？\u3000おはよう…」"

    assert cleaned[1].speaker == ""
    assert cleaned[1].text == "窓の外には青い空が広がっていた。"

    assert cleaned[2].speaker == "海己"
    assert cleaned[2].text == "「ご、ごめん、開けるよ？"

    assert cleaned[3].speaker == "海己"
    assert cleaned[3].text == "「ご、ごめん、開けるよ？\nおはよう、わた…」"


def test_nexas_frida17_modern_std_string_ltcg_and_balloon_pe32(tmp_path: Path) -> None:
    exe = tmp_path / "mock_nexas_2012.exe"
    scenario: list[tuple[str, Any]] = [
        # 1. Heap std::string dialogue + SSO std::string speaker (LTCG args[0] `this`)
        ("parse", (0, False, "@vS054_A1_0001「どう燕ちゃん、キてる？」")),
        ("parse", (1, False, "久信@おとん")),
        ("gdi", None),
        ("sleep", 80),
        # 2. Same speaker reused on EXACT same CString slot (1) after another line!
        ("parse", (2, False, "@vS050_A1_0003「準備オッケーよん、おとん」")),
        ("parse", (3, False, "燕")),
        ("sleep", 80),
        ("parse", (0, False, "@vS054_A1_0002「相手は早く戦いたくて、たまらないみたいだよ」")),
        ("parse", (1, False, "久信@おとん")),
        ("sleep", 80),
        # 3. MaterialBrave CBalloonString: full text -> truncated @k prefix 10ms later -> duplicate 80ms later -> ONLY 1 emit!
        ("parse", (4, True, "@v01000006明日は新しい仲間が来るってのに…@n@t0378@k歓迎パーティーの準備が台無しになっただろ")),
        ("sleep", 10),
        ("parse", (5, True, "@v01000006明日は新しい仲間が来るってのに…@n@t0378@k")),
        ("sleep", 80),
        ("parse", (4, True, "@v01000006明日は新しい仲間が来るってのに…@n@t0378@k歓迎パーティーの準備が台無しになっただろ")),
        ("sleep", 80),
        # 4. Bracketed speaker 【？？？】
        ("parse", (0, False, "@v01000004@s0005「そう、@t0060お前らのことだよ！」@k")),
        ("parse", (1, False, "【？？？】")),
        ("sleep", 90),
    ]
    _build_mock_nexas_pe32(exe, mode="modern_2011_2012", scenario=scenario)

    raw_events = _run_nexas_pe32_scenario(exe, expected_events=5)
    cleaned = [
        ev for raw in raw_events if (ev := clean_hook_event(raw, engine_id="nexas")) is not None
    ]

    assert all(ev.stream == "nexas:text" for ev in cleaned), cleaned
    assert len(cleaned) == 5, cleaned

    assert cleaned[0].speaker == "おとん"
    assert cleaned[0].text == "「どう燕ちゃん、キてる？」"

    assert cleaned[1].speaker == "燕"
    assert cleaned[1].text == "「準備オッケーよん、おとん」"

    # Reused slot (1) MUST still pair speaker='おとん'!
    assert cleaned[2].speaker == "おとん"
    assert cleaned[2].text == "「相手は早く戦いたくて、たまらないみたいだよ」"

    # Balloon full-then-prefix emitted ONCE with full text!
    assert cleaned[3].speaker == ""
    assert cleaned[3].text == "明日は新しい仲間が来るってのに…\n歓迎パーティーの準備が台無しになっただろ"

    assert cleaned[4].speaker == "？？？"
    assert cleaned[4].text == "「そう、お前らのことだよ！」"


def test_detects_real_nexas_samples_when_present() -> None:
    samples = [
        ROOT_DIR / "tests" / "engine" / "aozora_sptrial_all" / "Aozora.exe",
        ROOT_DIR / "tests" / "engine" / "majiokois-webtrial-fix" / "‚Ü‚¶‚±‚¢‚r.exe",
        ROOT_DIR / "tests" / "engine" / "materialbrave_trial" / "MaterialBraveTrial.exe",
    ]
    existing = [p for p in samples if p.is_file()]
    if not existing:
        pytest.skip("Real NeXAS samples not present under tests/engine")
    for exe in existing:
        prof = detect_engine(exe)
        assert prof == EngineProfile(
            "nexas",
            "NeXAS",
            ("nexas.js", "win32_gdi.js", "auto_discover.js"),
            None,
            False,
        ), f"{exe} -> {prof}"
