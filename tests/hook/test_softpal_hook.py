"""Tests for Softpal / Pal detection, tag/speakerHex cleaning, and Frida 17 Pal.dll hooks."""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import threading
import time
from typing import Any

import frida
import pytest

from core.hook.detector import EngineProfile, detect_engine, has_pe_export
from core.hook.dotnet_probe import find_csc_compiler
from core.hook.text_cleaner import clean_hook_event, strip_engine_tags

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
SOFTPAL_JS = SCRIPTS_DIR / "softpal.js"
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


def _build_pe32_pal_mock_dll(dll_path: Path) -> Path:
    """Build a PE32 (x86) Pal.dll exporting Softpal text/font functions.

    Exports (all __cdecl):
      - PalFontGetFontSize() -> uint16 at RVA 0x1040 (reads .data global font_size)
      - PalFontSetFontSize(int sz) at RVA 0x1060 (stores .data global font_size)
      - PalFontDrawText(dstBuf, textPtr, x, y, bufW, bufH) at RVA 0x1080
        If x == 999, recursively calls PalFontDrawText(dstBuf, textPtr, 0, y, bufW, bufH)
        to mimic PalFontDrawText's real self-call when invoked outside PalFontBegin..End.
      - PalSpriteCreateText(spritePtr, textPtr, ...) at RVA 0x1100
        Internally calls PalFontDrawText(spritePtr, textPtr, 0, 0, 256, 32) to test createTextDepth isolation.
    """
    text_buf = bytearray(0x180)
    for i in range(len(text_buf)):
        text_buf[i] = 0xCC

    # DllMain(hInst, reason, reserved) -> __stdcall ret 0x0c
    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 8) + b"\xc2\x0c\x00"
    text_buf[0x00 : 0x00 + len(dll_main)] = dll_main

    # Helper to compute PIC address of .data (RVA 0x2000) via `call +0; pop reg; add reg, delta`:
    # Using PIC avoids needing base relocations in PE32 under ASLR!
    # PalFontGetFontSize @ RVA 0x1040:
    #   call +0 (next eip = 0x1045) -> e8 00 00 00 00
    #   pop eax                     -> 58
    #   movzx eax, word [eax + (0x2000 - 0x1045)] -> 0f b7 80 bb 0f 00 00
    #   ret                         -> c3
    get_fs = b"\xe8\x00\x00\x00\x00\x58\x0f\xb7\x80" + struct.pack("<i", 0x2000 - 0x1045) + (b"\x90" * 6) + b"\xc3"
    text_buf[0x40 : 0x40 + len(get_fs)] = get_fs

    # PalFontSetFontSize(int sz) @ RVA 0x1060:
    #   push ebp; mov ebp, esp      -> 55 89 e5
    #   call +0 (next eip = 0x1068) -> e8 00 00 00 00
    #   pop eax                     -> 58
    #   mov edx, [ebp+8]            -> 8b 55 08
    #   mov [eax + (0x2000 - 0x1068)], dx -> 66 89 90 98 0f 00 00
    #   pop ebp; ret                -> 5d c3
    set_fs = (
        b"\x55\x89\xe5\xe8\x00\x00\x00\x00\x58\x8b\x55\x08\x66\x89\x90"
        + struct.pack("<i", 0x2000 - 0x1068)
        + b"\x5d\xc3"
    )
    text_buf[0x60 : 0x60 + len(set_fs)] = set_fs

    # PalFontDrawText(dstBuf, textPtr, x, y, bufW, bufH) @ RVA 0x1080:
    #   push ebp; mov ebp, esp
    #   mov eax, [ebp+0x10]         ; x
    #   cmp eax, 999
    #   jne .done
    #   push [ebp+0x1c]; push [ebp+0x18]; push [ebp+0x14]; push 0; push [ebp+0x0c]; push [ebp+0x08]
    #   call PalFontDrawText (0x1080)
    #   add esp, 24
    # .done: mov eax, 1; pop ebp; ret
    dt = bytearray(b"\x55\x89\xe5\x8b\x45\x10\x3d" + struct.pack("<i", 999))
    jne_pos = len(dt)
    dt += b"\x75\x00"  # patched below
    dt += b"\xff\x75\x1c\xff\x75\x18\xff\x75\x14\x6a\x00\xff\x75\x0c\xff\x75\x08"
    rec_call_rva = 0x1080 + len(dt)
    dt += b"\xe8" + struct.pack("<i", 0x1080 - (rec_call_rva + 5))
    dt += b"\x83\xc4\x18"
    done_off = len(dt)
    dt[jne_pos + 1] = done_off - (jne_pos + 2)
    dt += b"\xb8\x01\x00\x00\x00\x5d\xc3"
    text_buf[0x80 : 0x80 + len(dt)] = dt

    # PalSpriteCreateText(spritePtr, textPtr) @ RVA 0x1100:
    #   push ebp; mov ebp, esp
    #   push 32; push 256; push 0; push 0; push [ebp+0x0c]; push [ebp+0x08]
    #   call PalFontDrawText (0x1080)
    #   add esp, 24; mov eax, 1; pop ebp; ret
    ct = bytearray(b"\x55\x89\xe5\x6a\x20\x68\x00\x01\x00\x00\x6a\x00\x6a\x00\xff\x75\x0c\xff\x75\x08")
    ct_call_rva = 0x1100 + len(ct)
    ct += b"\xe8" + struct.pack("<i", 0x1080 - (ct_call_rva + 5))
    ct += b"\x83\xc4\x18\xb8\x01\x00\x00\x00\x5d\xc3"
    text_buf[0x100 : 0x100 + len(ct)] = ct

    exports = sorted(
        [
            ("PalFontDrawText", 0x1080),
            ("PalFontGetFontSize", 0x1040),
            ("PalFontSetFontSize", 0x1060),
            ("PalSpriteCreateText", 0x1100),
        ],
        key=lambda kv: kv[0].encode("ascii"),
    )

    text_vsize = len(text_buf)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")

    # .data at RVA 0x2000 (initial font_size = 26)
    data_rva = 0x2000
    data_payload = struct.pack("<HH", 26, 0)
    data_raw = data_payload.ljust(0x200, b"\x00")

    # .rdata at RVA 0x3000 (export directory)
    rdata_rva = 0x3000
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

    reloc_rva = 0x4000
    reloc_payload = struct.pack("<IIHH", 0x1000, 12, 0, 0)
    reloc_raw = reloc_payload.ljust(0x200, b"\x00")
    size_of_image = 0x5000

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

    file_hdr = struct.pack("<HHIIIHH", 0x014C, 4, 0, 0, 0, 224, 0x2102)
    opt_fixed = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
        0x010B, 14, 0,
        text_raw_size, data_raw.__len__() + rdata_raw_size + 0x200, 0,
        0x1000, 0x1000, data_rva,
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
    data_ptr = text_ptr + text_raw_size
    rdata_ptr = data_ptr + len(data_raw)
    reloc_ptr = rdata_ptr + rdata_raw_size
    secs = (
        _sec(b".text", text_vsize, 0x1000, text_raw_size, text_ptr, 0x60000020)
        + _sec(b".data", len(data_payload), data_rva, len(data_raw), data_ptr, 0xC0000040)
        + _sec(b".rdata", rdata_vsize, rdata_rva, rdata_raw_size, rdata_ptr, 0x40000040)
        + _sec(b".reloc", len(reloc_payload), reloc_rva, 0x200, reloc_ptr, 0x42000040)
    )
    headers = (bytes(dos) + b"PE\x00\x00" + file_hdr + opt_fixed + bytes(data_dirs) + secs).ljust(0x200, b"\x00")
    dll_path.write_bytes(headers + text_raw + data_raw + rdata_raw + reloc_raw)
    return dll_path


def test_detects_softpal_and_avoids_false_positives(tmp_path: Path) -> None:
    expected = EngineProfile(
        "softpal",
        "Softpal / Pal",
        ("softpal.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Modern Softpal layout: dll/Pal.dll + *.pac with "PAC " magic
    d1 = tmp_path / "softpal_pac"
    (d1 / "dll").mkdir(parents=True)
    exe1 = d1 / "game.exe"
    exe1.write_bytes(b"stub")
    (d1 / "dll" / "Pal.dll").write_bytes(b"stub")
    (d1 / "data.pac").write_bytes(b"PAC \x00\x00\x00\x00\x01\x00\x00\x00")
    assert detect_engine(exe1) == expected

    # 2. Classic Softpal layout: root Pal.dll + SCRIPT.SRC
    d2 = tmp_path / "softpal_script"
    d2.mkdir()
    exe2 = d2 / "game.exe"
    exe2.write_bytes(b"stub")
    (d2 / "PAL.dll").write_bytes(b"stub")
    (d2 / "SCRIPT.SRC").write_bytes(b"script")
    assert detect_engine(exe2) == expected

    # 3. Real PE export detection (dll/Pal.dll exporting PalFontDrawText even without .pac)
    d3 = tmp_path / "softpal_pe_export"
    (d3 / "dll").mkdir(parents=True)
    exe3 = d3 / "game.exe"
    exe3.write_bytes(b"stub")
    pal3 = _build_pe32_pal_mock_dll(d3 / "dll" / "Pal.dll")
    assert has_pe_export(pal3, {b"PalFontDrawText"}) is True
    assert detect_engine(exe3) == expected

    # 4. Unrelated app with a generic pal.dll stub (no Pal exports, no PAC magic, no SCRIPT.SRC) -> NOT softpal
    d4 = tmp_path / "unrelated_pal"
    d4.mkdir()
    exe4 = d4 / "app.exe"
    exe4.write_bytes(b"stub")
    (d4 / "pal.dll").write_bytes(b"not a pe")
    assert detect_engine(exe4).engine_id != "softpal"

    # 5. NeXAS-like .pac without Pal.dll -> NOT softpal
    d5 = tmp_path / "nexas_like"
    d5.mkdir()
    exe5 = d5 / "nexas.exe"
    exe5.write_bytes(b"stub")
    (d5 / "Script.pac").write_bytes(b"PAC\x00\x01\x00\x00\x00")
    (d5 / "Config.fnt").write_bytes(b"fnt")
    assert detect_engine(exe5).engine_id != "softpal"


def test_softpal_tag_stripping_and_cp932_speaker_hex_cleaning() -> None:
    assert strip_engine_tags("<bkcolor=#000000><size=24>こんにちは<br>世界<>", "softpal") == "こんにちは\n世界"
    assert strip_engine_tags("1 < 2 and 3 > 2 <3", "softpal") == "1 < 2 and 3 > 2 <3"

    ev = {
        "stream": "softpal:text",
        "hook": "Softpal",
        "label": "Softpal · Lời thoại (softpal:text)",
        "speaker": "",
        "speakerHex": "嗣道".encode("cp932").hex(),
        "rawHex": "「そろそろ行こうか。」".encode("cp932").hex(),
        "encoding": "cp932",
        "auto_select": True,
        "priority": 100,
    }
    cleaned = clean_hook_event(ev, engine_id="softpal")
    assert cleaned is not None
    assert cleaned.speaker == "嗣道"
    assert cleaned.text == "「そろそろ行こうか。」"
    assert cleaned.priority == 100
    assert cleaned.auto_select is True


def test_softpal_live_pal_dll_hooks_speaker_ruby_recursion_and_late_load_on_ia32(tmp_path: Path) -> None:
    """Verify softpal.js on real x86 WoW64 target with late LoadLibrary(Pal.dll), speaker pairing, ruby filter, recursion guard, and sprite isolation."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x86 Softpal test target")

    pal_dir = tmp_path / "dll"
    pal_dir.mkdir()
    dll_path = _build_pe32_pal_mock_dll(pal_dir / "Pal.dll")
    dll_escaped = str(dll_path).replace("\\", "\\\\")

    cs_src = f"""
using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

static class SoftpalHost
{{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr LoadLibrary(string path);

    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    static extern IntPtr GetProcAddress(IntPtr hMod, string procName);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate void SetFontSizeFn(int sz);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int DrawTextFn(IntPtr dstBuf, IntPtr textPtr, int x, int y, int bufW, int bufH);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int CreateTextFn(IntPtr spritePtr, IntPtr textPtr);

    static void DrawCp932Chars(DrawTextFn drawFn, IntPtr surf, string text, int x, int y, int w, int h, int delayMs)
    {{
        Encoding cp932 = Encoding.GetEncoding(932);
        foreach (char c in text)
        {{
            byte[] raw = cp932.GetBytes(new char[] {{ c }});
            byte[] nul = new byte[raw.Length + 1];
            Array.Copy(raw, nul, raw.Length);
            IntPtr p = Marshal.AllocHGlobal(nul.Length);
            Marshal.Copy(nul, 0, p, nul.Length);
            drawFn(surf, p, x, y, w, h);
            Marshal.FreeHGlobal(p);
            if (delayMs > 0) Thread.Sleep(delayMs);
        }}
    }}

    static void Main()
    {{
        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        // Late-load dll\\Pal.dll AFTER Frida has already attached (exercises LoadLibrary watcher!)
        IntPtr mod = LoadLibrary("{dll_escaped}");
        if (mod == IntPtr.Zero) throw new Exception("LoadLibrary failed: " + Marshal.GetLastWin32Error());
        var setFs = (SetFontSizeFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "PalFontSetFontSize"), typeof(SetFontSizeFn));
        var drawText = (DrawTextFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "PalFontDrawText"), typeof(DrawTextFn));
        var createText = (CreateTextFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "PalSpriteCreateText"), typeof(CreateTextFn));

        IntPtr dialogSurf = new IntPtr(0x3190E040);
        IntPtr nameSurf = new IntPtr(0x30F94D60);
        IntPtr uiSprite = new IntPtr(0x30100000);

        // 1. Narration line at fs=26 (x=999 triggers recursive PalFontDrawText self-call!) + ruby at fs=12 (must be skipped!)
        setFs(26);
        DrawCp932Chars(drawText, dialogSurf, "一生", 999, 11, 1024, 256, 15);
        setFs(12); // Ruby furigana above 一生 -> must be filtered out!
        DrawCp932Chars(drawText, dialogSurf, "いっしょう", 0, 0, 1024, 256, 5);
        setFs(26);
        DrawCp932Chars(drawText, dialogSurf, "を添い遂げる相手。", 11, 11, 1024, 256, 15);
        Thread.Sleep(240);

        // 2. Speaker nameplate on short surface (1024x64) immediately followed by dialogue on tall surface (1024x256)
        DrawCp932Chars(drawText, nameSurf, "嗣道", 0, 2, 1024, 64, 5);
        DrawCp932Chars(drawText, dialogSurf, "「そろそろ行こうか。」", 11, 11, 1024, 256, 15);
        Thread.Sleep(240);

        // 3. Subsequent narration line must NOT inherit previous speaker
        DrawCp932Chars(drawText, dialogSurf, "俺は彼女に、手を差し伸べた。", 11, 11, 1024, 256, 15);
        Thread.Sleep(240);

        // 4. PalSpriteCreateText calls PalFontDrawText internally -> isolated on softpal:sprite, NOT softpal:text
        byte[] uiRaw = Encoding.GetEncoding(932).GetBytes("<size=18>セーブ完了<>\\0");
        IntPtr up = Marshal.AllocHGlobal(uiRaw.Length);
        Marshal.Copy(uiRaw, 0, up, uiRaw.Length);
        createText(uiSprite, up);
        Marshal.FreeHGlobal(up);
        Thread.Sleep(240);

        Console.WriteLine("DONE");
        Console.Out.Flush();
        Console.ReadLine();
    }}
}}
"""
    cs_path = tmp_path / "softpal_host_x86.cs"
    exe_path = tmp_path / "softpal_host_x86.exe"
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
            SOFTPAL_JS.read_text(encoding="utf-8"),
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
        assert _wait_for_count(events, lock, 4, timeout=3.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        primary: list[tuple[str, str]] = []
        sprites: list[str] = []
        for ev in captured:
            cleaned = clean_hook_event(ev, engine_id="softpal")
            assert cleaned is not None
            if ev["stream"] == "softpal:text":
                assert ev["auto_select"] is True
                assert ev["priority"] == 100
                primary.append((cleaned.speaker, cleaned.text))
            elif ev["stream"] == "softpal:sprite":
                assert ev["auto_select"] is False
                assert ev["priority"] == 80
                sprites.append(cleaned.text)
            else:
                pytest.fail(f"Unexpected stream: {ev}")

        assert primary == [
            ("", "一生を添い遂げる相手。"),
            ("嗣道", "「そろそろ行こうか。」"),
            ("", "俺は彼女に、手を差し伸べた。"),
        ]
        assert sprites == ["セーブ完了"]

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


_KOIH_SAMPLE = ROOT_DIR / "tests" / "engine" / "koih_try" / "koih_try.exe"
_RECETTE_SAMPLE = ROOT_DIR / "tests" / "engine" / "recette_try" / "recette_try.exe"


@pytest.mark.skipif(not _KOIH_SAMPLE.is_file(), reason="Local koih_try Softpal sample not present")
def test_detects_local_koih_try_2023_softpal_sample() -> None:
    assert detect_engine(_KOIH_SAMPLE) == EngineProfile(
        "softpal",
        "Softpal / Pal",
        ("softpal.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    assert has_pe_export(_KOIH_SAMPLE.parent / "dll" / "Pal.dll", {b"PalFontDrawText"}) is True


@pytest.mark.skipif(not _RECETTE_SAMPLE.is_file(), reason="Local recette_try Softpal sample not present")
def test_detects_local_recette_try_2017_softpal_sample() -> None:
    assert detect_engine(_RECETTE_SAMPLE) == EngineProfile(
        "softpal",
        "Softpal / Pal",
        ("softpal.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    assert has_pe_export(_RECETTE_SAMPLE.parent / "dll" / "Pal.dll", {b"PalFontDrawText"}) is True
