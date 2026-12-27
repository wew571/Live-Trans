"""Tests for ExHIBIT (resident.dll) detection, tag/ruby cleaning, and Frida 17 hooks."""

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
EXHIBIT_JS = SCRIPTS_DIR / "exhibit.js"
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


def _build_pe32_resident_mock_dll(
    dll_path: Path,
    *,
    include_print_ex: bool = True,
    print_ex_symbol: str = "?printEx@RetouchPrintManager@@QAEXHHPBD0KK0@Z",
) -> Path:
    """Build a PE32 (x86) resident.dll exporting MSVC-mangled ExHIBIT methods.

    Calling convention note: MSVC __thiscall passes `this` in ECX and explicit args on stack
    (identical stack frame `[ebp+8], [ebp+12], ...` to __cdecl so C# CallingConvention.Cdecl
    exercises the exact same Frida `args[0..]` offsets as real resident.dll!).

    Exports:
      - ?setHistory@RetouchPrintManager@@QAEXHHPBD0K@Z at RVA 0x1040
      - ?printEx@RetouchPrintManager@@QAEXHHPBD0KK0@Z at RVA 0x1080 (when include_print_ex=True)
        Internally calls setHistory(msgId, msgType, pName, pText, 0) to verify zero double-emit!
      - ?prepareQuestion@RetouchSystem@@QAEXHPBD@Z at RVA 0x10E0
    """
    text_buf = bytearray(0x140)
    for i in range(len(text_buf)):
        text_buf[i] = 0xCC

    # DllMain(hInst, reason, reserved) -> __stdcall ret 0x0c
    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 8) + b"\xc2\x0c\x00"
    text_buf[0x00 : 0x00 + len(dll_main)] = dll_main

    # setHistory(msgId, msgType, pName, pText, flags) @ RVA 0x1040: stub returning 1
    set_hist = b"\x55\x89\xe5" + (b"\x90" * 12) + b"\xb8\x01\x00\x00\x00\x5d\xc3"
    text_buf[0x40 : 0x40 + len(set_hist)] = set_hist

    # printEx(msgId, msgType, pName, pText, f1, f2, extra) @ RVA 0x1080:
    # calls setHistory(msgId, msgType, pName, pText, 0) to mimic real resident.dll nesting!
    pe_fn = bytearray(b"\x55\x89\xe5\x6a\x00\xff\x75\x14\xff\x75\x10\xff\x75\x0c\xff\x75\x08")
    call_rva = 0x1080 + len(pe_fn)
    pe_fn += b"\xe8" + struct.pack("<i", 0x1040 - (call_rva + 5))
    pe_fn += b"\x83\xc4\x14\xb8\x01\x00\x00\x00\x5d\xc3"
    text_buf[0x80 : 0x80 + len(pe_fn)] = pe_fn

    # prepareQuestion(idx, pText) @ RVA 0x10E0: stub returning 1
    prep_q = b"\x55\x89\xe5" + (b"\x90" * 12) + b"\xb8\x01\x00\x00\x00\x5d\xc3"
    text_buf[0xE0 : 0xE0 + len(prep_q)] = prep_q

    raw_exports = [
        ("?setHistory@RetouchPrintManager@@QAEXHHPBD0K@Z", 0x1040),
        ("?prepareQuestion@RetouchSystem@@QAEXHPBD@Z", 0x10E0),
    ]
    if include_print_ex:
        raw_exports.append((print_ex_symbol, 0x1080))
    exports = sorted(raw_exports, key=lambda kv: kv[0].encode("ascii"))

    text_vsize = len(text_buf)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")

    rdata_rva = 0x2000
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

    reloc_rva = 0x3000
    reloc_payload = struct.pack("<IIHH", 0x1000, 12, 0, 0)
    reloc_raw = reloc_payload.ljust(0x200, b"\x00")
    size_of_image = 0x4000

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)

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


def test_detects_exhibit_and_avoids_false_positives(tmp_path: Path) -> None:
    expected = EngineProfile(
        "exhibit",
        "ExHIBIT",
        ("exhibit.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Standard ExHIBIT layout: resident.dll + ExHIBIT.ini
    d1 = tmp_path / "exhibit_ini"
    d1.mkdir()
    exe1 = d1 / "game.exe"
    exe1.write_bytes(b"stub")
    (d1 / "resident.dll").write_bytes(b"stub")
    (d1 / "ExHIBIT.ini").write_text("[setting]\nTITLE=Test\n", encoding="utf-8")
    assert detect_engine(exe1) == expected

    # 2. ExHIBIT layout without ExHIBIT.ini: resident.dll + rld/*.rld
    d2 = tmp_path / "exhibit_rld"
    (d2 / "rld").mkdir(parents=True)
    exe2 = d2 / "game.exe"
    exe2.write_bytes(b"stub")
    (d2 / "resident.dll").write_bytes(b"stub")
    (d2 / "rld" / "0000.rld").write_bytes(b"\x00RLD")
    assert detect_engine(exe2) == expected

    # 3. ExHIBIT PE export detection (resident.dll exporting RetouchPrintManager without ini/rld/gyu)
    d3 = tmp_path / "exhibit_pe_export"
    d3.mkdir()
    exe3 = d3 / "game.exe"
    exe3.write_bytes(b"stub")
    res3 = _build_pe32_resident_mock_dll(d3 / "resident.dll")
    assert has_pe_export(res3, {b"?setHistory@RetouchPrintManager@@QAEXHHPBD0K@Z"}) is True
    assert detect_engine(exe3) == expected

    # 4. Unrelated app with a generic resident.dll stub -> NOT exhibit
    d4 = tmp_path / "unrelated_resident"
    d4.mkdir()
    exe4 = d4 / "app.exe"
    exe4.write_bytes(b"stub")
    (d4 / "resident.dll").write_bytes(b"not a pe")
    assert detect_engine(exe4).engine_id != "exhibit"


def test_exhibit_tag_ruby_stripping_and_cp932_speaker_cleaning() -> None:
    assert (
        strip_engine_tags("《地元:じもと》{C:FF0000}──{W:200}久しぶり。{/C}{POS:10:20}", "exhibit")
        == "地元──久しぶり。"
    )
    # Plain guillemets without ':' and non-tag braces must remain intact
    assert strip_engine_tags("《プリンセス》と{普通の括弧}は残す。", "exhibit") == "《プリンセス》と{普通の括弧}は残す。"

    ev = {
        "stream": "exhibit:text",
        "hook": "ExHIBIT",
        "label": "ExHIBIT · Lời thoại (exhibit:text)",
        "speaker": "",
        "speakerHex": "綸".encode("cp932").hex(),
        "rawHex": "「《あんまり:あまり》変わっていないみたいだな」".encode("cp932").hex(),
        "encoding": "cp932",
        "auto_select": True,
        "priority": 100,
    }
    cleaned = clean_hook_event(ev, engine_id="exhibit")
    assert cleaned is not None
    assert cleaned.speaker == "綸"
    assert cleaned.text == "「あんまり変わっていないみたいだな」"
    assert cleaned.priority == 100
    assert cleaned.auto_select is True


def test_exhibit_live_resident_dll_hooks_printex_sethistory_choices_and_late_load_on_ia32(
    tmp_path: Path,
) -> None:
    """Verify exhibit.js on real x86 WoW64 target with late-loaded resident.dll, printEx->setHistory dedup, speakers, ruby, and choices."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x86 ExHIBIT test target")

    dll_path = _build_pe32_resident_mock_dll(tmp_path / "resident.dll", include_print_ex=True)
    dll_escaped = str(dll_path).replace("\\", "\\\\")

    cs_src = f"""
using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

static class ExhibitHost
{{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr LoadLibrary(string path);

    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    static extern IntPtr GetProcAddress(IntPtr hMod, string procName);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int PrintExFn(int msgId, int msgType, IntPtr pName, IntPtr pText, uint f1, uint f2, IntPtr extra);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int PrepareQuestionFn(int idx, IntPtr pText);

    static IntPtr AllocCp932(string s)
    {{
        if (s == null) return IntPtr.Zero;
        byte[] raw = Encoding.GetEncoding(932).GetBytes(s);
        byte[] nul = new byte[raw.Length + 1];
        Array.Copy(raw, nul, raw.Length);
        IntPtr p = Marshal.AllocHGlobal(nul.Length);
        Marshal.Copy(nul, 0, p, nul.Length);
        return p;
    }}

    static void Main()
    {{
        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        // Late-load resident.dll AFTER Frida attached
        IntPtr mod = LoadLibrary("{dll_escaped}");
        if (mod == IntPtr.Zero) throw new Exception("LoadLibrary failed: " + Marshal.GetLastWin32Error());
        var printEx = (PrintExFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "?printEx@RetouchPrintManager@@QAEXHHPBD0KK0@Z"), typeof(PrintExFn));
        var prepQ = (PrepareQuestionFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "?prepareQuestion@RetouchSystem@@QAEXHPBD@Z"), typeof(PrepareQuestionFn));

        // 1. Narration with ruby + control tag (pName = NULL; internally calls setHistory -> must emit ONCE)
        IntPtr t1 = AllocCp932("《地元:じもと》{{C:FF0000}}に来るのも久しぶりだった。{{/C}}");
        printEx(1, 1, IntPtr.Zero, t1, 3, 0, IntPtr.Zero);
        Marshal.FreeHGlobal(t1);
        Thread.Sleep(100);

        // 2. Spoken dialogue with speaker '綸' + immediate duplicate redraw (must dedup!)
        IntPtr n2 = AllocCp932("綸");
        IntPtr t2 = AllocCp932("「あんまり変わっていないみたいだな」");
        printEx(2, 3, n2, t2, 3, 0, IntPtr.Zero);
        printEx(2, 3, n2, t2, 3, 0, IntPtr.Zero);
        Marshal.FreeHGlobal(n2);
        Marshal.FreeHGlobal(t2);
        Thread.Sleep(100);

        // 3. Subsequent narration with empty speaker "" must NOT inherit previous speaker
        IntPtr n3 = AllocCp932("");
        IntPtr t3 = AllocCp932("辺りをぐるりと眺める。");
        printEx(3, 1, n3, t3, 3, 0, IntPtr.Zero);
        Marshal.FreeHGlobal(n3);
        Marshal.FreeHGlobal(t3);
        Thread.Sleep(100);

        // 4. Choice prompt via prepareQuestion -> exhibit:choice (isolated from exhibit:text)
        IntPtr q1 = AllocCp932("駅前を探す");
        prepQ(0, q1);
        Marshal.FreeHGlobal(q1);
        Thread.Sleep(120);

        Console.WriteLine("DONE");
        Console.Out.Flush();
        Console.ReadLine();
    }}
}}
"""
    cs_path = tmp_path / "exhibit_host_x86.cs"
    exe_path = tmp_path / "exhibit_host_x86.exe"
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
            EXHIBIT_JS.read_text(encoding="utf-8"),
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
        time.sleep(0.2)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        primary: list[tuple[str, str]] = []
        choices: list[str] = []
        for ev in captured:
            cleaned = clean_hook_event(ev, engine_id="exhibit")
            assert cleaned is not None
            if ev["stream"] == "exhibit:text":
                assert ev["auto_select"] is True
                assert ev["priority"] == 100
                primary.append((cleaned.speaker, cleaned.text))
            elif ev["stream"] == "exhibit:choice":
                assert ev["auto_select"] is False
                assert ev["priority"] == 85
                choices.append(cleaned.text)
            else:
                pytest.fail(f"Unexpected stream: {ev}")

        assert primary == [
            ("", "地元に来るのも久しぶりだった。"),
            ("綸", "「あんまり変わっていないみたいだな」"),
            ("", "辺りをぐるりと眺める。"),
        ]
        assert choices == ["駅前を探す"]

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


def test_exhibit_live_sethistory_fallback_on_ia32_when_printex_absent(tmp_path: Path) -> None:
    """When a build lacks printEx, exhibit.js falls back cleanly to RetouchPrintManager::setHistory."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x86 ExHIBIT fallback test")

    dll_path = _build_pe32_resident_mock_dll(tmp_path / "resident.dll", include_print_ex=False)
    dll_escaped = str(dll_path).replace("\\", "\\\\")

    cs_src = f"""
using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

static class ExhibitFallbackHost
{{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr LoadLibrary(string path);

    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    static extern IntPtr GetProcAddress(IntPtr hMod, string procName);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int SetHistoryFn(int msgId, int msgType, IntPtr pName, IntPtr pText, uint flags);

    static IntPtr AllocCp932(string s)
    {{
        if (s == null) return IntPtr.Zero;
        byte[] raw = Encoding.GetEncoding(932).GetBytes(s);
        byte[] nul = new byte[raw.Length + 1];
        Array.Copy(raw, nul, raw.Length);
        IntPtr p = Marshal.AllocHGlobal(nul.Length);
        Marshal.Copy(nul, 0, p, nul.Length);
        return p;
    }}

    static void Main()
    {{
        IntPtr mod = LoadLibrary("{dll_escaped}");
        if (mod == IntPtr.Zero) throw new Exception("LoadLibrary failed: " + Marshal.GetLastWin32Error());
        var setHist = (SetHistoryFn)Marshal.GetDelegateForFunctionPointer(
            GetProcAddress(mod, "?setHistory@RetouchPrintManager@@QAEXHHPBD0K@Z"), typeof(SetHistoryFn));

        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        IntPtr n1 = AllocCp932("莉瀬");
        IntPtr t1 = AllocCp932("「お帰りなさい」");
        setHist(1, 3, n1, t1, 0);
        Marshal.FreeHGlobal(n1);
        Marshal.FreeHGlobal(t1);
        Thread.Sleep(120);

        Console.WriteLine("DONE");
        Console.Out.Flush();
        Console.ReadLine();
    }}
}}
"""
    cs_path = tmp_path / "exhibit_fallback_x86.cs"
    exe_path = tmp_path / "exhibit_fallback_x86.exe"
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
            EXHIBIT_JS.read_text(encoding="utf-8"),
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
        assert _wait_for_count(events, lock, 1, timeout=3.0)
        time.sleep(0.15)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        assert len(captured) == 1
        ev = captured[0]
        cleaned = clean_hook_event(ev, engine_id="exhibit")
        assert cleaned is not None
        assert ev["stream"] == "exhibit:text"
        assert ev["auto_select"] is True
        assert ev["priority"] == 98
        assert cleaned.speaker == "莉瀬"
        assert cleaned.text == "「お帰りなさい」"

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        time.sleep(0.3)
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


_ENGINE_DIR = ROOT_DIR / "tests" / "engine"
_PE2011_DIR = _ENGINE_DIR / "PrincessEvangile_web_trial"
_NATSUNO2014_EXE = _ENGINE_DIR / "natsuno_trial" / "夏の色のノスタルジア体験版" / "natsuno_trial.exe"
_YUNAGISO2022_EXE = _ENGINE_DIR / "Yunagiso_trial" / "夕凪荘のＳ級の彼女たち（体験版）" / "Yunagiso_trial.exe"


@pytest.mark.skipif(not _PE2011_DIR.is_dir(), reason="Local Princess Evangile 2011 ExHIBIT sample not present")
def test_detects_local_princess_evangile_2011_exhibit_sample() -> None:
    sub = next(p for p in _PE2011_DIR.iterdir() if p.is_dir())
    exe = next(p for p in sub.glob("*.exe") if p.name.lower() != "acmp.exe")
    assert detect_engine(exe) == EngineProfile(
        "exhibit",
        "ExHIBIT",
        ("exhibit.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    assert has_pe_export(sub / "resident.dll", {b"?printEx@RetouchPrintManager@@QAEXHHPBD0KK@Z"}) is True


@pytest.mark.skipif(not _NATSUNO2014_EXE.is_file(), reason="Local Natsuno 2014 ExHIBIT sample not present")
def test_detects_local_natsuno_2014_exhibit_sample() -> None:
    assert detect_engine(_NATSUNO2014_EXE) == EngineProfile(
        "exhibit",
        "ExHIBIT",
        ("exhibit.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    assert has_pe_export(_NATSUNO2014_EXE.parent / "resident.dll", {b"?printEx@RetouchPrintManager@@QAEXHHPBD0KK@Z"}) is True


@pytest.mark.skipif(not _YUNAGISO2022_EXE.is_file(), reason="Local Yunagiso 2022 ExHIBIT sample not present")
def test_detects_local_yunagiso_2022_exhibit_sample() -> None:
    assert detect_engine(_YUNAGISO2022_EXE) == EngineProfile(
        "exhibit",
        "ExHIBIT",
        ("exhibit.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
    assert has_pe_export(_YUNAGISO2022_EXE.parent / "resident.dll", {b"?printEx@RetouchPrintManager@@QAEXHHPBD0KK0@Z"}) is True
