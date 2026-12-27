"""Tests for AdvHD / WillPlus detection, tag/ruby cleaning, and Frida 17 hooks."""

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
from core.hook.dotnet_probe import find_csc_compiler
from core.hook.text_cleaner import clean_hook_event, strip_engine_tags

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
ADVHD_JS = SCRIPTS_DIR / "advhd.js"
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


def _build_advhd_v2_arc(path: Path, entries: list[tuple[str, bytes]]) -> Path:
    """Build a minimal structurally valid AdvHD v2 .arc archive (UTF-16LE index)."""
    idx_blob = bytearray()
    data_blob = bytearray()
    offset = 0
    for name, payload in entries:
        idx_blob.extend(struct.pack("<II", len(payload), offset))
        idx_blob.extend(name.encode("utf-16-le") + b"\x00\x00")
        data_blob.extend(payload)
        offset += len(payload)
    header = struct.pack("<II", len(entries), len(idx_blob))
    path.write_bytes(header + bytes(idx_blob) + bytes(data_blob))
    return path


def test_detects_advhd_and_avoids_bgi_majiro_arc_collisions(tmp_path: Path) -> None:
    expected = EngineProfile(
        "advhd",
        "AdvHD / WillPlus",
        ("advhd.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # 1. Standard AdvHD.exe
    d1 = tmp_path / "advhd_exe"
    d1.mkdir()
    exe1 = d1 / "AdvHD.exe"
    exe1.write_bytes(b"stub")
    assert detect_engine(exe1) == expected

    # 2. Renamed executable with AdvHDLang.dll
    d2 = tmp_path / "advhd_lang_dll"
    d2.mkdir()
    exe2 = d2 / "game.exe"
    exe2.write_bytes(b"stub")
    (d2 / "AdvHDLang.dll").write_bytes(b"stub")
    assert detect_engine(exe2) == expected

    # 3. Renamed executable with structurally valid AdvHD v2 Rio.arc (.ws2 UTF-16LE index)
    d3 = tmp_path / "advhd_v2_arc"
    d3.mkdir()
    exe3 = d3 / "RenamedGame.exe"
    exe3.write_bytes(b"stub")
    _build_advhd_v2_arc(d3 / "Rio.arc", [("co_01.ws2", b"\x01\x02\x03\x04")])
    assert detect_engine(exe3) == expected

    # 4. Competing BGI .arc (PackFile / BURIKO ARC20) must NOT match advhd
    d4 = tmp_path / "bgi_arc"
    d4.mkdir()
    exe4 = d4 / "BGI.exe"
    exe4.write_bytes(b"stub")
    (d4 / "Rio.arc").write_bytes(b"PackFile    " + b"\x00" * 64)
    (d4 / "Chip1.arc").write_bytes(b"BURIKO ARC20" + b"\x00" * 64)
    assert detect_engine(exe4).engine_id != "advhd"

    # 5. Competing Majiro .arc (MajiroArcV3.000) must NOT match advhd
    d5 = tmp_path / "majiro_arc"
    d5.mkdir()
    exe5 = d5 / "game.exe"
    exe5.write_bytes(b"stub")
    (d5 / "Rio.arc").write_bytes(b"MajiroArcV3.000\x00" + b"\x00" * 64)
    assert detect_engine(exe5).engine_id != "advhd"


def test_advhd_tag_ruby_bouten_stripping_and_cp932_speaker_cleaning() -> None:
    assert (
        strip_engine_tags(
            "{瀟洒:しょうしゃ}な建物と{ここ;・}の間。%XS12「……はい」%XE%K%P",
            "advhd",
        )
        == "瀟洒な建物とここの間。「……はい」"
    )
    # Literal \n and %N convert to newline; plain {braces} and percentages stay intact
    assert (
        strip_engine_tags(
            "「達成率は50%です。\\n100%Pureと{普通の括弧}を残す」%N次の行%K%P",
            "advhd",
        )
        == "「達成率は50%です。\n100%Pureと{普通の括弧}を残す」\n次の行"
    )

    ev = {
        "stream": "advhd:text",
        "hook": "AdvHD",
        "label": "AdvHD · Lời thoại (advhd:text)",
        "speaker": "",
        "speakerHex": "%LF直人".encode("cp932").hex(),
        "rawHex": "「{千原:ちはら}くん、お待たせ！」%K%P".encode("cp932").hex(),
        "encoding": "cp932",
        "auto_select": True,
        "priority": 100,
    }
    cleaned = clean_hook_event(ev, engine_id="advhd")
    assert cleaned is not None
    assert cleaned.speaker == "直人"
    assert cleaned.text == "「千原くん、お待たせ！」"
    assert cleaned.priority == 100
    assert cleaned.auto_select is True


def test_advhd_live_multibyte_preload_suppression_and_speakers_on_ia32(
    tmp_path: Path,
) -> None:
    """Verify Branch B on real x86 WoW64: preload bursts suppressed, live displays emit cleanly with speakers & ruby."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x86 AdvHD MultiByte test")

    # Separate C# methods (NoInlining) ensure PreloadScene vs DisplayLine have distinct x86 return stacks,
    # mirroring real AdvHD 1.5/1.9 where scene preload bursts share a different caller frame than live display.
    cs_src = r"""
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

static class AdvHdMbHost
{
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern int MultiByteToWideChar(
        uint codePage, uint flags, IntPtr src, int cbMultiByte, IntPtr dst, int cchWideChar);

    [MethodImpl(MethodImplOptions.NoInlining)]
    static void ConvertCp932(string s)
    {
        byte[] raw = Encoding.GetEncoding(932).GetBytes(s);
        byte[] nul = new byte[raw.Length + 1];
        Array.Copy(raw, nul, raw.Length);
        IntPtr src = Marshal.AllocHGlobal(nul.Length);
        IntPtr dst = Marshal.AllocHGlobal(512);
        try
        {
            Marshal.Copy(nul, 0, src, nul.Length);
            // Size query (cchWideChar = 0) + actual conversion (cchWideChar = 256)
            MultiByteToWideChar(932, 0, src, -1, IntPtr.Zero, 0);
            MultiByteToWideChar(932, 0, src, -1, dst, 256);
        }
        finally
        {
            Marshal.FreeHGlobal(src);
            Marshal.FreeHGlobal(dst);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static void PreloadScene(string[] lines)
    {
        for (int i = 0; i < lines.Length; i++)
        {
            ConvertCp932(lines[i]);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static void DisplayLine(string speaker, string text)
    {
        if (speaker != null)
        {
            ConvertCp932(speaker);
        }
        ConvertCp932("ＭＳ ゴシック");
        ConvertCp932(text);
        ConvertCp932(text); // Simulate AdvHD 1.9 dual conversion for the same displayed line
    }

    static void Main()
    {
        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        // 1. Preload burst of 3 upcoming lines -> MUST NOT emit any of them!
        PreloadScene(new[] {
            "%LF？？？",
            "「ちょっとそこのあなた、待ちなさぁ～～い！」%K%P",
            "%LF直人",
            "「だ、誰がヘンタイだよ！」%K%P",
            "{瀟洒:しょうしゃ}な建物と建物の間を、駆け抜ける。%K%P",
        });
        Thread.Sleep(220);

        // 2. Display Line 1 (speaker '？？？')
        DisplayLine("%LF？？？", "「ちょっとそこのあなた、待ちなさぁ～～い！」%K%P");
        Thread.Sleep(180);

        // 3. Display Line 2 (speaker '直人')
        DisplayLine("%LF直人", "「だ、誰がヘンタイだよ！」%K%P");
        Thread.Sleep(180);

        // 4. Subsequent 1-line preload from the ALREADY-learned PreloadScene caller -> MUST still be suppressed!
        PreloadScene(new[] {
            "%LC静香",
            "「影のように」%P",
        });
        Thread.Sleep(180);

        // 5. Display Line 3 (narration with ruby, NO speaker -> must NOT inherit '直人')
        DisplayLine(null, "{瀟洒:しょうしゃ}な建物と建物の間を、駆け抜ける。%K%P");
        Thread.Sleep(220);

        Console.WriteLine("DONE");
        Console.Out.Flush();
        Console.ReadLine();
    }
}
"""
    cs_path = tmp_path / "advhd_mb_x86.cs"
    exe_path = tmp_path / "AdvHD.exe"
    cs_path.write_text(cs_src, encoding="utf-8")
    comp = subprocess.run(
        [str(csc), "/nologo", "/optimize-", "/target:exe", "/platform:x86", f"/out:{exe_path}", str(cs_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert comp.returncode == 0, f"csc x86 compile failed: {comp.stdout}\n{comp.stderr}"

    bundle_src = "\n".join(
        [
            RUNTIME_JS.read_text(encoding="utf-8"),
            ADVHD_JS.read_text(encoding="utf-8"),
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
        assert _wait_for_count(events, lock, 3, timeout=3.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        primary: list[tuple[str, str]] = []
        for ev in captured:
            cleaned = clean_hook_event(ev, engine_id="advhd")
            assert cleaned is not None
            assert ev["stream"] == "advhd:text"
            assert ev["auto_select"] is True
            assert ev["priority"] == 100
            primary.append((cleaned.speaker, cleaned.text))

        assert primary == [
            ("？？？", "「ちょっとそこのあなた、待ちなさぁ～～い！」"),
            ("直人", "「だ、誰がヘンタイだよ！」"),
            ("", "瀟洒な建物と建物の間を、駆け抜ける。"),
        ]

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


def test_advhd_live_directwrite_com_vtable_ruby_and_speakers_on_x64(
    tmp_path: Path,
) -> None:
    """Verify Branch A on real Windows dwrite.dll (x64): full sentences, speaker nameplate (220x30), ruby/bouten filtered by fontSize."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x64 DirectWrite AdvHD test")

    cs_src = r"""
using System;
using System.Runtime.InteropServices;
using System.Threading;

static class AdvHdDWriteHost
{
    [DllImport("dwrite.dll", ExactSpelling = true)]
    static extern int DWriteCreateFactory(int factoryType, ref Guid iid, out IntPtr factory);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    delegate int CreateTextFormatFn(
        IntPtr self,
        [MarshalAs(UnmanagedType.LPWStr)] string fontFamilyName,
        IntPtr fontCollection,
        int fontWeight,
        int fontStyle,
        int fontStretch,
        float fontSize,
        [MarshalAs(UnmanagedType.LPWStr)] string localeName,
        out IntPtr textFormat);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    delegate int CreateTextLayoutFn(
        IntPtr self,
        [MarshalAs(UnmanagedType.LPWStr)] string text,
        uint stringLength,
        IntPtr textFormat,
        float maxWidth,
        float maxHeight,
        out IntPtr textLayout);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    delegate uint ReleaseFn(IntPtr self);

    static void Release(IntPtr obj)
    {
        if (obj == IntPtr.Zero) return;
        IntPtr vt = Marshal.ReadIntPtr(obj);
        var rel = (ReleaseFn)Marshal.GetDelegateForFunctionPointer(
            Marshal.ReadIntPtr(vt, 2 * IntPtr.Size), typeof(ReleaseFn));
        rel(obj);
    }

    static void Main()
    {
        Guid iid = new Guid("b859ee5a-d838-4b5b-a2e8-1adc7d93db48");
        IntPtr fac;
        int hr = DWriteCreateFactory(0, ref iid, out fac);
        if (hr != 0 || fac == IntPtr.Zero) throw new Exception("DWriteCreateFactory failed: " + hr);

        IntPtr vt = Marshal.ReadIntPtr(fac);
        var createFmt = (CreateTextFormatFn)Marshal.GetDelegateForFunctionPointer(
            Marshal.ReadIntPtr(vt, 15 * IntPtr.Size), typeof(CreateTextFormatFn));
        var createLayout = (CreateTextLayoutFn)Marshal.GetDelegateForFunctionPointer(
            Marshal.ReadIntPtr(vt, 18 * IntPtr.Size), typeof(CreateTextLayoutFn));

        IntPtr fmtMain, fmtRuby;
        hr = createFmt(fac, "Segoe UI", IntPtr.Zero, 400, 0, 5, 21.0f, "ja-jp", out fmtMain);
        if (hr != 0) throw new Exception("CreateTextFormat main failed: " + hr);
        hr = createFmt(fac, "Segoe UI", IntPtr.Zero, 400, 0, 5, 8.0f, "ja-jp", out fmtRuby);
        if (hr != 0) throw new Exception("CreateTextFormat ruby failed: " + hr);

        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        IntPtr lay;
        // 1. Empty box + narration with ruby (fontSize 8 must be filtered!)
        createLayout(fac, "", 0, fmtMain, 800f, 559f, out lay); Release(lay);
        string s1 = "見上げた空の、腸をぶちまけたような鮮やかさ。";
        createLayout(fac, s1, (uint)s1.Length, fmtMain, 800f, 559f, out lay); Release(lay);
        string r1 = "はらわた";
        createLayout(fac, r1, (uint)r1.Length, fmtRuby, 800f, 559f, out lay); Release(lay);
        Thread.Sleep(120);

        // 2. Speaker nameplate (220x30) + spoken dialogue (800x100) + bouten ruby (fontSize 8)
        string spk = "ミカ";
        createLayout(fac, spk, (uint)spk.Length, fmtMain, 220f, 30f, out lay); Release(lay);
        string s2 = "「―――監獄都市、ソルム・バスティード」";
        createLayout(fac, s2, (uint)s2.Length, fmtMain, 800f, 100f, out lay); Release(lay);
        string b1 = "・";
        createLayout(fac, b1, (uint)b1.Length, fmtRuby, 16f, 100f, out lay); Release(lay);
        Thread.Sleep(120);

        // 3. Subsequent narration (800x100) without speaker box -> must reset speaker to ""
        string s3 = "そのように呼ばれている場所にやって来た。";
        createLayout(fac, s3, (uint)s3.Length, fmtMain, 800f, 100f, out lay); Release(lay);
        Thread.Sleep(150);

        Release(fmtRuby);
        Release(fmtMain);
        Release(fac);

        Console.WriteLine("DONE");
        Console.Out.Flush();
        Console.ReadLine();
    }
}
"""
    cs_path = tmp_path / "advhd_dwrite_x64.cs"
    exe_path = tmp_path / "AdvHD.exe"
    cs_path.write_text(cs_src, encoding="utf-8")
    comp = subprocess.run(
        [str(csc), "/nologo", "/optimize+", "/target:exe", "/platform:x64", f"/out:{exe_path}", str(cs_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert comp.returncode == 0, f"csc x64 compile failed: {comp.stdout}\n{comp.stderr}"

    bundle_src = "\n".join(
        [
            RUNTIME_JS.read_text(encoding="utf-8"),
            ADVHD_JS.read_text(encoding="utf-8"),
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
        assert _wait_for_count(events, lock, 3, timeout=3.0)
        time.sleep(0.2)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            captured = list(events)

        primary: list[tuple[str, str]] = []
        for ev in captured:
            cleaned = clean_hook_event(ev, engine_id="advhd")
            assert cleaned is not None
            assert ev["stream"] == "advhd:text"
            assert ev["auto_select"] is True
            assert ev["priority"] == 100
            primary.append((cleaned.speaker, cleaned.text))

        assert primary == [
            ("", "見上げた空の、腸をぶちまけたような鮮やかさ。"),
            ("ミカ", "「―――監獄都市、ソルム・バスティード」"),
            ("", "そのように呼ばれている場所にやって来た。"),
        ]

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
_OTOIRO_EXE = _ENGINE_DIR / "otoiro_trial" / "AdvHD.exe"
_SIKUEJI_EXE = _ENGINE_DIR / "sikueji_trial" / "AdvHD.exe"
_TENGOKU_EXE = _ENGINE_DIR / "TengokunoVinea_trial" / "【天獄のヴィネア Trial Edition】" / "AdvHD.exe"


@pytest.mark.skipif(not _OTOIRO_EXE.is_file(), reason="Local otoiro 1.5.1.0 AdvHD sample not present")
def test_detects_local_otoiro_151_advhd_sample() -> None:
    assert detect_engine(_OTOIRO_EXE) == EngineProfile(
        "advhd",
        "AdvHD / WillPlus",
        ("advhd.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


@pytest.mark.skipif(not _SIKUEJI_EXE.is_file(), reason="Local sikueji 1.9.8.0 AdvHD sample not present")
def test_detects_local_sikueji_198_advhd_sample() -> None:
    assert detect_engine(_SIKUEJI_EXE) == EngineProfile(
        "advhd",
        "AdvHD / WillPlus",
        ("advhd.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


@pytest.mark.skipif(not _TENGOKU_EXE.is_file(), reason="Local tengoku 2.2.1.0 AdvHD sample not present")
def test_detects_local_tengoku_221_advhd_sample() -> None:
    assert detect_engine(_TENGOKU_EXE) == EngineProfile(
        "advhd",
        "AdvHD / WillPlus",
        ("advhd.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )
