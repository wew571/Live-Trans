from __future__ import annotations

import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import frida
import pytest

from core.hook.dotnet_probe import find_csc_compiler
from core.hook.text_cleaner import clean_hook_event

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
WIN32_GDI_JS = SCRIPTS_DIR / "win32_gdi.js"


def _strip_js_comments(source: str) -> str:
    # Remove block comments and line comments while keeping string literals intact.
    pattern = re.compile(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\r\n]*)"""
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", source)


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


def test_scripts_contain_no_removed_frida17_static_apis() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert WIN32_GDI_JS.is_file(), f"Missing {WIN32_GDI_JS}"

    js_files = sorted(SCRIPTS_DIR.glob("*.js"))
    assert RUNTIME_JS in js_files
    assert WIN32_GDI_JS in js_files

    forbidden_patterns = [
        ("Module.findExportByName(non-null, ...)", re.compile(r"\bModule\.findExportByName\s*\(\s*(?!null\b)")),
        ("Module.getExportByName(...)", re.compile(r"\bModule\.getExportByName\s*\(")),
        ("Module.findBaseAddress(...)", re.compile(r"\bModule\.findBaseAddress\s*\(")),
        ("Module.getBaseAddress(...)", re.compile(r"\bModule\.getBaseAddress\s*\(")),
        ("Memory.read*(...)", re.compile(r"\bMemory\.read\w*\s*\(")),
    ]

    for js_path in js_files:
        raw = js_path.read_text(encoding="utf-8")
        assert raw.strip(), f"Empty script: {js_path}"
        cleaned = _strip_js_comments(raw)
        for label, regex in forbidden_patterns:
            match = regex.search(cleaned)
            assert match is None, f"Forbidden Frida <17 API {label} found in {js_path.name}: {match.group(0)!r}"


def test_runtime_coalesces_both_cumulative_prefixes_and_disjoint_glyphs() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    runtime_src = RUNTIME_JS.read_text(encoding="utf-8")

    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('READY\\n'); sys.stdout.flush(); sys.stdin.readline()",
        ],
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

        def on_message(message: dict[str, Any], _data: Any) -> None:
            if message.get("type") == "send":
                payload = message.get("payload")
                if isinstance(payload, dict) and payload.get("type") == "text_event":
                    with lock:
                        events.append(payload)
            elif message.get("type") == "error":
                with lock:
                    errors.append(message)

        session = frida.attach(child.pid)
        script = session.create_script(runtime_src)
        script.on("message", on_message)
        script.load()

        # (a) Cumulative prefix redraws: "あ" -> "あい" -> "あいう" within <40ms
        for prefix in ("あ", "あい", "あいう"):
            script.exports_sync.test_emit(
                {
                    "stream": "test:prefix",
                    "hook": "TestHook",
                    "text": prefix,
                    "flushMs": 55,
                    "autoSelect": True,
                    "priority": 100,
                }
            )
            time.sleep(0.005)

        assert _wait_for_count(events, lock, 1, timeout=2.0)

        # (b) Disjoint single-glyph emissions: "こ", "ん", "に", "ち", "は" within <40ms
        for glyph in ("こ", "ん", "に", "ち", "は"):
            script.exports_sync.test_emit(
                {
                    "stream": "test:glyphs",
                    "hook": "TestGlyph",
                    "text": glyph,
                    "flushMs": 55,
                    "auto_select": False,
                }
            )
            time.sleep(0.004)

        assert _wait_for_count(events, lock, 2, timeout=2.0)
        time.sleep(0.10)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 2, f"Expected 2 coalesced events, got {events}"
            first, second = events

        assert first["stream"] == "test:prefix"
        assert first["text"] == "あいう"
        assert first["auto_select"] is True
        assert first["priority"] == 100

        assert second["stream"] == "test:glyphs"
        assert second["text"] == "こんにちは"
        assert second["auto_select"] is False

        # Explicit line boundaries and choice identities survive the legacy buffer.
        turns = [
            ("Please", {"role": "dialogue", "id": "a", "index": 0, "count": 2}),
            ("wait", {"role": "dialogue", "id": "a", "index": 1, "count": 2}),
            ("Go", {"role": "choice", "id": "b"}),
            ("Go", {"role": "choice", "id": "c"}),
        ]
        for text, turn in turns:
            script.exports_sync.test_emit(
                {"stream": "test:turns", "text": text, "turn": turn, "flushMs": 55}
            )
        assert _wait_for_count(events, lock, 6, timeout=2.0)
        with lock:
            assert not errors
            assert [(event["text"], event["turn"]) for event in events[2:]] == turns

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        child.stdin.write("DONE\n")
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


def test_win32_gdi_cmodule_captures_60fps_textoutw_exactly_once_and_preserves_rva_stream_id() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert WIN32_GDI_JS.is_file(), f"Missing {WIN32_GDI_JS}"
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WIN32_GDI_JS.read_text(encoding="utf-8")

    child_script = """
import ctypes
from ctypes import wintypes
import sys
import time

gdi32 = ctypes.windll.gdi32
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.TextOutW.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int]
gdi32.TextOutW.restype = wintypes.BOOL

hdc = gdi32.CreateCompatibleDC(0)
assert hdc

def emit_text(line: str, repeats: int) -> None:
    for _ in range(repeats):
        gdi32.TextOutW(hdc, 0, 0, line, len(line))
        time.sleep(0.016)

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

emit_text("「テスト成功！」", 30)
emit_text("「二行目です。」", 20)

sys.stdout.write("BATCH_DONE\\n")
sys.stdout.flush()
sys.stdin.readline()

for _ in range(5):
    gdi32.TextOutW(hdc, 0, 0, "「解除後も正常」", 8)

gdi32.DeleteDC(hdc)
sys.stdout.write("ALIVE_OK\\n")
sys.stdout.flush()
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

        def on_message(message: dict[str, Any], _data: Any) -> None:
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
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 2, timeout=2.0)
        # Wait past GDI 135ms debounce window to ensure no trailing duplicate events fire.
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 2, f"Expected exactly 2 events from 50 60FPS calls, got {len(events)}: {events}"
            ev1, ev2 = events

        assert [ev1["text"], ev2["text"]] == ["「テスト成功！」", "「二行目です。」"]
        stream_re = re.compile(r"^gdi:TextOutW\|.+\+0x[0-9a-f]+$")
        assert stream_re.match(ev1["stream"]), f"Invalid stream RVA format: {ev1['stream']!r}"
        assert ev1["stream"] == ev2["stream"], f"Expected stable stream ID across lines: {ev1['stream']} vs {ev2['stream']}"
        assert ev1["hook"] == "GDI:TextOutW"
        assert ev1["auto_select"] is False

        # Clean teardown: child must stay alive and execute subsequent TextOutW calls without crashing.
        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None

        assert child.poll() is None, "Child process terminated unexpectedly during Frida detach"
        child.stdin.write("AFTER_DETACH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "ALIVE_OK"
        assert child.wait(timeout=15.0) == 0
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


def test_win32_gdi_captures_ansi_cp932_raw_hex_drawtextw_nul_terminated_and_skips_glyph_index() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert WIN32_GDI_JS.is_file(), f"Missing {WIN32_GDI_JS}"
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WIN32_GDI_JS.read_text(encoding="utf-8")

    child_script = """
import ctypes
from ctypes import wintypes
import sys
import time

class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

class FIXED(ctypes.Structure):
    _fields_ = [("fract", wintypes.WORD), ("value", ctypes.c_short)]

class MAT2(ctypes.Structure):
    _fields_ = [("eM11", FIXED), ("eM12", FIXED), ("eM21", FIXED), ("eM22", FIXED)]

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

class GLYPHMETRICS(ctypes.Structure):
    _fields_ = [
        ("gmBlackBoxX", wintypes.UINT),
        ("gmBlackBoxY", wintypes.UINT),
        ("gmptGlyphOrigin", POINT),
        ("gmCellIncX", ctypes.c_short),
        ("gmCellIncY", ctypes.c_short),
    ]

gdi32 = ctypes.windll.gdi32
user32 = ctypes.windll.user32
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.TextOutA.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCSTR, ctypes.c_int]
gdi32.TextOutA.restype = wintypes.BOOL
gdi32.ExtTextOutW.argtypes = [
    wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.UINT,
    ctypes.c_void_p, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_void_p,
]
gdi32.ExtTextOutW.restype = wintypes.BOOL
gdi32.GetGlyphOutlineW.argtypes = [
    wintypes.HDC, wintypes.UINT, wintypes.UINT,
    ctypes.POINTER(GLYPHMETRICS), wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(MAT2),
]
gdi32.GetGlyphOutlineW.restype = wintypes.DWORD
user32.DrawTextW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(RECT), wintypes.UINT]
user32.DrawTextW.restype = ctypes.c_int

hdc = gdi32.CreateCompatibleDC(0)
gm = GLYPHMETRICS()
mat = MAT2(FIXED(0, 1), FIXED(0, 0), FIXED(0, 0), FIXED(0, 1))
glyph_buf = ctypes.create_string_buffer(256)
sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# 1. ExtTextOutW with ETO_GLYPH_INDEX (0x0010) must be ignored
gdi32.ExtTextOutW(hdc, 0, 0, 0x0010, None, "IGNORE_ME", 9, None)

# 2. TextOutA with CP932 Shift-JIS bytes redrawn 10 times at 60 FPS
sjis = "高性能ですから！".encode("cp932")
for _ in range(10):
    gdi32.TextOutA(hdc, 0, 0, sjis, len(sjis))
    time.sleep(0.016)

# 3. DrawTextW with cchText = -1 (NUL-terminated)
rc = RECT(0, 0, 300, 80)
user32.DrawTextW(hdc, "「描画テスト」", -1, ctypes.byref(rc), 0)

# 4. GetGlyphOutlineW: skip GGO_GLYPH_INDEX (0x0080) & GGO_METRICS (0), coalesce "おはお" across 10 frames
gdi32.GetGlyphOutlineW(hdc, ord("X"), 0x0080, ctypes.byref(gm), 256, glyph_buf, ctypes.byref(mat))
gdi32.GetGlyphOutlineW(hdc, ord("Y"), 0, ctypes.byref(gm), 0, None, ctypes.byref(mat))
for _ in range(10):
    for ch in "おはお":
        gdi32.GetGlyphOutlineW(hdc, ord(ch), 6, ctypes.byref(gm), 256, glyph_buf, ctypes.byref(mat))
    time.sleep(0.016)

sys.stdout.write("DONE\\n")
sys.stdout.flush()
sys.stdin.readline()
gdi32.DeleteDC(hdc)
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

        def on_message(message: dict[str, Any], _data: Any) -> None:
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
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "DONE"
        assert _wait_for_count(events, lock, 3, timeout=2.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 3, f"Expected 3 events (TextOutA + DrawTextW + GetGlyphOutlineW), got {events}"

        by_hook = {ev["hook"]: ev for ev in events}
        assert "GDI:ExtTextOutW" not in by_hook, f"ETO_GLYPH_INDEX should be skipped: {events}"
        assert "GDI:TextOutA" in by_hook
        assert "GDI:DrawTextW" in by_hook
        assert "GDI:GetGlyphOutlineW" in by_hook

        ansi_ev = by_hook["GDI:TextOutA"]
        assert ansi_ev["text"] is None
        assert ansi_ev["encoding"] == "cp932"
        assert bytes.fromhex(ansi_ev["rawHex"]).decode("cp932") == "高性能ですから！"

        draw_ev = by_hook["GDI:DrawTextW"]
        assert draw_ev["text"] == "「描画テスト」"
        assert re.match(r"^gdi:DrawTextW\|.+\+0x[0-9a-f]+$", draw_ev["stream"])

        glyph_ev = by_hook["GDI:GetGlyphOutlineW"]
        assert glyph_ev["text"] == "おはお"
        assert re.match(r"^gdi:GetGlyphOutlineW\|.+\+0x[0-9a-f]+$", glyph_ev["stream"])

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


def test_win32_gdi_kerning_single_char_textout_preserves_repeated_characters_at_60fps() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert WIN32_GDI_JS.is_file(), f"Missing {WIN32_GDI_JS}"
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WIN32_GDI_JS.read_text(encoding="utf-8")

    child_script = """
import ctypes
from ctypes import wintypes
import sys
import time

gdi32 = ctypes.windll.gdi32
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.TextOutW.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int]
gdi32.TextOutW.restype = wintypes.BOOL
gdi32.TextOutA.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCSTR, ctypes.c_int]
gdi32.TextOutA.restype = wintypes.BOOL

hdc = gdi32.CreateCompatibleDC(0)
sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# 1. TextOutW 1-char kerning loop for "いいえ" ("い", "い", "え") redrawn across 15 60FPS frames
for _ in range(15):
    for idx, ch in enumerate("いいえ"):
        gdi32.TextOutW(hdc, idx * 16, 0, ch, 1)
    time.sleep(0.016)

# 2. TextOutA 1-DBCS-char kerning loop for CP932 "ここだ" redrawn across 15 60FPS frames
cp932_chars = [ch.encode("cp932") for ch in "ここだ"]
for _ in range(15):
    for idx, raw_ch in enumerate(cp932_chars):
        gdi32.TextOutA(hdc, idx * 16, 20, raw_ch, len(raw_ch))
    time.sleep(0.016)

sys.stdout.write("DONE\\n")
sys.stdout.flush()
sys.stdin.readline()
gdi32.DeleteDC(hdc)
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

        def on_message(message: dict[str, Any], _data: Any) -> None:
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
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "DONE"
        assert _wait_for_count(events, lock, 2, timeout=2.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 2, f"Expected 2 coalesced kerning events, got {events}"

        by_hook = {ev["hook"]: ev for ev in events}
        assert by_hook["GDI:TextOutW"]["text"] == "いいえ"
        assert bytes.fromhex(by_hook["GDI:TextOutA"]["rawHex"]).decode("cp932") == "ここだ"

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


def test_win32_gdi_getglyphoutline_3stage_probe_and_fetch_does_not_triple_characters() -> None:
    assert RUNTIME_JS.is_file(), f"Missing {RUNTIME_JS}"
    assert WIN32_GDI_JS.is_file(), f"Missing {WIN32_GDI_JS}"
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WIN32_GDI_JS.read_text(encoding="utf-8")

    child_script = """
import ctypes
from ctypes import wintypes
import sys
import time

class FIXED(ctypes.Structure):
    _fields_ = [("fract", wintypes.WORD), ("value", wintypes.short if hasattr(wintypes, "short") else ctypes.c_short)]

class MAT2(ctypes.Structure):
    _fields_ = [("eM11", FIXED), ("eM12", FIXED), ("eM21", FIXED), ("eM22", FIXED)]

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

class GLYPHMETRICS(ctypes.Structure):
    _fields_ = [
        ("gmBlackBoxX", wintypes.UINT),
        ("gmBlackBoxY", wintypes.UINT),
        ("gmptGlyphOrigin", POINT),
        ("gmCellIncX", ctypes.c_short),
        ("gmCellIncY", ctypes.c_short),
    ]

gdi32 = ctypes.windll.gdi32
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.GetGlyphOutlineW.argtypes = [
    wintypes.HDC, wintypes.UINT, wintypes.UINT,
    ctypes.POINTER(GLYPHMETRICS), wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(MAT2),
]
gdi32.GetGlyphOutlineW.restype = wintypes.DWORD

hdc = gdi32.CreateCompatibleDC(0)
gm = GLYPHMETRICS()
mat = MAT2(FIXED(0, 1), FIXED(0, 0), FIXED(0, 0), FIXED(0, 1))
glyph_buf = ctypes.create_string_buffer(256)

def render_char_3stage(code: int) -> None:
    # Stage 0: GGO_METRICS (0)
    gdi32.GetGlyphOutlineW(hdc, code, 0, ctypes.byref(gm), 0, None, ctypes.byref(mat))
    # Stage 1: GGO_GRAY8_BITMAP (6) buffer-size probe (cjBuffer=0, pvBuffer=NULL)
    gdi32.GetGlyphOutlineW(hdc, code, 6, ctypes.byref(gm), 0, None, ctypes.byref(mat))
    # Stage 2: GGO_GRAY8_BITMAP (6) bitmap fetch (cjBuffer=256, pvBuffer!=NULL)
    gdi32.GetGlyphOutlineW(hdc, code, 6, ctypes.byref(gm), 256, glyph_buf, ctypes.byref(mat))

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# 1. ATRI line with 3-stage Win32 GetGlyphOutlineW pipeline redrawn across 10 60FPS frames
line1 = "最初はその予定だったらしい。"
for _ in range(10):
    for ch in line1:
        render_char_3stage(ord(ch))
    time.sleep(0.016)

# Wait for burst flush, then test "いいえ" (genuine double 'い') with 3-stage pipeline
time.sleep(0.22)
for _ in range(10):
    for ch in "いいえ":
        render_char_3stage(ord(ch))
    time.sleep(0.016)

# 3. Persistent-layer typewriter (22ms/char > 7ms frame gap) with repeated chars + space
time.sleep(0.22)
for ch in "あたしは いいえ":
    code = ord(ch)
    if ch == " ":
        gdi32.GetGlyphOutlineW(hdc, code, 0, ctypes.byref(gm), 0, None, ctypes.byref(mat))
        gdi32.GetGlyphOutlineW(hdc, code, 6, ctypes.byref(gm), 0, None, ctypes.byref(mat))
    else:
        render_char_3stage(code)
    time.sleep(0.022)

sys.stdout.write("DONE\\n")
sys.stdout.flush()
sys.stdin.readline()
gdi32.DeleteDC(hdc)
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

        def on_message(message: dict[str, Any], _data: Any) -> None:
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
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "DONE"
        assert _wait_for_count(events, lock, 3, timeout=3.0)
        time.sleep(0.22)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            assert len(events) == 3, f"Expected 3 clean events, got {events}"
            ev1, ev2, ev3 = events

        assert ev1["text"] == "最初はその予定だったらしい。"
        assert ev2["text"] == "いいえ"
        assert ev3["text"] == "あたしは いいえ"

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


def _align_up_gdi(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _build_pe64_font_mock_dll(dll_path: Path) -> Path:
    """Build a valid PE32+ (x64) DLL exporting mock FreeType & SDL_ttf functions."""
    assert struct.calcsize("P") == 8
    text_buf = bytearray(0x1C0)
    for i in range(len(text_buf)):
        text_buf[i] = 0xCC

    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 16) + b"\xc3"
    text_buf[0x00 : 0x00 + len(dll_main)] = dll_main

    stub_ret = b"\x48\x83\xec\x28" + (b"\x90" * 16) + b"\x31\xc0\x48\x83\xc4\x28\xc3"
    for off in (0x40, 0x80, 0xC0, 0x100):
        text_buf[off : off + len(stub_ret)] = stub_ret

    # TTF_RenderUTF8_Blended at +0x140 (RVA 0x1140) calls FT_Load_Char (RVA 0x1040) internally
    utf8_prefix = (
        b"\x48\x83\xec\x28"
        + (b"\x90" * 12)
        + b"\xba\x42\x30\x00\x00"
        + b"\x45\x31\xc0"
    )
    call_rva = 0x1140 + len(utf8_prefix)
    rel32 = 0x1040 - (call_rva + 5)
    utf8_body = utf8_prefix + b"\xe8" + struct.pack("<i", rel32) + b"\x31\xc0\x48\x83\xc4\x28\xc3"
    text_buf[0x140 : 0x140 + len(utf8_body)] = utf8_body

    exports = sorted(
        [
            ("FT_Load_Char", 0x1040),
            ("TTF_RenderGlyph_Blended", 0x1080),
            ("TTF_RenderText_Solid", 0x10C0),
            ("TTF_RenderUNICODE_Blended", 0x1100),
            ("TTF_RenderUTF8_Blended", 0x1140),
        ],
        key=lambda kv: kv[0].encode("ascii"),
    )

    text_vsize = len(text_buf)
    text_raw_size = _align_up_gdi(text_vsize, 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")
    text_vspan = _align_up_gdi(text_vsize, 0x1000)

    rdata_rva = 0x1000 + text_vspan
    num_exports = len(exports)
    eat_off = 40
    ent_off = eat_off + num_exports * 4
    eot_off = ent_off + num_exports * 4
    strings_off = eot_off + _align_up_gdi(num_exports * 2, 4)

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
    rdata_raw_size = _align_up_gdi(rdata_vsize, 0x200)
    rdata_raw = rdata_payload.ljust(rdata_raw_size, b"\x00")
    rdata_vspan = _align_up_gdi(rdata_vsize, 0x1000)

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


def test_win32_gdi_getglyphoutline_a_cp932_3stage_dedup_and_ia32_wow64_target(tmp_path: Path) -> None:
    """Verify GetGlyphOutlineA CP932 hooking, 3-stage probe suppression, and CModule on a real x86 process."""
    csc = find_csc_compiler()
    if csc is None:
        pytest.skip("Windows csc.exe not available for x86 WoW64 test target")

    cs_src = r"""
using System;
using System.Runtime.InteropServices;
using System.Threading;

static class Program
{
    [StructLayout(LayoutKind.Sequential)]
    struct FIXED { public ushort fract; public short value; }

    [StructLayout(LayoutKind.Sequential)]
    struct MAT2 { public FIXED eM11, eM12, eM21, eM22; }

    [StructLayout(LayoutKind.Sequential)]
    struct POINT { public int x, y; }

    [StructLayout(LayoutKind.Sequential)]
    struct GLYPHMETRICS
    {
        public uint gmBlackBoxX, gmBlackBoxY;
        public POINT gmptGlyphOrigin;
        public short gmCellIncX, gmCellIncY;
    }

    [DllImport("gdi32.dll")]
    static extern IntPtr CreateCompatibleDC(IntPtr hdc);

    [DllImport("gdi32.dll")]
    static extern bool DeleteDC(IntPtr hdc);

    [DllImport("gdi32.dll", EntryPoint = "GetGlyphOutlineA")]
    static extern uint GetGlyphOutlineA(
        IntPtr hdc, uint uChar, uint fuFormat,
        out GLYPHMETRICS lpgm, uint cjBuffer, IntPtr pvBuffer, ref MAT2 lpmat2);

    static void Render3Stage(IntPtr hdc, uint code, IntPtr buf, ref MAT2 mat)
    {
        GLYPHMETRICS gm;
        GetGlyphOutlineA(hdc, code, 0, out gm, 0, IntPtr.Zero, ref mat);
        GetGlyphOutlineA(hdc, code, 6, out gm, 0, IntPtr.Zero, ref mat);
        GetGlyphOutlineA(hdc, code, 6, out gm, 256, buf, ref mat);
    }

    static void Main()
    {
        IntPtr hdc = CreateCompatibleDC(IntPtr.Zero);
        IntPtr buf = Marshal.AllocHGlobal(256);
        MAT2 mat = new MAT2();
        mat.eM11.value = 1;
        mat.eM22.value = 1;

        Console.WriteLine("READY");
        Console.Out.Flush();
        Console.ReadLine();

        // 1. "月姫。" in CP932 big-endian uChar (0x8c8e, 0x9550, 0x8142) redrawn 8 frames @ 60FPS
        uint[] line1 = new uint[] { 0x8c8e, 0x9550, 0x8142 };
        for (int f = 0; f < 8; f++)
        {
            foreach (uint code in line1) Render3Stage(hdc, code, buf, ref mat);
            Thread.Sleep(16);
        }

        Thread.Sleep(240);

        // 2. "いいえ" (genuine double 'い' = 0x82a2, 0x82a2, 0x82a6)
        uint[] line2 = new uint[] { 0x82a2, 0x82a2, 0x82a6 };
        for (int f = 0; f < 6; f++)
        {
            foreach (uint code in line2) Render3Stage(hdc, code, buf, ref mat);
            Thread.Sleep(16);
        }

        Thread.Sleep(240);

        // 3. Typewriter (>7ms gap): "A　いいえ" (ASCII 0x41, CP932 full-width space 0x8140 stage-1 only, "いいえ")
        uint[] line3 = new uint[] { 0x41, 0x8140, 0x82a2, 0x82a2, 0x82a6 };
        foreach (uint code in line3)
        {
            if (code == 0x8140)
            {
                GLYPHMETRICS gm;
                GetGlyphOutlineA(hdc, code, 0, out gm, 0, IntPtr.Zero, ref mat);
                GetGlyphOutlineA(hdc, code, 6, out gm, 0, IntPtr.Zero, ref mat);
            }
            else
            {
                Render3Stage(hdc, code, buf, ref mat);
            }
            Thread.Sleep(22);
        }

        Console.WriteLine("BATCH_DONE");
        Console.Out.Flush();
        Console.ReadLine();

        Render3Stage(hdc, 0x82a0, buf, ref mat);
        Marshal.FreeHGlobal(buf);
        DeleteDC(hdc);
        Console.WriteLine("ALIVE_OK");
        Console.Out.Flush();
    }
}
"""
    cs_path = tmp_path / "gdi_a_x86.cs"
    exe_path = tmp_path / "gdi_a_x86.exe"
    cs_path.write_text(cs_src, encoding="utf-8")
    comp = subprocess.run(
        [str(csc), "/nologo", "/optimize+", "/target:exe", "/platform:x86", f"/out:{exe_path}", str(cs_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert comp.returncode == 0, f"csc x86 compile failed: {comp.stdout}\n{comp.stderr}"

    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WIN32_GDI_JS.read_text(encoding="utf-8")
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

        def on_message(message: dict[str, Any], _data: Any) -> None:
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
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "BATCH_DONE"
        assert _wait_for_count(events, lock, 3, timeout=3.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors on ia32 target: {errors}"
            assert len(events) == 3, f"Expected 3 GetGlyphOutlineA events, got {events}"
            captured = list(events)

        cleaned_texts = []
        for ev in captured:
            assert ev["hook"] == "GDI:GetGlyphOutlineA"
            assert re.match(r"^gdi:GetGlyphOutlineA\|.+\+0x[0-9a-f]+$", ev["stream"])
            cleaned = clean_hook_event(ev, engine_id="unknown_gdi")
            assert cleaned is not None
            cleaned_texts.append(cleaned.text)

        assert cleaned_texts == ["月姫。", "いいえ", "A\u3000いいえ"]

        script.exports_sync.dispose()
        script.unload()
        script = None
        session.detach()
        session = None
        # Allow frida-agent-32.dll async FreeLibraryAndExitThread to finish before WoW64 process exit.
        time.sleep(0.4)

        child.stdin.write("EXIT\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "ALIVE_OK"
        assert child.wait(timeout=15.0) == 0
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


def test_win32_gdi_shared_freetype_and_sdl_ttf_hooks_and_claim_address(tmp_path: Path) -> None:
    """Verify shared FreeType/SDL_ttf hooks, UTF-8 single-char coalescing, nested suppression, and claimAddress."""
    dll_path = _build_pe64_font_mock_dll(tmp_path / "mock_font_libs.dll")
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WIN32_GDI_JS.read_text(encoding="utf-8")

    child_script = f"""
import ctypes
import sys
import time

lib = ctypes.CDLL(r"{dll_path}")
lib.FT_Load_Char.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32]
lib.FT_Load_Char.restype = ctypes.c_int
lib.TTF_RenderUTF8_Blended.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
lib.TTF_RenderUTF8_Blended.restype = ctypes.c_void_p
lib.TTF_RenderUNICODE_Blended.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
lib.TTF_RenderUNICODE_Blended.restype = ctypes.c_void_p
lib.TTF_RenderText_Solid.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
lib.TTF_RenderText_Solid.restype = ctypes.c_void_p
lib.TTF_RenderGlyph_Blended.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint32]
lib.TTF_RenderGlyph_Blended.restype = ctypes.c_void_p

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# 1. 60FPS UTF-8 string (internally calls FT_Load_Char -> nested guard must suppress FT_Load_Char!)
u8_line = "こんにちは世界！".encode("utf-8")
for _ in range(8):
    lib.TTF_RenderUTF8_Blended(0x1000, u8_line, 0xFFFFFFFF)
    time.sleep(0.016)
time.sleep(0.22)

# 2. Single-char UTF-8 calls with genuine duplicate 'い' ("いいえ")
for ch in ("い", "い", "え"):
    lib.TTF_RenderUTF8_Blended(0x1000, ch.encode("utf-8"), 0xFFFFFFFF)
time.sleep(0.22)

# 3. UTF-16LE UNICODE string with 60FPS dedup
for _ in range(5):
    lib.TTF_RenderUNICODE_Blended(0x1000, "テスト文字列", 0xFFFFFFFF)
    time.sleep(0.016)
time.sleep(0.22)

# 4. CP932 TTF_RenderText_Solid with 60FPS dedup
sjis_line = "日本語テスト".encode("cp932")
for _ in range(5):
    lib.TTF_RenderText_Solid(0x1000, sjis_line, 0xFFFFFFFF)
    time.sleep(0.016)
time.sleep(0.22)

# 5. Direct FT_Load_Char & TTF_RenderGlyph_Blended
for ch in "月姫":
    lib.FT_Load_Char(0x1000, ord(ch), 0)
time.sleep(0.22)
for ch in "水仙":
    lib.TTF_RenderGlyph_Blended(0x1000, ord(ch), 0xFFFFFFFF)

sys.stdout.write("PHASE1_DONE\\n")
sys.stdout.flush()
sys.stdin.readline()

# Phase 2: direct FT_Load_Char while claimed via RT.claimAddress
for ch in "抑制":
    lib.FT_Load_Char(0x1000, ord(ch), 0)

sys.stdout.write("PHASE2_DONE\\n")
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

        def on_message(message: dict[str, Any], _data: Any) -> None:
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
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO\n")
        child.stdin.flush()

        assert child.stdout.readline().strip() == "PHASE1_DONE"
        assert _wait_for_count(events, lock, 6, timeout=3.0)
        time.sleep(0.25)

        with lock:
            assert errors == [], f"Frida script errors: {errors}"
            phase1 = list(events)
            events.clear()

        by_hook: dict[str, list[str]] = {}
        for ev in phase1:
            assert ev["stream"].startswith("font:")
            cleaned = clean_hook_event(ev, engine_id="unknown_gdi")
            assert cleaned is not None
            by_hook.setdefault(ev["hook"], []).append(cleaned.text)

        assert by_hook.get("Font:TTF_RenderUTF8_Blended") == ["こんにちは世界！", "いいえ"]
        assert by_hook.get("Font:TTF_RenderUNICODE_Blended") == ["テスト文字列"]
        assert by_hook.get("Font:TTF_RenderText_Solid") == ["日本語テスト"]
        assert by_hook.get("Font:FT_Load_Char") == ["月姫"]
        assert by_hook.get("Font:TTF_RenderGlyph_Blended") == ["水仙"]

        script.exports_sync.dispose()
        script.unload()

        claim_stub = (
            '(function(){ const p = globalThis.HookRuntime.findExport("mock_font_libs.dll", "FT_Load_Char");'
            ' if (p) globalThis.HookRuntime.claimAddress(p); })();\n'
        )
        claimed_bundle = (
            RUNTIME_JS.read_text(encoding="utf-8")
            + "\n"
            + claim_stub
            + WIN32_GDI_JS.read_text(encoding="utf-8")
        )
        script = session.create_script(claimed_bundle)
        script.on("message", on_message)
        script.load()

        child.stdin.write("GO2\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "PHASE2_DONE"
        time.sleep(0.25)

        with lock:
            assert errors == []
            assert events == [], f"Expected claimed FT_Load_Char to produce 0 fallback events, got {events}"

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
