from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import frida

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
