from __future__ import annotations

import ctypes
import json
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import frida

from core.hook.text_cleaner import clean_hook_event

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "core" / "hook" / "scripts"
RUNTIME_JS = SCRIPTS_DIR / "runtime.js"
WEBVIEW_JS = SCRIPTS_DIR / "webview.js"

V8_UTF8VALUE_CTOR_SYM = (
    "??0Utf8Value@String@v8@@QEAA@PEAVIsolate@2@V?$Local@VValue@v8@@@2@@Z"
)
V8_WRITE_UTF8_SYM = "?WriteUtf8@String@v8@@QEBAHPEAVIsolate@2@PEADHPEAHH@Z"
V8_WRITE_ONEBYTE_SYM = "?WriteOneByte@String@v8@@QEBAHPEAVIsolate@2@PEAEHHH@Z"


def _strip_js_comments(source: str) -> str:
    pattern = re.compile(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\r\n]*)"""
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", source)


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
        time.sleep(0.015)
    with lock:
        return len(events) >= expected


def _align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _build_pe64_test_dll(dll_path: Path, exports: dict[str, bytes]) -> Path:
    """Build a minimal valid PE32+ (x64) DLL with Frida-hookable exported functions."""
    assert struct.calcsize("P") == 8, "PE32+ test DLL builder requires 64-bit Python on Windows"
    sorted_items = sorted(exports.items(), key=lambda kv: kv[0].encode("ascii"))

    dll_main = b"\xb8\x01\x00\x00\x00" + (b"\x90" * 20) + b"\xc3"
    text_buf = bytearray(dll_main.ljust(64, b"\xcc"))
    func_rvas: list[int] = []
    for _name, code in sorted_items:
        assert len(code) <= 64, f"Export stub exceeds 64 bytes ({len(code)})"
        func_rvas.append(0x1000 + len(text_buf))
        text_buf.extend(code.ljust(64, b"\xcc"))

    text_vsize = len(text_buf)
    text_raw_size = _align_up(text_vsize, 0x200)
    text_raw = bytes(text_buf).ljust(text_raw_size, b"\x00")
    text_vspan = _align_up(text_vsize, 0x1000)

    rdata_rva = 0x1000 + text_vspan
    num_exports = len(sorted_items)
    eat_off = 40
    ent_off = eat_off + num_exports * 4
    eot_off = ent_off + num_exports * 4
    strings_off = eot_off + _align_up(num_exports * 2, 4)

    str_blob = bytearray()
    dll_name_rva = rdata_rva + strings_off + len(str_blob)
    str_blob.extend(dll_path.name.encode("ascii") + b"\x00")

    name_rvas: list[int] = []
    for sym_name, _code in sorted_items:
        name_rvas.append(rdata_rva + strings_off + len(str_blob))
        str_blob.extend(sym_name.encode("ascii") + b"\x00")

    export_dir = struct.pack(
        "<IIHHIIIIIII",
        0,
        0,
        0,
        0,
        dll_name_rva,
        1,
        num_exports,
        num_exports,
        rdata_rva + eat_off,
        rdata_rva + ent_off,
        rdata_rva + eot_off,
    )
    eat_bytes = b"".join(struct.pack("<I", rva) for rva in func_rvas)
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
    reloc_vsize = len(reloc_payload)
    reloc_raw_size = _align_up(reloc_vsize, 0x200)
    reloc_raw = reloc_payload.ljust(reloc_raw_size, b"\x00")
    reloc_vspan = _align_up(reloc_vsize, 0x1000)

    size_of_headers = 0x200
    text_file_ptr = size_of_headers
    rdata_file_ptr = text_file_ptr + text_raw_size
    reloc_file_ptr = rdata_file_ptr + rdata_raw_size
    size_of_image = reloc_rva + reloc_vspan

    dos_header = bytearray(0x40)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<I", dos_header, 0x3C, 0x40)

    file_header = struct.pack(
        "<HHIIIHH",
        0x8664,
        3,
        0,
        0,
        0,
        240,
        0x2022,
    )

    opt_fixed = struct.pack(
        "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
        0x020B,
        14,
        0,
        text_raw_size,
        rdata_raw_size + reloc_raw_size,
        0,
        0x1000,
        0x1000,
        0x180000000,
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
        2,
        0x0160,
        0x100000,
        0x1000,
        0x100000,
        0x1000,
        0,
        16,
    )

    dirs = [(0, 0)] * 16
    dirs[0] = (rdata_rva, rdata_vsize)
    dirs[5] = (reloc_rva, reloc_vsize)
    opt_dirs = b"".join(struct.pack("<II", rva, sz) for rva, sz in dirs)

    sec_text = struct.pack(
        "<8sIIIIIIHHI",
        b".text\x00\x00\x00",
        text_vsize,
        0x1000,
        text_raw_size,
        text_file_ptr,
        0,
        0,
        0,
        0,
        0x60000020,
    )
    sec_rdata = struct.pack(
        "<8sIIIIIIHHI",
        b".rdata\x00\x00",
        rdata_vsize,
        rdata_rva,
        rdata_raw_size,
        rdata_file_ptr,
        0,
        0,
        0,
        0,
        0x40000040,
    )
    sec_reloc = struct.pack(
        "<8sIIIIIIHHI",
        b".reloc\x00\x00",
        reloc_vsize,
        reloc_rva,
        reloc_raw_size,
        reloc_file_ptr,
        0,
        0,
        0,
        0,
        0x42000040,
    )

    headers = (
        bytes(dos_header)
        + b"PE\x00\x00"
        + file_header
        + opt_fixed
        + opt_dirs
        + sec_text
        + sec_rdata
        + sec_reloc
    )
    assert len(headers) <= size_of_headers
    pe_bytes = headers.ljust(size_of_headers, b"\x00") + text_raw + rdata_raw + reloc_raw
    dll_path.write_bytes(pe_bytes)
    return dll_path


def _build_mock_v8_dll(dll_path: Path) -> Path:
    """Create a PE32+ DLL exporting mock V8 Utf8Value, WriteUtf8, and WriteOneByte."""
    # Utf8Value(this=rcx, str_ptr=rdx, len=r8d):
    #   16x nop (safe for Frida 14-byte trampoline)
    #   mov [rcx], rdx; mov [rcx+8], r8d; mov rax, rcx; ret
    utf8_value_stub = (
        (b"\x90" * 16)
        + b"\x48\x89\x11"
        + b"\x44\x89\x41\x08"
        + b"\x48\x89\xc8"
        + b"\xc3"
    )
    # WriteUtf8 / WriteOneByte(this_src_struct=rcx, isolate=rdx, dst_buf=r8, cap=r9d) -> eax=len:
    #   16x nop
    #   push rsi; push rdi
    #   mov rsi, [rcx]; mov eax, [rcx+8]
    #   test r8, r8; jz +7
    #   mov rdi, r8; mov ecx, eax; rep movsb
    #   pop rdi; pop rsi; ret
    write_buf_stub = (
        (b"\x90" * 16)
        + b"\x56\x57"
        + b"\x48\x8b\x31"
        + b"\x8b\x41\x08"
        + b"\x4d\x85\xc0"
        + b"\x74\x07"
        + b"\x4c\x89\xc7"
        + b"\x89\xc1"
        + b"\xf3\xa4"
        + b"\x5f\x5e\xc3"
    )
    return _build_pe64_test_dll(
        dll_path,
        {
            V8_UTF8VALUE_CTOR_SYM: utf8_value_stub,
            V8_WRITE_UTF8_SYM: write_buf_stub,
            V8_WRITE_ONEBYTE_SYM: write_buf_stub,
        },
    )


def test_webview_js_uses_frida17_apis_and_ia32_safe_cmodule() -> None:
    assert WEBVIEW_JS.is_file(), f"Missing WebView adapter script: {WEBVIEW_JS}"
    raw = WEBVIEW_JS.read_text(encoding="utf-8")
    assert raw.strip(), "webview.js is empty"

    cleaned = _strip_js_comments(raw)
    forbidden_patterns = [
        ("Module.findExportByName(non-null, ...)", re.compile(r"\bModule\.findExportByName\s*\(\s*(?!null\b)")),
        ("Module.getExportByName(...)", re.compile(r"\bModule\.getExportByName\s*\(")),
        ("Module.findBaseAddress(...)", re.compile(r"\bModule\.findBaseAddress\s*\(")),
        ("Module.getBaseAddress(...)", re.compile(r"\bModule\.getBaseAddress\s*\(")),
        ("Memory.read*(...)", re.compile(r"\bMemory\.read\w*\s*\(")),
        ("Memory.write*(...)", re.compile(r"\bMemory\.write\w*\s*\(")),
    ]
    for label, regex in forbidden_patterns:
        match = regex.search(cleaned)
        assert match is None, f"Forbidden Frida <17 API {label} found in webview.js: {match.group(0)!r}"

    assert "registerCleanup" in cleaned, "webview.js must register cleanup via HookRuntime.registerCleanup"
    assert "new CModule" in cleaned, "webview.js must compile a TinyCC CModule for Layer-B V8 string filtering"

    # Extract C_V8_FILTER_SOURCE array lines and ensure ZERO '/' or '%' division operators (ia32 TinyCC safe).
    c_block_match = re.search(
        r"C_V8_FILTER_SOURCE\s*=\s*\[([\s\S]*?)\]\.join",
        raw,
    )
    assert c_block_match is not None, "Expected C_V8_FILTER_SOURCE array definition in webview.js"
    c_lines = re.findall(r'"((?:\\.|[^"\\])*)"', c_block_match.group(1))
    assert len(c_lines) >= 20, "C_V8_FILTER_SOURCE appears unexpectedly short"
    c_source = "\n".join(c_lines)
    # Strip #include lines and string literals, then verify zero '/' or '%' operators anywhere in C code.
    c_no_includes = re.sub(r"^\s*#include[^\n]*$", "", c_source, flags=re.MULTILINE)
    assert "/" not in c_no_includes, f"Found '/' in CModule C code (unsafe for ia32 64-bit div): {c_no_includes}"
    assert "%" not in c_no_includes, f"Found '%' in CModule C code (unsafe for ia32 64-bit mod): {c_no_includes}"


def test_webview_layer_a_marker_bridge_via_outputdebugstring_and_v8_utf8value(tmp_path: Path) -> None:
    assert RUNTIME_JS.is_file() and WEBVIEW_JS.is_file()
    mock_dll = _build_mock_v8_dll(tmp_path / "nw.dll")
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WEBVIEW_JS.read_text(encoding="utf-8")

    child_script = f"""
import ctypes
import json
import sys

class Utf8ValueStruct(ctypes.Structure):
    _fields_ = [("str_ptr", ctypes.c_void_p), ("length", ctypes.c_int)]

dll = ctypes.WinDLL({str(mock_dll)!r})
utf8_ctor = getattr(dll, {V8_UTF8VALUE_CTOR_SYM!r})
utf8_ctor.argtypes = [ctypes.POINTER(Utf8ValueStruct), ctypes.c_void_p, ctypes.c_int]
utf8_ctor.restype = ctypes.c_void_p

ods_w = ctypes.windll.kernel32.OutputDebugStringW
ods_w.argtypes = [ctypes.c_wchar_p]
ods_w.restype = None

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# 1. Unrelated Windows debug noise must be ignored.
ods_w("Chromium internal GPU startup ok")

# 2. Layer-A RPG Maker MV/MZ marker via OutputDebugStringW.
rmmv_marker = "__MGL_HOOK__" + json.dumps(
    {{"kind": "rmmv", "speaker": "アトリ", "text": "\\\\C[2]「おはよう！」\\\\C[0]"}},
    ensure_ascii=False,
)
ods_w(rmmv_marker)

# 3. Layer-A TyranoScript marker via V8 String::Utf8Value constructor.
tyrano_bytes = ("__MGL_HOOK__" + json.dumps(
    {{"kind": "tyrano", "speaker": "夏生", "text": "海が見える場所へ行こう。"}},
    ensure_ascii=False,
)).encode("utf-8")
buf = ctypes.create_string_buffer(tyrano_bytes)
val = Utf8ValueStruct()
utf8_ctor(ctypes.byref(val), ctypes.cast(buf, ctypes.c_void_p), len(tyrano_bytes))

# 4. Layer-A Canvas & DOM markers.
ods_w("__MGL_HOOK__" + json.dumps({{"kind": "canvas", "text": "「いくぞ！」"}}, ensure_ascii=False))
ods_w("__MGL_HOOK__" + json.dumps({{"kind": "dom", "text": "新しい朝が始まる。"}}, ensure_ascii=False))

sys.stdout.write("EMITTED\\n")
sys.stdout.flush()
sys.stdin.readline()

# Post-dispose call must not crash or emit.
ods_w("__MGL_HOOK__" + json.dumps({{"kind": "rmmv", "speaker": "アトリ", "text": "解除後"}}, ensure_ascii=False))
sys.stdout.write("DONE\\n")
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
        assert child.stdout.readline().strip() == "EMITTED"
        assert _wait_for_count(events, lock, 4, timeout=3.0), f"Expected 4 events, got {events} (errors={errors})"
        time.sleep(0.12)

        with lock:
            assert not errors, f"Frida script errors: {errors}"
            by_stream = {ev["stream"]: ev for ev in events}

        assert set(by_stream.keys()) == {
            "webview:rmmv_message",
            "webview:tyrano_text",
            "webview:canvas_text",
            "webview:dom_text",
        }

        rmmv = by_stream["webview:rmmv_message"]
        assert rmmv["turn"] == {"role": "dialogue"}
        assert rmmv["speaker"] == "アトリ"
        assert rmmv["text"] == "\\C[2]「おはよう！」\\C[0]"
        assert rmmv["label"] == "RPG Maker MV/MZ · Lời thoại"
        assert rmmv["auto_select"] is True
        assert rmmv["priority"] == 98
        cleaned_rmmv = clean_hook_event(rmmv, engine_id="webview")
        assert cleaned_rmmv is not None
        assert cleaned_rmmv.speaker == "アトリ"
        assert "「おはよう！」" in cleaned_rmmv.text
        assert cleaned_rmmv.auto_select is True

        tyrano = by_stream["webview:tyrano_text"]
        assert tyrano["speaker"] == "夏生"
        assert tyrano["text"] == "海が見える場所へ行こう。"
        assert tyrano["label"] == "TyranoScript · Lời thoại"
        assert tyrano["auto_select"] is True
        assert tyrano["priority"] == 98

        canvas = by_stream["webview:canvas_text"]
        assert canvas["text"] == "「いくぞ！」"
        assert canvas["label"] == "WebView · Canvas 2D"
        assert canvas["auto_select"] is False
        assert canvas["priority"] == 80

        dom = by_stream["webview:dom_text"]
        assert dom["text"] == "新しい朝が始まる。"
        assert dom["label"] == "WebView · DOM HTML"
        assert dom["auto_select"] is False
        assert dom["priority"] == 78

        assert script.exports_sync.dispose() is True
        count_before = len(events)
        child.stdin.write("POST_DISPOSE\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "DONE"
        time.sleep(0.08)
        with lock:
            assert len(events) == count_before
    finally:
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=3)


def test_webview_injected_page_shim_coalesces_canvas_extracts_mv_speaker_and_disposes() -> None:
    assert RUNTIME_JS.is_file() and WEBVIEW_JS.is_file()

    # Evaluate INJECTED_PAGE_SHIM directly inside Frida 17.31.0's QuickJS engine with simulated
    # RPG Maker MV/MZ, TyranoScript, CanvasRenderingContext2D, and DOM MutationObserver, routing
    # console.debug through real kernel32!OutputDebugStringW so the full Layer-A pipeline runs end-to-end.
    shim_driver_js = r"""
    (function () {
      const odsWPtr =
        HookRuntime.findExport("kernelbase.dll", "OutputDebugStringW") ||
        HookRuntime.findExport("kernel32.dll", "OutputDebugStringW");
      const callOdsW = new NativeFunction(odsWPtr, "void", ["pointer"]);

      let activeFakeWindow = null;
      let expectedOriginals = null;
      let getObserverDisconnected = null;

      rpc.exports.verifyShimDispose = function () {
        if (!activeFakeWindow || typeof activeFakeWindow.__mglHookDispose !== "function") {
          throw new Error("Missing window.__mglHookDispose");
        }
        activeFakeWindow.__mglHookDispose();
        return {
          rmmvRestored: expectedOriginals.FakeWindowMessage.prototype.startMessage === expectedOriginals.origStartMessage,
          tyranoRestored: activeFakeWindow.TYRANO.kag.tag.text.start === expectedOriginals.origTyranoStart,
          canvasRestored: expectedOriginals.FakeCanvasCtx.prototype.fillText === expectedOriginals.origFillText,
          observerDisconnected: getObserverDisconnected(),
        };
      };

      rpc.exports.runShimScenario = function () {
        const shimSrc = globalThis.__MGL_WEBVIEW_PAGE_SHIM;
        if (typeof shimSrc !== "string" || shimSrc.length < 100) {
          throw new Error("Missing globalThis.__MGL_WEBVIEW_PAGE_SHIM");
        }

        let observerCallback = null;
        let observerDisconnected = false;
        function FakeMutationObserver(cb) {
          observerCallback = cb;
        }
        FakeMutationObserver.prototype.observe = function () {};
        FakeMutationObserver.prototype.disconnect = function () {
          observerDisconnected = true;
        };

        const charaArea = {
          tagName: "DIV",
          hidden: false,
          textContent: "アトリ",
          parentElement: null,
          getAttribute: function () { return null; },
        };
        const fakeBody = {
          tagName: "BODY",
          hidden: false,
          parentElement: null,
          getAttribute: function () { return null; },
        };
        charaArea.parentElement = fakeBody;

        const fakeDoc = {
          body: fakeBody,
          querySelector: function (sel) {
            return sel === ".chara_name_area" ? charaArea : null;
          },
        };

        function FakeCanvasCtx() {}
        const origFillCalls = [];
        const origStrokeCalls = [];
        const origMeasureCalls = [];
        function origFillText(t, x, y) {
          origFillCalls.push([t, x, y]);
        }
        function origStrokeText(t, x, y) {
          origStrokeCalls.push([t, x, y]);
        }
        function origMeasureText(t) {
          origMeasureCalls.push(t);
          return { width: 24 };
        }
        FakeCanvasCtx.prototype.fillText = origFillText;
        FakeCanvasCtx.prototype.strokeText = origStrokeText;
        FakeCanvasCtx.prototype.measureText = origMeasureText;

        function FakeWindowMessage() {}
        let startMsgCalls = 0;
        function origStartMessage() {
          startMsgCalls += 1;
          return "START_OK";
        }
        FakeWindowMessage.prototype.startMessage = origStartMessage;

        let tyranoStartCalls = 0;
        function origTyranoStart(pm) {
          tyranoStartCalls += 1;
          return pm;
        }

        const fakeWindow = {
          setTimeout: setTimeout,
          clearTimeout: clearTimeout,
          setInterval: setInterval,
          clearInterval: clearInterval,
          document: fakeDoc,
          MutationObserver: FakeMutationObserver,
          CanvasRenderingContext2D: FakeCanvasCtx,
          Window_Message: FakeWindowMessage,
          $gameMessage: {
            _speaker: "アトリ",
            _text: "「高性能ですから！」",
            speakerName: function () { return this._speaker; },
            allText: function () { return this._text; },
          },
          TYRANO: {
            kag: {
              stat: { jchar: "" },
              tag: {
                text: { start: origTyranoStart },
              },
            },
          },
          getComputedStyle: function (el) {
            return el && el._invisible
              ? { display: "none", visibility: "hidden", opacity: "0" }
              : { display: "block", visibility: "visible", opacity: "1" };
          },
          console: {
            debug: function (msg) {
              const str = String(msg);
              const buf = Memory.allocUtf16String(str);
              callOdsW(buf);
            },
          },
        };

        const fn = new Function(
          "window",
          "document",
          "console",
          "MutationObserver",
          shimSrc
        );
        fn(fakeWindow, fakeDoc, fakeWindow.console, FakeMutationObserver);

        if (FakeCanvasCtx.prototype.strokeText !== origStrokeText) {
          throw new Error("strokeText MUST NOT be wrapped");
        }
        if (FakeCanvasCtx.prototype.measureText !== origMeasureText) {
          throw new Error("measureText MUST NOT be wrapped");
        }

        // 1. RPG Maker MZ (with speakerName()) & RPG Maker MV (\n<Speaker> tag without speakerName).
        const msgWin = new FakeWindowMessage();
        const r1 = msgWin.startMessage();
        if (r1 !== "START_OK" || startMsgCalls !== 1) {
          throw new Error("Wrapped startMessage broke return value");
        }

        // Wait >25ms or trigger MV \n<Speaker> on next tick; here test MV \n<Speaker> extraction:
        delete fakeWindow.$gameMessage.speakerName;
        fakeWindow.$gameMessage._text = "\\n<夏生>「よろしくな、アトリ。」";

        // 2. TyranoScript tag.text.start
        fakeWindow.TYRANO.kag.tag.text.start({ val: "はい、お任せください！" });

        // 3. Canvas2D character-by-character pass with measureText + strokeText + fillText,
        //    followed by a next-frame cursor reset redrawing the exact same line.
        const ctx = new FakeCanvasCtx();
        const chars = ["「", "い", "く", "ぞ", "！", "」"];
        for (let frame = 0; frame < 2; frame++) {
          let x = 24;
          for (let i = 0; i < chars.length; i++) {
            ctx.measureText(chars[i]);
            ctx.strokeText(chars[i], x, 340);
            ctx.fillText(chars[i], x, 340);
            x += 24;
          }
        }

        // 4. Simulated DOM mutations: script/style/invisible/numbers ignored, dialogue emitted.
        if (observerCallback) {
          const scriptEl = { tagName: "SCRIPT", parentElement: fakeBody };
          const hiddenEl = { tagName: "DIV", _invisible: true, parentElement: fakeBody };
          const fpsEl = { tagName: "SPAN", parentElement: fakeBody };
          const dlgEl = { tagName: "DIV", parentElement: fakeBody };
          observerCallback([
            { type: "characterData", target: { nodeType: 3, nodeValue: "var a = 1;", parentElement: scriptEl } },
            { type: "characterData", target: { nodeType: 3, nodeValue: "隠しテキスト", parentElement: hiddenEl } },
            { type: "characterData", target: { nodeType: 3, nodeValue: "60.0", parentElement: fpsEl } },
            { type: "characterData", target: { nodeType: 3, nodeValue: "窓の外は晴れていた。", parentElement: dlgEl } },
          ]);
        }

        activeFakeWindow = fakeWindow;
        expectedOriginals = {
          FakeWindowMessage: FakeWindowMessage,
          origStartMessage: origStartMessage,
          origTyranoStart: origTyranoStart,
          FakeCanvasCtx: FakeCanvasCtx,
          origFillText: origFillText,
        };
        getObserverDisconnected = function () { return observerDisconnected; };

        setTimeout(function () {
          msgWin.startMessage();
        }, 55);

        return {
          strokeUnwrapped: FakeCanvasCtx.prototype.strokeText === origStrokeText,
          fillCalls: origFillCalls.length,
          strokeCalls: origStrokeCalls.length,
        };
      };
    })();
    """

    bundle_src = (
        RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + WEBVIEW_JS.read_text(encoding="utf-8")
        + "\n"
        + shim_driver_js
    )

    child = subprocess.Popen(
        [sys.executable, "-u", "-c", "import sys; sys.stdout.write('READY\\n'); sys.stdout.flush(); sys.stdin.readline()"],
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

        info = script.exports_sync.run_shim_scenario()
        assert info["strokeUnwrapped"] is True
        assert info["fillCalls"] == 12
        assert info["strokeCalls"] == 12

        assert _wait_for_count(events, lock, 5, timeout=3.0), f"Expected 5 events, got {events} (errors={errors})"
        time.sleep(0.25)

        with lock:
            assert not errors, f"Frida script errors: {errors}"
            rmmv_events = [e for e in events if e["stream"] == "webview:rmmv_message"]
            tyrano_events = [e for e in events if e["stream"] == "webview:tyrano_text"]
            canvas_events = [e for e in events if e["stream"] == "webview:canvas_text"]
            dom_events = [e for e in events if e["stream"] == "webview:dom_text"]

        assert len(rmmv_events) == 2
        assert (rmmv_events[0]["speaker"], rmmv_events[0]["text"]) == ("アトリ", "「高性能ですから！」")
        assert (rmmv_events[1]["speaker"], rmmv_events[1]["text"]) == ("夏生", "「よろしくな、アトリ。」")

        assert len(tyrano_events) == 1
        assert (tyrano_events[0]["speaker"], tyrano_events[0]["text"]) == ("アトリ", "はい、お任せください！")

        assert len(canvas_events) == 1, f"Expected exactly 1 coalesced canvas line without strokeText duplication, got {canvas_events}"
        assert canvas_events[0]["text"] == "「いくぞ！」"
        assert canvas_events[0]["auto_select"] is False

        assert len(dom_events) == 1, f"Expected 1 filtered DOM event, got {dom_events}"
        assert dom_events[0]["text"] == "窓の外は晴れていた。"
        assert dom_events[0]["auto_select"] is False

        restored = script.exports_sync.verify_shim_dispose()
        assert restored == {
            "rmmvRestored": True,
            "tyranoRestored": True,
            "canvasRestored": True,
            "observerDisconnected": True,
        }

        assert script.exports_sync.dispose() is True
    finally:
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=3)


def test_webview_layer_b_cmodule_filters_50_noisy_strings_dedups_60fps_and_yields_to_layer_a(
    tmp_path: Path,
) -> None:
    assert RUNTIME_JS.is_file() and WEBVIEW_JS.is_file()
    mock_dll = _build_mock_v8_dll(tmp_path / "custom_v8_host.dll")

    config_prefix_js = (
        'globalThis.__MGL_WEBVIEW_TEST_CONFIG = { extraModules: ["custom_v8_host.dll"] };\n'
    )
    bundle_src = (
        config_prefix_js
        + RUNTIME_JS.read_text(encoding="utf-8")
        + "\n"
        + WEBVIEW_JS.read_text(encoding="utf-8")
    )

    noisy_strings = [
        "",
        "a",
        "X",
        "7",
        "   ",
        "あ",  # single 1-char UTF-8 CJK (< 2 chars -> rejected!)
        "div",
        "span",
        "canvas",
        "script",
        "style",
        "m_pSprite",
        "_textState",
        "$gameMessage",
        "Window_Message",
        "startMessage",
        "onKeyDown",
        "https://example.com/a.js",
        "http://127.0.0.1:8080/api/v1/state",
        "file:///D:/Games/VN/www/index.html",
        "chrome://gpu",
        "chrome-extension://abcdefghijklmnop/background.js",
        "ws://localhost:9222/devtools/page/1",
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==",
        "blob:https://example.com/550e8400-e29b-41d4",
        "C:\\Games\\RPG\\www\\img\\pictures\\Actor1_1.png",
        "/js/plugins/YEP_MessageCore.js",
        "img/characters/Actor1.png",
        "audio/bgm/Theme1.ogg",
        '{"x":1}',
        '{"name":"Actor1","volume":90,"pitch":100}',
        "[1, 2, 3, 4]",
        '["Window_Base", "Window_Selectable"]',
        "[object Object]",
        "<div class=\"message_inner\"></div>",
        "<span style=\"color:#ff00aa\">text</span>",
        "<!DOCTYPE html>",
        "28px GameFont",
        "bold 24px sans-serif",
        "rgba(0, 0, 0, 0.65)",
        "color: #ffffff;",
        "display: none;",
        "use strict",
        "function (a, b) { return a + b; }",
        "const x = window.innerWidth;",
        "application/json; charset=utf-8",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "1234567890",
        "60.0 FPS"[:4],  # "60.0"
        "A" * 1025,  # > 1024 bytes -> rejected!
    ]
    assert len(noisy_strings) == 50

    child_script = f"""
import ctypes
import json
import sys

class Utf8ValueStruct(ctypes.Structure):
    _fields_ = [("str_ptr", ctypes.c_void_p), ("length", ctypes.c_int)]

dll = ctypes.WinDLL({str(mock_dll)!r})
utf8_ctor = getattr(dll, {V8_UTF8VALUE_CTOR_SYM!r})
utf8_ctor.argtypes = [ctypes.POINTER(Utf8ValueStruct), ctypes.c_void_p, ctypes.c_int]
utf8_ctor.restype = ctypes.c_void_p

write_utf8 = getattr(dll, {V8_WRITE_UTF8_SYM!r})
write_utf8.argtypes = [ctypes.POINTER(Utf8ValueStruct), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
write_utf8.restype = ctypes.c_int

ods_w = ctypes.windll.kernel32.OutputDebugStringW
ods_w.argtypes = [ctypes.c_wchar_p]
ods_w.restype = None

def call_utf8_value(s: str) -> None:
    raw = s.encode("utf-8")
    buf = ctypes.create_string_buffer(raw)
    st = Utf8ValueStruct()
    utf8_ctor(ctypes.byref(st), ctypes.cast(buf, ctypes.c_void_p), len(raw))

def call_write_utf8(s: str) -> None:
    raw = s.encode("utf-8")
    src = ctypes.create_string_buffer(raw)
    dst = ctypes.create_string_buffer(len(raw) + 8)
    st = Utf8ValueStruct(ctypes.cast(src, ctypes.c_void_p), len(raw))
    write_utf8(ctypes.byref(st), ctypes.c_void_p(0x1234), ctypes.cast(dst, ctypes.c_void_p), len(raw) + 8)

noisy = {noisy_strings!r}

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# Feed 25 noisy strings, 5x 60-FPS dialogue redraws, 25 noisy strings, and 5x more redraws.
for s in noisy[:25]:
    call_utf8_value(s)
for _ in range(5):
    call_utf8_value("「こんにちは！」")
for s in noisy[25:]:
    call_write_utf8(s)
for _ in range(5):
    call_write_utf8("「こんにちは！」")

sys.stdout.write("BATCH1_DONE\\n")
sys.stdout.flush()
sys.stdin.readline()

# Activate Layer A via __MGL_HOOK__ marker, then verify Layer B suppresses raw V8 strings
# while Layer-A markers passed through Utf8Value continue working!
ods_w("__MGL_HOOK__" + json.dumps(
    {{"kind": "rmmv", "speaker": "アトリ", "text": "「レイヤーAへ切り替え！」"}},
    ensure_ascii=False,
))
call_utf8_value("「この生V8文字列は抑制されるべき！」")
call_write_utf8("Good morning from raw V8 fallback that must be suppressed!")
call_utf8_value("__MGL_HOOK__" + json.dumps(
    {{"kind": "rmmv", "speaker": "アトリ", "text": "「マーカー経由は通過する！」"}},
    ensure_ascii=False,
))

sys.stdout.write("BATCH2_DONE\\n")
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

        child.stdin.write("RUN_BATCH1\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BATCH1_DONE"
        assert _wait_for_count(events, lock, 1, timeout=3.0), f"Expected 1 Layer-B event, got {events} (errors={errors})"
        # Wait past flushMs=120 to make sure no noisy strings leak out after timer flush.
        time.sleep(0.22)

        with lock:
            assert not errors, f"Frida script errors: {errors}"
            assert len(events) == 1, f"Expected ONLY 1 clean Layer-B event from 50 noisy + 10x duplicate calls, got {events}"
            ev0 = events[0]

        assert ev0["stream"] == "webview:v8_native"
        assert ev0["text"] == "「こんにちは！」"
        assert ev0["auto_select"] is False

        child.stdin.write("RUN_BATCH2\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "BATCH2_DONE"
        assert _wait_for_count(events, lock, 2, timeout=3.0), f"Expected Layer-A events, got {events}"
        # Wait past 120 ms Layer-B flush window to confirm zero new webview:v8_native events arrive.
        time.sleep(0.22)

        with lock:
            assert not errors, f"Frida script errors: {errors}"
            v8_native_events = [e for e in events if e["stream"] == "webview:v8_native"]
            rmmv_events = [e for e in events if e["stream"] == "webview:rmmv_message"]

        assert len(v8_native_events) == 1, (
            f"Layer-B MUST suppress raw v8_native emissions once Layer-A is active, got {v8_native_events}"
        )
        assert len(rmmv_events) >= 1
        combined_rmmv_text = "\n".join(e["text"] for e in rmmv_events)
        assert "「レイヤーAへ切り替え！」" in combined_rmmv_text
        assert "「マーカー経由は通過する！」" in combined_rmmv_text

        assert script.exports_sync.dispose() is True
    finally:
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=3)


def test_webview_write_one_byte_latin1_and_chromium_console_log_marker(tmp_path: Path) -> None:
    assert RUNTIME_JS.is_file() and WEBVIEW_JS.is_file()
    mock_dll = _build_mock_v8_dll(tmp_path / "node.dll")
    bundle_src = RUNTIME_JS.read_text(encoding="utf-8") + "\n" + WEBVIEW_JS.read_text(encoding="utf-8")

    child_script = f"""
import ctypes
import json
import sys

class OneByteStruct(ctypes.Structure):
    _fields_ = [("str_ptr", ctypes.c_void_p), ("length", ctypes.c_int)]

dll = ctypes.WinDLL({str(mock_dll)!r})
write_onebyte = getattr(dll, {V8_WRITE_ONEBYTE_SYM!r})
write_onebyte.argtypes = [ctypes.POINTER(OneByteStruct), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
write_onebyte.restype = ctypes.c_int

ods_a = ctypes.windll.kernel32.OutputDebugStringA
ods_a.argtypes = [ctypes.c_char_p]
ods_a.restype = None

sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.readline()

# 1. Layer-B WriteOneByte with ISO-8859-1 / Latin-1 accented natural language dialogue.
latin1_raw = "Café au lait, s'il vous plaît!".encode("latin-1")
src = ctypes.create_string_buffer(latin1_raw)
dst = ctypes.create_string_buffer(len(latin1_raw) + 8)
st = OneByteStruct(ctypes.cast(src, ctypes.c_void_p), len(latin1_raw))
write_onebyte(ctypes.byref(st), ctypes.c_void_p(0x99), ctypes.cast(dst, ctypes.c_void_p), len(latin1_raw) + 8)

sys.stdout.write("STEP1\\n")
sys.stdout.flush()
sys.stdin.readline()

# 2. Layer-A Chromium formatted CONSOLE line via OutputDebugStringA.
inner_marker = "__MGL_HOOK__" + json.dumps({{"kind": "tyrano", "speaker": "Ami", "text": "Bonjour!"}})
escaped_inner = json.dumps(inner_marker)  # wrapped in quotes like Chromium logging::LogMessage
chromium_line = f"[4321:8765:1208/140000.123:INFO:CONSOLE(42)] {{escaped_inner}}, source: file:///app/index.html (42)\\r\\n"
ods_a(chromium_line.encode("utf-8"))

sys.stdout.write("STEP2\\n")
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

        child.stdin.write("GO1\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "STEP1"
        assert _wait_for_count(events, lock, 1, timeout=3.0), f"Expected WriteOneByte event, got {events}"

        child.stdin.write("GO2\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "STEP2"
        assert _wait_for_count(events, lock, 2, timeout=3.0), f"Expected Chromium CONSOLE marker event, got {events}"

        with lock:
            assert not errors, f"Frida script errors: {errors}"
            assert events[0]["stream"] == "webview:v8_native"
            assert events[0]["text"] == "Café au lait, s'il vous plaît!"
            assert events[0]["auto_select"] is False
            assert events[1]["stream"] == "webview:tyrano_text"
            assert events[1]["speaker"] == "Ami"
            assert events[1]["text"] == "Bonjour!"
            assert events[1]["auto_select"] is True
            assert events[1]["priority"] == 98

        assert script.exports_sync.dispose() is True
    finally:
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=3)

