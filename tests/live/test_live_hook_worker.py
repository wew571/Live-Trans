from __future__ import annotations

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = ROOT_DIR / "core" / "hook" / "worker.py"


@contextmanager
def _blocking_stdin():
    r_fd, w_fd = os.pipe()
    reader = os.fdopen(r_fd, "r", encoding="utf-8")
    writer_closed = False

    def close_writer() -> None:
        nonlocal writer_closed
        if not writer_closed:
            writer_closed = True
            os.close(w_fd)

    try:
        yield reader, close_writer
    finally:
        close_writer()
        reader.close()


@contextmanager
def _interactive_stdin():
    r_fd, w_fd = os.pipe()
    reader = os.fdopen(r_fd, "r", encoding="utf-8")
    writer_closed = False

    def send_line(payload: dict[str, object] | str) -> None:
        raw = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        if not raw.endswith("\n"):
            raw += "\n"
        os.write(w_fd, raw.encode("utf-8"))

    def close_writer() -> None:
        nonlocal writer_closed
        if not writer_closed:
            writer_closed = True
            os.close(w_fd)

    try:
        yield reader, send_line, close_writer
    finally:
        close_writer()
        reader.close()


def test_repository_contains_no_gpl_lunahook_directory() -> None:
    assert WORKER_SCRIPT.is_file(), f"Missing clean-room Frida hook worker: {WORKER_SCRIPT}"
    assert not (ROOT_DIR / "third_party" / "lunahook").exists()
    assert not (ROOT_DIR / "third_party").exists()

    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    assert "third_party/lunahook" not in readme
    assert "GPL-3.0-only" not in readme

    iss = (ROOT_DIR / "installer" / "LiveTrans.iss").read_text(encoding="utf-8")
    assert r'Source: "..\third_party\*"' not in iss
    assert r'Name: "{app}\third_party"; Check: IsExistingLiveTransInstall' in iss

    build_ps1 = (ROOT_DIR / "installer" / "build.ps1").read_text(encoding="utf-8")
    assert "third_party" not in build_ps1


def test_worker_runs_in_isolation_and_blocks_invalid_or_anticheat_or_unity_before_frida_attach(
    tmp_path: Path,
) -> None:
    fake_root = tmp_path / "app_root"
    fake_runtime = fake_root / "models" / "live-runtime"
    fake_runtime.mkdir(parents=True)
    # Sentinel frida.py in models/live-runtime proves:
    # 1) preflight/detector gates exit BEFORE importing frida, and
    # 2) _bootstrap_sys_path prioritizes <root>/models/live-runtime under `python -I`.
    (fake_runtime / "frida.py").write_text(
        'raise ImportError("simulated missing frida in live-runtime")\n',
        encoding="utf-8",
    )

    # (a) Invalid PID (0) -> blocked by safety.preflight_check before importing frida
    missing_exe = tmp_path / "CleanVN" / "game.exe"
    missing_exe.parent.mkdir(parents=True)
    missing_exe.write_bytes(b"MZ")
    res_invalid = subprocess.run(
        [sys.executable, "-I", str(WORKER_SCRIPT), str(fake_root), "0", str(missing_exe)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=8,
    )
    assert res_invalid.returncode == 1
    assert res_invalid.stderr == ""
    assert (
        json.loads(res_invalid.stdout)["error"]
        == "Tiến trình game đã chọn không còn hoạt động hoặc đã thay đổi."
    )

    # (b) Anti-cheat file signature -> blocked by safety.preflight_check before importing frida
    ac_dir = tmp_path / "ACGame"
    ac_dir.mkdir()
    ac_exe = ac_dir / "game.exe"
    ac_exe.write_bytes(b"MZ")
    (ac_dir / "EasyAntiCheat_EOS.exe").write_bytes(b"\x00")
    res_ac = subprocess.run(
        [sys.executable, "-I", str(WORKER_SCRIPT), str(fake_root), "999999", str(ac_exe)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=8,
    )
    assert res_ac.returncode == 1
    assert res_ac.stderr == ""
    ac_error = json.loads(res_ac.stdout)["error"]
    assert "Anti-Cheat (EasyAntiCheat)" in ac_error
    assert "OCR" in ac_error

    # (c) Live Unity game process -> in v2, Unity is supported ("unity.js", "auto_discover.js")
    # so it passes safety.preflight_check & detector.detect_engine and reaches _import_frida()!
    cmd_src = Path(os.environ.get("ComSpec", r"C:\Windows\System32\cmd.exe"))
    assert cmd_src.is_file()
    unity_dir = tmp_path / "UnitySample"
    unity_dir.mkdir()
    unity_exe = unity_dir / "UnitySample.exe"
    shutil.copy2(cmd_src, unity_exe)
    (unity_dir / "UnityPlayer.dll").write_bytes(b"MZ")

    unity_proc = subprocess.Popen(
        [str(unity_exe), "/q", "/k"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        res_unity = subprocess.run(
            [
                sys.executable,
                "-I",
                str(WORKER_SCRIPT),
                str(fake_root),
                str(unity_proc.pid),
                str(unity_exe),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=8,
        )
        assert res_unity.returncode == 1
        assert res_unity.stderr == ""
        assert (
            json.loads(res_unity.stdout)["error"]
            == "Thiếu thư viện Frida cho Text Hook. Hãy mở Quản lý mô hình để cài đặt bổ sung."
        )
        assert unity_proc.poll() is None
    finally:
        if unity_proc.poll() is None:
            unity_proc.terminate()
            unity_proc.wait(timeout=3)

    # (d) Live non-GDI native process (cmd.exe uses MinWin API sets without Win32 text/loader DLLs) ->
    # in v2, classified as unknown_native ("auto_discover.js") and proceeds into _import_frida()!
    nogdi_dir = tmp_path / "NoGdiSample"
    nogdi_dir.mkdir()
    nogdi_exe = nogdi_dir / "NoGdiSample.exe"
    shutil.copy2(cmd_src, nogdi_exe)

    nogdi_proc = subprocess.Popen(
        [str(nogdi_exe), "/q", "/k"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        res_nogdi = subprocess.run(
            [
                sys.executable,
                "-I",
                str(WORKER_SCRIPT),
                str(fake_root),
                str(nogdi_proc.pid),
                str(nogdi_exe),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=8,
        )
        assert res_nogdi.returncode == 1
        assert res_nogdi.stderr == ""
        assert (
            json.loads(res_nogdi.stdout)["error"]
            == "Thiếu thư viện Frida cho Text Hook. Hãy mở Quản lý mô hình để cài đặt bổ sung."
        )
    finally:
        if nogdi_proc.poll() is None:
            nogdi_proc.terminate()
            nogdi_proc.wait(timeout=3)

    # (e) Live Win32 GDI process (python.exe) against fake_root with missing frida ->
    # passes preflight & detector, reaches _import_frida(), and emits Vietnamese missing-Frida guidance
    # (proving <root>/models/live-runtime precedence under `python -I`).
    gdi_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.readline()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        res_no_frida = subprocess.run(
            [
                sys.executable,
                "-I",
                str(WORKER_SCRIPT),
                str(fake_root),
                str(gdi_proc.pid),
                str(Path(sys.executable).resolve()),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=8,
        )
        assert res_no_frida.returncode == 1
        assert res_no_frida.stderr == ""
        assert (
            json.loads(res_no_frida.stdout)["error"]
            == "Thiếu thư viện Frida cho Text Hook. Hãy mở Quản lý mô hình để cài đặt bổ sung."
        )
    finally:
        if gdi_proc.poll() is None:
            gdi_proc.terminate()
            gdi_proc.wait(timeout=3)

    # (f) An EngineProfile carrying an explicit unsupported_reason STILL exits before _import_frida()!
    from core.hook import detector, safety, worker

    orig_preflight = safety.preflight_check
    orig_detect = detector.detect_engine
    orig_import = worker._import_frida
    try:
        safety.preflight_check = lambda _pid, _exe: 64  # type: ignore[assignment]
        detector.detect_engine = lambda _exe: detector.EngineProfile(  # type: ignore[assignment]
            "unknown_native",
            "Blocked Profile",
            (),
            "Engine này bị chặn trước khi nạp Frida.",
        )

        def _forbid_frida() -> object:
            raise AssertionError("_import_frida() must NOT run when unsupported_reason is set")

        worker._import_frida = _forbid_frida  # type: ignore[assignment]
        out_blocked = io.StringIO()
        rc_blocked = worker.run_worker(fake_root, 1234, missing_exe, stdout=out_blocked)
        assert rc_blocked == 1
        assert json.loads(out_blocked.getvalue()) == {
            "error": "Engine này bị chặn trước khi nạp Frida."
        }
    finally:
        safety.preflight_check = orig_preflight  # type: ignore[assignment]
        detector.detect_engine = orig_detect  # type: ignore[assignment]
        worker._import_frida = orig_import  # type: ignore[assignment]


def test_worker_live_attaches_gdi_game_streams_jsonl_and_detaches_on_stdin_close() -> None:
    child_code = """
import ctypes
from ctypes import wintypes
import sys
import threading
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

phase = 0
phase_lock = threading.Lock()
done = threading.Event()

def reader() -> None:
    global phase
    while True:
        cmd = sys.stdin.readline()
        if not cmd:
            done.set()
            return
        cmd = cmd.strip()
        if cmd == "LINE2":
            with phase_lock:
                phase = 1
        elif cmd == "AFTER_DETACH":
            with phase_lock:
                phase = 2
            done.set()
            return

threading.Thread(target=reader, daemon=True).start()
sys.stdout.write("READY\\n")
sys.stdout.flush()

line1 = "【アトリ】「テスト成功！」"
line2 = "「二行目です。」"

while not done.is_set():
    with phase_lock:
        cur = phase
    text = line1 if cur == 0 else line2
    gdi32.TextOutW(hdc, 0, 0, text, len(text))
    time.sleep(0.05)

for _ in range(4):
    gdi32.TextOutW(hdc, 0, 0, "「解除後も正常」", 8)

gdi32.DeleteDC(hdc)
sys.stdout.write("ALIVE_OK\\n")
sys.stdout.flush()
"""
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    worker_proc = None
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "READY"

        worker_proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(WORKER_SCRIPT),
                str(ROOT_DIR),
                str(child.pid),
                str(Path(sys.executable).resolve()),
            ],
            cwd=ROOT_DIR,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        assert worker_proc.stdout is not None and worker_proc.stdin is not None

        received: list[dict[str, object]] = []
        line_ready = Event()

        def _collect_worker_lines() -> None:
            assert worker_proc is not None and worker_proc.stdout is not None
            for raw_line in worker_proc.stdout:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                received.append(json.loads(raw_line))
                line_ready.set()

        collector = Thread(target=_collect_worker_lines, daemon=True)
        collector.start()

        deadline = time.monotonic() + 8.0
        while not received and time.monotonic() < deadline:
            line_ready.wait(timeout=0.1)
        assert len(received) >= 1, f"Timed out waiting for first GDI hook JSONL line; got {received}"

        ev1 = received[0]
        assert "error" not in ev1, f"Worker emitted unexpected error: {ev1}"
        assert ev1["pid"] == child.pid
        assert ev1["hook"] == "GDI:TextOutW"
        assert isinstance(ev1["stream"], str) and re.match(r"^gdi:TextOutW\|.+\+0x[0-9a-f]+$", ev1["stream"])
        assert ev1["speaker"] == "アトリ"
        assert ev1["text"] == "「テスト成功！」"
        assert ev1["auto_select"] is False
        assert isinstance(ev1["priority"], int) and ev1["priority"] > 50

        line_ready.clear()
        count_before_line2 = len(received)
        child.stdin.write("LINE2\n")
        child.stdin.flush()

        deadline = time.monotonic() + 5.0
        while not any(e.get("text") == "「二行目です。」" for e in received[count_before_line2:]) and (
            time.monotonic() < deadline
        ):
            line_ready.wait(timeout=0.1)
            line_ready.clear()

        ev2 = next((e for e in received if e.get("text") == "「二行目です。」"), None)
        assert ev2 is not None, f"Second GDI line not received: {received}"
        assert ev2["pid"] == child.pid
        assert ev2["stream"] == ev1["stream"]
        assert ev2["speaker"] == ""
        assert ev2["auto_select"] is False

        # Close worker stdin -> clean dispose/unload/detach and exit code 0
        worker_proc.stdin.close()
        assert worker_proc.wait(timeout=5.0) == 0
        collector.join(timeout=2.0)
        assert worker_proc.stderr is not None and worker_proc.stderr.read() == ""
        assert not any("error" in e for e in received)

        # Target game process must remain alive and able to call TextOutW post-detach!
        assert child.poll() is None, "Target process crashed during Frida worker detach!"
        child.stdin.write("AFTER_DETACH\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "ALIVE_OK"
        assert child.wait(timeout=3.0) == 0
    finally:
        if worker_proc is not None and worker_proc.poll() is None:
            worker_proc.terminate()
            worker_proc.wait(timeout=3)
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3)


def test_unknown_gdi_watchdog_fires_when_zero_streams_and_disarms_once_any_valid_stream_arrives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    assert worker.DEFAULT_WATCHDOG_SECONDS == 12.0
    assert worker.DEFAULT_POLL_STEP_SECONDS == 0.1

    fake_exe = tmp_path / "CustomRendererGame.exe"
    fake_exe.write_bytes(b"MZ")

    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile("unknown_gdi", "Win32 GDI Fallback", ("win32_gdi.js",), None),
    )

    # Case 1: Zero valid streams (even if technical noise arrives) -> watchdog fires & detaches cleanly
    callbacks_1: dict[str, object] = {}
    dispose_mock_1 = Mock()
    script_1 = Mock()
    script_1.exports_sync = SimpleNamespace(dispose=dispose_mock_1)
    script_1.on.side_effect = lambda sig, cb: callbacks_1.setdefault(f"script:{sig}", cb)

    def load_with_noise_only() -> None:
        msg_cb = callbacks_1["script:message"]
        assert callable(msg_cb)
        # Technical noise ("60 FPS") is rejected by clean_hook_event -> must NOT disarm watchdog
        msg_cb(
            {
                "type": "send",
                "payload": {
                    "type": "text_event",
                    "stream": "gdi:TextOutW|game.exe+0x1000",
                    "hook": "GDI:TextOutW",
                    "text": "60 FPS",
                },
            },
            None,
        )

    script_1.load.side_effect = load_with_noise_only
    session_1 = Mock()
    session_1.on.side_effect = lambda sig, cb: callbacks_1.setdefault(f"session:{sig}", cb)
    session_1.create_script.return_value = script_1

    fake_frida_1 = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=Mock(return_value=session_1),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida_1)

    out1 = io.StringIO()
    with _blocking_stdin() as (stdin_1, _close_w1):
        rc1 = worker.run_worker(
            ROOT_DIR,
            1234,
            fake_exe,
            stdin=stdin_1,
            stdout=out1,
            watchdog_seconds=0.22,
            poll_step_seconds=0.04,
        )

    assert rc1 == 1
    lines_1 = [json.loads(line) for line in out1.getvalue().splitlines() if line.strip()]
    assert lines_1 == [
        {
            "error": (
                "Không bắt được luồng chữ tự động (game dùng bộ vẽ chữ riêng chưa hỗ trợ) "
                "— Hãy tắt Text Hook để dịch bằng OCR."
            )
        }
    ]
    dispose_mock_1.assert_called_once_with()
    script_1.unload.assert_called_once_with()
    session_1.detach.assert_called_once_with()

    # Case 2: One valid stream arrives early, then silence longer than watchdog_seconds ->
    # watchdog is permanently disarmed and worker exits 0 when stdin closes!
    callbacks_2: dict[str, object] = {}
    dispose_mock_2 = Mock()
    script_2 = Mock()
    script_2.exports_sync = SimpleNamespace(dispose=dispose_mock_2)
    script_2.on.side_effect = lambda sig, cb: callbacks_2.setdefault(f"script:{sig}", cb)

    def load_with_valid_dialogue() -> None:
        msg_cb = callbacks_2["script:message"]
        assert callable(msg_cb)
        msg_cb(
            {
                "type": "send",
                "payload": {
                    "type": "text_event",
                    "stream": "gdi:TextOutW|game.exe+0x2040",
                    "hook": "GDI:TextOutW",
                    "text": "「有効な台詞です。」",
                },
            },
            None,
        )

    script_2.load.side_effect = load_with_valid_dialogue
    session_2 = Mock()
    session_2.on.side_effect = lambda sig, cb: callbacks_2.setdefault(f"session:{sig}", cb)
    session_2.create_script.return_value = script_2

    fake_frida_2 = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=Mock(return_value=session_2),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida_2)

    out2 = io.StringIO()
    with _blocking_stdin() as (stdin_2, close_w2):

        def close_stdin_after_watchdog_window() -> None:
            # Sleep well past watchdog_seconds=0.18 to prove permanent disarming
            time.sleep(0.35)
            close_w2()

        closer = Thread(target=close_stdin_after_watchdog_window, daemon=True)
        closer.start()
        rc2 = worker.run_worker(
            ROOT_DIR,
            4321,
            fake_exe,
            stdin=stdin_2,
            stdout=out2,
            watchdog_seconds=0.18,
            poll_step_seconds=0.04,
        )
        closer.join(timeout=2.0)

    assert rc2 == 0
    lines_2 = [json.loads(line) for line in out2.getvalue().splitlines() if line.strip()]
    assert len(lines_2) == 1
    assert "error" not in lines_2[0]
    assert lines_2[0]["pid"] == 4321
    assert lines_2[0]["text"] == "「有効な台詞です。」"
    dispose_mock_2.assert_called_once_with()
    script_2.unload.assert_called_once_with()
    session_2.detach.assert_called_once_with()


@pytest.mark.parametrize(
    ("exc_attr", "expected_msg"),
    [
        (
            "PermissionDeniedError",
            "Game đang chạy quyền Administrator — hãy mở game ở quyền thường hoặc tắt Text Hook để dùng OCR.",
        ),
        (
            "ProcessNotFoundError",
            "Tiến trình game đã chọn không còn hoạt động hoặc đã thoát.",
        ),
    ],
)
def test_worker_maps_frida_attach_errors_to_vietnamese_messages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc_attr: str,
    expected_msg: str,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    fake_exe = tmp_path / "Game.exe"
    fake_exe.write_bytes(b"MZ")
    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile("renpy", "Ren'Py", ("renpy.js",), None),
    )

    perm_cls = type("PermissionDeniedError", (Exception,), {})
    not_found_cls = type("ProcessNotFoundError", (Exception,), {})
    target_cls = perm_cls if exc_attr == "PermissionDeniedError" else not_found_cls

    fake_frida = SimpleNamespace(
        PermissionDeniedError=perm_cls,
        ProcessNotFoundError=not_found_cls,
        attach=Mock(side_effect=target_cls("attach failed")),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    with _blocking_stdin() as (stdin_pipe, _close_w):
        rc = worker.run_worker(ROOT_DIR, 777, fake_exe, stdin=stdin_pipe, stdout=out)

    assert rc == 1
    assert json.loads(out.getvalue()) == {"error": expected_msg}


def test_worker_reports_unexpected_target_detach_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    fake_exe = tmp_path / "RenpyGame.exe"
    fake_exe.write_bytes(b"MZ")
    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile("renpy", "Ren'Py", ("renpy.js",), None),
    )

    callbacks: dict[str, object] = {}
    dispose_mock = Mock()
    script = Mock()
    script.exports_sync = SimpleNamespace(dispose=dispose_mock)
    script.on.side_effect = lambda sig, cb: callbacks.setdefault(f"script:{sig}", cb)

    def trigger_detach_after_load() -> None:
        def _fire() -> None:
            time.sleep(0.05)
            detach_cb = callbacks["session:detached"]
            assert callable(detach_cb)
            detach_cb("process-terminated", None)

        Thread(target=_fire, daemon=True).start()

    script.load.side_effect = trigger_detach_after_load
    session = Mock()
    session.on.side_effect = lambda sig, cb: callbacks.setdefault(f"session:{sig}", cb)
    session.create_script.return_value = script

    fake_frida = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=Mock(return_value=session),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    with _blocking_stdin() as (stdin_pipe, _close_w):
        rc = worker.run_worker(ROOT_DIR, 888, fake_exe, stdin=stdin_pipe, stdout=out)

    assert rc == 1
    assert json.loads(out.getvalue()) == {"error": "Game đã đóng hoặc ngắt kết nối khỏi Text Hook."}
    dispose_mock.assert_called_once_with()
    script.unload.assert_called_once_with()
    session.detach.assert_called_once_with()


def test_unknown_gdi_watchdog_pauses_while_target_window_is_unfocused_and_expires_once_active(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    fake_exe = tmp_path / "EventDrivenGdiVN.exe"
    fake_exe.write_bytes(b"MZ")
    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile("unknown_gdi", "Win32 GDI Fallback", ("win32_gdi.js",), None),
    )

    is_active = False
    monkeypatch.setattr(worker, "_is_target_active_for_watchdog", lambda _pid: is_active)

    script_loaded = Event()
    dispose_mock = Mock()
    script = Mock()
    script.exports_sync = SimpleNamespace(dispose=dispose_mock)
    script.load.side_effect = script_loaded.set

    session = Mock()
    session.create_script.return_value = script

    fake_frida = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=Mock(return_value=session),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    worker_done = Event()
    rc_box: list[int] = []

    with _blocking_stdin() as (stdin_pipe, _close_w):

        def _run() -> None:
            try:
                rc_box.append(
                    worker.run_worker(
                        ROOT_DIR,
                        5555,
                        fake_exe,
                        stdin=stdin_pipe,
                        stdout=out,
                        watchdog_seconds=0.12,
                        poll_step_seconds=0.025,
                    )
                )
            finally:
                worker_done.set()

        runner = Thread(target=_run, daemon=True)
        runner.start()
        assert script_loaded.wait(timeout=2.0)

        # Keep game unfocused for 0.20s (> watchdog_seconds=0.12): watchdog MUST NOT expire.
        time.sleep(0.20)
        assert not worker_done.is_set(), f"Watchdog falsely expired while game window was unfocused: {out.getvalue()}"
        assert out.getvalue() == ""
        dispose_mock.assert_not_called()

        # Once game window becomes active/foreground, watchdog accumulates 0.12s and expires cleanly.
        is_active = True
        assert worker_done.wait(timeout=1.5), "Watchdog did not expire after target window became active"
        runner.join(timeout=1.0)

    assert rc_box == [1]
    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert lines == [{"error": worker._MSG_WATCHDOG_ZERO_STREAMS}]
    dispose_mock.assert_called_once_with()
    script.unload.assert_called_once_with()
    session.detach.assert_called_once_with()


def test_worker_bidirectional_stdin_discover_and_shutdown_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    fake_exe = tmp_path / "CustomGame.exe"
    fake_exe.write_bytes(b"MZ")
    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile(
            "unknown_native", "Unknown Native", ("auto_discover.js",), None, False
        ),
    )

    callbacks: dict[str, object] = {}
    script_loaded = Event()
    dispose_mock = Mock()
    discover_calls: list[tuple[list[dict[str, object]], int]] = []
    discover_mode = "miss"
    hit_rpc_entered = Event()
    allow_hit_complete = Event()

    def fake_discover_hooks(patterns: list[dict[str, object]], timeout_ms: int = 5000) -> dict[str, object]:
        discover_calls.append((patterns, timeout_ms))
        if discover_mode == "miss":
            return {"ok": False, "pages": 0}
        if discover_mode == "hit":
            hit_rpc_entered.set()

            def _fire_hit() -> None:
                allow_hit_complete.wait(timeout=3.0)
                time.sleep(0.02)
                msg_cb = callbacks["script:message"]
                assert callable(msg_cb)
                msg_cb(
                    {
                        "type": "send",
                        "payload": {
                            "type": "auto_hook_found",
                            "spec": "auto:CustomGame.exe+0x4020|rcx|utf-16-le",
                        },
                    },
                    None,
                )
                msg_cb(
                    {
                        "type": "send",
                        "payload": {
                            "type": "text_event",
                            "stream": "auto:CustomGame.exe+0x4020|rcx|utf-16-le",
                            "hook": "AutoHook",
                            "label": "Auto OCR (CustomGame.exe+0x4020)",
                            "text": "「おはよう！」",
                            "auto_select": True,
                            "priority": 94,
                        },
                    },
                    None,
                )

            Thread(target=_fire_hit, daemon=True).start()
            return {"ok": True, "pages": 3}
        if discover_mode == "timeout":
            def _fire_timeout() -> None:
                time.sleep(0.02)
                msg_cb = callbacks["script:message"]
                assert callable(msg_cb)
                msg_cb(
                    {
                        "type": "send",
                        "payload": {"type": "auto_discover_timeout"},
                    },
                    None,
                )

            Thread(target=_fire_timeout, daemon=True).start()
            return {"ok": True, "pages": 2}
        return {"ok": False, "pages": 0}

    script = Mock()
    script.exports_sync = SimpleNamespace(
        dispose=dispose_mock,
        apply_auto_hooks=Mock(return_value=0),
        discover_hooks=fake_discover_hooks,
    )
    script.on.side_effect = lambda sig, cb: callbacks.setdefault(f"script:{sig}", cb)
    script.load.side_effect = script_loaded.set

    session = Mock()
    session.on.side_effect = lambda sig, cb: callbacks.setdefault(f"session:{sig}", cb)
    session.create_script.return_value = script

    fake_frida = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=Mock(return_value=session),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    rc_box: list[int] = []
    worker_done = Event()

    def _parsed_lines() -> list[dict[str, object]]:
        return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]

    with _interactive_stdin() as (stdin_pipe, send_cmd, _close_w):

        def _run() -> None:
            try:
                rc_box.append(
                    worker.run_worker(
                        tmp_path,
                        2468,
                        fake_exe,
                        stdin=stdin_pipe,
                        stdout=out,
                        watchdog_seconds=5.0,
                        poll_step_seconds=0.02,
                    )
                )
            finally:
                worker_done.set()

        runner = Thread(target=_run, daemon=True)
        runner.start()
        assert script_loaded.wait(timeout=2.0)

        # 1. Sample too short (< 4 non-space chars) -> immediate discover_empty, 0 RPC calls
        send_cmd({"cmd": "discover", "samples": ["Hi", "「あ」"]})
        deadline = time.monotonic() + 1.5
        while len(_parsed_lines()) < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _parsed_lines() == [
            {
                "pid": 2468,
                "status": "discover_empty",
                "message": "Không đọc được câu thoại mẫu đủ dài trên màn hình để dò RAM.",
            }
        ]
        assert len(discover_calls) == 0

        # 2. 0 pages matched in RAM -> discovering followed by discover_empty (worker stays alive!)
        discover_mode = "miss"
        send_cmd({"cmd": "discover", "samples": ["「おはよう！」"]})
        deadline = time.monotonic() + 1.5
        while len(_parsed_lines()) < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        lines_after_miss = _parsed_lines()
        assert lines_after_miss[1] == {
            "pid": 2468,
            "status": "discovering",
            "message": "Đang quét RAM tìm hàm thoại bằng OCR...",
        }
        assert lines_after_miss[2] == {
            "pid": 2468,
            "status": "discover_empty",
            "message": "Không tìm thấy chuỗi thoại mẫu trong RAM (game có thể nén/mã hóa chữ) — hãy dùng OCR.",
        }
        assert len(discover_calls) == 1
        assert discover_calls[0][1] == 5000
        assert not worker_done.is_set()

        # 3. Monitor timeout -> discovering followed by timeout discover_empty (worker stays alive!)
        discover_mode = "timeout"
        send_cmd({"cmd": "discover", "samples": ["「おはよう！」"]})
        deadline = time.monotonic() + 1.5
        while len(_parsed_lines()) < 5 and time.monotonic() < deadline:
            time.sleep(0.02)
        lines_after_timeout = _parsed_lines()
        assert lines_after_timeout[3]["status"] == "discovering"
        assert lines_after_timeout[4] == {
            "pid": 2468,
            "status": "discover_empty",
            "message": "Chưa bắt được hàm thoại (hãy chuyển sang câu thoại tiếp theo rồi thử lại, hoặc tắt Text Hook để dùng OCR).",
        }
        assert not worker_done.is_set()

        # 4. Successful discovery + concurrent duplicate valid discover command while active:
        #    duplicate command re-emits status="discovering" (NOT _MSG_DISCOVER_SHORT_SAMPLE)
        #    and does NOT invoke discover_hooks a second time!
        calls_before_hit = len(discover_calls)
        discover_mode = "hit"
        send_cmd({"cmd": "discover", "samples": ["「おはよう！」"]})
        assert hit_rpc_entered.wait(timeout=1.5)
        assert len(discover_calls) == calls_before_hit + 1

        send_cmd({"cmd": "discover", "samples": ["「もう一度スキャン！」"]})
        deadline = time.monotonic() + 1.5
        while len(_parsed_lines()) < 7 and time.monotonic() < deadline:
            time.sleep(0.02)
        lines_during_hit = _parsed_lines()
        assert lines_during_hit[5] == {
            "pid": 2468,
            "status": "discovering",
            "message": "Đang quét RAM tìm hàm thoại bằng OCR...",
        }
        assert lines_during_hit[6] == {
            "pid": 2468,
            "status": "discovering",
            "message": "Đang quét RAM tìm hàm thoại bằng OCR...",
        }
        assert len(discover_calls) == calls_before_hit + 1

        allow_hit_complete.set()
        deadline = time.monotonic() + 1.5
        while len(_parsed_lines()) < 9 and time.monotonic() < deadline:
            time.sleep(0.02)
        lines_after_hit = _parsed_lines()
        assert len(discover_calls) == calls_before_hit + 1
        assert lines_after_hit[7] == {
            "pid": 2468,
            "status": "discovered",
            "auto_hook": "auto:CustomGame.exe+0x4020|rcx|utf-16-le",
            "message": "Đã khóa thành công hàm thoại mới trong RAM!",
        }
        assert lines_after_hit[8]["pid"] == 2468
        assert lines_after_hit[8]["stream"] == "auto:CustomGame.exe+0x4020|rcx|utf-16-le"
        assert lines_after_hit[8]["text"] == "「おはよう！」"
        assert lines_after_hit[8]["auto_select"] is True
        assert lines_after_hit[8]["priority"] == 94

        # 5. Explicit {"cmd": "shutdown"} cleanly detaches and exits 0!
        send_cmd({"cmd": "shutdown"})
        assert worker_done.wait(timeout=2.0)
        runner.join(timeout=1.0)

    assert rc_box == [0]
    dispose_mock.assert_called_once_with()
    script.unload.assert_called_once_with()
    session.detach.assert_called_once_with()


def test_worker_replays_saved_auto_hooks_and_runs_dotnet_probe_on_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.hook import worker
    from core.hook.auto_hook_store import SavedHookConfig, save_hook_config, stream_config_path
    from core.hook.detector import EngineProfile

    fake_root = tmp_path / "root"
    fake_root.mkdir()
    game_dir = tmp_path / "StardewLike"
    game_dir.mkdir()
    fake_exe = game_dir / "StardewLike.exe"
    fake_exe.write_bytes(b"MZ")
    rt_cfg_path = game_dir / "StardewLike.runtimeconfig.json"
    rt_cfg_path.write_text("{}", encoding="utf-8")

    saved_spec = "auto:StardewLike.exe+0x14a8c0|rcx|utf-16-le"
    save_hook_config(
        stream_config_path(fake_root, fake_exe),
        SavedHookConfig(dialogue_stream=saved_spec, speaker_stream=None, auto_hooks=(saved_spec,)),
    )

    fake_probe_dll = tmp_path / "dotnet_probe_test.dll"
    fake_probe_dll.write_bytes(b"MZ")

    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile(
            "dotnet",
            ".NET / MonoGame",
            ("dotnet.js", "win32_gdi.js", "auto_discover.js"),
            None,
            False,
        ),
    )
    monkeypatch.setattr(
        "core.hook.dotnet_probe.ensure_dotnet_probe_binary",
        lambda cache_dir: fake_probe_dll,
    )

    observed_temp_paths: list[Path] = []
    expected_descriptors = [
        {
            "stream": "dotnet:StardewValley.DialogueBox",
            "addr": "0x7ff001234000",
            "methodHandle": "0x7ff009999000",
            "argIndex": 1,
            "isStatic": False,
            "argKind": "string",
            "priority": 98,
            "autoSelect": True,
        }
    ]

    def fake_run_dotnet_probe(dll_str: str, rt_str: str, out_json_str: str) -> bool:
        assert dll_str == str(fake_probe_dll)
        assert rt_str == str(rt_cfg_path)
        out_p = Path(out_json_str)
        observed_temp_paths.append(out_p)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(expected_descriptors), encoding="utf-8")
        return True

    apply_auto_mock = Mock(return_value=1)
    install_dotnet_mock = Mock(return_value=1)
    dispose_mock = Mock()
    startup_done = Event()

    script = Mock()
    script.exports_sync = SimpleNamespace(
        dispose=dispose_mock,
        apply_auto_hooks=apply_auto_mock,
        run_dotnet_probe=fake_run_dotnet_probe,
        install_dotnet_hooks=lambda descs: (install_dotnet_mock(descs), startup_done.set())[0],
    )
    session = Mock()
    session.create_script.return_value = script

    fake_frida = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=Mock(return_value=session),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    with _interactive_stdin() as (stdin_pipe, send_cmd, _close_w):
        rc_box: list[int] = []

        def _run() -> None:
            rc_box.append(
                worker.run_worker(
                    fake_root,
                    31337,
                    fake_exe,
                    stdin=stdin_pipe,
                    stdout=out,
                    watchdog_seconds=5.0,
                    poll_step_seconds=0.02,
                )
            )

        t = Thread(target=_run, daemon=True)
        t.start()
        assert startup_done.wait(timeout=2.0)
        send_cmd({"cmd": "shutdown"})
        t.join(timeout=2.0)

    assert rc_box == [0]
    apply_auto_mock.assert_called_once_with([saved_spec])
    install_dotnet_mock.assert_called_once_with(expected_descriptors)
    assert len(observed_temp_paths) == 1
    assert not observed_temp_paths[0].exists(), "Temporary .NET probe JSON file must be unlinked"


def test_worker_attaches_to_verified_chromium_renderer_child_and_stamps_browser_pid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    game_dir = tmp_path / "RpgMakerMZ"
    game_dir.mkdir()
    fake_exe = game_dir / "Game.exe"
    fake_exe.write_bytes(b"MZ")

    browser_pid = 9001
    renderer_pid = 9002
    verified_children: list[tuple[int, Path]] = []
    poll_count = 0

    def fake_find_renderers(b_pid: int, exe_path: Path) -> list[int]:
        nonlocal poll_count
        assert b_pid == browser_pid
        poll_count += 1
        # Simulate renderer child spawning on second poll!
        return [browser_pid] if poll_count == 1 else [renderer_pid]

    def fake_verify_child(c_pid: int, allowed_root: Path) -> int:
        verified_children.append((c_pid, allowed_root))
        return 64

    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr("core.hook.safety.verify_child_process", fake_verify_child)
    monkeypatch.setattr("core.hook.detector.find_chromium_renderer_pids", fake_find_renderers)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile(
            "webview", "NW.js / Electron", ("webview.js", "auto_discover.js"), None, True
        ),
    )

    callbacks: dict[str, object] = {}
    dispose_mock = Mock()
    script = Mock()
    script.exports_sync = SimpleNamespace(dispose=dispose_mock, apply_auto_hooks=Mock(return_value=0))
    script.on.side_effect = lambda sig, cb: callbacks.setdefault(f"script:{sig}", cb)

    emitted_ready = Event()

    def on_load() -> None:
        msg_cb = callbacks["script:message"]
        assert callable(msg_cb)
        msg_cb(
            {
                "type": "send",
                "payload": {
                    "type": "text_event",
                    "stream": "webview:rmmv_message",
                    "hook": "RMMZ",
                    "speaker": "アトリ",
                    "text": "「レンダラー子プロセスから送信！」",
                    "auto_select": True,
                    "priority": 98,
                },
            },
            None,
        )
        emitted_ready.set()

    script.load.side_effect = on_load
    session = Mock()
    session.on.side_effect = lambda sig, cb: callbacks.setdefault(f"session:{sig}", cb)
    session.create_script.return_value = script

    attach_mock = Mock(return_value=session)
    fake_frida = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=attach_mock,
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    with _interactive_stdin() as (stdin_pipe, send_cmd, _close_w):
        rc_box: list[int] = []

        def _run() -> None:
            rc_box.append(
                worker.run_worker(
                    tmp_path,
                    browser_pid,
                    fake_exe,
                    stdin=stdin_pipe,
                    stdout=out,
                    watchdog_seconds=5.0,
                    poll_step_seconds=0.02,
                )
            )

        t = Thread(target=_run, daemon=True)
        t.start()
        assert emitted_ready.wait(timeout=3.0)
        send_cmd({"cmd": "shutdown"})
        t.join(timeout=2.0)

    assert rc_box == [0]
    assert poll_count >= 2
    assert verified_children == [(renderer_pid, fake_exe.resolve().parent)]
    attach_mock.assert_called_once_with(renderer_pid)

    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["pid"] == browser_pid  # Main window PID stamped, NOT renderer_pid!
    assert lines[0]["speaker"] == "アトリ"
    assert lines[0]["text"] == "「レンダラー子プロセスから送信！」"


def test_worker_emits_nonfatal_watchdog_no_stream_once_when_auto_discover_present(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    fake_exe = tmp_path / "CustomSlateUEGame.exe"
    fake_exe.write_bytes(b"MZ")
    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile(
            "unknown_native", "Unknown Native", ("auto_discover.js",), None, False
        ),
    )
    monkeypatch.setattr(worker, "_is_target_active_for_watchdog", lambda _pid: True)

    dispose_mock = Mock()
    script_loaded = Event()
    script = Mock()
    script.exports_sync = SimpleNamespace(dispose=dispose_mock, apply_auto_hooks=Mock(return_value=0))
    script.load.side_effect = script_loaded.set
    session = Mock()
    session.create_script.return_value = script

    fake_frida = SimpleNamespace(
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        ProcessNotFoundError=type("ProcessNotFoundError", (Exception,), {}),
        attach=Mock(return_value=session),
    )
    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    worker_done = Event()
    rc_box: list[int] = []

    with _interactive_stdin() as (stdin_pipe, send_cmd, _close_w):

        def _run() -> None:
            try:
                rc_box.append(
                    worker.run_worker(
                        tmp_path,
                        5555,
                        fake_exe,
                        stdin=stdin_pipe,
                        stdout=out,
                        watchdog_seconds=0.10,
                        poll_step_seconds=0.025,
                    )
                )
            finally:
                worker_done.set()

        t = Thread(target=_run, daemon=True)
        t.start()
        assert script_loaded.wait(timeout=2.0)

        # Wait well past 2x watchdog_seconds: must emit non-fatal status ONCE and stay alive!
        time.sleep(0.30)
        assert not worker_done.is_set(), "Worker must stay alive after non-fatal watchdog_no_stream"
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        assert lines == [
            {
                "pid": 5555,
                "status": "watchdog_no_stream",
                "message": (
                    "Chưa thấy luồng chữ tự động — hãy bấm 'Tự dò bằng OCR' khi hộp thoại đang hiện, "
                    "hoặc tắt Text Hook để dùng OCR."
                ),
            }
        ]

        send_cmd({"cmd": "shutdown"})
        assert worker_done.wait(timeout=2.0)
        t.join(timeout=1.0)

    assert rc_box == [0]
    dispose_mock.assert_called_once_with()
    script.unload.assert_called_once_with()
    session.detach.assert_called_once_with()


@pytest.mark.parametrize(
    ("stage", "exc_kind", "raw_msg", "expected_msg"),
    [
        (
            "attach",
            "RuntimeError",
            "unexpected error allocating memory in target process (VirtualAllocEx returned 0x00000005)",
            None,  # resolved dynamically to worker._MSG_PROCESS_PROTECTED
        ),
        (
            "attach",
            "PermissionDeniedError",
            "unexpected error allocating memory in target process (VirtualAllocEx returned 0x00000005)",
            None,
        ),
        (
            "load",
            "RuntimeError",
            "WriteProcessMemory returned 0x00000005 (Access is denied)",
            None,
        ),
        (
            "attach",
            "RuntimeError",
            "some unrelated transport failure",
            "some unrelated transport failure",
        ),
    ],
)
def test_worker_maps_virtualallocex_access_denied_to_protected_process_message(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stage: str,
    exc_kind: str,
    raw_msg: str,
    expected_msg: str | None,
) -> None:
    from core.hook import worker
    from core.hook.detector import EngineProfile

    fake_exe = tmp_path / "UnityGame.exe"
    fake_exe.write_bytes(b"MZ")
    monkeypatch.setattr("core.hook.safety.preflight_check", lambda pid, exe: 64)
    monkeypatch.setattr(
        "core.hook.detector.detect_engine",
        lambda exe: EngineProfile("unity", "Unity", ("unity.js", "auto_discover.js"), None),
    )

    perm_cls = type("PermissionDeniedError", (Exception,), {})
    not_found_cls = type("ProcessNotFoundError", (Exception,), {})
    exc_cls = perm_cls if exc_kind == "PermissionDeniedError" else RuntimeError

    if stage == "attach":
        fake_frida = SimpleNamespace(
            PermissionDeniedError=perm_cls,
            ProcessNotFoundError=not_found_cls,
            attach=Mock(side_effect=exc_cls(raw_msg)),
        )
    else:
        script = Mock()
        script.exports_sync = SimpleNamespace(dispose=Mock())
        script.load = Mock(side_effect=exc_cls(raw_msg))
        session = Mock()
        session.create_script = Mock(return_value=script)
        fake_frida = SimpleNamespace(
            PermissionDeniedError=perm_cls,
            ProcessNotFoundError=not_found_cls,
            attach=Mock(return_value=session),
        )

    monkeypatch.setattr(worker, "_import_frida", lambda: fake_frida)

    out = io.StringIO()
    with _blocking_stdin() as (stdin_pipe, _close_w):
        rc = worker.run_worker(ROOT_DIR, 777, fake_exe, stdin=stdin_pipe, stdout=out)

    assert rc == 1
    assert json.loads(out.getvalue()) == {
        "error": worker._MSG_PROCESS_PROTECTED if expected_msg is None else expected_msg
    }

