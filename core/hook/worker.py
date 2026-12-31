"""Isolated process entry point for Frida-based Windows game text hooking."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import site
import sys
from threading import Event, Lock, Thread
from time import monotonic, time_ns
from typing import Any, TextIO
import unicodedata

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"

DEFAULT_WATCHDOG_SECONDS = 12.0
DEFAULT_POLL_STEP_SECONDS = 0.1
DEFAULT_DISCOVER_TIMEOUT_MS = 5000
RENDERER_RESOLVE_TIMEOUT_SECONDS = 2.0
RENDERER_RESOLVE_STEP_SECONDS = 0.2

MAX_DISCOVERY_SAMPLES = 3
MIN_DISCOVERY_NON_WS_CHARS = 4
_DISCOVERY_ENCODINGS: tuple[str, ...] = ("utf-16-le", "utf-8", "utf-32-le", "cp932")
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_OUTER_SAMPLE_STRIP_CHARS = " \t\r\n「」『』“”\"'‘’()[]【】《》〈〉"

_MSG_MISSING_FRIDA = "Thiếu thư viện Frida cho Text Hook. Hãy mở Quản lý mô hình để cài đặt bổ sung."
_MSG_PERMISSION_DENIED = (
    "Game đang chạy quyền Administrator — hãy mở game ở quyền thường hoặc tắt Text Hook để dùng OCR."
)
_MSG_PROCESS_PROTECTED = (
    "Tiến trình game đang bật cơ chế bảo vệ bộ nhớ hoặc Anti-Cheat "
    "(chặn gắn Text Hook, kể cả khi chạy quyền Administrator) "
    "— hãy tắt Text Hook để dịch an toàn bằng OCR."
)
_PROCESS_PROTECTION_API_RE = re.compile(
    r"(?:virtualallocex|writeprocessmemory|createremotethread|"
    r"ntallocatevirtualmemory|ntwritevirtualmemory|"
    r"allocating memory in target process)",
    re.IGNORECASE,
)
_ACCESS_DENIED_CODE_RE = re.compile(
    r"(?:0x0*5\b|error_access_denied|access(?:\s+is)?\s+denied)",
    re.IGNORECASE,
)


def _is_process_protection_error(exc: BaseException) -> bool:
    """Return True when Frida fails due to target memory-injection / anti-tamper denial (0x5)."""
    msg = str(exc or "")
    if not msg:
        return False
    return bool(
        _PROCESS_PROTECTION_API_RE.search(msg)
        and _ACCESS_DENIED_CODE_RE.search(msg)
    )
_MSG_PROCESS_NOT_FOUND = "Tiến trình game đã chọn không còn hoạt động hoặc đã thoát."
_MSG_UNEXPECTED_DETACH = "Game đã đóng hoặc ngắt kết nối khỏi Text Hook."
_MSG_WATCHDOG_ZERO_STREAMS = (
    "Không bắt được luồng chữ tự động (game dùng bộ vẽ chữ riêng chưa hỗ trợ) "
    "— Hãy tắt Text Hook để dịch bằng OCR."
)
_MSG_WATCHDOG_NO_STREAM = (
    "Chưa thấy luồng chữ tự động — hãy bấm 'Tự dò bằng OCR' khi hộp thoại đang hiện, "
    "hoặc tắt Text Hook để dùng OCR."
)
_MSG_DISCOVER_SHORT_SAMPLE = "Không đọc được câu thoại mẫu đủ dài trên màn hình để dò RAM."
_MSG_DISCOVERING = "Đang quét RAM tìm hàm thoại bằng OCR..."
_MSG_DISCOVER_NOT_IN_RAM = (
    "Không tìm thấy chuỗi thoại mẫu trong RAM (game có thể nén/mã hóa chữ) — hãy dùng OCR."
)
_MSG_DISCOVERED = "Đã khóa thành công hàm thoại mới trong RAM!"
_MSG_DISCOVER_TIMEOUT = (
    "Chưa bắt được hàm thoại (hãy chuyển sang câu thoại tiếp theo rồi thử lại, "
    "hoặc tắt Text Hook để dùng OCR)."
)


def encode_discovery_samples(samples: Sequence[str]) -> list[dict[str, Any]]:
    """Normalize up to 3 OCR dialogue samples (>=4 non-space chars) into 4-encoding hex specs."""
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        return []

    kept_samples: list[str] = []
    seen_samples: set[str] = set()

    for raw_sample in samples:
        if not isinstance(raw_sample, str):
            continue
        sanitized = _LONE_SURROGATE_RE.sub("", raw_sample).replace("\x00", "")
        normalized = unicodedata.normalize("NFC", sanitized).strip(_OUTER_SAMPLE_STRIP_CHARS)
        if not normalized:
            continue
        non_ws = sum(1 for ch in normalized if not ch.isspace())
        if non_ws < MIN_DISCOVERY_NON_WS_CHARS or normalized in seen_samples:
            continue
        seen_samples.add(normalized)
        kept_samples.append(normalized)
        if len(kept_samples) >= MAX_DISCOVERY_SAMPLES:
            break

    patterns: list[dict[str, Any]] = []
    seen_specs: set[tuple[str, str]] = set()
    for sample in kept_samples:
        for enc in _DISCOVERY_ENCODINGS:
            try:
                encoded = sample.encode(enc)
            except UnicodeEncodeError:
                continue
            if len(encoded) < 2:
                continue
            spaced_hex = " ".join(f"{byte:02x}" for byte in encoded)
            spec_key = (enc, spaced_hex)
            if spec_key in seen_specs:
                continue
            seen_specs.add(spec_key)
            patterns.append(
                {
                    "hex": spaced_hex,
                    "encoding": enc,
                    "byteLen": len(encoded),
                }
            )
    return patterns


def _bootstrap_sys_path(root: Path, env: Mapping[str, str] = os.environ) -> None:
    """Prepend LIVE_PYTHONPATH (or <root>/models/live-runtime) and project roots ahead of sys.path."""
    root_path = Path(root)
    runtime = env.get("LIVE_PYTHONPATH")
    default_runtime = root_path / "models" / "live-runtime"
    if runtime is None and default_runtime.is_dir():
        runtime = str(default_runtime)
    runtime_entries = [
        str(root_path / entry)
        for entry in (runtime.split(os.pathsep) if runtime else ())
        if entry
    ]
    prefix: list[str] = []
    for entry in runtime_entries:
        if os.path.isdir(entry):
            before = list(sys.path)
            site.addsitedir(entry, known_paths=set())
            if sys.path[: len(before)] == before:
                added = sys.path[len(before) :]
                del sys.path[len(before) :]
            else:
                before_keys = {os.path.normcase(os.path.abspath(p)) if p else "" for p in before}
                added = [
                    p
                    for p in sys.path
                    if (os.path.normcase(os.path.abspath(p)) if p else "") not in before_keys
                ]
                sys.path[:] = before
            prefix.append(entry)
            prefix.extend(added)
        else:
            prefix.append(entry)

    prefix.append(str(root_path))
    if os.path.normcase(os.path.abspath(str(_PACKAGE_ROOT))) != os.path.normcase(
        os.path.abspath(str(root_path))
    ):
        prefix.append(str(_PACKAGE_ROOT))

    seen: set[str] = set()
    ordered: list[str] = []
    for entry in (*prefix, *sys.path):
        key = os.path.normcase(os.path.abspath(entry)) if entry else ""
        if key in seen:
            continue
        seen.add(key)
        ordered.append(entry)
    sys.path[:] = ordered


def load_script_bundle(scripts: Iterable[str], *, scripts_dir: Path = _SCRIPTS_DIR) -> str:
    """Concatenate runtime.js followed by each engine hook script in order."""
    ordered_names: list[str] = ["runtime.js"]
    for name in scripts:
        clean_name = name.strip()
        if clean_name and clean_name not in ordered_names:
            ordered_names.append(clean_name)

    parts: list[str] = []
    for script_name in ordered_names:
        script_path = scripts_dir / script_name
        if not script_path.is_file():
            raise RuntimeError(f"Thiếu tệp kịch bản Text Hook: {script_name}")
        parts.append(script_path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def _import_frida() -> Any:
    try:
        import frida
    except ImportError as exc:
        raise RuntimeError(_MSG_MISSING_FRIDA) from exc
    return frida


def _configure_user32_watchdog() -> tuple[Any, Any]:
    if sys.platform != "win32":
        return None, None
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    u32.EnumWindows.argtypes = [enum_proc_type, wintypes.LPARAM]
    u32.EnumWindows.restype = wintypes.BOOL
    u32.IsWindowVisible.argtypes = [wintypes.HWND]
    u32.IsWindowVisible.restype = wintypes.BOOL
    u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wintypes.HWND
    return u32, enum_proc_type


_USER32_WATCHDOG, _WNDENUMPROC = _configure_user32_watchdog()


def _is_target_active_for_watchdog(pid: int) -> bool:
    """Return True when target pid owns no visible windows or currently holds the foreground window."""
    if _USER32_WATCHDOG is None or _WNDENUMPROC is None or pid <= 0:
        return True
    target_pid = int(pid)
    try:
        has_visible_window = False

        @_WNDENUMPROC
        def _visit_window(hwnd: int, _lparam: int) -> bool:
            nonlocal has_visible_window
            if not hwnd or not _USER32_WATCHDOG.IsWindowVisible(hwnd):
                return True
            win_pid = wintypes.DWORD(0)
            _USER32_WATCHDOG.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
            if int(win_pid.value) == target_pid:
                has_visible_window = True
                return False
            return True

        _USER32_WATCHDOG.EnumWindows(_visit_window, 0)
        if not has_visible_window:
            return True

        fg_hwnd = _USER32_WATCHDOG.GetForegroundWindow()
        if not fg_hwnd:
            return False
        fg_pid = wintypes.DWORD(0)
        _USER32_WATCHDOG.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(fg_pid))
        return int(fg_pid.value) == target_pid
    except Exception:
        return True


def _resolve_renderer_attach_pid(
    browser_pid: int,
    game_exe: Path,
    *,
    detector_mod: Any,
    safety_mod: Any,
    stopping: Event,
) -> int:
    """Resolve and verify a Chromium `--type=renderer` child PID, or fall back to browser_pid."""
    try:
        allowed_root = Path(game_exe).resolve().parent
    except OSError:
        allowed_root = Path(game_exe).absolute().parent

    candidates = detector_mod.find_chromium_renderer_pids(browser_pid, Path(game_exe))
    deadline = monotonic() + RENDERER_RESOLVE_TIMEOUT_SECONDS
    while candidates == [browser_pid] and not stopping.is_set() and monotonic() < deadline:
        if stopping.wait(timeout=RENDERER_RESOLVE_STEP_SECONDS):
            break
        candidates = detector_mod.find_chromium_renderer_pids(browser_pid, Path(game_exe))

    if not candidates:
        return browser_pid

    last_child_error: Exception | None = None
    for cand_pid in candidates[:2]:
        if cand_pid == browser_pid:
            return browser_pid
        try:
            safety_mod.verify_child_process(cand_pid, allowed_root)
            return cand_pid
        except safety_mod.SafetyBlockError as exc:
            last_child_error = exc
            if exc.reason_code in ("elevation_required", "anti_cheat"):
                raise
    if last_child_error is not None:
        raise last_child_error
    return browser_pid


def run_worker(
    root: Path,
    pid: int,
    game_exe: Path,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    watchdog_seconds: float = DEFAULT_WATCHDOG_SECONDS,
    poll_step_seconds: float = DEFAULT_POLL_STEP_SECONDS,
) -> int:
    """Run pre-flight safety/engine checks, attach Frida, stream cleaned JSONL, and detach cleanly."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    write_lock = Lock()

    def _emit_json(payload: dict[str, Any]) -> None:
        line = json.dumps(payload) + "\n"
        with write_lock:
            out_stream.write(line)
            out_stream.flush()

    try:
        root_path = Path(root)
        exe_path = Path(game_exe)
        _bootstrap_sys_path(root_path)

        from core.config import config_dir
        from core.hook import detector, safety
        from core.hook.auto_hook_store import is_valid_auto_hook_spec, load_game_hook_config
        from core.hook.text_cleaner import clean_hook_event

        # 1. Zero-touch pre-flight gate BEFORE importing or calling Frida
        safety.preflight_check(pid, exe_path)
        profile = detector.detect_engine(exe_path)
        if profile.unsupported_reason:
            _emit_json({"error": profile.unsupported_reason})
            return 1

        bundle_source = load_script_bundle(profile.scripts)

        # 2. Frida session & bidirectional command lifecycle
        stopping = Event()
        disconnected = Event()
        first_stream_seen = Event()
        script_ready = Event()
        wakeup = Event()
        disconnect_error: list[str] = []

        discover_lock = Lock()
        discovery_in_progress = False
        discovery_started_at = 0.0

        session: Any = None
        script: Any = None

        def _safe_emit_record(payload: dict[str, Any]) -> None:
            if stopping.is_set():
                return
            try:
                _emit_json(payload)
            except (OSError, ValueError):
                stopping.set()
                wakeup.set()

        def _launch_discover_rpc(patterns_arg: list[dict[str, Any]]) -> None:
            nonlocal discovery_in_progress

            def _runner() -> None:
                nonlocal discovery_in_progress
                active_script = script
                if stopping.is_set() or active_script is None:
                    with discover_lock:
                        discovery_in_progress = False
                    return
                ok = False
                try:
                    discover_fn = getattr(active_script.exports_sync, "discover_hooks", None)
                    if callable(discover_fn):
                        res = discover_fn(patterns_arg, DEFAULT_DISCOVER_TIMEOUT_MS)
                        if isinstance(res, Mapping):
                            ok = bool(res.get("ok"))
                        else:
                            ok = bool(res)
                except Exception:
                    ok = False

                if not ok:
                    with discover_lock:
                        discovery_in_progress = False
                    _safe_emit_record(
                        {
                            "pid": pid,
                            "status": "discover_empty",
                            "message": _MSG_DISCOVER_NOT_IN_RAM,
                        }
                    )

            Thread(target=_runner, name="hook-worker-discover", daemon=True).start()

        def _watch_stdin() -> None:
            nonlocal discovery_in_progress, discovery_started_at
            try:
                while True:
                    raw_line = in_stream.readline()
                    if not raw_line:
                        break
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        msg = json.loads(stripped)
                    except ValueError:
                        continue
                    if not isinstance(msg, Mapping):
                        continue

                    cmd = msg.get("cmd")
                    if cmd == "shutdown":
                        break
                    if cmd == "discover":
                        script_ready.wait(timeout=5.0)
                        if stopping.is_set() or disconnected.is_set() or script is None:
                            continue

                        raw_samples = msg.get("samples")
                        samples = (
                            list(raw_samples)
                            if isinstance(raw_samples, Sequence)
                            and not isinstance(raw_samples, (str, bytes))
                            else []
                        )
                        patterns = encode_discovery_samples(samples)
                        if not patterns:
                            _safe_emit_record(
                                {
                                    "pid": pid,
                                    "status": "discover_empty",
                                    "message": _MSG_DISCOVER_SHORT_SAMPLE,
                                }
                            )
                            continue

                        with discover_lock:
                            if discovery_in_progress and (
                                monotonic() - discovery_started_at > 6.5
                            ):
                                discovery_in_progress = False
                            if discovery_in_progress:
                                already_discovering = True
                            else:
                                already_discovering = False
                                discovery_in_progress = True
                                discovery_started_at = monotonic()

                        if already_discovering:
                            _safe_emit_record(
                                {
                                    "pid": pid,
                                    "status": "discovering",
                                    "message": _MSG_DISCOVERING,
                                }
                            )
                            continue

                        _safe_emit_record(
                            {
                                "pid": pid,
                                "status": "discovering",
                                "message": _MSG_DISCOVERING,
                            }
                        )
                        _launch_discover_rpc(patterns)
            except Exception:
                pass
            finally:
                stopping.set()
                wakeup.set()

        Thread(target=_watch_stdin, name="hook-worker-stdin", daemon=True).start()

        attach_pid = pid
        if profile.use_child_renderer:
            attach_pid = _resolve_renderer_attach_pid(
                pid,
                exe_path,
                detector_mod=detector,
                safety_mod=safety,
                stopping=stopping,
            )

        frida_mod = _import_frida()
        permission_denied_cls = getattr(frida_mod, "PermissionDeniedError", ())
        process_not_found_cls = getattr(frida_mod, "ProcessNotFoundError", ())

        try:
            try:
                session = frida_mod.attach(attach_pid)
            except permission_denied_cls as exc:
                if _is_process_protection_error(exc):
                    raise RuntimeError(_MSG_PROCESS_PROTECTED) from exc
                raise RuntimeError(_MSG_PERMISSION_DENIED) from exc
            except process_not_found_cls as exc:
                raise RuntimeError(_MSG_PROCESS_NOT_FOUND) from exc
            except Exception as exc:
                if _is_process_protection_error(exc):
                    raise RuntimeError(_MSG_PROCESS_PROTECTED) from exc
                raise

            def on_detached(reason: Any = None, _crash: Any = None) -> None:
                if not stopping.is_set() and not disconnect_error:
                    disconnect_error.append(_MSG_UNEXPECTED_DETACH)
                disconnected.set()
                wakeup.set()

            session.on("detached", on_detached)

            def on_message(message: Any, _data: Any = None) -> None:
                nonlocal discovery_in_progress
                if not isinstance(message, dict) or message.get("type") != "send":
                    return
                payload = message.get("payload")
                if not isinstance(payload, dict):
                    return

                msg_type = payload.get("type")
                if msg_type == "auto_hook_found":
                    with discover_lock:
                        discovery_in_progress = False
                    spec = payload.get("spec")
                    if isinstance(spec, str) and is_valid_auto_hook_spec(spec):
                        first_stream_seen.set()
                        _safe_emit_record(
                            {
                                "pid": pid,
                                "status": "discovered",
                                "auto_hook": spec,
                                "message": _MSG_DISCOVERED,
                            }
                        )
                    return

                if msg_type == "auto_discover_timeout":
                    with discover_lock:
                        discovery_in_progress = False
                    _safe_emit_record(
                        {
                            "pid": pid,
                            "status": "discover_empty",
                            "message": _MSG_DISCOVER_TIMEOUT,
                        }
                    )
                    return

                source = payload.get("source")
                if msg_type == "widget_clear":
                    if not stopping.is_set() and isinstance(source, dict) and source.get("op") == "clear":
                        _safe_emit_record({"pid": pid, "stream": payload.get("stream"), "source": source})
                    return
                if msg_type != "text_event":
                    return

                cleaned = clean_hook_event(payload, engine_id=profile.engine_id)
                if cleaned is None or stopping.is_set():
                    return
                first_stream_seen.set()
                event_record = {
                    "pid": pid,
                    "hook": cleaned.hook,
                    "stream": cleaned.stream,
                    "label": cleaned.label,
                    "speaker": cleaned.speaker,
                    "text": cleaned.text,
                    "auto_select": cleaned.auto_select,
                    "priority": cleaned.priority,
                }
                if isinstance(source, dict) and source.get("op") == "update":
                    event_record["source"] = source
                if isinstance(payload.get("text"), str) and payload["text"] != cleaned.text:
                    event_record["raw_text"] = payload["text"]
                for field in ("turn", "completeness", "geometry", "timestamp"):
                    if field in payload:
                        event_record[field] = payload[field]
                _safe_emit_record(event_record)

            script = session.create_script(bundle_source)
            script.on("message", on_message)
            script.load()

            # 2.5. Optional engine-specific COFF symbol resolution (read-only PE inspection)
            if profile.engine_id == "nscripter":
                apply_syms_fn = getattr(script.exports_sync, "apply_engine_symbols", None)
                if callable(apply_syms_fn):
                    with suppress(Exception):
                        coff_syms = detector.resolve_nscripter_coff_symbols(exe_path)
                        if coff_syms:
                            apply_syms_fn(coff_syms)

            # 3. Startup replay of saved auto-hooks (0 ms persistent native hooking)
            auto_hooks_armed = False
            saved_cfg = load_game_hook_config(root_path, exe_path)
            if saved_cfg.auto_hooks:
                apply_fn = getattr(script.exports_sync, "apply_auto_hooks", None)
                if callable(apply_fn):
                    with suppress(Exception):
                        applied_count = apply_fn(list(saved_cfg.auto_hooks))
                        if isinstance(applied_count, int) and applied_count > 0:
                            auto_hooks_armed = True
            _ = auto_hooks_armed

            # 4. .NET CoreCLR / Framework reflection probe & pre-JITted method hookup
            if "dotnet.js" in profile.scripts:
                from core.hook.dotnet_probe import (
                    ensure_dotnet_probe_binary,
                    find_runtimeconfig_path,
                )

                probe_cache_dir = config_dir(root_path) / "text-hook" / "cache"
                probe_dll = ensure_dotnet_probe_binary(probe_cache_dir)
                if probe_dll is not None:
                    rt_cfg = find_runtimeconfig_path(exe_path)
                    with suppress(OSError):
                        probe_cache_dir.mkdir(parents=True, exist_ok=True)
                    temp_json = (
                        probe_cache_dir
                        / f"dotnet_probe_{attach_pid}_{os.getpid()}_{time_ns()}.json"
                    )
                    try:
                        run_probe_fn = getattr(script.exports_sync, "run_dotnet_probe", None)
                        install_fn = getattr(script.exports_sync, "install_dotnet_hooks", None)
                        if callable(run_probe_fn) and callable(install_fn):
                            with suppress(Exception):
                                run_probe_fn(str(probe_dll), str(rt_cfg or ""), str(temp_json))
                            if temp_json.is_file():
                                with suppress(Exception):
                                    descriptors = json.loads(
                                        temp_json.read_text(encoding="utf-8")
                                    )
                                    if isinstance(descriptors, list) and descriptors:
                                        install_fn(descriptors)
                    finally:
                        with suppress(OSError):
                            temp_json.unlink(missing_ok=True)

            script_ready.set()

            has_auto_discover = "auto_discover.js" in profile.scripts
            watchdog_notified = False
            active_watchdog_elapsed = 0.0
            last_tick = monotonic()

            while not stopping.is_set() and not disconnected.is_set():
                wakeup.wait(timeout=poll_step_seconds)
                now = monotonic()
                dt = max(0.0, now - last_tick)
                last_tick = now
                if stopping.is_set() or disconnected.is_set():
                    break

                if not first_stream_seen.is_set():
                    if profile.engine_id == "unknown_gdi" and not has_auto_discover:
                        if _is_target_active_for_watchdog(pid):
                            active_watchdog_elapsed += dt
                            if active_watchdog_elapsed >= watchdog_seconds:
                                stopping.set()
                                raise RuntimeError(_MSG_WATCHDOG_ZERO_STREAMS)
                    elif has_auto_discover and not watchdog_notified:
                        if _is_target_active_for_watchdog(pid):
                            active_watchdog_elapsed += dt
                            if active_watchdog_elapsed >= watchdog_seconds:
                                watchdog_notified = True
                                _safe_emit_record(
                                    {
                                        "pid": pid,
                                        "status": "watchdog_no_stream",
                                        "message": _MSG_WATCHDOG_NO_STREAM,
                                    }
                                )

            if disconnect_error and not stopping.is_set():
                raise RuntimeError(disconnect_error[0])
        finally:
            stopping.set()
            script_ready.set()
            if script is not None:
                with suppress(Exception):
                    script.exports_sync.dispose()
                with suppress(Exception):
                    script.unload()
            if session is not None:
                with suppress(Exception):
                    session.detach()

        return 0
    except Exception as exc:
        msg = _MSG_PROCESS_PROTECTED if _is_process_protection_error(exc) else str(exc)
        with suppress(OSError, ValueError):
            _emit_json({"error": msg})
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    if len(args) != 4:
        with suppress(OSError, ValueError):
            sys.stdout.write(
                json.dumps({"error": "Tham số khởi chạy Text Hook worker không hợp lệ."}) + "\n"
            )
            sys.stdout.flush()
        return 1

    root = Path(args[1])
    try:
        pid = int(args[2])
    except ValueError:
        pid = -1
    game_exe = Path(args[3])
    return run_worker(root, pid, game_exe)


if __name__ == "__main__":
    raise SystemExit(main())
