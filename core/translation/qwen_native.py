"""Optional C++ transport for the worker's Qwen text session on Windows."""

from __future__ import annotations

from contextlib import suppress
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Event, Lock, Thread
from time import monotonic

from core.settings.ocr_settings import QWEN_4B
from core.translation.live_models import read_packet, write_packet
from core.translation.live_qwen import (
    QwenCancelledError, QwenContextLimitError, QwenOutputError, QwenTranslator,
    _kill_with_worker, _nvidia_vram_mib, resolve_qwen_launch_plan,
)
from core.translation.qwen_assets import (
    qwen_asset, qwen_eagle3_v1_asset, qwen_eagle3_v2_asset, qwen_eagle3_v3_asset,
)
from core.translation.qwen_dll import DRAFT_LIMITS, Native

_LOG = logging.getLogger(__name__)
_HOST_SCRIPT = Path(__file__).with_name("qwen_native_host.py").resolve()
_ROOT = _HOST_SCRIPT.parents[2]
_NATIVE_MAX_CONTEXT = 3000
_NATIVE_QUANTS = ("Q4_K_M", "UD-Q5_K_XL")


def supports_native_settings(settings, *, bridge_path: Path | None = None) -> bool:
    """Single eligibility gate used by the worker before constructing WorkerQwen."""
    if os.name != "nt" or os.environ.get("LIVE_QWEN_NATIVE") == "0":
        return False
    bridge = Native.bridge if bridge_path is None else bridge_path
    return (
        not settings.qwen_vision
        and not settings.qwen_thinking
        and settings.qwen_model == QWEN_4B
        and settings.qwen_quant in _NATIVE_QUANTS
        and settings.qwen_speculative in DRAFT_LIMITS
        and settings.qwen_backend in ("auto", "vulkan")
        and settings.qwen_context <= _NATIVE_MAX_CONTEXT
        and bridge.is_file()
    )


class NativeFailure(RuntimeError):
    pass


class WorkerQwen(QwenTranslator):
    """Own one isolated model subprocess. Switch permanently to HTTP on failure."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._child = None
        self._replies: Queue | None = None
        self._reader: Thread | None = None
        self._native_job = None
        self._write_lock = Lock()
        self._active_request_id: int | None = None
        self._cancelled_sent_id: int | None = None
        self._next_request_id = 1
        self._http = False
        self._loaded = False

    @property
    def engine_name(self):
        if not self._loaded:
            return "http"
        return "cpp-eagle3" if self._speculative != "none" else "cpp"

    @property
    def _draft(self):
        return getattr(self, f"_{self._speculative}_path", None)

    def _eligible(self):
        if (self._mmproj_path or self._thinking or self._speculative not in DRAFT_LIMITS
                or self._backend not in ("auto", "vulkan") or self._context_size > _NATIVE_MAX_CONTEXT
                or not self._server_path or not self._server_path.is_file()
                or not Native.bridge.is_file()):
            return False

        def matches(path, asset):
            return (path and asset and path.name == asset.filename and path.is_file()
                    and path.stat().st_size == asset.size)

        if not any(matches(self._model_path, qwen_asset("4b", quant)) for quant in _NATIVE_QUANTS):
            return False
        vram = _nvidia_vram_mib()
        if not vram:
            return False
        if self._speculative == "none":
            return vram[0] >= self._model_path.stat().st_size / 2**20 + 600
        asset = {"eagle3_v1": qwen_eagle3_v1_asset, "eagle3_v2": qwen_eagle3_v2_asset,
                 "eagle3_v3": qwen_eagle3_v3_asset}[self._speculative]("4b")
        if not matches(self._draft, asset):
            return False
        plan = resolve_qwen_launch_plan(
            backend=self._backend, vulkan_server=self._server_path, cuda_server=self._cuda_server_path,
            model_path=self._model_path, speculative=self._speculative,
            vram_mib=vram, **{f"{self._speculative}_path": self._draft})
        return plan.backend == "vulkan" and plan.eagle3_path == self._draft

    def _write_host(self, message: dict) -> None:
        child = self._child
        if child is None or child.stdin is None:
            raise NativeFailure("DLL process not running")
        with self._write_lock:
            write_packet(child.stdin, message)

    def _send_cancel(self, req_id: int | None = None) -> None:
        with self._write_lock:
            target_id = self._active_request_id if req_id is None else req_id
            if target_id is None or self._cancelled_sent_id == target_id:
                return
            child = self._child
            if child is None or child.stdin is None:
                return
            self._cancelled_sent_id = target_id
            with suppress(OSError, ValueError):
                write_packet(child.stdin, {"op": "cancel", "id": target_id})

    def cancel(self) -> None:
        if not self._http:
            self._send_cancel()
        super().cancel()

    def _start_reader(self, process) -> None:
        replies: Queue = Queue()
        self._replies = replies

        def read_loop() -> None:
            try:
                while (packet := read_packet(process.stdout)) is not None:
                    message, _ = packet
                    replies.put(("packet", message))
                replies.put(("eof", None))
            except (OSError, ValueError) as exc:
                replies.put(("read_error", f"{type(exc).__name__}: {exc}"))

        self._reader = Thread(target=read_loop, name="Live-Qwen-C++-stdout", daemon=True)
        self._reader.start()

    def launch(self):
        if self._child is not None:
            return
        if not self._http:
            try:
                if self._eligible():
                    debug = bool(os.environ.get("LIVE_QWEN_NATIVE_DEBUG"))
                    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")}
                    self._child = subprocess.Popen(
                        [sys.executable, "-E", "-s", "-u", str(_HOST_SCRIPT)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=None if (debug and sys.stderr is not None) else subprocess.DEVNULL,
                        env=env,
                        cwd=_ROOT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    if os.name == "nt":
                        self._native_job = _kill_with_worker(self._child)
                    self._start_reader(self._child)
                    self._write_host({
                        "op": "init",
                        "model": str(self._model_path),
                        "server": str(self._server_path),
                        "context": self._context_size,
                        "speculative": self._speculative,
                        "draft": str(self._draft) if self._draft else None,
                    })
                    return
            except Exception as exc:
                self._fallback(exc)
            self._http = True
        super().launch()

    def _receive(self, deadline, cancel=None, req_id: int | None = None):
        replies = self._replies
        if replies is None:
            raise NativeFailure("DLL process not running")
        while True:
            if cancel is not None and cancel.is_set() and req_id is not None:
                self._send_cancel(req_id)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise NativeFailure("DLL timed out")
            try:
                tag, payload = replies.get(timeout=min(0.01, remaining))
            except Empty:
                if self._child is not None and self._child.poll() is not None:
                    raise NativeFailure("DLL process exited")
                continue
            if tag == "eof":
                raise NativeFailure("DLL process exited")
            if tag == "read_error":
                raise NativeFailure(str(payload))
            kind = payload.get("kind")
            msg_id = payload.get("id")
            if kind == "error":
                if req_id is None or msg_id in (None, req_id):
                    raise NativeFailure(payload.get("data") or "DLL error")
                continue
            if req_id is not None and msg_id != req_id:
                continue
            return kind, payload.get("data")

    def _start(self):
        if not self._http and self._child is None:
            self.launch()
        if not self._http:
            if self._loaded:
                return
            if self.report_phase:
                self.report_phase("loading_qwen")
            try:
                if self._receive(monotonic() + 90)[0] != "ready":
                    raise NativeFailure("DLL did not initialize")
                self._loaded = True
                self.active_speculative = self._draft is not None
                self.active_backend = "vulkan"
                return
            except (OSError, EOFError, NativeFailure) as exc:
                self._fallback(exc)
        super()._start()

    def _fallback(self, exc):
        _LOG.warning("Native Qwen unavailable, using llama-server: %r", exc)
        self._http = True
        self._close_native()

    def _close_native(self):
        child, self._child = self._child, None
        reader, self._reader = self._reader, None
        job, self._native_job = self._native_job, None
        self._replies = None
        self._loaded = False
        with self._write_lock:
            self._active_request_id = None
            self._cancelled_sent_id = None
            if child is not None and child.stdin is not None:
                with suppress(OSError, ValueError):
                    write_packet(child.stdin, {"op": "shutdown"})
                with suppress(OSError):
                    child.stdin.close()
        if child is not None:
            with suppress(OSError, subprocess.TimeoutExpired):
                child.wait(timeout=0.5)
            if child.poll() is None:
                with suppress(OSError):
                    child.kill()
                with suppress(OSError, subprocess.TimeoutExpired):
                    child.wait(timeout=3)
            if child.stdout is not None:
                with suppress(OSError):
                    child.stdout.close()
        if job is not None:
            with suppress(OSError):
                job.Close()
        if reader is not None and reader.is_alive():
            reader.join(timeout=0.5)

    def close(self):
        self._close_native()
        super().close()

    def _complete(self, *args, **kwargs):
        # Use the same validation and streaming parser for one-shot requests.
        if not self._http and kwargs.get("cancel_event") is None:
            kwargs["cancel_event"] = Event()
        return super()._complete(*args, **kwargs)

    def _request_stream(self, endpoint, payload, *, timeout=90, cancel_event=None, on_chunk=None):
        if not self._http:
            active_cancel = cancel_event if cancel_event is not None else Event()
            emitted = False
            req_id = self._next_request_id
            self._next_request_id += 1
            try:
                if active_cancel.is_set():
                    raise QwenCancelledError("Cancelled")
                with self._write_lock:
                    self._active_request_id = req_id
                    self._cancelled_sent_id = None
                self._write_host({"op": "generate", "id": req_id, "payload": payload})
                deadline = monotonic() + timeout
                while True:
                    kind, data = self._receive(deadline, active_cancel, req_id)
                    if kind == "chunk":
                        if not active_cancel.is_set():
                            emitted = True
                            on_chunk(data)
                        continue
                    if kind == "cancelled" or active_cancel.is_set():
                        raise QwenCancelledError("Cancelled")
                    if kind == "context":
                        raise QwenContextLimitError("Qwen context exceeded")
                    if kind != "done":
                        raise NativeFailure("Unexpected DLL reply")
                    return
            except (OSError, EOFError, NativeFailure) as exc:
                self._fallback(exc)
                if active_cancel.is_set():
                    raise QwenCancelledError("Cancelled") from exc
                if emitted:
                    raise QwenOutputError("DLL stopped mid-stream. Next turn uses HTTP.") from exc
                super()._start()
            finally:
                with self._write_lock:
                    if self._active_request_id == req_id:
                        self._active_request_id = None
        return super()._request_stream(endpoint, payload, timeout=timeout,
                                       cancel_event=cancel_event, on_chunk=on_chunk)
