"""Optional C++ transport for the worker's Qwen text session on Windows."""
import logging
import multiprocessing
import os
from contextlib import suppress
from threading import Event
from time import monotonic

from core.translation.live_qwen import (
    QwenCancelledError, QwenContextLimitError, QwenOutputError, QwenTranslator,
    _kill_with_worker, _nvidia_vram_mib, resolve_qwen_launch_plan,
)
from core.translation.qwen_assets import (
    qwen_asset, qwen_eagle3_v1_asset, qwen_eagle3_v2_asset, qwen_eagle3_v3_asset,
)
from core.translation.qwen_dll import Native, DRAFT_LIMITS

_LOG = logging.getLogger(__name__)


def _host(pipe, cancelled, model, server, context, spec, draft):
    # Process exit releases Vulkan allocations even after a driver/ABI failure.
    if not os.environ.get("LIVE_QWEN_NATIVE_DEBUG"):
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 2)
    q = Native(model, server, context, backend="vulkan", speculative=spec,
               **({f"{spec}_path": draft} if draft else {}))
    try:
        q._start()
        pipe.send(("ready", None))
        while True:
            payload = pipe.recv()
            if payload is None:
                break
            try:
                q._request_stream("/v1/chat/completions", payload, cancel_event=cancelled,
                                  on_chunk=lambda chunk: pipe.send(("chunk", chunk)))
            except QwenCancelledError:
                pipe.send(("cancelled", None))
            except QwenContextLimitError:
                pipe.send(("context", None))
            else:
                pipe.send(("done", None))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        with suppress(OSError):
            pipe.send(("error", type(exc).__name__ + ": " + str(exc)[:160]))
    finally:
        q.close()
        pipe.close()


class NativeFailure(RuntimeError):
    pass


class WorkerQwen(QwenTranslator):
    """Own one isolated model process. Switch permanently to HTTP on failure."""
    _child = _pipe = _stop = _native_job = None
    _http = False
    _loaded = False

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
                or self._backend not in ("auto", "vulkan") or self._context_size > 3000
                or not self._server_path or not self._server_path.is_file()
                or not Native.bridge.is_file()):
            return False

        def matches(path, asset):
            return (path and asset and path.name == asset.filename and path.is_file()
                    and path.stat().st_size == asset.size)

        q5 = matches(self._model_path, qwen_asset("4b", "UD-Q5_K_XL"))
        if not q5 and not matches(self._model_path, qwen_asset("4b", "Q4_K_M")):
            return False
        vram = _nvidia_vram_mib()
        if not vram:
            return False
        if self._speculative == "none":
            return q5 and vram[0] >= self._model_path.stat().st_size / 2**20 + 600
        asset = {"eagle3_v1": qwen_eagle3_v1_asset, "eagle3_v2": qwen_eagle3_v2_asset,
                 "eagle3_v3": qwen_eagle3_v3_asset}[self._speculative]("4b")
        if not matches(self._draft, asset):
            return False
        plan = resolve_qwen_launch_plan(
            backend=self._backend, vulkan_server=self._server_path, cuda_server=self._cuda_server_path,
            model_path=self._model_path, speculative=self._speculative,
            vram_mib=vram, **{f"{self._speculative}_path": self._draft})
        return plan.backend == "vulkan" and plan.eagle3_path == self._draft

    def launch(self):
        if self._child is not None:
            return
        if not self._http:
            try:
                if self._eligible():
                    ctx = multiprocessing.get_context("spawn")
                    self._pipe, child_pipe = ctx.Pipe()
                    with child_pipe:
                        self._stop = ctx.Event()
                        self._child = ctx.Process(
                            target=_host, daemon=True, name="Live-Qwen-C++",
                            args=(child_pipe, self._stop, self._model_path, self._server_path,
                                  self._context_size, self._speculative, self._draft))
                        self._child.start()
                        self._native_job = _kill_with_worker(self._child)
                    return
            except Exception as exc:
                self._fallback(exc)
            self._http = True
        super().launch()

    def _receive(self, deadline, cancel=None):
        while True:
            if cancel is not None and cancel.is_set():
                self._stop.set()
            if monotonic() > deadline:
                raise NativeFailure("DLL timed out")
            if self._pipe.poll(0.025):
                kind, data = self._pipe.recv()
                if kind == "error":
                    raise NativeFailure(data)
                return kind, data
            if not self._child.is_alive():
                raise NativeFailure("DLL process exited")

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
        pipe, self._pipe = self._pipe, None
        self._loaded = False
        if pipe:
            pipe.close()
        if child and child.pid:
            child.join(0.5)
            if child.is_alive():
                child.kill()
                child.join(3)
            child.close()
        if self._native_job:
            self._native_job.Close()
            self._native_job = None
        self._stop = None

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
            emitted = False
            try:
                self._stop.clear()
                if cancel_event.is_set():
                    raise QwenCancelledError("Cancelled")
                self._pipe.send(payload)
                deadline = monotonic() + timeout
                while True:
                    kind, data = self._receive(deadline, cancel_event)
                    if kind == "chunk":
                        if not cancel_event.is_set():
                            emitted = True
                            on_chunk(data)
                        continue
                    if kind == "cancelled" or cancel_event.is_set():
                        raise QwenCancelledError("Cancelled")
                    if kind == "context":
                        raise QwenContextLimitError("Qwen context exceeded")
                    if kind != "done":
                        raise NativeFailure("Unexpected DLL reply")
                    return
            except (OSError, EOFError, NativeFailure) as exc:
                self._fallback(exc)
                if cancel_event.is_set():
                    raise QwenCancelledError("Cancelled") from exc
                if emitted:
                    raise QwenOutputError("DLL stopped mid-stream. Next turn uses HTTP.") from exc
                super()._start()
        return super()._request_stream(endpoint, payload, timeout=timeout,
                                       cancel_event=cancel_event, on_chunk=on_chunk)
