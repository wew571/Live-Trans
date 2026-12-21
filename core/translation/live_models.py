"""Client and framed pipe protocol for the isolated live inference runtime."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, replace
from contextlib import suppress
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING

from core.settings.ocr_settings import (
    FLOW_DIRECT,
    FLOW_NLLB_VINAI,
    OCRSettings,
    VISION_DET_SIZE,
    VISION_SCRIPT_REC_SIZE,
    normalize_qwen_temperature,
)

if TYPE_CHECKING:
    import numpy as np

_HEADER = struct.Struct("!II")
_MAX_JSON_BYTES = 4 * 1024 * 1024
_MAX_FRAME_BYTES = 128 * 1024 * 1024
_WORKER = Path(__file__).with_name("live_inference_worker.py").resolve()
_ROOT = _WORKER.parents[2]
_INFERENCE_PHASES = frozenset({
    "loading_ocr", "recognizing", "loading_qwen", "loading_translator", "translating",
})


class LiveModelError(RuntimeError):
    """The live inference worker could not complete a request."""


class LiveWorkerDisconnected(LiveModelError):
    """The worker's pipe closed before it could finish the request."""


class RecoverableLiveModelError(LiveModelError):
    """A single-frame inference output error that leaves the worker healthy."""


class LiveRequestCancelled(LiveModelError):
    """The active live inference request was cancelled before completion."""


def read_packet(stream):
    header = stream.read(_HEADER.size)
    if not header:
        return None
    if len(header) != _HEADER.size:
        raise ValueError("Truncated live model packet header")
    json_size, binary_size = _HEADER.unpack(header)
    if not 0 < json_size <= _MAX_JSON_BYTES or binary_size > _MAX_FRAME_BYTES:
        raise ValueError("Live model packet exceeds size limits")
    json_data = stream.read(json_size)
    if len(json_data) != json_size:
        raise ValueError("Truncated live model packet metadata")
    metadata = json.loads(json_data)
    if not isinstance(metadata, dict):
        raise ValueError("Invalid live model packet metadata")
    binary = stream.read(binary_size)
    if len(binary) != binary_size:
        raise ValueError("Truncated live model packet data")
    return metadata, binary


def write_packet(stream, metadata, binary=b""):
    json_data = json.dumps(metadata, ensure_ascii=True).encode("ascii")
    if len(json_data) > _MAX_JSON_BYTES or len(binary) > _MAX_FRAME_BYTES:
        raise ValueError("Live model packet exceeds size limits")
    stream.write(_HEADER.pack(len(json_data), len(binary)))
    stream.write(json_data)
    if binary:
        stream.write(binary)
    stream.flush()


def _worker_environment():
    env = os.environ.copy()
    runtime = env.get("LIVE_PYTHONPATH")
    default_runtime = _ROOT / "models" / "live-runtime"
    if runtime is None and default_runtime.is_dir():
        runtime = str(default_runtime)
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (runtime, str(_ROOT)) if path
    )
    return env


@dataclass(frozen=True)
class _PendingOCR:
    request_id: int
    future: Future
    width: int
    height: int


class LiveModelClient:
    """Serialize foreground requests, with one independent OCR preview slot.

    The process starts on the first nonempty request. Another thread may call
    close() to interrupt a pending request and release the child process.
    """

    supports_streaming = True
    supports_contextual_batch = True

    def __init__(self, *, request_timeout: float = 180.0, ocr_settings: OCRSettings = OCRSettings()):
        self._request_timeout = request_timeout
        self._ocr_settings = ocr_settings
        self._lock = Lock()
        self._write_lock = Lock()
        self._process = None
        self._io_process = None
        self._events: Queue | None = None
        self._write_queue: Queue | None = None
        self._closed = False
        self._next_request_id = 0
        self._active_request_id: int | None = None
        self._preview: _PendingOCR | None = None
        # A prepare reply precedes readiness. The first Qwen translation confirms it.
        self.qwen_startup_pending = ocr_settings.flow == FLOW_DIRECT
        self.inference_phase: str | None = None
        self.last_token_count: int | None = None
        self.last_tokens_per_second: float | None = None
        self.last_latency_ms: float | None = None
        self.last_qwen_engine: str | None = None

    def set_qwen_temperature(self, temperature: float) -> None:
        normalized = normalize_qwen_temperature(temperature)
        with self._lock:
            self._ocr_settings = replace(self._ocr_settings, qwen_temperature=normalized)

    @staticmethod
    def _frame_packet(frame, label):
        import numpy as np

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
            or frame.size == 0
        ):
            raise ValueError(f"Live {label} requires a nonempty uint8 BGR image")
        if frame.nbytes > _MAX_FRAME_BYTES:
            raise ValueError(f"Live {label} frame exceeds the size limit")
        height, width = frame.shape[:2]
        return height, width, memoryview(np.ascontiguousarray(frame)).cast("B")

    def ocr(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], str]]:
        height, width, binary = self._frame_packet(frame, "OCR")
        rows = self._request({
            "op": "ocr", "height": height, "width": width,
            "det": self._ocr_settings.det, "rec": self._ocr_settings.rec,
        }, binary)
        return self._ocr_rows(rows, width, height)

    def prefetch_ocr(self, frame: np.ndarray) -> Future | None:
        """Queue at most one preview without taking over the active translation ID."""
        height, width, binary = self._frame_packet(frame, "OCR")
        with self._lock:
            if self._preview is not None or self._write_queue is None or self._active_request_id is None:
                return None
            self._next_request_id += 1
            future = Future()
            self._preview = _PendingOCR(self._next_request_id, future, width, height)
            self._write_queue.put(({
                "op": "ocr_preview", "request_id": self._next_request_id,
                "height": height, "width": width,
            }, binary))
            return future

    def finish_ocr(self, future: Future, frame: np.ndarray):
        try:
            rows = future.result(timeout=self._request_timeout)
        except TimeoutError:
            self.close()
            raise LiveWorkerDisconnected("OCR preview timed out") from None
        if rows is None:
            return self.ocr(frame)
        return rows

    def _ocr_rows(self, rows, width, height):
        if not isinstance(rows, list):
            self._invalid_response("invalid OCR result")
        result = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                self._invalid_response("invalid OCR entry")
            box, text = row
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(value) is not int for value in box)
                or not isinstance(text, str)
            ):
                self._invalid_response("invalid OCR box or text")
            left, top, right, bottom = box
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                self._invalid_response("OCR box is outside the frame")
            result.append(((left, top, right, bottom), text))
        return result

    @property
    def active_request_id(self) -> int | None:
        """Return the ID of the active worker request, or None when idle."""
        with self._lock:
            return self._active_request_id

    def cancel(self, request_id: int | None = None) -> None:
        """Cancel the active worker request without closing the worker process."""
        with self._lock:
            process = self._process
            active_id = self._active_request_id
            closed = self._closed
            if closed or process is None or active_id is None:
                return
            if request_id is not None and active_id != request_id:
                return
        stdin = process.stdin
        if stdin is None:
            return
        with self._write_lock:
            with suppress(OSError, ValueError):
                write_packet(stdin, {"op": "cancel", "request_id": active_id})

    def prepare(self) -> None:
        """Initialize the OCR and translation models for the active flow."""
        metadata = {
            "op": "prepare",
            "flow": self._ocr_settings.flow,
            "det": self._ocr_settings.det,
            "rec": self._ocr_settings.rec,
            "ja_model": self._ocr_settings.ja_model,
        }
        if self._ocr_settings.flow == FLOW_DIRECT:
            metadata.update(self._qwen_metadata())
            if self._ocr_settings.qwen_vision:
                metadata["det"] = VISION_DET_SIZE
                if self._ocr_settings.game_script_enabled:
                    metadata["rec"] = VISION_SCRIPT_REC_SIZE
                    metadata["preload_rec"] = True
        result = self._request(metadata)
        if result is not None:
            self._invalid_response("invalid model preparation result")

    def ocr_worker_scope(self):
        """Identity shared by OCR cache entries while this worker is alive."""
        with self._lock:
            process = self._process
            if self._closed or process is None or process.poll() is not None:
                return None
            return process

    def recognition_cache_scope(self):
        """Identify a running recognition worker and its configured model."""
        process = self.ocr_worker_scope()
        if process is None:
            return None
        return process, VISION_SCRIPT_REC_SIZE if self._ocr_settings.qwen_vision else self._ocr_settings.rec

    def recognize_boxes(
        self, frame: np.ndarray, boxes: list[tuple[int, int, int, int]],
    ) -> list[str] | None:
        """Run standalone ONNX text recognition on cropped boxes of a BGR frame."""
        height, width, binary = self._frame_packet(frame, "box recognition")
        validated_boxes = _validate_recognition_boxes(boxes, width, height)
        if not validated_boxes:
            with self._lock:
                if self._closed:
                    raise LiveModelError("Live model client is closed")
            return []
        result = self._request({
            "op": "recognize_boxes",
            "height": height,
            "width": width,
            "boxes": validated_boxes,
            "rec": VISION_SCRIPT_REC_SIZE if self._ocr_settings.qwen_vision else self._ocr_settings.rec,
        }, binary)
        if result is None:
            return None
        if not _is_translation_batch(result, len(validated_boxes)):
            self._invalid_response("invalid box recognition result")
        return result

    def translate(self, texts: list[str], *, on_partial=None) -> list[str]:
        return self._translate(texts, on_partial=on_partial)

    def detect_text(self, frame: np.ndarray, *, size=VISION_DET_SIZE):
        height, width, binary = self._frame_packet(frame, "text detection")
        rows = self._request({"op": "detect_text", "height": height, "width": width, "det": size}, binary)
        if not isinstance(rows, list):
            self._invalid_response("invalid text detection result")
        boxes = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                self._invalid_response("invalid text detection entry")
            box, score = row
            if (not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box)
                    or type(score) not in (int, float) or not 0 <= score <= 1):
                self._invalid_response("invalid text detection box or score")
            left, top, right, bottom = box
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                self._invalid_response("text detection box is outside the frame")
            boxes.append(((left, top, right, bottom), score))
        return boxes

    def translate_contextual(
        self, text: str, *, role: str, rules: str, speaker: str, history,
        glossary: tuple[tuple[str, str], ...] = (), on_partial=None,
    ) -> str:
        context = {"role": role, "rules": rules, "speaker": speaker, "history": history}
        if glossary:
            context["glossary"] = glossary
        return self._translate([text], context, on_partial=on_partial)[0]

    def translate_contextual_batch(
        self, texts: list[str], *, role: str = "dialogue", rules: str = "", speaker: str = "", history=(),
        glossary: tuple[tuple[str, str], ...] = (), on_partial=None,
    ) -> list[str]:
        context = {"role": role, "rules": rules, "speaker": speaker, "history": history}
        if glossary:
            context["glossary"] = glossary
        return self._translate(texts, context, on_partial=on_partial)

    def translate_image(
        self, frame: np.ndarray, *, role: str, rules: str, speaker: str, history,
        on_partial=None, on_vision_source=None,
    ) -> tuple[str, str]:
        self.last_token_count = None
        self.last_tokens_per_second = None
        self.last_latency_ms = None
        if self._ocr_settings.flow != FLOW_DIRECT or not self._ocr_settings.qwen_vision:
            raise LiveModelError("Live image translation requires Qwen Vision.")
        height, width, binary = self._frame_packet(frame, "Qwen Vision")
        partial_handler = (lambda *args: on_partial(args[-1])) if on_partial is not None else None
        result = self._request(
            {
                "op": "translate_image", "height": height, "width": width,
                "context": {"role": role, "rules": rules, "speaker": speaker, "history": history},
                "stream": True,
                **self._qwen_metadata(),
            },
            binary,
            on_partial=partial_handler,
            on_vision_source=on_vision_source,
        )
        if not _is_image_translation(result):
            self._invalid_response("the image translator must return the source and translation")
        return result[0], result[1]

    def _qwen_metadata(self):
        with self._lock:
            settings = self._ocr_settings
        metadata = {
            "flow": FLOW_DIRECT, "qwen_context": settings.qwen_context, "qwen_model": settings.qwen_model,
            "qwen_quant": settings.qwen_quant,
            "qwen_thinking": settings.qwen_thinking, "qwen_vision": settings.qwen_vision,
            "qwen_vision_fast": settings.qwen_vision_fast and not settings.game_script_enabled,
            "qwen_temperature": settings.qwen_temperature,
            "qwen_backend": settings.qwen_backend,
            "qwen_speculative": settings.qwen_speculative,
        }
        if settings.qwen_rule is not None:
            metadata["qwen_rules"] = settings.qwen_rule.text
        return metadata

    def _translate(self, texts: list[str], context=None, *, on_partial=None) -> list[str]:
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise TypeError("Live translation expects a list of strings")
        if not texts:
            with self._lock:
                if self._closed:
                    raise LiveModelError("Live model client is closed")
                return []
        self.last_token_count = None
        self.last_tokens_per_second = None
        self.last_latency_ms = None
        metadata = {"op": "translate", "texts": texts, "ja_model": self._ocr_settings.ja_model}
        partial_handler = None
        if self._ocr_settings.flow == FLOW_NLLB_VINAI:
            metadata["flow"] = FLOW_NLLB_VINAI
        if self._ocr_settings.flow == FLOW_DIRECT:
            metadata.update(self._qwen_metadata())
            metadata["stream"] = True
            if context is not None:
                metadata["context"] = context
                if on_partial is not None:
                    if len(texts) == 1:
                        partial_handler = lambda *args: on_partial(args[-1])
                    else:
                        def partial_handler(*args):
                            idx, partial_text = (args[0], args[1]) if len(args) == 2 else (0, args[0])
                            if not (0 <= idx < len(texts)):
                                self._invalid_response("invalid partial translation index")
                            on_partial(idx, partial_text)
            elif on_partial is not None:
                def partial_handler(*args):
                    idx, partial_text = (args[0], args[1]) if len(args) == 2 else (0, args[0])
                    if not (0 <= idx < len(texts)):
                        self._invalid_response("invalid partial translation index")
                    on_partial(idx, partial_text)
        result = self._request(metadata, on_partial=partial_handler)
        if not _is_translation_batch(result, len(texts)):
            self._invalid_response("the translator must return one string per input")
        return result

    def _get_process(self):
        with self._lock:
            if self._closed:
                raise LiveModelError("Live model client is closed")
            if self._process is None:
                env = _worker_environment()
                executable = env.get("MANGALENS_LIVE_PYTHON") or sys.executable
                self._process = subprocess.Popen(
                    [executable, "-E", "-s", "-u", str(_WORKER)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL if sys.stderr is None else None,
                    env=env,
                    cwd=_ROOT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            if self._io_process is not self._process:
                self._start_io_threads(self._process)
            return self._process

    def _receive_preview(self, process, message, data):
        with self._lock:
            preview = self._preview
            if (self._process is not process or preview is None or data
                    or message.keys() != {"ocr_preview", "result"}
                    or type(message["ocr_preview"]) is not int
                    or message["ocr_preview"] != preview.request_id):
                raise ValueError("Unexpected OCR preview reply")
            self._preview = None
        rows = message["result"]
        try:
            if rows is not None:
                rows = self._ocr_rows(rows, preview.width, preview.height)
        except LiveModelError as error:
            preview.future.set_result(None)
            raise ValueError(str(error)) from error
        preview.future.set_result(rows)

    def _start_io_threads(self, process) -> None:
        events: Queue = Queue()
        write_queue: Queue = Queue()
        self._events = events
        self._write_queue = write_queue
        self._io_process = process

        def read_loop() -> None:
            try:
                while True:
                    packet = read_packet(process.stdout)
                    if packet is None:
                        events.put(("reply", None))
                        return
                    message, data = packet
                    if "ocr_preview" in message:
                        self._receive_preview(process, message, data)
                        continue
                    if "phase" in message:
                        phase = message["phase"]
                        if (message.keys() != {"phase"} or data
                                or not isinstance(phase, str) or phase not in _INFERENCE_PHASES):
                            raise ValueError("Invalid live inference progress packet")
                        with self._lock:
                            if self._process is process:
                                self.inference_phase = phase
                                if phase == "translating":
                                    self.qwen_startup_pending = False
                        continue
                    if "partial" in message:
                        partial_text = message["partial"]
                        partial_index = message.get("index")
                        allowed_keys = {"partial", "index"} if "index" in message else {"partial"}
                        if (message.keys() != allowed_keys or data
                                or not isinstance(partial_text, str)
                                or ("index" in message and (type(partial_index) is not int or partial_index < 0))):
                            raise ValueError("Invalid live inference partial packet")
                        events.put(("partial", (partial_index, partial_text)))
                        continue
                    if "vision_source" in message:
                        source_text = message["vision_source"]
                        if message.keys() != {"vision_source"} or data or not isinstance(source_text, str):
                            raise ValueError("Invalid live inference vision source packet")
                        events.put(("vision_source", source_text))
                        continue
                    events.put(("reply", packet))
            except (OSError, ValueError) as error:
                events.put(("error", error))
            finally:
                with self._lock:
                    pending = self._preview if self._process is process else None
                    if pending is not None:
                        self._preview = None
                if pending is not None:
                    pending.future.set_result(None)

        def write_loop() -> None:
            try:
                while True:
                    item = write_queue.get()
                    if item is None:
                        return
                    req_meta, req_binary = item
                    with self._write_lock:
                        write_packet(process.stdin, req_meta, req_binary)
            except (OSError, ValueError) as error:
                events.put(("error", error))

        Thread(target=read_loop, name="MangaLens live model stdout", daemon=True).start()
        Thread(target=write_loop, name="MangaLens live model stdin", daemon=True).start()

    def _request(self, metadata, binary=b"", *, on_partial=None, on_vision_source=None):
        self.inference_phase = "starting" if self._process is None else None
        try:
            return self._exchange_request(
                {**metadata, "report_progress": True}, binary,
                on_partial=on_partial, on_vision_source=on_vision_source,
            )
        finally:
            self.inference_phase = None

    def _exchange_request(self, metadata, binary, *, on_partial=None, on_vision_source=None):
        operation = metadata["op"]
        try:
            process = self._get_process()
        except OSError as error:
            self.close()
            raise LiveModelError(f"Could not start the live inference worker: {error}") from error

        with self._lock:
            if self._closed or self._process is not process:
                raise LiveModelError("Live model client is closed")
            self._next_request_id += 1
            request_id = self._next_request_id
            self._active_request_id = request_id
            events = self._events
            write_queue = self._write_queue

        request_metadata = {**metadata, "request_id": request_id}
        write_queue.put((request_metadata, binary))
        deadline = monotonic() + self._request_timeout
        try:
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    self.close()
                    raise LiveModelError(f"Live {operation} timed out")
                try:
                    kind, payload = events.get(timeout=remaining)
                except Empty:
                    self.close()
                    raise LiveModelError(f"Live {operation} timed out") from None
                if kind == "partial":
                    if on_partial is not None:
                        partial_index, partial_text = payload
                        if partial_index is None:
                            on_partial(partial_text)
                        else:
                            on_partial(partial_index, partial_text)
                    continue
                if kind == "vision_source":
                    if on_vision_source is not None:
                        on_vision_source(payload)
                    continue
                if kind == "error":
                    self.close()
                    error_type = (LiveWorkerDisconnected if isinstance(payload, (BrokenPipeError, ConnectionResetError))
                                  else LiveModelError)
                    raise error_type(f"Live {operation} connection failed: {payload}") from payload
                response = payload
                break
        except LiveModelError:
            raise
        except Exception:
            self.close()
            raise
        finally:
            with self._lock:
                if self._active_request_id == request_id:
                    self._active_request_id = None
        if response is None:
            self.close()
            raise LiveWorkerDisconnected(
                f"Live inference worker exited during {operation}. Check the live runtime setup."
            )
        message, data = response
        if message.get("ok") is False and message.get("cancelled") is True and not data:
            raise LiveRequestCancelled("Live request cancelled")
        if message.get("ok") is False and isinstance(message.get("error"), str) and not data:
            if message.get("recoverable") is True:
                raise RecoverableLiveModelError(f"Live {operation} failed: {message['error']}")
            self.close()
            raise LiveModelError(f"Live {operation} failed: {message['error']}")
        if message.get("ok") is not True or "result" not in message or data:
            self._invalid_response("invalid response packet")
        if operation in ("translate", "translate_image"):
            if self._ocr_settings.flow == FLOW_DIRECT:
                self.last_qwen_engine = message.get("qwen_engine")
                count = message.get("token_count")
                if type(count) is int and count >= 0:
                    self.last_token_count = count
                tps = message.get("tokens_per_second")
                if isinstance(tps, (int, float)) and tps > 0:
                    self.last_tokens_per_second = float(tps)
            lat = message.get("latency_ms")
            if isinstance(lat, (int, float)) and lat >= 0:
                self.last_latency_ms = float(lat)
        return message["result"]

    def _invalid_response(self, reason):
        self.close()
        raise LiveModelError(f"Live inference protocol error: {reason}")

    def close(self):
        """Terminate and reap the worker. Safe before startup or after failure."""
        with self._lock:
            self._closed = True
            self._active_request_id = None
            process, self._process = self._process, None
            preview, self._preview = self._preview, None
            write_queue, self._write_queue = self._write_queue, None
            self._events = None
            self._io_process = None
        if preview is not None:
            preview.future.set_result(None)
        if write_queue is not None:
            write_queue.put(None)
        if process is None:
            return
        # Reap the child before closing the streams, since a background I/O
        # thread may be waiting on either pipe while holding its buffer lock.
        if process.poll() is None:
            process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout):
            with suppress(OSError):
                stream.close()


_MISSING_ATTR = object()


def _is_valid_request_id(value) -> bool:
    return value is None or type(value) is int


def capture_inflight_request(models) -> tuple[object | None, int | None]:
    """Capture an in-flight model client and its active request ID when supported."""
    if models is None:
        return None, None
    rid = getattr(models, "active_request_id", _MISSING_ATTR)
    if rid is not _MISSING_ATTR and _is_valid_request_id(rid):
        return models, rid
    return models, None


def cancel_inflight_request(
    models,
    request_id: int | None = None,
    *,
    log: logging.Logger | None = None,
    message: str = "Error cancelling live model request",
) -> None:
    """Cancel an in-flight model request, passing request_id when keyed cancel is supported."""
    if models is None:
        return
    cancel_fn = getattr(models, "cancel", None)
    if not callable(cancel_fn):
        return
    try:
        rid = getattr(models, "active_request_id", _MISSING_ATTR)
        if rid is not _MISSING_ATTR and _is_valid_request_id(rid):
            if request_id is None:
                return
            cancel_fn(request_id=request_id)
        else:
            cancel_fn()
    except Exception:
        if log is not None:
            log.exception(message)


def _is_translation_batch(result, size):
    return (
        isinstance(result, list)
        and len(result) == size
        and all(isinstance(text, str) for text in result)
    )


def _is_image_translation(result):
    return (
        isinstance(result, (list, tuple))
        and len(result) == 2
        and all(isinstance(text, str) for text in result)
        and bool(result[0].strip()) == bool(result[1].strip())
    )


def _validate_recognition_boxes(boxes, width: int, height: int) -> list[list[int]]:
    if not isinstance(boxes, (list, tuple)):
        raise ValueError("Box recognition expects a sequence of boxes")
    validated: list[list[int]] = []
    for box in boxes:
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(type(value) is not int for value in box)
        ):
            raise ValueError("Invalid recognition box")
        left, top, right, bottom = box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Recognition box is outside the frame")
        validated.append([left, top, right, bottom])
    return validated
