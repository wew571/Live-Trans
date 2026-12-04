"""Client and framed pipe protocol for the isolated live inference runtime."""

from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
import sys
from threading import Lock, Thread
from typing import TYPE_CHECKING

from core.ocr_settings import FLOW_DIRECT, FLOW_NLLB_VINAI, OCRSettings

if TYPE_CHECKING:
    import numpy as np

_HEADER = struct.Struct("!II")
_MAX_JSON_BYTES = 4 * 1024 * 1024
_MAX_FRAME_BYTES = 128 * 1024 * 1024
_WORKER = Path(__file__).with_name("live_inference_worker.py").resolve()
_ROOT = _WORKER.parent.parent
_INFERENCE_PHASES = frozenset({
    "loading_ocr", "recognizing", "loading_qwen", "loading_translator", "translating",
})


class LiveModelError(RuntimeError):
    """The live inference worker could not complete a request."""


class LiveWorkerDisconnected(LiveModelError):
    """The worker's pipe closed before it could finish the request."""


class RecoverableLiveModelError(LiveModelError):
    """A single-frame inference output error that leaves the worker healthy."""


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
        path for path in (runtime, str(_ROOT), env.get("PYTHONPATH")) if path
    )
    return env


class LiveModelClient:
    """Run OCR and translation synchronously on one inference thread.

    The process starts on the first nonempty request. Another thread may call
    close() to interrupt a pending request and release the child process.
    """

    def __init__(self, *, request_timeout: float = 180.0, ocr_settings: OCRSettings = OCRSettings()):
        self._request_timeout = request_timeout
        self._ocr_settings = ocr_settings
        self._lock = Lock()
        self._process = None
        self._closed = False
        # A prepare reply precedes readiness. The first Qwen translation confirms it.
        self.qwen_startup_pending = ocr_settings.flow == FLOW_DIRECT
        self.inference_phase: str | None = None
        self.last_token_count: int | None = None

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
        result = self._request(metadata)
        if result is not None:
            self._invalid_response("invalid model preparation result")

    def translate(self, texts: list[str]) -> list[str]:
        return self._translate(texts)

    def detect_text(self, frame: np.ndarray, *, size="medium"):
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
        glossary: tuple[tuple[str, str], ...] = (),
    ) -> str:
        context = {"role": role, "rules": rules, "speaker": speaker, "history": history}
        if glossary:
            context["glossary"] = glossary
        return self._translate([text], context)[0]

    def translate_image(self, frame: np.ndarray, *, role: str, rules: str, speaker: str, history) -> tuple[str, str]:
        self.last_token_count = None
        if self._ocr_settings.flow != FLOW_DIRECT or not self._ocr_settings.qwen_vision:
            raise LiveModelError("Live image translation requires Qwen Vision.")
        height, width, binary = self._frame_packet(frame, "Qwen Vision")
        result = self._request({
            "op": "translate_image", "height": height, "width": width,
            "context": {"role": role, "rules": rules, "speaker": speaker, "history": history},
            **self._qwen_metadata(),
        }, binary)
        if not _is_image_translation(result):
            self._invalid_response("the image translator must return the source and translation")
        return result[0], result[1]

    def _qwen_metadata(self):
        settings = self._ocr_settings
        metadata = {
            "flow": FLOW_DIRECT, "qwen_context": settings.qwen_context, "qwen_model": settings.qwen_model,
            "qwen_quant": settings.qwen_quant,
            "qwen_thinking": settings.qwen_thinking, "qwen_vision": settings.qwen_vision,
        }
        if settings.qwen_rule is not None:
            metadata["qwen_rules"] = settings.qwen_rule.text
        return metadata

    def _translate(self, texts: list[str], context=None) -> list[str]:
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise TypeError("Live translation expects a list of strings")
        self.last_token_count = None
        if not texts:
            with self._lock:
                if self._closed:
                    raise LiveModelError("Live model client is closed")
                return []
        metadata = {"op": "translate", "texts": texts, "ja_model": self._ocr_settings.ja_model}
        if self._ocr_settings.flow == FLOW_NLLB_VINAI:
            metadata["flow"] = FLOW_NLLB_VINAI
        if self._ocr_settings.flow == FLOW_DIRECT:
            metadata.update(self._qwen_metadata())
            if context is not None:
                metadata["context"] = context
        result = self._request(metadata)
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
                    [executable, "-u", str(_WORKER)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL if sys.stderr is None else None,
                    env=env,
                    cwd=_ROOT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            return self._process

    def _request(self, metadata, binary=b""):
        self.inference_phase = "starting" if self._process is None else None
        try:
            return self._exchange_request({**metadata, "report_progress": True}, binary)
        finally:
            self.inference_phase = None

    def _exchange_request(self, metadata, binary):
        operation = metadata["op"]
        try:
            process = self._get_process()
        except OSError as error:
            self.close()
            raise LiveModelError(f"Could not start the live inference worker: {error}") from error

        # Timed pipe I/O also covers a worker that stops reading stdin mid-frame.
        reply = Queue(maxsize=1)

        def exchange():
            try:
                write_packet(process.stdin, metadata, binary)
                while True:
                    packet = read_packet(process.stdout)
                    if packet is None or "phase" not in packet[0]:
                        reply.put(packet)
                        return
                    message, data = packet
                    phase = message["phase"]
                    if (message.keys() != {"phase"} or data
                            or not isinstance(phase, str) or phase not in _INFERENCE_PHASES):
                        raise ValueError("Invalid live inference progress packet")
                    with self._lock:
                        if self._process is process:
                            self.inference_phase = phase
                            if phase == "translating":
                                self.qwen_startup_pending = False
            except (OSError, ValueError) as error:
                reply.put(error)

        thread = Thread(target=exchange, name="MangaLens live model pipe", daemon=True)
        thread.start()
        try:
            response = reply.get(timeout=self._request_timeout)
        except Empty:
            self.close()
            raise LiveModelError(f"Live {operation} timed out") from None
        if isinstance(response, Exception):
            self.close()
            error_type = (LiveWorkerDisconnected if isinstance(response, (BrokenPipeError, ConnectionResetError))
                          else LiveModelError)
            raise error_type(f"Live {operation} connection failed: {response}") from response
        if response is None:
            self.close()
            raise LiveWorkerDisconnected(
                f"Live inference worker exited during {operation}. Check the live runtime setup."
            )
        message, data = response
        if message.get("ok") is False and isinstance(message.get("error"), str) and not data:
            if message.get("recoverable") is True:
                raise RecoverableLiveModelError(f"Live {operation} failed: {message['error']}")
            self.close()
            raise LiveModelError(f"Live {operation} failed: {message['error']}")
        if message.get("ok") is not True or "result" not in message or data:
            self._invalid_response("invalid response packet")
        if operation in ("translate", "translate_image") and self._ocr_settings.flow == FLOW_DIRECT:
            count = message.get("token_count")
            if type(count) is int and count >= 0:
                self.last_token_count = count
        return message["result"]

    def _invalid_response(self, reason):
        self.close()
        raise LiveModelError(f"Live inference protocol error: {reason}")

    def close(self):
        """Terminate and reap the worker. Safe before startup or after failure."""
        with self._lock:
            self._closed = True
            process, self._process = self._process, None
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
