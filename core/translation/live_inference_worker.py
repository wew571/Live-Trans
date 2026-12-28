"""Process entry point for the live OCR and translation models."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
import ctypes
from ctypes import wintypes
import inspect
from math import ceil, floor, isfinite
import os
from pathlib import Path
from queue import Queue
import site
import sys
from threading import Event, Lock, Thread
from time import monotonic, perf_counter, sleep

_ROOT = Path(__file__).resolve().parents[2]


def _bootstrap_sys_path(root: Path, env=os.environ) -> None:
    runtime = env.get("LIVE_PYTHONPATH")
    default_runtime = root / "models" / "live-runtime"
    if runtime is None and default_runtime.is_dir():
        runtime = str(default_runtime)
    runtime_entries = [str(root / entry) for entry in (runtime.split(os.pathsep) if runtime else ()) if entry]
    prefix: list[str] = []
    for entry in runtime_entries:
        if os.path.isdir(entry):
            before = list(sys.path)
            site.addsitedir(entry, known_paths=set())
            if sys.path[:len(before)] == before:
                added = sys.path[len(before):]
                del sys.path[len(before):]
            else:
                before_keys = {os.path.normcase(os.path.abspath(p)) if p else "" for p in before}
                added = [
                    p for p in sys.path
                    if (os.path.normcase(os.path.abspath(p)) if p else "") not in before_keys
                ]
                sys.path[:] = before
            prefix.append(entry)
            prefix.extend(added)
        else:
            prefix.append(entry)
    prefix.append(str(root))
    seen: set[str] = set()
    ordered: list[str] = []
    for entry in (*prefix, *sys.path):
        key = os.path.normcase(os.path.abspath(entry)) if entry else ""
        if key in seen:
            continue
        seen.add(key)
        ordered.append(entry)
    sys.path[:] = ordered


if __name__ in ("__main__", "live_inference_worker"):
    _bootstrap_sys_path(_ROOT)

from core.translation.live_models import (
    _is_image_translation, _is_translation_batch, _validate_recognition_boxes, read_packet, write_packet,
)
from core.translation.live_translator import load_translator
try:
    from core.translation.live_qwen import QwenCancelledError, QwenOutputError
except ImportError:
    from core.translation.live_qwen import QwenOutputError

    class QwenCancelledError(RuntimeError):
        pass
from core.settings.ocr_settings import (
    DEFAULT_JA_MODEL, FLOW_DIRECT, FLOW_NLLB_VINAI, FLOW_PIVOT, HISTORY_TURNS_MAX, OCR_SIZES, QWEN_4B,
    QWEN_BACKEND_AUTO, QWEN_CONTEXT_DEFAULT, QWEN_TEMPERATURE_DEFAULT, VISION_DET_SIZE, VISION_SCRIPT_REC_SIZE,
    OCRSettings, normalize_qwen_temperature, ocr_model_key,
)
from core.translation.qwen_assets import DEFAULT_QWEN_QUANT
from core.live.win_timer import HighResTimerLease
from core.setup.setup_models import resolve_model

_STREAM_MIN_INTERVAL = 0.032
_FILE_TYPE_PIPE = 3
_ERROR_BROKEN_PIPE = 109
_ERROR_PIPE_NOT_CONNECTED = 233
_HOT_POLL_SECONDS = 0.015

if os.name == "nt":
    import msvcrt

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.GetFileType.argtypes = [wintypes.HANDLE]
    _KERNEL32.GetFileType.restype = wintypes.DWORD
    _KERNEL32.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _KERNEL32.PeekNamedPipe.restype = wintypes.BOOL
    _KERNEL32.ReadFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    _KERNEL32.ReadFile.restype = wintypes.BOOL
    _KERNEL32.SwitchToThread.argtypes = []
    _KERNEL32.SwitchToThread.restype = wintypes.BOOL
else:
    _KERNEL32 = None


class _WindowsPipeStream:
    """Wait via PeekNamedPipe so UCRT/kernel stdio handles never deadlock during DLL/process init."""

    def __init__(self, handle: int, stop_event: Event):
        self._handle = wintypes.HANDLE(handle)
        self._stop_event = stop_event
        self._buffer = bytearray()
        self._chunk = ctypes.create_string_buffer(65536)
        self._last_active = perf_counter()

    def cancel(self) -> None:
        self._stop_event.set()

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size < 0:
            chunks = [bytes(self._buffer)]
            self._buffer.clear()
            while (chunk := self._read_available(len(self._chunk))):
                chunks.append(chunk)
            return b"".join(chunks)
        while len(self._buffer) < size:
            chunk = self._read_available(size - len(self._buffer))
            if not chunk:
                break
            self._buffer.extend(chunk)
        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data

    def _read_available(self, max_bytes: int) -> bytes:
        avail = wintypes.DWORD()
        read_count = wintypes.DWORD()
        spins = 0
        while not self._stop_event.is_set():
            if not _KERNEL32.PeekNamedPipe(self._handle, None, 0, None, ctypes.byref(avail), None):
                err = ctypes.get_last_error()
                if err in (_ERROR_BROKEN_PIPE, _ERROR_PIPE_NOT_CONNECTED):
                    return b""
                raise OSError(err, ctypes.FormatError(err))
            if avail.value > 0:
                to_read = min(max_bytes, avail.value, len(self._chunk))
                if not _KERNEL32.ReadFile(self._handle, self._chunk, to_read, ctypes.byref(read_count), None):
                    err = ctypes.get_last_error()
                    if err in (_ERROR_BROKEN_PIPE, _ERROR_PIPE_NOT_CONNECTED):
                        return b""
                    raise OSError(err, ctypes.FormatError(err))
                self._last_active = perf_counter()
                return self._chunk.raw[:read_count.value]
            # Stay responsive right after recent IPC activity, then sleep 1 ms (under HighResTimerLease).
            if spins < 32 and (perf_counter() - self._last_active) < _HOT_POLL_SECONDS:
                spins += 1
                _KERNEL32.SwitchToThread()
            else:
                sleep(0.001)
        return b""


def _pipe_input_stream(stream, stop_event: Event):
    if _KERNEL32 is None:
        return stream
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return stream
    try:
        handle = msvcrt.get_osfhandle(fd)
    except OSError:
        return stream
    if _KERNEL32.GetFileType(wintypes.HANDLE(handle)) != _FILE_TYPE_PIPE:
        return stream
    return _WindowsPipeStream(handle, stop_event)


def _onnx_ocr_path(role, size):
    directory = Path(resolve_model(_ROOT, ocr_model_key(role, size)))
    if not all((directory / name).is_file() for name in ("inference.onnx", "inference.yml")):
        raise RuntimeError(f"Install the PP-OCRv6 {size} {role} ONNX model from Setup.")
    return directory


def _load_ocr(settings: OCRSettings = OCRSettings()):
    from core.ocr.live_ocr_onnx import OnnxOCR

    return OnnxOCR(_onnx_ocr_path("det", settings.det), _onnx_ocr_path("rec", settings.rec))


def _decode_frame(request, pixels):
    import numpy as np

    width, height = request.get("width"), request.get("height")
    if (
        type(width) is not int
        or type(height) is not int
        or width < 1
        or height < 1
        or len(pixels) != height * width * 3
    ):
        raise ValueError("Invalid live image frame dimensions")
    return np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))


def _load_text_detector(size):
    from core.ocr.live_ocr_onnx import OnnxTextDetector

    return OnnxTextDetector(_onnx_ocr_path("det", size))


def _load_text_recognizer(size):
    from core.ocr.live_ocr_onnx import OnnxTextRecognizer

    return OnnxTextRecognizer(_onnx_ocr_path("rec", size))


def _resolve_recognizer_size(preferred: str) -> str | None:
    if preferred not in OCR_SIZES:
        raise ValueError("Unsupported text recognition size")
    candidates = ("small",) if preferred == "small" else (preferred, "small")
    for size in candidates:
        try:
            _onnx_ocr_path("rec", size)
            return size
        except (RuntimeError, OSError):
            continue
    return None


def _supported_kwargs(func, **candidates):
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return candidates
    return {
        name: value
        for name, value in candidates.items()
        if (param := parameters.get(name)) is not None
        and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def _cancelled_error_types():
    qwen_mod = sys.modules.get("core.translation.live_qwen")
    mod_err = getattr(qwen_mod, "QwenCancelledError", None)
    if isinstance(mod_err, type) and issubclass(mod_err, BaseException) and mod_err is not QwenCancelledError:
        return (QwenCancelledError, mod_err)
    return (QwenCancelledError,)


def _locate_text(detector, frame):
    height, width = frame.shape[:2]
    boxes = []
    for result in detector.predict(frame, limit_side_len=1280, limit_type="max"):
        for polygon, score in zip(result["dt_polys"], result["dt_scores"], strict=True):
            x, y = zip(*polygon)
            box = (max(0, floor(min(x))), max(0, floor(min(y))), min(width, ceil(max(x))), min(height, ceil(max(y))))
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4 and 0.5 <= float(score) <= 1:
                boxes.append((box, float(score)))
    return boxes


def _is_short_latin_fragment(text: str) -> bool:
    alnum = [ch for ch in text if ch.isalnum()]
    return 1 <= len(alnum) <= 3 and all(ch.isascii() for ch in alnum)


def _filter_ocr_detections(
    entries: list[tuple[tuple[int, int, int, int], str, float | None, float | None]],
    *,
    frame_height: int | None = None,
    frame_width: int | None = None,
) -> list[tuple[tuple[int, int, int, int], str]]:
    stage1 = []
    for box, text, rec_score, det_score in entries:
        is_short = _is_short_latin_fragment(text)
        rec_threshold = 0.85 if is_short else 0.55
        det_threshold = 0.72 if is_short else 0.50
        if rec_score is not None and not (isfinite(rec_score) and rec_score >= rec_threshold):
            continue
        if det_score is not None and not (isfinite(det_score) and det_score >= det_threshold):
            continue
        stage1.append((box, text, is_short, rec_score, det_score))

    anchor_heights = sorted(box[3] - box[1] for box, _, is_short, _, _ in stage1 if not is_short)
    median_h = anchor_heights[len(anchor_heights) // 2] if anchor_heights else None
    effective_height = max(
        frame_height if (frame_height is not None and frame_height > 0) else 0,
        round(frame_width * 9 / 16) if (frame_width is not None and frame_width > 0) else 0,
    )
    giant_limit = max(72, round(effective_height * 0.14)) if effective_height > 0 else 72

    kept = []
    for box, text, is_short, rec_score, det_score in stage1:
        w = box[2] - box[0]
        h = box[3] - box[1]
        if is_short:
            if median_h is not None and h > max(56, 2.2 * median_h):
                continue
            if median_h is None:
                high_conf = (
                    rec_score is not None
                    and det_score is not None
                    and rec_score >= 0.96
                    and det_score >= 0.88
                )
                if not high_conf and h >= giant_limit and w >= giant_limit:
                    continue
        kept.append((box, text))
    return kept


def _recognize(ocr, frame):
    height, width = frame.shape[:2]
    entries = []
    results = ocr.predict(frame, text_det_limit_side_len=960, text_det_limit_type="max")
    for result in results:
        polys = list(result["rec_polys"])
        texts = list(result["rec_texts"])
        rec_scores = result.get("rec_scores")
        det_scores = result.get("det_scores")
        if rec_scores is None:
            rec_scores = [None] * len(polys)
        if det_scores is None:
            det_scores = [None] * len(polys)
        for polygon, value, rec_score, det_score in zip(polys, texts, rec_scores, det_scores, strict=True):
            text = value.strip()
            if not text:
                continue
            x, y = zip(*polygon)
            left = max(0, floor(min(x)))
            top = max(0, floor(min(y)))
            right = min(width, ceil(max(x)))
            bottom = min(height, ceil(max(y)))
            if left < right and top < bottom:
                entries.append((
                    (left, top, right, bottom),
                    text,
                    None if rec_score is None else float(rec_score),
                    None if det_score is None else float(det_score),
                ))
    return _filter_ocr_detections(entries, frame_height=height, frame_width=width)


def _load_translation(request, resources):
    settings = OCRSettings(
        ja_model=request.get("ja_model", DEFAULT_JA_MODEL),
        flow=request.get("flow", FLOW_PIVOT),
        qwen_context=request.get("qwen_context", QWEN_CONTEXT_DEFAULT),
        qwen_model=request.get("qwen_model", QWEN_4B),
        qwen_quant=request.get("qwen_quant", DEFAULT_QWEN_QUANT),
        qwen_thinking=request.get("qwen_thinking", False),
        qwen_vision=request.get("qwen_vision", False),
        qwen_vision_fast=bool(request.get("qwen_vision_fast", False)) and bool(request.get("qwen_vision", False)),
        qwen_temperature=request.get("qwen_temperature", QWEN_TEMPERATURE_DEFAULT),
        qwen_backend=request.get("qwen_backend", QWEN_BACKEND_AUTO),
        qwen_speculative=request.get("qwen_speculative", False),
    )
    if settings.flow == FLOW_NLLB_VINAI:
        return load_translator(direct_japanese=True)
    if settings.flow != FLOW_DIRECT:
        return load_translator(settings.ja_model)

    from core.translation.live_qwen import QwenTranslator
    from core.setup.setup_models import (
        qwen_cuda_server_path, qwen_dflash_path, qwen_eagle3_path,
        qwen_eagle3_v1_path, qwen_eagle3_v2_path, qwen_eagle3_v3_path,
        qwen_eagle3_v4_path, qwen_eagle3_v5_path, qwen_mmproj_path,
        qwen_model_path, qwen_server_path,
    )

    model_path = qwen_model_path(_ROOT, settings.qwen_model, settings.qwen_quant)
    options = {"rules": request.get("qwen_rules", ""), "thinking": settings.qwen_thinking}
    if settings.qwen_vision:
        options["mmproj_path"] = qwen_mmproj_path(_ROOT, settings.qwen_model)
    params = inspect.signature(QwenTranslator).parameters
    if "temperature" in params:
        options["temperature"] = settings.qwen_temperature
    if "backend" in params:
        options["backend"] = settings.qwen_backend
    if "cuda_server_path" in params:
        options["cuda_server_path"] = qwen_cuda_server_path(_ROOT)
    if "dflash_path" in params:
        options["dflash_path"] = qwen_dflash_path(_ROOT, settings.qwen_model)
    if "eagle3_path" in params:
        options["eagle3_path"] = qwen_eagle3_path(_ROOT, settings.qwen_model)
    if "eagle3_v1_path" in params:
        options["eagle3_v1_path"] = qwen_eagle3_v1_path(_ROOT, settings.qwen_model)
    if "eagle3_v2_path" in params:
        options["eagle3_v2_path"] = qwen_eagle3_v2_path(_ROOT, settings.qwen_model)
    if "eagle3_v3_path" in params:
        options["eagle3_v3_path"] = qwen_eagle3_v3_path(_ROOT, settings.qwen_model)
    if "eagle3_v4_path" in params:
        options["eagle3_v4_path"] = qwen_eagle3_v4_path(_ROOT, settings.qwen_model, settings.qwen_quant)
    if "eagle3_v5_path" in params:
        options["eagle3_v5_path"] = qwen_eagle3_v5_path(_ROOT, settings.qwen_model, settings.qwen_quant)
    if "speculative" in params:
        options["speculative"] = settings.qwen_speculative
    if "vision_fast" in params:
        options["vision_fast"] = settings.qwen_vision_fast
    translator_type = QwenTranslator
    if (
        os.name == "nt"
        and os.environ.get("LIVE_QWEN_NATIVE") != "0"
        and getattr(QwenTranslator, "__module__", None) == "core.translation.live_qwen"
    ):
        from core.translation.qwen_native import WorkerQwen, supports_native_settings

        if supports_native_settings(settings):
            translator_type = WorkerQwen
    translator = translator_type(model_path, qwen_server_path(_ROOT), settings.qwen_context, **options)
    resources.callback(translator.close)
    return translator


def serve(input_stream, output_stream):
    timer_lease = HighResTimerLease()
    timer_lease.acquire()
    try:
        with ExitStack() as resources:
            _serve(input_stream, output_stream, resources)
    finally:
        timer_lease.release()


def _translation_context(context, *, allow_glossary=False):
    if not isinstance(context, dict):
        raise ValueError("Contextual translation expects a context object")
    role, rules, speaker, history = (context.get(key) for key in ("role", "rules", "speaker", "history"))
    if (
        role not in ("speaker", "dialogue")
        or not isinstance(rules, str)
        or not isinstance(speaker, str)
        or not isinstance(history, list)
        or len(history) > HISTORY_TURNS_MAX
        or any(
            not isinstance(turn, list) or len(turn) != 3 or any(not isinstance(part, str) for part in turn)
            for turn in history
        )
    ):
        raise ValueError("Invalid live translation context")
    result = {"role": role, "rules": rules, "speaker": speaker, "history": history}
    if "glossary" in context:
        glossary = context["glossary"]
        if not allow_glossary or role != "dialogue" or not isinstance(glossary, list) or any(
            not isinstance(entry, list) or len(entry) != 2
            or any(not isinstance(part, str) or not part.strip() for part in entry)
            for entry in glossary
        ):
            raise ValueError("Invalid live translation glossary")
        if glossary:
            result["glossary"] = glossary
    return result


def _serve(input_stream, output_stream, resources):
    ocr = None
    detectors = {}
    recognizers = {}
    translator = None
    output_lock = Lock()
    cancel_lock = Lock()
    request_queue: Queue = Queue()
    active_request_id: int | None = None
    active_cancel: Event | None = None
    active_translator = None
    cancelled_ids: deque[int] = deque(maxlen=32)

    def send_packet(metadata):
        with output_lock:
            write_packet(output_stream, metadata)

    def register_cancel(rid: int) -> None:
        with cancel_lock:
            if active_request_id == rid:
                if active_cancel is not None:
                    active_cancel.set()
                if active_translator is not None:
                    cancel_fn = getattr(active_translator, "cancel", None)
                    if callable(cancel_fn):
                        cancel_fn()
                return
            if rid not in cancelled_ids:
                cancelled_ids.append(rid)

    stop_reader = Event()
    pipe_input = _pipe_input_stream(input_stream, stop_reader)
    # A single ONNX instance is shared with foreground OCR. Translation remains
    # on the main worker thread, including all streaming and cancellation state.
    ocr_lock = Lock()
    preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-ocr")

    def preview_ocr(request, pixels):
        rows = None
        try:
            frame = _decode_frame(request, pixels)
            with ocr_lock:
                if ocr is not None:
                    rows = _recognize(ocr, frame)
        except Exception:
            # The ordinary OCR path will retry and report any persistent error.
            rows = None
        with suppress(OSError, ValueError):
            send_packet({"ocr_preview": request["request_id"], "result": rows})

    def read_stdin() -> None:
        try:
            while (packet := read_packet(pipe_input)) is not None:
                request, binary = packet
                if request.get("op") == "cancel" and not binary and type(rid := request.get("request_id")) is int:
                    register_cancel(rid)
                    continue
                if request.get("op") == "ocr_preview" and type(request.get("request_id")) is int:
                    preview_pool.submit(preview_ocr, request, binary)
                    continue
                request_queue.put(("packet", packet))
        except (OSError, ValueError) as error:
            request_queue.put(("error", error))
            return
        request_queue.put(("eof", None))

    def run_qwen_call(rid, current_translator, *, streaming: bool, call):
        nonlocal active_request_id, active_cancel, active_translator
        cancel_event = Event()
        last_emitted_text: dict[int | None, str] = {}
        last_emitted_at: dict[int | None, float] = {}
        vision_source_sent = False

        def emit_partial(text: str, *, index: int | None = None) -> None:
            if not streaming or cancel_event.is_set() or not isinstance(text, str) or not text:
                return
            if last_emitted_text.get(index) == text:
                return
            now = monotonic()
            prev_at = last_emitted_at.get(index)
            if prev_at is not None and now - prev_at < _STREAM_MIN_INTERVAL:
                return
            last_emitted_text[index] = text
            last_emitted_at[index] = now
            send_packet({"partial": text} if index is None else {"partial": text, "index": index})

        def emit_vision_source(source: str) -> None:
            nonlocal vision_source_sent
            if not streaming or vision_source_sent or cancel_event.is_set() or not isinstance(source, str) or not source:
                return
            vision_source_sent = True
            send_packet({"vision_source": source})

        with cancel_lock:
            if type(rid) is int:
                if rid in cancelled_ids:
                    cancelled_ids.remove(rid)
                    cancel_event.set()
                active_request_id = rid
            active_cancel = cancel_event
            active_translator = current_translator
        try:
            if cancel_event.is_set():
                raise QwenCancelledError("Qwen translation cancelled.")
            return call(cancel_event, emit_partial, emit_vision_source)
        finally:
            with cancel_lock:
                if type(rid) is int and rid in cancelled_ids:
                    cancelled_ids.remove(rid)
                if active_cancel is cancel_event:
                    active_request_id = None
                    active_cancel = None
                    active_translator = None

    reader_thread = Thread(target=read_stdin, name="MangaLens worker stdin", daemon=True)
    reader_thread.start()

    try:
        while True:
            kind, payload = request_queue.get()
            if kind == "eof":
                return
            if kind == "error":
                raise payload
            request, binary = payload
            request_id = request.get("request_id")
            report_progress = request.get("report_progress") is True

            def report_phase(phase, *, enabled=report_progress):
                if enabled:
                    send_packet({"phase": phase})

            try:
                operation = request.get("op")
                token_count = None
                tokens_per_second = None
                latency_ms = None
                if operation == "prepare":
                    flow = request.get("flow", FLOW_PIVOT)
                    if binary or flow not in (FLOW_PIVOT, FLOW_DIRECT, FLOW_NLLB_VINAI):
                        raise ValueError("Invalid live model preparation request")
                    if flow == FLOW_DIRECT:
                        if translator is None:
                            translator = _load_translation(request, resources)
                            translator.report_phase = report_phase
                            report_phase("loading_qwen")
                            # Load Qwen in parallel with OCR initialization.
                            translator.launch()
                        else:
                            translator.report_phase = report_phase
                        if request.get("qwen_vision"):
                            det_size = request.get("det", VISION_DET_SIZE)
                            if det_size not in OCR_SIZES:
                                det_size = VISION_DET_SIZE
                            need_det = det_size not in detectors
                            rec_size = (
                                _resolve_recognizer_size(request.get("rec", VISION_SCRIPT_REC_SIZE))
                                if request.get("preload_rec") is True
                                else None
                            )
                            need_rec = rec_size is not None and rec_size not in recognizers
                            if need_det or need_rec:
                                report_phase("loading_ocr")
                            if need_det:
                                detectors[det_size] = _load_text_detector(det_size)
                            if need_rec:
                                recognizers[rec_size] = _load_text_recognizer(rec_size)
                        elif ocr is None:
                            report_phase("loading_ocr")
                            ocr = _load_ocr(OCRSettings(request.get("det", "small"), request.get("rec", "small")))
                    else:
                        ocr_settings = OCRSettings(request.get("det", "small"), request.get("rec", "small"))
                        need_ocr = ocr is None
                        need_translator = translator is None or getattr(translator, "preload", None) is not None

                        def prepare_translator():
                            loaded = _load_translation(request, resources) if translator is None else translator
                            preload = getattr(loaded, "preload", None)
                            if preload is not None:
                                preload()
                            return loaded

                        if need_ocr and need_translator:
                            report_phase("loading_ocr")
                            with ThreadPoolExecutor(max_workers=2) as pool:
                                ocr_future = pool.submit(_load_ocr, ocr_settings)
                                translator_future = pool.submit(prepare_translator)
                                ocr = ocr_future.result()
                                if not translator_future.done():
                                    report_phase("loading_translator")
                                translator = translator_future.result()
                        elif need_ocr:
                            report_phase("loading_ocr")
                            ocr = _load_ocr(ocr_settings)
                        elif need_translator:
                            report_phase("loading_translator")
                            translator = prepare_translator()
                    result = None
                elif operation == "ocr":
                    frame = _decode_frame(request, binary)
                    if ocr is None:
                        report_phase("loading_ocr")
                        ocr = _load_ocr(OCRSettings(request.get("det", "small"), request.get("rec", "small")))
                    report_phase("recognizing")
                    with ocr_lock:
                        result = _recognize(ocr, frame)
                elif operation == "detect_text":
                    frame = _decode_frame(request, binary)
                    size = request.get("det", VISION_DET_SIZE)
                    if size not in OCR_SIZES:
                        raise ValueError("Unsupported text detection size")
                    if size not in detectors:
                        report_phase("loading_ocr")
                        detectors[size] = _load_text_detector(size)
                    report_phase("recognizing")
                    result = _locate_text(detectors[size], frame)
                elif operation == "recognize_boxes":
                    import numpy as np

                    frame = _decode_frame(request, binary)
                    height, width = frame.shape[:2]
                    boxes = request.get("boxes")
                    if not isinstance(boxes, list):
                        raise ValueError("Box recognition expects a list of boxes")
                    parsed_boxes = _validate_recognition_boxes(boxes, width, height)
                    rec_size = _resolve_recognizer_size(request.get("rec", "small"))
                    if rec_size is None:
                        result = None
                    elif not parsed_boxes:
                        result = []
                    else:
                        if rec_size not in recognizers:
                            report_phase("loading_ocr")
                            recognizers[rec_size] = _load_text_recognizer(rec_size)
                        report_phase("recognizing")
                        crops = []
                        for x1, y1, x2, y2 in parsed_boxes:
                            crop = frame[y1:y2, x1:x2]
                            if (y2 - y1) >= 1.5 * (x2 - x1):
                                crop = np.rot90(crop)
                            crops.append(crop)
                        result = recognizers[rec_size].recognize_crops(crops)
                elif operation == "translate_image":
                    if request.get("flow") != FLOW_DIRECT or request.get("qwen_vision") is not True:
                        raise ValueError("Live image translation requires Qwen Vision")
                    frame = _decode_frame(request, binary)
                    context = _translation_context(request.get("context"))
                    if translator is None:
                        translator = _load_translation(request, resources)
                    set_temp = getattr(translator, "set_temperature", None)
                    if callable(set_temp):
                        set_temp(normalize_qwen_temperature(
                            request.get("qwen_temperature", QWEN_TEMPERATURE_DEFAULT),
                        ))
                    translator.report_phase = report_phase
                    streaming = request.get("stream") is True
                    t_start = perf_counter()
                    result = run_qwen_call(
                        request_id,
                        translator,
                        streaming=streaming,
                        call=lambda cancel_event, emit_partial, emit_vision_source: translator.translate_image(
                            frame,
                            **context,
                            **_supported_kwargs(
                                translator.translate_image,
                                **({"on_delta": emit_partial, "on_source": emit_vision_source} if streaming else {}),
                                cancel_event=cancel_event,
                            ),
                        ),
                    )
                    elapsed_ms = round((perf_counter() - t_start) * 1000.0, 1)
                    if not _is_image_translation(result):
                        raise ValueError("The image translator must return the source and translation")
                    token_count = getattr(translator, "last_token_count", None)
                    timings = getattr(translator, "last_timings", None) or {}
                    tps = timings.get("predicted_per_second")
                    if isinstance(tps, (int, float)) and tps > 0:
                        tokens_per_second = round(float(tps), 1)
                    pred_ms = timings.get("predicted_ms")
                    prompt_ms = timings.get("prompt_ms")
                    if isinstance(pred_ms, (int, float)):
                        latency_ms = round(float(pred_ms) + (float(prompt_ms) if isinstance(prompt_ms, (int, float)) else 0.0), 1)
                    else:
                        latency_ms = elapsed_ms
                elif operation == "translate":
                    texts = request.get("texts")
                    if binary or not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
                        raise ValueError("Live translation expects a list of strings")
                    if request.get("qwen_vision"):
                        raise ValueError("Qwen Vision expects an image")
                    direct = request.get("flow") == FLOW_DIRECT
                    if translator is None:
                        if not direct:
                            report_phase("loading_translator")
                        translator = _load_translation(request, resources)
                    if direct:
                        set_temp = getattr(translator, "set_temperature", None)
                        if callable(set_temp):
                            set_temp(normalize_qwen_temperature(
                                request.get("qwen_temperature", QWEN_TEMPERATURE_DEFAULT),
                            ))
                        translator.report_phase = report_phase
                    if not direct:
                        report_phase("translating")
                    context = request.get("context")
                    t_start = perf_counter()
                    if context is not None and direct:
                        if not texts:
                            raise ValueError("Contextual translation expects at least one input")
                        ctx_kwargs = _translation_context(context, allow_glossary=True)
                        streaming = request.get("stream") is True
                        if len(texts) == 1:
                            result = [run_qwen_call(
                                request_id,
                                translator,
                                streaming=streaming,
                                call=lambda cancel_event, emit_partial, _emit_source: translator.translate_contextual(
                                    texts[0],
                                    **ctx_kwargs,
                                    **_supported_kwargs(
                                        translator.translate_contextual,
                                        **({"on_delta": emit_partial} if streaming else {}),
                                        cancel_event=cancel_event,
                                    ),
                                ),
                            )]
                        elif callable(getattr(translator, "translate_batch_contextual", None)):
                            result = run_qwen_call(
                                request_id,
                                translator,
                                streaming=streaming,
                                call=lambda cancel_event, emit_partial, _emit_source: translator.translate_batch_contextual(
                                    texts,
                                    **ctx_kwargs,
                                    **_supported_kwargs(
                                        translator.translate_batch_contextual,
                                        **({"on_delta": lambda idx, partial: emit_partial(partial, index=idx)}
                                           if streaming else {}),
                                        cancel_event=cancel_event,
                                    ),
                                ),
                            )
                        else:
                            raise ValueError("Contextual translation expects one input")
                    elif direct:
                        streaming = request.get("stream") is True
                        result = run_qwen_call(
                            request_id,
                            translator,
                            streaming=streaming,
                            call=lambda cancel_event, emit_partial, _emit_source: translator(
                                texts,
                                **_supported_kwargs(
                                    translator,
                                    **({"on_delta": lambda idx, partial: emit_partial(partial, index=idx)}
                                       if streaming else {}),
                                    cancel_event=cancel_event,
                                ),
                            ),
                        )
                    else:
                        result = translator(texts)
                    elapsed_ms = round((perf_counter() - t_start) * 1000.0, 1)
                    if not _is_translation_batch(result, len(texts)):
                        raise ValueError("The live translator must return one string per input")
                    token_count = getattr(translator, "last_token_count", None)
                    timings = getattr(translator, "last_timings", None) or {}
                    tps = timings.get("predicted_per_second")
                    if isinstance(tps, (int, float)) and tps > 0:
                        tokens_per_second = round(float(tps), 1)
                    pred_ms = timings.get("predicted_ms")
                    prompt_ms = timings.get("prompt_ms")
                    if isinstance(pred_ms, (int, float)):
                        latency_ms = round(float(pred_ms) + (float(prompt_ms) if isinstance(prompt_ms, (int, float)) else 0.0), 1)
                    else:
                        latency_ms = elapsed_ms
                else:
                    raise ValueError("Unknown live inference request")
                reply = {"ok": True, "result": result}
                if operation == "translate" and request.get("flow") == FLOW_DIRECT:
                    reply["qwen_engine"] = getattr(translator, "engine_name", "http")
                if token_count is not None:
                    reply["token_count"] = token_count
                if tokens_per_second is not None:
                    reply["tokens_per_second"] = tokens_per_second
                if latency_ms is not None:
                    reply["latency_ms"] = latency_ms
                send_packet(reply)
            except BrokenPipeError:
                return
            except _cancelled_error_types():
                try:
                    send_packet({"ok": False, "cancelled": True})
                except BrokenPipeError:
                    return
                continue
            except QwenOutputError as error:
                detail = f"{type(error).__name__}: {error}"[:2000]
                try:
                    send_packet({"ok": False, "error": detail, "recoverable": True})
                except BrokenPipeError:
                    return
                continue
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"[:2000]
                try:
                    send_packet({"ok": False, "error": detail})
                except BrokenPipeError:
                    return
                return
            finally:
                if type(request_id) is int:
                    with cancel_lock:
                        if request_id in cancelled_ids:
                            cancelled_ids.remove(request_id)
    finally:
        stop_reader.set()
        cancel_pipe = getattr(pipe_input, "cancel", None)
        if callable(cancel_pipe):
            cancel_pipe()
        reader_thread.join(timeout=0.2)
        preview_pool.shutdown(wait=True, cancel_futures=True)


def main():
    # Libraries may log with print() or through native code. Reserve a duplicate
    # of the stdout pipe for the protocol and route descriptor 1 to stderr.
    output_fd = os.dup(sys.stdout.fileno())
    with os.fdopen(output_fd, "wb") as output_stream:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        serve(sys.stdin.buffer, output_stream)


if __name__ == "__main__":
    main()
