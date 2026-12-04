"""Process entry point for the live OCR and translation models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from math import ceil, floor
import os
from pathlib import Path
import sys
from threading import Lock

from live_models import _is_image_translation, _is_translation_batch, read_packet, write_packet
from live_translator import load_translator
from core.live_qwen import QwenOutputError
from core.ocr_settings import (
    DEFAULT_JA_MODEL, FLOW_DIRECT, FLOW_NLLB_VINAI, FLOW_PIVOT, HISTORY_TURNS_MAX, OCR_SIZES, QWEN_4B,
    QWEN_CONTEXT_DEFAULT, OCRSettings, ocr_model_key,
)
from core.qwen_assets import DEFAULT_QWEN_QUANT
from core.setup_models import resolve_model

_ROOT = Path(__file__).resolve().parents[1]


def _onnx_ocr_path(role, size):
    directory = Path(resolve_model(_ROOT, ocr_model_key(role, size)))
    if not all((directory / name).is_file() for name in ("inference.onnx", "inference.yml")):
        raise RuntimeError(f"Install the PP-OCRv6 {size} {role} ONNX model from Setup.")
    return directory


def _load_ocr(settings: OCRSettings = OCRSettings()):
    from core.live_ocr_onnx import OnnxOCR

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
    from core.live_ocr_onnx import OnnxTextDetector

    return OnnxTextDetector(_onnx_ocr_path("det", size))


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


def _recognize(ocr, frame):
    height, width = frame.shape[:2]
    rows = []
    results = ocr.predict(frame, text_det_limit_side_len=960, text_det_limit_type="max")
    for result in results:
        for polygon, value in zip(result["rec_polys"], result["rec_texts"], strict=True):
            text = value.strip()
            if not text:
                continue
            x, y = zip(*polygon)
            left = max(0, floor(min(x)))
            top = max(0, floor(min(y)))
            right = min(width, ceil(max(x)))
            bottom = min(height, ceil(max(y)))
            if left < right and top < bottom:
                rows.append(((left, top, right, bottom), text))
    return rows


def _load_translation(request, resources):
    settings = OCRSettings(
        ja_model=request.get("ja_model", DEFAULT_JA_MODEL),
        flow=request.get("flow", FLOW_PIVOT),
        qwen_context=request.get("qwen_context", QWEN_CONTEXT_DEFAULT),
        qwen_model=request.get("qwen_model", QWEN_4B),
        qwen_quant=request.get("qwen_quant", DEFAULT_QWEN_QUANT),
        qwen_thinking=request.get("qwen_thinking", False),
        qwen_vision=request.get("qwen_vision", False),
    )
    if settings.flow == FLOW_NLLB_VINAI:
        return load_translator(direct_japanese=True)
    if settings.flow != FLOW_DIRECT:
        return load_translator(settings.ja_model)

    from core.live_qwen import QwenTranslator
    from core.setup_models import qwen_mmproj_path, qwen_model_path, qwen_server_path

    model_path = qwen_model_path(_ROOT, settings.qwen_model, settings.qwen_quant)
    options = {"rules": request.get("qwen_rules", ""), "thinking": settings.qwen_thinking}
    if settings.qwen_vision:
        options["mmproj_path"] = qwen_mmproj_path(_ROOT, settings.qwen_model)
    translator = QwenTranslator(model_path, qwen_server_path(_ROOT), settings.qwen_context, **options)
    resources.callback(translator.close)
    return translator


def serve(input_stream, output_stream):
    with ExitStack() as resources:
        _serve(input_stream, output_stream, resources)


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
    translator = None
    output_lock = Lock()

    def send_packet(metadata):
        with output_lock:
            write_packet(output_stream, metadata)

    while (packet := read_packet(input_stream)) is not None:
        request, binary = packet
        report_progress = request.get("report_progress") is True

        def report_phase(phase, *, enabled=report_progress):
            if enabled:
                send_packet({"phase": phase})

        try:
            operation = request.get("op")
            token_count = None
            if operation == "prepare":
                flow = request.get("flow", FLOW_PIVOT)
                if binary or flow not in (FLOW_PIVOT, FLOW_DIRECT, FLOW_NLLB_VINAI):
                    raise ValueError("Invalid live model preparation request")
                if flow == FLOW_DIRECT:
                    if translator is None:
                        translator = _load_translation(request, resources)
                        translator.report_phase = report_phase
                        report_phase("loading_qwen")
                        # llama-server loads its weights while this worker initializes OCR.
                        translator.launch()
                    else:
                        translator.report_phase = report_phase
                    if request.get("qwen_vision"):
                        if "medium" not in detectors:
                            report_phase("loading_ocr")
                            detectors["medium"] = _load_text_detector("medium")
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
                result = _recognize(ocr, frame)
            elif operation == "detect_text":
                frame = _decode_frame(request, binary)
                size = request.get("det", "medium")
                if size not in OCR_SIZES:
                    raise ValueError("Unsupported text detection size")
                if size not in detectors:
                    report_phase("loading_ocr")
                    detectors[size] = _load_text_detector(size)
                report_phase("recognizing")
                result = _locate_text(detectors[size], frame)
            elif operation == "translate_image":
                if request.get("flow") != FLOW_DIRECT or request.get("qwen_vision") is not True:
                    raise ValueError("Live image translation requires Qwen Vision")
                frame = _decode_frame(request, binary)
                context = _translation_context(request.get("context"))
                if translator is None:
                    translator = _load_translation(request, resources)
                translator.report_phase = report_phase
                result = translator.translate_image(frame, **context)
                if not _is_image_translation(result):
                    raise ValueError("The image translator must return the source and translation")
                token_count = getattr(translator, "last_token_count", None)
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
                    translator.report_phase = report_phase
                if not direct:
                    report_phase("translating")
                context = request.get("context")
                if context is not None and request.get("flow") == FLOW_DIRECT:
                    if len(texts) != 1:
                        raise ValueError("Contextual translation expects one input")
                    result = [translator.translate_contextual(
                        texts[0], **_translation_context(context, allow_glossary=True),
                    )]
                else:
                    result = translator(texts)
                if not _is_translation_batch(result, len(texts)):
                    raise ValueError("The live translator must return one string per input")
                token_count = getattr(translator, "last_token_count", None)
            else:
                raise ValueError("Unknown live inference request")
            reply = {"ok": True, "result": result}
            if token_count is not None:
                reply["token_count"] = token_count
            send_packet(reply)
        except BrokenPipeError:
            return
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
