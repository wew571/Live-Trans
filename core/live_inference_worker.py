"""Process entry point for the live OCR and translation models."""

from __future__ import annotations

from contextlib import ExitStack
from math import ceil, floor
import os
from pathlib import Path
import sys

from live_models import _is_image_translation, _is_translation_batch, read_packet, write_packet
from live_translator import load_translator
from core.ocr_settings import (
    DEFAULT_JA_MODEL, FLOW_DIRECT, FLOW_NLLB_VINAI, FLOW_PIVOT, HISTORY_TURNS_MAX, QWEN_4B,
    QWEN_CONTEXT_DEFAULT, OCRSettings, ocr_model_key,
)
from core.qwen_assets import DEFAULT_QWEN_QUANT
from core.setup_environment import use_onnx_ocr
from core.setup_models import resolve_model

_ROOT = Path(__file__).resolve().parents[1]


def _onnx_ocr_path(role, size):
    directory = Path(resolve_model(_ROOT, ocr_model_key(role, size)))
    if not all((directory / name).is_file() for name in ("inference.onnx", "inference.yml")):
        raise RuntimeError(f"Install the PP-OCRv6 {size} {role} ONNX model from Setup.")
    return directory


def _load_ocr(settings: OCRSettings = OCRSettings()):
    if use_onnx_ocr(_ROOT):
        from core.live_ocr_onnx import OnnxOCR

        return OnnxOCR(_onnx_ocr_path("det", settings.det), _onnx_ocr_path("rec", settings.rec))

    try:
        import cv2
        import torch
        from paddleocr import PaddleOCR
    except ImportError as error:
        raise RuntimeError(f"Install the live PaddleOCR 3.7 and Transformers 5.23 runtime: {error}") from error

    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    detection = f"PP-OCRv6_{settings.det}_det"
    recognition = f"PP-OCRv6_{settings.rec}_rec"
    use_cuda = torch.cuda.is_available()
    ocr = PaddleOCR(
        device="gpu:0" if use_cuda else "cpu",
        text_detection_model_name=detection,
        text_detection_model_dir=resolve_model(_ROOT, ocr_model_key("det", settings.det)),
        text_recognition_model_name=recognition,
        text_recognition_model_dir=resolve_model(_ROOT, ocr_model_key("rec", settings.rec)),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_recognition_batch_size=8,
        cpu_threads=4,
        enable_mkldnn=False,
        engine="transformers",
        engine_config={"dtype": "float16" if use_cuda else "float32"},
    )
    if use_cuda:
        processor = ocr.paddlex_pipeline._pipeline.text_det_model.image_processor
        postprocess = processor.post_process_object_detection

        def postprocess_fp32(predictions, *args, **kwargs):
            # The OpenCV contour scoring routine requires a float32 probability map.
            predictions.last_hidden_state = predictions.last_hidden_state.float()
            return postprocess(predictions, *args, **kwargs)

        processor.post_process_object_detection = postprocess_fp32

    return ocr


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


def _load_text_detector():
    if use_onnx_ocr(_ROOT):
        from core.live_ocr_onnx import OnnxTextDetector

        return OnnxTextDetector(_onnx_ocr_path("det", "medium"))

    import cv2
    import torch
    from paddleocr import TextDetection

    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    return TextDetection(
        model_name="PP-OCRv6_medium_det",
        model_dir=resolve_model(_ROOT, ocr_model_key("det", "medium")),
        engine="transformers", device="cpu", engine_config={"dtype": "float32"},
    )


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


def _translation_context(context):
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
    return {"role": role, "rules": rules, "speaker": speaker, "history": history}


def _serve(input_stream, output_stream, resources):
    ocr = None
    detector = None
    translator = None

    def report_phase(phase):
        if request.get("report_progress") is True:
            write_packet(output_stream, {"phase": phase})

    while (packet := read_packet(input_stream)) is not None:
        request, binary = packet
        try:
            operation = request.get("op")
            token_count = None
            if operation == "ocr":
                frame = _decode_frame(request, binary)
                if ocr is None:
                    report_phase("loading_ocr")
                    ocr = _load_ocr(OCRSettings(request.get("det", "small"), request.get("rec", "small")))
                report_phase("recognizing")
                result = _recognize(ocr, frame)
            elif operation == "detect_text":
                frame = _decode_frame(request, binary)
                if detector is None:
                    report_phase("loading_ocr")
                    detector = _load_text_detector()
                report_phase("recognizing")
                result = _locate_text(detector, frame)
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
                    result = [translator.translate_contextual(texts[0], **_translation_context(context))]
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
            write_packet(output_stream, reply)
        except BrokenPipeError:
            return
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"[:2000]
            write_packet(output_stream, {"ok": False, "error": detail})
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
