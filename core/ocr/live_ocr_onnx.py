"""PP-OCRv6 inference with ONNX Runtime and OpenCV."""

import ctypes
import logging
from math import ceil, floor
import os
from pathlib import Path
import struct

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
import yaml

_LOG = logging.getLogger(__name__)


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DET_LUT = ((np.arange(256, dtype=np.float32)[:, None] / np.float32(255)) - _MEAN) / _STD
_REC_LUT = np.arange(256, dtype=np.float32) / np.float32(127.5) - np.float32(1.0)
# PP-OCRv6_{small,medium}_rec use RecResizeImg [3, 48, 320]; widths below 320 drop/corrupt
# single Kanji and full-width Japanese punctuation on the real small and medium checkpoints.
_REC_MIN_WIDTH = 320
_DML_WIDTH_BUCKETS = (320, 480, 640, 960, 1280, 1920, 3200)
_PREFERRED_HARDWARE_EPS = ("OpenVINOExecutionProvider", "DmlExecutionProvider")
_RELATION_PROCESSOR_CORE = 0
_ERROR_INSUFFICIENT_BUFFER = 122


def _performance_core_count() -> int | None:
    """Return the host P-core count (or physical core count on uniform CPUs) on Windows."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_info = kernel32.GetLogicalProcessorInformationEx
        if isinstance(get_info, ctypes._CFuncPtr):
            get_info.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
            get_info.restype = ctypes.c_int
        length = ctypes.c_uint32(0)
        if get_info(_RELATION_PROCESSOR_CORE, None, ctypes.byref(length)):
            return None
        if ctypes.get_last_error() != _ERROR_INSUFFICIENT_BUFFER or length.value < 10:
            return None
        buffer = (ctypes.c_ubyte * length.value)()
        if not get_info(_RELATION_PROCESSOR_CORE, buffer, ctypes.byref(length)):
            return None
        raw = bytes(buffer)[: length.value]
    except (AttributeError, OSError, ValueError):
        return None
    efficiency_classes: list[int] = []
    offset = 0
    while offset < len(raw):
        if offset + 8 > len(raw):
            return None
        relationship, size = struct.unpack_from("<II", raw, offset)
        if size < 8 or offset + size > len(raw):
            return None
        if relationship == _RELATION_PROCESSOR_CORE:
            if size < 10:
                return None
            efficiency_classes.append(raw[offset + 9])
        offset += size
    if not efficiency_classes:
        return None
    max_eff = max(efficiency_classes)
    return sum(1 for eff in efficiency_classes if eff == max_eff)


def _cpu_threads() -> int:
    """Choose intra-op CPU threads using host P-core count when available."""
    p_cores = _performance_core_count()
    if isinstance(p_cores, int) and not isinstance(p_cores, bool) and p_cores > 0:
        return max(2, min(6, p_cores))
    return max(2, min(4, (os.cpu_count() or 4) // 2))


def _auto_allow_dml(directory: Path, config: dict | None = None) -> bool:
    """Enable DirectML by default only on heavy (Medium) models where GPU beats CPU."""
    global_cfg = config.get("Global") if isinstance(config, dict) else None
    model_name = str(global_cfg.get("model_name") or "").casefold() if isinstance(global_cfg, dict) else ""
    path_hint = f"{directory.parent.name}/{directory.name}".casefold()
    if "medium" in model_name or "_medium_" in path_hint or path_hint.endswith("/medium"):
        return True
    if any(tag in model_name for tag in ("_tiny", "_small")) or any(
        tag in path_hint for tag in ("_tiny_", "_small_", "/tiny", "/small")
    ):
        return False
    return True


def _select_ocr_providers(role: str | None = None, *, allow_dml: bool = True) -> list[str]:
    """Choose the fastest available ONNX Runtime Execution Provider with CPU fallback."""
    role_env = f"MANGALENS_OCR_{role.upper()}_EP" if role in ("det", "rec") else ""
    forced = (os.getenv(role_env, "").strip() if role_env else "") or os.getenv("MANGALENS_OCR_EP", "").strip()
    forced = forced.casefold()
    if forced == "cpu":
        return ["CPUExecutionProvider"]
    get_available = getattr(ort, "get_available_providers", None)
    available = tuple(get_available()) if callable(get_available) else ()
    if forced in ("dml", "directml") and "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    if forced == "openvino" and "OpenVINOExecutionProvider" in available:
        return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
    for ep in _PREFERRED_HARDWARE_EPS:
        if ep == "DmlExecutionProvider" and not allow_dml:
            continue
        if ep in available:
            return [ep, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _is_dml_session(session) -> bool:
    get_providers = getattr(session, "get_providers", None)
    if not callable(get_providers):
        return False
    try:
        providers = get_providers()
    except Exception:
        return False
    return bool(providers) and providers[0] == "DmlExecutionProvider"


def _snap_dml_width(width: int) -> int:
    for bucket in _DML_WIDTH_BUCKETS:
        if width <= bucket:
            return bucket
    return _DML_WIDTH_BUCKETS[-1]


def _make_session_options(*, directml: bool = False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = _cpu_threads()
    options.inter_op_num_threads = 1
    add_entry = getattr(options, "add_session_config_entry", None)
    if callable(add_entry):
        add_entry("session.intra_op.allow_spinning", "0")
    if directml:
        options.enable_mem_pattern = False
        exec_mode = getattr(ort, "ExecutionMode", None)
        if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
            options.execution_mode = exec_mode.ORT_SEQUENTIAL
    return options


def _session(directory, providers=None, *, role: str | None = None, allow_dml: bool = True):
    chosen = list(providers) if providers is not None else _select_ocr_providers(role, allow_dml=allow_dml)
    is_dml = bool(chosen) and chosen[0] == "DmlExecutionProvider"
    model_file = str(directory / "inference.onnx")
    if chosen and chosen[0] != "CPUExecutionProvider":
        try:
            return ort.InferenceSession(
                model_file,
                sess_options=_make_session_options(directml=is_dml),
                providers=chosen,
            )
        except Exception as error:
            _LOG.warning(
                "ONNX Runtime provider %s failed for %s (%s); falling back to CPUExecutionProvider.",
                chosen[0], directory.name, error,
            )
    return ort.InferenceSession(
        model_file,
        sess_options=_make_session_options(directml=False),
        providers=["CPUExecutionProvider"],
    )


_DEFAULT_SESSION = _session


def _model_config(directory):
    return yaml.safe_load((directory / "inference.yml").read_text(encoding="utf-8"))


def _quad(rectangle):
    # Stable order matters for axis-aligned rectangles and tied coordinates.
    tl, bl, tr, br = sorted(cv2.boxPoints(rectangle), key=lambda p: p[0])
    if tl[1] > bl[1]:
        tl, bl = bl, tl
    if tr[1] > br[1]:
        tr, br = br, tr
    return np.array((tl, tr, br, bl), dtype=np.float32)


def _confidence(scores, points):
    h, w = scores.shape
    x, y = points.T
    left, top = min(w - 1, max(0, floor(min(x)))), min(h - 1, max(0, floor(min(y))))
    right, bottom = max(0, min(w - 1, ceil(max(x)))), max(0, min(h - 1, ceil(max(y))))
    mask = np.zeros((bottom - top + 1, right - left + 1), dtype=np.uint8)
    cv2.fillConvexPoly(mask, (points - (left, top)).astype(np.int32), 1)
    return cv2.mean(scores[top:bottom + 1, left:right + 1], mask=mask)[0]


def _text_polygons(scores, width, height, *, threshold, box_threshold, expansion, max_candidates):
    contours, _ = cv2.findContours((scores > threshold).view(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scale = np.array([width / scores.shape[1], height / scores.shape[0]])
    results = []
    for contour in contours[:max_candidates]:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < 3:
            continue
        points = _quad(rect)
        confidence = _confidence(scores, points)
        if not (np.isfinite(confidence) and confidence >= box_threshold):
            continue
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(points.astype(np.int32).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        distance = cv2.contourArea(points) * expansion / cv2.arcLength(points, True)
        paths = offset.Execute(distance)
        if not paths:
            continue
        expanded = cv2.minAreaRect(np.asarray(paths[0], dtype=np.float32))
        if min(expanded[1]) >= 5:
            polygon = np.rint(_quad(expanded) * scale).clip(0, (width, height)).astype(np.float32)
            results.append((polygon, confidence))
    return results


class OnnxTextDetector:
    def __init__(self, directory: Path):
        cv2.setNumThreads(_cpu_threads())
        config = _model_config(directory)
        params = config["PostProcess"]
        self.options = dict(threshold=params["thresh"], box_threshold=params["box_thresh"],
                            expansion=params["unclip_ratio"], max_candidates=params["max_candidates"])
        if _session is _DEFAULT_SESSION:
            self.session = _session(directory, role="det", allow_dml=_auto_allow_dml(directory, config))
        else:
            self.session = _session(directory)
        self.input = self.session.get_inputs()[0].name
        if _is_dml_session(self.session) and callable(getattr(self.session, "run", None)):
            try:
                self.session.run(None, {self.input: np.zeros((1, 3, 256, 320), dtype=np.float32)})
            except Exception:
                pass

    def predict(self, image, *, limit_side_len=960, limit_type="max"):
        if limit_type != "max":
            raise ValueError("PP-OCRv6 ONNX expects the maximum resize limit")
        height, width = image.shape[:2]
        scale = min(1.0, limit_side_len / max(width, height))
        shape = tuple(max(32, round(int(side * scale) / 32) * 32) for side in (width, height))
        resized = cv2.resize(image, shape)
        normalized = cv2.LUT(resized, _DET_LUT[:, None, :])
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1))[None]
        scores = self.session.run(None, {self.input: tensor})[0][0, 0]
        results = _text_polygons(scores, width, height, **self.options)
        yield {"dt_polys": [box for box, _ in results], "dt_scores": [score for _, score in results]}


def _axis_aligned_slice(image, box):
    """Return a direct BGR slice when a horizontal quad deviates by <= 1.5 px."""
    img_h, img_w = image.shape[:2]
    if (
        abs(float(box[1, 1] - box[0, 1])) > 1.5
        or abs(float(box[2, 1] - box[3, 1])) > 1.5
        or abs(float(box[3, 0] - box[0, 0])) > 1.5
        or abs(float(box[2, 0] - box[1, 0])) > 1.5
        or box[1, 0] <= box[0, 0]
        or box[2, 0] <= box[3, 0]
        or box[3, 1] <= box[0, 1]
        or box[2, 1] <= box[1, 1]
        or box[:, 0].min() < -0.5
        or box[:, 1].min() < -0.5
        or box[:, 0].max() > img_w + 0.5
        or box[:, 1].max() > img_h + 0.5
    ):
        return None
    x1 = max(0, int(round(float(min(box[0, 0], box[3, 0])))))
    x2 = min(img_w, int(round(float(max(box[1, 0], box[2, 0])))))
    y1 = max(0, int(round(float(min(box[0, 1], box[1, 1])))))
    y2 = min(img_h, int(round(float(max(box[2, 1], box[3, 1])))))
    if x2 <= x1 or y2 <= y1 or (y2 - y1) >= 1.5 * (x2 - x1):
        return None
    return image[y1:y2, x1:x2]


def _crop(image, box):
    box = np.asarray(box, dtype=np.float32)
    direct = _axis_aligned_slice(image, box)
    if direct is not None:
        return direct
    width = max(np.linalg.norm(box[1] - box[0]), np.linalg.norm(box[2] - box[3]))
    height = max(np.linalg.norm(box[3] - box[0]), np.linalg.norm(box[2] - box[1]))
    width, height = max(int(width), 1), max(int(height), 1)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(box, target)
    result = cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return np.rot90(result) if height >= 1.5 * width else result


def _decode_ctc_with_score(
    scores: np.ndarray, symbols, indices: np.ndarray | None = None,
) -> tuple[str, float]:
    if indices is None:
        indices = scores.argmax(axis=-1)
    n = len(indices)
    if n == 0:
        return "", 0.0
    distinct = np.empty(n, dtype=bool)
    distinct[0] = indices[0] != 0
    if n > 1:
        np.not_equal(indices[1:], indices[:-1], out=distinct[1:])
        distinct[1:] &= indices[1:] != 0
    time_steps = np.flatnonzero(distinct)
    if len(time_steps) == 0:
        return "", 0.0
    selected_indices = indices[time_steps]
    text = "".join(symbols[index] for index in selected_indices.tolist())
    peaks = scores[time_steps, selected_indices]
    max_val = float(peaks.max())
    if np.isnan(max_val) or np.isposinf(max_val):
        return text, 0.0
    min_val = float(peaks.min())
    for t in time_steps.tolist():
        rmin = float(scores[t].min())
        if np.isnan(rmin):
            return text, 0.0
        if rmin < min_val:
            min_val = rmin
    if np.isposinf(min_val):
        return text, 0.0
    if max_val > 1.001 or min_val < -0.001:
        selected_rows = scores[time_steps]
        if np.isnan(selected_rows).any() or np.isposinf(selected_rows).any():
            return text, 0.0
        shifted = selected_rows - selected_rows.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=-1, keepdims=True)
        score = float(probs[np.arange(len(probs)), selected_indices].mean())
    else:
        score = float(peaks.mean())
    if not np.isfinite(score):
        return text, 0.0
    return text, score


def _decode_ctc(scores, symbols) -> str:
    return _decode_ctc_with_score(scores, symbols)[0]


def _bucket_crop_indices(widths: list[int], max_batch: int = 8, max_ratio: float = 1.6) -> list[list[int]]:
    """Group crop indices by ascending width so wide outliers do not pad short crops."""
    if not widths:
        return []
    buckets: list[list[int]] = []
    current: list[int] = []
    min_width = 0
    for index in sorted(range(len(widths)), key=widths.__getitem__):
        width = widths[index]
        if not current or (len(current) < max_batch and width <= min_width * max_ratio):
            if not current:
                min_width = width
            current.append(index)
        else:
            buckets.append(current)
            current = [index]
            min_width = width
    if current:
        buckets.append(current)
    return buckets


def _run_recognizer_batch_with_scores(
    recognizer, input_name: str, symbols, images, widths=None, *, fixed_buckets: bool = False,
) -> list[tuple[str, float]]:
    if not images:
        return []
    if widths is None:
        widths = [min(3200, ceil(48 * image.shape[1] / image.shape[0])) for image in images]
    pad_width = max(_REC_MIN_WIDTH, ceil(max(widths) / 16) * 16)
    if fixed_buckets:
        pad_width = _snap_dml_width(pad_width)
    batch = np.zeros((len(images), 3, 48, pad_width), dtype=np.float32)
    for index, (image, width) in enumerate(zip(images, widths, strict=True)):
        resized = cv2.resize(image, (width, 48))
        batch[index, :, :, :width] = cv2.LUT(resized, _REC_LUT).transpose(2, 0, 1)
    output = recognizer.run(None, {input_name: batch})[0]
    batch_indices = output.argmax(axis=-1)
    return [
        _decode_ctc_with_score(scores, symbols, row_indices)
        for scores, row_indices in zip(output, batch_indices, strict=True)
    ]


def _run_recognizer_batch(recognizer, input_name: str, symbols, images, widths=None) -> list[str]:
    return [text for text, _ in _run_recognizer_batch_with_scores(recognizer, input_name, symbols, images, widths)]


def _recognize_crops_with_scores(
    crops: list[np.ndarray], recognize_batch_with_scores,
) -> tuple[list[str], list[float]]:
    if not crops:
        return [], []
    widths = [min(3200, ceil(48 * crop.shape[1] / crop.shape[0])) for crop in crops]
    effective_widths = [max(_REC_MIN_WIDTH, ceil(w / 16) * 16) for w in widths]
    texts = [""] * len(crops)
    scores = [0.0] * len(crops)
    for bucket in _bucket_crop_indices(effective_widths):
        bucket_crops = [crops[index] for index in bucket]
        bucket_widths = [widths[index] for index in bucket]
        for index, (text, score) in zip(bucket, recognize_batch_with_scores(bucket_crops, bucket_widths), strict=True):
            texts[index] = text
            scores[index] = score
    return texts, scores


def _recognize_crops(crops: list[np.ndarray], recognize_batch) -> list[str]:
    texts, _ = _recognize_crops_with_scores(
        crops,
        lambda batch_crops, batch_widths: [(text, 1.0) for text in recognize_batch(batch_crops, batch_widths)],
    )
    return texts


class OnnxTextRecognizer:
    """Recognize cropped text boxes with PP-OCRv6 ONNX and width bucketing."""

    def __init__(self, recognition: Path):
        config = _model_config(recognition)
        self.symbols = ("", *config["PostProcess"]["character_dict"], " ")
        if _session is _DEFAULT_SESSION:
            self.recognizer = _session(recognition, role="rec", allow_dml=_auto_allow_dml(recognition, config))
        else:
            self.recognizer = _session(recognition)
        self.input = self.recognizer.get_inputs()[0].name
        self._fixed_buckets = _is_dml_session(self.recognizer)
        if self._fixed_buckets and callable(getattr(self.recognizer, "run", None)):
            try:
                self.recognizer.run(None, {self.input: np.zeros((1, 3, 48, _REC_MIN_WIDTH), dtype=np.float32)})
            except Exception:
                pass

    def _recognize_batch_with_scores(self, images, widths=None) -> list[tuple[str, float]]:
        return _run_recognizer_batch_with_scores(
            self.recognizer, self.input, self.symbols, images, widths,
            fixed_buckets=getattr(self, "_fixed_buckets", False),
        )

    def _recognize_batch(self, images, widths=None) -> list[str]:
        return [text for text, _ in self._recognize_batch_with_scores(images, widths)]

    def recognize_crops_with_scores(self, crops: list[np.ndarray]) -> tuple[list[str], list[float]]:
        """Recognize cropped BGR text images and return texts with CTC confidence scores."""
        if "_recognize_batch" in self.__dict__ or type(self)._recognize_batch is not _DEFAULT_REC_RECOGNIZE_BATCH:
            texts = _recognize_crops(crops, self._recognize_batch)
            return texts, [1.0] * len(texts)
        return _recognize_crops_with_scores(crops, self._recognize_batch_with_scores)

    def recognize_crops(self, crops: list[np.ndarray]) -> list[str]:
        """Recognize cropped BGR text images while preserving the input order."""
        return self.recognize_crops_with_scores(crops)[0]


_DEFAULT_REC_RECOGNIZE_BATCH = OnnxTextRecognizer._recognize_batch


class OnnxOCR:
    def __init__(self, detection: Path, recognition: Path):
        self.detector = OnnxTextDetector(detection)
        self._recognizer_model = OnnxTextRecognizer(recognition)
        self.symbols = self._recognizer_model.symbols
        self.recognizer = self._recognizer_model.recognizer
        self.input = self._recognizer_model.input

    def _recognize_batch_with_scores(self, images, widths=None) -> list[tuple[str, float]]:
        recognizer_model = getattr(self, "_recognizer_model", None)
        fixed = getattr(recognizer_model, "_fixed_buckets", False)
        return _run_recognizer_batch_with_scores(
            self.recognizer, self.input, self.symbols, images, widths, fixed_buckets=fixed,
        )

    def _recognize_batch(self, images, widths=None) -> list[str]:
        return [text for text, _ in self._recognize_batch_with_scores(images, widths)]

    def predict(self, image, *, text_det_limit_side_len=960, text_det_limit_type="max"):
        result = next(self.detector.predict(image, limit_side_len=text_det_limit_side_len,
                                            limit_type=text_det_limit_type))
        dt_polys = result["dt_polys"]
        raw_det_scores = result.get("dt_scores")
        if raw_det_scores is None:
            pairs = [(box, None) for box in dt_polys]
        else:
            pairs = [
                (box, None if score is None else float(score))
                for box, score in zip(dt_polys, raw_det_scores, strict=True)
            ]
        pairs.sort(key=lambda pair: (pair[0][0, 1], pair[0][0, 0]))
        boxes = [box for box, _ in pairs]
        det_scores = [score for _, score in pairs]
        crops = [_crop(image, box) for box in boxes]
        recognizer_model = getattr(self, "_recognizer_model", None)
        custom_recognize_batch = (
            "_recognize_batch" in self.__dict__
            or type(self)._recognize_batch is not _DEFAULT_OCR_RECOGNIZE_BATCH
        )
        if (
            not custom_recognize_batch
            and recognizer_model is not None
            and recognizer_model.recognizer is self.recognizer
            and recognizer_model.symbols is self.symbols
            and recognizer_model.input == self.input
        ):
            texts, rec_scores = recognizer_model.recognize_crops_with_scores(crops)
        elif not custom_recognize_batch:
            texts, rec_scores = _recognize_crops_with_scores(crops, self._recognize_batch_with_scores)
        else:
            texts = _recognize_crops(crops, self._recognize_batch)
            rec_scores = [1.0] * len(texts)
        yield {"rec_polys": boxes, "rec_texts": texts, "rec_scores": rec_scores, "det_scores": det_scores}


_DEFAULT_OCR_RECOGNIZE_BATCH = OnnxOCR._recognize_batch
