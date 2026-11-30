"""PP-OCRv6 inference with ONNX Runtime and OpenCV."""

from math import ceil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
import yaml


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _session(directory):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(directory / "inference.onnx"), sess_options=options,
                                providers=["CPUExecutionProvider"])


def _model_config(directory):
    return yaml.safe_load((directory / "inference.yml").read_text(encoding="utf-8"))


def _quad(rectangle):
    points = cv2.boxPoints(rectangle)
    left, right = np.split(points[np.argsort(points[:, 0], kind="stable")], 2)
    tl, bl = sorted(left, key=lambda point: point[1])
    tr, br = sorted(right, key=lambda point: point[1])
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _confidence(scores, points):
    height, width = scores.shape
    left, top = np.floor(points.min(axis=0)).astype(int).clip(0, (width - 1, height - 1))
    right, bottom = np.ceil(points.max(axis=0)).astype(int).clip(0, (width - 1, height - 1))
    mask = np.zeros((bottom - top + 1, right - left + 1), dtype=np.uint8)
    cv2.fillConvexPoly(mask, (points - (left, top)).astype(np.int32), 1)
    return cv2.mean(scores[top:bottom + 1, left:right + 1], mask=mask)[0]


def _text_polygons(scores, width, height, *, threshold, box_threshold, expansion, max_candidates):
    contours, _ = cv2.findContours((scores > threshold).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scale = np.array([width / scores.shape[1], height / scores.shape[0]])
    results = []
    for contour in contours[:max_candidates]:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < 3:
            continue
        points = _quad(rect)
        confidence = _confidence(scores, points)
        if confidence < box_threshold:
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
        cv2.setNumThreads(4)
        params = _model_config(directory)["PostProcess"]
        self.options = dict(threshold=params["thresh"], box_threshold=params["box_thresh"],
                            expansion=params["unclip_ratio"], max_candidates=params["max_candidates"])
        self.session = _session(directory)
        self.input = self.session.get_inputs()[0].name

    def predict(self, image, *, limit_side_len=960, limit_type="max"):
        if limit_type != "max":
            raise ValueError("PP-OCRv6 ONNX expects the maximum resize limit")
        height, width = image.shape[:2]
        scale = min(1.0, limit_side_len / max(width, height))
        shape = tuple(max(32, round(int(side * scale) / 32) * 32) for side in (width, height))
        resized = cv2.resize(image, shape)
        tensor = ((resized.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1)
        scores = self.session.run(None, {self.input: tensor[None]})[0][0, 0]
        results = _text_polygons(scores, width, height, **self.options)
        yield {"dt_polys": [box for box, _ in results], "dt_scores": [score for _, score in results]}


def _crop(image, box):
    width = max(np.linalg.norm(box[1] - box[0]), np.linalg.norm(box[2] - box[3]))
    height = max(np.linalg.norm(box[3] - box[0]), np.linalg.norm(box[2] - box[1]))
    width, height = max(int(width), 1), max(int(height), 1)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(box, target)
    result = cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return np.rot90(result) if height >= 1.5 * width else result


def _decode_ctc(scores, symbols):
    indices = scores.argmax(axis=-1)
    distinct = np.r_[True, indices[1:] != indices[:-1]] & (indices != 0)
    return "".join(symbols[index] for index in indices[distinct])


class OnnxOCR:
    def __init__(self, detection: Path, recognition: Path):
        self.detector = OnnxTextDetector(detection)
        config = _model_config(recognition)
        self.symbols = ("", *config["PostProcess"]["character_dict"], " ")
        self.recognizer = _session(recognition)
        self.input = self.recognizer.get_inputs()[0].name

    def _recognize_batch(self, images):
        widths = [min(3200, ceil(48 * image.shape[1] / image.shape[0])) for image in images]
        batch = np.zeros((len(images), 3, 48, max(320, *widths)), dtype=np.float32)
        for index, (image, width) in enumerate(zip(images, widths, strict=True)):
            resized = cv2.resize(image, (width, 48))
            batch[index, :, :, :width] = resized.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
        output = self.recognizer.run(None, {self.input: batch})[0]
        return [_decode_ctc(scores, self.symbols) for scores in output]

    def predict(self, image, *, text_det_limit_side_len=960, text_det_limit_type="max"):
        result = next(self.detector.predict(image, limit_side_len=text_det_limit_side_len,
                                            limit_type=text_det_limit_type))
        boxes = sorted(result["dt_polys"], key=lambda box: (box[0, 1], box[0, 0]))
        crops = [_crop(image, box) for box in boxes]
        texts = []
        for offset in range(0, len(crops), 8):
            texts.extend(self._recognize_batch(crops[offset:offset + 8]))
        yield {"rec_polys": boxes, "rec_texts": texts}
