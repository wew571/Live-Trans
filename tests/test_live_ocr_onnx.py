from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def live_dependencies(monkeypatch):
    runtime = Path(__file__).resolve().parents[1] / "models" / "live-runtime"
    if runtime.is_dir():
        monkeypatch.syspath_prepend(str(runtime))
    pytest.importorskip("pyclipper", exc_type=ImportError)
    pytest.importorskip("onnxruntime", exc_type=ImportError)


def test_ctc_decoder_suppresses_blank_and_adjacent_repeats():
    from core.live_ocr_onnx import _decode_ctc

    symbols = ('', 'あ', 'い')
    scores = np.eye(len(symbols), dtype=np.float32)[[0, 1, 1, 0, 1, 2, 2]]
    assert _decode_ctc(scores, symbols) == 'ああい'


def test_detector_maps_boxes_to_the_original_frame():
    from core.live_ocr_onnx import _text_polygons

    scores = np.zeros((32, 64), dtype=np.float32)
    scores[8:17, 16:47] = 0.95
    polygons = _text_polygons(scores, 128, 64, threshold=.2, box_threshold=.45, expansion=1.4, max_candidates=100)
    ((points, confidence),) = polygons
    assert points.shape == (4, 2)
    assert points[:, 0].min() < 32 < 94 < points[:, 0].max()
    assert points[:, 1].min() < 16 < 34 < points[:, 1].max()
    assert confidence > 0.9
