from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def live_dependencies(monkeypatch):
    runtime = Path(__file__).resolve().parents[2] / "models" / "live-runtime"
    if runtime.is_dir():
        monkeypatch.syspath_prepend(str(runtime))
    pytest.importorskip("pyclipper", exc_type=ImportError)
    pytest.importorskip("onnxruntime", exc_type=ImportError)


def test_ctc_decoder_suppresses_blank_and_adjacent_repeats():
    from core.ocr.live_ocr_onnx import _decode_ctc

    symbols = ('', 'あ', 'い')
    scores = np.eye(len(symbols), dtype=np.float32)[[0, 1, 1, 0, 1, 2, 2]]
    assert _decode_ctc(scores, symbols) == 'ああい'


def test_detector_maps_boxes_to_the_original_frame():
    from core.ocr.live_ocr_onnx import _text_polygons

    scores = np.zeros((32, 64), dtype=np.float32)
    scores[8:17, 16:47] = 0.95
    polygons = _text_polygons(scores, 128, 64, threshold=.2, box_threshold=.45, expansion=1.4, max_candidates=100)
    ((points, confidence),) = polygons
    assert points.shape == (4, 2)
    assert points[:, 0].min() < 32 < 94 < points[:, 0].max()
    assert points[:, 1].min() < 16 < 34 < points[:, 1].max()
    assert confidence > 0.9


def test_bucket_crop_indices_groups_similar_widths_and_isolates_wide_outliers():
    from core.ocr.live_ocr_onnx import _bucket_crop_indices

    widths = [1200, 120, 130, 110, 125, 140, 115, 135]
    buckets = _bucket_crop_indices(widths)
    assert buckets == [[3, 6, 1, 4, 2, 7, 5], [0]]
    flat = [index for bucket in buckets for index in bucket]
    assert sorted(flat) == list(range(len(widths)))
    assert all(len(bucket) <= 8 for bucket in buckets)
    assert all(max(widths[i] for i in bucket) <= min(widths[i] for i in bucket) * 1.6 for bucket in buckets)


def test_bucket_crop_indices_respects_max_batch_and_empty_input():
    from core.ocr.live_ocr_onnx import _bucket_crop_indices

    assert _bucket_crop_indices([]) == []
    buckets = _bucket_crop_indices([100] * 10, max_batch=8, max_ratio=1.6)
    assert [len(bucket) for bucket in buckets] == [8, 2]
    assert sorted(i for bucket in buckets for i in bucket) == list(range(10))


def test_onnx_ocr_predict_restores_original_box_order_after_width_bucketing():
    from core.ocr.live_ocr_onnx import _REC_MIN_WIDTH, OnnxOCR

    image = np.zeros((260, 700, 3), dtype=np.uint8)
    wide1 = np.array([[10, 10], [610, 10], [610, 58], [10, 58]], dtype=np.float32)
    short = np.array([[10, 90], [90, 90], [90, 138], [10, 138]], dtype=np.float32)
    wide2 = np.array([[10, 170], [650, 170], [650, 218], [10, 218]], dtype=np.float32)
    image[10:58, 10:610] = (10, 10, 10)
    image[90:138, 10:90] = (20, 20, 20)
    image[170:218, 10:650] = (30, 30, 30)

    recorded_batches = []
    symbols = ("", "W", "S", "L", " ")

    class FakeDetector:
        def predict(self, img, *, limit_side_len=960, limit_type="max"):
            yield {"dt_polys": [wide1, short, wide2], "dt_scores": [0.99, 0.99, 0.99]}

    class FakeRecognizer:
        def run(self, _outputs, feed):
            batch = feed["x"]
            assert batch.dtype == np.float32
            assert batch.flags["C_CONTIGUOUS"]
            recorded_batches.append((batch.shape[0], batch.shape[3]))
            logits = np.full((batch.shape[0], 3, len(symbols)), -10.0, dtype=np.float32)
            logits[:, :, 0] = 10.0
            for row in range(batch.shape[0]):
                code = round((float(batch[row, 0, 24, 10]) + 1.0) * 127.5)
                symbol_index = {10: 1, 20: 2, 30: 3}[code]
                logits[row, 1, symbol_index] = 20.0
            return [logits]

    ocr = object.__new__(OnnxOCR)
    ocr.detector = FakeDetector()
    ocr.recognizer = FakeRecognizer()
    ocr.symbols = symbols
    ocr.input = "x"

    result = next(ocr.predict(image))
    assert result["rec_texts"] == ["W", "S", "L"]
    assert [float(box[0, 1]) for box in result["rec_polys"]] == [10.0, 90.0, 170.0]
    assert recorded_batches == [(1, _REC_MIN_WIDTH), (2, 640)]


def test_axis_aligned_crop_fast_path_matches_expected_slice(monkeypatch):
    import cv2

    from core.ocr.live_ocr_onnx import _crop

    image = (np.arange(120 * 200 * 3, dtype=np.int32).reshape(120, 200, 3) % 251).astype(np.uint8)
    box = np.array([[15, 20], [115, 21], [115, 50], [15, 49]], dtype=np.float32)

    monkeypatch.setattr(
        cv2,
        "warpPerspective",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("warpPerspective should not be called")),
    )
    cropped = _crop(image, box)
    assert np.array_equal(cropped, image[20:50, 15:115])


def test_crop_uses_perspective_warp_for_skewed_and_vertical_boxes(monkeypatch):
    import cv2

    from core.ocr.live_ocr_onnx import _crop

    image = np.zeros((160, 200, 3), dtype=np.uint8)
    calls = []
    real_warp = cv2.warpPerspective

    def spy_warp(*args, **kwargs):
        calls.append(args[2])
        return real_warp(*args, **kwargs)

    monkeypatch.setattr(cv2, "warpPerspective", spy_warp)
    skewed = np.array([[10, 20], [110, 25], [110, 55], [10, 50]], dtype=np.float32)
    vertical = np.array([[20, 10], [40, 10], [40, 90], [20, 90]], dtype=np.float32)

    skewed_crop = _crop(image, skewed)
    vertical_crop = _crop(image, vertical)
    assert len(calls) == 2
    assert skewed_crop.shape[0] < skewed_crop.shape[1]
    assert vertical_crop.shape == (20, 80, 3)


def test_cpu_threads_clamps_between_two_and_six(monkeypatch):
    import os

    from core.ocr import live_ocr_onnx
    from core.ocr.live_ocr_onnx import _cpu_threads

    # Fallback path when P-core detection returns None clamps to [2, 4].
    monkeypatch.setattr(live_ocr_onnx, "_performance_core_count", lambda: None)
    for reported, expected in [(None, 2), (2, 2), (4, 2), (8, 4), (12, 4), (32, 4)]:
        monkeypatch.setattr(os, "cpu_count", lambda val=reported: val)
        assert _cpu_threads() == expected

    # Non-positive P-core results also fall back to os.cpu_count().
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    for invalid in (0, -2):
        monkeypatch.setattr(live_ocr_onnx, "_performance_core_count", lambda val=invalid: val)
        assert _cpu_threads() == 4

    # Positive P-core counts clamp to [2, 6].
    for p_cores, expected in [(1, 2), (2, 2), (4, 4), (6, 6), (8, 6), (16, 6)]:
        monkeypatch.setattr(live_ocr_onnx, "_performance_core_count", lambda val=p_cores: val)
        assert _cpu_threads() == expected


def test_performance_core_count_parses_hybrid_uniform_and_error_cases(monkeypatch):
    import ctypes
    import os
    import struct

    from core.ocr import live_ocr_onnx
    from core.ocr.live_ocr_onnx import _cpu_threads, _performance_core_count

    def make_records(entries):
        chunks = []
        for relationship, eff_class in entries:
            rec = bytearray(48)
            struct.pack_into("<IIBB", rec, 0, relationship, 48, 1 if eff_class else 0, eff_class)
            chunks.append(bytes(rec))
        return b"".join(chunks)

    def install_fake_win32(raw_bytes, *, first_error=122, second_ok=1, raise_exc=None):
        last_error = [0]

        class FakeKernel32:
            def GetLogicalProcessorInformationEx(self, relationship, buf, length_ptr):
                if raise_exc is not None:
                    raise raise_exc
                assert relationship == 0
                length_obj = length_ptr._obj
                if buf is None:
                    last_error[0] = first_error
                    length_obj.value = len(raw_bytes)
                    return 0
                if not second_ok:
                    last_error[0] = 5
                    return 0
                ctypes.memmove(buf, raw_bytes, len(raw_bytes))
                length_obj.value = len(raw_bytes)
                last_error[0] = 0
                return 1

        monkeypatch.setattr(os, "name", "nt")
        monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: FakeKernel32(), raising=False)
        monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error[0], raising=False)

    # Host sanity check before monkeypatching on Windows.
    if os.name == "nt":
        host_p_cores = _performance_core_count()
        assert isinstance(host_p_cores, int) and host_p_cores >= 1
        assert _cpu_threads() == max(2, min(6, host_p_cores))

    # Hybrid 4 P-cores + 4 E-cores -> 4.
    install_fake_win32(make_records([(0, 1)] * 4 + [(0, 0)] * 4))
    assert _performance_core_count() == 4

    # 3-tier hybrid (6 P + 8 E + 2 LP-E) plus a non-core record -> 6.
    install_fake_win32(make_records([(0, 2)] * 6 + [(0, 1)] * 8 + [(0, 0)] * 2 + [(2, 9)]))
    assert _performance_core_count() == 6

    # Uniform CPU (all EfficiencyClass == 0) -> physical core count (8).
    install_fake_win32(make_records([(0, 0)] * 8))
    assert _performance_core_count() == 8

    # Empty buffer / API error / OSError -> None.
    install_fake_win32(b"")
    assert _performance_core_count() is None
    install_fake_win32(make_records([(0, 1)] * 4), first_error=5)
    assert _performance_core_count() is None
    install_fake_win32(make_records([(0, 1)] * 4), second_ok=0)
    assert _performance_core_count() is None
    install_fake_win32(b"", raise_exc=OSError("unavailable"))
    assert _performance_core_count() is None

    # Corrupt / truncated records fail closed to None even after valid records.
    valid_prefix = make_records([(0, 1)] * 2)
    zero_size_rec = struct.pack("<IIBB", 0, 0, 1, 1) + bytes(38)
    install_fake_win32(valid_prefix + zero_size_rec)
    assert _performance_core_count() is None
    truncated_rec = struct.pack("<IIBB", 0, 48, 1, 1) + bytes(10)  # declares 48 bytes, only 20 present
    install_fake_win32(valid_prefix + truncated_rec)
    assert _performance_core_count() is None
    short_core_rec = struct.pack("<II", 0, 8)  # core record missing Flags/EfficiencyClass
    install_fake_win32(valid_prefix + short_core_rec)
    assert _performance_core_count() is None
    trailing_garbage = b"\x00\x00\x00\x00"  # < 8 trailing bytes
    install_fake_win32(valid_prefix + trailing_garbage)
    assert _performance_core_count() is None

    # Non-Windows -> None.
    monkeypatch.setattr(os, "name", "posix")
    assert _performance_core_count() is None


def test_text_detector_uses_lut_and_contiguous_nchw():
    from core.ocr.live_ocr_onnx import _DET_LUT, _MEAN, _STD, OnnxTextDetector

    assert _DET_LUT.shape == (256, 3)
    assert _DET_LUT.dtype == np.float32

    recorded = []
    scores = np.zeros((1, 1, 64, 128), dtype=np.float32)
    scores[0, 0, 16:34, 32:94] = 0.95

    class FakeInput:
        name = "x"

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _outputs, feed):
            tensor = feed["x"]
            recorded.append(tensor)
            return [scores]

    detector = object.__new__(OnnxTextDetector)
    detector.options = dict(threshold=0.2, box_threshold=0.45, expansion=1.4, max_candidates=100)
    detector.session = FakeSession()
    detector.input = "x"

    full = (np.arange(64 * 256 * 3, dtype=np.int32).reshape(64, 256, 3) % 256).astype(np.uint8)
    noncontiguous = full[:, ::2]
    result = next(detector.predict(noncontiguous))

    assert len(recorded) == 1
    tensor = recorded[0]
    assert tensor.shape == (1, 3, 64, 128)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    expected = ((noncontiguous.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
    np.testing.assert_allclose(tensor, expected, atol=1e-6)
    assert len(result["dt_polys"]) == 1


def test_onnx_text_recognizer_buckets_and_matches_onnx_ocr(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from core.ocr import live_ocr_onnx
    from core.ocr.live_ocr_onnx import _REC_MIN_WIDTH, OnnxOCR, OnnxTextRecognizer

    image = np.zeros((260, 700, 3), dtype=np.uint8)
    wide1 = np.array([[10, 10], [610, 10], [610, 58], [10, 58]], dtype=np.float32)
    short = np.array([[10, 90], [90, 90], [90, 138], [10, 138]], dtype=np.float32)
    wide2 = np.array([[10, 170], [650, 170], [650, 218], [10, 218]], dtype=np.float32)
    image[10:58, 10:610] = (10, 10, 10)
    image[90:138, 10:90] = (20, 20, 20)
    image[170:218, 10:650] = (30, 30, 30)

    det_dir = tmp_path / "det"
    rec_dir = tmp_path / "rec"
    det_dir.mkdir()
    rec_dir.mkdir()

    symbols = ("", "W", "S", "L", " ")
    recorded_batches = []

    class FakeDetSession:
        def get_inputs(self):
            return [SimpleNamespace(name="det_in")]

    class FakeRecSession:
        def get_inputs(self):
            return [SimpleNamespace(name="rec_in")]

        def run(self, _outputs, feed):
            batch = feed["rec_in"]
            assert batch.dtype == np.float32
            assert batch.flags["C_CONTIGUOUS"]
            recorded_batches.append((batch.shape[0], batch.shape[3]))
            logits = np.full((batch.shape[0], 3, len(symbols)), -10.0, dtype=np.float32)
            logits[:, :, 0] = 10.0
            for row in range(batch.shape[0]):
                code = round((float(batch[row, 0, 24, 10]) + 1.0) * 127.5)
                symbol_index = {10: 1, 20: 2, 30: 3}[code]
                logits[row, 1, symbol_index] = 20.0
            return [logits]

    def fake_config(directory):
        if directory == det_dir:
            return {"PostProcess": {"thresh": 0.2, "box_thresh": 0.45, "unclip_ratio": 1.4, "max_candidates": 100}}
        return {"PostProcess": {"character_dict": ["W", "S", "L"]}}

    monkeypatch.setattr(live_ocr_onnx, "_model_config", fake_config)
    monkeypatch.setattr(live_ocr_onnx, "_session", lambda directory: FakeDetSession() if directory == det_dir else FakeRecSession())

    recognizer = OnnxTextRecognizer(rec_dir)
    assert recognizer.symbols == symbols
    assert recognizer.input == "rec_in"
    assert isinstance(recognizer.recognizer, FakeRecSession)
    assert recognizer.recognize_crops([]) == []
    assert recorded_batches == []

    crops = [image[10:58, 10:610], image[90:138, 10:90], image[170:218, 10:650]]
    rec_texts = recognizer.recognize_crops(crops)
    assert rec_texts == ["W", "S", "L"]
    assert recorded_batches == [(1, _REC_MIN_WIDTH), (2, 640)]

    recorded_batches.clear()
    ocr = OnnxOCR(det_dir, rec_dir)
    assert isinstance(ocr._recognizer_model, OnnxTextRecognizer)
    assert ocr.symbols == symbols
    assert ocr.input == "rec_in"
    assert ocr.recognizer is ocr._recognizer_model.recognizer
    ocr.detector = SimpleNamespace(
        predict=lambda img, **kwargs: iter([{"dt_polys": [wide1, short, wide2], "dt_scores": [0.99, 0.99, 0.99]}]),
    )
    ocr_result = next(ocr.predict(image))
    assert ocr_result["rec_texts"] == rec_texts
    assert recorded_batches == [(1, _REC_MIN_WIDTH), (2, 640)]
    assert ocr._recognize_batch(crops[:1]) == ["W"]


def test_ctc_decoder_with_score_handles_probabilities_and_logits():
    from types import SimpleNamespace

    from core.ocr.live_ocr_onnx import OnnxOCR, OnnxTextRecognizer, _decode_ctc, _decode_ctc_with_score

    symbols = ("", "あ", "い", "う")

    # 1. Softmax [0, 1] probabilities: blank, 'あ', repeated 'あ' (collapsed), blank, 'い', 'う'.
    probs = np.array([
        [0.90, 0.05, 0.03, 0.02],
        [0.05, 0.80, 0.10, 0.05],
        [0.05, 0.70, 0.15, 0.10],
        [0.85, 0.05, 0.05, 0.05],
        [0.04, 0.03, 0.90, 0.03],
        [0.10, 0.10, 0.10, 0.70],
    ], dtype=np.float32)
    text, score = _decode_ctc_with_score(probs, symbols)
    assert text == "あいう"
    assert score == pytest.approx((0.80 + 0.90 + 0.70) / 3.0, abs=1e-6)
    assert _decode_ctc(probs, symbols) == "あいう"

    # 2. Raw logits outside [0, 1]: numerically stable softmax yields valid probabilities in (0, 1].
    logits = np.array([
        [10.0, -10.0, -10.0, -10.0],
        [-10.0, 20.0, -10.0, -10.0],
        [-10.0, -10.0, 20.0, -10.0],
    ], dtype=np.float32)
    logit_text, logit_score = _decode_ctc_with_score(logits, symbols)
    assert logit_text == "あい"
    assert 0.9999 < logit_score <= 1.0

    moderate_logits = np.array([
        [0.0, 2.0, 0.0, 0.0],
    ], dtype=np.float32)
    mod_text, mod_score = _decode_ctc_with_score(moderate_logits, symbols)
    assert mod_text == "あ"
    assert mod_score == pytest.approx(float(np.exp(2.0) / (3.0 + np.exp(2.0))), abs=1e-6)

    # 3. Blank-only and empty sequences return ("", 0.0).
    blanks = np.array([
        [0.95, 0.02, 0.02, 0.01],
        [0.90, 0.04, 0.03, 0.03],
    ], dtype=np.float32)
    assert _decode_ctc_with_score(blanks, symbols) == ("", 0.0)
    assert _decode_ctc_with_score(np.zeros((0, len(symbols)), dtype=np.float32), symbols) == ("", 0.0)

    # 3b. Non-finite (NaN / +inf) CTC rows fail closed to finite 0.0 confidence.
    nan_rows = np.array([[0.1, np.nan, 0.1, 0.1]], dtype=np.float32)
    nan_text, nan_score = _decode_ctc_with_score(nan_rows, symbols)
    assert nan_text == "あ" and nan_score == 0.0
    inf_rows = np.array([[0.0, np.inf, 0.0, 0.0]], dtype=np.float32)
    inf_text, inf_score = _decode_ctc_with_score(inf_rows, symbols)
    assert inf_text == "あ" and inf_score == 0.0

    # 4. OnnxOCR.predict aligns rec_scores and det_scores with sorted rec_polys across width buckets.
    image = np.zeros((260, 700, 3), dtype=np.uint8)
    box_top = np.array([[10, 10], [610, 10], [610, 58], [10, 58]], dtype=np.float32)
    box_mid = np.array([[10, 90], [90, 90], [90, 138], [10, 138]], dtype=np.float32)
    box_bottom = np.array([[10, 170], [650, 170], [650, 218], [10, 218]], dtype=np.float32)
    image[10:58, 10:610] = (10, 10, 10)
    image[90:138, 10:90] = (20, 20, 20)
    image[170:218, 10:650] = (30, 30, 30)

    rec_symbols = ("", "T", "M", "B", " ")

    class FakeRecognizerSession:
        def run(self, _outputs, feed):
            batch = feed["x"]
            out = np.full((batch.shape[0], 3, len(rec_symbols)), 0.01, dtype=np.float32)
            out[:, :, 0] = 0.96
            for row in range(batch.shape[0]):
                code = round((float(batch[row, 0, 24, 10]) + 1.0) * 127.5)
                sym_idx, conf = {10: (1, 0.92), 20: (2, 0.64), 30: (3, 0.81)}[code]
                other = (1.0 - conf) / (len(rec_symbols) - 1)
                out[row, 1, :] = other
                out[row, 1, sym_idx] = conf
            return [out]

    recognizer = object.__new__(OnnxTextRecognizer)
    recognizer.symbols = rec_symbols
    recognizer.recognizer = FakeRecognizerSession()
    recognizer.input = "x"

    crops_sorted = [image[10:58, 10:610], image[90:138, 10:90], image[170:218, 10:650]]
    assert recognizer.recognize_crops(crops_sorted) == ["T", "M", "B"]
    rec_texts, rec_scores = recognizer.recognize_crops_with_scores(crops_sorted)
    assert rec_texts == ["T", "M", "B"]
    assert rec_scores == pytest.approx([0.92, 0.64, 0.81], abs=1e-6)

    ocr = object.__new__(OnnxOCR)
    ocr.detector = SimpleNamespace(
        predict=lambda img, **kwargs: iter([{
            "dt_polys": [box_bottom, box_top, box_mid],
            "dt_scores": [0.71, 0.95, 0.83],
        }]),
    )
    ocr._recognizer_model = recognizer
    ocr.recognizer = recognizer.recognizer
    ocr.symbols = rec_symbols
    ocr.input = "x"

    result = next(ocr.predict(image))
    assert [float(box[0, 1]) for box in result["rec_polys"]] == [10.0, 90.0, 170.0]
    assert result["rec_texts"] == ["T", "M", "B"]
    assert result["rec_scores"] == pytest.approx([0.92, 0.64, 0.81], abs=1e-6)
    assert result["det_scores"] == pytest.approx([0.95, 0.83, 0.71], abs=1e-6)

    # Mock detector omitting dt_scores and monkeypatched _recognize_batch both stay compatible.
    ocr.detector = SimpleNamespace(
        predict=lambda img, **kwargs: iter([{"dt_polys": [box_bottom, box_top]}]),
    )
    ocr._recognize_batch = lambda imgs, widths=None: ["CUSTOM"] * len(imgs)
    fallback_result = next(ocr.predict(image))
    assert [float(box[0, 1]) for box in fallback_result["rec_polys"]] == [10.0, 170.0]
    assert fallback_result["rec_texts"] == ["CUSTOM", "CUSTOM"]
    assert fallback_result["rec_scores"] == [1.0, 1.0]
    assert fallback_result["det_scores"] == [None, None]


def test_onnx_session_disables_intra_op_spinning_and_merges_short_boxes(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from core.ocr import live_ocr_onnx

    recorded_opts = []

    class FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    def fake_inference_session(path, *, sess_options, providers):
        recorded_opts.append((path, sess_options, providers))
        return SimpleNamespace(path=path)

    monkeypatch.setattr(live_ocr_onnx.ort, "SessionOptions", FakeSessionOptions)
    monkeypatch.setattr(live_ocr_onnx.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(live_ocr_onnx.ort, "InferenceSession", fake_inference_session)
    live_ocr_onnx._session(tmp_path)
    assert len(recorded_opts) == 1
    _path, opts, providers = recorded_opts[0]
    assert opts.inter_op_num_threads == 1
    assert opts.entries.get("session.intra_op.allow_spinning") == "0"
    assert providers == ["CPUExecutionProvider"]

    # Two short boxes (38px and 226px at height 48) both clamp to _REC_MIN_WIDTH=320 -> single batch!
    batches = []
    short_a = np.zeros((48, 38, 3), dtype=np.uint8)
    short_b = np.zeros((48, 226, 3), dtype=np.uint8)
    texts, scores = live_ocr_onnx._recognize_crops_with_scores(
        [short_a, short_b],
        lambda crops, widths: (batches.append((len(crops), list(widths))), [("A", 0.9), ("B", 0.95)])[1],
    )
    assert batches == [(2, [38, 226])]
    assert texts == ["A", "B"]
    assert scores == [0.9, 0.95]


def test_onnx_hardware_ep_selection_fallback_and_dml_fixed_buckets(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from core.ocr import live_ocr_onnx

    attempts = []

    class FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None
            self.enable_mem_pattern = True
            self.execution_mode = None
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    def fake_session_fail_dml(path, *, sess_options, providers):
        attempts.append((providers, sess_options.enable_mem_pattern))
        if providers[0] == "DmlExecutionProvider":
            raise RuntimeError("DX12 init error")
        return SimpleNamespace(providers=providers)

    monkeypatch.setattr(live_ocr_onnx.ort, "SessionOptions", FakeSessionOptions)
    monkeypatch.setattr(live_ocr_onnx.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(live_ocr_onnx.ort, "InferenceSession", fake_session_fail_dml)

    session = live_ocr_onnx._session(tmp_path)
    assert attempts == [
        (["DmlExecutionProvider", "CPUExecutionProvider"], False),
        (["CPUExecutionProvider"], True),
    ]
    assert session.providers == ["CPUExecutionProvider"]

    # DirectML width snapping rounds up to fixed discrete buckets to prevent shader recompilation.
    assert live_ocr_onnx._snap_dml_width(320) == 320
    assert live_ocr_onnx._snap_dml_width(352) == 480
    assert live_ocr_onnx._snap_dml_width(512) == 640
    assert live_ocr_onnx._snap_dml_width(704) == 960
    assert live_ocr_onnx._snap_dml_width(3200) == 3200

    # Role-specific EP environment overrides allow independent Detector vs Recognizer tuning.
    monkeypatch.setenv("MANGALENS_OCR_DET_EP", "dml")
    monkeypatch.setenv("MANGALENS_OCR_REC_EP", "cpu")
    assert live_ocr_onnx._select_ocr_providers("det") == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert live_ocr_onnx._select_ocr_providers("rec") == ["CPUExecutionProvider"]
    assert live_ocr_onnx._select_ocr_providers("det", allow_dml=False) == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    monkeypatch.delenv("MANGALENS_OCR_DET_EP", raising=False)
    monkeypatch.delenv("MANGALENS_OCR_REC_EP", raising=False)
    monkeypatch.delenv("MANGALENS_OCR_EP", raising=False)

    # Size-aware auto DirectML policy: Tiny/Small stay on CPU by default; Medium auto-enables DirectML.
    assert live_ocr_onnx._select_ocr_providers("det", allow_dml=False) == ["CPUExecutionProvider"]
    assert live_ocr_onnx._select_ocr_providers("det", allow_dml=True) == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    sha_dir = tmp_path / "snapshots" / "28fe5895c24fd108c19eb3e8479f4ab385fbfc62"
    assert live_ocr_onnx._auto_allow_dml(sha_dir, {"Global": {"model_name": "PP-OCRv6_tiny_det"}}) is False
    assert live_ocr_onnx._auto_allow_dml(sha_dir, {"Global": {"model_name": "PP-OCRv6_small_rec"}}) is False
    assert live_ocr_onnx._auto_allow_dml(sha_dir, {"Global": {"model_name": "PP-OCRv6_medium_det"}}) is True
    assert live_ocr_onnx._auto_allow_dml(tmp_path / "PP-OCRv6_small_det_onnx", {}) is False
    assert live_ocr_onnx._auto_allow_dml(tmp_path / "PP-OCRv6_medium_rec_onnx", {}) is True

    created_sessions = []
    warmups = []

    def fake_session_ok(path, *, sess_options, providers):
        created_sessions.append((Path(path).parent.name, list(providers)))
        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="x")],
            get_providers=lambda: list(providers),
            run=lambda _out, feed: (warmups.append(tuple(feed["x"].shape)), [np.zeros((1, 1, 8, 8), dtype=np.float32)])[1],
        )

    monkeypatch.setattr(live_ocr_onnx.ort, "InferenceSession", fake_session_ok)
    small_det = tmp_path / "PP-OCRv6_small_det_onnx"
    med_det = tmp_path / "PP-OCRv6_medium_det_onnx"
    med_rec = tmp_path / "PP-OCRv6_medium_rec_onnx"
    for folder, name in (
        (small_det, "PP-OCRv6_small_det"),
        (med_det, "PP-OCRv6_medium_det"),
        (med_rec, "PP-OCRv6_medium_rec"),
    ):
        folder.mkdir()
        (folder / "inference.yml").write_text(
            f"Global:\n  model_name: {name}\nPostProcess:\n  thresh: 0.3\n  box_thresh: 0.6\n"
            "  unclip_ratio: 1.5\n  max_candidates: 1000\n  character_dict: ['A']\n",
            encoding="utf-8",
        )

    det_s = live_ocr_onnx.OnnxTextDetector(small_det)
    det_m = live_ocr_onnx.OnnxTextDetector(med_det)
    rec_m = live_ocr_onnx.OnnxTextRecognizer(med_rec)
    assert det_s.session.get_providers() == ["CPUExecutionProvider"]
    assert det_m.session.get_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert rec_m._fixed_buckets is True
    assert created_sessions == [
        ("PP-OCRv6_small_det_onnx", ["CPUExecutionProvider"]),
        ("PP-OCRv6_medium_det_onnx", ["DmlExecutionProvider", "CPUExecutionProvider"]),
        ("PP-OCRv6_medium_rec_onnx", ["DmlExecutionProvider", "CPUExecutionProvider"]),
    ]
    assert warmups == [(1, 3, 256, 320), (1, 3, 48, 320)]


@pytest.mark.parametrize("angle", [0, 30, 45, 90, -45])
def test_polygon_order_and_confidence_at_image_edges(angle):
    import cv2
    from core.ocr.live_ocr_onnx import _confidence, _quad

    scores = np.random.default_rng(11).random((47, 81), dtype=np.float32)
    for center in [(0, 0), (80, 46), (40.5, 20.25)]:
        rect = (center, (19.5, 19.5), angle)
        raw = cv2.boxPoints(rect)
        left, right = np.split(raw[np.argsort(raw[:, 0], kind="stable")], 2)
        tl, bl = sorted(left, key=lambda p: p[1])
        tr, br = sorted(right, key=lambda p: p[1])
        expected = np.array([tl, tr, br, bl], dtype=np.float32)
        actual = _quad(rect)
        np.testing.assert_array_equal(actual, expected, strict=True)

        x, y = np.floor(expected.min(axis=0)).astype(int).clip(0, (80, 46))
        end_x, end_y = np.ceil(expected.max(axis=0)).astype(int).clip(0, (80, 46))
        roi = scores[y:end_y+1, x:end_x+1]
        mask = np.zeros(roi.shape, np.uint8)
        cv2.fillConvexPoly(mask, (expected - (x, y)).astype(np.int32), 1)
        assert _confidence(scores, actual) == cv2.mean(roi, mask=mask)[0]
