import time
from collections import deque

import numpy as np
import pytest

from core.live_translation import LiveTranslationSession, WindowCrop
from core.ocr_settings import FLOW_DIRECT, OCRSettings, QWEN_2B


def test_vision_settings_round_trip(tmp_path):
    assert OCRSettings.load(tmp_path).qwen_quant == "Q4_K_M"
    settings = OCRSettings(flow=FLOW_DIRECT, qwen_model=QWEN_2B, qwen_vision=True, qwen_thinking=True)
    settings.save(tmp_path)
    assert OCRSettings.load(tmp_path) == settings
    assert not settings.same_pipeline_as(OCRSettings(flow=FLOW_DIRECT, qwen_model=QWEN_2B))
    with pytest.raises(ValueError, match="Vision requires"):
        OCRSettings(qwen_vision=True)


def test_unavailable_saved_quantization_falls_back_to_default(tmp_path):
    settings = OCRSettings(flow=FLOW_DIRECT, qwen_model="27b", qwen_thinking=True)
    settings.save(tmp_path)
    path = OCRSettings._path(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace("Q4_K_M", "IQ3_XS"), encoding="utf-8")
    assert OCRSettings.load(tmp_path) == settings


def test_vision_one_shot_only_passes_selected_image_and_anchors_overlay():
    frame = np.zeros((20, 40, 3), dtype=np.uint8)
    frame[:, 20:] = 150

    class Capture:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, region):
            return frame.copy()

    class Model:
        last_token_count = 10

        def detect_text(self, image):
            return [((0, 0, 20, 20), .95)]

        def ocr(self, image):
            pytest.fail("Vision must not run OCR")

        def translate_image(self, image, **context):
            assert image.shape == (20, 20, 3)
            assert np.all(image == 150)
            assert context == {"role": "dialogue", "rules": "", "speaker": "", "history": ()}
            return "原文", "Bản dịch"

        def close(self):
            pass

    session = LiveTranslationSession(
        Model, capture_factory=Capture, frame_crop=WindowCrop(.5, 0, 1, 1), use_vision=True,
    )
    try:
        request_id = session.request_once((0, 0, 40, 20))
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update and update.request_id == request_id:
                assert update.lines[0].box == (20, 0, 40, 20)
                assert update.lines[0].source == "原文"
                assert update.lines[0].translation == "Bản dịch"
                assert update.token_count == 10
                break
            time.sleep(.005)
        else:
            pytest.fail("Vision did not publish a one-shot result")
    finally:
        session.close()


def test_vision_continuous_only_resends_changed_crop_and_clears_no_text():
    class Capture:
        def __init__(self):
            self.frame = np.full((20, 40, 3), 50, dtype=np.uint8)
            self.frame[:, 20:] = 100

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, region):
            return self.frame.copy()

    class Model:
        def __init__(self):
            self.calls = []

        def detect_text(self, image):
            return [((0, 0, image.shape[1], image.shape[0]), .95)]

        def translate_image(self, image, *, role, rules, speaker, history):
            value = int(image[0, 0, 0])
            self.calls.append((value, role, rules, speaker))
            return ("", "") if value == 200 else (str(value), "Dịch " + str(value))

        def close(self):
            pass

    def until(condition):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update and condition(update):
                return update
            time.sleep(.005)
        pytest.fail("Expected Vision update did not arrive")

    capture = Capture()
    model = Model()
    crops = ((WindowCrop(0, 0, .5, 1), "speaker", "Tên"),
             (WindowCrop(.5, 0, 1, 1), "dialogue", "Lời thoại"))
    session = LiveTranslationSession(
        lambda: model, capture_factory=lambda: capture, frame_crops=crops, use_vision=True,
    )
    try:
        session.start((0, 0, 40, 20))
        until(lambda update: len(update.lines) == 2)
        assert model.calls == [(50, "speaker", "Tên", ""), (100, "dialogue", "Lời thoại", "Dịch 50")]
        changed = capture.frame.copy()
        changed[:, 20:] = 200
        capture.frame = changed
        update = until(lambda update: len(update.lines) == 1)
        assert update.lines[0].box == (0, 0, 20, 20)
        assert model.calls[2:] == [(200, "dialogue", "Lời thoại", "Dịch 50")]
    finally:
        session.close()


def test_progressively_revealed_vision_text_updates_the_same_history_turn():
    tile = np.zeros((20, 40, 3), dtype=np.uint8)
    history = deque(maxlen=2)
    replies = iter([("A previous line.", "Câu trước."), ("The mission", "Nhiệm vụ"),
                    ("The mission is complete.", "Nhiệm vụ đã hoàn thành.")])

    class Model:
        def detect_text(self, image):
            return [((0, 0, 40, 20), .95)]

        def translate_image(self, image, **kwargs):
            return next(replies)

    session = LiveTranslationSession(Model, use_vision=True)
    try:
        previous = ()
        for _ in range(3):
            previous, _ = session._translate_vision_crop(
                Model(), tile, 0, "dialogue", "", "", history, previous, (0, 0),
            )
        assert [turn.context[1] for turn in history] == ["A previous line.", "The mission is complete."]
    finally:
        session.close()


def test_vision_groups_confirmed_lines_and_discards_false_detections():
    tile = np.zeros((100, 180, 3), dtype=np.uint8)
    tile[55:87] = 100
    history = deque(maxlen=5)

    class Model:
        def detect_text(self, image):
            return [((8, 8, 25, 19), .91), ((30, 59, 130, 70), .92), ((31, 73, 135, 84), .95)]

        def translate_image(self, image, **kwargs):
            return ("おはよう", "Chào buổi sáng") if image.max() else ("", "")

    session = LiveTranslationSession(Model, use_vision=True)
    try:
        lines, _ = session._translate_vision_crop(Model(), tile, 0, "dialogue", "", "", history, (), (7, 9))
        assert [line.box for line in lines] == [(37, 68, 142, 93)]
        assert [turn.context[1] for turn in history] == ["おはよう"]
    finally:
        session.close()


def test_vision_uses_full_image_and_bottom_anchor_when_detector_finds_no_text():
    tile = np.zeros((100, 180, 3), dtype=np.uint8)

    class Model:
        def detect_text(self, image):
            return []

        def translate_image(self, image, **kwargs):
            assert image.shape == tile.shape
            return "OK", "Được"

    session = LiveTranslationSession(Model, use_vision=True)
    try:
        lines, _ = session._translate_vision_crop(
            Model(), tile, 0, "dialogue", "", "", deque(), (), (7, 9),
        )
        assert lines[0].box[1] >= 80
        assert lines[0].box[3] == 109
        assert lines[0].compact_background
    finally:
        session.close()


def test_live_continuous_skips_recoverable_vision_error_without_discarding_models():
    from core.live_models import RecoverableLiveModelError

    class Capture:
        def __init__(self):
            self.frame = np.full((20, 40, 3), 10, dtype=np.uint8)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, region):
            return self.frame.copy()

    class Model:
        def __init__(self):
            self.closed = 0
            self.calls = []

        def detect_text(self, image):
            return [((0, 0, image.shape[1], image.shape[0]), .95)]

        def translate_image(self, image, **context):
            value = int(image[0, 0, 0])
            self.calls.append(value)
            if value == 10:
                raise RecoverableLiveModelError("Malformed Vision JSON")
            return f"原文 {value}", f"Bản dịch {value}"

        def close(self):
            self.closed += 1

    capture = Capture()
    model = Model()
    created = []

    def factory():
        created.append(model)
        return model

    session = LiveTranslationSession(
        factory, capture_factory=lambda: capture, use_vision=True,
    )
    try:
        session.start((0, 0, 40, 20))
        deadline = time.monotonic() + 3
        while not model.calls and time.monotonic() < deadline:
            time.sleep(0.005)
        assert model.calls == [10]
        time.sleep(0.05)
        assert session.poll() is None
        assert model.closed == 0

        capture.frame = np.full((20, 40, 3), 20, dtype=np.uint8)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert update.error is None
                assert [(line.source, line.translation) for line in update.lines] == [("原文 20", "Bản dịch 20")]
                break
            time.sleep(0.005)
        else:
            pytest.fail("Frame 2 translation did not arrive after recoverable error")
        assert len(created) == 1
        assert model.closed == 0
    finally:
        session.close()


def test_live_one_shot_delivers_recoverable_error_without_discarding_models():
    from core.live_models import RecoverableLiveModelError

    class Capture:
        def __init__(self):
            self.value = 10

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, region):
            return np.full((20, 40, 3), self.value, dtype=np.uint8)

    class Model:
        def __init__(self):
            self.closed = 0

        def detect_text(self, image):
            return [((0, 0, image.shape[1], image.shape[0]), .95)]

        def translate_image(self, image, **context):
            value = int(image[0, 0, 0])
            if value == 10:
                raise RecoverableLiveModelError("Bad JSON")
            return "原文", "Bản dịch"

        def close(self):
            self.closed += 1

    capture = Capture()
    model = Model()
    created = []
    session = LiveTranslationSession(
        lambda: created.append(model) or model, capture_factory=lambda: capture, use_vision=True,
    )
    try:
        req1 = session.request_once((0, 0, 40, 20))
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update1 = session.poll()
            if update1 is not None:
                break
            time.sleep(0.005)
        else:
            pytest.fail("Expected one-shot error update")
        assert update1.request_id == req1
        assert update1.error and "Bad JSON" in update1.error
        assert model.closed == 0

        capture.value = 20
        req2 = session.request_once((0, 0, 40, 20))
        assert req2 is not None
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update2 = session.poll()
            if update2 is not None:
                break
            time.sleep(0.005)
        else:
            pytest.fail("Expected second one-shot update")
        assert update2.request_id == req2
        assert update2.error is None
        assert update2.lines[0].translation == "Bản dịch"
        assert len(created) == 1
        assert model.closed == 0
    finally:
        session.close()


def test_worker_disconnect_retries_once_without_game_dictionary():
    from core.live_models import LiveWorkerDisconnected

    class Capture:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, region):
            return np.full((20, 40, 3), 15, dtype=np.uint8)

    class FailingWorker:
        def detect_text(self, image):
            raise LiveWorkerDisconnected("worker exited")

        def close(self):
            pass

    class HealthyWorker:
        def detect_text(self, image):
            return [((0, 0, 20, 20), .95)]

        def translate_image(self, image, **context):
            return "原文", "Dịch lại"

        def close(self):
            pass

    workers = iter((FailingWorker(), HealthyWorker()))
    created = []
    session = LiveTranslationSession(
        lambda: created.append(True) or next(workers), capture_factory=Capture, use_vision=True,
    )
    try:
        req = session.request_once((0, 0, 40, 20))
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert update.request_id == req
                assert update.error is None
                assert update.lines[0].translation == "Dịch lại"
                assert len(created) == 2
                return
            time.sleep(0.005)
        pytest.fail("Expected disconnect retry update")
    finally:
        session.close()


def test_vision_approach_a_rec_script_hit_skips_translate_image_and_feeds_history():
    from core.live_game_script import GameScript, ScriptEntry

    tile = np.zeros((100, 180, 3), dtype=np.uint8)
    history = deque(maxlen=5)
    script = GameScript()
    script.replace((ScriptEntry("もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),))

    class Model:
        def __init__(self):
            self.rec_calls = []
            self.image_calls = []

        def detect_text(self, image):
            return [
                ((10, 20, 120, 36), 0.95),
                ((10, 40, 120, 56), 0.96),
                ((10, 70, 120, 86), 0.95),
            ]

        def recognize_boxes(self, image, boxes):
            self.rec_calls.append(list(boxes))
            return ["もっと近くで", "見てみたい", "次の文"]

        def translate_image(self, image, *, role, rules, speaker, history):
            self.image_calls.append((image.shape, history))
            return "次の文", "Câu tiếp theo"

        def close(self):
            pass

    model = Model()
    session = LiveTranslationSession(lambda: model, use_vision=True, game_script=script)
    try:
        lines, _ = session._translate_vision_crop(
            model, tile, 0, "dialogue", "", "", history, (), (0, 0),
        )
        assert len(model.rec_calls) == 1
        assert model.rec_calls[0] == [(10, 20, 120, 36), (10, 40, 120, 56), (10, 70, 120, 86)]
        assert len(model.image_calls) == 1
        assert model.image_calls[0][1] == (("", "もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),)
        assert [(line.box, line.source, line.translation) for line in lines] == [
            ((10, 20, 120, 56), "もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
            ((10, 70, 120, 86), "次の文", "Câu tiếp theo"),
        ]
        assert [turn.context for turn in history] == [
            ("", "もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
            ("", "次の文", "Câu tiếp theo"),
        ]

        # When every region hits via recognize_boxes, translate_image is never called at all.
        model.image_calls.clear()
        model.rec_calls.clear()
        script.replace((
            ScriptEntry("もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
            ScriptEntry("次の文", "Câu tiếp từ script"),
        ))
        all_hit_lines, _ = session._translate_vision_crop(
            model, tile, 0, "dialogue", "", "", deque(maxlen=5), (), (0, 0),
        )
        assert len(model.rec_calls) == 1
        assert model.image_calls == []
        assert [line.translation for line in all_hit_lines] == ["Muốn nhìn gần hơn", "Câu tiếp từ script"]
    finally:
        session.close()


def test_vision_approach_a_fallback_aborts_mid_stream_on_vision_source_hit():
    import threading
    from core.live_game_script import GameScript, ScriptEntry
    from core.live_models import LiveRequestCancelled

    script = GameScript()
    script.replace((
        ScriptEntry("もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
        ScriptEntry("おはよう", "Chào buổi sáng"),
    ))

    class Capture:
        def __init__(self):
            self.frame = np.full((30, 60, 3), 10, dtype=np.uint8)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, region):
            return self.frame.copy()

    class StreamingVisionModel:
        supports_streaming = True

        def __init__(self):
            self.cancelled = False
            self.cancel_calls = 0
            self.closed = 0
            self.calls = []
            self.partial_gate = threading.Event()
            self.release_no_text = threading.Event()

        def detect_text(self, image):
            return [((0, 0, image.shape[1], image.shape[0]), 0.95)]

        def recognize_boxes(self, image, boxes):
            return None

        def translate_image(self, image, *, role, rules, speaker, history, on_partial=None, on_vision_source=None):
            value = int(image[0, 0, 0])
            self.calls.append((value, history))
            if value == 10:
                if on_vision_source is not None:
                    on_vision_source("もっと近くで\n見てみたい")
                assert self.cancelled
                raise LiveRequestCancelled("aborted on script hit")
            if value == 20:
                # Post-completion script override even if stream didn't abort early.
                return "おはよう", "Sai model"
            if value == 30:
                if on_partial is not None:
                    on_partial("")  # Empty partial must NEVER be emitted.
                    on_partial("Đang dịch...")
                self.partial_gate.set()
                assert self.release_no_text.wait(3)
                return "", ""  # Vision status=no_text clears any stale partial cleanly.
            return "普通の文", "Câu bình thường"

        def cancel(self):
            self.cancel_calls += 1
            self.cancelled = True

        def close(self):
            self.closed += 1

    capture, model = Capture(), StreamingVisionModel()
    session = LiveTranslationSession(
        lambda: model, capture_factory=lambda: capture,
        use_vision=True, history_turns=2, game_script=script,
    )

    def poll_all_until(predicate):
        seen = []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                seen.append(update)
                if predicate(update):
                    return seen, update
            time.sleep(0.005)
        pytest.fail("Expected Vision update did not arrive")

    try:
        req1 = session.request_once((0, 0, 60, 30))
        _, u1 = poll_all_until(lambda u: u.request_id == req1 and not u.is_partial)
        assert [(l.source, l.translation) for l in u1.lines] == [
            ("もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
        ]
        assert model.cancel_calls == 1
        assert model.closed == 0

        capture.frame = np.full((30, 60, 3), 20, dtype=np.uint8)
        req2 = session.request_once((0, 0, 60, 30))
        _, u2 = poll_all_until(lambda u: u.request_id == req2 and not u.is_partial)
        assert u2.lines[0].translation == "Chào buổi sáng"
        assert model.calls[-1][1] == (("", "もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),)

        capture.frame = np.full((30, 60, 3), 30, dtype=np.uint8)
        req3 = session.request_once((0, 0, 60, 30))
        assert model.partial_gate.wait(3)
        seen_partials, p3 = poll_all_until(lambda u: u.request_id == req3 and u.is_partial)
        assert all(u.lines and u.lines[0].translation != "" for u in seen_partials)
        assert p3.lines[0].translation == "Đang dịch..."

        model.release_no_text.set()
        _, u3 = poll_all_until(lambda u: u.request_id == req3 and not u.is_partial)
        assert u3.lines == ()

        # Stale partial and no_text turn must NOT pollute history.
        capture.frame = np.full((30, 60, 3), 40, dtype=np.uint8)
        req4 = session.request_once((0, 0, 60, 30))
        _, u4 = poll_all_until(lambda u: u.request_id == req4 and not u.is_partial)
        assert u4.lines[0].translation == "Câu bình thường"
        assert model.calls[-1][1] == (
            ("", "もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
            ("", "おはよう", "Chào buổi sáng"),
        )
    finally:
        model.release_no_text.set()
        session.close()
