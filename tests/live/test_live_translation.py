import threading
import time
import unittest
from collections import Counter, OrderedDict
from contextlib import contextmanager

import numpy as np
import pytest

from core.live import live_translation
from core.live.live_translation import LiveTranslationSession


REGION = (-100, 20, 4, 3)
OTHER_REGION = (50, 60, 4, 3)
BOX = (1, 0, 4, 3)


@pytest.mark.parametrize("once", [False, True])
def test_prepares_models_while_the_first_frame_is_unavailable(once):
    prepared = threading.Event()
    closed = threading.Event()
    allow_capture = threading.Event()
    screen = Screen()

    @contextmanager
    def open_screen():
        if not allow_capture.wait(5):
            raise TimeoutError("test did not release capture")
        yield screen

    class StartupModels(Models):
        def prepare(self):
            prepared.set()

        def close(self):
            closed.set()

    session = LiveTranslationSession(
        StartupModels, capture_factory=open_screen, prepare_models=True,
    )
    try:
        assert not prepared.is_set()
        if once:
            assert session.request_once(REGION) is not None
        else:
            session.start(REGION)
        assert prepared.wait(3)
    finally:
        allow_capture.set()
        session.close()
    assert closed.wait(3)


def test_stop_before_model_factory_returns_skips_preparation():
    opened, release, prepared, closed = (threading.Event() for _ in range(4))

    class StartupModels(Models):
        def prepare(self):
            prepared.set()

        def close(self):
            closed.set()

    def create_models():
        opened.set()
        assert release.wait(5)
        return StartupModels()

    session = LiveTranslationSession(create_models, capture_factory=Screen().open, prepare_models=True)
    try:
        session.start(REGION)
        assert opened.wait(3)
        session.stop()
        release.set()
        assert closed.wait(3)
        assert not prepared.is_set()
    finally:
        release.set()
        session.close()


def test_non_qwen_model_startup_pending_tracks_active_prepare():
    entered, release, closed = (threading.Event() for _ in range(3))

    class NonQwenModels(Models):
        qwen_startup_pending = False

        def prepare(self):
            entered.set()
            assert release.wait(5)

        def close(self):
            closed.set()

    session = LiveTranslationSession(
        NonQwenModels, capture_factory=Screen().open, prepare_models=True,
    )
    try:
        assert session.model_startup_pending
        session.start(REGION)
        assert entered.wait(3)
        assert session.model_startup_pending
        release.set()
        deadline = time.monotonic() + 3
        while session.model_startup_pending and time.monotonic() < deadline:
            time.sleep(0.005)
        assert not session.model_startup_pending
    finally:
        release.set()
        session.close()
    assert closed.wait(3)


@pytest.mark.parametrize("once", [False, True])
def test_ordered_crops_keep_speaker_and_recent_dialogue(once):
    from contextlib import nullcontext

    from core.live.live_translation import WindowCrop

    class Capture:
        dialogue = 2

        def grab(self, region):
            frame = np.ones((4, 8, 3), dtype=np.uint8)
            frame[:, 4:] = self.dialogue
            return frame

    class ContextualModels:
        def __init__(self):
            self.calls = []

        def ocr(self, frame):
            text = {1: "カレン", 2: "First line", 3: "Next line", 4: "New scene"}[int(frame[0, 0, 0])]
            return [((0, 0, 4, 4), text)]

        def translate_contextual(self, text, **context):
            self.calls.append((text, context))
            return "Curren" if context["role"] == "speaker" else "VI " + text

        def close(self):
            pass

    capture, models = Capture(), ContextualModels()
    region = (50, 60, 8, 4)
    session = LiveTranslationSession(
        lambda: models, capture_factory=lambda: nullcontext(capture),
        frame_crops=(
            (WindowCrop(0, 0, .5, 1), "speaker", "Names"),
            (WindowCrop(.5, 0, 1, 1), "dialogue", "Dialogue"),
        ),
        group_dialogue=True, history_turns=2,
    )

    def wait_translation(translation, request_id=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update:
                if once:
                    assert request_id is not None and update.request_id == request_id
                    assert [line.translation for line in update.lines] == ["Curren", translation]
                    return update.lines
                if any(line.translation == translation for line in update.lines):
                    return update.lines
            time.sleep(.01)
        raise AssertionError(f"Missing translation: {translation}")

    try:
        if not once:
            session.start(region)
        result = wait_translation("VI First line", session.request_once(region) if once else None)
        assert [line.box for line in result] == [(0, 0, 4, 4), (4, 0, 8, 4)]
        capture.dialogue = 3
        wait_translation("VI Next line", session.request_once(region) if once else None)
        assert [source for source, _ in models.calls] == ["カレン", "First line", "Next line"]
        assert models.calls[-1][1] == {
            "role": "dialogue", "rules": "Dialogue", "speaker": "Curren",
            "history": (("Curren", "First line", "VI First line"),),
        }
        session.clear_context()
        capture.dialogue = 4
        wait_translation("VI New scene", session.request_once(region) if once else None)
        assert models.calls[-1][1]["history"] == ()
        assert models.calls[-1][1]["speaker"] == "Curren"
    finally:
        session.close()


class Screen:
    def __init__(self):
        self._lock = threading.Condition()
        self._value = 1
        self._counts = Counter()
        self._failure = None
        self.timestamps = []

    @contextmanager
    def open(self):
        yield self

    def grab(self, region):
        with self._lock:
            if self._failure:
                raise self._failure
            value = self._value
            self._counts[value] += 1
            self.timestamps.append(time.perf_counter())
            self._lock.notify_all()
        return np.full((region[3], region[2], 3), value, dtype=np.uint8)

    def show(self, value):
        with self._lock:
            self._value = value

    def wait_for_captures(self, value, count=2):
        with self._lock:
            return self._lock.wait_for(lambda: self._counts[value] >= count, timeout=3)

    def fail(self, error):
        with self._lock:
            self._failure = error


class Models:
    def __init__(self):
        self.ocr_values = []
        self.batches = []
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.closed = threading.Event()
        self.failure = None
        self.resume.set()
        self.text = {1: 'First line', 2: 'First   line', 3: 'Third line'}

    def ocr(self, frame):
        value = int(frame[0, 0, 0])
        self.ocr_values.append(value)
        self.entered.set()
        if not self.resume.wait(timeout=5):
            raise TimeoutError('test did not release OCR')
        if self.failure:
            raise self.failure
        return [(BOX, self.text[value])] if value in self.text else []

    def translate(self, texts):
        self.batches.append(texts)
        return [f'VI {text}' for text in texts]

    def close(self):
        self.closed.set()


@pytest.mark.parametrize("contextual", [False, True])
def test_parallel_ocr_only_commits_the_latest_frame(contextual):
    from concurrent.futures import Future

    screen = Screen()
    started, release, previewed = (threading.Event() for _ in range(3))
    received = []
    histories = []

    class Overlap(Models):
        def prefetch_ocr(self, frame):
            future = Future()
            future.set_result(self.ocr(frame))
            previewed.set()
            return future

        def finish_ocr(self, future, frame):
            received.append(int(frame[0, 0, 0]))
            return future.result()

        def translate(self, texts):
            if not started.is_set():
                started.set()
                assert release.wait(4)
            return super().translate(texts)

        def translate_contextual(self, text, **context):
            histories.append(context["history"])
            return self.translate([text])[0]

    models = Overlap()
    models.text[2] = "Intermediate sentence"
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open,
                                     group_dialogue=contextual, history_turns=2 if contextual else 0)
    try:
        session.start(REGION)
        assert started.wait(3)
        for value in (2, 3):
            previewed.clear()
            screen.show(value)
            assert previewed.wait(3)
        release.set()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert not update.error
                if update.lines:
                    assert update.lines[0].source == "Third line"
                    break
            time.sleep(.005)
        else:
            pytest.fail("Missing latest dialogue")
        assert models.ocr_values == [1, 2, 3]
        assert received == [3]
        assert models.batches == [["First line"], ["Third line"]]
        if contextual:
            assert histories == [(), ()]
        # A late first result must not be cached for the next occurrence.
        screen.show(1)
        deadline = time.monotonic() + 3
        while len(models.batches) < 3 and time.monotonic() < deadline:
            time.sleep(.005)
        assert models.batches[-1] == ["First line"]
    finally:
        release.set()
        session.close()


@pytest.mark.parametrize("restart", [False, True])
def test_preview_matches_crop_and_session_generation(restart):
    from concurrent.futures import Future

    started, release, previewed = (threading.Event() for _ in range(3))
    screen = Screen()
    used = []

    class Crops(Models):
        def prefetch_ocr(self, frame):
            # Both regions changed. Only the first changed tile is eligible.
            assert frame.shape == (4, 4, 3)
            future = Future()
            future.set_result(self.ocr(frame))
            previewed.set()
            return future

        def finish_ocr(self, future, frame):
            used.append(int(frame[0, 0, 0]))
            return future.result()

        def translate_contextual(self, text, **kwargs):
            if not started.is_set():
                started.set()
                assert release.wait(4)
            return "VI " + text

    models = Crops()
    region = (0, 0, 8, 4)
    crops = ((live_translation.WindowCrop(0, 0, .5, 1), "dialogue", ""),
             (live_translation.WindowCrop(.5, 0, 1, 1), "dialogue", ""))
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open,
                                     frame_crops=crops, group_dialogue=True)
    try:
        session.start(region)
        assert started.wait(3)
        screen.show(3)
        assert previewed.wait(3)
        if restart:
            session.stop()
            session.start(region)
        release.set()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert not update.error
                if [line.source for line in update.lines] == ["Third line", "Third line"]:
                    break
            time.sleep(.005)
        else:
            pytest.fail("Both crops must reach the latest frame")
        assert used == ([] if restart else [3])
    finally:
        release.set()
        session.close()


def test_model_shutdown_reports_busy_until_worker_is_closed():
    screen, models = Screen(), Models()
    release = threading.Event()
    closing = threading.Event()

    def close_models():
        closing.set()
        release.wait(5)
        models.closed.set()

    models.close = close_models
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open)
    try:
        session.start(REGION)
        assert models.entered.wait(3)
        session.close()
        assert closing.wait(3)
        session.close()
        assert not session.model_shutdown_complete
    finally:
        release.set()
        session.close()
    assert models.closed.wait(3)
    deadline = time.monotonic() + 3
    while not session.model_shutdown_complete and time.monotonic() < deadline:
        time.sleep(.01)
    assert session.model_shutdown_complete


class LiveTranslationTests(unittest.TestCase):
    def setUp(self):
        self.screen = Screen()
        self.models = Models()
        self.created = []

        def create_models():
            self.created.append(threading.get_ident())
            return self.models

        self.session = LiveTranslationSession(create_models, capture_factory=self.screen.open)
        self.addCleanup(self.session.close)
        self.addCleanup(self.models.resume.set)

    def wait_for_update(self):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = self.session.poll()
            if update is not None:
                return update
            time.sleep(0.005)
        self.fail('No live translation update arrived')

    def test_once_captures_before_loading_and_reuses_model_between_clicks(self):
        self.models.resume.clear()

        def factory():
            self.assertEqual(len(self.screen.timestamps), 1)
            self.screen.show(3)
            self.created.append(True)
            return self.models

        session = LiveTranslationSession(factory, capture_factory=self.screen.open)
        self.addCleanup(session.close)
        self.addCleanup(self.models.resume.set)
        first_id = session.request_once(REGION)
        self.assertIsNotNone(first_id)
        self.assertTrue(self.models.entered.wait(3))
        self.assertIsNone(session.request_once(REGION))
        self.assertFalse(self.screen.wait_for_captures(3, 1))
        self.models.resume.set()

        self.session = session
        first = self.wait_for_update()
        self.assertEqual((first.request_id, first.lines[0].translation), (first_id, 'VI First line'))
        second_id = session.request_once(REGION)
        second = self.wait_for_update()
        self.assertNotEqual(first_id, second_id)
        self.assertEqual((second.request_id, second.lines[0].translation), (second_id, 'VI Third line'))
        third_id = session.request_once(REGION)
        third = self.wait_for_update()
        self.assertEqual((third.request_id, third.lines), (third_id, second.lines))
        self.assertEqual(len(self.screen.timestamps), 3)
        self.assertEqual(self.created, [True])
        self.assertEqual(self.models.batches, [['First line'], ['Third line']])

    def test_once_times_out_waiting_for_window_frame_and_can_retry(self):
        attempts = []
        screen = self.screen

        class Capture:
            def grab(self, region):
                attempts.append(region)
                if ready and len(attempts) > first_attempt + 1:
                    return screen.grab(region)
                return None

        @contextmanager
        def open_capture():
            yield Capture()

        ready = False
        self.session = LiveTranslationSession(
            lambda: self.models, capture_factory=open_capture, once_timeout=.1,
        )
        self.addCleanup(self.session.close)
        failed_id = self.session.request_once(REGION)
        failed = self.wait_for_update()
        self.assertEqual(failed.request_id, failed_id)
        self.assertIn('Timed out', failed.error)
        self.assertEqual(self.models.ocr_values, [])

        first_attempt = len(attempts)
        ready = True
        retry_id = self.session.request_once(REGION)
        retry = self.wait_for_update()
        self.assertEqual(retry.request_id, retry_id)
        self.assertIsNone(retry.error)
        self.assertEqual(len(attempts), first_attempt + 2)

    def test_window_crop_limits_ocr_and_restores_window_relative_coordinates(self):
        region = (100, 200, 8, 6)
        crop = live_translation.WindowCrop.from_selection((102, 201, 4, 3), region)
        frame = np.zeros((6, 8, 3), dtype=np.uint8)
        frame[1:4, 2:6] = 1

        @contextmanager
        def open_capture():
            yield type('Capture', (), {'grab': lambda self, region: frame})()

        session = LiveTranslationSession(lambda: self.models, capture_factory=open_capture, frame_crop=crop)
        self.addCleanup(session.close)
        session.start(region)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                self.assertEqual(update.lines[0].box, (3, 1, 6, 4))
                self.assertEqual(self.models.ocr_values, [1])
                return
            time.sleep(0.005)
        self.fail('No cropped translation update arrived')

    def test_reuses_warm_models_and_caches_normalized_text(self):
        self.assertEqual(self.created, [])
        self.session.start(REGION)
        first = self.wait_for_update()
        self.assertEqual(first.region, REGION)
        self.assertEqual(first.lines[0].box, BOX)
        self.assertEqual(first.lines[0].translation, 'VI First line')

        self.session.stop()
        self.screen.show(2)
        self.session.start(OTHER_REGION)
        second = self.wait_for_update()
        self.assertEqual(second.region, OTHER_REGION)
        self.assertEqual(second.lines[0].translation, 'VI First line')
        self.assertEqual(self.models.batches, [['First line']])
        self.assertEqual(len(self.created), 1)
        self.assertNotEqual(self.created[0], threading.get_ident())
        self.session.close()
        self.assertTrue(self.models.closed.wait(3))

    def test_capture_continues_during_ocr_and_keeps_only_latest_frame(self):
        self.models.resume.clear()
        self.session.start(REGION)
        self.assertTrue(self.models.entered.wait(3))
        self.screen.show(2)
        self.assertTrue(self.screen.wait_for_captures(2))
        self.screen.show(3)
        self.assertTrue(self.screen.wait_for_captures(3))
        self.models.resume.set()

        update = self.wait_for_update()
        if update.lines[0].source == 'First line':
            update = self.wait_for_update()
        self.assertEqual(update.lines[0].source, 'Third line')
        self.assertEqual(self.models.ocr_values, [1, 3])
        self.assertTrue(self.screen.wait_for_captures(3, count=4))
        self.assertEqual(self.models.ocr_values, [1, 3])
        self.assertIsNone(self.session.poll())

    def test_token_count_survives_cached_updates_only_within_the_same_run(self):
        self.models.last_token_count = 2255
        self.session.start(REGION)
        self.assertEqual(self.wait_for_update().token_count, 2255)
        self.screen.show(2)
        self.assertEqual(self.wait_for_update().token_count, 2255)
        self.session.stop()
        self.session.start(OTHER_REGION)
        self.assertIsNone(self.wait_for_update().token_count)
        self.assertEqual(self.models.batches, [['First line']])

    def test_region_change_discards_completion_from_previous_region(self):
        self.models.resume.clear()
        self.session.start(REGION)
        self.assertTrue(self.models.entered.wait(3))
        self.screen.show(3)
        self.session.start(OTHER_REGION)
        self.assertTrue(self.screen.wait_for_captures(3))
        self.models.resume.set()

        update = self.wait_for_update()
        self.assertEqual(update.region, OTHER_REGION)
        self.assertEqual(update.lines[0].source, 'Third line')
        self.assertIsNone(self.session.poll())

    def test_clear_discards_inflight_result_until_capture_changes(self):
        self.models.resume.clear()
        self.session.start(REGION)
        self.assertTrue(self.models.entered.wait(3))
        self.session.clear()
        self.assertEqual(self.wait_for_update().lines, ())
        self.models.resume.set()
        self.assertTrue(self.screen.wait_for_captures(1, count=4))
        self.assertIsNone(self.session.poll())

        self.screen.show(3)
        self.assertEqual(self.wait_for_update().lines[0].source, 'Third line')

    def test_stop_discards_inflight_result_and_restart_reanalyzes_same_pixels(self):
        self.models.resume.clear()
        self.session.start(REGION)
        self.assertTrue(self.models.entered.wait(3))
        self.session.stop()
        self.assertIsNone(self.session.poll())
        self.session.start(REGION)
        self.models.resume.set()
        self.assertEqual(self.wait_for_update().lines[0].source, 'First line')
        self.assertEqual(self.models.ocr_values, [1, 1])

    def test_capture_failure_is_reported_once_and_session_can_restart(self):
        self.screen.fail(RuntimeError('capture unavailable'))
        self.session.start(REGION)
        failure = self.wait_for_update()
        self.assertEqual(failure.region, REGION)
        self.assertEqual(failure.lines, ())
        self.assertIn('capture unavailable', failure.error)
        self.assertIsNone(self.session.poll())
        self.assertEqual(self.created, [])

        self.screen.fail(None)
        self.session.start(REGION)
        self.assertEqual(self.wait_for_update().lines[0].source, 'First line')

    def test_inference_failure_disposes_models_and_retry_creates_replacements(self):
        failing_models = self.models
        failing_models.failure = RuntimeError('model worker exited')
        self.session.start(REGION)
        self.assertIn('model worker exited', self.wait_for_update().error)
        self.assertIsNone(self.session.poll())
        self.assertTrue(failing_models.closed.wait(3))

        self.models = Models()
        self.session.start(REGION)
        self.assertEqual(self.wait_for_update().lines[0].source, 'First line')
        self.assertEqual(len(self.created), 2)

    def test_close_can_cancel_model_work_that_is_still_running(self):
        self.models.resume.clear()
        self.session.start(REGION)
        self.assertTrue(self.models.entered.wait(3))
        self.session.close()
        self.assertTrue(self.models.closed.wait(3))
        self.assertIsNone(self.session.poll())

    def test_close_cancels_inflight_once_request(self):
        self.models.resume.clear()
        self.assertIsNotNone(self.session.request_once(REGION))
        self.assertTrue(self.models.entered.wait(3))
        self.session.close()
        self.assertTrue(self.models.closed.wait(3))
        self.models.resume.set()
        self.assertIsNone(self.session.request_once(REGION))
        self.assertIsNone(self.session.poll())

    def test_capture_is_capped_at_configured_frame_rate(self):
        self.session.start(REGION)
        self.assertTrue(self.screen.wait_for_captures(1, count=4))
        first, fourth = self.screen.timestamps[0], self.screen.timestamps[3]
        self.assertGreaterEqual(fourth - first, 3 / 30 - 0.005)

    def test_empty_ocr_result_replaces_previously_translated_lines(self):
        self.session.start(REGION)
        self.assertEqual(len(self.wait_for_update().lines), 1)
        self.screen.show(0)
        self.assertEqual(self.wait_for_update().lines, ())

    def test_ocr_skips_language_neutral_lines_and_keeps_text_with_numbers(self):
        for value, text in enumerate(('8%', '$0.00', '?!', '8% off'), start=1):
            self.models.text[value] = text

        self.session.start(REGION)
        for value in (1, 2, 3):
            self.screen.show(value)
            self.assertEqual(self.wait_for_update().lines, ())

        self.screen.show(4)
        self.assertEqual(self.wait_for_update().lines[0].translation, 'VI 8% off')
        self.assertEqual(self.models.batches, [['8% off']])

    def test_ocr_skips_single_character_results_before_translation(self):
        sources = (
            'U', '盛', 'MA', 'C', 'O', 'の', 'S', 'y', 'C', 'B', 'Y', 'U',
            'M', 'U', '心', '人', 'L6', 'A', '8V', 'A', 'B', 'O',
            ' U. ', '「の」', 'はい', '人\nの心',
        )
        detected = [(BOX, source) for source in sources]
        lines, _ = self.session._translate(self.models, detected, OrderedDict(), preserve_line_breaks=True)

        expected = ['MA', 'L6', '8V', 'はい', '人\nの心']
        self.assertEqual(self.models.batches, [expected])
        self.assertEqual([line.source for line in lines], expected)


if __name__ == '__main__':
    unittest.main()



class DialogueFeed(Screen):
    def __init__(self):
        super().__init__()
        self.sources = {1: "How was your day?"}
        self.calls = []

    def ocr(self, frame):
        text = self.sources[int(frame[0, 0, 0])]
        return [(BOX, text)] if text else []

    def translate_contextual(self, text, *, role, rules, speaker, history):
        self.calls.append((text, tuple(source for _, source, _ in history)))
        return "VI " + text

    def close(self):
        pass

    def wait_for_update(self, session, text, region=REGION):
        deadline = time.monotonic() + 3
        expected = (text,) if text else ()
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert update.error is None
                if update.region == region and tuple(line.source for line in update.lines) == expected:
                    return update
            time.sleep(.005)
        raise AssertionError(f"Missing update for {text!r} at {region}")

    def show_text(self, session, text, region=REGION):
        value = len(self.sources) + 1
        self.sources[value] = text
        self.show(value)
        self.wait_for_update(session, text, region)


def test_moving_window_keeps_history_and_does_not_translate_the_same_frame():
    feed = DialogueFeed()
    session = LiveTranslationSession(lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=2)
    try:
        session.start(REGION)
        feed.wait_for_update(session, "How was your day?")
        feed.show_text(session, "Second line")
        session.move(OTHER_REGION)
        feed.show_text(session, "Third line", OTHER_REGION)

        assert feed.calls[-1] == ("Third line", ("How was your day?", "Second line"))
        assert [text for text, _ in feed.calls].count("Second line") == 1
    finally:
        session.close()


def test_growing_dialogue_replaces_the_draft_in_history():
    feed = DialogueFeed()
    session = LiveTranslationSession(lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=2)
    try:
        session.start(REGION)
        feed.wait_for_update(session, "How was your day?")
        for text in ("Hello", "Hello there", "Hello there!", "What next?"):
            feed.show_text(session, text)

        assert feed.calls[-2] == ("Hello there!", ("How was your day?",))
        assert feed.calls[-1] == ("What next?", ("How was your day?", "Hello there!"))
    finally:
        session.close()


def test_dialogue_with_shared_prefix_after_empty_frame_is_a_new_turn():
    feed = DialogueFeed()
    session = LiveTranslationSession(lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=2)
    try:
        session.start(REGION)
        feed.wait_for_update(session, "How was your day?")
        for text in ("Wait", "", "Wait for me!", "What next?"):
            feed.show_text(session, text)

        assert feed.calls[-1] == ("What next?", ("Wait", "Wait for me!"))
    finally:
        session.close()


@pytest.mark.parametrize(("complete", "next_line"), [
    ("Wait.", "Wait. Let me explain."),
    ("「待って。」", "「待って。」説明させて。"),
])
def test_dialogue_with_shared_prefix_after_sentence_end_is_a_new_turn(complete, next_line):
    feed = DialogueFeed()
    session = LiveTranslationSession(lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=2)
    try:
        session.start(REGION)
        feed.wait_for_update(session, "How was your day?")
        for text in (complete, next_line, "What next?"):
            feed.show_text(session, text)

        assert feed.calls[-1] == ("What next?", (complete, next_line))
    finally:
        session.close()


def test_move_publishes_in_flight_translation_at_new_position():
    translating, finish = threading.Event(), threading.Event()

    class BlockingFeed(DialogueFeed):
        def translate_contextual(self, text, **context):
            translating.set()
            assert finish.wait(3)
            return super().translate_contextual(text, **context)

    feed = BlockingFeed()
    session = LiveTranslationSession(lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=2)
    try:
        session.start(REGION)
        assert translating.wait(3)
        session.move(OTHER_REGION)
        finish.set()
        feed.wait_for_update(session, "How was your day?", OTHER_REGION)
        assert feed.calls == [("How was your day?", ())]
    finally:
        finish.set()
        session.close()

def test_live_delay_starts_after_render_ack_and_keeps_latest_frame():
    screen, models = Screen(), Models()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open, post_translation_delay_ms=150)
    try:
        session.start(REGION)
        deadline = time.monotonic() + 3
        update = None
        while update is None and time.monotonic() < deadline:
            update = session.poll()
            time.sleep(.005)
        assert update and update.render_id is not None
        screen.show(2)
        assert screen.wait_for_captures(2)
        time.sleep(.2)
        assert models.ocr_values == [1]
        session.acknowledge_render(update.render_id)
        screen.show(3)
        assert screen.wait_for_captures(3)
        time.sleep(.05)
        assert models.ocr_values == [1]
        deadline = time.monotonic() + 3
        while len(models.ocr_values) < 2 and time.monotonic() < deadline:
            time.sleep(.005)
        assert models.ocr_values == [1, 3]
    finally:
        session.close()


def test_configure_live_cancels_gate_and_reuses_models():
    screen, models = Screen(), Models()
    created = []
    def factory():
        created.append(True)
        return models
    session = LiveTranslationSession(factory, capture_factory=screen.open, post_translation_delay_ms=1000)
    try:
        session.start(REGION)
        deadline = time.monotonic() + 3
        update = None
        while update is None and time.monotonic() < deadline:
            update = session.poll()
            time.sleep(.005)
        assert update and update.render_id is not None
        screen.show(3)
        assert screen.wait_for_captures(3)
        session.configure_live(frame_crop=None, frame_crops=(), history_turns=0, post_translation_delay_ms=0)
        deadline = time.monotonic() + 3
        while len(models.ocr_values) < 2 and time.monotonic() < deadline:
            time.sleep(.005)
        assert len(models.ocr_values) >= 2
        assert created == [True]
    finally:
        session.close()

def test_multicrop_delay_arms_only_after_final_crop():
    from core.live.live_translation import WindowCrop
    screen, models = Screen(), Models()
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open, post_translation_delay_ms=100,
        frame_crops=((WindowCrop(0, 0, .5, 1), 'dialogue', ''),
                     (WindowCrop(.5, 0, 1, 1), 'dialogue', '')),
    )
    try:
        session.start(REGION)
        deadline = time.monotonic() + 3
        update = None
        while update is None and time.monotonic() < deadline:
            update = session.poll()
            time.sleep(.005)
        assert update and len(update.lines) == 2 and update.render_id is not None
        assert models.ocr_values == [1, 1]
        screen.show(3)
        assert screen.wait_for_captures(3)
        time.sleep(.15)
        assert models.ocr_values == [1, 1]
        session.acknowledge_render(update.render_id)
        deadline = time.monotonic() + 3
        while len(models.ocr_values) < 4 and time.monotonic() < deadline:
            time.sleep(.005)
        assert models.ocr_values == [1, 1, 3, 3]
    finally:
        session.close()

def test_configure_history_truncates_and_crop_change_clears_context():
    from core.live.live_translation import WindowCrop
    screen = Screen()
    class ContextModels(Models):
        def __init__(self):
            super().__init__()
            self.contexts = []
        def translate_contextual(self, text, **context):
            self.contexts.append(context['history'])
            return 'VI ' + text
    models = ContextModels()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open, group_dialogue=True, history_turns=2)
    def once(value):
        screen.show(value)
        request = session.request_once(REGION)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update and update.request_id == request:
                return
            time.sleep(.005)
        raise AssertionError('one-shot did not complete')
    try:
        models.text.update({2: 'Second line', 4: 'Fourth line'})
        once(1)
        once(2)
        session.configure_live(frame_crop=None, frame_crops=(), history_turns=1, post_translation_delay_ms=0)
        once(3)
        assert models.contexts[-1] == (('', 'Second line', 'VI Second line'),)
        session.configure_live(frame_crop=WindowCrop(0, 0, .5, 1), frame_crops=(), history_turns=1, post_translation_delay_ms=0)
        once(4)
        assert models.contexts[-1] == ()
    finally:
        session.close()

def test_hot_history_change_and_context_preserving_resume_do_not_duplicate_dialogue():
    screen = Screen()
    class ContextModels(Models):
        def __init__(self):
            super().__init__()
            self.contexts = []
        def translate_contextual(self, text, **context):
            self.contexts.append((text, context['history']))
            return 'VI ' + text
    models = ContextModels()
    models.text.update({2: 'Second line', 3: 'Third line'})
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open, group_dialogue=True, history_turns=2)
    def wait_update(text):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update and any(line.source == text for line in update.lines):
                return update
            time.sleep(.005)
        raise AssertionError('missing ' + text)
    try:
        session.start(REGION)
        wait_update('First line')
        screen.show(2)
        wait_update('Second line')
        session.configure_live(frame_crop=None, frame_crops=(), history_turns=1, post_translation_delay_ms=0)
        wait_update('Second line')
        session.stop(reset_context=False)
        session.start(REGION, reset_context=False)
        wait_update('Second line')
        screen.show(3)
        wait_update('Third line')
        assert models.contexts == [
            ('First line', ()),
            ('Second line', (('', 'First line', 'VI First line'),)),
            ('Third line', (('', 'Second line', 'VI Second line'),)),
        ]
    finally:
        session.close()


def test_duplicate_render_ack_does_not_extend_delay():
    screen, models = Screen(), Models()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open, post_translation_delay_ms=300)
    try:
        session.start(REGION)
        deadline = time.monotonic() + 3
        update = None
        while update is None and time.monotonic() < deadline:
            update = session.poll()
            time.sleep(.005)
        assert update and update.render_id is not None
        screen.show(3)
        assert screen.wait_for_captures(3)
        session.acknowledge_render(update.render_id)
        time.sleep(.22)
        session.acknowledge_render(update.render_id)
        deadline = time.monotonic() + .2
        while len(models.ocr_values) < 2 and time.monotonic() < deadline:
            time.sleep(.005)
        assert models.ocr_values == [1, 3]
    finally:
        session.close()

@pytest.mark.parametrize('history,delay', [(0, 100), (2, 0)])
def test_configure_preserves_completed_unpolled_once(history, delay):
    screen, models = Screen(), Models()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open)
    try:
        request = session.request_once(REGION)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with session._state:
                ready = session._update is not None
            if ready:
                break
            time.sleep(.005)
        assert ready
        session.configure_live(frame_crop=None, frame_crops=(), history_turns=history, post_translation_delay_ms=delay)
        update = session.poll()
        assert update is not None and update.request_id == request
    finally:
        session.close()

@pytest.mark.parametrize(("initial_history", "saved_history"), [(2, 1), (0, 1), (2, 0)])
def test_saving_history_reprocesses_the_original_one_shot_frame(initial_history, saved_history):
    class SplitScreen(Screen):
        def grab(self, region):
            frame = super().grab(region)
            frame[:, :2] = 9
            return frame

    class ContextModels(Models):
        def translate(self, texts):
            return ['VI without history: ' + text for text in texts]

        def translate_contextual(self, text, **context):
            return 'VI with history: ' + text

    screen, models = SplitScreen(), ContextModels()
    crop = live_translation.WindowCrop(.5, 0, 1, 1)
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open, frame_crop=crop,
        group_dialogue=True, history_turns=initial_history,
    )
    models.resume.clear()
    try:
        request = session.request_once(REGION)
        assert request is not None and models.entered.wait(3)
        screen.show(3)
        session.configure_live(
            frame_crop=crop, frame_crops=(), history_turns=saved_history, post_translation_delay_ms=0,
        )
        models.resume.set()

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert update.error is None and update.request_id == request
                assert [line.source for line in update.lines] == ['First line']
                mode = 'with history' if saved_history else 'without history'
                assert [line.translation for line in update.lines] == [f'VI {mode}: First line']
                assert models.ocr_values == [1, 1]
                assert len(screen.timestamps) == 1
                return
            time.sleep(.005)
        raise AssertionError('one-shot did not complete')
    finally:
        models.resume.set()
        session.close()


def test_saving_history_does_not_discard_a_one_shot_capture_in_progress():
    captured, release = threading.Event(), threading.Event()

    class BlockingScreen(Screen):
        def grab(self, region):
            frame = super().grab(region)
            captured.set()
            assert release.wait(3)
            return frame

    screen, models = BlockingScreen(), Models()
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open, history_turns=2,
    )
    try:
        request = session.request_once(REGION)
        assert request is not None and captured.wait(3)
        screen.show(3)
        session.configure_live(
            frame_crop=None, frame_crops=(), history_turns=1, post_translation_delay_ms=0,
        )
        release.set()

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert update.error is None and update.request_id == request
                assert [line.source for line in update.lines] == ['First line']
                assert models.ocr_values == [1]
                assert len(screen.timestamps) == 1
                return
            time.sleep(.005)
        raise AssertionError('one-shot did not complete')
    finally:
        release.set()
        session.close()


def test_clear_stays_hidden_after_hot_configuration_on_unchanged_frame():
    screen = Screen()
    class ContextModels(Models):
        def translate_contextual(self, text, **context):
            return 'VI ' + text
    models = ContextModels()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open, group_dialogue=True, history_turns=2)
    try:
        session.start(REGION)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and session.poll() is None:
            time.sleep(.005)
        session.clear()
        session.clear_context()
        assert session.poll().lines == ()
        session.configure_live(frame_crop=None, frame_crops=(), history_turns=1, post_translation_delay_ms=0)
        assert screen.wait_for_captures(1, 3)
        time.sleep(.15)
        assert session.poll() is None
        screen.show(3)
        deadline = time.monotonic() + 3
        update = None
        while time.monotonic() < deadline:
            update = session.poll()
            if update and update.lines:
                break
            time.sleep(.005)
        assert update and update.lines[0].source == 'Third line'
    finally:
        session.close()

def test_clear_remains_hidden_when_only_outside_crops_changes():
    from core.live.live_translation import WindowCrop
    from contextlib import nullcontext
    class Capture:
        outside = 0
        dialogue = 1
        def grab(self, region):
            frame = np.full((3, 4, 3), self.outside, dtype=np.uint8)
            frame[:, :2] = self.dialogue
            return frame
    capture, models = Capture(), Models()
    session = LiveTranslationSession(
        lambda: models, capture_factory=lambda: nullcontext(capture), group_dialogue=True,
        frame_crops=((WindowCrop(0, 0, .5, 1), 'dialogue', ''),), history_turns=2,
    )
    models.translate_contextual = lambda text, **context: 'VI ' + text
    try:
        session.start(REGION)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and session.poll() is None:
            time.sleep(.005)
        session.clear()
        assert session.poll().lines == ()
        capture.outside = 2
        time.sleep(.2)
        assert session.poll() is None
        capture.dialogue = 3
        deadline = time.monotonic() + 3
        update = None
        while time.monotonic() < deadline:
            update = session.poll()
            if update and update.lines:
                break
            time.sleep(.005)
        assert update and update.lines[0].source == 'Third line'
    finally:
        session.close()


@pytest.mark.parametrize(
    ("once", "delay", "newer_frame"),
    [(False, 0, False), (False, 20, False), (False, 20, True), (True, 20, False)],
)
def test_clear_context_retries_in_flight_crops_with_empty_history(once, delay, newer_frame):
    entered, release = threading.Event(), threading.Event()

    class ContextModels(Models):
        def __init__(self):
            super().__init__()
            self.calls = []
            self.text[2] = "Second line"

        def translate_contextual(self, text, *, role, rules, speaker, history):
            self.calls.append((text, rules, tuple(source for _, source, _ in history)))
            if text == "Second line" and rules == "left" and not entered.is_set():
                entered.set()
                assert release.wait(3)
            return f"{len(history)} turns: {text}"

    screen, models = Screen(), ContextModels()
    crops = (
        (live_translation.WindowCrop(0, 0, .5, 1), "dialogue", "left"),
        (live_translation.WindowCrop(.5, 0, 1, 1), "dialogue", "right"),
    )
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open, group_dialogue=True,
        frame_crops=crops, history_turns=4, post_translation_delay_ms=delay,
    )

    def wait_update(source, expected_translations):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert update.error is None
                for index, line in enumerate(update.lines):
                    if line.source == source:
                        assert line.translation == expected_translations[index]
                if tuple(line.source for line in update.lines) == (source, source):
                    return update
            time.sleep(.005)
        raise AssertionError("Translation did not finish")

    try:
        if once:
            first_request = session.request_once(REGION)
        else:
            first_request = None
            session.start(REGION)
        baseline = wait_update("First line", ["0 turns: First line", "1 turns: First line"])
        assert baseline.request_id == first_request
        if baseline.render_id is not None:
            session.acknowledge_render(baseline.render_id)

        screen.show(2)
        request = session.request_once(REGION) if once else None
        assert entered.wait(3)
        assert models.calls[-1] == ("Second line", "left", ("First line", "First line"))
        if once:
            screen.show(3)
        else:
            session.move(OTHER_REGION)
            if newer_frame:
                screen.show(3)
                assert screen.wait_for_captures(3)
        session.clear_context()
        assert session.poll() is None
        release.set()

        source = "Third line" if newer_frame else "Second line"
        update = wait_update(source, [f"0 turns: {source}", f"1 turns: {source}"])
        assert update.request_id == request
        assert update.region == (REGION if once else OTHER_REGION)
        assert models.calls[3:] == [
            (source, "left", ()),
            (source, "right", (source,)),
        ]
        assert (update.render_id is not None) == (not once and delay > 0)
    finally:
        release.set()
        session.close()


def test_clear_context_drops_an_unpolled_live_update_and_its_render_gate():
    feed = DialogueFeed()
    session = LiveTranslationSession(
        lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=2,
        post_translation_delay_ms=20,
    )
    try:
        session.start(REGION)
        baseline = feed.wait_for_update(session, "How was your day?")
        session.acknowledge_render(baseline.render_id)
        feed.sources[2] = "Next line"
        feed.show(2)
        deadline = time.monotonic() + 3
        stale_render_id = None
        while stale_render_id is None and time.monotonic() < deadline:
            with session._state:
                if session._update is not None:
                    stale_render_id = session._update.render_id
            time.sleep(.005)
        assert stale_render_id is not None
        session.clear_context()

        refreshed = feed.wait_for_update(session, "Next line")
        assert feed.calls[-1] == ("Next line", ())
        assert refreshed.render_id is not None and refreshed.render_id != stale_render_id
    finally:
        session.close()


def test_idle_context_clear_does_not_put_unchanged_dialogue_back_in_history():
    class TwoCropFeed(DialogueFeed):
        def grab(self, region):
            frame = super().grab(region)
            frame[:, :2] = 1
            return frame

    feed = TwoCropFeed()
    feed.sources.update({2: "Current topic", 3: "New topic"})
    session = LiveTranslationSession(
        lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=4,
        frame_crops=(
            (live_translation.WindowCrop(0, 0, .5, 1), "dialogue", ""),
            (live_translation.WindowCrop(.5, 0, 1, 1), "dialogue", ""),
        ),
        post_translation_delay_ms=20,
    )

    def wait_right(source):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                assert tuple(line.source for line in update.lines) == ("How was your day?", source)
                return update
            time.sleep(.005)
        raise AssertionError(f"Missing translation for {source!r}")

    try:
        feed.show(2)
        session.start(REGION)
        baseline = wait_right("Current topic")
        session.acknowledge_render(baseline.render_id)
        session.clear_context()
        assert session.poll() is None
        feed.show(3)
        wait_right("New topic")
        assert feed.calls == [
            ("How was your day?", ()),
            ("Current topic", ("How was your day?",)),
            ("New topic", ()),
        ]
    finally:
        session.close()


def test_context_clear_keeps_a_completed_unpolled_one_shot():
    feed = DialogueFeed()
    session = LiveTranslationSession(
        lambda: feed, capture_factory=feed.open, group_dialogue=True, history_turns=2,
    )
    try:
        request = session.request_once(REGION)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with session._state:
                if session._update is not None:
                    break
            time.sleep(.005)
        session.clear_context()
        completed = session.poll()
        assert completed is not None and completed.request_id == request
        assert [line.source for line in completed.lines] == ["How was your day?"]
    finally:
        session.close()


def _paint_outlined_glyphs(frame: np.ndarray, left: int, top: int, count: int = 4) -> None:
    """Paint crisp bright glyph strokes with a 1px dark outline starting at (left, top)."""
    for idx in range(count):
        gx = left + idx * 18
        gy = top
        frame[gy - 1:gy + 15, gx - 1:gx + 4] = 10
        frame[gy - 1:gy + 15, gx + 9:gx + 14] = 10
        frame[gy - 1:gy + 4, gx - 1:gx + 14] = 10
        frame[gy:gy + 14, gx:gx + 3] = 245
        frame[gy:gy + 14, gx + 10:gx + 13] = 245
        frame[gy:gy + 3, gx:gx + 13] = 245


def _animated_bg_frame(height: int, width: int, phase: int) -> np.ndarray:
    yy, xx = np.ogrid[:height, :width]
    wave = np.sin((xx + yy + phase) * (2.0 * np.pi / 24.0))
    base = (120.0 + 85.0 * wave).astype(np.uint8)
    return np.stack((base, base, base), axis=2)


def test_frame_changed_significantly_and_control_actions_cancel_inflight_outside_lock():
    from core.translation.live_models import LiveRequestCancelled
    from core.live.live_translation import LiveUpdate, WindowCrop

    assert LiveUpdate(REGION, ()).is_partial is False
    assert not hasattr(LiveTranslationSession, "_frame_changed_significantly")

    region = (0, 0, 128, 64)
    box_a = (16, 18, 92, 36)
    box_b = (16, 40, 92, 58)
    session_holder = []

    class AnimatedDialogScreen:
        def __init__(self):
            self.lock = threading.Condition()
            self.mode = "line_a"
            self.animate_bg = False
            self.captures = 0

        @contextmanager
        def open(self):
            yield self

        def grab(self, _region):
            with self.lock:
                self.captures += 1
                phase = self.captures * 9 if self.animate_bg else 0
                mode = self.mode
                self.lock.notify_all()
            img = _animated_bg_frame(64, 128, phase)
            if mode == "line_a":
                img[0, 0] = 1
                _paint_outlined_glyphs(img, 20, 20, count=4)
            elif mode == "line_b":
                img[0, 0] = 2
                _paint_outlined_glyphs(img, 20, 42, count=4)
            elif mode == "line_c":
                img[0, 0] = 3
                _paint_outlined_glyphs(img, 20, 20, count=4)
            return img

        def set_state(self, mode: str, *, animate_bg: bool = False) -> int:
            with self.lock:
                self.mode = mode
                self.animate_bg = animate_bg
                return self.captures

        def wait_captures(self, target: int) -> None:
            with self.lock:
                assert self.lock.wait_for(lambda: self.captures >= target, timeout=3)

    class CancellableModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.entered_translate = threading.Event()
            self.cancel_event = threading.Event()
            self.block_text = "First line"
            self.cancel_calls = 0
            self.lock_held = False
            self.closed_count = 0

        def ocr(self, frame):
            marker = int(frame[0, 0, 0])
            if marker == 1:
                return [(box_a, "First line")]
            if marker == 2:
                return [(box_b, "Second line")]
            if marker == 3:
                return [(box_a, "Third line")]
            return []

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            if text == self.block_text and not self.cancel_event.is_set():
                self.entered_translate.set()
                assert self.cancel_event.wait(3)
                raise LiveRequestCancelled("cancelled")
            return f"VI {text} ({len(history)})"

        def cancel(self):
            s = session_holder[0]
            self.lock_held = s._state._is_owned()
            self.cancel_calls += 1
            self.cancel_event.set()

        def close(self):
            self.closed_count += 1
            super().close()

    screen, models = AnimatedDialogScreen(), CancellableModels()
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open, capture_fps=60,
        frame_crop=WindowCrop(0, 0, 1, 1), group_dialogue=True, history_turns=2,
    )
    session_holder.append(session)
    try:
        session.start(region)
        assert models.entered_translate.wait(3)

        # (a) Animated background changes inside the crop while text strokes stay in place do NOT cancel.
        start_caps = screen.set_state("line_a", animate_bg=True)
        screen.wait_captures(start_caps + 10)
        time.sleep(0.18)
        assert models.cancel_calls == 0

        # (b) Replacing/clearing text strokes across >= 2 checks >= 80 ms apart warm-cancels outside _state.
        screen.set_state("line_b", animate_bg=False)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and not update.is_partial and update.lines:
                assert update.lines[0].translation == "VI Second line (0)"
                break
            time.sleep(0.005)
        else:
            pytest.fail("Expected warm-cancel and Second line update after text strokes cleared")
        assert models.cancel_calls == 1
        assert not models.lock_held
        assert models.closed_count == 0

        # (c) clear_context() still cancels in-flight translation outside _state without closing warm models.
        models.entered_translate.clear()
        models.cancel_event.clear()
        models.block_text = "Third line"
        screen.set_state("line_c", animate_bg=False)
        assert models.entered_translate.wait(3)
        session.clear_context()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and not update.is_partial and update.lines:
                assert update.lines[0].translation == "VI Third line (0)"
                break
            time.sleep(0.005)
        else:
            pytest.fail("Expected post-cancel update after clear_context")
        assert models.cancel_calls == 2
        assert not models.lock_held
        assert models.closed_count == 0
    finally:
        models.cancel_event.set()
        session.close()


def test_non_contextual_single_crop_stroke_signature_uses_crop_local_coordinates():
    from core.translation.live_models import LiveRequestCancelled
    from core.live.live_translation import WindowCrop

    # Region is 128x96; crop is (32, 48, 128, 96) of size 96x48.
    # Crop-local box (8, 14, 84, 32) shifts to window-relative (40, 62, 116, 80), where y=62..80 > 48!
    # If signature mistakenly used shifted coordinates on the 96x48 cropped frame, signature would be None.
    region = (0, 0, 128, 96)
    crop = WindowCrop(0.25, 0.5, 1.0, 1.0)
    crop_local_box = (8, 14, 84, 32)
    session_holder = []

    class CroppedDialogScreen:
        def __init__(self):
            self.lock = threading.Condition()
            self.mode = "first"
            self.animate_bg = False
            self.captures = 0

        @contextmanager
        def open(self):
            yield self

        def grab(self, _region):
            with self.lock:
                self.captures += 1
                phase = self.captures * 9 if self.animate_bg else 0
                mode = self.mode
                self.lock.notify_all()
            img = _animated_bg_frame(96, 128, phase)
            if mode == "first":
                img[48, 32] = 1
                _paint_outlined_glyphs(img, 32 + 12, 48 + 16, count=4)
            elif mode == "second":
                img[48, 32] = 2
            return img

        def set_state(self, mode: str, *, animate_bg: bool = False) -> int:
            with self.lock:
                self.mode = mode
                self.animate_bg = animate_bg
                return self.captures

        def wait_captures(self, target: int) -> None:
            with self.lock:
                assert self.lock.wait_for(lambda: self.captures >= target, timeout=3)

    class NonContextualCancelModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.entered_translate = threading.Event()
            self.cancel_event = threading.Event()
            self.cancel_calls = 0
            self.lock_held = False
            self.closed_count = 0

        def ocr(self, frame):
            assert frame.shape == (48, 96, 3)
            marker = int(frame[0, 0, 0])
            if marker == 1:
                return [(crop_local_box, "First line")]
            return [((8, 4, 60, 12), "Second line")]

        def translate(self, texts, *, on_partial=None):
            if texts == ["First line"] and not self.cancel_event.is_set():
                self.entered_translate.set()
                assert self.cancel_event.wait(3)
                raise LiveRequestCancelled("cancelled")
            return [f"VI {t}" for t in texts]

        def cancel(self):
            s = session_holder[0]
            self.lock_held = s._state._is_owned()
            self.cancel_calls += 1
            self.cancel_event.set()

        def close(self):
            self.closed_count += 1
            super().close()

    screen, models = CroppedDialogScreen(), NonContextualCancelModels()
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open, capture_fps=60,
        frame_crop=crop, group_dialogue=False, history_turns=0,
    )
    session_holder.append(session)
    try:
        session.start(region)
        assert models.entered_translate.wait(3)

        # Animated background inside crop while glyphs stay at crop-local box does NOT cancel.
        start_caps = screen.set_state("first", animate_bg=True)
        screen.wait_captures(start_caps + 10)
        time.sleep(0.18)
        assert models.cancel_calls == 0

        # Clearing strokes at crop-local box across >= 80 ms warm-cancels outside _state.
        screen.set_state("second", animate_bg=False)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and not update.is_partial and update.lines:
                assert update.lines[0].translation == "VI Second line"
                assert update.lines[0].box == (40, 52, 92, 60)
                break
            time.sleep(0.005)
        else:
            pytest.fail("Expected warm-cancel in non-contextual cropped mode")
        assert models.cancel_calls == 1
        assert not models.lock_held
        assert models.closed_count == 0
    finally:
        models.cancel_event.set()
        session.close()


def test_contextual_ocr_stroke_signature_uses_constituent_member_boxes(monkeypatch):
    from collections import deque

    from core.ocr.live_ocr_gate import TextStrokeSignature

    seen_calls = []
    created_sigs = []
    original_from_boxes = TextStrokeSignature.from_boxes

    def spy_from_boxes(cls, frame, boxes, **kwargs):
        seen_calls.append((frame.shape, list(boxes)))
        sig = original_from_boxes(frame, boxes, **kwargs)
        created_sigs.append(sig)
        return sig

    monkeypatch.setattr(TextStrokeSignature, "from_boxes", classmethod(spy_from_boxes))

    # Full capture frame 300x160; crop offset is (40, 30) with tile 220x80.
    offset = (40, 30)
    frame = np.full((160, 300, 3), 120, dtype=np.uint8)
    # Paint L-shaped 2-line dialogue glyphs: short top line + wide bottom line.
    _paint_outlined_glyphs(frame, offset[0] + 12, offset[1] + 12, count=3)
    _paint_outlined_glyphs(frame, offset[0] + 12, offset[1] + 38, count=9)
    # Paint high-contrast background stripes inside the concave empty upper-right corner of the union box.
    frame[offset[1] + 10:offset[1] + 28, offset[0] + 100:offset[0] + 195:2] = 250
    frame[offset[1] + 10:offset[1] + 28, offset[0] + 101:offset[0] + 195:2] = 10
    tile = frame[offset[1]:offset[1] + 80, offset[0]:offset[0] + 220]

    line1_box = (10, 10, 76, 28)
    line2_box = (10, 36, 196, 54)

    class GroupedModels(Models):
        def ocr(self, img):
            return [(line1_box, "だって――"), (line2_box, "一緒の風を、感じた方だから。")]

        def translate_contextual(self, text, *, role, rules, speaker, history):
            return f"VI:{text}"

    models = GroupedModels()
    session = LiveTranslationSession(lambda: models, group_dialogue=True, history_turns=2)
    try:
        # 1. With capture_frame: member boxes are offset by (left, top).
        lines, _ = session._translate_crop(
            models, tile, 0, "dialogue", "", "", deque(maxlen=2), (), offset,
            OrderedDict(), None, capture_frame=frame,
        )
        assert [line.box for line in lines] == [(50, 40, 236, 84)]
        assert seen_calls == [(
            frame.shape,
            [(50, 40, 116, 58), (50, 66, 236, 84)],
        )]
        assert created_sigs[0] is not None
        # Mutating the concave empty upper-right corner must leave recall intact (1.0).
        mutated = frame.copy()
        mutated[offset[1] + 10:offset[1] + 28, offset[0] + 100:offset[0] + 195] = 120
        assert created_sigs[0].recall(mutated) == 1.0

        # 2. Without capture_frame (tile fallback): member boxes remain tile-relative.
        seen_calls.clear()
        created_sigs.clear()
        session._translate_crop(
            models, tile, 0, "dialogue", "", "", deque(maxlen=2), (), offset,
            OrderedDict(), None, capture_frame=None,
        )
        assert seen_calls == [(tile.shape, [line1_box, line2_box])]
        assert created_sigs[0] is not None

        # 3. Mismatched member_boxes length falls back cleanly to [box].
        seen_calls.clear()
        session._translate_ocr_lines(
            models,
            [((10, 10, 196, 54), "一行目"), ((10, 56, 196, 74), "二行目")],
            0, "dialogue", "", "", deque(maxlen=2), (), offset, OrderedDict(), None,
            tile=tile, capture_frame=frame, member_boxes=[[line1_box]],
        )
        assert seen_calls == [
            (frame.shape, [(50, 40, 236, 84)]),
            (frame.shape, [(50, 86, 236, 104)]),
        ]
    finally:
        session.close()


@pytest.mark.parametrize("restart_mode", ["start_reset", "start_keep_context", "request_once"])
def test_restart_syncs_dictionary_edited_while_stopped_and_clears_confirmed_speaker_cache(restart_mode):
    from contextlib import nullcontext
    from core.game.live_game_dictionary import GameDictionary, GameTerm
    from core.live.live_translation import WindowCrop

    class DictScene:
        def __init__(self):
            self.calls = []
            self.dialogue_val = 21

        def grab(self, region):
            frame = np.empty((region[3], region[2], 3), dtype=np.uint8)
            frame[:, :40] = 20
            frame[:, 40:] = self.dialogue_val
            return frame

        def ocr(self, frame):
            val = int(frame[0, 0, 0])
            if val == 20:
                return [((2, 2, 25, 11), "アリス")]
            return [((2, 18, 33, 29), "First line" if val == 21 else "Second line")]

        def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
            self.calls.append((role, text, speaker, glossary))
            if role == "speaker":
                return "Alice"
            return f"{speaker or '?'} · {text}"

        def close(self):
            pass

    scene = DictScene()
    dictionary = GameDictionary()
    crops = (
        (WindowCrop(0, 0, .5, 1), "speaker", "Names"),
        (WindowCrop(.5, 0, 1, 1), "dialogue", "Dialogue"),
    )
    region = (50, 60, 80, 40)
    session = LiveTranslationSession(
        lambda: scene,
        capture_factory=lambda: nullcontext(scene),
        group_dialogue=True,
        frame_crops=crops,
        history_turns=2,
        game_dictionary=dictionary,
    )

    def wait_update(expected_request=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and (expected_request is None or update.request_id == expected_request):
                assert update.error is None
                return update
            time.sleep(0.005)
        pytest.fail("Expected live update did not arrive after restarting with edited dictionary")

    try:
        # Warm up session and populate speaker cache ("アリス" -> "Alice").
        if restart_mode == "request_once":
            first = wait_update(session.request_once(region))
        else:
            session.start(region)
            first = wait_update()
            session.stop(reset_context=(restart_mode == "start_reset"))
        assert [line.translation for line in first.lines] == ["Alice", "Alice · First line"]

        # Mutate dictionary while stopped WITHOUT calling refresh_game_dictionary().
        dictionary.replace((
            GameTerm("アリス", "Arisu", "speaker"),
            GameTerm("First", "Đầu tiên", "dialogue"),
        ))

        if restart_mode == "request_once":
            restarted = wait_update(session.request_once(region))
        elif restart_mode == "start_keep_context":
            session.start(region, reset_context=False)
            restarted = wait_update()
        else:
            session.start(region, reset_context=True)
            restarted = wait_update()

        assert [line.translation for line in restarted.lines] == ["Arisu", "Arisu · First line"]
        assert scene.calls[-1] == ("dialogue", "First line", "Arisu", (("First", "Đầu tiên"),))
    finally:
        session.close()


@pytest.mark.parametrize("restart_mode", ["start_reset", "start_keep_context", "request_once"])
def test_restart_syncs_script_edited_while_stopped(restart_mode):
    from contextlib import nullcontext
    from core.game.live_game_script import GameScript, ScriptEntry

    class ScriptScene:
        def grab(self, region):
            return np.full((region[3], region[2], 3), 30, dtype=np.uint8)

        def ocr(self, frame):
            return [((2, 2, 30, 12), "おはよう")]

        def translate_contextual(self, text, *, role, rules, speaker, history):
            return f"MODEL:{text}"

        def close(self):
            pass

    scene = ScriptScene()
    script = GameScript()
    script.replace((ScriptEntry("おはよう", "Chào buổi sáng v1"),))
    region = (10, 20, 64, 32)
    session = LiveTranslationSession(
        lambda: scene,
        capture_factory=lambda: nullcontext(scene),
        group_dialogue=True,
        history_turns=2,
        game_script=script,
    )

    def wait_update(expected_request=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and (expected_request is None or update.request_id == expected_request):
                assert update.error is None
                return update
            time.sleep(0.005)
        pytest.fail("Expected live update did not arrive after restarting with edited script")

    try:
        if restart_mode == "request_once":
            first = wait_update(session.request_once(region))
        else:
            session.start(region)
            first = wait_update()
            session.stop(reset_context=(restart_mode == "start_reset"))
        assert first.lines[0].translation == "Chào buổi sáng v1"

        # Mutate script while stopped WITHOUT calling refresh_game_script().
        script.replace((ScriptEntry("おはよう", "Chào buổi sáng v2"),))

        if restart_mode == "request_once":
            restarted = wait_update(session.request_once(region))
        elif restart_mode == "start_keep_context":
            session.start(region, reset_context=False)
            restarted = wait_update()
        else:
            session.start(region, reset_context=True)
            restarted = wait_update()

        assert restarted.lines[0].translation == "Chào buổi sáng v2"
    finally:
        session.close()


@pytest.mark.parametrize("history_turns", [2, 0])
def test_configure_temperature_updates_models_clears_dialogue_caches_and_keeps_speaker_cache(history_turns):
    from contextlib import nullcontext
    from core.live.live_translation import WindowCrop

    class TempScene:
        def __init__(self):
            self.temp = 0.0
            self.closed = 0
            self.speaker_calls = 0
            self.dialogue_calls = []

        def set_qwen_temperature(self, temperature: float) -> None:
            self.temp = temperature

        def grab(self, region):
            return np.full((region[3], region[2], 3), 42, dtype=np.uint8)

        def ocr(self, frame):
            if frame.shape[0] <= 12:
                return [((1, 1, 20, 10), "アリス")]
            return [((2, 2, 50, 16), "おはようございます")]

        def translate_contextual(self, text, *, role, rules, speaker, history):
            if role == "speaker":
                self.speaker_calls += 1
                return "Arisu"
            self.dialogue_calls.append((self.temp, text, speaker, tuple(history)))
            return f"t={self.temp}:{text}"

        def translate(self, texts):
            self.dialogue_calls.append((self.temp, tuple(texts)))
            return [f"t={self.temp}:{t}" for t in texts]

        def close(self):
            self.closed += 1

    scene = TempScene()
    region = (0, 0, 80, 40)
    crops = (
        (
            (WindowCrop(0.0, 0.0, 1.0, 0.25), "speaker", ""),
            (WindowCrop(0.0, 0.25, 1.0, 1.0), "dialogue", ""),
        )
        if history_turns > 0
        else ()
    )
    session = LiveTranslationSession(
        lambda: scene,
        capture_factory=lambda: nullcontext(scene),
        group_dialogue=True,
        frame_crops=crops,
        history_turns=history_turns,
    )

    def wait_update(expected_request=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and (expected_request is None or update.request_id == expected_request):
                assert update.error is None
                return update
            time.sleep(0.005)
        pytest.fail("Timed out waiting for live update after temperature change")

    try:
        # 1. Active live session hot-retranslates current frame and preserves speaker cache.
        session.start(region)
        first = wait_update()
        assert any("t=0.0:おはようございます" == line.translation for line in first.lines)
        if history_turns > 0:
            assert scene.speaker_calls == 1

        session.configure_temperature(0.7)
        updated = wait_update()
        assert any("t=0.7:おはようございます" == line.translation for line in updated.lines)
        assert scene.closed == 0
        if history_turns > 0:
            assert scene.speaker_calls == 1
            # Re-translating the same frame must not feed its own stale 0.0 turn as prior history.
            assert scene.dialogue_calls[-1][3] == ()

        # 2. Stopped warm session (Translate once) clears cache and uses new temperature on next request_once
        # without feeding the same frame's stale prior-temperature translation as history.
        session.stop(reset_context=False)
        session.configure_temperature(1.2)
        once = wait_update(session.request_once(region))
        assert any("t=1.2:おはようございます" == line.translation for line in once.lines)
        assert scene.closed == 0
        if history_turns > 0:
            assert scene.dialogue_calls[-1][3] == ()

        # 3. Repeated request_once -> configure_temperature -> request_once on the same static frame
        # also rolls back history_frame so the 1.2 translation is not fed into the 1.4 call's history.
        session.configure_temperature(1.4)
        once2 = wait_update(session.request_once(region))
        assert any("t=1.4:おはようございます" == line.translation for line in once2.lines)
        if history_turns > 0:
            assert scene.dialogue_calls[-1][3] == ()
    finally:
        session.close()


def test_configure_temperature_followed_by_configure_live_preserves_same_frame_history_rollback():
    from contextlib import nullcontext
    from core.live.live_translation import WindowCrop

    ocr_entered = threading.Event()
    release_ocr = threading.Event()

    class SupersedeScene:
        def __init__(self):
            self.temp = 0.0
            self.block_next_ocr = False
            self.dialogue_calls = []

        def set_qwen_temperature(self, temperature: float) -> None:
            self.temp = temperature

        def grab(self, region):
            return np.full((region[3], region[2], 3), 77, dtype=np.uint8)

        def ocr(self, frame):
            if self.block_next_ocr:
                self.block_next_ocr = False
                ocr_entered.set()
                release_ocr.wait(2)
            return [((2, 2, 50, 16), "おはようございます")]

        def translate_contextual(self, text, *, role, rules, speaker, history):
            self.dialogue_calls.append((self.temp, text, tuple(history)))
            return f"t={self.temp}:{text}"

        def close(self):
            pass

    scene = SupersedeScene()
    region = (0, 0, 80, 40)
    crops = ((WindowCrop(0.0, 0.0, 1.0, 1.0), "dialogue", ""),)
    session = LiveTranslationSession(
        lambda: scene,
        capture_factory=lambda: nullcontext(scene),
        group_dialogue=True,
        frame_crops=crops,
        history_turns=2,
    )

    def wait_matching(prefix: str):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and any(line.translation.startswith(prefix) for line in update.lines):
                return update
            time.sleep(0.005)
        pytest.fail(f"Timed out waiting for update starting with {prefix!r}")

    try:
        session.start(region)
        wait_matching("t=0.0:")
        assert scene.dialogue_calls[-1] == (0.0, "おはようございます", ())

        # Simulate _apply_ocr_settings calling configure_temperature then configure_live while first retranslate is in OCR.
        scene.block_next_ocr = True
        session.configure_temperature(0.8)
        assert ocr_entered.wait(2)
        session.configure_live(
            frame_crop=None, frame_crops=crops, history_turns=5, post_translation_delay_ms=0,
        )
        release_ocr.set()

        wait_matching("t=0.8:")
        assert scene.dialogue_calls[-1] == (0.8, "おはようございます", ())
    finally:
        release_ocr.set()
        session.close()


def test_contextual_union_capture_crop_box_remaps_coordinates_and_invokes_on_update():
    from contextlib import nullcontext
    from threading import Event
    from core.live.live_translation import LiveTranslationSession, WindowCrop

    region = (0, 0, 200, 100)
    speaker_crop = WindowCrop(0.1, 0.2, 0.3, 0.4)   # (20, 20, 60, 40)
    dialogue_crop = WindowCrop(0.2, 0.6, 0.8, 0.9)  # (40, 60, 160, 90)
    # Union box: (20, 20, 160, 90) -> width=140, height=70
    full_frame = np.zeros((100, 200, 3), dtype=np.uint8)
    full_frame[20:40, 20:60] = 50
    full_frame[60:90, 40:160] = 120
    captured_crop_boxes = []
    wakeup_event = Event()

    class UnionScene:
        def grab(self, _region, *, crop_box=None):
            captured_crop_boxes.append(crop_box)
            if crop_box is None:
                return full_frame.copy()
            x1, y1, x2, y2 = crop_box
            return np.ascontiguousarray(full_frame[y1:y2, x1:x2])

        def ocr(self, tile):
            val = int(tile[0, 0, 0])
            if val == 50:
                return [((2, 2, 20, 12), "アリス")]
            if val == 120:
                return [((5, 5, 80, 20), "おはようございます")]
            return []

        def translate_contextual(self, text, *, role, rules, speaker, history, **kwargs):
            return "Alice" if role == "speaker" else f"[{speaker}] Chào buổi sáng."

        def close(self):
            pass

    scene = UnionScene()
    session = LiveTranslationSession(
        lambda: scene,
        capture_factory=lambda: nullcontext(scene),
        group_dialogue=True,
        frame_crops=((speaker_crop, "speaker", ""), (dialogue_crop, "dialogue", "")),
        history_turns=2,
        on_update=wakeup_event.set,
    )
    try:
        assert session._capture_crop_box((200, 100)) == (20, 20, 160, 90)
        session.start(region)
        deadline = time.monotonic() + 3
        final_lines = ()
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None and len(update.lines) == 2:
                final_lines = update.lines
                break
            time.sleep(0.01)
        assert wakeup_event.is_set()
        assert captured_crop_boxes and all(box == (20, 20, 160, 90) for box in captured_crop_boxes)
        assert len(final_lines) == 2
        # Coordinates must be mapped back to full region space!
        assert final_lines[0].box == (22, 22, 40, 32)
        assert final_lines[0].translation == "Alice"
        assert final_lines[1].box == (45, 65, 120, 80)
        assert final_lines[1].translation == "[Alice] Chào buổi sáng."
    finally:
        session.close()


def test_window_frames_event_wakes_capture_immediately():
    from threading import Thread
    from types import SimpleNamespace
    from core.window_capture import _WindowFrames

    frames = _WindowFrames()
    assert frames.wait_for_frame(0.005) is False

    def deliver():
        time.sleep(0.015)
        buf = np.zeros((10, 20, 4), dtype=np.uint8)
        frames.on_frame_arrived(SimpleNamespace(frame_buffer=buf), None)

    t0 = time.perf_counter()
    Thread(target=deliver, daemon=True).start()
    assert frames.wait_for_frame(0.5) is True
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 250
    grabbed = frames.grab((0, 0, 20, 10))
    assert grabbed is not None and grabbed.shape == (10, 20, 3)
    assert frames.wait_for_frame(0.005) is False


def test_ocr_publishes_speed_and_latency_for_direct_and_pivot_modes():
    from contextlib import nullcontext

    region = (0, 0, 120, 60)
    frame = np.full((60, 120, 3), 240, dtype=np.uint8)
    frame[15:40, 15:105] = 20

    class DirectScene:
        def __init__(self):
            self.last_token_count = 42
            self.last_tokens_per_second = 48.6
            self.last_latency_ms = 365.0

        def grab(self, _region, **_kwargs):
            return frame.copy()

        def ocr(self, _tile):
            return [((15, 15, 105, 40), "おはよう")]

        def translate_contextual(self, text, **_kwargs):
            return "Chào buổi sáng"

        def close(self):
            pass

    direct = DirectScene()
    session = LiveTranslationSession(
        lambda: direct,
        capture_factory=lambda: nullcontext(direct),
        group_dialogue=True,
        history_turns=2,
        post_translation_delay_ms=0,
    )
    try:
        session.start(region)
        deadline = time.monotonic() + 3
        got = None
        while time.monotonic() < deadline:
            upd = session.poll()
            if upd is not None and upd.lines and not upd.is_partial:
                got = upd
                break
            time.sleep(0.01)
        assert got is not None
        assert got.tokens_per_second == 48.6
        assert got.latency_ms == 365.0
    finally:
        session.close()

    class PivotScene:
        def __init__(self):
            self.last_token_count = None
            self.last_tokens_per_second = None
            self.last_latency_ms = 142.5

        def grab(self, _region, **_kwargs):
            return frame.copy()

        def ocr(self, _tile):
            return [((15, 15, 105, 40), "ありがとう")]

        def translate(self, texts, **_kwargs):
            return ["Cảm ơn" for _ in texts]

        def close(self):
            pass

    pivot = PivotScene()
    pivot_session = LiveTranslationSession(
        lambda: pivot,
        capture_factory=lambda: nullcontext(pivot),
        group_dialogue=False,
        post_translation_delay_ms=0,
    )
    try:
        pivot_session.start(region)
        deadline = time.monotonic() + 3
        got = None
        while time.monotonic() < deadline:
            upd = pivot_session.poll()
            if upd is not None and upd.lines and not upd.is_partial:
                got = upd
                break
            time.sleep(0.01)
        assert got is not None
        assert got.tokens_per_second is None
        assert got.latency_ms == 142.5
    finally:
        pivot_session.close()





