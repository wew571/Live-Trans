from collections import OrderedDict, deque
from contextlib import contextmanager
import threading
import time

import numpy as np
import pytest

from core.live import live_translation
from core.live.live_translation import LiveTranslationSession, WindowCrop


REGION = (0, 0, 128, 64)


class Screen:
    def __init__(self):
        self.frame = np.full((64, 128, 3), 30, dtype=np.uint8)
        self.condition = threading.Condition()
        self.captures = 0
        self.animate = False

    @contextmanager
    def open(self):
        yield self

    def grab(self, region):
        with self.condition:
            self.captures += 1
            self.condition.notify_all()
            if self.animate:
                return np.full_like(self.frame, 90 if self.captures % 2 else 160)
            return self.frame.copy()

    def show(self, frame):
        with self.condition:
            self.frame = frame.copy()
            return self.captures

    def wait_captures(self, count):
        with self.condition:
            assert self.condition.wait_for(lambda: self.captures >= count, timeout=3)


class Models:
    def __init__(self):
        self.calls = []
        self.texts = {}
        self.batches = []
        self.condition = threading.Condition()

    def ocr(self, frame):
        value = int(frame[0, 0, 0])
        with self.condition:
            self.calls.append(value)
            self.condition.notify_all()
        return [] if value == 200 else [((0, 0, 20, 20), self.texts.get(value, f'Line {value}'))]

    def translate(self, texts):
        self.batches.append(list(texts))
        return [f'VI {text}' for text in texts]

    def close(self):
        pass

    def wait_calls(self, count):
        with self.condition:
            assert self.condition.wait_for(lambda: len(self.calls) >= count, timeout=3)


def wait_update(session, predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        update = session.poll()
        if update and predicate(update):
            return update
        time.sleep(.005)
    raise AssertionError('Expected live update did not arrive')


@pytest.mark.parametrize('multi', [False, True])
def test_light_noise_does_not_trigger_ocr(multi):
    screen, models = Screen(), Models()
    crops = ((WindowCrop(0, 0, .5, 1), 'dialogue', ''),
             (WindowCrop(.5, 0, 1, 1), 'dialogue', '')) if multi else ()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open, frame_crops=crops)
    try:
        session.start(REGION)
        models.wait_calls(2 if multi else 1)
        before = len(models.calls)
        noisy = screen.frame.copy()
        noisy[10, 10] = 31
        count = screen.show(noisy)
        screen.wait_captures(count + 12)
        assert len(models.calls) == before
    finally:
        session.close()


def test_only_changed_crop_is_reprocessed_and_empty_result_clears_it():
    screen, models = Screen(), Models()
    screen.frame[:, 64:] = 90
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        frame_crops=((WindowCrop(0, 0, .5, 1), 'dialogue', ''),
                     (WindowCrop(.5, 0, 1, 1), 'dialogue', '')),
    )
    try:
        session.start(REGION)
        wait_update(session, lambda u: len(u.lines) == 2)
        changed = screen.frame.copy()
        changed[:, :64] = 200
        screen.show(changed)
        update = wait_update(session, lambda u: len(u.lines) == 1 and u.lines[0].source == 'Line 90')
        assert update.lines[0].box == (64, 0, 84, 20)
        assert models.calls == [30, 90, 200]
    finally:
        session.close()


def test_continuously_changing_image_is_processed_with_bounded_delay():
    screen, models = Screen(), Models()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open)
    try:
        session.start(REGION)
        models.wait_calls(1)
        with screen.condition:
            screen.animate = True
            start_count = screen.captures
        started = time.monotonic()
        models.wait_calls(2)
        assert time.monotonic() - started < .6
        assert screen.captures >= start_count + 3
    finally:
        session.close()


def test_one_shot_does_not_wait_for_another_capture():
    screen, models = Screen(), Models()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open, capture_fps=1)
    try:
        started = time.monotonic()
        request_id = session.request_once(REGION)
        update = wait_update(session, lambda u: u.request_id == request_id)
        assert update.lines[0].source == 'Line 30'
        assert time.monotonic() - started < .5
        assert screen.captures == 1
    finally:
        session.close()


def test_normalized_text_reuses_translation_but_one_character_change_does_not():
    screen, models = Screen(), Models()
    models.texts = {30: 'Hello world', 90: 'Hello   world', 160: 'Hello worlds'}
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open)
    try:
        session.start(REGION)
        wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == 'Hello world')
        screen.show(np.full_like(screen.frame, 90))
        wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == 'Hello   world')
        screen.show(np.full_like(screen.frame, 160))
        update = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == 'Hello worlds')
        assert update.lines[0].translation == 'VI Hello worlds'
        assert models.batches == [['Hello world'], ['Hello worlds']]
    finally:
        session.close()


def test_dialogue_waits_for_changed_speaker_before_using_context():
    class AnimatedSpeakerScreen(Screen):
        def grab(self, region):
            with self.condition:
                self.captures += 1
                frame = self.frame.copy()
                if self.animate:
                    frame[:, :64] = 90 if self.captures % 2 else 160
                self.condition.notify_all()
                return frame

    class ContextModels(Models):
        def __init__(self):
            super().__init__()
            self.context_calls = []

        def ocr(self, frame):
            text = {30: 'Old speaker', 60: 'Old dialogue', 90: 'New speaker',
                    160: 'New speaker', 220: 'New dialogue'}[int(frame[0, 0, 0])]
            return [((0, 0, 20, 20), text)]

        def translate_contextual(self, text, **context):
            self.context_calls.append((text, context['speaker'], context['history']))
            return 'VI ' + text

    screen, models = AnimatedSpeakerScreen(), ContextModels()
    screen.frame[:, 64:] = 60
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open, group_dialogue=True, history_turns=3,
        frame_crops=((WindowCrop(0, 0, .5, 1), 'speaker', ''),
                     (WindowCrop(.5, 0, 1, 1), 'dialogue', '')),
    )
    try:
        session.start(REGION)
        wait_update(session, lambda u: len(u.lines) == 2 and u.lines[1].source == 'Old dialogue')
        with screen.condition:
            screen.frame[:, 64:] = 220
            screen.animate = True
        wait_update(session, lambda u: any(line.source == 'New dialogue' for line in u.lines))
        new_calls = [call for call in models.context_calls if call[0] == 'New dialogue']
        assert new_calls
        assert all(speaker == 'VI New speaker' for _, speaker, _ in new_calls)
    finally:
        session.close()


def test_clear_does_not_reveal_single_crop_again_for_light_noise():
    screen, models = Screen(), Models()
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open)
    try:
        session.start(REGION)
        wait_update(session, lambda u: bool(u.lines))
        session.clear()
        wait_update(session, lambda u: not u.lines)
        before = len(models.calls)
        noisy = screen.frame.copy()
        noisy[10, 10] = 31
        count = screen.show(noisy)
        screen.wait_captures(count + 12)
        assert len(models.calls) == before
        assert session.poll() is None
    finally:
        session.close()


@pytest.mark.parametrize('contextual', [False, True])
def test_wgc_static_frame_confirms_stability_when_subsequent_grabs_return_none(contextual):
    class DirtyRectCapture:
        def __init__(self):
            self.condition = threading.Condition()
            self.queue = [np.full((64, 128, 3), 30, dtype=np.uint8)]
            self.grabs = 0

        @contextmanager
        def open(self):
            yield self

        def grab(self, region):
            with self.condition:
                self.grabs += 1
                self.condition.notify_all()
                return self.queue.pop(0) if self.queue else None

        def push(self, value):
            with self.condition:
                self.queue.append(np.full((64, 128, 3), value, dtype=np.uint8))

    capture, models = DirtyRectCapture(), Models()
    crops = ((WindowCrop(0, .5, 1, 1), 'dialogue', ''),) if contextual else ()
    session = LiveTranslationSession(
        lambda: models, capture_factory=capture.open, frame_crops=crops,
    )
    try:
        session.start(REGION)
        first = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == 'Line 30')
        assert first.lines[0].translation == 'VI Line 30'

        started = time.monotonic()
        capture.push(90)
        deadline = started + 0.6
        while time.monotonic() < deadline:
            update = session.poll()
            if update and update.lines and update.lines[0].source == 'Line 90':
                assert update.lines[0].translation == 'VI Line 90'
                assert time.monotonic() - started < 0.6
                return
            time.sleep(0.005)
        raise AssertionError('Static WGC frame2 did not confirm and translate within 0.6s')
    finally:
        session.close()


@pytest.mark.parametrize('use_multi', [True, False])
def test_contextual_background_animation_outside_crop_does_not_wake_analysis(monkeypatch, use_multi):
    class SplitAnimatedScreen(Screen):
        def __init__(self):
            super().__init__()
            self.frame[:32, :] = 0
            self.frame[32:, :] = 30

        def grab(self, region):
            with self.condition:
                self.captures += 1
                frame = self.frame.copy()
                if self.animate:
                    frame[:32, :] = 10 if self.captures % 2 else 200
                self.condition.notify_all()
                return frame

    observe_calls = []
    original_observe = live_translation.CropOcrGate.observe

    def spy_observe(self, tile, now):
        observe_calls.append(tile.shape)
        return original_observe(self, tile, now)

    monkeypatch.setattr(live_translation.CropOcrGate, 'observe', spy_observe)

    screen, models = SplitAnimatedScreen(), Models()
    if use_multi:
        session = LiveTranslationSession(
            lambda: models, capture_factory=screen.open,
            frame_crops=((WindowCrop(0, .5, 1, 1), 'dialogue', ''),),
        )
    else:
        session = LiveTranslationSession(
            lambda: models, capture_factory=screen.open,
            frame_crop=WindowCrop(0, .5, 1, 1), history_turns=2,
        )
    try:
        session.start(REGION)
        update = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == 'Line 30')
        assert update.lines[0].box == (0, 32, 20, 52)
        assert len(models.calls) == 1
        assert len(observe_calls) == 1

        with screen.condition:
            screen.animate = True
            start_captures = screen.captures
        screen.wait_captures(start_captures + 10)
        time.sleep(0.05)

        assert len(models.calls) == 1
        assert len(observe_calls) == 1
        assert session.poll() is None
    finally:
        session.close()


def test_non_contextual_single_crop_uses_crop_box_grab_when_supported():
    seen_crop_boxes = []

    class CropAwareCapture:
        @contextmanager
        def open(self):
            yield self

        def grab(self, region, *, crop_box=None):
            seen_crop_boxes.append(crop_box)
            frame = np.full((64, 128, 3), 10, dtype=np.uint8)
            frame[32:64, 64:128] = 30
            if crop_box is not None:
                left, top, right, bottom = crop_box
                return np.ascontiguousarray(frame[top:bottom, left:right])
            return frame

    capture, models = CropAwareCapture(), Models()
    session = LiveTranslationSession(
        lambda: models, capture_factory=capture.open, frame_crop=WindowCrop(.5, .5, 1, 1),
    )
    try:
        session.start(REGION)
        update = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == 'Line 30')
        assert update.lines[0].box == (64, 32, 84, 52)
        assert seen_crop_boxes and all(box == (64, 32, 128, 64) for box in seen_crop_boxes)
    finally:
        session.close()


def test_multi_crop_recoverable_error_resets_only_failing_gate_and_keeps_waiting_for_other_crop():
    from core.translation.live_models import RecoverableLiveModelError

    class StaticWgcCapture:
        def __init__(self):
            self.condition = threading.Condition()
            frame_a = np.full((64, 128, 3), 10, dtype=np.uint8)
            frame_a[:, 64:] = 20
            self.queue = [frame_a]
            self.grabs = 0

        @contextmanager
        def open(self):
            yield self

        def grab(self, region):
            with self.condition:
                self.grabs += 1
                self.condition.notify_all()
                return self.queue.pop(0) if self.queue else None

        def push(self, left_val, right_val):
            frame = np.full((64, 128, 3), left_val, dtype=np.uint8)
            frame[:, 64:] = right_val
            with self.condition:
                self.queue.append(frame)

    class ErroringModels(Models):
        def __init__(self):
            super().__init__()
            self.errored = threading.Event()

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            if value == 30:
                self.errored.set()
                raise RecoverableLiveModelError("Transient bad JSON on crop 1")
            return [((0, 0, 20, 20), f'Line {value}')]

        def translate_contextual(self, text, **context):
            return f'VI {text}'

    capture, models = StaticWgcCapture(), ErroringModels()
    session = LiveTranslationSession(
        lambda: models, capture_factory=capture.open, history_turns=2,
        frame_crops=((WindowCrop(0, 0, .5, 1), 'dialogue', ''),
                     (WindowCrop(.5, 0, 1, 1), 'dialogue', '')),
    )
    try:
        session.start(REGION)
        initial = wait_update(session, lambda u: len(u.lines) == 2)
        assert [line.source for line in initial.lines] == ['Line 10', 'Line 20']

        # Frame B changes crop 1 (right=30) so gate 1 enters waiting_for_sample.
        capture.push(10, 30)
        with capture.condition:
            assert capture.condition.wait_for(lambda: not capture.queue, timeout=3)
        # Wait until gate 1 has observed Frame B before sending Frame C.
        deadline = time.monotonic() + 3
        while not session._waiting_for_ocr_sample and time.monotonic() < deadline:
            time.sleep(0.005)
        assert session._waiting_for_ocr_sample

        # Frame C changes crop 0 (left=40 -> waiting_for_sample) while crop 1 confirms 30 and fails!
        # Static WGC then emits None: crop 0 must STILL finish stability and publish Line 40.
        capture.push(40, 30)
        assert models.errored.wait(3)
        updated = wait_update(session, lambda u: any(line.source == 'Line 40' for line in u.lines))
        assert [line.source for line in updated.lines] == ['Line 40', 'Line 20']

        # Failing crop 1 must also have had its candidate reset (_ready=False), so a single
        # transient frame (right=50) followed immediately by right=20 must NOT trigger OCR for 50.
        capture.push(40, 50)
        with capture.condition:
            assert capture.condition.wait_for(lambda: not capture.queue, timeout=3)
        time.sleep(0.03)
        capture.push(40, 20)
        with capture.condition:
            assert capture.condition.wait_for(lambda: not capture.queue, timeout=3)
        time.sleep(0.05)
        assert 50 not in models.calls
    finally:
        session.close()


def test_flash_and_medium_script_hits_multiline_and_single_line_without_calling_translator():
    from core.game.live_game_script import GameScript, ScriptEntry

    class MultiLineModels(Models):
        def __init__(self):
            super().__init__()
            self.frames_detections = {}

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            return list(self.frames_detections[value])

    script = GameScript()
    script.replace((
        ScriptEntry("もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
        ScriptEntry("メニュー", "Bảng chọn"),
    ))
    screen, models = Screen(), MultiLineModels()
    models.frames_detections = {
        30: [
            ((10, 10, 100, 30), "もっと近くで"),
            ((10, 34, 100, 54), "見てみたい"),
            ((10, 100, 80, 120), "メニュー"),
        ],
        90: [
            ((10, 10, 100, 30), "未知の行"),
            ((10, 34, 100, 54), "メニュー"),
        ],
    }
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        group_dialogue=False, history_turns=0, game_script=script,
    )
    try:
        req1 = session.request_once(REGION)
        update1 = wait_update(session, lambda u: u.request_id == req1)
        assert [(line.box, line.source, line.translation) for line in update1.lines] == [
            ((10, 10, 100, 54), "もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
            ((10, 100, 80, 120), "メニュー", "Bảng chọn"),
        ]
        assert models.batches == []

        screen.show(np.full_like(screen.frame, 90))
        req2 = session.request_once(REGION)
        update2 = wait_update(session, lambda u: u.request_id == req2)
        assert [(line.box, line.source, line.translation) for line in update2.lines] == [
            ((10, 10, 100, 30), "未知の行", "VI 未知の行"),
            ((10, 34, 100, 54), "メニュー", "Bảng chọn"),
        ]
        assert models.batches == [["未知の行"]]

        # refresh_game_script() also replays Flash/Medium one-shot frames without calling translator.
        script.replace((
            ScriptEntry("もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
            ScriptEntry("メニュー", "Bảng chọn"),
            ScriptEntry("未知の行", "Dòng đã biết"),
        ))
        replay_id = session.refresh_game_script()
        assert replay_id == req2
        update3 = wait_update(session, lambda u: u.request_id == replay_id)
        assert [(line.box, line.source, line.translation) for line in update3.lines] == [
            ((10, 10, 100, 30), "未知の行", "Dòng đã biết"),
            ((10, 34, 100, 54), "メニュー", "Bảng chọn"),
        ]
        assert models.batches == [["未知の行"]]
    finally:
        session.close()


def test_qwen_ocr_script_hit_skips_model_and_feeds_history_for_next_line():
    from core.game.live_game_script import GameScript, ScriptEntry

    class ContextModels(Models):
        def __init__(self):
            super().__init__()
            self.context_calls = []

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            return [((10, 10, 100, 30), self.texts[value])]

        def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
            self.context_calls.append((text, history))
            return f"VI {text}"

    script = GameScript()
    script.replace((ScriptEntry("おはよう", "Chào buổi sáng"),))
    screen, models = Screen(), ContextModels()
    models.texts = {30: "おはよう", 90: "元気？", 150: "次は？", 180: "テスト"}
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        group_dialogue=True, history_turns=2, game_script=script,
    )
    try:
        session.start(REGION)
        first = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == "おはよう")
        assert first.lines[0].translation == "Chào buổi sáng"
        assert models.context_calls == []

        screen.show(np.full_like(screen.frame, 90))
        second = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == "元気？")
        assert second.lines[0].translation == "VI 元気？"
        assert models.context_calls == [("元気？", (("", "おはよう", "Chào buổi sáng"),))]

        # Live continuous refresh_game_script updates displayed line without calling Qwen and preserves context.
        script.replace((
            ScriptEntry("おはよう", "Chào buổi sáng"),
            ScriptEntry("元気？", "Khỏe không?"),
        ))
        assert session.refresh_game_script() is None
        refreshed = wait_update(session, lambda u: bool(u.lines) and u.lines[0].translation == "Khỏe không?")
        assert refreshed.lines[0].source == "元気？"
        assert len(models.context_calls) == 1

        screen.show(np.full_like(screen.frame, 150))
        third = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == "次は？")
        assert third.lines[0].translation == "VI 次は？"
        assert models.context_calls[-1] == (
            "次は？",
            (("", "おはよう", "Chào buổi sáng"), ("", "元気？", "Khỏe không?")),
        )
    finally:
        session.close()

    # One-shot refresh_game_script replays completed one-shot frame and returns request_id.
    once_models = ContextModels()
    once_models.texts = {30: "テスト"}
    once_screen = Screen()
    once_script = GameScript()
    once_session = LiveTranslationSession(
        lambda: once_models, capture_factory=once_screen.open,
        group_dialogue=True, history_turns=2, game_script=once_script,
    )
    try:
        req = once_session.request_once(REGION)
        initial = wait_update(once_session, lambda u: u.request_id == req)
        assert initial.lines[0].translation == "VI テスト"
        once_script.replace((ScriptEntry("テスト", "Kiểm tra"),))
        replay_id = once_session.refresh_game_script()
        assert replay_id == req
        replayed = wait_update(once_session, lambda u: u.request_id == replay_id)
        assert replayed.lines[0].translation == "Kiểm tra"
        assert len(once_models.context_calls) == 1
    finally:
        once_session.close()


@pytest.mark.parametrize("history_turns", [0, 2])
def test_qwen_ocr_streams_partials_without_committing_history_or_render_gate(history_turns):
    from core.translation.live_models import LiveRequestCancelled

    class StreamingModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()
            self.cancelled = threading.Event()
            self.context_calls = []

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            return [((0, 0, 40, 20), self.texts[value])]

        def translate(self, texts, *, on_partial=None):
            self.batches.append(list(texts))
            self.started.set()
            if on_partial is not None:
                on_partial(0, "")
                on_partial(0, "Đang")
                on_partial(0, "Đang dịch")
            assert self.release.wait(3)
            if self.cancelled.is_set():
                self.cancelled.clear()
                raise LiveRequestCancelled("cancelled")
            return [f"Hoàn tất {t}" for t in texts]

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.context_calls.append((text, history))
            self.started.set()
            if text == "Line 1" and on_partial is not None:
                on_partial("")
                on_partial("Đang")
                on_partial("Đang dịch")
                assert self.release.wait(3)
            return f"Hoàn tất {text}"

    screen, models = Screen(), StreamingModels()
    models.texts = {30: "Line 1", 90: "Line 2", 150: "Line 3"}
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        group_dialogue=True, history_turns=history_turns, post_translation_delay_ms=120,
    )
    try:
        session.start(REGION)
        assert models.started.wait(3)
        partial = wait_update(session, lambda u: u.is_partial)
        assert partial.is_partial is True
        assert partial.render_id is None
        assert [(l.source, l.translation) for l in partial.lines] == [("Line 1", "Đang dịch")]
        with session._state:
            assert session._render_gate is None

        models.release.set()
        final = wait_update(session, lambda u: not u.is_partial and bool(u.lines))
        assert final.is_partial is False
        assert final.render_id is not None
        assert final.lines[0].translation == "Hoàn tất Line 1"
        session.acknowledge_render(final.render_id)

        screen.show(np.full_like(screen.frame, 90))
        second = wait_update(
            session, lambda u: not u.is_partial and bool(u.lines) and u.lines[0].source == "Line 2",
        )
        assert second.lines[0].translation == "Hoàn tất Line 2"
        if history_turns > 0:
            assert models.context_calls[-1] == ("Line 2", (("", "Line 1", "Hoàn tất Line 1"),))
        else:
            session.acknowledge_render(second.render_id)
            models.cancelled.set()
            models.release.clear()
            models.started.clear()
            screen.show(np.full_like(screen.frame, 150))
            assert models.started.wait(3)
            wait_update(session, lambda u: u.is_partial and u.lines[0].source == "Line 3")
            models.release.set()
            # Cancelled mid-stream must NOT cache partial into cache; stop+restart re-translates cleanly.
            time.sleep(0.05)
            session.stop(reset_context=False)
            session.start(REGION, reset_context=False)
            third = wait_update(
                session, lambda u: not u.is_partial and bool(u.lines) and u.lines[0].source == "Line 3",
            )
            assert third.lines[0].translation == "Hoàn tất Line 3"
            assert models.batches[-1] == ["Line 3"]
    finally:
        models.release.set()
        session.close()


def test_mid_generation_cancel_ignores_tiny_blink_and_cancels_on_dialogue_change():
    from core.translation.live_models import LiveRequestCancelled

    session_holder = []

    class CancelModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.first_entered = threading.Event()
            self.cancel_event = threading.Event()
            self.cancel_calls = 0
            self.lock_held_in_cancel = False
            self.closed = 0
            self.context_calls = []

        def ocr(self, frame):
            # Blink test keeps top-left corner at 30; dialogue change sets whole frame to 90.
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            return [((0, 0, 40, 20), "First" if value == 30 else "Second")]

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.context_calls.append(text)
            if text == "First" and not self.cancel_event.is_set():
                if on_partial is not None:
                    on_partial("Đang...")
                self.first_entered.set()
                assert self.cancel_event.wait(3)
                raise LiveRequestCancelled("cancelled")
            return f"VI {text}"

        def cancel(self):
            # Must NEVER be called while holding session._state (on_partial acquires _state).
            session = session_holder[0]
            self.lock_held_in_cancel = session._state._is_owned()
            self.cancel_calls += 1
            self.cancel_event.set()

        def close(self):
            self.closed += 1

    screen, models = Screen(), CancelModels()
    screen.frame[4:16, 6:36:4] = 240
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        group_dialogue=True, history_turns=2,
    )
    session_holder.append(session)
    try:
        session.start(REGION)
        assert models.first_entered.wait(3)

        # Tiny 4x4 blinking cursor inside 64x128 frame leaves glyph strokes intact -> does not cancel.
        blink = screen.frame.copy()
        blink[20:24, 20:24] = 230
        count = screen.show(blink)
        screen.wait_captures(count + 5)
        assert models.cancel_calls == 0

        # Genuine dialogue change clears prior text strokes -> warm-cancels and keeps models warm.
        dialogue_change = np.full_like(screen.frame, 90)
        screen.show(dialogue_change)
        update = wait_update(
            session, lambda u: not u.is_partial and any(l.source == "Second" for l in u.lines),
        )
        assert update.error is None
        assert update.lines[0].translation == "VI Second"
        assert models.cancel_calls == 1
        assert not models.lock_held_in_cancel
        assert models.closed == 0
    finally:
        models.cancel_event.set()
        session.close()


def test_multicrop_speaker_script_hit_skips_speaker_cache_and_cancel_rolls_back_crop_state():
    from core.game.live_game_script import GameScript, ScriptEntry
    from core.translation.live_models import LiveRequestCancelled

    class MultiCropModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.dialogue_entered = threading.Event()
            self.cancel_event = threading.Event()
            self.context_calls = []

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            mapping = {10: "アリス", 20: "ボブ", 30: "First line", 40: "Cancelled line", 50: "Recovered line"}
            return [((0, 0, 20, 20), mapping[value])]

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.context_calls.append((role, text, speaker, history))
            if text == "Cancelled line" and not self.cancel_event.is_set():
                if on_partial is not None:
                    on_partial("Đang...")
                self.dialogue_entered.set()
                assert self.cancel_event.wait(3)
                raise LiveRequestCancelled("cancelled")
            return f"{speaker or '?'} · {text}"

        def cancel(self):
            self.cancel_event.set()

    script = GameScript()
    script.replace((ScriptEntry("アリス", "AliceScript"), ScriptEntry("ボブ", "BobScript")))
    screen, models = Screen(), MultiCropModels()
    screen.frame[:, :64] = 10
    screen.frame[:, 64:] = 30
    crops = (
        (WindowCrop(0, 0, .5, 1), "speaker", "Names"),
        (WindowCrop(.5, 0, 1, 1), "dialogue", "Dialogue"),
    )
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        frame_crops=crops, group_dialogue=True, history_turns=2, game_script=script,
    )
    try:
        session.start(REGION)
        first = wait_update(session, lambda u: not u.is_partial and len(u.lines) == 2)
        assert [line.translation for line in first.lines] == ["AliceScript", "AliceScript · First line"]
        assert [call for call in models.context_calls if call[0] == "speaker"] == []
        with session._state:
            assert not session._speaker_cache

        # Change both speaker (10->20) and dialogue (30->40); Crop 0 (BobScript) finishes before Crop 1 cancels.
        frame2 = screen.frame.copy()
        frame2[:, :64] = 20
        frame2[:, 64:] = 40
        frame2[4:16, 68:82:3] = 240
        screen.show(frame2)
        assert models.dialogue_entered.wait(3)

        # Next frame keeps speaker at 20 (BobScript) and changes dialogue to 50.
        # Rollback must restore crop 0's gate & previous_tiles so BobScript is emitted with Recovered line.
        frame3 = screen.frame.copy()
        frame3[:, :64] = 20
        frame3[:, 64:] = 50
        screen.show(frame3)
        recovered = wait_update(
            session, lambda u: not u.is_partial and any(line.source == "Recovered line" for line in u.lines),
        )
        assert [(line.source, line.translation) for line in recovered.lines] == [
            ("ボブ", "BobScript"),
            ("Recovered line", "BobScript · Recovered line"),
        ]
        assert models.context_calls[-1] == (
            "dialogue", "Recovered line", "BobScript", (("AliceScript", "First line", "AliceScript · First line"),),
        )
    finally:
        models.cancel_event.set()
        session.close()


def test_flash_and_medium_frame_crops_support_multiline_script():
    from core.game.live_game_script import GameScript, ScriptEntry

    class CroppedModels(Models):
        def ocr(self, frame):
            return [((10, 10, 60, 22), "もっと近くで"), ((10, 26, 60, 38), "見てみたい")]

    script = GameScript()
    script.replace((ScriptEntry("もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),))
    screen, models = Screen(), CroppedModels()
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        frame_crops=((WindowCrop(0, 0, 1, 1), "dialogue", ""),),
        group_dialogue=False, history_turns=0, game_script=script,
    )
    try:
        req = session.request_once(REGION)
        update = wait_update(session, lambda u: u.request_id == req)
        assert [(line.box, line.source, line.translation) for line in update.lines] == [
            ((10, 10, 60, 38), "もっと近くで\n見てみたい", "Muốn nhìn gần hơn"),
        ]
        assert models.batches == []
    finally:
        session.close()


def test_contextual_one_shot_once_key_includes_script_revision():
    from core.game.live_game_script import GameScript, ScriptEntry

    class ContextModels(Models):
        def ocr(self, frame):
            return [((10, 10, 100, 30), "おはよう")]

        def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
            return f"VI {text}"

    script = GameScript()
    script.replace((ScriptEntry("おはよう", "Chào 1"),))
    screen, models = Screen(), ContextModels()
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        group_dialogue=True, history_turns=2, game_script=script,
    )
    try:
        req1 = session.request_once(REGION)
        u1 = wait_update(session, lambda u: u.request_id == req1)
        assert u1.lines[0].translation == "Chào 1"

        # Transition through start/stop without changing _context_revision, then edit & refresh script while stopped.
        session.start(REGION, reset_context=False)
        session.stop(reset_context=False)
        script.replace((ScriptEntry("おはよう", "Chào 2"),))
        assert session.refresh_game_script() is None

        req2 = session.request_once(REGION)
        u2 = wait_update(session, lambda u: u.request_id == req2)
        assert u2.lines[0].translation == "Chào 2"
    finally:
        session.close()


def test_session_keyed_cancel_passes_active_request_id_and_skips_idle_client():
    from core.translation.live_models import LiveRequestCancelled

    class KeyedModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.active_request_id = None
            self.cancel_args = []
            self.entered = threading.Event()
            self.release = threading.Event()

        def ocr(self, frame):
            return [((10, 10, 100, 30), "Line")]

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            if text == "Line" and not self.release.is_set():
                self.active_request_id = 42
                self.entered.set()
                assert self.release.wait(3)
                self.active_request_id = None
                raise LiveRequestCancelled("cancelled")
            return f"VI {text}"

        def cancel(self, request_id=None):
            self.cancel_args.append(request_id)
            self.release.set()

    screen, models = Screen(), KeyedModels()
    session = LiveTranslationSession(
        lambda: models, capture_factory=screen.open,
        group_dialogue=True, history_turns=2,
    )
    try:
        # Idle client (active_request_id=None) skips cancel().
        session._invoke_cancel(*session._capture_inflight(models))
        assert models.cancel_args == []

        session.start(REGION)
        assert models.entered.wait(3)
        session.clear_context()
        assert models.cancel_args == [42]
    finally:
        models.release.set()
        session.close()

    # Warm-cancel in _capture_frames must use the captured (models, request_id) tuple without a TOCTOU
    # second read of active_request_id that could wipe _inflight_signature when request_id was still None.
    class RacingKeyedModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self._rid_reads = 0
            self._assigned = False
            self.cancel_args = []
            self.entered = threading.Event()
            self.release = threading.Event()

        @property
        def active_request_id(self):
            if not self._assigned:
                return None
            self._rid_reads += 1
            # Simulate request_id being None on the first _capture_inflight read, then becoming 99 immediately.
            return None if self._rid_reads == 1 else 99

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            return [((0, 0, 40, 20), "First" if value == 30 else "Second")]

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            if text == "First" and not self.release.is_set():
                self._assigned = True
                self.entered.set()
                assert self.release.wait(3)
                self._assigned = False
                raise LiveRequestCancelled("warm-cancelled")
            return f"VI {text}"

        def cancel(self, request_id=None):
            self.cancel_args.append(request_id)
            if request_id == 99:
                self.release.set()

    race_screen, race_models = Screen(), RacingKeyedModels()
    race_screen.frame[4:16, 6:36:4] = 240
    race_session = LiveTranslationSession(
        lambda: race_models, capture_factory=race_screen.open,
        group_dialogue=True, history_turns=2,
    )
    try:
        race_session.start(REGION)
        assert race_models.entered.wait(3)
        race_screen.show(np.full_like(race_screen.frame, 90))
        recovered = wait_update(
            race_session, lambda u: not u.is_partial and any(l.source == "Second" for l in u.lines),
        )
        assert recovered.lines[0].translation == "VI Second"
        assert race_models.cancel_args == [99]
    finally:
        race_models.release.set()
        race_session.close()


def test_canonical_live_key_preserves_katakana_choonpu_and_question_intent():
    from core.live.live_text_processing import canonical_live_key

    jitter_variants = (
        "愛する故郷の素晴らしさを、わかってくれた….。",
        "愛する故郷の素晴らしさを、わかってくれた……….。",
        "愛する故郷の素晴らしさを、わかってくれた…….。",
        "愛する故郷の素晴らしさを、わかってくれた……。",
        "愛する故郷の素晴らしさを、わかってくれた…..…。",
        "愛する故郷の素晴らしさを、わかってくれた….。▼",
    )
    for variant in jitter_variants:
        assert canonical_live_key(variant) == "愛する故郷の素晴らしさをわかってくれた"

    assert canonical_live_key("デアリングタクト") == "デアリングタクト"
    assert canonical_live_key("トレーナー") != canonical_live_key("トレナ")
    assert canonical_live_key("「あ―い！」 ▽") == "あい!"
    assert canonical_live_key("行く。") != canonical_live_key("行く？")
    assert canonical_live_key("行く。") != canonical_live_key("行く！")


def test_typewriter_prefix_extension_is_not_treated_as_ocr_noise():
    from core.live.live_text_processing import canonical_live_key, is_ocr_noise_variant

    assert is_ocr_noise_variant(
        canonical_live_key("愛する故郷の素晴らしさ"),
        canonical_live_key("愛する故郷の素晴らしさを"),
    ) is False
    assert is_ocr_noise_variant(
        canonical_live_key("愛する故郷の素晴らしさをわ"),
        canonical_live_key("愛する故郷の素晴らしさをわか"),
    ) is False
    assert is_ocr_noise_variant(
        canonical_live_key("愛する故郷の素晴らしさをわか"),
        canonical_live_key("愛する故郷の素晴らしさをわ"),
    ) is False
    assert is_ocr_noise_variant(
        canonical_live_key("愛する故郷の素晴らしさをわかってくれた？"),
        canonical_live_key("愛する故郷の素晴らしさをわかってくれた。"),
    ) is False
    assert is_ocr_noise_variant(
        canonical_live_key("愛する故郷の素晴らしさをわかってくれた"),
        canonical_live_key("愛する故郷の素晴らしさをわかってくれだ"),
    ) is True
    assert is_ocr_noise_variant(
        canonical_live_key("スピードのトレーニングLvが2になった！"),
        canonical_live_key("スピードのトレーニングLvが3になった！"),
    ) is False
    assert is_ocr_noise_variant(
        canonical_live_key("スキルポイントを30獲得した！"),
        canonical_live_key("スキルポイントを35獲得した！"),
    ) is False


def test_contextual_ocr_skips_retranslation_and_streaming_across_ellipsis_jitter_and_multi_turn_revisit():
    class JitterStreamingModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.context_calls = []
            self.partial_emissions = []

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            return [((10, 10, 110, 34), self.texts[value])]

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            call_num = len(self.context_calls) + 1
            self.context_calls.append((text, history))
            if on_partial is not None:
                partial = f"Đang dịch #{call_num}"
                self.partial_emissions.append(partial)
                on_partial(partial)
            return f"Bản dịch #{call_num}: {text}"

    line_a_variants = [
        (10, "愛する故郷の素晴らしさを、わかってくれた….。"),
        (20, "愛する故郷の素晴らしさを、わかってくれた……….。"),
        (30, "愛する故郷の素晴らしさを、わかってくれた…….。"),
        (40, "愛する故郷の素晴らしさを、わかってくれた……。"),
        (50, "愛する故郷の素晴らしさを、わかってくれた…..…。"),
        (60, "愛する故郷の素晴らしさを、わかってくれた….。▼"),
        (70, "愛する故郷の素晴らしさを、わかってくれだ……。"),
    ]
    line_b = (80, "次の目的地へ向かおう。")
    revisit_a = (90, "愛する故郷の素晴らしさを、わかってくれた….。")
    post_clear_a = (100, "愛する故郷の素晴らしさを、わかってくれた….。")

    screen, models = Screen(), JitterStreamingModels()
    for pixel, text in (*line_a_variants, line_b, revisit_a, post_clear_a):
        models.texts[pixel] = text
    screen.frame[:, :] = 10

    seen_partials = []

    def wait_final_source(expected_source):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            update = session.poll()
            if update is not None:
                if update.is_partial:
                    seen_partials.append(update)
                elif update.lines and update.lines[0].source == expected_source:
                    return update
            time.sleep(0.005)
        raise AssertionError(f"Timed out waiting for final update of {expected_source!r}")

    session = LiveTranslationSession(
        lambda: models,
        capture_factory=screen.open,
        group_dialogue=True,
        history_turns=3,
    )
    try:
        session.start(REGION)
        first = wait_final_source(line_a_variants[0][1])
        first_translation = first.lines[0].translation
        assert len(models.context_calls) == 1
        partials_after_first = len(seen_partials)

        # Jitter frames 2..5 and cursor glyph frame must NOT retranslate or stream.
        for pixel, variant_text in line_a_variants[1:6]:
            screen.show(np.full_like(screen.frame, pixel))
            upd = wait_final_source(variant_text)
            assert upd.lines[0].translation == first_translation
            assert len(models.context_calls) == 1
            assert len(seen_partials) == partials_after_first

        # 1-char OCR noise frame hits fuzzy gate: reuses translation AND preserves clean prior source (N7a).
        calls_before_noise = len(models.calls)
        screen.show(np.full_like(screen.frame, line_a_variants[6][0]))
        models.wait_calls(calls_before_noise + 1)
        assert models.calls[-1] == line_a_variants[6][0]
        noisy_upd = wait_final_source(line_a_variants[5][1])
        assert noisy_upd.lines[0].source == line_a_variants[5][1]
        assert noisy_upd.lines[0].translation == first_translation
        assert len(models.context_calls) == 1
        assert len(seen_partials) == partials_after_first

        # Distinct line B translates once with line A in history.
        screen.show(np.full_like(screen.frame, line_b[0]))
        second = wait_final_source(line_b[1])
        assert second.lines[0].translation.startswith("Bản dịch #2:")
        assert len(models.context_calls) == 2
        assert len(models.context_calls[1][1]) == 1
        partials_after_second = len(seen_partials)

        # Revisiting line A hits contextual_cache without calling translate_contextual or streaming partials.
        screen.show(np.full_like(screen.frame, revisit_a[0]))
        revisited = wait_final_source(revisit_a[1])
        assert revisited.lines[0].translation == first_translation
        assert len(models.context_calls) == 2
        assert len(seen_partials) == partials_after_second

        # clear_context() clears contextual_cache so a post-clear replay translates fresh with empty history.
        session.clear_context()
        screen.show(np.full_like(screen.frame, post_clear_a[0]))
        replayed = wait_final_source(post_clear_a[1])
        assert replayed.lines[0].translation.startswith("Bản dịch #3:")
        assert len(models.context_calls) == 3
        assert models.context_calls[2][1] == ()
    finally:
        session.close()


def test_non_contextual_and_typewriter_continuation_handle_punctuation_jitter():
    screen, models = Screen(), Models()
    models.texts = {
        30: "愛する故郷の素晴らしさを、わかってくれた….。",
        90: "愛する故郷の素晴らしさを、わかってくれた……….。",
        150: "愛する故郷の素晴らしさを、わかってくれた……。▼",
    }
    session = LiveTranslationSession(lambda: models, capture_factory=screen.open)
    try:
        session.start(REGION)
        first = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == models.texts[30])
        for pixel in (90, 150):
            screen.show(np.full_like(screen.frame, pixel))
            upd = wait_update(session, lambda u: bool(u.lines) and u.lines[0].source == models.texts[pixel])
            assert upd.lines[0].translation == first.lines[0].translation
        assert models.batches == [["愛する故郷の素晴らしさを、わかってくれた….。"]]
    finally:
        session.close()

    # Typewriter reveal where comma/spacing jitters between partial and full reveal replaces draft in history.
    class TypewriterModels(Models):
        def __init__(self):
            super().__init__()
            self.context_calls = []

        def ocr(self, frame):
            return [((10, 10, 110, 34), self.texts[int(frame[0, 0, 0])])]

        def translate_contextual(self, text, *, role, rules, speaker, history):
            self.context_calls.append((text, history))
            return f"VI {text}"

    tw_screen, tw_models = Screen(), TypewriterModels()
    tw_models.texts = {
        30: "愛する故郷の素晴らしさを、",
        90: "愛する故郷の素晴らしさをわかってくれた……。",
        150: "次のセリフです。",
    }
    tw_session = LiveTranslationSession(
        lambda: tw_models, capture_factory=tw_screen.open, group_dialogue=True, history_turns=3,
    )
    try:
        tw_session.start(REGION)
        wait_update(tw_session, lambda u: bool(u.lines) and u.lines[0].source == tw_models.texts[30])
        tw_screen.show(np.full_like(tw_screen.frame, 90))
        wait_update(tw_session, lambda u: bool(u.lines) and u.lines[0].source == tw_models.texts[90])
        tw_screen.show(np.full_like(tw_screen.frame, 150))
        wait_update(tw_session, lambda u: bool(u.lines) and u.lines[0].source == tw_models.texts[150])
        assert tw_models.context_calls[-1] == (
            "次のセリフです。",
            (("", "愛する故郷の素晴らしさをわかってくれた……。", "VI 愛する故郷の素晴らしさをわかってくれた……。"),),
        )
    finally:
        tw_session.close()


def test_fuzzy_noise_gate_checks_spatial_overlap_and_short_utterances_respect_history():
    class SpatialAndShortModels(Models):
        def __init__(self):
            super().__init__()
            self.context_calls = []

        def translate_contextual(self, text, *, role, rules, speaker, history):
            self.context_calls.append((text, history))
            return f"Turn#{len(self.context_calls)}:{text}"

    models = SpatialAndShortModels()
    session = LiveTranslationSession(lambda: models, group_dialogue=True, history_turns=2)
    try:
        ctx_cache = OrderedDict()
        history = deque(maxlen=2)
        base_lines, _ = session._translate_ocr_lines(
            models,
            [((10, 10, 200, 30), "愛する故郷の素晴らしさをわかってくれた")],
            0, "dialogue", "", "", history, (), (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert len(models.context_calls) == 1
        assert len(history) == 1

        # Contextual cache hit when previous=() (e.g. after a blank transition frame) does NOT duplicate history[-1].
        cached_after_blank, _ = session._translate_ocr_lines(
            models,
            [((10, 10, 200, 30), "愛する故郷の素晴らしさを、わかってくれた……。")],
            0, "dialogue", "", "", history, (), (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert cached_after_blank[0].translation == base_lines[0].translation
        assert len(models.context_calls) == 1
        assert len(history) == 1

        # Overlapping box with 1-char OCR noise reuses prior translation without calling model.
        same_spot, _ = session._translate_ocr_lines(
            models,
            [((12, 12, 198, 32), "愛する故郷の素晴らしさをわかってくれだ")],
            0, "dialogue", "", "", history, base_lines, (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert same_spot[0].translation == base_lines[0].translation
        assert len(models.context_calls) == 1

        # Non-overlapping distant box (top=80 vs top=10) does NOT falsely reuse via fuzzy gate.
        different_spot, _ = session._translate_ocr_lines(
            models,
            [((10, 80, 200, 100), "愛する故郷の素晴らしさをわかってくれだ")],
            0, "dialogue", "", "", history, base_lines, (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert different_spot[0].translation != base_lines[0].translation
        assert len(models.context_calls) == 2

        # Short (< 6 canonical chars) utterance with history_turns > 0 is NOT cached across distinct turns.
        short1, _ = session._translate_ocr_lines(
            models, [((10, 10, 60, 30), "うん。")],
            0, "dialogue", "", "", history, (), (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        intervening, _ = session._translate_ocr_lines(
            models, [((10, 10, 180, 30), "本当にそれでいいの？")],
            0, "dialogue", "", "", history, short1, (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        short2, _ = session._translate_ocr_lines(
            models, [((10, 10, 60, 30), "うん。")],
            0, "dialogue", "", "", history, intervening, (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert short2[0].translation != short1[0].translation
        assert len(models.context_calls) == 5
    finally:
        session.close()


def test_continuing_turn_streaming_holds_previous_translation_until_partial_exceeds_it():
    class TypewriterStreamingModels(Models):
        supports_streaming = True

        def __init__(self):
            super().__init__()
            self.context_calls = []
            self.partial_step_ready = threading.Event()
            self.partial_step_ack = threading.Event()

        def ocr(self, frame):
            value = int(frame[0, 0, 0])
            with self.condition:
                self.calls.append(value)
                self.condition.notify_all()
            return [((10, 10, 200, 34), self.texts[value])]

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.context_calls.append((text, history))
            if text == "愛する故郷の素晴らしさ":
                return "Em đã hiểu được vẻ đẹp"
            if text == "愛する故郷の素晴らしさを、わかってくれた。":
                if on_partial is not None:
                    for chunk in (
                        "Em ",
                        "Em đã hiểu",
                        "Em đã hiểu được vẻ đẹp",
                        "Em đã hiểu được vẻ đẹp tuyệt vời",
                    ):
                        on_partial(chunk)
                        self.partial_step_ready.set()
                        assert self.partial_step_ack.wait(3)
                        self.partial_step_ack.clear()
                return "Em đã hiểu được vẻ đẹp tuyệt vời của quê hương."
            if text == "次の目的地へ向かおう。":
                if on_partial is not None:
                    on_partial("Hãy ")
                    self.partial_step_ready.set()
                    assert self.partial_step_ack.wait(3)
                    self.partial_step_ack.clear()
                return "Hãy tiến tới điểm đến tiếp theo."
            raise AssertionError(f"Unexpected text: {text!r}")

    turn1_source = "愛する故郷の素晴らしさ"
    turn2_source = "愛する故郷の素晴らしさを、わかってくれた。"
    turn3_source = "次の目的地へ向かおう。"

    screen, models = Screen(), TypewriterStreamingModels()
    models.texts = {30: turn1_source, 90: turn2_source, 150: turn3_source}
    session = LiveTranslationSession(
        lambda: models,
        capture_factory=screen.open,
        group_dialogue=True,
        history_turns=3,
    )
    try:
        session.start(REGION)
        first = wait_update(
            session, lambda u: not u.is_partial and bool(u.lines) and u.lines[0].source == turn1_source,
        )
        assert first.lines[0].translation == "Em đã hiểu được vẻ đẹp"
        assert len(first.lines[0].translation) == 22

        # Turn 2 (< 3s later, same box, typewriter extension): hold previous subtitle until partial > 22 chars.
        screen.show(np.full_like(screen.frame, 90))
        published_partials = []
        for _ in range(4):
            assert models.partial_step_ready.wait(3)
            models.partial_step_ready.clear()
            polled = session.poll()
            if polled is not None:
                assert polled.is_partial is True
                published_partials.append(polled.lines[0].translation)
            models.partial_step_ack.set()

        final = wait_update(
            session, lambda u: not u.is_partial and bool(u.lines) and u.lines[0].source == turn2_source,
        )
        assert published_partials == ["Em đã hiểu được vẻ đẹp tuyệt vời"]
        assert final.lines[0].translation == "Em đã hiểu được vẻ đẹp tuyệt vời của quê hương."

        # Turn 3 (distinct new sentence, not a continuation): short partial streams immediately again.
        screen.show(np.full_like(screen.frame, 150))
        assert models.partial_step_ready.wait(3)
        models.partial_step_ready.clear()
        turn3_partial = session.poll()
        models.partial_step_ack.set()
        assert turn3_partial is not None and turn3_partial.is_partial is True
        assert turn3_partial.lines[0].translation == "Hãy "
        turn3_final = wait_update(
            session, lambda u: not u.is_partial and bool(u.lines) and u.lines[0].source == turn3_source,
        )
        assert turn3_final.lines[0].translation == "Hãy tiến tới điểm đến tiếp theo."
    finally:
        models.partial_step_ack.set()
        session.close()


def test_translate_crop_groups_tight_multiline_dialogue_with_and_without_speaker_box_match():
    from core.game.live_game_dictionary import GameDictionary

    class TightDialogueModels(Models):
        def __init__(self):
            super().__init__()
            self.detections_by_value = {}
            self.context_calls = []

        def ocr(self, frame):
            return list(self.detections_by_value[int(frame[0, 0, 0])])

        def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
            self.context_calls.append((role, text, speaker))
            return f"VI {text}"

    screen, models = Screen(), TightDialogueModels()
    screen.frame = np.full((260, 700, 3), 30, dtype=np.uint8)
    region = (0, 0, 700, 260)
    # Speaker box covers (56, 91, 315, 127); speaker polygon extends 2 px below bottom=127 (93.3% inside).
    speaker_box = WindowCrop(0.08, 0.35, 0.45, 0.49)
    dialogue_fragments = [
        ((267, 156, 340, 183), "だって――"),
        ((266, 175, 420, 202), "一緒の風を、"),
        ((430, 175, 592, 213), "感じた方だから。"),
    ]
    models.detections_by_value = {
        30: [((75, 99, 294, 129), "デアリングタクト"), *dialogue_fragments],
        90: list(dialogue_fragments),
    }
    session = LiveTranslationSession(
        lambda: models,
        capture_factory=screen.open,
        group_dialogue=True,
        history_turns=2,
        game_dictionary=GameDictionary(),
        frame_crops=((WindowCrop(0, 0, 1, 1, speaker_box=speaker_box), "dialogue", ""),),
    )
    try:
        req1 = session.request_once(region)
        update1 = wait_update(session, lambda u: u.request_id == req1)
        assert [line.source for line in update1.lines] == [
            "デアリングタクト",
            "だって――\n一緒の風を、\u3000感じた方だから。",
        ]
        assert models.context_calls == [
            ("speaker", "デアリングタクト", ""),
            ("dialogue", "だって――\n一緒の風を、\u3000感じた方だから。", "VI デアリングタクト"),
        ]

        # Narration frame with the same speaker_box configured but no speaker present still groups dialogue.
        screen.show(np.full((260, 700, 3), 90, dtype=np.uint8))
        req2 = session.request_once(region)
        update2 = wait_update(session, lambda u: u.request_id == req2)
        assert [line.source for line in update2.lines] == ["だって――\n一緒の風を、\u3000感じた方だから。"]
        assert models.context_calls[-1] == ("dialogue", "だって――\n一緒の風を、\u3000感じた方だから。", "")
    finally:
        session.close()


def test_canonical_live_key_preserves_numeric_signs_decimals_and_fractions():
    from core.live.live_text_processing import canonical_live_key

    assert canonical_live_key("+10") == "+10"
    assert canonical_live_key("-10") == "-10"
    assert canonical_live_key("+10") != canonical_live_key("-10")
    assert canonical_live_key("＋１０") == "+10"
    assert canonical_live_key("－１０") == "-10"
    assert canonical_live_key("\u221210") == "-10"
    assert canonical_live_key("\u221210") != canonical_live_key("+10")

    assert canonical_live_key("1.5倍") == "1.5倍"
    assert canonical_live_key("15倍") == "15倍"
    assert canonical_live_key("1.5倍") != canonical_live_key("15倍")
    assert canonical_live_key("１．５倍") == "1.5倍"

    assert canonical_live_key("3/4") == "3/4"
    assert canonical_live_key("34") == "34"
    assert canonical_live_key("3/4") != canonical_live_key("34")
    assert canonical_live_key("３／４") == "3/4"
    assert canonical_live_key("½") == "1/2"
    assert canonical_live_key("½") != canonical_live_key("12")

    assert canonical_live_key("わかった….") == canonical_live_key("わかった") == "わかった"
    assert canonical_live_key("だって――") == canonical_live_key("だって") == "だって"
    assert canonical_live_key("あ\u2212い") == "あい"
    assert canonical_live_key("あ\u2044い") == "あい"
    assert canonical_live_key("a-b+c/d.e") == "abcde"
    assert canonical_live_key("10.") == "10"
    assert canonical_live_key(".5") == "5"
    assert canonical_live_key("10-") == "10"
    assert canonical_live_key("10+") == "10"
    assert canonical_live_key("10/") == "10"
    assert canonical_live_key("1..5") == "15"


def test_ocr_noise_variant_rejects_numeric_sign_decimal_and_fraction_changes():
    from core.live.live_text_processing import canonical_live_key, is_ocr_noise_variant

    assert is_ocr_noise_variant(
        canonical_live_key("攻撃力が+10アップしました。"),
        canonical_live_key("攻撃力が-10アップしました。"),
    ) is False
    assert is_ocr_noise_variant(
        canonical_live_key("ダメージが1.5倍になりました。"),
        canonical_live_key("ダメージが15倍になりました。"),
    ) is False
    assert is_ocr_noise_variant(
        canonical_live_key("ゲージが3/4まで溜まりました。"),
        canonical_live_key("ゲージが34まで溜まりました。"),
    ) is False


def test_fuzzy_ocr_noise_preserves_clean_source_for_typewriter_continuation():
    class ContinuationModels(Models):
        def __init__(self):
            super().__init__()
            self.context_calls = []

        def translate_contextual(self, text, *, role, rules, speaker, history):
            self.context_calls.append((text, history))
            return f"VI:{text}"

    models = ContinuationModels()
    session = LiveTranslationSession(lambda: models, group_dialogue=True, history_turns=3)
    try:
        ctx_cache = OrderedDict()
        history = deque(maxlen=3)
        clean_draft = "愛する故郷の素晴らしさをわかって"
        noisy_draft = "愛する故郷の素晴らしさをわかっで"
        completed_line = "愛する故郷の素晴らしさをわかってくれた。"

        lines1, _ = session._translate_ocr_lines(
            models, [((10, 10, 220, 34), clean_draft)],
            0, "dialogue", "", "", history, (), (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert lines1[0].source == clean_draft
        assert len(history) == 1

        # 1-char OCR flicker hits fuzzy match and preserves clean_draft as TranslatedLine.source.
        lines2, _ = session._translate_ocr_lines(
            models, [((10, 10, 220, 34), noisy_draft)],
            0, "dialogue", "", "", history, lines1, (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert lines2[0].translation == lines1[0].translation
        assert lines2[0].source == clean_draft
        assert len(models.context_calls) == 1

        # Typewriter continuation after the noisy frame still recognizes clean_draft and replaces the draft turn.
        lines3, _ = session._translate_ocr_lines(
            models, [((10, 10, 280, 34), completed_line)],
            0, "dialogue", "", "", history, lines2, (0, 0), OrderedDict(), None,
            contextual_cache=ctx_cache,
        )
        assert lines3[0].source == completed_line
        assert [turn.context[1] for turn in history] == [completed_line]
    finally:
        session.close()


def test_speaker_box_decorative_strokes_are_excluded_from_dialogue():
    from core.game.live_game_dictionary import GameDictionary

    class DecorativeSpeakerModels(Models):
        def __init__(self):
            super().__init__()
            self.context_calls = []

        def ocr(self, frame):
            return [
                ((10, 20, 90, 44), "───"),
                ((10, 52, 220, 76), "実際のセリフです。"),
            ]

        def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
            self.context_calls.append((role, text, speaker))
            return f"VI:{text}"

    models = DecorativeSpeakerModels()
    tile = np.zeros((100, 260, 3), dtype=np.uint8)
    # Speaker box covers (0, 0, 130, 48), fully enclosing the decorative "───" box at (10, 20, 90, 44).
    speaker_box = WindowCrop(0.0, 0.0, 0.5, 0.48)
    session = LiveTranslationSession(
        lambda: models,
        group_dialogue=True,
        history_turns=2,
        game_dictionary=GameDictionary(),
    )
    try:
        lines, _ = session._translate_crop(
            models, tile, 0, "dialogue", "", "", deque(maxlen=2), (), (0, 0),
            OrderedDict(), None, speaker_box=speaker_box,
        )
        assert [(line.role, line.source, line.translation) for line in lines] == [
            ("dialogue", "実際のセリフです。", "VI:実際のセリフです。"),
        ]
        assert models.context_calls == [("dialogue", "実際のセリフです。", "")]
    finally:
        session.close()


def test_live_text_processing_strips_lone_surrogates_and_preserves_valid_unicode():
    import json
    from core.live.live_text_processing import (
        _strip_lone_surrogates,
        canonical_live_key,
        normalize_live_text,
        strip_lone_surrogates,
    )

    assert _strip_lone_surrogates is strip_lone_surrogates
    # Lone high/low surrogates (including broken surrogate code units) are removed,
    # while valid non-BMP characters (e.g. emoji, CJK Ext-B) survive intact.
    raw = "こんにちは\ud800世界\udfff!\ud83d\ude00\U0001f600\U00020000"
    stripped = strip_lone_surrogates(raw)
    assert stripped == "こんにちは世界!\U0001f600\U00020000"
    stripped.encode("utf-8")

    norm_single = normalize_live_text("  Hello\ud800  \udc00world\U0001f600  ", preserve_line_breaks=False)
    assert norm_single == "Hello world\U0001f600"
    json.dumps(norm_single, ensure_ascii=False).encode("utf-8")

    norm_multi = normalize_live_text("一行目\ud800\n\udfff二行目", preserve_line_breaks=True)
    assert norm_multi == "一行目\n二行目"
    json.dumps(norm_multi, ensure_ascii=False).encode("utf-8")

    # Surrogate-only strings must normalize to empty string and empty canonical key.
    assert normalize_live_text("\ud800\udc00\udfff", preserve_line_breaks=False) == ""
    assert canonical_live_key("\ud800\udc00\udfff") == ""

    key = canonical_live_key("Hello\ud83d, World\udc00!")
    assert key == "helloworld!"
    key.encode("utf-8")


def test_ocr_and_vision_translation_paths_strip_lone_surrogates_from_source():
    from core.game.live_game_dictionary import GameDictionary, GameTerm
    from core.game.live_game_script import GameScript, ScriptEntry

    class SurrogateModels(Models):
        def __init__(self):
            super().__init__()
            self.contextual_sources = []
            self.non_contextual_batches = []

        def translate(self, texts):
            self.non_contextual_batches.append(list(texts))
            return [f"VI:{t}" for t in texts]

        def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
            self.contextual_sources.append((role, text, history, glossary))
            text.encode("utf-8")
            return f"VI:{text}"

        def detect_text(self, frame):
            return [((0, 0, 40, 20), "")]

        def translate_image(self, image, *, role, rules, speaker, history, on_partial=None, on_vision_source=None):
            if on_vision_source is not None:
                on_vision_source("ビジョン\ud800テキスト")
            if on_partial is not None:
                on_partial("VI:partial")
            return "ビジョン\ud800テキスト", "VI:vision"

    # 1. GameDictionary + role="dialogue" passes raw source to translate_contextual:
    #    lone surrogates must be stripped before translate_contextual, history, and TranslatedLine.source.
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("ブエナビスタ", "Buena Vista", "speaker"),))
    models = SurrogateModels()
    session = LiveTranslationSession(
        lambda: models,
        group_dialogue=True,
        history_turns=2,
        game_dictionary=dictionary,
    )
    try:
        history = deque(maxlen=2)
        lines, _ = session._translate_ocr_lines(
            models,
            [((10, 10, 180, 34), "ブエナビスタ\ud800だ！")],
            0, "dialogue", "", "", history, (), (0, 0), OrderedDict(), None,
            contextual_cache=OrderedDict(),
        )
        assert len(lines) == 1
        assert lines[0].source == "ブエナビスタだ！"
        lines[0].source.encode("utf-8")
        assert models.contextual_sources[0][1] == "ブエナビスタだ！"
        assert history[0].context[1] == "ブエナビスタだ！"

        # 2. Non-contextual path (_translate / _translate_non_contextual) also strips surrogates from source.
        non_ctx_lines, _ = session._translate_non_contextual(
            models,
            [((10, 10, 180, 34), "テスト\udc00文章")],
            OrderedDict(),
        )
        assert non_ctx_lines[0].source == "テスト文章"
        non_ctx_lines[0].source.encode("utf-8")

        # 3. Vision path strips surrogates from translate_image source and streaming on_vision_source.
        vision_history = deque(maxlen=2)
        partial_sources = []
        models.supports_streaming = True
        tile = np.zeros((40, 80, 3), dtype=np.uint8)
        vision_lines, _ = session._translate_vision_crop(
            models, tile, 0, "dialogue", "", "", vision_history, (), (0, 0),
            publish_partial=lambda partial_lines, _tokens: partial_sources.append(partial_lines[0].source),
        )
        assert partial_sources == ["ビジョンテキスト"]
        assert vision_lines[0].source == "ビジョンテキスト"
        vision_lines[0].source.encode("utf-8")
        assert vision_history[0].context[1] == "ビジョンテキスト"
    finally:
        session.close()

    # 4. Vision rec_hits script path also strips surrogates from recognized source.
    script = GameScript()
    script.replace((ScriptEntry("おはよう", "Chào buổi sáng"),))

    class VisionRecModels(SurrogateModels):
        def recognize_boxes(self, tile, boxes):
            return ["おは\ud800よう"]

    rec_models = VisionRecModels()
    rec_session = LiveTranslationSession(
        lambda: rec_models,
        group_dialogue=True,
        history_turns=2,
        game_script=script,
        use_vision=True,
    )
    try:
        rec_history = deque(maxlen=2)
        rec_lines, _ = rec_session._translate_vision_crop(
            rec_models, np.zeros((40, 80, 3), dtype=np.uint8), 0, "dialogue", "", "", rec_history, (), (0, 0),
        )
        assert rec_lines[0].source == "おはよう"
        assert rec_lines[0].translation == "Chào buổi sáng"
        rec_lines[0].source.encode("utf-8")
    finally:
        rec_session.close()


