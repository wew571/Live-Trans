import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest

from core.live_translation import LiveTranslationSession, WindowCrop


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
