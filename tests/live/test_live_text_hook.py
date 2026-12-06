import json
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
import sys
from threading import Barrier, Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.live import live_text_hook
from core.game.live_game_script import GameScript, ScriptEntry
from core.translation.live_models import LiveRequestCancelled


def test_only_the_selected_executable_matches(monkeypatch, tmp_path):
    game = tmp_path / "AnotherGame.exe"
    game.touch()
    wrong = Mock(pid=5)
    correct = Mock(pid=7)
    monkeypatch.setattr(live_text_hook, "list_windows", lambda _: [wrong, correct])
    monkeypatch.setattr(
        live_text_hook, "_window_executable",
        lambda pid: Path("C:/Other/AnotherGame.exe") if pid == 5 else game,
    )

    assert live_text_hook.find_game_window(game) is correct
    with pytest.raises(live_text_hook.HookError) as unsupported:
        live_text_hook.find_game_window(game.with_name("Other.exe"))
    assert unsupported.value.code == "unsupported"


def test_selected_game_path_is_persisted_with_unicode(tmp_path):
    game = tmp_path / "Trò chơi" / "ATRI-MyDearMoments-.exe"
    assert live_text_hook.load_game_path(tmp_path) is None
    live_text_hook.save_game_path(tmp_path, game)
    assert live_text_hook.load_game_path(tmp_path) == game


def test_hook_session_rechecks_selected_executable_before_starting_worker(monkeypatch, tmp_path):
    game = tmp_path / "Novel.exe"
    game.touch()
    other = tmp_path / "Other.exe"
    other.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: other)
    create_helper = Mock()
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", create_helper)
    session = live_text_hook.LiveTextHookSession(tmp_path, Mock(pid=7), Mock(), game_path=game)

    session.start()
    try:
        with pytest.raises(RuntimeError, match="no longer matches the selected game executable"):
            _wait_for(session.poll)
        create_helper.assert_not_called()
    finally:
        session.close()


def test_dialogue_events_are_bound_to_atri_and_ignore_menu_and_repeats():
    dialogue = live_text_hook.AtriDialogue(7)
    assert dialogue.read({"pid": 9, "hook": "EmbedKrkrZ", "text": "ありがとう。"}) is None
    assert dialogue.read({"pid": 7, "hook": "KiriKiriZ", "text": "ありがとう。"}) is None
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": "START"}) is None
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": "ありがとう。"}) == "ありがとう。"
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": "ありがとう。"}) is None
    dialogue.clear()
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": "ありがとう。"}) == "ありがとう。"


def test_session_translates_hook_text_without_ocr(monkeypatch, tmp_path):
    game = tmp_path / "ATRI-MyDearMoments-.exe"
    game.touch()
    (tmp_path / "data.xp3").touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)
    stopped = Event()

    def events():
        yield '{"pid":7,"hook":"EmbedKrkrZ","text":"ありがとう。"}\n'
        stopped.wait(5)

    helper = Mock(stdout=events(), stdin=Mock(close=stopped.set))
    create_helper = Mock(return_value=helper)
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", create_helper)
    models = Mock(last_token_count=8)
    models.translate.return_value = ["Cảm ơn."]
    session = live_text_hook.LiveTextHookSession(tmp_path, Mock(pid=7), lambda: models)
    session.start()
    try:
        deadline = monotonic() + 3
        result = session.poll()
        while result is None and monotonic() < deadline:
            sleep(0.01)
            result = session.poll()
        assert result == live_text_hook.HookSubtitle("ありがとう。", "Cảm ơn.")
        assert session.token_count == 8
        models.translate.assert_called_once_with(["ありがとう。"])
        models.ocr.assert_not_called()
        assert create_helper.call_args.args[0] == [
            sys.executable, "-I", str(tmp_path / "third_party/lunahook/worker.py"),
            str(tmp_path), "7", str(game),
        ]
    finally:
        session.close()
        assert stopped.wait(2)


def _wait_for(read):
    deadline = monotonic() + 3
    while monotonic() < deadline:
        value = read()
        if value:
            return value
        sleep(0.01)
    pytest.fail("No matching Hook result arrived")


def _game_session(monkeypatch, root, game, models, *, contextual=False, models_factory=None):
    game.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)
    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)
    session = live_text_hook.LiveTextHookSession(
        root, Mock(pid=7), models_factory or (lambda: models), game_path=game, contextual=contextual,
    )
    session.start()

    def send(stream, text, *, pid=7, hook="Generic"):
        messages.put({"pid": pid, "hook": hook, "stream": stream, "label": stream.title(), "text": text})

    return session, send


def test_generic_hook_lazily_translates_the_selected_stream_and_restores_it(monkeypatch, tmp_path):
    game = tmp_path / "Novel.exe"
    models = Mock(last_token_count=8)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]
    models_factory = Mock(side_effect=lambda: models)
    session, send = _game_session(monkeypatch, tmp_path, game, models, models_factory=models_factory)
    try:
        send("foreign", "Wrong process", pid=9)
        send("menu", "Start")
        send("dialogue", "  え？\r\n\tこんにちは。 ")
        _wait_for(lambda: len(session.streams()) == 2)
        assert {item.id: (item.label, item.preview) for item in session.streams()} == {
            "menu": ("Menu", "Start"), "dialogue": ("Dialogue", "え？\nこんにちは。"),
        }
        assert session.selected_stream is None
        models_factory.assert_not_called()
        models.prepare.assert_not_called()
        models.translate.assert_not_called()
        session.select_stream("dialogue")
        assert _wait_for(session.poll).source == "え？\nこんにちは。"
        models_factory.assert_called_once_with()
        send("dialogue", "え？")
        assert _wait_for(session.poll).source == "え？"
        send("menu", "Exit")
        send("dialogue", " え？ ")
        send("dialogue", "え？\nこんにちは。")
        assert _wait_for(session.poll).source == "え？\nこんにちは。"
        assert models.translate.call_count == 2
    finally:
        session.close()

    restored, send = _game_session(monkeypatch, tmp_path, game, models)
    try:
        send("dialogue", "次。")
        assert _wait_for(restored.poll).source == "次。"
        assert restored.selected_stream == "dialogue"
    finally:
        restored.close()

    other_directory = tmp_path / "other"
    other_directory.mkdir()
    other_game, send = _game_session(monkeypatch, tmp_path, other_directory / game.name, models)
    try:
        send("dialogue", "違うゲーム。")
        _wait_for(other_game.streams)
        assert other_game.selected_stream is None
        assert other_game.poll() is None
    finally:
        other_game.close()


def test_hook_context_uses_only_published_turns_and_resets_on_stream_change(monkeypatch, tmp_path):
    models = Mock(last_token_count=8)
    models.translate_contextual.side_effect = lambda text, **_: f"Vi: {text}"
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("dialogue", "どうしたの？")
        _wait_for(session.streams)
        session.select_stream("dialogue")
        assert _wait_for(session.poll).source == "どうしたの？"
        send("dialogue", "平気です。")
        assert _wait_for(session.poll).source == "平気です。"
        assert models.translate_contextual.call_args.kwargs["history"] == (
            ("", "どうしたの？", "Vi: どうしたの？"),
        )
        send("menu", "続ける")
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_stream("menu")
        assert _wait_for(session.poll).source == "続ける"
        assert models.translate_contextual.call_args.kwargs["history"] == ()
        models.translate.assert_not_called()
    finally:
        session.close()


def test_switching_hook_stream_drops_an_in_flight_translation(monkeypatch, tmp_path):
    model_started = Event()
    finish_translation = Event()

    def translate(text, **_):
        if text == "古い話。":
            model_started.set()
            assert finish_translation.wait(3)
        return f"Vi: {text}"

    models = Mock(last_token_count=8)
    models.translate_contextual.side_effect = translate
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("old", "古い話。")
        send("new", "新しい話。")
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_stream("old")
        assert model_started.wait(3)
        session.select_stream("new")
        finish_translation.set()
        assert _wait_for(session.poll).source == "新しい話。"
        assert models.translate_contextual.call_args.kwargs["history"] == ()
    finally:
        finish_translation.set()
        session.close()


def test_hook_reprocesses_the_selected_line_when_context_changes(monkeypatch, tmp_path):
    model_started = Event()
    finish_translation = Event()

    def translate(text, *, rules, **_):
        if text == "平気です。" and not rules:
            model_started.set()
            assert finish_translation.wait(3)
        return f"{rules or 'old'}: {text}"

    models = Mock(last_token_count=8)
    models.translate_contextual.side_effect = translate
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("dialogue", "どうしたの？")
        _wait_for(session.streams)
        session.select_stream("dialogue")
        assert _wait_for(session.poll).source == "どうしたの？"
        send("dialogue", "平気です。")
        assert model_started.wait(3)
        session.configure_context(history_turns=2, rules="new")
        finish_translation.set()
        assert _wait_for(session.poll).translation == "new: 平気です。"
        assert models.translate_contextual.call_args.kwargs["history"] == ()
        send("dialogue", "本当？")
        assert _wait_for(session.poll).source == "本当？"
        session.configure_context(history_turns=1, rules="new")
        assert _wait_for(session.poll).source == "本当？"
        assert models.translate_contextual.call_args.kwargs["history"] == (("", "平気です。", "new: 平気です。"),)
        assert session.selected_stream == "dialogue"
    finally:
        finish_translation.set()
        session.close()


def test_atri_automatically_selected_stream_persists(monkeypatch, tmp_path):
    game = tmp_path / "ATRI-MyDearMoments-.exe"
    (tmp_path / "data.xp3").touch()
    models = Mock(last_token_count=8)
    models.translate.return_value = ["Cảm ơn."]
    session, send = _game_session(monkeypatch, tmp_path, game, models)
    try:
        send("saved", "ありがとう。", hook="EmbedKrkrZ")
        assert _wait_for(session.poll).translation == "Cảm ơn."
    finally:
        session.close()

    restored, send = _game_session(monkeypatch, tmp_path, game, models)
    try:
        send("other", "おはよう。", hook="EmbedKrkrZ")
        _wait_for(restored.streams)
        assert restored.selected_stream is None
        send("saved", "ありがとう。", hook="EmbedKrkrZ")
        assert _wait_for(restored.poll).translation == "Cảm ơn."
        assert restored.selected_stream == "saved"
    finally:
        restored.close()


def test_atri_automatic_selection_works_with_read_only_settings(monkeypatch, tmp_path):
    game = tmp_path / "ATRI-MyDearMoments-.exe"
    (tmp_path / "data.xp3").touch()
    models = Mock(last_token_count=8)
    models.translate.return_value = ["Cảm ơn."]
    monkeypatch.setattr(live_text_hook, "_write_setting", Mock(side_effect=PermissionError))
    session, send = _game_session(monkeypatch, tmp_path, game, models)
    try:
        send("dialogue", "ありがとう。", hook="EmbedKrkrZ")
        assert _wait_for(session.poll).translation == "Cảm ơn."
        assert session.selected_stream == "dialogue"
    finally:
        session.close()


def test_hook_restart_waits_for_the_previous_worker(monkeypatch, tmp_path):
    game = tmp_path / "Novel.exe"
    game.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)
    first_ready, first_stopping, allow_stop = Event(), Event(), Event()
    second_ready = Event()
    first_stop, second_stop = Event(), Event()

    def events(stop):
        stop.wait(5)
        yield from ()

    def wait_for_first_stop(timeout):
        first_stopping.set()
        assert allow_stop.wait(timeout)

    first_helper = Mock(stdout=events(first_stop), stdin=Mock(close=first_stop.set), wait=wait_for_first_stop)
    second_helper = Mock(stdout=events(second_stop), stdin=Mock(close=second_stop.set))
    helpers = iter(((first_ready, first_helper), (second_ready, second_helper)))

    def create_helper(*args, **kwargs):
        ready, helper = next(helpers)
        ready.set()
        return helper

    monkeypatch.setattr(live_text_hook.subprocess, "Popen", create_helper)
    first = live_text_hook.LiveTextHookSession(tmp_path, Mock(pid=7), Mock(), game_path=game)
    second = live_text_hook.LiveTextHookSession(tmp_path, Mock(pid=7), Mock(), game_path=game)
    try:
        first.start()
        assert first_ready.wait(2)
        first.close()
        assert first_stopping.wait(2)
        second.start()
        assert not second_ready.wait(0.2)
        allow_stop.set()
        assert second_ready.wait(2)
    finally:
        allow_stop.set()
        first.close()
        second.close()


def test_atri_multilingual_hook_batch_keeps_one_japanese_line():
    dialogue = live_text_hook.AtriDialogue(7)
    text = "静かな海だった。"
    event = {"pid": 7, "hook": "EmbedKrkrZ", "text": text * 4 + '"这是宁静的大海。"' * 2}
    assert dialogue.read(event) == text
    assert dialogue.read(dict(event, text=text)) is None


@pytest.mark.parametrize("wrap", ["\n", "\\\n", r"\n", "\r\n", r"\r\n"])
def test_atri_collapses_wrapped_and_unwrapped_copies_of_the_same_dialogue(wrap):
    dialogue = live_text_hook.AtriDialogue(7)
    first = "「……誰かに借りて読んでたのか。"
    last = "いつの間に」"
    wrapped = first + wrap + last
    complete = first + last
    event = {"pid": 7, "hook": "EmbedKrkrZ", "text": wrapped * 2 + complete * 4 + wrap}
    assert dialogue.read(event) == complete
    assert dialogue.read(dict(event, text=complete)) is None


def test_atri_preserves_different_dialogue_and_intentional_repeats_within_a_line():
    dialogue = live_text_hook.AtriDialogue(7)
    first = "「ねえ、ねえ！」"
    second = "「どうしたの？」"
    event = {"pid": 7, "hook": "EmbedKrkrZ", "text": first * 3 + second * 2 + first}
    assert dialogue.read(event) == first + second + first


def test_atri_keeps_line_breaks_in_unrepeated_dialogue():
    dialogue = live_text_hook.AtriDialogue(7)
    text = "「一緒に行こう。」\n「うん。」"
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": text}) == text


def test_atri_filters_unquoted_repeated_language_variants_from_the_report():
    dialogue = live_text_hook.AtriDialogue(7)
    japanese = "無邪気でいられた時代は、もう戻りはしない。"
    simplified = "天真无邪的童年时代，一去不复返。"
    traditional = "天真無邪的童年時代，一去不復返。"
    text = japanese * 4 + simplified * 2 + traditional * 2
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": text}) == japanese


def test_atri_keeps_distinct_japanese_sentences_including_kanji_only_lines():
    dialogue = live_text_hook.AtriDialogue(7)
    japanese, continuation = "もう行く。", "了解。"
    text = japanese * 3 + continuation * 2
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": text}) == japanese + continuation


def test_dialogue_box_combines_adjacent_lines_and_ignores_menu_text():
    detections = [
        ((320, 115, 640, 150), 0.97),
        ((160, 690, 790, 725), 0.95),
        ((160, 730, 650, 765), 0.94),
        ((930, 850, 980, 875), 0.90),
    ]
    assert live_text_hook.dialogue_box(detections, 1000, 900) == (160, 690, 790, 765)
    assert live_text_hook.dialogue_box(detections[:1], 1000, 900) is None


def test_text_hook_cleanup_keeps_python_alive_until_runtime_children_exit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from core.live import live_text_hook

    shutdowns = []
    monkeypatch.setattr(
        live_text_hook, "Thread",
        lambda *, target, args=(), name=None, daemon: SimpleNamespace(
            start=lambda: shutdowns.append((target, daemon)),
        ),
    )
    monkeypatch.setattr(live_text_hook, "_HELPER_SHUTDOWNS", {})
    session = live_text_hook.LiveTextHookSession(tmp_path, SimpleNamespace(pid=1234), lambda: None)
    session._helper = object()
    session._models = SimpleNamespace(close=lambda: None)
    session._detector = SimpleNamespace(close=lambda: None)

    session.close()

    assert len(shutdowns) == 3
    assert all(not daemon for _, daemon in shutdowns)


def test_text_hook_skips_recoverable_model_error_without_closing_session(monkeypatch, tmp_path):
    from core.translation.live_models import RecoverableLiveModelError

    models = Mock(last_token_count=5)

    def translate(text, **kwargs):
        if text == "壊れた行":
            raise RecoverableLiveModelError("Bad JSON")
        return f"Vi: {text}"

    models.translate_contextual.side_effect = translate
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("dialogue", "壊れた行")
        _wait_for(session.streams)
        session.select_stream("dialogue")
        deadline = monotonic() + 0.3
        while models.translate_contextual.call_count < 1 and monotonic() < deadline:
            sleep(0.01)
        assert models.translate_contextual.call_count == 1
        assert session.poll() is None

        send("dialogue", "次の行")
        result = _wait_for(session.poll)
        assert result == live_text_hook.HookSubtitle("次の行", "Vi: 次の行")
        models.close.assert_not_called()
    finally:
        session.close()


def _start_atri_hook_session(
    monkeypatch, tmp_path, models_factory, *, detector_factory=None, bounds=(0, 0, 1000, 900),
    contextual=False, game_script=None,
):
    game = tmp_path / "ATRI-MyDearMoments-.exe"
    game.touch()
    (tmp_path / "data.xp3").touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)
    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)
    target = Mock(pid=7, hwnd=101)
    target.bounds.return_value = bounds
    session = live_text_hook.LiveTextHookSession(
        tmp_path, target, models_factory, detector_factory=detector_factory, detector_size="tiny",
        contextual=contextual, game_script=game_script,
    )
    session.start()

    def send(text):
        messages.put({"pid": 7, "hook": "EmbedKrkrZ", "stream": "dialogue", "label": "EmbedKrkrZ", "text": text})

    return session, send, target


def test_text_hook_locates_dialogue_in_parallel_with_translation_and_crops_lower_band(monkeypatch, tmp_path):
    barrier = Barrier(2, timeout=2)
    cropped_shapes = []
    capture_opened = 0
    capture_closed = Event()
    frames = iter([
        np.full((900, 1000, 3), 10, dtype=np.uint8),
        np.full((900, 1000, 3), 20, dtype=np.uint8),
    ])

    class FakeCapture:
        def grab(self, region):
            assert region == (0, 0, 1000, 900)
            return next(frames)

    @contextmanager
    def fake_open_capture(hwnd):
        nonlocal capture_opened
        assert hwnd == 101
        capture_opened += 1
        try:
            yield FakeCapture()
        finally:
            capture_closed.set()

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    class FakeDetector:
        def detect_text(self, frame, *, size="medium"):
            assert size == "tiny"
            cropped_shapes.append(frame.shape)
            barrier.wait()
            # Lower band starts at y0 = int(900 * 0.55) = 495, so local Y=195..270 restores to 690..765.
            return [((160, 195, 790, 230), 0.95), ((160, 235, 650, 270), 0.94)]

        def close(self):
            pass

    models = Mock(last_token_count=4)
    models.prepare = Mock()

    def translate(texts):
        barrier.wait()
        return [f"Vi: {texts[0]}"]

    models.translate.side_effect = translate

    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=FakeDetector,
    )
    try:
        send("一行目。")
        first = _wait_for(session.poll)
        assert first == live_text_hook.HookSubtitle("一行目。", "Vi: 一行目。", (1000, 900), (160, 690, 790, 765))

        send("二行目。")
        second = _wait_for(session.poll)
        assert second == live_text_hook.HookSubtitle("二行目。", "Vi: 二行目。", (1000, 900), (160, 690, 790, 765))

        assert capture_opened == 1
        assert cropped_shapes == [(360, 1000, 3), (360, 1000, 3)]
    finally:
        session.close()
    assert capture_closed.wait(2)


def test_text_hook_detector_recovers_after_transient_error(monkeypatch, tmp_path):
    now = [100.0]
    monkeypatch.setattr(live_text_hook, "monotonic", lambda: now[0])

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: np.zeros((900, 1000, 3), dtype=np.uint8))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    detectors = []
    detect_calls = 0

    def make_detector():
        closed = Event()

        def detect_text(frame, *, size="medium"):
            nonlocal detect_calls
            detect_calls += 1
            if detect_calls in (1, 3, 4):
                raise RuntimeError("transient detector failure")
            return [((160, 195, 790, 230), 0.95)]

        detector = SimpleNamespace(detect_text=detect_text, close=closed.set, closed=closed)
        detectors.append(detector)
        return detector

    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]

    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=make_detector,
    )
    try:
        send("一行目。")
        first = _wait_for(session.poll)
        assert first == live_text_hook.HookSubtitle("一行目。", "Vi: 一行目。", None, None)
        assert len(detectors) == 1
        assert detectors[0].closed.wait(2)

        # During the 2.0s cooldown, detector must not be recreated.
        now[0] += 1.0
        send("二行目。")
        second = _wait_for(session.poll)
        assert second == live_text_hook.HookSubtitle("二行目。", "Vi: 二行目。", None, None)
        assert len(detectors) == 1

        # After cooldown elapses, a new detector recovers and resets the error counter.
        now[0] += 1.5
        send("三行目。")
        third = _wait_for(session.poll)
        assert third == live_text_hook.HookSubtitle("三行目。", "Vi: 三行目。", (1000, 900), (160, 690, 790, 725))
        assert len(detectors) == 2

        # Two more errors after recovery do not disable detection because the success reset the counter.
        send("四行目。")
        assert _wait_for(session.poll).box is None
        assert detectors[1].closed.wait(2)
        now[0] += 2.5
        send("五行目。")
        assert _wait_for(session.poll).box is None
        assert detectors[2].closed.wait(2)
        now[0] += 2.5
        send("六行目。")
        sixth = _wait_for(session.poll)
        assert sixth == live_text_hook.HookSubtitle("六行目。", "Vi: 六行目。", (1000, 900), (160, 690, 790, 725))
        assert len(detectors) == 4
    finally:
        session.close()


def test_text_hook_detector_disables_after_three_consecutive_errors(monkeypatch, tmp_path):
    now = [100.0]
    monkeypatch.setattr(live_text_hook, "monotonic", lambda: now[0])

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: np.zeros((900, 1000, 3), dtype=np.uint8))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    calls = 0

    def make_detector():
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            detect_text=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("persistent failure")),
            close=lambda: None,
        )

    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]

    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=make_detector,
    )
    try:
        for i in range(3):
            send(f"行{i}。")
            assert _wait_for(session.poll).box is None
            now[0] += 2.5
        assert calls == 3

        send("行4。")
        assert _wait_for(session.poll).box is None
        assert calls == 3
    finally:
        session.close()


def test_text_hook_preloads_models_when_saved_stream_exists(monkeypatch, tmp_path):
    game = tmp_path / "Novel.exe"
    game.touch()
    stream_path = live_text_hook._stream_setting(tmp_path, game.resolve())
    live_text_hook._write_setting(stream_path, json.dumps("dialogue"))
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    factory_called = Event()
    prepared = Event()

    class PreloadModels:
        last_token_count = 0

        def prepare(self):
            prepared.set()

        def translate(self, texts):
            return [f"Vi: {texts[0]}"]

        def close(self):
            pass

    def make_models():
        factory_called.set()
        return PreloadModels()

    session = live_text_hook.LiveTextHookSession(tmp_path, Mock(pid=7), make_models, game_path=game)
    session.start()
    try:
        assert factory_called.wait(2)
        assert prepared.wait(2)
    finally:
        session.close()


def test_text_hook_preload_skips_prepare_when_model_lacks_it(monkeypatch, tmp_path):
    game = tmp_path / "Novel.exe"
    game.touch()
    stream_path = live_text_hook._stream_setting(tmp_path, game.resolve())
    live_text_hook._write_setting(stream_path, json.dumps("dialogue"))
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    factory_called = Event()
    models = SimpleNamespace(
        last_token_count=0,
        translate=lambda texts: [f"Vi: {texts[0]}"],
        close=lambda: None,
    )

    def make_models():
        factory_called.set()
        return models

    session = live_text_hook.LiveTextHookSession(tmp_path, Mock(pid=7), make_models, game_path=game)
    session.start()
    try:
        assert factory_called.wait(2)
        messages.put({"pid": 7, "hook": "Generic", "stream": "dialogue", "label": "Dialogue", "text": "おはよう。"})
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("おはよう。", "Vi: おはよう。")
    finally:
        session.close()


def test_text_hook_reuses_box_on_cache_hit_and_reopens_capture_on_error(monkeypatch, tmp_path):
    capture_opens = 0
    detect_calls = 0

    class FlakyCapture:
        def __init__(self, open_index):
            self.open_index = open_index
            self.grabs = 0

        def grab(self, region):
            self.grabs += 1
            if self.open_index == 1 and self.grabs == 2:
                raise RuntimeError("Windows stopped capturing the selected window.")
            return np.full((region[3], region[2], 3), self.open_index * 10 + self.grabs, dtype=np.uint8)

    @contextmanager
    def fake_open_capture(_hwnd):
        nonlocal capture_opens
        capture_opens += 1
        yield FlakyCapture(capture_opens)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    class FakeDetector:
        def detect_text(self, frame, *, size="medium"):
            nonlocal detect_calls
            detect_calls += 1
            return [((160, 195, 790, 230), 0.95)]

        def close(self):
            pass

    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]

    session, send, target = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=FakeDetector,
    )
    try:
        send("同じ。")
        first = _wait_for(session.poll)
        assert first.box == (160, 690, 790, 725)
        assert capture_opens == 1
        assert detect_calls == 1

        # Second distinct line hits capture error on existing handle -> reopens capture automatically.
        send("次。")
        second = _wait_for(session.poll)
        assert second.box == (160, 690, 790, 725)
        assert capture_opens == 2
        assert detect_calls == 2

        # Cache hit at matching dimensions reuses last valid box without calling detector again.
        send("同じ。")
        cached = _wait_for(session.poll)
        assert cached == live_text_hook.HookSubtitle("同じ。", "Vi: 同じ。", (1000, 900), (160, 690, 790, 725))
        assert detect_calls == 2
        assert capture_opens == 2

        # Window resize invalidates cached box on cache hit and re-runs detection.
        target.bounds.return_value = (0, 0, 1200, 900)
        send("次。")
        resized = _wait_for(session.poll)
        assert resized == live_text_hook.HookSubtitle("次。", "Vi: 次。", (1200, 900), (160, 690, 790, 725))
        assert detect_calls == 3
    finally:
        session.close()


def test_text_hook_capture_polls_briefly_when_frame_unchanged(monkeypatch, tmp_path):
    frame_a = np.full((900, 1000, 3), 10, dtype=np.uint8)
    frame_b = np.full((900, 1000, 3), 25, dtype=np.uint8)
    grab_sequence = iter([frame_a, frame_a, None, frame_b])
    seen_values = []

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: next(grab_sequence))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    class FakeDetector:
        def detect_text(self, frame, *, size="medium"):
            seen_values.append(int(frame[0, 0, 0]))
            return [((160, 195, 790, 230), 0.95)]

        def close(self):
            pass

    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]

    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=FakeDetector,
    )
    try:
        send("一行目。")
        assert _wait_for(session.poll).box == (160, 690, 790, 725)

        started = monotonic()
        send("二行目。")
        assert _wait_for(session.poll).box == (160, 690, 790, 725)
        elapsed = monotonic() - started

        assert seen_values == [10, 25]
        assert elapsed < 0.12
    finally:
        session.close()


def test_text_hook_preserves_dialogue_box_on_static_wgc_retranslation(monkeypatch, tmp_path):
    latest_frame = [np.full((900, 1000, 3), 42, dtype=np.uint8)]

    class StaticWgcCapture:
        def grab(self, region):
            frame, latest_frame[0] = latest_frame[0], None
            if frame is not None and frame.shape[:2] == (region[3], region[2]):
                return frame
            return None

    @contextmanager
    def fake_open_capture(_hwnd):
        yield StaticWgcCapture()

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    class FakeDetector:
        def detect_text(self, frame, *, size="medium"):
            return [((160, 195, 790, 230), 0.95)]

        def close(self):
            pass

    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate_contextual.side_effect = (
        lambda text, *, rules, **_: f"{rules or 'old'}: {text}"
    )

    session, send, target = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=FakeDetector, contextual=True,
    )
    try:
        send("一行目。")
        first = _wait_for(session.poll)
        assert first == live_text_hook.HookSubtitle(
            "一行目。", "old: 一行目。", (1000, 900), (160, 690, 790, 725),
        )
        assert latest_frame[0] is None

        # Static WGC window emits no new frames while configure_context clears cache and retranslates.
        session.configure_context(history_turns=1, rules="new")
        retranslated = _wait_for(session.poll)
        assert retranslated == live_text_hook.HookSubtitle(
            "一行目。", "new: 一行目。", (1000, 900), (160, 690, 790, 725),
        )

        # Window resize invalidates stale previous_frame so mismatched dimensions are not reused.
        target.bounds.return_value = (0, 0, 1280, 720)
        session.configure_context(history_turns=1, rules="resized")
        resized = _wait_for(session.poll)
        assert resized == live_text_hook.HookSubtitle("一行目。", "resized: 一行目。", None, None)
    finally:
        session.close()


def test_text_hook_close_suppresses_capture_warning(monkeypatch, tmp_path, caplog):
    import logging

    grab_entered = Event()
    grab_finished = Event()
    capture_closed = Event()

    class BlockingCapture:
        def grab(self, _region):
            grab_entered.set()
            capture_closed.wait(2)
            raise RuntimeError("capture closed during shutdown")

    @contextmanager
    def fake_open_capture(_hwnd):
        try:
            yield BlockingCapture()
        finally:
            capture_closed.set()

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)
    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]
    detector = SimpleNamespace(detect_text=lambda *_args, **_kwargs: [], close=lambda: None)

    caplog.set_level(logging.WARNING, logger=live_text_hook.__name__)
    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=lambda: detector,
    )
    original_grab_dialogue = session._grab_dialogue_frame

    def tracked_grab_dialogue():
        try:
            return original_grab_dialogue()
        finally:
            grab_finished.set()

    monkeypatch.setattr(session, "_grab_dialogue_frame", tracked_grab_dialogue)
    try:
        send("一行目。")
        assert grab_entered.wait(2)
    finally:
        session.close()

    assert grab_finished.wait(2)
    assert not any("Text hook window capture failed" in rec.message for rec in caplog.records)


def test_text_hook_failed_detector_closes_on_non_daemon_thread(monkeypatch, tmp_path):
    import threading

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: np.zeros((900, 1000, 3), dtype=np.uint8))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    locate_threads = []
    close_threads = []
    closed_event = Event()

    def make_detector():
        def detect_text(*_args, **_kwargs):
            locate_threads.append(threading.current_thread())
            raise RuntimeError("detector crashed")

        def close():
            close_threads.append((threading.current_thread(), threading.current_thread().daemon))
            closed_event.set()

        return SimpleNamespace(detect_text=detect_text, close=close)

    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]

    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=make_detector,
    )
    try:
        send("一行目。")
        assert _wait_for(session.poll).box is None
        assert closed_event.wait(2)
        assert len(locate_threads) == 1 and len(close_threads) == 1
        assert close_threads[0][0] is not locate_threads[0]
        assert close_threads[0][1] is False
    finally:
        session.close()


def test_text_hook_cache_hit_stale_revision_skips_submit_locate(monkeypatch, tmp_path):
    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: np.zeros((900, 1000, 3), dtype=np.uint8))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)
    detector = SimpleNamespace(
        detect_text=lambda *_args, **_kwargs: [((160, 195, 790, 230), 0.95)],
        close=lambda: None,
    )
    models = Mock(last_token_count=4)
    models.prepare = Mock()
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]

    session, send, target = _start_atri_hook_session(
        monkeypatch, tmp_path, lambda: models, detector_factory=lambda: detector,
    )
    try:
        send("同じ。")
        assert _wait_for(session.poll).box == (160, 690, 790, 725)
        send("別。")
        assert _wait_for(session.poll).source == "別。"

        submit_calls = []
        original_submit = session._submit_locate
        stale_checked = Event()

        def tracking_submit():
            submit_calls.append(True)
            return original_submit()

        monkeypatch.setattr(session, "_submit_locate", tracking_submit)

        def bounds_invalidating_revision():
            session.clear()
            stale_checked.set()
            return (0, 0, 1200, 900)

        target.bounds.side_effect = bounds_invalidating_revision
        send("同じ。")
        assert stale_checked.wait(2)
        # Ensure the worker finishes handling the stale revision before checking submit_calls.
        target.bounds.side_effect = None
        target.bounds.return_value = (0, 0, 1200, 900)
        send("次。")
        assert _wait_for(session.poll).source == "次。"
        # Only the uncached "次。" line should have submitted locate; stale-revision cache hit "同じ。" must not.
        assert len(submit_calls) == 1
    finally:
        session.close()


def test_text_hook_script_hit_skips_model_startup_and_records_history(monkeypatch, tmp_path):
    assert live_text_hook.HookSubtitle("a", "b").is_partial is False

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: np.zeros((900, 1000, 3), dtype=np.uint8))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)
    detect_calls = 0

    class FakeDetector:
        def detect_text(self, frame, *, size="medium"):
            nonlocal detect_calls
            detect_calls += 1
            return [((160, 195, 790, 230), 0.95), ((160, 235, 650, 270), 0.94)]

        def close(self):
            pass

    models = Mock(last_token_count=9)
    models.prepare = Mock()
    models.translate_contextual.side_effect = lambda text, **_: f"Vi: {text}"
    models_factory = Mock(side_effect=lambda: models)
    script = GameScript()
    script.replace((ScriptEntry("一行目。", "Dòng một."),))

    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, models_factory, detector_factory=FakeDetector,
        contextual=True, game_script=script,
    )
    try:
        send("一行目。")
        first = _wait_for(session.poll)
        assert first == live_text_hook.HookSubtitle(
            "一行目。", "Dòng một.", (1000, 900), (160, 690, 790, 765), is_partial=False,
        )
        models_factory.assert_not_called()
        models.translate_contextual.assert_not_called()
        assert detect_calls == 1
        assert len(session._cache) == 0
        assert list(session._history) == [("", "一行目。", "Dòng một.")]

        send("二行目。")
        second = _wait_for(session.poll)
        assert second == live_text_hook.HookSubtitle(
            "二行目。", "Vi: 二行目。", (1000, 900), (160, 690, 790, 765), is_partial=False,
        )
        models_factory.assert_called_once_with()
        assert models.translate_contextual.call_args.kwargs["history"] == (("", "一行目。", "Dòng một."),)
        assert list(session._history) == [
            ("", "一行目。", "Dòng một."),
            ("", "二行目。", "Vi: 二行目。"),
        ]
    finally:
        session.close()


def test_text_hook_streams_partials_and_cancels_on_new_line_keeping_worker_warm(monkeypatch, tmp_path):
    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: np.zeros((900, 1000, 3), dtype=np.uint8))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)
    detector = SimpleNamespace(
        detect_text=lambda *_args, **_kwargs: [((160, 195, 790, 230), 0.95)],
        close=lambda: None,
    )

    line1_started = Event()
    line1_cancelled = Event()
    cancel_lock_states = []
    closed = Event()

    class StreamingModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 0
            self.calls = []
            self.cancel_calls = 0
            self._active_on_partial = None

        def prepare(self):
            pass

        def cancel(self):
            self.cancel_calls += 1
            cancel_lock_states.append(session._condition._is_owned())
            line1_cancelled.set()
            if self._active_on_partial is not None:
                # Must not deadlock or overwrite newer revision when cancel fires concurrently.
                self._active_on_partial("Phần cũ bị hủy")

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.calls.append((text, history))
            self._active_on_partial = on_partial
            try:
                if text == "前提。":
                    self.last_token_count = 5
                    return "Vi: 前提。"
                if text == "最初の行":
                    assert on_partial is not None
                    on_partial("")
                    on_partial("   ")
                    assert session.poll() is None
                    on_partial("Một phần")
                    line1_started.set()
                    assert line1_cancelled.wait(3)
                    raise LiveRequestCancelled("cancelled by new line")
                on_partial("Dòng mới...")
                self.last_token_count = 14
                return "Dòng mới xong"
            finally:
                self._active_on_partial = None

        def close(self):
            closed.set()

    models = StreamingModels()
    models_factory = Mock(side_effect=lambda: models)
    session, send, _ = _start_atri_hook_session(
        monkeypatch, tmp_path, models_factory, detector_factory=lambda: detector, contextual=True,
    )
    try:
        send("前提。")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "前提。", "Vi: 前提。", (1000, 900), (160, 690, 790, 725), is_partial=False,
        )
        baseline_rev = session._published_revision

        send("最初の行")
        assert line1_started.wait(3)
        partial = _wait_for(session.poll)
        assert partial == live_text_hook.HookSubtitle(
            "最初の行", "Một phần", (1000, 900), (160, 690, 790, 725), is_partial=True,
        )
        assert list(session._history) == [("", "前提。", "Vi: 前提。")]
        assert len(session._cache) == 1
        assert session._published_revision == baseline_rev

        send("次の行")

        def poll_final():
            update = session.poll()
            return update if update is not None and not update.is_partial else None

        final = _wait_for(poll_final)
        assert final == live_text_hook.HookSubtitle(
            "次の行", "Dòng mới xong", (1000, 900), (160, 690, 790, 725), is_partial=False,
        )
        assert models.cancel_calls >= 1
        assert cancel_lock_states == [False] * len(cancel_lock_states)
        assert not closed.is_set()
        models_factory.assert_called_once_with()
        assert session.token_count == 14
        assert models.calls[2] == ("次の行", (("", "前提。", "Vi: 前提。"),))
        assert list(session._history) == [
            ("", "前提。", "Vi: 前提。"),
            ("", "次の行", "Dòng mới xong"),
        ]
        assert all("最初の行" not in key[0] and "Một phần" not in val for key, val in session._cache.items())
    finally:
        line1_cancelled.set()
        session.close()


def test_text_hook_configure_script_and_refresh_hot_swap_without_reconnecting_or_duplicating_history(
    monkeypatch, tmp_path,
):
    game = tmp_path / "Novel.exe"
    game.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)
    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    close_stdin = Mock(side_effect=lambda: messages.put(None))
    helper = Mock(stdout=events(), stdin=Mock(close=close_stdin))
    popen_calls = 0

    def fake_popen(*_args, **_kwargs):
        nonlocal popen_calls
        popen_calls += 1
        return helper

    monkeypatch.setattr(live_text_hook.subprocess, "Popen", fake_popen)

    inflight_started = Event()
    inflight_cancelled = Event()
    lock_owned_in_cancel = []
    closed = Event()

    class HotSwapModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 6
            self.calls = []
            self.block_next_line = None

        def cancel(self):
            lock_owned_in_cancel.append(session._condition._is_owned())
            inflight_cancelled.set()

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.calls.append((text, history))
            if self.block_next_line == text:
                inflight_started.set()
                assert inflight_cancelled.wait(3)
                raise LiveRequestCancelled("cancelled on configure_script")
            return f"Vi: {text}"

        def close(self):
            closed.set()

    models = HotSwapModels()
    session = live_text_hook.LiveTextHookSession(
        tmp_path, Mock(pid=7), lambda: models, game_path=game, contextual=True, history_turns=4,
    )
    session.start()

    def send(text):
        messages.put({"pid": 7, "hook": "Generic", "stream": "dialogue", "label": "Dialogue", "text": text})

    try:
        send("おはよう。")
        _wait_for(session.streams)
        session.select_stream("dialogue")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("おはよう。", "Vi: おはよう。")

        send("元気？")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("元気？", "Vi: 元気？")
        assert list(session._history) == [
            ("", "おはよう。", "Vi: おはよう。"),
            ("", "元気？", "Vi: 元気？"),
        ]
        calls_before_script = len(models.calls)

        script = GameScript()
        script.replace((ScriptEntry("元気？", "Khỏe không?"),))
        session.configure_script(script)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("元気？", "Khỏe không?", is_partial=False)
        assert popen_calls == 1
        close_stdin.assert_not_called()
        assert len(models.calls) == calls_before_script
        assert list(session._history) == [
            ("", "おはよう。", "Vi: おはよう。"),
            ("", "元気？", "Khỏe không?"),
        ]

        # Calling configure_script again with the same unchanged script on the same line preserves history.
        session.configure_script(script)
        sleep(0.05)
        assert session.poll() is None
        assert list(session._history) == [
            ("", "おはよう。", "Vi: おはよう。"),
            ("", "元気？", "Khỏe không?"),
        ]

        # Editing the active script and calling refresh_game_script updates immediately without duplicate history.
        script.replace((ScriptEntry("元気？", "Khỏe hẳn chưa?"),))
        session.refresh_game_script()
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("元気？", "Khỏe hẳn chưa?", is_partial=False)
        assert list(session._history) == [
            ("", "おはよう。", "Vi: おはよう。"),
            ("", "元気？", "Khỏe hẳn chưa?"),
        ]

        # Detaching script via configure_script(None) falls back to model without duplicating history.
        session.configure_script(None)
        detached = _wait_for(session.poll)
        assert detached == live_text_hook.HookSubtitle("元気？", "Vi: 元気？", is_partial=False)
        assert models.calls[-1] == ("元気？", (("", "おはよう。", "Vi: おはよう。"),))
        assert list(session._history) == [
            ("", "おはよう。", "Vi: おはよう。"),
            ("", "元気？", "Vi: 元気？"),
        ]
        assert popen_calls == 1

        # Hot-attaching script while an in-flight model call is running cancels cleanly outside lock.
        models.block_next_line = "おやすみ。"
        script_night = GameScript()
        script_night.replace((ScriptEntry("おやすみ。", "Chúc ngủ ngon."),))
        send("おやすみ。")
        assert inflight_started.wait(3)
        session.configure_script(script_night)
        swapped = _wait_for(session.poll)
        assert swapped == live_text_hook.HookSubtitle("おやすみ。", "Chúc ngủ ngon.", is_partial=False)
        assert lock_owned_in_cancel == [False]
        assert not closed.is_set()
        assert popen_calls == 1
        assert list(session._history) == [
            ("", "おはよう。", "Vi: おはよう。"),
            ("", "元気？", "Vi: 元気？"),
            ("", "おやすみ。", "Chúc ngủ ngon."),
        ]

        # Calling configure_script twice in succession with different scripts on the same line never duplicates history.
        script_night_alt = GameScript()
        script_night_alt.replace((ScriptEntry("おやすみ。", "Ngủ ngon nhé."),))
        session.configure_script(script_night_alt)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("おやすみ。", "Ngủ ngon nhé.", is_partial=False)
        assert list(session._history) == [
            ("", "おはよう。", "Vi: おはよう。"),
            ("", "元気？", "Vi: 元気？"),
            ("", "おやすみ。", "Ngủ ngon nhé."),
        ]
    finally:
        inflight_cancelled.set()
        session.close()


def test_text_hook_control_actions_cancel_inflight_outside_lock(monkeypatch, tmp_path):
    started = Event()
    cancelled = Event()
    lock_states = []
    closed = Event()

    class CancellableModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 3
            self.block_text = None

        def cancel(self):
            lock_states.append(session._condition._is_owned())
            cancelled.set()

        def translate_contextual(self, text, **_):
            if text == self.block_text:
                self.block_text = None
                started.set()
                assert cancelled.wait(3)
                raise LiveRequestCancelled("cancelled")
            return f"Vi: {text}"

        def close(self):
            closed.set()

    models = CancellableModels()
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("s1", "Line 1")
        send("s2", "Line 2")
        _wait_for(lambda: len(session.streams()) == 2)

        # 1. clear() cancels inflight outside lock.
        models.block_text = "Line 1"
        session.select_stream("s1")
        assert started.wait(3)
        session.clear()
        assert cancelled.wait(3)
        assert not closed.is_set()

        # 2. clear_context() cancels inflight outside lock.
        started.clear()
        cancelled.clear()
        models.block_text = "Line 3"
        send("s1", "Line 3")
        assert started.wait(3)
        session.clear_context()
        assert cancelled.wait(3)
        assert not closed.is_set()

        # 3. configure_context() cancels inflight outside lock and retranslates line.
        started.clear()
        cancelled.clear()
        models.block_text = "Line 4"
        send("s1", "Line 4")
        assert started.wait(3)
        session.configure_context(history_turns=1, rules="new-rules")
        assert cancelled.wait(3)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("Line 4", "Vi: Line 4", is_partial=False)
        assert not closed.is_set()

        # 4. select_stream() cancels inflight outside lock and translates new stream on warm models.
        started.clear()
        cancelled.clear()
        models.block_text = "Line 4b"
        send("s1", "Line 4b")
        assert started.wait(3)
        session.select_stream("s2")
        assert cancelled.wait(3)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("Line 2", "Vi: Line 2", is_partial=False)
        assert not closed.is_set()

        # 5. close() cancels inflight outside lock before closing models.
        started.clear()
        cancelled.clear()
        models.block_text = "Line 5"
        send("s2", "Line 5")
        assert started.wait(3)
        session.close()
        assert cancelled.wait(3)
        assert closed.wait(3)
        assert len(lock_states) == 5
        assert all(not owned for owned in lock_states)
    finally:
        cancelled.set()
        session.close()


def test_text_hook_clears_stale_partial_when_final_translation_is_empty_or_whitespace(monkeypatch, tmp_path):
    class PartialThenEmptyModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 1
            self.replies = iter(["", "   ", "Final valid"])
            self.calls = 0

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            if on_partial is not None:
                on_partial("tmp")
            self.calls += 1
            return next(self.replies)

        def close(self):
            pass

    models = PartialThenEmptyModels()
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        # Line 1: emits partial "tmp", final is "" -> poll() must NOT return stale partial.
        send("s1", "Line 1")
        _wait_for(session.streams)
        session.select_stream("s1")
        _wait_for(lambda: models.calls >= 1)
        sleep(0.05)
        assert session.poll() is None
        assert list(session._history) == []

        # Line 2: emits partial "tmp", final is "   " -> poll() must NOT return stale partial.
        send("s1", "Line 2")
        _wait_for(lambda: models.calls >= 2)
        sleep(0.05)
        assert session.poll() is None
        assert list(session._history) == []

        # Line 3: normal final translation still publishes cleanly.
        send("s1", "Line 3")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("Line 3", "Final valid", is_partial=False)
        assert list(session._history) == [("", "Line 3", "Final valid")]
    finally:
        session.close()


def test_text_hook_emit_partial_keeps_located_size_none_without_stale_cached_box(monkeypatch, tmp_path):
    from concurrent.futures import Future

    partial_emitted = Event()
    release_translate = Event()

    class LocateAwareModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 4

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            assert on_partial is not None
            on_partial("Đang dịch...")
            partial_emitted.set()
            assert release_translate.wait(3)
            return "Xong."

        def close(self):
            pass

    game = tmp_path / "Novel.exe"
    game.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)
    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    models = LocateAwareModels()
    target = Mock(pid=7, bounds=lambda: (0, 0, 1280, 720))
    session = live_text_hook.LiveTextHookSession(
        tmp_path, target, lambda: models, game_path=game, contextual=True,
        detector_factory=lambda: Mock(close=lambda: None),
    )
    locate_future = Future()
    locate_future.set_result(((1280, 720), None))
    monkeypatch.setattr(session, "_submit_locate", lambda: locate_future)
    session._last_box = ((1280, 720), (100, 500, 1180, 680))
    session.start()
    try:
        messages.put({"pid": 7, "hook": "Generic", "stream": "s1", "label": "S1", "text": "Text 1"})
        _wait_for(session.streams)
        session.select_stream("s1")
        assert partial_emitted.wait(3)
        partial = _wait_for(session.poll)
        assert partial == live_text_hook.HookSubtitle(
            "Text 1", "Đang dịch...", (1280, 720), None, is_partial=True,
        )
        release_translate.set()
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "Text 1", "Xong.", (1280, 720), None, is_partial=False,
        )
    finally:
        release_translate.set()
        session.close()


def test_text_hook_keyed_cancel_passes_active_request_id_and_skips_idle_client(monkeypatch, tmp_path):
    entered = Event()
    release = Event()

    class KeyedHookModels:
        supports_streaming = True

        def __init__(self):
            self.active_request_id = None
            self.cancel_args = []
            self.last_token_count = 1

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            if text == "Line 1" and not release.is_set():
                self.active_request_id = 77
                entered.set()
                assert release.wait(3)
                self.active_request_id = None
                raise LiveRequestCancelled("cancelled")
            return f"Vi: {text}"

        def cancel(self, request_id=None):
            self.cancel_args.append(request_id)
            release.set()

        def close(self):
            pass

    models = KeyedHookModels()
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        # Idle client (active_request_id=None) skips cancel().
        session._invoke_cancel(*session._capture_inflight(models))
        assert models.cancel_args == []

        send("s1", "Line 1")
        _wait_for(session.streams)
        session.select_stream("s1")
        assert entered.wait(3)
        session.clear()
        assert models.cancel_args == [77]
    finally:
        release.set()
        session.close()


def test_text_hook_configure_temperature_clears_cache_retranslates_without_duplicating_history(
    monkeypatch, tmp_path,
):
    class TempHookModels:
        def __init__(self):
            self.temp = 0.0
            self.calls = []
            self.closed = 0
            self.last_token_count = 15

        def set_qwen_temperature(self, temperature: float) -> None:
            self.temp = temperature

        def translate_contextual(self, text, *, role, rules, speaker, history):
            self.calls.append((self.temp, text, tuple(history)))
            return f"t={self.temp}:{text}"

        def close(self):
            self.closed += 1

    models = TempHookModels()
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("s1", "こんにちは")
        _wait_for(session.streams)
        session.select_stream("s1")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "こんにちは", "t=0.0:こんにちは", None, None,
        )
        assert models.calls == [(0.0, "こんにちは", ())]

        session.configure_temperature(0.6)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "こんにちは", "t=0.6:こんにちは", None, None,
        )
        assert models.closed == 0
        # Retranslating the active line must not include its own prior 0.0 translation in history.
        assert models.calls[-1] == (0.6, "こんにちは", ())

        # Subsequent turn sees only the single 0.6 turn in history.
        send("s1", "ありがとう")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "ありがとう", "t=0.6:ありがとう", None, None,
        )
        assert models.calls[-1] == (0.6, "ありがとう", (("", "こんにちは", "t=0.6:こんにちは"),))
    finally:
        session.close()

