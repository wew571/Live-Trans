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
            sys.executable, "-I", str(tmp_path / "core/hook/worker.py"),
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


@pytest.mark.parametrize("contextual", [False, True])
def test_hook_invalid_output_does_not_enter_cache_or_history(monkeypatch, tmp_path, contextual):
    models = SimpleNamespace(
        translate=lambda texts: ["<think>hidden</think>"] * len(texts),
        translate_contextual=lambda text, **kw: "<think>hidden</think>",
        last_token_count=0,
        close=lambda: None,
    )
    session, send = _game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=contextual)
    try:
        send("dialogue", "こんにちは。")
        _wait_for(session.streams)
        session.select_stream("dialogue")
        _wait_for(lambda: session._slots[0].active_items or session._slots[0].pending_items == [])
        assert session.poll() is None
        assert not session._cache
        assert not session._history
    finally:
        session.close()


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


def _frida_game_session(monkeypatch, root, game, models, *, contextual=False):
    game.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game)
    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)
    session = live_text_hook.LiveTextHookSession(
        root, Mock(pid=7), lambda: models, game_path=game, contextual=contextual,
    )
    session.start()

    def send_event(stream, text, **extra):
        payload = {
            "pid": 7,
            "hook": "Generic",
            "stream": stream,
            "label": stream.title(),
            "text": text,
        }
        payload.update(extra)
        messages.put(payload)

    return session, send_event


def test_auto_select_vm_stream_translates_immediately_with_speaker_and_persists_stream(monkeypatch, tmp_path):
    assert live_text_hook.AtriDialogue(7).read({"pid": 7, "hook": "Kirikiri", "text": "ありがとう。"}) == "ありがとう。"

    game = tmp_path / "RenPyNovel.exe"
    calls = []
    models = Mock(last_token_count=6)

    def translate_contextual(text, *, role, rules, speaker, history):
        calls.append((speaker, text, history, rules))
        prefix = f"[{speaker}] " if speaker else ""
        return f"{prefix}Vi: {text}"

    models.translate_contextual.side_effect = translate_contextual
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    try:
        send_event("gdi:TextOutW", "Menu", hook="GDI", priority=10, auto_select=False)
        _wait_for(lambda: len(session.streams()) == 1)
        assert session.selected_stream is None
        assert calls == []

        send_event(
            "renpy:say", "こんにちは。", hook="RenPy",
            speaker="  アトリ \n ", priority=100, auto_select=True,
        )
        first = _wait_for(session.poll)
        assert session.selected_stream == "renpy:say"
        assert first == live_text_hook.HookSubtitle("こんにちは。", "[アトリ] Vi: こんにちは。")
        assert calls == [("アトリ", "こんにちは。", (), "")]

        send_event(
            "renpy:say", "おはよう。", hook="RenPy",
            speaker="夏生", priority=100, auto_select=True,
        )
        second = _wait_for(session.poll)
        assert second == live_text_hook.HookSubtitle("おはよう。", "[夏生] Vi: おはよう。")
        assert calls[-1] == (
            "夏生",
            "おはよう。",
            (("アトリ", "こんにちは。", "[アトリ] Vi: こんにちは。"),),
            "",
        )
    finally:
        session.close()

    # Subsequent session restores the persisted stream and ignores competing auto_select streams.
    restored, send_restored = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    try:
        send_restored("other:vm", "別のストリーム", hook="RenPy", auto_select=True)
        _wait_for(restored.streams)
        assert restored.selected_stream is None

        send_restored("renpy:say", "ただいま。", hook="RenPy", speaker="アトリ")
        resumed = _wait_for(restored.poll)
        assert restored.selected_stream == "renpy:say"
        assert resumed == live_text_hook.HookSubtitle("ただいま。", "[アトリ] Vi: ただいま。")
    finally:
        restored.close()


def test_same_utterance_with_different_speaker_is_not_dropped_as_duplicate(monkeypatch, tmp_path):
    game = tmp_path / "DialogueGame.exe"
    calls = []
    models = Mock(last_token_count=5)

    def translate_contextual(text, *, role, rules, speaker, history):
        calls.append((speaker, text, history, rules))
        tag = speaker or "narrator"
        return f"{rules or 'base'}:{tag}:{text}"

    models.translate_contextual.side_effect = translate_contextual
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    try:
        send_event("vm:say", "うん。", speaker="アトリ", auto_select=True)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("うん。", "base:アトリ:うん。")
        assert len(calls) == 1

        # Exact same speaker and normalized text is dropped as duplicate.
        send_event("vm:say", "  うん。 \r\n", speaker="  アトリ ")
        sleep(0.05)
        assert session.poll() is None
        assert len(calls) == 1

        # Same utterance spoken by a different speaker must NOT be dropped.
        send_event("vm:say", "うん。", speaker="夏生")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("うん。", "base:夏生:うん。")
        assert len(calls) == 2
        assert calls[-1] == ("夏生", "うん。", (("アトリ", "うん。", "base:アトリ:うん。"),), "")

        # Same utterance transitioning to unnamed narration (speaker="") must NOT be dropped either.
        send_event("vm:say", "うん。")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("うん。", "base:narrator:うん。")
        assert len(calls) == 3
        assert calls[-1][0] == ""

        # Re-queueing on context/temperature change preserves the active line's speaker.
        send_event("vm:say", "またね。", speaker="アトリ")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("またね。", "base:アトリ:またね。")
        session.configure_context(history_turns=2, rules="updated")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("またね。", "updated:アトリ:またね。")
        assert calls[-1] == ("アトリ", "またね。", (), "updated")
    finally:
        session.close()


def test_streams_are_ordered_by_priority_descending_preserving_insertion_ties(monkeypatch, tmp_path):
    game = tmp_path / "PriorityGame.exe"
    models = Mock(last_token_count=4)
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=False)
    try:
        send_event("gdi_a", "Line 1", priority=10)
        send_event("unranked_a", "Line 2")
        send_event("bool_prio", "Line 3", priority=True)
        send_event("vm_primary", "Line 4", priority=100)
        send_event("gdi_b", "Line 5", priority=10)
        send_event("engine_mid", "Line 6", priority=50)
        # Updating an existing stream preserves both its max priority and its tie-break order.
        send_event("gdi_a", "Line 1 updated")

        _wait_for(lambda: len(session.streams()) == 6 and dict((s.id, s.preview) for s in session.streams()).get("gdi_a") == "Line 1 updated")
        assert [s.id for s in session.streams()] == [
            "vm_primary",
            "engine_mid",
            "gdi_a",
            "gdi_b",
            "unranked_a",
            "bool_prio",
        ]
    finally:
        session.close()


def test_cancelled_transient_noise_event_does_not_retranslate_or_duplicate_active_line_in_history(
    monkeypatch, tmp_path,
):
    noise_started = Event()
    noise_cancelled = Event()

    class TransientCancelModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 12
            self.calls = []

        def cancel(self, request_id=None):
            noise_cancelled.set()

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.calls.append((speaker, text, tuple(history)))
            if text == "ログ":
                noise_started.set()
                assert noise_cancelled.wait(3)
                raise LiveRequestCancelled("transient hover cancelled by active dialogue redraw")
            return f"Vi#{len(self.calls)}: {text}"

        def close(self):
            pass

    models = TransientCancelModels()
    game = tmp_path / "ATRI-MyDearMoments-.exe"
    (tmp_path / "data.xp3").touch()
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    dialogue_line = "最初はその予定だったらしい。"
    try:
        # 1. Active dialogue line publishes once.
        send_event("krkr:glyph|ATRI+0x168638", dialogue_line, hook="Kirikiri")
        first = _wait_for(session.poll)
        assert first == live_text_hook.HookSubtitle(dialogue_line, f"Vi#1: {dialogue_line}", is_partial=False)
        assert len(models.calls) == 1
        assert list(session._history) == [("", dialogue_line, f"Vi#1: {dialogue_line}")]

        # 2. A transient UI hover ("ログ") fires on the same GDI RVA stream and is immediately
        # cancelled when the active dialogue line re-emits before "ログ" ever finishes.
        send_event("krkr:glyph|ATRI+0x168638", "ログ", hook="Kirikiri")
        assert noise_started.wait(3)
        send_event("krkr:glyph|ATRI+0x168638", dialogue_line, hook="Kirikiri")
        assert noise_cancelled.wait(3)

        # Subtitle must restore from cache using the prior history without re-invoking the LLM
        # or polluting _history with duplicate copies of the same line.
        restored = _wait_for(session.poll)
        assert restored == live_text_hook.HookSubtitle(dialogue_line, f"Vi#1: {dialogue_line}", is_partial=False)
        assert len(models.calls) == 2  # Only initial line + cancelled "ログ", zero duplicate LLM calls
        assert list(session._history) == [("", dialogue_line, f"Vi#1: {dialogue_line}")]
    finally:
        noise_cancelled.set()
        session.close()


def test_saved_gdi_fallback_stream_auto_upgrades_to_primary_kirikiri_tjs_stream(monkeypatch, tmp_path):
    game = tmp_path / "ATRI-MyDearMoments-.exe"
    game.touch()
    (tmp_path / "data.xp3").touch()

    # Simulate stale GDI cache-miss stream persisted from an earlier fallback run.
    stream_path = live_text_hook._stream_setting(tmp_path, game.resolve())
    live_text_hook._write_setting(
        stream_path,
        json.dumps("krkr:glyph|ATRI-MyDearMoments-.exe+0x16885a"),
    )

    calls = []
    models = Mock(last_token_count=9)

    def translate_contextual(text, *, role, rules, speaker, history):
        calls.append((speaker, text, tuple(history)))
        prefix = f"[{speaker}] " if speaker else ""
        return f"{prefix}Vi: {text}"

    models.translate_contextual.side_effect = translate_contextual
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    try:
        send_event(
            "krkr:tjs_text",
            "「アトリちゃんはどれやりたい？」",
            hook="Kirikiri",
            label="Kirikiri · Lời thoại (krkr:tjs_text)",
            speaker="キャサリン",
            auto_select=True,
            priority=100,
        )
        sub = _wait_for(session.poll)
        assert session.selected_stream == "krkr:tjs_text"
        assert sub == live_text_hook.HookSubtitle(
            "「アトリちゃんはどれやりたい？」",
            "[キャサリン] Vi: 「アトリちゃんはどれやりたい？」",
            is_partial=False,
        )
        assert calls == [("キャサリン", "「アトリちゃんはどれやりたい？」", ())]
        assert live_text_hook._load_stream_setting(stream_path) == "krkr:tjs_text"

        # Also ensure AtriDialogue does not drop identical short replies spoken by a different speaker.
        send_event(
            "krkr:tjs_text",
            "「うん！」",
            hook="Kirikiri",
            speaker="アトリ",
            auto_select=True,
            priority=100,
        )
        assert _wait_for(session.poll).translation == "[アトリ] Vi: 「うん！」"

        send_event(
            "krkr:tjs_text",
            "「うん！」",
            hook="Kirikiri",
            speaker="夏生",
            auto_select=True,
            priority=100,
        )
        assert _wait_for(session.poll).translation == "[夏生] Vi: 「うん！」"
    finally:
        session.close()


def test_leading_ellipsis_sentence_recovers_when_model_truncates_to_dots_and_keeps_dots_out_of_history(
    monkeypatch, tmp_path,
):
    class EllipsisTruncatingModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 24
            self.calls = []

        def cancel(self, request_id=None):
            pass

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.calls.append((speaker, text, tuple(history)))
            if text == "「……っ」":
                if on_partial is not None:
                    on_partial('"..."')
                return '"..."'
            # Simulate Qwen stopping right after '"..."' whenever input starts with '「……'
            if text.startswith("「……"):
                if on_partial is not None:
                    on_partial('"')
                    on_partial('"..."')
                return '"..."'
            if text == "「お別れって、ただたんに悲しいものと思ってました」":
                if on_partial is not None:
                    on_partial('"Em từng nghĩ')
                return '"Em từng nghĩ rằng lời tạm biệt chỉ đơn thuần là điều buồn."'
            if text == "「悲しさに変わりはありませんが、それって、楽しかったからなんですね」":
                return '"Nỗi buồn vẫn còn đó, nhưng là vì khoảng thời gian ấy đã rất vui nhỉ."'
            return f"Vi: {text}"

        def close(self):
            pass

    models = EllipsisTruncatingModels()
    game = tmp_path / "ATRI-MyDearMoments-.exe"
    (tmp_path / "data.xp3").touch()
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)

    def poll_final():
        sub = session.poll()
        return sub if sub is not None and not sub.is_partial else None

    try:
        # 1. Genuine 1-kana sigh "「……っ」" -> displays '"..."' on screen, but MUST NOT enter _history!
        send_event("krkr:tjs_text", "「……っ」", hook="Kirikiri", speaker="アトリ", auto_select=True, priority=100)
        sigh_sub = _wait_for(poll_final)
        assert sigh_sub == live_text_hook.HookSubtitle("「……っ」", '"..."', is_partial=False)
        assert list(session._history) == []

        # 2. Substantive sentence starting with "「……" that initially truncates to '"..."'
        #    must auto-retry with leading ellipsis stripped and restore "..." inside the opening quote!
        line1 = "「……お別れって、ただたんに悲しいものと思ってました」"
        send_event("krkr:tjs_text", line1, hook="Kirikiri", speaker="アトリ", auto_select=True, priority=100)
        sub1 = _wait_for(poll_final)
        assert sub1 == live_text_hook.HookSubtitle(
            line1,
            '"...Em từng nghĩ rằng lời tạm biệt chỉ đơn thuần là điều buồn."',
            is_partial=False,
        )
        assert list(session._history) == [
            ("アトリ", line1, '"...Em từng nghĩ rằng lời tạm biệt chỉ đơn thuần là điều buồn."'),
        ]

        # 3. Second leading-ellipsis sentence also recovers cleanly and sees full prior translation in history.
        line2 = "「……悲しさに変わりはありませんが、それって、楽しかったからなんですね」"
        send_event("krkr:tjs_text", line2, hook="Kirikiri", speaker="アトリ", auto_select=True, priority=100)
        sub2 = _wait_for(poll_final)
        assert sub2 == live_text_hook.HookSubtitle(
            line2,
            '"...Nỗi buồn vẫn còn đó, nhưng là vì khoảng thời gian ấy đã rất vui nhỉ."',
            is_partial=False,
        )
        assert models.calls[-1][2] == (
            ("アトリ", line1, '"...Em từng nghĩ rằng lời tạm biệt chỉ đơn thuần là điều buồn."'),
        )
    finally:
        session.close()


def test_dual_stream_speaker_pairing_combines_nameplate_and_dialogue_into_single_llm_call(
    monkeypatch, tmp_path,
):
    from core.hook.auto_hook_store import load_game_hook_config

    now = [1000.0]
    monkeypatch.setattr(live_text_hook, "monotonic", lambda: now[0])

    game = tmp_path / "UnityVN.exe"
    speaker_stream = "unity:tmp_text|GameAssembly.dll+0x100"
    dialogue_stream = "unity:tmp_text|GameAssembly.dll+0x200"

    late_started = Event()
    late_cancelled = Event()
    cancel_lock_states = []
    calls = []

    class PairingModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 7
            self.block_speakerless_line = None

        def cancel(self, request_id=None):
            cancel_lock_states.append(session._condition._is_owned())
            late_cancelled.set()

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            calls.append((speaker, text, tuple(history)))
            if text == self.block_speakerless_line and speaker == "":
                self.block_speakerless_line = None
                late_started.set()
                assert late_cancelled.wait(3)
                raise LiveRequestCancelled("cancelled by late speaker catchup")
            prefix = f"[{speaker}] " if speaker else ""
            return f"{prefix}Vi: {text}"

        def close(self):
            pass

    models = PairingModels()
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    try:
        assert session.selected_speaker_stream is None

        # Multi-widget Unity streams arrive with auto_select=False: neither hijacks dialogue.
        send_event(speaker_stream, "アトリ", hook="Unity", priority=40, auto_select=False)
        send_event(dialogue_stream, "「よろしくね！」", hook="Unity", priority=85, auto_select=False)
        _wait_for(lambda: len(session.streams()) == 2)
        assert session.selected_stream is None
        assert session.selected_speaker_stream is None
        assert calls == []

        # Manual selection of dialogue stream translates without speaker first (auto mode, no event speaker).
        session.select_stream(dialogue_stream)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "「よろしくね！」", "Vi: 「よろしくね！」",
        )
        assert calls == [("", "「よろしくね！」", ())]

        # Validation: cannot pair dialogue stream with itself or an unknown stream.
        with pytest.raises(ValueError):
            session.select_speaker_stream(dialogue_stream)
        with pytest.raises(ValueError):
            session.select_speaker_stream("unity:tmp_text|unknown")

        # Selecting speaker stream seeds from _stream_events and immediately re-translates current line.
        now[0] += 5.0
        session.select_speaker_stream(speaker_stream)
        assert session.selected_speaker_stream == speaker_stream
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "「よろしくね！」", "[アトリ] Vi: 「よろしくね！」",
        )
        assert calls[-1] == ("アトリ", "「よろしくね！」", ())

        # Next turn: speaker arrives 20 ms BEFORE dialogue -> 1 single LLM call with speaker="夏生".
        calls_before = len(calls)
        now[0] += 2.0
        send_event(speaker_stream, "  夏生 \n", hook="Unity", priority=40, auto_select=False)
        sleep(0.03)
        assert session.poll() is None
        assert len(calls) == calls_before

        now[0] += 0.02
        send_event(dialogue_stream, "「おはよう！」", hook="Unity", priority=85, auto_select=False)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "「おはよう！」", "[夏生] Vi: 「おはよう！」",
        )
        assert len(calls) == calls_before + 1
        assert calls[-1][0] == "夏生"
        assert calls[-1][1] == "「おはよう！」"

        # Narrator turn 800 ms later (> 600 ms window) without speaker event -> speaker decays to "".
        now[0] += 0.80
        send_event(dialogue_stream, "静かな朝だった。", hook="Unity", priority=85, auto_select=False)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "静かな朝だった。", "Vi: 静かな朝だった。",
        )
        assert calls[-1][0] == ""

        # Late speaker arriving > 80 ms (150 ms) after narrator line must NOT retroactively overwrite narrator.
        calls_after_narrator = len(calls)
        now[0] += 0.15
        send_event(speaker_stream, "キャサリン", hook="Unity", priority=40, auto_select=False)
        sleep(0.03)
        assert session.poll() is None
        assert len(calls) == calls_after_narrator

        # Late-speaker catchup (<= 80 ms): dialogue arrives first (after prior speaker expired),
        # then speaker arrives 30 ms later -> cancels speakerless request and re-runs with nameplate!
        now[0] += 1.0
        models.block_speakerless_line = "「待って！」"
        send_event(dialogue_stream, "「待って！」", hook="Unity", priority=85, auto_select=False)
        assert late_started.wait(3)
        now[0] += 0.03
        send_event(speaker_stream, "アトリ", hook="Unity", priority=40, auto_select=False)
        assert late_cancelled.wait(3)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "「待って！」", "[アトリ] Vi: 「待って！」",
        )
        assert all(not owned for owned in cancel_lock_states)
        assert list(session._history)[-1] == ("アトリ", "「待って！」", "[アトリ] Vi: 「待って！」")
        assert not any(h[0] == "" and h[1] == "「待って！」" for h in session._history)

        # Explicit Off ("") suppresses even embedded event["speaker"].
        session.select_speaker_stream("")
        assert session.selected_speaker_stream == ""
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "「待って！」", "Vi: 「待って！」",
        )
        send_event(
            dialogue_stream, "「本当に？」", hook="Unity",
            speaker="キャサリン", priority=85, auto_select=False,
        )
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "「本当に？」", "Vi: 「本当に？」",
        )
        assert calls[-1][0] == ""

        # Auto (None) restores embedded event["speaker"].
        session.select_speaker_stream(None)
        assert session.selected_speaker_stream is None
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle(
            "「本当に？」", "[キャサリン] Vi: 「本当に？」",
        )
        assert calls[-1][0] == "キャサリン"

        # Switching dialogue stream onto the currently selected speaker stream auto-resets speaker to None.
        session.select_speaker_stream(speaker_stream)
        assert session.selected_speaker_stream == speaker_stream
        _wait_for(session.poll)
        session.select_stream(speaker_stream)
        assert session.selected_stream == speaker_stream
        assert session.selected_speaker_stream is None
        saved_after_collision = load_game_hook_config(tmp_path, game.resolve())
        assert saved_after_collision.dialogue_stream == speaker_stream
        assert saved_after_collision.speaker_stream is None
    finally:
        late_cancelled.set()
        session.close()


def test_saved_hook_config_persists_across_sessions_and_loads_legacy_string(monkeypatch, tmp_path):
    from core.hook.auto_hook_store import SavedHookConfig, load_game_hook_config, save_hook_config

    game = tmp_path / "PersistVN.exe"
    game.touch()
    resolved_game = game.resolve()
    stream_path = live_text_hook._stream_setting(tmp_path, resolved_game)

    # 1. Legacy plain JSON string file loads cleanly and preserves auto_hooks once upgraded.
    live_text_hook._write_setting(stream_path, json.dumps("dlg:main"))
    assert live_text_hook._load_stream_setting(stream_path) == "dlg:main"

    save_hook_config(
        stream_path,
        SavedHookConfig(
            dialogue_stream="dlg:main",
            speaker_stream="dlg:name",
            auto_hooks=("auto:PersistVN.exe+0x1234|rcx|utf-16-le",),
        ),
    )
    assert live_text_hook._load_stream_setting(stream_path) == "dlg:main"

    calls = []
    models = Mock(last_token_count=4)
    models.prepare = Mock()

    def translate_contextual(text, *, role, rules, speaker, history):
        calls.append((speaker, text))
        return f"[{speaker}] {text}" if speaker else f"Vi: {text}"

    models.translate_contextual.side_effect = translate_contextual

    # 2. Restored session automatically pairs saved speaker_stream & dialogue_stream and keeps auto_hooks.
    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    try:
        send_event("dlg:name", "アトリ", priority=40, auto_select=False)
        send_event("dlg:main", "「ただいま！」", priority=85, auto_select=False)
        sub = _wait_for(session.poll)
        assert session.selected_stream == "dlg:main"
        assert session.selected_speaker_stream == "dlg:name"
        assert sub == live_text_hook.HookSubtitle("「ただいま！」", "[アトリ] 「ただいま！」")

        # Switching speaker to explicit Off ("") persists speaker="" while preserving saved auto_hooks!
        session.select_speaker_stream("")
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("「ただいま！」", "Vi: 「ただいま！」")
        persisted = load_game_hook_config(tmp_path, resolved_game)
        assert persisted == SavedHookConfig(
            dialogue_stream="dlg:main",
            speaker_stream="",
            auto_hooks=("auto:PersistVN.exe+0x1234|rcx|utf-16-le",),
        )
    finally:
        session.close()

    # 3. Next session restores speaker_stream="" immediately on startup, suppressing embedded speaker on line 1.
    session_off, send_off = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=True)
    try:
        send_off("dlg:main", "「おかえり！」", speaker="夏生", priority=85, auto_select=False)
        sub_off = _wait_for(session_off.poll)
        assert session_off.selected_speaker_stream == ""
        assert sub_off == live_text_hook.HookSubtitle("「おかえり！」", "Vi: 「おかえり！」")
    finally:
        session_off.close()


def test_discover_hooks_via_ocr_uses_isolated_probe_client_writes_stdin_command_and_persists_auto_hook(
    monkeypatch, tmp_path,
):
    from core.hook.auto_hook_store import load_game_hook_config

    game = tmp_path / "CustomNative.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    frame = np.full((800, 1200, 3), 32, dtype=np.uint8)

    @contextmanager
    def fake_open_capture(hwnd):
        assert hwnd == 202
        yield SimpleNamespace(grab=lambda _region: frame)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()
    stdin_writes = []
    stdin_flushed = Event()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    class FakeStdin:
        def write(self, data):
            stdin_writes.append(data)
            return len(data)

        def flush(self):
            stdin_flushed.set()

        def close(self):
            messages.put(None)

    helper = Mock(stdout=events(), stdin=FakeStdin())
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    probe_ocr_shapes = []
    probe_closed = Event()

    class IsolatedOcrProbe:
        def ocr(self, img):
            probe_ocr_shapes.append(img.shape)
            if img.shape[0] < 800:
                # Lower band contains only short < 4 char UI label -> triggers full-frame fallback!
                return [((10, 10, 60, 30), "はい")]
            return [
                ((20, 20, 80, 45), "SKIP"),
                ((100, 520, 980, 560), "「おはようございます、夏生さん！」"),
                ((100, 570, 860, 610), "静かな朝の海が輝いていた。"),
                ((100, 620, 740, 660), "アトリは嬉しそうに笑った。"),
            ]

        def close(self):
            probe_closed.set()

    models = Mock(last_token_count=5)
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]
    models.ocr = Mock(side_effect=AssertionError("self._models.ocr must NEVER be called"))

    target = Mock(pid=7, hwnd=202)
    target.bounds.return_value = (0, 0, 1200, 800)

    probe_factory = Mock(side_effect=IsolatedOcrProbe)
    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        game_path=resolved_game,
        ocr_probe_factory=probe_factory,
    )
    session.start()
    try:
        # Ensure worker reader loop is up and stream_path is initialized via a non-fatal status event.
        messages.put({
            "pid": 7,
            "status": "watchdog_no_stream",
            "message": "Chưa thấy luồng chữ tự động — hãy bấm 'Tự dò bằng OCR'.",
        })
        first_notice = _wait_for(session.poll_hook_notice)
        assert first_notice == (
            "watchdog_no_stream",
            "Chưa thấy luồng chữ tự động — hãy bấm 'Tự dò bằng OCR'.",
        )
        assert session.poll_hook_notice() is None

        assert session.discover_hooks_via_ocr() is True
        assert stdin_flushed.wait(3)
        assert probe_closed.wait(3)
        models.ocr.assert_not_called()
        probe_factory.assert_called_once_with()

        # Cropped lower band [int(800*0.50) : int(800*0.96)] = 400..768 -> height 368, followed by full 800.
        assert probe_ocr_shapes == [(368, 1200, 3), (800, 1200, 3)]
        assert len(stdin_writes) == 1
        assert stdin_writes[0].endswith("\n")
        cmd = json.loads(stdin_writes[0])
        assert cmd["cmd"] == "discover"
        assert cmd["samples"] == [
            "「おはようございます、夏生さん！」",
            "静かな朝の海が輝いていた。",
            "アトリは嬉しそうに笑った。",
        ]

        # Worker emits discovering -> discovered with valid auto_hook spec (plus one malformed spec ignored).
        messages.put({
            "pid": 7,
            "status": "discovering",
            "message": "Đang quét RAM tìm hàm thoại bằng OCR...",
        })
        auto_spec = "auto:CustomNative.exe+0x4020|rcx|utf-16-le"
        messages.put({
            "pid": 7,
            "status": "discovered",
            "auto_hook": auto_spec,
            "message": "Đã khóa thành công hàm thoại mới trong RAM!",
        })
        messages.put({
            "pid": 7,
            "status": "discovered",
            "auto_hook": "invalid_spec_without_prefix",
            "message": "Ignored invalid hook spec",
        })
        assert _wait_for(session.poll_hook_notice) == (
            "discovering",
            "Đang quét RAM tìm hàm thoại bằng OCR...",
        )
        assert _wait_for(session.poll_hook_notice) == (
            "discovered",
            "Đã khóa thành công hàm thoại mới trong RAM!",
        )
        assert _wait_for(session.poll_hook_notice) == (
            "discovered",
            "Ignored invalid hook spec",
        )

        saved = load_game_hook_config(tmp_path, resolved_game)
        assert saved.auto_hooks == (auto_spec,)

        # Discovered stream immediately translates normal text_event records without error!
        messages.put({
            "pid": 7,
            "hook": "AutoHook",
            "stream": auto_spec,
            "label": auto_spec,
            "text": "「おはようございます、夏生さん！」",
            "priority": 94,
            "auto_select": True,
        })
        sub = _wait_for(session.poll)
        assert sub == live_text_hook.HookSubtitle(
            "「おはようございます、夏生さん！」",
            "Vi: 「おはようございます、夏生さん！」",
        )
    finally:
        session.close()


def test_discover_hooks_via_ocr_without_probe_factory_emits_nonfatal_missing_rec_notice(
    monkeypatch, tmp_path,
):
    game = tmp_path / "VisionOnlyGame.exe"
    models = Mock(last_token_count=4)
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]
    models.ocr = Mock(side_effect=AssertionError("self._models.ocr must NEVER be called"))

    session, send_event = _frida_game_session(monkeypatch, tmp_path, game, models, contextual=False)
    try:
        assert session.discover_hooks_via_ocr() is False
        notice = session.poll_hook_notice()
        assert notice is not None
        assert notice[0] == "discover_missing_ocr"
        assert "PP-OCRv6" in notice[1]
        assert session.poll_hook_notice() is None
        models.ocr.assert_not_called()

        # Session stays healthy and continues translating hook events after missing-OCR notice.
        send_event("vm:say", "元気ですか？", auto_select=True)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("元気ですか？", "Vi: 元気ですか？")
    finally:
        session.close()


def test_ocr_discovery_concurrency_guard_failure_cleanup_and_fast_late_speaker_history(
    monkeypatch, tmp_path,
):
    now = [2000.0]
    monkeypatch.setattr(live_text_hook, "monotonic", lambda: now[0])

    game = tmp_path / "EdgeCaseVN.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    current_frame = [None]

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: current_frame[0])

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()
    stdin_writes = []
    stdin_flushed = Event()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    class FakeStdin:
        def write(self, data):
            stdin_writes.append(data)
            return len(data)

        def flush(self):
            stdin_flushed.set()

        def close(self):
            messages.put(None)

    helper = Mock(stdout=events(), stdin=FakeStdin())
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    probe_entered = Event()
    release_probe = Event()
    probe_closes = []
    probe_mode = ["block_empty"]

    class EdgeProbe:
        def ocr(self, _img):
            mode = probe_mode[0]
            if mode == "block_empty":
                probe_entered.set()
                assert release_probe.wait(3)
                return [(((0, 0, 20, 20)), "あ", 0.99)]
            if mode == "error":
                raise RuntimeError("transient ONNX probe error")
            return [
                (((0, 0, 80, 30)), "MENU", 0.55),
                (((0, 50, 400, 90)), "「さあ、出発しましょう！」", 0.98),
            ]

        def close(self):
            probe_closes.append(True)

    calls = []
    models = Mock(last_token_count=5)
    models.translate_contextual.side_effect = (
        lambda text, *, speaker, history, **_: (
            calls.append((speaker, text, tuple(history))) or f"[{speaker or 'none'}] {text}"
        )
    )
    models.ocr = Mock(side_effect=AssertionError("self._models.ocr must NEVER be called"))

    target = Mock(pid=7, hwnd=303)
    target.bounds.return_value = (0, 0, 640, 480)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        game_path=resolved_game,
        contextual=True,
        ocr_probe_factory=EdgeProbe,
    )
    session.start()
    try:
        # 1. Missing capture frame emits discover_empty and resets _discovering_ocr for retry.
        assert session.discover_hooks_via_ocr() is True
        notice1 = _wait_for(session.poll_hook_notice)
        assert notice1[0] == "discover_empty"
        assert stdin_writes == []

        # 2. Blocking OCR run prevents overlapping second discovery call, then emits discover_empty on <4-char text.
        current_frame[0] = np.full((480, 640, 3), 64, dtype=np.uint8)
        assert session.discover_hooks_via_ocr() is True
        assert probe_entered.wait(2)
        assert session.discover_hooks_via_ocr() is False
        release_probe.set()
        notice2 = _wait_for(session.poll_hook_notice)
        assert notice2[0] == "discover_empty"
        assert len(probe_closes) == 1

        # 3. Probe raising RuntimeError still closes probe in finally: and allows next retry to succeed.
        probe_mode[0] = "error"
        assert session.discover_hooks_via_ocr() is True
        notice3 = _wait_for(session.poll_hook_notice)
        assert notice3[0] == "discover_empty"
        assert len(probe_closes) == 2

        probe_mode[0] = "valid"
        assert session.discover_hooks_via_ocr() is True
        assert stdin_flushed.wait(2)
        _wait_for(lambda: len(probe_closes) == 3)
        cmd = json.loads(stdin_writes[-1])
        assert cmd["samples"][0] == "「さあ、出発しましょう！」"

        # 4. Fast synchronous model completes speakerless translation BEFORE 25 ms late speaker arrives:
        #    late-speaker catchup must replace the premature speakerless history entry cleanly!
        messages.put({"pid": 7, "hook": "U", "stream": "sp", "label": "Sp", "text": "初期"})
        messages.put({"pid": 7, "hook": "U", "stream": "dlg", "label": "Dlg", "text": "準備完了。"})
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_stream("dlg")
        _wait_for(session.poll)
        session.select_speaker_stream("sp")
        _wait_for(session.poll)

        now[0] += 2.0  # Expire previous speaker (> 600 ms)
        messages.put({"pid": 7, "hook": "U", "stream": "dlg", "label": "Dlg", "text": "「急ごう！」"})
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("「急ごう！」", "[none] 「急ごう！」")

        now[0] += 0.025  # Within 80 ms catchup window AFTER fast model already finished!
        messages.put({"pid": 7, "hook": "U", "stream": "sp", "label": "Sp", "text": "アトリ"})
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("「急ごう！」", "[アトリ] 「急ごう！」")
        assert list(session._history) == [
            ("初期", "準備完了。", "[初期] 準備完了。"),
            ("アトリ", "「急ごう！」", "[アトリ] 「急ごう！」"),
        ]
    finally:
        release_probe.set()
        session.close()

    assert session.discover_hooks_via_ocr() is False
    with pytest.raises(ValueError, match="closed"):
        session.select_speaker_stream(None)


def test_discovered_ocr_auto_hook_promotes_over_manually_selected_wrong_hud_stream(
    monkeypatch, tmp_path,
):
    from core.hook.auto_hook_store import load_game_hook_config

    game = tmp_path / "Game.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    hud_inflight_started = Event()
    hud_cancelled = Event()
    calls = []

    class CancelTrackingModels:
        last_token_count = 6

        def cancel(self, request_id=None):
            hud_cancelled.set()

        def translate_contextual(self, text, *, role, rules, speaker, history):
            calls.append((speaker, text, tuple(history)))
            if text == "HP 999 / 999":
                hud_inflight_started.set()
                assert hud_cancelled.wait(3)
                raise LiveRequestCancelled("stale HUD translation cancelled on auto_hook discovery")
            return f"Vi: {text}"

        def close(self):
            pass

    models = CancelTrackingModels()
    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        Mock(pid=7),
        lambda: models,
        game_path=resolved_game,
        contextual=True,
    )
    session.start()
    try:
        wrong_hud_stream = "unity:ui_text|GameAssembly.dll+0x900"
        auto_spec = "auto:Game.exe+0x4020|rcx|utf-16-le"

        # 1. User manually selects a wrong HUD stream (and an update on that HUD stream enters flight).
        messages.put({
            "pid": 7,
            "hook": "UnityUI",
            "stream": wrong_hud_stream,
            "label": "Unity UI Text",
            "text": "HP 100 / 100",
            "priority": 75,
            "auto_select": False,
        })
        _wait_for(session.streams)
        session.select_stream(wrong_hud_stream)
        assert session.selected_stream == wrong_hud_stream
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("HP 100 / 100", "Vi: HP 100 / 100")

        messages.put({
            "pid": 7,
            "hook": "UnityUI",
            "stream": wrong_hud_stream,
            "label": "Unity UI Text",
            "text": "HP 999 / 999",
            "priority": 75,
            "auto_select": False,
        })
        assert hud_inflight_started.wait(3)

        # 2. OCR discovery reports a new auto_hook before its first text_event arrives:
        #    cancels stale HUD translation, clears wrong HUD history, persists dialogue_stream=auto_spec,
        #    and ignores subsequent noise on the deselected HUD stream.
        messages.put({
            "pid": 7,
            "status": "discovered",
            "auto_hook": auto_spec,
            "message": "Đã khóa thành công hàm thoại mới trong RAM!",
        })
        assert hud_cancelled.wait(3)
        assert _wait_for(session.poll_hook_notice) == (
            "discovered",
            "Đã khóa thành công hàm thoại mới trong RAM!",
        )
        assert session.selected_stream is None
        saved = load_game_hook_config(tmp_path, resolved_game)
        assert saved.dialogue_stream == auto_spec
        assert saved.auto_hooks == (auto_spec,)

        # Another HUD update arriving before auto_spec's first text_event must NOT be translated.
        messages.put({
            "pid": 7,
            "hook": "UnityUI",
            "stream": wrong_hud_stream,
            "label": "Unity UI Text",
            "text": "MP 50 / 50",
            "priority": 75,
            "auto_select": False,
        })

        # 3. First text_event on auto_spec immediately locks selected_stream == auto_spec and translates cleanly!
        messages.put({
            "pid": 7,
            "hook": "AutoHook",
            "stream": auto_spec,
            "label": "Auto OCR (Game.exe+0x4020)",
            "text": "「やっと見つけたよ！」",
            "priority": 94,
            "auto_select": True,
        })
        sub = _wait_for(session.poll)
        assert session.selected_stream == auto_spec
        assert sub == live_text_hook.HookSubtitle("「やっと見つけたよ！」", "Vi: 「やっと見つけたよ！」")
        assert calls[-1] == ("", "「やっと見つけたよ！」", ())

        # 4. Also verify when a discovered auto_hook already emitted into _streams (or collided with speaker_stream),
        #    re-discovering it after selecting wrong_hud_stream immediately switches and translates its latest event.
        auto_spec_2 = "auto:Game.exe+0x5080|rdx|utf-8"
        messages.put({
            "pid": 7,
            "hook": "AutoHook",
            "stream": auto_spec_2,
            "label": "Auto OCR (Game.exe+0x5080)",
            "text": "「二番目の自動フック！」",
            "priority": 94,
            "auto_select": True,
        })
        _wait_for(lambda: len(session.streams()) == 3)
        session.select_stream(wrong_hud_stream)
        assert _wait_for(session.poll) == live_text_hook.HookSubtitle("MP 50 / 50", "Vi: MP 50 / 50")
        session.select_speaker_stream(auto_spec_2)
        assert session.selected_speaker_stream == auto_spec_2

        messages.put({
            "pid": 7,
            "status": "discovered",
            "auto_hook": auto_spec_2,
            "message": "Đã khóa thành công hàm thoại mới trong RAM!",
        })
        sub2 = _wait_for(session.poll)
        assert session.selected_stream == auto_spec_2
        assert session.selected_speaker_stream is None
        assert sub2 == live_text_hook.HookSubtitle("「二番目の自動フック！」", "Vi: 「二番目の自動フック！」")
        saved2 = load_game_hook_config(tmp_path, resolved_game)
        assert saved2.dialogue_stream == auto_spec_2
        assert saved2.speaker_stream is None
        assert saved2.auto_hooks == (auto_spec, auto_spec_2)
    finally:
        hud_cancelled.set()
        session.close()


def test_hook_subtitle_extra_defaults_empty_and_preserves_equality():
    base = live_text_hook.HookSubtitle("src", "tr")
    assert base.extra == ()
    assert base.is_partial is False
    assert base == live_text_hook.HookSubtitle("src", "tr", None, None, False, ())

    child = live_text_hook.HookSubtitle("choice2", "lựa chọn 2", (808, 1024), (164, 630, 338, 656))
    parent = live_text_hook.HookSubtitle(
        "choice1", "lựa chọn 1", (808, 1024), (167, 519, 356, 545), extra=(child,),
    )
    assert parent.extra == (child,)
    assert parent != live_text_hook.HookSubtitle("choice1", "lựa chọn 1", (808, 1024), (167, 519, 356, 545))


def test_smart_screen_anchor_matches_multiline_dialogue_and_ignores_hud_noise(monkeypatch, tmp_path):
    game = tmp_path / "UmamusumePrettyDerby.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    frame = np.full((1024, 808, 3), 48, dtype=np.uint8)

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: frame)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    # 14 raw line boxes: 3 choices + 2-line bottom dialogue + 9 HUD noise boxes (including tiny badge).
    tiny_badge_box = (10, 10, 38, 30)  # 28x20 < 5.5% of 808x1024 (44.4x56.3)
    ocr_by_box = {
        (167, 519, 356, 545): "The Realm of Magic!",
        (164, 630, 338, 656): "The Wild Savanna!",
        (166, 743, 366, 769): "Dungeon Exploration!",
        (160, 806, 573, 830): "All of those options do sound very unique.",
        (160, 837, 460, 861): "I guess I'll choose...",
        (24, 18, 118, 44): "Career",
        (130, 18, 290, 44): "13 turn(s) left",
        (650, 18, 785, 44): "Connecting",
        (680, 92, 775, 118): "Effects",
        (40, 960, 115, 986): "Menu",
        (140, 960, 215, 986): "Log",
        (580, 960, 655, 986): "Auto",
        (675, 960, 755, 986): "Skip",
        tiny_badge_box: "Lv1",
    }

    detect_shapes = []
    rec_seen_boxes = []
    anchor_rec_closed = Event()

    class FakeDetector:
        def detect_text(self, img, *, size="medium"):
            assert size == "tiny"
            detect_shapes.append(img.shape)
            return [(box, 0.96) for box in ocr_by_box]

        def recognize_boxes(self, *_args, **_kwargs):
            raise AssertionError("recognize_boxes must NEVER be called on detector")

        def close(self):
            pass

    class FakeAnchorRec:
        def recognize_boxes(self, img, boxes):
            assert img.shape == (1024, 808, 3)
            rec_seen_boxes.extend(boxes)
            return [ocr_by_box.get(tuple(b), "") for b in boxes]

        def close(self):
            anchor_rec_closed.set()

    models = Mock(last_token_count=6)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]

    target = Mock(pid=7, hwnd=404)
    target.bounds.return_value = (0, 0, 808, 1024)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=FakeDetector,
        detector_size="tiny",
        game_path=resolved_game,
        ocr_probe_factory=FakeAnchorRec,
    )
    session.start()
    try:
        dialogue_src = "All of those options do sound very unique.\nI guess I'll choose..."
        messages.put({
            "pid": 7,
            "hook": "Unity",
            "stream": "unity:dlg",
            "label": "Unity Dialogue",
            "text": dialogue_src,
            "priority": 98,
            "auto_select": True,
        })
        result = _wait_for(session.poll)
        assert result == live_text_hook.HookSubtitle(
            dialogue_src,
            f"Vi: {dialogue_src}",
            (808, 1024),
            (160, 806, 573, 861),
            is_partial=False,
            extra=(),
        )
        # Full window frame (NOT cropped to lower 0.55..0.95 band!) was passed to Tiny Det.
        assert detect_shapes == [(1024, 808, 3)]
        # Tiny corner badge was pre-filtered before Small Rec recognize_boxes.
        assert tiny_badge_box not in rec_seen_boxes
        assert (160, 806, 573, 830) in rec_seen_boxes
        assert (160, 837, 460, 861) in rec_seen_boxes
    finally:
        session.close()
    assert anchor_rec_closed.wait(2)


def test_choice_burst_batches_three_choices_into_one_shot_and_collapses_typewriter_prefixes(
    monkeypatch, tmp_path,
):
    game = tmp_path / "ChoiceGame.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    frame_counter = [1]

    @contextmanager
    def fake_open_capture(_hwnd):
        def grab(_region):
            val = frame_counter[0]
            return np.full((1024, 808, 3), val, dtype=np.uint8)

        yield SimpleNamespace(grab=grab)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    ocr_by_box = {
        (167, 519, 356, 545): "The Realm of Magic!",
        (164, 630, 338, 656): "The Wild Savanna!",
        (166, 743, 366, 769): "Dungeon Exploration!",
        (160, 806, 500, 834): "Hello world!",
        (24, 18, 118, 44): "Career",
        (650, 18, 785, 44): "Connecting",
    }

    class FakeDetector:
        def detect_text(self, _img, *, size="medium"):
            return [(box, 0.95) for box in ocr_by_box]

        def close(self):
            pass

    class FakeAnchorRec:
        def recognize_boxes(self, _img, boxes):
            return [ocr_by_box.get(tuple(b), "") for b in boxes]

        def close(self):
            pass

    translate_batches = []
    models = Mock(last_token_count=12)

    def translate(texts):
        translate_batches.append(list(texts))
        return [f"Vi: {t}" for t in texts]

    models.translate.side_effect = translate

    target = Mock(pid=7, hwnd=505)
    target.bounds.return_value = (0, 0, 808, 1024)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=FakeDetector,
        detector_size="tiny",
        game_path=resolved_game,
        ocr_probe_factory=FakeAnchorRec,
    )
    session.start()
    try:
        # 1. Rapid 3-choice burst on one stream -> batched into 1 translate call and 1 HookSubtitle!
        for choice in ("The Realm of Magic!", "The Wild Savanna!", "Dungeon Exploration!"):
            messages.put({
                "pid": 7,
                "hook": "Unity",
                "stream": "unity:choices",
                "label": "Unity Choices",
                "text": choice,
                "priority": 98,
                "auto_select": True,
            })

        burst_result = _wait_for(session.poll)
        assert translate_batches == [[
            "The Realm of Magic!",
            "The Wild Savanna!",
            "Dungeon Exploration!",
        ]]
        assert burst_result.source == "The Realm of Magic!"
        assert burst_result.translation == "Vi: The Realm of Magic!"
        assert burst_result.box == (167, 519, 356, 545)
        assert len(burst_result.extra) == 2
        assert burst_result.extra[0] == live_text_hook.HookSubtitle(
            "The Wild Savanna!", "Vi: The Wild Savanna!", (808, 1024), (164, 630, 338, 656),
        )
        assert burst_result.extra[1] == live_text_hook.HookSubtitle(
            "Dungeon Exploration!", "Vi: Dungeon Exploration!", (808, 1024), (166, 743, 366, 769),
        )

        # 2. Rapid typewriter prefixes + shorter redraw collapse into 1 single item (extra == ()).
        frame_counter[0] = 2
        for partial_text in ("Hel", "Hello", "Hel", "Hello world!"):
            messages.put({
                "pid": 7,
                "hook": "Unity",
                "stream": "unity:choices",
                "label": "Unity Choices",
                "text": partial_text,
                "priority": 98,
                "auto_select": True,
            })

        tw_result = _wait_for(session.poll)
        assert tw_result == live_text_hook.HookSubtitle(
            "Hello world!",
            "Vi: Hello world!",
            (808, 1024),
            (160, 806, 500, 834),
            is_partial=False,
            extra=(),
        )
        assert translate_batches[-1] == ["Hello world!"]
    finally:
        session.close()


def test_dual_streams_coexistence_speaker_isolation_cross_slot_dedup_toggle_and_stale_autoclear(
    monkeypatch, tmp_path,
):
    from core.hook.auto_hook_store import load_game_hook_config

    game = tmp_path / "UmamusumeDual.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    active_ocr_map = [
        {
            (167, 519, 356, 545): "The Realm of Magic!",
            (164, 630, 338, 656): "The Wild Savanna!",
            (166, 743, 366, 769): "Dungeon Exploration!",
            (160, 806, 573, 830): "All of those options do sound very unique.",
            (160, 837, 460, 861): "I guess I'll choose...",
            (24, 18, 118, 44): "Career",
            (130, 18, 290, 44): "13 turn(s) left",
        }
    ]
    frame_seq = [10]

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(
            grab=lambda _region: np.full((1024, 808, 3), frame_seq[0], dtype=np.uint8),
        )

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    class FakeDetector:
        def detect_text(self, _img, *, size="medium"):
            return [(box, 0.95) for box in active_ocr_map[0]]

        def close(self):
            pass

    class FakeAnchorRec:
        def recognize_boxes(self, _img, boxes):
            mapping = active_ocr_map[0]
            return [mapping.get(tuple(b), "") for b in boxes]

        def close(self):
            pass

    contextual_calls = []
    models = Mock(last_token_count=8)

    def translate_contextual(text, *, role, rules, speaker, history):
        contextual_calls.append((speaker, text))
        prefix = f"[{speaker}] " if speaker else ""
        return f"{prefix}Vi: {text}"

    models.translate_contextual.side_effect = translate_contextual

    target = Mock(pid=7, hwnd=606)
    target.bounds.return_value = (0, 0, 808, 1024)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=FakeDetector,
        detector_size="tiny",
        game_path=resolved_game,
        contextual=True,
        ocr_probe_factory=FakeAnchorRec,
        dual_streams=True,
    )
    session.start()

    def send_ev(stream, text):
        messages.put({
            "pid": 7,
            "hook": "Unity",
            "stream": stream,
            "label": stream,
            "text": text,
            "priority": 80,
            "auto_select": False,
        })

    try:
        assert session.selected_secondary_stream is None

        # Register 3 distinct streams without triggering auto_select.
        send_ev("s_speaker", "Silence Suzuka")
        send_ev("s_main", "Warmup line.")
        send_ev("s_choice", "Warmup choice.")
        _wait_for(lambda: len(session.streams()) == 3)

        session.select_stream("s_main")
        _wait_for(session.poll)
        session.select_speaker_stream("s_speaker")
        _wait_for(session.poll)

        # Validation guards on select_secondary_stream & select_speaker_stream.
        with pytest.raises(ValueError):
            session.select_secondary_stream("s_main")
        with pytest.raises(ValueError):
            session.select_secondary_stream("s_missing")
        with pytest.raises(ValueError):
            session.select_secondary_stream(123)  # type: ignore[arg-type]

        session.select_secondary_stream("s_choice")
        assert session.selected_secondary_stream == "s_choice"
        _wait_for(session.poll)

        with pytest.raises(ValueError, match="unavailable"):
            session.select_speaker_stream("s_choice")

        saved_cfg = load_game_hook_config(tmp_path, resolved_game)
        assert saved_cfg.dialogue_stream == "s_main"
        assert saved_cfg.secondary_dialogue_stream == "s_choice"
        assert saved_cfg.speaker_stream == "s_speaker"

        # Turn 1: Speaker + Primary Dialogue (Slot 0) + 3 Choices (Slot 1) fire together!
        contextual_calls.clear()
        frame_seq[0] = 20
        dialogue_1 = "All of those options do sound very unique.\nI guess I'll choose..."
        send_ev("s_speaker", "Silence Suzuka")
        send_ev("s_main", dialogue_1)
        send_ev("s_choice", "The Realm of Magic!")
        send_ev("s_choice", "The Wild Savanna!")
        send_ev("s_choice", "Dungeon Exploration!")

        combined = _wait_for(session.poll)
        # Wait if Slot 0 published first before Slot 1 finished, or if combined together:
        if len(combined.extra) < 3:
            combined = _wait_for(lambda: (sub := session.poll()) if (sub and len(sub.extra) == 3) else None)

        assert combined.source == dialogue_1
        assert combined.translation == f"[Silence Suzuka] Vi: {dialogue_1}"
        assert combined.box == (160, 806, 573, 861)
        assert len(combined.extra) == 3
        assert [item.source for item in combined.extra] == [
            "The Realm of Magic!",
            "The Wild Savanna!",
            "Dungeon Exploration!",
        ]
        assert [item.box for item in combined.extra] == [
            (167, 519, 356, 545),
            (164, 630, 338, 656),
            (166, 743, 366, 769),
        ]
        # Speaker isolation: ONLY Slot 0 got speaker="Silence Suzuka"; all 3 Slot 1 choices got speaker="".
        speakers_by_text = dict((text, sp) for sp, text in contextual_calls)
        assert speakers_by_text[dialogue_1] == "Silence Suzuka"
        assert speakers_by_text["The Realm of Magic!"] == ""
        assert speakers_by_text["The Wild Savanna!"] == ""
        assert speakers_by_text["Dungeon Exploration!"] == ""

        # Cross-slot canonical_live_key duplicate suppression within 1.5s:
        calls_before_dup = len(contextual_calls)
        send_ev("s_choice", "  All of those options do sound very unique. I guess I'll choose... ")
        sleep(0.08)
        assert session.poll() is None
        assert len(contextual_calls) == calls_before_dup

        # Turn 2 (> 0.15s later): Player clicks a choice -> choices vanish from screen, s_main emits next line!
        sleep(0.20)
        dialogue_2 = "Great! Let's explore the Realm of Magic together!"
        active_ocr_map[0] = {
            (160, 806, 590, 840): dialogue_2,
            (24, 18, 118, 44): "Career",
            (130, 18, 290, 44): "12 turn(s) left",
        }
        frame_seq[0] = 30
        send_ev("s_speaker", "Silence Suzuka")
        send_ev("s_main", dialogue_2)

        after_choice = _wait_for(session.poll)
        assert after_choice.source == dialogue_2
        assert after_choice.box == (160, 806, 590, 840)
        assert after_choice.extra == ()

        # Put choices back on Slot 1, then test live configure_dual_streams(False -> True).
        active_ocr_map[0] = {
            (160, 806, 590, 840): dialogue_2,
            (167, 519, 356, 545): "Option Alpha",
        }
        frame_seq[0] = 40
        send_ev("s_choice", "Option Alpha")
        with_alpha = _wait_for(session.poll)
        assert len(with_alpha.extra) == 1
        assert with_alpha.extra[0].source == "Option Alpha"

        session.configure_dual_streams(False)
        assert session.selected_secondary_stream is None
        # Saved config on disk MUST retain secondary_dialogue_stream="s_choice"!
        assert load_game_hook_config(tmp_path, resolved_game).secondary_dialogue_stream == "s_choice"
        only_slot0 = _wait_for(session.poll)
        assert only_slot0.source == dialogue_2
        assert only_slot0.extra == ()

        # Re-enabling dual_streams restores "s_choice" and queues its latest event onto Slot 1!
        frame_seq[0] = 50
        session.configure_dual_streams(True)
        assert session.selected_secondary_stream == "s_choice"
        restored_dual = _wait_for(session.poll)
        assert restored_dual.source == dialogue_2
        assert len(restored_dual.extra) == 1
        assert restored_dual.extra[0].source == "Option Alpha"

        # Explicit select_secondary_stream(None) disables Slot 1 AND persists None on disk.
        session.select_secondary_stream(None)
        assert session.selected_secondary_stream is None
        assert load_game_hook_config(tmp_path, resolved_game).secondary_dialogue_stream is None
        cleared_sec = _wait_for(session.poll)
        assert cleared_sec.source == dialogue_2
        assert cleared_sec.extra == ()

        # Collision hierarchy: selecting speaker stream as secondary clears speaker stream (secondary > speaker).
        session.select_secondary_stream("s_speaker")
        assert session.selected_secondary_stream == "s_speaker"
        assert session.selected_speaker_stream is None
        _wait_for(session.poll)

        # Selecting secondary stream as primary clears secondary stream (dialogue > secondary).
        session.select_stream("s_speaker")
        assert session.selected_stream == "s_speaker"
        assert session.selected_secondary_stream is None
        assert load_game_hook_config(tmp_path, resolved_game).secondary_dialogue_stream is None
    finally:
        session.close()


def test_typewriter_stabilization_refines_box_after_260ms_without_retranslating(
    monkeypatch, tmp_path,
):
    game = tmp_path / "TypewriterVN.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    # Grab 1: partial typewriter text (< 72% length); Grab 2 (after 260ms): full 2-line paragraph!
    capture_step = [0]

    @contextmanager
    def fake_open_capture(_hwnd):
        def grab(_region):
            capture_step[0] += 1
            return np.full((1024, 808, 3), capture_step[0] * 20, dtype=np.uint8)

        yield SimpleNamespace(grab=grab)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    partial_box = (160, 806, 295, 830)
    line1_box = (160, 806, 585, 830)
    line2_box = (160, 837, 470, 861)
    full_merged_box = (160, 806, 585, 861)

    class FakeDetector:
        def detect_text(self, img, *, size="medium"):
            if int(img[0, 0, 0]) <= 20:
                return [(partial_box, 0.94)]
            return [(line1_box, 0.96), (line2_box, 0.95)]

        def close(self):
            pass

    class FakeAnchorRec:
        def recognize_boxes(self, img, boxes):
            if int(img[0, 0, 0]) <= 20:
                return ["The triathlon is" for _ in boxes]
            mapping = {
                line1_box: "The triathlon is finally starting tomorrow morning,",
                line2_box: "so make sure you rest well!",
            }
            return [mapping.get(tuple(b), "") for b in boxes]

        def close(self):
            pass

    models = Mock(last_token_count=9)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]

    target = Mock(pid=7, hwnd=707)
    target.bounds.return_value = (0, 0, 808, 1024)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=FakeDetector,
        detector_size="tiny",
        game_path=resolved_game,
        ocr_probe_factory=FakeAnchorRec,
    )
    session.start()
    try:
        full_sentence = (
            "The triathlon is finally starting tomorrow morning, so make sure you rest well!"
        )
        messages.put({
            "pid": 7,
            "hook": "Unity",
            "stream": "unity:dlg",
            "label": "Unity Dlg",
            "text": full_sentence,
            "priority": 98,
            "auto_select": True,
        })

        initial = _wait_for(session.poll)
        assert initial == live_text_hook.HookSubtitle(
            full_sentence,
            f"Vi: {full_sentence}",
            (808, 1024),
            partial_box,
        )
        assert models.translate.call_count == 1

        # ~260ms later, background stabilization refines box to full_merged_box WITHOUT retranslating!
        refined = _wait_for(session.poll)
        assert refined == live_text_hook.HookSubtitle(
            full_sentence,
            f"Vi: {full_sentence}",
            (808, 1024),
            full_merged_box,
        )
        assert models.translate.call_count == 1
    finally:
        session.close()


def test_geometry_fallback_without_anchor_rec_and_saved_secondary_stream_startup_restore(
    monkeypatch, tmp_path,
):
    from core.hook.auto_hook_store import SavedHookConfig, save_hook_config

    game = tmp_path / "GeomFallback.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    stream_path = live_text_hook._stream_setting(tmp_path, resolved_game)
    save_hook_config(
        stream_path,
        SavedHookConfig(
            dialogue_stream="s_primary",
            secondary_dialogue_stream="s_secondary",
        ),
    )

    frame = np.full((900, 1000, 3), 64, dtype=np.uint8)

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: frame)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    class GeomOnlyDetector:
        def detect_text(self, _img, *, size="medium"):
            # Top-left narrow HUD badge + lower dialogue block
            return [
                ((15, 18, 120, 42), 0.96),
                ((150, 740, 820, 810), 0.95),
            ]

        def close(self):
            pass

    models = Mock(last_token_count=5)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]

    target = Mock(pid=7, hwnd=808)
    target.bounds.return_value = (0, 0, 1000, 900)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=GeomOnlyDetector,
        detector_size="tiny",
        game_path=resolved_game,
        ocr_probe_factory=None,
        dual_streams=True,
    )
    session.start()
    try:
        # Saved secondary stream activates automatically on startup when its event arrives!
        messages.put({
            "pid": 7,
            "hook": "Unity",
            "stream": "s_secondary",
            "label": "Secondary",
            "text": "Secondary line on startup.",
        })
        first = _wait_for(session.poll)
        assert session.selected_secondary_stream == "s_secondary"
        assert first == live_text_hook.HookSubtitle(
            "Secondary line on startup.",
            "Vi: Secondary line on startup.",
            (1000, 900),
            (150, 740, 820, 810),
        )

        # Flooding > _MAX_STREAMS (128) noise streams never evicts selected_secondary_stream.
        for idx in range(135):
            messages.put({
                "pid": 7,
                "hook": "Unity",
                "stream": f"noise_{idx}",
                "label": f"Noise {idx}",
                "text": f"Noise text {idx}",
            })
        _wait_for(lambda: any(s.id == "noise_134" for s in session.streams()))
        assert any(s.id == "s_secondary" for s in session.streams())
    finally:
        session.close()


def test_mock_safety_midflight_dual_slot_merge_and_anchor_rec_cooldown_recovery(
    monkeypatch, tmp_path,
):
    # 1. Mock detector + unconfigured Mock(pid=7) target without monkeypatching _submit_locate:
    #    must never call detector.recognize_boxes and must cleanly return box=None without crashing.
    game = tmp_path / "MockSafe.exe"
    models_mock = Mock(last_token_count=3)
    models_mock.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    game.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game.resolve())
    q1 = Queue()

    def ev1():
        while (line := q1.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper1 = Mock(stdout=ev1(), stdin=Mock(close=lambda: q1.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper1)

    raw_mock_detector = Mock(close=lambda: None)
    sess1 = live_text_hook.LiveTextHookSession(
        tmp_path,
        Mock(pid=7),
        lambda: models_mock,
        detector_factory=lambda: raw_mock_detector,
        game_path=game.resolve(),
    )
    sess1.start()
    try:
        q1.put({
            "pid": 7,
            "hook": "Unity",
            "stream": "s1",
            "label": "S1",
            "text": "Safe under plain mocks.",
            "auto_select": True,
            "priority": 98,
        })
        sub1 = _wait_for(sess1.poll)
        assert sub1 == live_text_hook.HookSubtitle(
            "Safe under plain mocks.", "Vi: Safe under plain mocks.", None, None,
        )
        raw_mock_detector.recognize_boxes.assert_not_called()
    finally:
        sess1.close()

    with pytest.raises(ValueError, match="closed"):
        sess1.select_secondary_stream(None)

    # 2. Mid-flight Slot 0 slow LLM request cancelled when Slot 1 burst arrives:
    #    Slot 0 utterance must NOT be lost, and anchor_rec transient error falls back to geometry then recovers.
    now = [500.0]
    monkeypatch.setattr(live_text_hook, "monotonic", lambda: now[0])

    game2 = tmp_path / "MidflightDual.exe"
    game2.touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: game2.resolve())
    q2 = Queue()

    def ev2():
        while (line := q2.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper2 = Mock(stdout=ev2(), stdin=Mock(close=lambda: q2.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper2)

    frame_val = [1]

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(
            grab=lambda _region: np.full((900, 1000, 3), frame_val[0], dtype=np.uint8),
        )

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    det_mode = ["empty_then_full"]
    rec_fail_once = [True]

    class Detector2:
        def detect_text(self, img, *, size="medium"):
            if det_mode[0] == "empty_then_full":
                if int(img[0, 0, 0]) == 1:
                    return []
                return [((150, 740, 820, 810), 0.96)]
            return [
                ((160, 500, 380, 530), 0.95),
                ((160, 620, 380, 650), 0.95),
                ((150, 760, 820, 810), 0.96),
            ]

        def close(self):
            pass

    class FlakyAnchorRec:
        def recognize_boxes(self, _img, boxes):
            if rec_fail_once[0]:
                rec_fail_once[0] = False
                raise RuntimeError("transient Small Rec ONNX failure")
            mapping = {
                (160, 500, 380, 530): "Choice One",
                (160, 620, 380, 650): "Choice Two",
                (150, 760, 820, 810): "Slow main dialogue.",
                (150, 740, 820, 810): "Delayed fade-in line.",
            }
            return [mapping.get(tuple(b), "") for b in boxes]

        def close(self):
            pass

    slot0_started = Event()
    slot0_cancelled = Event()

    class CancellableDualModels:
        last_token_count = 5

        def __init__(self):
            self.block_once = True
            self.calls = []

        def cancel(self, request_id=None):
            slot0_cancelled.set()

        def translate_contextual(self, text, *, role, rules, speaker, history):
            self.calls.append(text)
            if text == "Slow main dialogue." and self.block_once:
                self.block_once = False
                slot0_started.set()
                assert slot0_cancelled.wait(3)
                raise LiveRequestCancelled("superseded by Slot 1 arrival")
            return f"Vi: {text}"

        def close(self):
            pass

    models2 = CancellableDualModels()
    target2 = Mock(pid=7, hwnd=909)
    target2.bounds.return_value = (0, 0, 1000, 900)

    sess2 = live_text_hook.LiveTextHookSession(
        tmp_path,
        target2,
        lambda: models2,
        detector_factory=Detector2,
        detector_size="tiny",
        game_path=game2.resolve(),
        contextual=True,
        ocr_probe_factory=FlakyAnchorRec,
        dual_streams=True,
    )
    sess2.start()
    try:
        # Step A: box=None on initial empty frame -> 260ms relocate finds box after fade-in without retranslating!
        rec_fail_once[0] = False
        q2.put({"pid": 7, "hook": "U", "stream": "s_main", "label": "Main", "text": "Delayed fade-in line."})
        q2.put({"pid": 7, "hook": "U", "stream": "s_sec", "label": "Sec", "text": "Init sec"})
        _wait_for(lambda: len(sess2.streams()) == 2)
        sess2.select_stream("s_main")
        first_none = _wait_for(sess2.poll)
        assert first_none.box is None
        calls_after_first = len(models2.calls)
        frame_val[0] = 2
        refined_after_none = _wait_for(sess2.poll)
        assert refined_after_none.box == (150, 740, 820, 810)
        assert len(models2.calls) == calls_after_first

        # Step B: Select secondary stream, test transient anchor_rec failure falling back to geometry,
        # then advance monotonic past cooldown and test mid-flight Slot 0 merge with Slot 1 burst!
        det_mode[0] = "multi"
        rec_fail_once[0] = True
        frame_val[0] = 3
        sess2.select_secondary_stream("s_sec")
        fallback_sub = _wait_for(sess2.poll)
        assert fallback_sub.source == "Delayed fade-in line."
        assert len(fallback_sub.extra) == 1

        # Advance past 2.0s anchor_rec cooldown so Small Rec recovers.
        now[0] += 2.5
        frame_val[0] = 4
        q2.put({"pid": 7, "hook": "U", "stream": "s_main", "label": "Main", "text": "Slow main dialogue."})
        assert slot0_started.wait(3)

        # While Slot 0 is mid-flight, Slot 1 emits 2 choices -> cancels inflight, merges BOTH slots!
        q2.put({"pid": 7, "hook": "U", "stream": "s_sec", "label": "Sec", "text": "Choice One"})
        q2.put({"pid": 7, "hook": "U", "stream": "s_sec", "label": "Sec", "text": "Choice Two"})
        assert slot0_cancelled.wait(3)

        merged = _wait_for(sess2.poll)
        assert merged.source == "Slow main dialogue."
        assert merged.box == (150, 760, 820, 810)
        assert [it.source for it in merged.extra] == ["Choice One", "Choice Two"]
        assert [it.box for it in merged.extra] == [(160, 500, 380, 530), (160, 620, 380, 650)]

        # Disabling secondary stream via "" when Slot 0 is cleared results in poll() == None.
        sess2.clear()
        sess2.select_secondary_stream("")
        assert sess2.selected_secondary_stream is None
        assert sess2.poll() is None
    finally:
        slot0_cancelled.set()
        sess2.close()


def test_choice_hover_and_per_frame_redraw_preserve_siblings_while_submenu_burst_captures_shared_item(
    monkeypatch, tmp_path,
):
    game = tmp_path / "HoverChoiceVN.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    translate_batches = []
    models = Mock(last_token_count=6)

    def translate(texts):
        translate_batches.append(list(texts))
        return [f"Vi: {t}" for t in texts]

    models.translate.side_effect = translate

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        Mock(pid=7),
        lambda: models,
        game_path=resolved_game,
    )
    session.start()

    def send_choice(text):
        messages.put({
            "pid": 7,
            "hook": "Unity",
            "stream": "unity:choices",
            "label": "Choices",
            "text": text,
            "priority": 98,
            "auto_select": True,
        })

    try:
        # 1. Initial 3-choice burst [Choice A, Choice B, Choice C].
        for c in ("Choice A", "Choice B", "Choice C"):
            send_choice(c)

        initial = _wait_for(session.poll)
        assert initial.source == "Choice A"
        assert [it.source for it in initial.extra] == ["Choice B", "Choice C"]
        rev_after_burst = session.source_revision
        calls_after_burst = len(translate_batches)

        # 2. Hovering "Choice B" alone must NOT wipe out Choice A and Choice C or strobe the overlay.
        send_choice("Choice B")
        sleep(0.08)
        assert session.poll() is None
        assert session.source_revision == rev_after_burst
        assert len(translate_batches) == calls_after_burst
        assert [it.source for it in session._slots[0].active_items] == [
            "Choice A", "Choice B", "Choice C",
        ]

        # 3. Per-frame redraw of [Choice A, Choice B, Choice C] must also be ignored cleanly.
        for c in ("Choice A", "Choice B", "Choice C"):
            send_choice(c)
        sleep(0.08)
        assert session.poll() is None
        assert session.source_revision == rev_after_burst
        assert len(translate_batches) == calls_after_burst

        # 4. Pause past _BURST_EXTEND_STEP_SECONDS, then emit a new submenu [Choice B, New Choice D] in a burst!
        sleep(0.05)
        send_choice("Choice B")
        send_choice("New Choice D")

        submenu = _wait_for(session.poll)
        assert submenu.source == "Choice B"
        assert submenu.translation == "Vi: Choice B"
        assert [it.source for it in submenu.extra] == ["New Choice D"]
        assert submenu.extra[0].translation == "Vi: New Choice D"
        assert translate_batches[-1] == ["New Choice D"]
    finally:
        session.close()


def test_tightly_stacked_vn_choices_split_into_separate_boxes_while_two_line_dialogue_stays_merged_and_clamps_bounds(
    monkeypatch, tmp_path,
):
    game = tmp_path / "StackedRPGMaker.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    frame = np.full((900, 1000, 3), 30, dtype=np.uint8)

    @contextmanager
    def fake_open_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: frame)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    choice_1_box = (200, 400, 520, 426)
    choice_2_box = (200, 436, 510, 462)
    choice_3_box = (200, 472, 535, 498)
    dlg_line1_box = (160, 600, 820, 626)
    dlg_line2_box = (160, 634, 680, 660)

    class StackedDetector:
        def detect_text(self, _img, *, size="medium"):
            return [
                # Tightly-stacked choices: height=26, gap=10 (< 0.75 * 26 = 19.5), same left=200
                (choice_1_box, 0.96),
                (choice_2_box, 0.95),
                (choice_3_box, 0.95),
                # 2-line bottom dialogue paragraph: height=26, gap=8
                (dlg_line1_box, 0.97),
                (dlg_line2_box, 0.96),
                # Slightly out-of-bounds detector boxes to verify defensive coordinate clamping
                ((-8, 12, 120, 38), 0.92),
                ((880, 12, 1015, 38), 0.91),
                ((-25, -20, 6, 7), 0.95),
            ]

        def close(self):
            pass

    class ValidatingAnchorRec:
        def recognize_boxes(self, _img, boxes):
            out = []
            mapping = {
                choice_1_box: "Attack the dragon",
                choice_2_box: "Cast protective ward",
                choice_3_box: "Retreat to camp",
                dlg_line1_box: "Three paths lie ahead in the ancient ruins.",
                dlg_line2_box: "Which strategy will your party choose?",
                (0, 12, 120, 38): "Chapter 4",
                (880, 12, 1000, 38): "Auto Save",
            }
            for b in boxes:
                left, top, right, bottom = b
                if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 900):
                    raise ValueError(f"text detection box is outside the frame: {b}")
                out.append(mapping.get(tuple(b), ""))
            return out

        def close(self):
            pass

    models = Mock(last_token_count=10)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]

    target = Mock(pid=7, hwnd=1111)
    target.bounds.return_value = (0, 0, 1000, 900)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=StackedDetector,
        detector_size="tiny",
        game_path=resolved_game,
        ocr_probe_factory=ValidatingAnchorRec,
        dual_streams=True,
    )
    session.start()

    def send_ev(stream, text):
        messages.put({
            "pid": 7,
            "hook": "RPGMaker",
            "stream": stream,
            "label": stream,
            "text": text,
            "priority": 80,
            "auto_select": False,
        })

    try:
        send_ev("s_dlg", "Init dlg")
        send_ev("s_choices", "Init choice")
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_stream("s_dlg")
        _wait_for(session.poll)
        session.select_secondary_stream("s_choices")
        _wait_for(session.poll)

        paragraph = (
            "Three paths lie ahead in the ancient ruins.\n"
            "Which strategy will your party choose?"
        )
        send_ev("s_dlg", paragraph)
        send_ev("s_choices", "Attack the dragon")
        send_ev("s_choices", "Cast protective ward")
        send_ev("s_choices", "Retreat to camp")

        combined = _wait_for(
            lambda: sub if ((sub := session.poll()) and len(sub.extra) == 3) else None
        )
        # 2-line bottom dialogue stays merged into 1 paragraph box:
        assert combined.source == paragraph
        assert combined.box == (160, 600, 820, 660)
        # 3 tightly-stacked choices split cleanly into 3 individual choice boxes:
        assert [it.source for it in combined.extra] == [
            "Attack the dragon",
            "Cast protective ward",
            "Retreat to camp",
        ]
        assert [it.box for it in combined.extra] == [
            choice_1_box,
            choice_2_box,
            choice_3_box,
        ]
    finally:
        session.close()


def test_stale_fading_choices_surviving_45ms_pass_are_autocleared_on_260ms_relocate_pass(
    monkeypatch, tmp_path,
):
    game = tmp_path / "FadeOutChoices.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    # Phase 0: initial dialogue + 2 choices
    # Phase 1 (t=45ms): choices still mid-100ms fade-out + partial typewriter dialogue
    # Phase 2 (t=260ms relocate): choices faded out completely + full dialogue rendered
    screen_phase = [0]
    grab_seq = [1]

    @contextmanager
    def fake_open_capture(_hwnd):
        def grab(_region):
            grab_seq[0] += 1
            return np.full((900, 1000, 3), (screen_phase[0] + 1) * 40 + (grab_seq[0] % 5), dtype=np.uint8)

        yield SimpleNamespace(grab=grab)

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_open_capture)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    choice_a_box = (240, 380, 560, 412)
    choice_b_box = (240, 460, 560, 492)
    init_dlg_box = (160, 700, 580, 736)
    partial_dlg_box = (160, 700, 330, 728)
    full_dlg_line1 = (160, 700, 790, 728)
    full_dlg_line2 = (160, 736, 640, 764)
    full_dlg_merged = (160, 700, 790, 764)

    def current_ocr_map():
        if screen_phase[0] == 0:
            return {
                init_dlg_box: "Choose your weapon wisely.",
                choice_a_box: "Take the broadsword",
                choice_b_box: "Take the tower shield",
            }
        if screen_phase[0] == 1:
            return {
                partial_dlg_box: "You gripped the",
                choice_a_box: "Take the broadsword",
                choice_b_box: "Take the tower shield",
            }
        return {
            full_dlg_line1: "You gripped the broadsword hilt tightly",
            full_dlg_line2: "and stepped into the dark cavern.",
        }

    class PhaseDetector:
        def detect_text(self, _img, *, size="medium"):
            if screen_phase[0] == 1:
                # Advance to phase 2 immediately after the 45ms locate pass so the 260ms relocate sees phase 2!
                boxes = [(b, 0.95) for b in current_ocr_map()]
                return boxes
            return [(b, 0.95) for b in current_ocr_map()]

        def close(self):
            pass

    class PhaseAnchorRec:
        def recognize_boxes(self, _img, boxes):
            mapping = current_ocr_map()
            res = [mapping.get(tuple(b), "") for b in boxes]
            if screen_phase[0] == 1:
                screen_phase[0] = 2
            return res

        def close(self):
            pass

    models = Mock(last_token_count=8)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]

    target = Mock(pid=7, hwnd=1212)
    target.bounds.return_value = (0, 0, 1000, 900)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=PhaseDetector,
        detector_size="tiny",
        game_path=resolved_game,
        ocr_probe_factory=PhaseAnchorRec,
        dual_streams=True,
    )
    session.start()

    def send_ev(stream, text):
        messages.put({
            "pid": 7,
            "hook": "Unity",
            "stream": stream,
            "label": stream,
            "text": text,
            "priority": 80,
            "auto_select": False,
        })

    try:
        send_ev("s_main", "Choose your weapon wisely.")
        send_ev("s_choice", "Warmup")
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_stream("s_main")
        _wait_for(session.poll)
        session.select_secondary_stream("s_choice")
        _wait_for(session.poll)

        send_ev("s_choice", "Take the broadsword")
        send_ev("s_choice", "Take the tower shield")
        turn1 = _wait_for(
            lambda: sub if ((sub := session.poll()) and len(sub.extra) == 2) else None
        )
        assert [it.source for it in turn1.extra] == ["Take the broadsword", "Take the tower shield"]

        # Wait > _STALE_SLOT_AGE_SECONDS (0.15s), then click a choice:
        # At t=45ms (screen_phase=1), choices are STILL fading out on screen while new dialogue is typewriter-partial.
        sleep(0.20)
        screen_phase[0] = 1
        next_dlg = "You gripped the broadsword hilt tightly and stepped into the dark cavern."
        send_ev("s_main", next_dlg)

        at_45ms = _wait_for(session.poll)
        assert at_45ms.source == next_dlg
        assert at_45ms.box == partial_dlg_box
        assert len(at_45ms.extra) == 2

        # By the 260ms relocate pass (screen_phase=2), choices have faded out and must be auto-cleared!
        at_260ms = _wait_for(session.poll)
        assert at_260ms.source == next_dlg
        assert at_260ms.box == full_dlg_merged
        assert at_260ms.extra == ()
        assert session._slots[1].active_items == []
        assert session._slots[1].last_single is None
    finally:
        session.close()


def test_dual_stream_slot1_partial_avoids_slot0_cached_box_and_recoverable_error_clears_or_republishes(
    monkeypatch, tmp_path,
):
    from concurrent.futures import Future
    from core.translation.live_models import RecoverableLiveModelError

    game = tmp_path / "DualStreaming.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    messages = Queue()

    def events():
        while (line := messages.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: messages.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)

    slot1_partial_ready = Event()
    release_slot1_error = Event()
    slot0_crash_partial_ready = Event()
    release_slot0_crash = Event()
    slot0_empty_partial_ready = Event()
    release_slot0_empty = Event()

    class DualStreamingModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 5

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            if text == "Broken Slot 1 Choice":
                assert on_partial is not None
                on_partial("Đang dịch lựa chọn...")
                slot1_partial_ready.set()
                assert release_slot1_error.wait(3)
                raise RecoverableLiveModelError("Malformed JSON on Slot 1")
            if text == "Crash Slot 0 Line":
                assert on_partial is not None
                on_partial("Partial before crash...")
                slot0_crash_partial_ready.set()
                assert release_slot0_crash.wait(3)
                raise RecoverableLiveModelError("Malformed JSON on Slot 0")
            if text == "Empty Slot 0 Line":
                assert on_partial is not None
                on_partial("Partial before empty...")
                slot0_empty_partial_ready.set()
                assert release_slot0_empty.wait(3)
                return "   "
            return f"Vi: {text}"

        def close(self):
            pass

    models = DualStreamingModels()
    target = Mock(pid=7, hwnd=1313)
    target.bounds.return_value = (0, 0, 1000, 900)

    session = live_text_hook.LiveTextHookSession(
        tmp_path,
        target,
        lambda: models,
        detector_factory=lambda: Mock(close=lambda: None),
        game_path=resolved_game,
        contextual=True,
        dual_streams=True,
    )

    slot0_box = (160, 740, 840, 810)
    pending_locate_futures: list[Future] = []

    def fake_submit_locate(target_texts=None):
        targets = session._active_locate_targets if target_texts is None else tuple(target_texts)
        fut: Future = Future()
        if targets == ("Main Dialogue Line",):
            fut.set_result(
                live_text_hook._LocateOutcome(
                    size=(1000, 900),
                    boxes=(slot0_box,),
                    ocr_texts=("Main Dialogue Line",),
                    rec_used=True,
                    frame_captured=True,
                )
            )
        else:
            # Leave locate_future pending while Slot 1 emits its streaming partial!
            pending_locate_futures.append(fut)
        return fut

    monkeypatch.setattr(session, "_submit_locate", fake_submit_locate)
    session.start()

    def send_ev(stream, text):
        messages.put({
            "pid": 7,
            "hook": "Unity",
            "stream": stream,
            "label": stream,
            "text": text,
            "priority": 80,
            "auto_select": False,
        })

    try:
        send_ev("s_main", "Main Dialogue Line")
        send_ev("s_sec", "Warmup Sec")
        _wait_for(lambda: len(session.streams()) == 2)

        session.select_stream("s_main")
        main_sub = _wait_for(session.poll)
        assert main_sub == live_text_hook.HookSubtitle(
            "Main Dialogue Line", "Vi: Main Dialogue Line", (1000, 900), slot0_box, is_partial=False,
        )
        assert session._last_box == ((1000, 900), slot0_box)

        # Select secondary stream (Warmup Sec finishes quickly when we resolve its locate future)
        session.select_secondary_stream("s_sec")
        _wait_for(lambda: len(pending_locate_futures) >= 1)
        pending_locate_futures[-1].set_result(
            live_text_hook._LocateOutcome(
                size=(1000, 900),
                boxes=(slot0_box, (200, 420, 500, 450)),
                ocr_texts=("Main Dialogue Line", "Warmup Sec"),
                rec_used=True,
                frame_captured=True,
            )
        )
        _wait_for(session.poll)

        # 1. Send "Broken Slot 1 Choice" while locate_future stays unfinished:
        #    Slot 1's streaming partial MUST NOT steal Slot 0's cached _last_box!
        send_ev("s_sec", "Broken Slot 1 Choice")
        assert slot1_partial_ready.wait(3)
        partial_dual = _wait_for(session.poll)
        assert partial_dual.is_partial is True
        assert partial_dual.source == "Main Dialogue Line"
        assert partial_dual.box == slot0_box
        assert len(partial_dual.extra) == 1
        assert partial_dual.extra[0].source == "Broken Slot 1 Choice"
        assert partial_dual.extra[0].translation == "Đang dịch lựa chọn..."
        assert partial_dual.extra[0].box is None

        # 2. When Slot 1 raises RecoverableLiveModelError, surviving Slot 0 MUST be re-published
        #    as is_partial=False (with extra == ()) so the polled Slot 1 partial is cleared!
        release_slot1_error.set()
        recovered_dual = _wait_for(session.poll)
        assert recovered_dual == live_text_hook.HookSubtitle(
            "Main Dialogue Line", "Vi: Main Dialogue Line", (1000, 900), slot0_box, is_partial=False, extra=(),
        )
        assert session._slots[1].active_items == []

        # 3. When NO surviving items remain and RecoverableLiveModelError happens AFTER a partial was polled,
        #    source_revision MUST increment so ControlPanel._poll_text_hook clears LiveOverlay!
        session.clear()
        send_ev("s_main", "Crash Slot 0 Line")
        assert slot0_crash_partial_ready.wait(3)
        polled_crash_partial = _wait_for(session.poll)
        assert polled_crash_partial.is_partial is True
        assert polled_crash_partial.box is None
        rev_during_crash_partial = session.source_revision
        release_slot0_crash.set()
        _wait_for(lambda: session.source_revision > rev_during_crash_partial)
        assert session.poll() is None

        # 4. Similarly, when final translation is whitespace/empty AFTER a partial was already polled,
        #    source_revision MUST increment so ControlPanel._poll_text_hook clears LiveOverlay!
        count_before_empty = len(pending_locate_futures)
        send_ev("s_main", "Empty Slot 0 Line")
        assert slot0_empty_partial_ready.wait(3)
        polled_empty_partial = _wait_for(session.poll)
        assert polled_empty_partial.is_partial is True
        rev_during_empty_partial = session.source_revision
        _wait_for(lambda: len(pending_locate_futures) > count_before_empty)
        pending_locate_futures[-1].set_result(
            live_text_hook._LocateOutcome(
                size=(1000, 900),
                boxes=(None,),
                ocr_texts=("",),
                rec_used=True,
                frame_captured=True,
            )
        )
        release_slot0_empty.set()
        _wait_for(lambda: session.source_revision > rev_during_empty_partial)
        assert session.poll() is None
    finally:
        release_slot1_error.set()
        release_slot0_crash.set()
        release_slot0_empty.set()
        for fut in pending_locate_futures:
            if not fut.done():
                fut.cancel()
        session.close()


def test_dual_streams_enabled_with_single_hook_game_or_one_hook_set_to_off_runs_single_stream_cleanly(
    monkeypatch, tmp_path,
):
    # Part 1: 1-hook game (ATRI) with dual_streams=True still runs pure single-stream fast path
    # when no 2nd stream exists / is selected.
    cropped_shapes = []

    @contextmanager
    def fake_atri_capture(_hwnd):
        yield SimpleNamespace(grab=lambda _region: np.full((900, 1000, 3), 25, dtype=np.uint8))

    monkeypatch.setattr(live_text_hook, "open_window_capture", fake_atri_capture)

    class AtriDetector:
        def detect_text(self, frame, *, size="medium"):
            cropped_shapes.append(frame.shape)
            return [((160, 195, 790, 230), 0.95)]

        def close(self):
            pass

    atri_game = tmp_path / "ATRI-MyDearMoments-.exe"
    atri_game.touch()
    (tmp_path / "data.xp3").touch()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: atri_game)
    atri_msgs = Queue()

    def atri_events():
        while (line := atri_msgs.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    atri_helper = Mock(stdout=atri_events(), stdin=Mock(close=lambda: atri_msgs.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: atri_helper)
    atri_models = Mock(last_token_count=3, prepare=Mock())
    atri_models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    atri_target = Mock(pid=7, hwnd=101, bounds=Mock(return_value=(0, 0, 1000, 900)))

    atri_session = live_text_hook.LiveTextHookSession(
        tmp_path,
        atri_target,
        lambda: atri_models,
        detector_factory=AtriDetector,
        detector_size="tiny",
        dual_streams=True,
    )
    atri_session.start()
    try:
        atri_msgs.put({"pid": 7, "hook": "EmbedKrkrZ", "stream": "krkr:main", "text": "一フックのみのゲーム。"})
        res = _wait_for(atri_session.poll)
        assert res == live_text_hook.HookSubtitle(
            "一フックのみのゲーム。", "Vi: 一フックのみのゲーム。", (1000, 900), (160, 690, 790, 725),
        )
        assert atri_session.selected_stream == "krkr:main"
        assert atri_session.selected_secondary_stream is None
        assert cropped_shapes == [(360, 1000, 3)]
    finally:
        atri_session.close()

    # Part 2: 2-hook game with dual_streams=True where user leaves either Hook 2 = Off OR Hook 1 = Off.
    two_hook_dir = tmp_path / "two_hook_game"
    two_hook_dir.mkdir()
    game = two_hook_dir / "VisualNovel2Hooks.exe"
    game.touch()
    resolved_game = game.resolve()
    monkeypatch.setattr(live_text_hook, "_window_executable", lambda _pid: resolved_game)

    msgs = Queue()

    def events():
        while (line := msgs.get(timeout=10)) is not None:
            yield json.dumps(line) + "\n"

    helper = Mock(stdout=events(), stdin=Mock(close=lambda: msgs.put(None)))
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", lambda *_, **__: helper)
    models = Mock(last_token_count=2, prepare=Mock())
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    target = Mock(pid=19, hwnd=303, bounds=Mock(return_value=(0, 0, 1280, 720)))

    session = live_text_hook.LiveTextHookSession(
        two_hook_dir,
        target,
        lambda: models,
        game_path=resolved_game,
        dual_streams=True,
    )
    session.start()
    try:
        # Both streams emit with auto_select=True; Hook 1 auto-selects s_main, while Hook 2 stays None (Off)!
        msgs.put({
            "pid": 19, "hook": "Unity", "stream": "s_main", "label": "MainDialogue",
            "text": "First main line", "auto_select": True, "priority": 98,
        })
        first = _wait_for(session.poll)
        assert first == live_text_hook.HookSubtitle("First main line", "Vi: First main line")
        assert session.selected_stream == "s_main"
        assert session.selected_secondary_stream is None

        msgs.put({
            "pid": 19, "hook": "Unity", "stream": "s_choice", "label": "ChoiceText",
            "text": "Unselected second hook", "auto_select": True, "priority": 96,
        })
        _wait_for(lambda: len(session.streams()) == 2)
        assert session.selected_secondary_stream is None
        assert models.translate.call_count == 1

        # Now user selects s_choice on Hook 2, and turns Hook 1 OFF via select_stream(None).
        session.select_secondary_stream("s_choice")
        both = _wait_for(session.poll)
        assert both.source == "First main line"
        assert len(both.extra) == 1 and both.extra[0].source == "Unselected second hook"

        session.select_stream(None)
        assert session.selected_stream is None
        assert session.selected_secondary_stream == "s_choice"
        solo_slot1 = _wait_for(session.poll)
        assert solo_slot1 == live_text_hook.HookSubtitle(
            "Unselected second hook", "Vi: Unselected second hook",
        )
        assert solo_slot1.extra == ()

        # Even if s_main (auto_select=True, priority=98) fires again, Hook 1 stays OFF and only Hook 2 runs!
        translate_calls_before = models.translate.call_count
        msgs.put({
            "pid": 19, "hook": "Unity", "stream": "s_main", "label": "MainDialogue",
            "text": "Ignored main line while Hook 1 is Off", "auto_select": True, "priority": 98,
        })
        msgs.put({
            "pid": 19, "hook": "Unity", "stream": "s_choice", "label": "ChoiceText",
            "text": "Second hook solo line", "auto_select": True, "priority": 96,
        })
        solo_next = _wait_for(session.poll)
        assert solo_next == live_text_hook.HookSubtitle(
            "Second hook solo line", "Vi: Second hook solo line",
        )
        assert solo_next.extra == ()
        assert session.selected_stream is None
        assert models.translate.call_count == translate_calls_before + 1
    finally:
        session.close()


def test_atri_english_dialogue_on_kirikiri_tjs_translates_while_filtering_menu_tokens(
    monkeypatch, tmp_path,
):
    dialogue = live_text_hook.AtriDialogue(7)
    # UI menu tokens on ATRI must still be filtered out.
    for token in ("START", "SAVE", "LOAD", "CONFIG", "AUTO", "SKIP", "LOG", "TITLE", "Q.SAVE", "12"):
        assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": token}) is None
        assert dialogue.read({"pid": 7, "hook": "Kirikiri", "text": token}) is None

    # Real English dialogue lines (single-line, multiline, short replies, repeated copies) must be accepted!
    en_line = "She smiles at Atri, and then quickly turns away, running off into\nthe distance."
    assert dialogue.read({"pid": 7, "hook": "Kirikiri", "text": en_line}) == en_line
    # Duplicate consecutive line is suppressed until speaker changes or clear() is called.
    assert dialogue.read({"pid": 7, "hook": "Kirikiri", "text": en_line}) is None
    assert dialogue.read({"pid": 7, "hook": "Kirikiri", "text": '"Yes!"', "speaker": "Atri"}) == '"Yes!"'
    assert dialogue.read({"pid": 7, "hook": "EmbedKrkrZ", "text": "Good morning.Good morning."}) == "Good morning."

    # Full end-to-end LiveTextHookSession on ATRI-MyDearMoments-.exe with English Kirikiri TJS stream:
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
    models = Mock(last_token_count=9, prepare=Mock())
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    target = Mock(pid=7, hwnd=101, bounds=Mock(return_value=(0, 0, 1280, 720)))

    session = live_text_hook.LiveTextHookSession(tmp_path, target, lambda: models, dual_streams=True)
    session.start()
    try:
        messages.put({
            "pid": 7,
            "hook": "Kirikiri",
            "stream": "krkr:tjs_text",
            "label": "Kirikiri · Lời thoại (krkr:tjs_text)",
            "text": en_line,
            "auto_select": True,
            "priority": 100,
        })
        sub = _wait_for(session.poll)
        assert sub == live_text_hook.HookSubtitle(en_line, f"Vi: {en_line}")
        assert session.selected_stream == "krkr:tjs_text"
    finally:
        session.close()











@pytest.mark.parametrize("lines", [
    ["Go", "Go back"],
    ["Go back", "Go"],
    ["Buy 10", "Buy 100"],
    ["行く", "行く？"],
    ["行く", "行くな"],
    ["No", "None"],
    ["Time for a song!", "Could you pass the mic?", "This is number one,", "singing now!"],
])
def test_turn_plain_independent_sources_keep_order(monkeypatch, tmp_path, lines):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        for line in lines:
            send("dialogue", line, auto_select=True)
        result = _wait_for(session.poll)
        assert [item.source for item in (result, *result.extra)] == lines
        models.translate.assert_called_once_with(lines)
    finally:
        session.close()


def test_turn_provenance_speaker_partial_choice_and_requeue(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    calls = []

    def translate(text, *, speaker, **kwargs):
        calls.append((text, speaker))
        return "Xin chào"

    models.translate_contextual.side_effect = translate
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        def emit(text, **turn):
            send("story", text, auto_select=True, turn=turn)

        emit("Alice", role="speaker", id="a")
        emit("Please", role="dialogue", id="a", partial=True)
        emit("Please pass", role="dialogue", id="a", index=0, count=2)
        emit("the mic!", role="dialogue", id="a", index=1, count=2)
        first = _wait_for(session.poll)
        assert first.source == "Please pass\nthe mic!"
        assert not first.extra
        assert calls == [(first.source, "Alice")]
        assert len(session._history) == len(session._cache) == 1

        emit("Go", role="choice")
        second = _wait_for(session.poll)
        assert second.source == "Go"
        assert calls[-1] == ("Go", "")
        assert len(session._history) == 1
        session.configure_context(history_turns=3, rules="Use short answers")
        assert _wait_for(session.poll).source == "Go"
        assert not session._history

        emit("Go", role="choice", id="x")
        emit("Go back", role="choice", id="y")
        emit("Go", role="choice", id="z")
        menu = _wait_for(session.poll)
        assert [x.source for x in (menu, *menu.extra)] == ["Go", "Go back", "Go"]
        assert not session._history
    finally:
        session.close()


def test_turn_same_burst_distinct_speakers_and_wrapped_redraw(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate_contextual.return_value = "Đồng ý"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        for speaker in ("Alice", "Bob"):
            send("story", "Yes!", auto_select=True, speaker=speaker)
        result = _wait_for(session.poll)
        assert [result.source, result.extra[0].source] == ["Yes!", "Yes!"]
        assert [c.kwargs["speaker"] for c in models.translate_contextual.call_args_list] == ["Alice", "Bob"]
        send("story", "Here we go!", auto_select=True)
        send("story", "Here\nwe go!", auto_select=True)
        assert not _wait_for(session.poll).extra
        assert models.translate_contextual.call_count == 3
    finally:
        session.close()


def test_turn_incomplete_parts_never_reach_model_or_replay(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate_contextual.return_value = "Được rồi"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("story", "Never", auto_select=True, turn={"partial": True})
        send("story", "Part one", auto_select=True, turn={"id": "a", "index": 0, "count": 2})
        send("other", "Part two", turn={"id": "a", "index": 1, "count": 2})
        send("story", "Ready", auto_select=True)
        assert _wait_for(session.poll).source == "Ready"
        session.clear_context()
        send("story", "Part two", turn={"id": "a", "index": 1, "count": 2})
        send("story", "Next")
        assert _wait_for(session.poll).source == "Next"
        assert [c.args[0] for c in models.translate_contextual.call_args_list] == ["Ready", "Next"]
        assert len(session._history) == len(session._cache) == 1
    finally:
        session.close()



@pytest.mark.parametrize("speaker_mode, expected", [(None, "Alice"), ("", "")])
def test_turn_late_name_only_applies_to_matching_dialogue(monkeypatch, tmp_path, speaker_mode, expected):
    models = Mock(last_token_count=1)
    models.translate_contextual.return_value = "Chào bạn"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        if speaker_mode is not None:
            session.select_speaker_stream(speaker_mode)
        send("story", "Hi", auto_select=True, turn={"role": "dialogue", "id": "first"})
        send("story", "Bob", turn={"role": "speaker", "id": "other"})
        send("story", "Alice", turn={"role": "speaker", "id": "first"})
        assert _wait_for(session.poll).source == "Hi"
        assert models.translate_contextual.call_args.kwargs["speaker"] == expected
        send("story", "Night fell.", speaker="Alice", turn={"role": "narration", "id": "other"})
        assert _wait_for(session.poll).source == "Night fell."
        assert models.translate_contextual.call_args.kwargs["speaker"] == ""
        assert models.translate_contextual.call_count == 2
    finally:
        session.close()


def test_turn_explicit_line_boundaries_and_choice_batch(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        lines = ["Time for a song!", "Please pass the mic.", "This is number one,", "singing now!"]
        for i, text in enumerate(lines):
            send("s", text, auto_select=True, turn={"role": "dialogue", "id": "t", "index": i, "count": 4})
        assert _wait_for(session.poll).source == "\n".join(lines)
        models.translate.assert_called_once_with(["\n".join(lines)])
        options = ["Go", "Go back", "Go back now", "Go", "Stay"]
        for i, text in enumerate(options):
            send("s", text, turn={"role": "choice", "id": str(i)})
        result = _wait_for(session.poll)
        assert [x.source for x in (result, *result.extra)] == options
        models.translate.assert_called_with(options)
    finally:
        session.close()


def test_turn_invalid_and_expired_fragments_do_not_complete():
    from core.live.live_hook_turns import HookTurnAssembler

    assembler = HookTurnAssembler()

    def part(t, index, count=2, speaker="Alice", role="dialogue"):
        return assembler.feed(
            {"text": "Text", "speaker": speaker,
             "turn": {"role": role, "id": "line", "index": index, "count": count}},
            t, 0.11, 0.6,
        )

    assert part(0, 0) is None
    assert part(0.2, 1) is None
    for bad in ({"speaker": "Bob"}, {"role": "narration"}, {"count": 3}, {"count": True}):
        assert part(1, 0) is None
        assert part(1.02, 1, **bad) is None
        assert part(1.03, 1) is None
    assert part(2, 0, count=3) is None
    assert part(2.01, 2, count=3) is None
    assert part(2.02, 1, count=3) is None



def test_turn_two_streams_do_not_share_fragment_ids(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        session.configure_dual_streams(True)
        send("left", "First", auto_select=True)
        send("right", "Second")
        _wait_for(session.poll)
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_secondary_stream("right")
        _wait_for(session.poll)
        models.translate.reset_mock()
        for i, pair in enumerate((("One", "Two"), ("left", "right"))):
            for stream, text in zip(("left", "right"), pair):
                send(stream, text, turn={"id": "shared", "index": i, "count": 2, "role": "dialogue"})
        result = _wait_for(session.poll)
        assert [result.source, result.extra[0].source] == ["One\nleft", "Two\nright"]
        models.translate.assert_called_once_with(["One\nleft", "Two\nright"])
    finally:
        session.close()


def test_turn_plain_hover_does_not_make_a_prefix_into_typewriter(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        for text in ("No", "None", "No"):
            send("menu", text, auto_select=True)
        result = _wait_for(session.poll)
        assert [result.source, result.extra[0].source] == ["No", "None"]
        for text in ("行", "行か", "行かな", "行かない。"):
            send("menu", text)
        result = _wait_for(session.poll)
        assert result.source == "行かない。"
        assert not result.extra
    finally:
        session.close()


def _widget_sender(send, stream="story"):
    def emit(key, seq, text=None, *, generation=1, **extra):
        source = dict(object_id=key, seq=seq, generation=generation, op="clear" if text is None else "update")
        send(stream, text, source=source, auto_select=True, **extra)
    return emit


def _sources(result):
    return [it.source for it in (result, *result.extra)]


def test_widget_replace_clear_reuse_and_stale_redraw(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    try:
        emit("a", 1, "Go")
        emit("b", 1, "Go")
        assert _sources(_wait_for(session.poll)) == ["Go", "Go"]
        emit("a", 2, "Go back")
        interim = _wait_for(session.poll)
        if interim.layout_only:
            assert _sources(interim) == ["Go"]
            interim = _wait_for(session.poll)
        assert _sources(interim) == ["Go back", "Go"]
        emit("a", 3)
        assert _sources(_wait_for(session.poll)) == ["Go"]
        emit("a", 2, "Too late")
        emit("a", 4, "Old lifetime")
        emit("b", 2, "Go")
        emit("a", 1, "Again", generation=2)
        assert _sources(_wait_for(session.poll)) == ["Go", "Again"]
        assert models.translate.call_count == 3
        emit("a", 99)
        emit("b", 3)
        assert _sources(_wait_for(session.poll)) == ["Again"]
        rev = session.source_revision
        emit("a", 2, generation=2)
        _wait_for(lambda: session.source_revision != rev)
        assert session.poll() is None and not session._slots[0].active_items
        assert session.streams()[0].preview == ""
        session.configure_temperature(0.2)
        assert not session._slots[0].pending_items
    finally:
        session.close()


def test_widget_cancel_during_batch_keeps_other_result_once(monkeypatch, tmp_path):
    started, release = Event(), Event()
    models = Mock(last_token_count=1)

    def translate(texts):
        started.set()
        assert release.wait(4)
        return ["Cũ", "Đúng"] if len(texts) == 2 else ["Mới"]

    models.translate.side_effect = translate
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    try:
        emit("a", 1, "Old line")
        emit("b", 1, "Still here")
        assert started.wait(3)
        emit("a", 2, "New line")
        _wait_for(lambda: session.streams()[0].preview == "New line")
        release.set()
        _wait_for(lambda: len(session._cache) == 2)
        assert "Old line" not in session._cache
        assert _sources(_wait_for(session.poll)) == ["New line", "Still here"]
        assert [c.args[0] for c in models.translate.call_args_list] == [["Old line", "Still here"], ["New line"]]
    finally:
        release.set()
        session.close()


def test_widget_clear_while_streaming_rejects_late_result(monkeypatch, tmp_path):
    models = Mock(last_token_count=1, supports_streaming=True)
    started, release = Event(), Event()

    def translate(text, on_partial=None, **kwargs):
        if text == "Slow":
            on_partial("Tạm")
            started.set()
            assert release.wait(4)
            on_partial("Muộn")
            return "Cũ"
        return "Mới"

    models.translate_contextual.side_effect = translate
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)
    try:
        emit("a", 1, "Slow")
        assert started.wait(3)
        assert _wait_for(session.poll).is_partial
        rev = session.source_revision
        emit("a", 2)
        _wait_for(lambda: session.source_revision != rev)
        assert session.poll() is None
        emit("b", 1, "Next")
        release.set()
        assert _wait_for(session.poll).source == "Next"
        assert len(session._history) == len(session._cache) == 1
        assert session._history[-1][1] == "Next"
    finally:
        release.set()
        session.close()


def test_widget_assembled_turn_depends_on_all_sources(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate_contextual.return_value = "Chào bạn"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)
    try:
        for i, text in enumerate(["Hello", "world"]):
            emit(f"w{i}", 1, text, turn=dict(id="t1", role="dialogue", index=i, count=2))
        assert _wait_for(session.poll).source == "Hello\nworld"
        rev = session.source_revision
        emit("w0", 2)
        _wait_for(lambda: session.source_revision != rev)
        assert session.poll() is None
        assert len(session._history) == 1
        session.configure_context(history_turns=3, rules="Short")
        assert not session._slots[0].pending_items
        emit("2", 1, "First", turn=dict(id="t2", index=0, count=2))
        emit("2", 2)
        emit("3", 1, "Last", turn=dict(id="t2", index=1, count=2))
        emit("4", 1, "Done")
        assert _sources(_wait_for(session.poll)) == ["Done"]
    finally:
        session.close()



def test_widget_clear_is_scoped_to_stream_and_does_not_select(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    left = _widget_sender(send, "main")
    right = _widget_sender(send, "other")
    try:
        session.configure_dual_streams(True)
        _widget_sender(send, "empty")("a", 1)
        left("a", 1, "Main")
        assert _wait_for(session.poll).source == "Main"
        right("a", 1, "Other")
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_secondary_stream("other")
        assert _sources(_wait_for(session.poll)) == ["Main", "Other"]
        left("a", 2)
        assert _sources(_wait_for(session.poll)) == ["Other"]
        session.select_stream(None)
        session.select_stream("main")
        assert session._slots[0].pending_items == []
        assert models.translate.call_count == 2
    finally:
        session.close()


def test_widget_invalid_clear_wrong_pid_stale_and_plain_fallback(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    try:
        emit("a", 10, "Keep")
        assert _wait_for(session.poll).source == "Keep"
        rev = session.source_revision
        emit("a", 11, pid=8)
        emit("a", 9)
        emit("a", True)
        emit("0x0", 12)
        emit("a", 12, "Keep")
        emit("a", 11, "Old")
        emit("0x0", 1, "Legacy")
        assert _sources(_wait_for(session.poll)) == ["Legacy", "Keep"]
        assert session.source_revision == rev + 1
        assert models.translate.call_count == 2
    finally:
        session.close()


def test_widget_clear_during_delayed_ocr_does_not_move_replacement(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Bản dịch" for _ in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    started, release, finished = Event(), Event(), Event()

    def locate(targets):
        started.set()
        assert release.wait(4)
        return live_text_hook._LocateOutcome((800, 600), ((1, 2, 3, 4),), ("Before",), True, True)

    try:
        emit("a", 1, "Before")
        assert _wait_for(session.poll).source == "Before"
        monkeypatch.setattr(session, "_should_locate", lambda: True)
        monkeypatch.setattr(session, "_locate_subtitles", locate)
        monkeypatch.setattr(session, "_submit_locate", lambda: None)
        monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.001)
        real_thread = live_text_hook.Thread

        def tracked_thread(*args, **kwargs):
            target = kwargs.pop("target")

            def run():
                try:
                    target()
                finally:
                    finished.set()
            return real_thread(*args, **kwargs, target=run)

        with monkeypatch.context() as patch:
            patch.setattr(live_text_hook, "Thread", tracked_thread)
            session._schedule_relocate_timer(session._revision)
        assert started.wait(3)
        emit("a", 2)
        emit("a", 1, "After", generation=2)
        assert _wait_for(session.poll).source == "After"
        release.set()
        assert finished.wait(3)
        assert session.poll() is None
        assert session._slots[0].active_items[0].box is None
    finally:
        release.set()
        session.close()



def _replay_hook(send, events, wait):
    """Replay sanitized events through the worker JSON reader, with relative delays."""
    for delay_ms, payload in events:
        if delay_ms:
            wait(delay_ms / 1000)
        send(**payload)


def test_hook_trace_replay_is_bounded_and_private(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.return_value = ["Translated"]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        event = dict(stream="private-stream", text="private-source", auto_select=True)
        delays = []
        _replay_hook(send, [(0, dict(event, turn={"partial": True})), (12, event)], delays.append)
        assert _wait_for(session.poll).translation == "Translated"
        trace = session.hook_diagnostics()
        assert delays == [0.012]
        assert trace["counts"]["partial_source"] == trace["counts"]["model_item"] == 1
        assert trace["counts"]["received"] == 2
        assert "private" not in repr(trace) and "Translated" not in repr(trace)
        assert trace["events"][0][2] == trace["events"][1][2]
        small = live_text_hook.HookTrace(limit=2)
        for _ in range(3):
            small.record("received", event["stream"])
        assert [row[0] for row in small.snapshot()["events"]] == [2, 3]
        assert small.snapshot()["events"][0][2] != trace["events"][0][2]
    finally:
        session.close()


@pytest.mark.parametrize("state", ["partial", "unknown", "bad", None, 1])
def test_hook_envelope_never_replays_incomplete_source(monkeypatch, tmp_path, state):
    models = Mock(last_token_count=1)
    models.translate.return_value = ["Done"]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        send("main", "Fragment", auto_select=True, completeness=state)
        send("main", "Fragment", auto_select=True, turn={"partial": True, "completeness": "full"})
        send("main", "Finished", auto_select=True, completeness="full")
        assert _wait_for(session.poll).source == "Finished"
        models.translate.assert_called_once_with(["Finished"])
        with session._condition:
            assert session._snapshot_slots_for_requeue_locked()[0][0].completeness == "full"
    finally:
        session.close()


def test_hook_envelope_keeps_raw_and_rejects_forged_versions():
    event = dict(pid=7, hook="plain", text="Clean", raw_text="<b>Clean</b>", _sources=[1])
    normalized = live_text_hook.normalize_hook_event(event, 7)
    assert normalized["raw_text"] == event["raw_text"]
    assert normalized["stream"] == "plain" and "turn" not in normalized
    assert "_sources" not in normalized and "_sources" in event
    assert live_text_hook.normalize_hook_event(dict(event, turn={"partial": "false"}), 7) is None
    assert live_text_hook.normalize_hook_event(dict(event, source={"op": "clear"}), 7) is None


def test_hook_recoverable_choice_keeps_valid_siblings(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate_contextual.side_effect = [
        "First", live_text_hook.RecoverableLiveModelError("truncated"), "Third",
    ]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        for text in ("Option A", "Option B", "Option C"):
            send("main", text, auto_select=True, turn={"role": "choice", "completeness": "full"})
        sub = _wait_for(session.poll)
        assert [item.translation for item in (sub, *sub.extra)] == ["First", "Third"]
        assert len(session._cache) == 2 and not session._history
        assert models.translate_contextual.call_count == 3
    finally:
        session.close()


def test_hook_bad_final_can_retry_same_line_without_stale_overlay(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate_contextual.side_effect = ["Earlier", "<think>broken", "Correct"]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("main", "Before", auto_select=True)
        assert _wait_for(session.poll).translation == "Earlier"
        send("main", "Current")
        _wait_for(lambda: session.hook_diagnostics()["counts"].get("invalid_result"))
        assert session.poll() is None
        assert len(session._cache) == len(session._history) == 1
        send("main", "Current")
        assert _wait_for(session.poll).translation == "Correct"
        assert len(session._cache) == len(session._history) == 2
    finally:
        session.close()


def test_hook_short_batch_cannot_shift_results(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.return_value = ["Ambiguous"]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        for text in ("Buy 10", "Buy 100"):
            send("main", text, auto_select=True, turn={"role": "choice"})
        _wait_for(lambda: session.hook_diagnostics()["counts"].get("recoverable_batch"))
        assert not session._cache and not session._history and session.poll() is None
    finally:
        session.close()


def test_hook_pivot_drops_truncated_intermediate_without_shifting_choices(monkeypatch, tmp_path):
    from core.translation import live_translator

    pivot = Mock(return_value=["", "Continue"])
    english = Mock(side_effect=lambda texts: ["Translated " + text for text in texts])
    monkeypatch.setattr(live_translator, "_load_mitsua_translator", lambda: pivot)
    monkeypatch.setattr(live_translator, "_load_mbart_translator", lambda: english)
    models = Mock(last_token_count=1)
    models.translate.side_effect = live_translator.load_translator()
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    try:
        for text in ("戻る", "Save", "進む"):
            send("main", text, auto_select=True, turn={"role": "choice"})
        sub = _wait_for(session.poll)
        assert [(it.source, it.translation) for it in (sub, *sub.extra)] == [
            ("Save", "Translated Save"), ("進む", "Translated Continue"),
        ]
        english.assert_called_once_with(["Save", "Continue"])
        assert len(session._cache) == 2 and not session._history
    finally:
        session.close()


def test_hook_late_stream_callback_cannot_publish_into_next_request(monkeypatch, tmp_path):
    models = Mock(last_token_count=1, supports_streaming=True)
    callbacks = []
    ready, release = Event(), Event()

    def translate(text, on_partial=None, **kwargs):
        callbacks.append(on_partial)
        if text == "Second":
            on_partial("Current preview")
            ready.set()
            assert release.wait(4)
        return "Final " + text

    models.translate_contextual.side_effect = translate
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("main", "First", auto_select=True)
        assert _wait_for(session.poll).translation == "Final First"
        send("main", "Second")
        assert ready.wait(3)
        callbacks[0]("Late preview")
        assert session.poll().translation == "Current preview"
        release.set()
        _wait_for(lambda: len(session._history) == 2)
        assert session.poll().translation == "Final Second"
        assert len(session._cache) == 2
    finally:
        release.set()
        session.close()


def test_hook_retry_ignores_late_partial_from_first_attempt(monkeypatch, tmp_path):
    models = Mock(last_token_count=1, supports_streaming=True)
    callbacks = []
    ready, release = Event(), Event()

    def translate(text, on_partial=None, **kwargs):
        callbacks.append(on_partial)
        if len(callbacks) == 1:
            return "..."
        on_partial("Current")
        callbacks[0]("Wrong")
        ready.set()
        assert release.wait(4)
        return "Complete"

    models.translate_contextual.side_effect = translate
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    try:
        send("main", "...Wait for me", auto_select=True)
        assert ready.wait(3)
        assert "Current" in session.poll().translation
        assert not session._history and not session._cache
        release.set()
        _wait_for(lambda: len(session._history) == 1)
        assert "Complete" in session.poll().translation
        counts = session.hook_diagnostics()["counts"]
        assert counts["retry"] == counts["stale_partial"] == counts["cache_write"] == 1
    finally:
        release.set()
        session.close()


def test_widget_new_groups_without_clear_do_not_accumulate(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate_contextual.side_effect = lambda text, **_: "Vi: " + text
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)
    try:
        for i in range(10):
            text = f"Dialogue number {i}."
            emit(str(i), 1, text)
            result = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
            assert _sources(result) == [text]
        session.configure_temperature(0.2)
        assert _sources(_wait_for(session.poll)) == ["Dialogue number 9."]
        emit("9", 2)
        _wait_for(lambda: not session._slots[0].active_items)
        assert session.streams()[0].preview == ""
    finally:
        session.close()


def test_widget_new_display_group_requires_fresh_ocr_to_keep_old_box(monkeypatch, tmp_path):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Vi: " + text for text in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    old_box = (10, 10, 120, 40)
    dialogue_box = (40, 400, 740, 520)

    def locate():
        targets = session._active_locate_targets
        future = Future()
        matched = {text: dialogue_box for text in targets[:1]}
        if "Independent label" in targets:
            matched["Independent label"] = old_box
        boxes = tuple(matched.get(text) for text in targets)
        recognized = tuple(
            ("Different label" if targets[0] == "Changed scene" and text == "Independent label" else text)
            if box else ""
            for text, box in zip(targets, boxes)
        )
        future.set_result(live_text_hook._LocateOutcome((800, 600), boxes, recognized, True, True))
        return future

    def published():
        sub = session.poll()
        return sub if sub and not sub.layout_only else None

    monkeypatch.setattr(session, "_submit_locate", locate)
    try:
        emit("label", 1, "Independent label")
        assert _wait_for(published).box == old_box
        emit("b", 1, "New dialogue")
        assert _sources(_wait_for(published)) == ["Independent label", "New dialogue"]
        emit("c", 1, "Changed scene")
        assert _sources(_wait_for(published)) == ["Changed scene"]
    finally:
        session.close()


def test_widget_explicit_choice_group_spans_batches(monkeypatch, tmp_path):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Vi: " + text for text in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    turn = {"id": "choices", "role": "choice"}
    try:
        for index in range(2):
            emit(f"option-{index}", 1, "Continue", turn=turn)
            sub = _wait_for(session.poll)
            assert _sources(sub) == ["Continue"] * (index + 1)
        emit("dialogue", 1, "After the choices")
        sub = _wait_for(lambda: (result := session.poll()) and not result.layout_only and result)
        assert _sources(sub) == ["After the choices"]
    finally:
        session.close()


@pytest.mark.parametrize("contextual", [False, True])
@pytest.mark.parametrize("plain, wrapped", [
    ("One complete sentence.", "One complete\nsentence."),
    ("彼は「はい」と言った。", "彼は「はい」と\n言った。"),
])
def test_widget_wrap_redraw_in_same_burst_calls_model_once(monkeypatch, tmp_path, contextual, plain, wrapped):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Translated"] * len(texts)
    models.translate_contextual.return_value = "Translated"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=contextual)
    emit = _widget_sender(send)
    try:
        emit("a", 1, plain)
        emit("b", 1, wrapped)
        assert _sources(_wait_for(session.poll)) == [wrapped]
        assert models.translate.call_count + models.translate_contextual.call_count == 1
        if contextual:
            assert len(session._history) == 1
        emit("a", 2)
        emit("b", 2)
        _wait_for(lambda: not session._slots[0].active_items)
        assert session.poll() is None
    finally:
        session.close()


@pytest.mark.parametrize("contextual", [False, True])
def test_widget_explicit_redraw_reuses_completed_turn_across_batches(monkeypatch, tmp_path, contextual):
    models = Mock(last_token_count=1)
    models.translate.return_value = ["Translated"]
    models.translate_contextual.return_value = "Translated"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=contextual)
    emit = _widget_sender(send)
    turn = dict(id="line-1", role="dialogue", completeness="full")
    try:
        emit("a", 1, "One complete sentence.", turn=turn)
        assert _wait_for(session.poll).source == "One complete sentence."
        emit("b", 1, "One complete\nsentence.", turn=turn)
        sub = _wait_for(lambda: (result := session.poll()) and not result.layout_only and result)
        assert _sources(sub) == ["One complete\nsentence."]
        assert models.translate.call_count + models.translate_contextual.call_count == 1
        if contextual:
            assert len(session._history) == 1
    finally:
        session.close()


@pytest.mark.parametrize("lines, evidence", [
    (("Wait here.", "Do not wait\nhere."), ({}, {})),
    (("Pay 10 coins.", "Pay 100\ncoins."), ({}, {})),
    (("Wait here.", "Wait\nhere?"), ({}, {})),
    (("Wait here.", "Wait here."), ({}, {})),
    (("Wait here.", "Wait\nhere."), ({"speaker": "Alice"}, {"speaker": "Bob"})),
    (("Wait here.", "Wait\nhere."), ({"turn": {"id": "one"}}, {"turn": {"id": "two"}})),
    (("Wait here.", "Wait\nhere."), ({"turn": {"role": "choice"}}, {"turn": {"role": "choice"}})),
])
def test_widget_redraw_preserves_distinct_items(monkeypatch, tmp_path, lines, evidence):
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: ["Translated"] * len(texts)
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    try:
        for idx, (line, meta) in enumerate(zip(lines, evidence)):
            emit(str(idx), 1, line, **meta)
        assert _sources(_wait_for(session.poll)) == list(lines)
        models.translate.assert_called_once_with(list(lines))
    finally:
        session.close()


@pytest.mark.parametrize("contextual", [False, True])
def test_widget_wrap_redraw_with_intervening_speaker_in_same_burst_calls_model_once(
    monkeypatch, tmp_path, contextual,
):
    plain = "No duh! This summer is my big chance! By the time we get back, I'm gonna be faster than Prez!"
    wrapped = "No duh! This summer is my big chance!\nBy the time we get back, I'm gonna be\nfaster than Prez!"
    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    models.translate_contextual.side_effect = lambda text, **_: f"Vi: {text}"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=contextual)
    emit = _widget_sender(send)
    try:
        emit("main", 1, plain)
        emit("name", 1, "Tokai Teio")
        emit("log1", 1, wrapped)
        sub = _wait_for(session.poll)
        sources = _sources(sub)
        assert sources == ["Tokai Teio", wrapped] or sources == [wrapped, "Tokai Teio"]
        assert plain not in sources
        if contextual:
            assert models.translate_contextual.call_count == 2
        else:
            models.translate.assert_called_once()
            assert len(models.translate.call_args.args[0]) == 2
    finally:
        session.close()


@pytest.mark.parametrize("contextual", [False, True])
def test_widget_wrap_redraw_arriving_after_gather_window_reuses_cache_and_replaces_active(
    monkeypatch, tmp_path, contextual,
):
    plain = "So once we're there, hit me with the toughest regimen you got!"
    wrapped = "So once we're there, hit me with the\ntoughest regimen you got!"
    models = Mock(last_token_count=1)
    models.translate.return_value = ["Translated"]
    models.translate_contextual.return_value = "Translated"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=contextual)
    emit = _widget_sender(send)
    try:
        emit("main", 1, plain)
        assert _wait_for(session.poll).source == plain
        assert models.translate.call_count + models.translate_contextual.call_count == 1
        sleep(0.08)
        emit("log1", 1, wrapped)
        sub = _wait_for(lambda: (result := session.poll()) and not result.layout_only and result)
        assert _sources(sub) == [wrapped]
        assert models.translate.call_count + models.translate_contextual.call_count == 1
        if contextual:
            assert len(session._history) == 1
    finally:
        session.close()


def test_widget_wrap_redraw_while_inflight_does_not_cancel_and_reuses_result(monkeypatch, tmp_path):
    plain = "Afterwards, Teio dives right in to her summer training with the same passion."
    wrapped = "Afterwards, Teio dives right in to her\nsummer training with the same passion."
    started, release = Event(), Event()
    models = Mock(last_token_count=1)

    def translate(text, **_kwargs):
        started.set()
        assert release.wait(4)
        return "Translated"

    models.translate_contextual.side_effect = translate
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)
    try:
        emit("main", 1, plain)
        assert started.wait(3)
        emit("log1", 1, wrapped)
        _wait_for(lambda: len(session._slots[0].pending_items) == 2)
        release.set()
        first = _wait_for(lambda: (result := session.poll()) and not result.layout_only and result)
        assert _sources(first) == [plain]
        second = _wait_for(lambda: (result := session.poll()) and not result.layout_only and result)
        assert _sources(second) == [wrapped]
        assert models.translate_contextual.call_count == 1
        assert len(session._history) == 1
        assert session.hook_diagnostics()["counts"].get("stale_result", 0) == 0
    finally:
        release.set()
        session.close()


def test_widget_pool_subset_updates_retire_offscreen_backlog_and_hidden_nameplate_via_ocr(
    monkeypatch, tmp_path,
):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models)
    emit = _widget_sender(send)
    name_box = (240, 680, 380, 720)
    dialogue_box = (160, 760, 900, 860)
    visible_screen: dict[str, tuple[int, int, int, int]] = {
        "Turn one dialogue.": dialogue_box,
        "Tokai Teio": name_box,
    }

    def locate():
        targets = session._active_locate_targets
        future = Future()
        boxes = tuple(visible_screen.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        future.set_result(live_text_hook._LocateOutcome((1000, 900), boxes, recognized, True, True))
        return future

    def published():
        sub = session.poll()
        return sub if sub and not sub.layout_only else None

    monkeypatch.setattr(session, "_submit_locate", locate)
    try:
        # Initial burst populates a widget pool with visible dialogue/nameplate + hidden UI/backlog items.
        emit("main", 1, "Turn one dialogue.")
        emit("name", 1, "Tokai Teio")
        emit("hello", 1, "Hello")
        emit("log0", 1, "Earlier backlog line.")
        assert _wait_for(published) is not None

        # Turn 2: only w_main updates (subset of display_widgets). OCR confirms main + nameplate only.
        visible_screen.clear()
        visible_screen.update({"Turn two dialogue.": dialogue_box, "Tokai Teio": name_box})
        emit("main", 2, "Turn two dialogue.")
        turn2 = _wait_for(published)
        assert set(_sources(turn2)) == {"Turn two dialogue.", "Tokai Teio"}

        # Turn 3 (narration): game hides nameplate via SetActive(false) without op='clear'.
        visible_screen.clear()
        visible_screen["Narration line without speaker."] = dialogue_box
        emit("main", 3, "Narration line without speaker.")
        turn3 = _wait_for(published)
        assert _sources(turn3) == ["Narration line without speaker."]
        assert turn3.box == dialogue_box
    finally:
        session.close()


def test_delayed_relocate_retires_located_widget_when_disappeared_from_screen(monkeypatch, tmp_path):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models)
    emit = _widget_sender(send)
    name_box = (240, 680, 380, 720)
    dialogue_box = (160, 760, 900, 860)
    visible_screen = {"Dialogue line.": dialogue_box, "Tokai Teio": name_box}

    def locate_targets(targets):
        boxes = tuple(visible_screen.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        return live_text_hook._LocateOutcome((1000, 900), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.01)
    try:
        emit("main", 1, "Dialogue line.")
        emit("name", 1, "Tokai Teio")
        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert set(_sources(first)) == {"Dialogue line.", "Tokai Teio"}

        # Nameplate disappears from screen before relocate runs (no op='clear').
        visible_screen.pop("Tokai Teio")
        session._schedule_relocate_timer(session._revision)
        refined = _wait_for(session.poll)
        assert _sources(refined) == ["Dialogue line."]
        assert refined.box == dialogue_box
    finally:
        session.close()


def test_initial_multi_widget_burst_holds_unlocated_hidden_siblings_without_flashing_fallback(
    monkeypatch, tmp_path,
):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models)
    emit = _widget_sender(send)
    dialogue_box = (160, 760, 900, 860)
    visible_screen = {"Main dialogue line.": dialogue_box}
    relocate_done = Event()

    def locate_targets(targets):
        boxes = tuple(visible_screen.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        if len(targets) == 3:
            relocate_done.set()
        return live_text_hook._LocateOutcome((1000, 900), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.02)
    try:
        emit("main", 1, "Main dialogue line.")
        emit("hello", 1, "Hello")
        emit("log0", 1, "Hidden backlog line.")
        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert _sources(first) == ["Main dialogue line."]
        assert first.box == dialogue_box
        assert relocate_done.wait(3)
        _wait_for(lambda: not session._slots[0].pending_relocate_items)
        assert session.poll() is None
    finally:
        session.close()


def test_staggered_choice_fade_in_held_at_45ms_promotes_at_260ms_relocate(monkeypatch, tmp_path):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models)
    emit = _widget_sender(send)
    box1 = (240, 300, 640, 340)
    box2 = (240, 370, 640, 410)
    box3 = (240, 440, 640, 480)
    pass_count = [0]

    def locate_targets(targets):
        pass_count[0] += 1
        if pass_count[0] == 1:
            visible = {"Choice A": box1}
        else:
            visible = {"Choice A": box1, "Choice B": box2, "Choice C": box3}
        boxes = tuple(visible.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        return live_text_hook._LocateOutcome((1000, 900), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.02)
    try:
        emit("c1", 1, "Choice A")
        emit("c2", 1, "Choice B")
        emit("c3", 1, "Choice C")
        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert _sources(first) == ["Choice A"]
        assert first.box == box1

        promoted = _wait_for(session.poll)
        assert _sources(promoted) == ["Choice A", "Choice B", "Choice C"]
        assert [it.box for it in (promoted, *promoted.extra)] == [box1, box2, box3]
    finally:
        session.close()


def test_single_or_all_unlocated_stylized_font_still_renders_fallback(monkeypatch, tmp_path):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Stylized.exe", models)
    emit = _widget_sender(send)

    def submit_locate():
        targets = session._active_locate_targets
        future = Future()
        future.set_result(
            live_text_hook._LocateOutcome(
                (1000, 900), (None,) * len(targets), ("",) * len(targets), True, True,
            )
        )
        return future

    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    try:
        emit("c1", 1, "Stylized Option 1")
        emit("c2", 1, "Stylized Option 2")
        sub = _wait_for(lambda: (res := session.poll()) and not res.layout_only and res)
        assert _sources(sub) == ["Stylized Option 1", "Stylized Option 2"]
        assert [it.box for it in (sub, *sub.extra)] == [None, None]
    finally:
        session.close()


def test_multi_widget_burst_streams_located_dialogue_without_flashing_hidden_siblings(
    monkeypatch, tmp_path,
):
    from concurrent.futures import Future

    dialogue_box = (160, 760, 900, 860)
    visible_screen = {"Main dialogue line.": dialogue_box}
    locate_future_holder = []
    hidden1_partial_done = Event()
    release_hidden1 = Event()
    main_partial_sent = Event()
    release_main = Event()
    hidden2_started = Event()
    release_hidden2 = Event()

    class StreamingBatchModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 10

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            assert on_partial is not None
            if text == "Hidden first.":
                # Partial before locate finishes must not flash at fallback box.
                on_partial("Ẩn trước 1")
                hidden1_partial_done.set()
                assert release_hidden1.wait(3)
                # Partial after locate finishes must still stay suppressed for hidden sibling.
                on_partial("Ẩn trước 2")
                return "Vi: Hidden first."
            if text == "Main dialogue line.":
                on_partial("Đang dịch")
                on_partial("Đang dịch lời thoại")
                main_partial_sent.set()
                assert release_main.wait(3)
                return "Lời thoại chính hoàn chỉnh."
            if text == "Hidden backlog.":
                hidden2_started.set()
                on_partial("Ẩn sau")
                assert release_hidden2.wait(3)
                return "Vi: Hidden backlog."
            return f"Vi: {text}"

        def close(self):
            pass

    session, send = _frida_game_session(
        monkeypatch, tmp_path, tmp_path / "Umamusume.exe", StreamingBatchModels(), contextual=True,
    )
    emit = _widget_sender(send)

    def locate_targets(targets):
        boxes = tuple(visible_screen.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        return live_text_hook._LocateOutcome((1000, 900), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        locate_future_holder.append((future, session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 5.0)
    try:
        emit("h1", 1, "Hidden first.")
        emit("main", 1, "Main dialogue line.")
        emit("h2", 1, "Hidden backlog.")
        assert hidden1_partial_done.wait(3)
        # No fallback flash before locate finishes.
        assert session.poll() is None

        # Finish locate, then let hidden1 emit again and finish.
        future, targets = locate_future_holder[0]
        future.set_result(locate_targets(targets))
        release_hidden1.set()

        # Visible main dialogue streams live onto its exact box.
        assert main_partial_sent.wait(3)
        partial = _wait_for(lambda: (sub := session.poll()) and sub.is_partial and sub)
        assert partial.is_partial is True
        assert _sources(partial) == ["Main dialogue line."]
        assert partial.translation == "Đang dịch lời thoại"
        assert partial.box == dialogue_box

        # Release main dialogue: its finished text publishes immediately and hidden2
        # is confirmed offscreen by OCR and skipped without invoking the model.
        release_main.set()
        final = _wait_for(lambda: (sub := session.poll()) and not sub.is_partial and not sub.layout_only and sub)
        assert _sources(final) == ["Main dialogue line."]
        assert final.translation == "Lời thoại chính hoàn chỉnh."
        assert final.box == dialogue_box
        assert not hidden2_started.is_set()
        assert any(it.source == "Hidden backlog." for it in session._slots[0].pending_relocate_items)
    finally:
        release_hidden1.set()
        release_main.set()
        release_hidden2.set()
        session.close()


def test_multi_widget_burst_streams_visible_widgets_and_with_cached_sibling(monkeypatch, tmp_path):
    from concurrent.futures import Future

    name_box = (120, 680, 360, 720)
    dialogue_box = (160, 760, 900, 860)
    visible_screen = {
        "カレンブーケドール": name_box,
        "Line one": dialogue_box,
        "Line two": dialogue_box,
    }
    name_partial_ready = Event()
    release_name = Event()
    line1_partial_ready = Event()
    release_line1 = Event()
    line2_partial_ready = Event()
    release_line2 = Event()

    class StreamingVisibleModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 8
            self.calls = []

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.calls.append(text)
            assert on_partial is not None
            if text == "カレンブーケドール":
                on_partial("Curren")
                name_partial_ready.set()
                assert release_name.wait(3)
                return "Curren Bouquetd'or"
            if text == "Line one":
                on_partial("Dòng")
                line1_partial_ready.set()
                assert release_line1.wait(3)
                return "Dòng một"
            if text == "Line two":
                on_partial("Dòng hai đang")
                line2_partial_ready.set()
                assert release_line2.wait(3)
                return "Dòng hai xong"
            return f"Vi: {text}"

        def close(self):
            pass

    models = StreamingVisibleModels()
    session, send = _frida_game_session(
        monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models, contextual=True,
    )
    emit = _widget_sender(send)

    def locate_targets(targets):
        boxes = tuple(visible_screen.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        return live_text_hook._LocateOutcome((1000, 900), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 5.0)
    try:
        # Burst 1: both nameplate and dialogue are uncached; both stream in place.
        emit("name", 1, "カレンブーケドール")
        emit("body", 1, "Line one")
        assert name_partial_ready.wait(3)
        p1 = _wait_for(lambda: (sub := session.poll()) and sub.is_partial and sub)
        assert _sources(p1) == ["カレンブーケドール"]
        assert p1.translation == "Curren"
        assert p1.box == name_box

        release_name.set()
        assert line1_partial_ready.wait(3)
        p2 = _wait_for(lambda: (sub := session.poll()) and sub.is_partial and sub)
        assert _sources(p2) == ["カレンブーケドール", "Line one"]
        assert [it.translation for it in (p2, *p2.extra)] == ["Curren Bouquetd'or", "Dòng"]
        assert [it.box for it in (p2, *p2.extra)] == [name_box, dialogue_box]

        release_line1.set()
        f1 = _wait_for(lambda: (sub := session.poll()) and not sub.is_partial and not sub.layout_only and sub)
        assert [it.translation for it in (f1, *f1.extra)] == ["Curren Bouquetd'or", "Dòng một"]

        # Burst 2: nameplate hits cache while dialogue is uncached (len(new_tasks)==2, len(uncached)==1).
        emit("name2", 1, "カレンブーケドール")
        emit("body2", 1, "Line two")
        assert line2_partial_ready.wait(3)
        p3 = _wait_for(lambda: (sub := session.poll()) and sub.is_partial and sub)
        assert _sources(p3) == ["カレンブーケドール", "Line two"]
        assert [it.translation for it in (p3, *p3.extra)] == ["Curren Bouquetd'or", "Dòng hai đang"]
        assert [it.box for it in (p3, *p3.extra)] == [name_box, dialogue_box]

        release_line2.set()
        f2 = _wait_for(lambda: (sub := session.poll()) and not sub.is_partial and not sub.layout_only and sub)
        assert [it.translation for it in (f2, *f2.extra)] == ["Curren Bouquetd'or", "Dòng hai xong"]
        assert models.calls == ["カレンブーケドール", "Line one", "Line two"]
    finally:
        release_name.set()
        release_line1.set()
        release_line2.set()
        session.close()


def test_multi_widget_burst_retry_ignores_stale_partial_and_streams_second_attempt(monkeypatch, tmp_path):
    models = Mock(last_token_count=1, supports_streaming=True)
    callbacks = []
    ready, release = Event(), Event()

    def translate(text, on_partial=None, **kwargs):
        callbacks.append(on_partial)
        if text == "First":
            return "Vi First"
        if text == "...Wait for me":
            return "..."
        on_partial("Current")
        callbacks[-2]("Wrong")
        ready.set()
        assert release.wait(4)
        return "Complete"

    models.translate_contextual.side_effect = translate
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)
    try:
        emit("w1", 1, "First")
        emit("w2", 1, "...Wait for me")
        assert ready.wait(3)
        partial = _wait_for(lambda: (sub := session.poll()) and sub.is_partial and sub)
        assert [it.translation for it in (partial, *partial.extra)] == ["Vi First", "...Current"]
        release.set()
        final = _wait_for(lambda: (sub := session.poll()) and not sub.is_partial and not sub.layout_only and sub)
        assert [it.translation for it in (final, *final.extra)] == ["Vi First", "...Complete"]
        counts = session.hook_diagnostics()["counts"]
        assert counts["retry"] == 1
        assert counts["stale_partial"] == 1
    finally:
        release.set()
        session.close()


@pytest.fixture
def anchor_session(tmp_path):
    rec = SimpleNamespace(
        recognition_cache_scope=Mock(return_value=(object(), "small")),
        recognize_boxes=Mock(side_effect=lambda frame, boxes: ["No", "13"][:len(boxes)]),
        close=Mock(),
    )
    obj = live_text_hook.LiveTextHookSession(
        tmp_path, SimpleNamespace(pid=7), lambda: None, ocr_probe_factory=lambda: rec,
    )
    frame = np.zeros((30, 40, 3), dtype=np.uint8)
    boxes = [(1, 1, 9, 18), (20, 12, 36, 26)]

    def run(image=frame, coords=boxes):
        return obj._run_anchor_recognizer(image, coords, (obj._revision, obj._capture_generation))

    try:
        yield obj, rec, frame, boxes, run
    finally:
        obj.close()


def test_anchor_only_reuses_exact_ordered_crops(anchor_session):
    obj, rec, frame, boxes, run = anchor_session
    result = run()
    result.clear()
    frame[0, 0] = 255
    assert run(np.asfortranarray(frame)) == ["No", "13"]
    assert rec.recognize_boxes.call_count == 1
    frame[25, 35, 2] ^= 1
    assert run() == ["No", "13"]
    run(coords=boxes[::-1])
    run(coords=[(21, 12, 37, 26), boxes[0]])
    run(coords=boxes[:1])
    run(frame[:-1], boxes[:1])
    assert rec.recognize_boxes.call_count == 6
    assert obj._cache == {} and not obj._history


@pytest.mark.parametrize("reset", ["clear", "clear_context", "_reset_capture"])
def test_anchor_reset_during_and_after_recognition(anchor_session, reset):
    obj, rec, _, _, run = anchor_session
    run()
    getattr(obj, reset)()
    assert obj._anchor_batch is None

    def delayed(*args):
        getattr(obj, reset)()
        return ["No", "13"]

    rec.recognize_boxes.side_effect = delayed
    run()
    assert obj._anchor_batch is None
    rec.recognize_boxes.side_effect = None
    rec.recognize_boxes.return_value = ["Yes", "12"]
    assert run() == run() == ["Yes", "12"]
    assert rec.recognize_boxes.call_count == 3
    obj.close()
    assert obj._anchor_batch is None


@pytest.mark.parametrize("bad", [None, ["No"], [None, "13"], RuntimeError("worker exited")])
def test_anchor_failed_or_incomplete_batch_never_reused(anchor_session, bad):
    obj, rec, frame, _, run = anchor_session
    run()
    frame[1, 1, 0] = 1
    rec.recognize_boxes.side_effect = [bad, ["Yes", "12"]]
    run()
    assert obj._anchor_batch is None
    obj._anchor_rec_retry_at = 0
    assert run() == ["Yes", "12"]
    assert rec.recognize_boxes.call_count == 3


def test_anchor_worker_model_and_memory_limits(anchor_session, monkeypatch):
    obj, rec, _, _, run = anchor_session
    run()
    worker = object()
    for scope in ((worker, "small"), (worker, "medium"), None, None):
        rec.recognition_cache_scope.return_value = scope
        run()
    assert rec.recognize_boxes.call_count == 5
    assert obj._anchor_batch is None
    rec.recognition_cache_scope.return_value = (worker, "medium")
    monkeypatch.setattr(live_text_hook, "_ANCHOR_PIXEL_BUDGET", 1)
    run()
    run()
    assert obj._anchor_batch is None
    assert rec.recognize_boxes.call_count == 7


def test_anchor_hit_recomputes_matching_for_new_targets(anchor_session):
    obj, rec, _, _, _ = anchor_session
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    boxes = [(100, 100, 760, 160), (100, 300, 760, 360)]
    obj._should_locate = lambda: True
    obj._grab_dialogue_frame = lambda: (frame, (0, 0, 960, 540))
    obj._run_detector = Mock(return_value=[(box, .98) for box in boxes])
    rec.recognize_boxes.side_effect = None
    rec.recognize_boxes.return_value = ["I cannot go.", "I can go."]
    first = obj._locate_subtitles(("I cannot go.", "I can go."))
    second = obj._locate_subtitles(("I can go.", "I cannot go."))
    assert all(first.boxes) and first.boxes[0] != first.boxes[1]
    assert second.boxes == first.boxes[::-1]
    assert obj._run_detector.call_count == 2
    assert rec.recognize_boxes.call_count == 1


def test_anchor_late_revision_and_low_memory_fall_back(anchor_session, monkeypatch):
    obj, rec, _, _, run = anchor_session

    def obsolete(*args):
        with obj._condition:
            obj._revision += 1
        return ["No", "13"]

    rec.recognize_boxes.side_effect = obsolete
    run()
    assert obj._anchor_batch is None
    rec.recognize_boxes.side_effect = None
    rec.recognize_boxes.return_value = ["Yes", "12"]
    assert run() == ["Yes", "12"]
    monkeypatch.setattr(np, "array_equal", Mock(side_effect=MemoryError))
    assert run() == ["Yes", "12"]
    assert rec.recognize_boxes.call_count == 3


@pytest.fixture
def capture_detector(tmp_path, monkeypatch):
    detector = SimpleNamespace(
        ocr_worker_scope=Mock(return_value=object()),
        detect_text=Mock(return_value=[((10, 10, 110, 34), .98)]), close=Mock(),
    )
    target = SimpleNamespace(pid=7, hwnd=2, bounds=lambda: (0, 0, 160, 90))
    obj = live_text_hook.LiveTextHookSession(
        tmp_path, target, lambda: None, detector_factory=lambda: detector,
    )
    obj._should_locate = lambda: True
    frame = np.zeros((90, 160, 3), np.uint8)
    monkeypatch.setattr(live_text_hook, "_CAPTURE_POLL_STEP_SECONDS", 0)

    def locate(*frames):
        seq = iter(frames or (frame,))
        if obj._capture is None:
            obj._capture = SimpleNamespace()
        obj._capture.grab = lambda region: next(seq, None)
        return obj._locate_subtitles(("Yes",))

    try:
        yield obj, detector, frame, locate
    finally:
        obj.close()


def test_detection_cache_uses_final_poll_and_independent_snapshot(capture_detector, monkeypatch):
    obj, detector, frame, locate = capture_detector
    first = locate()
    original = np.array_equal
    compare = Mock(side_effect=original)
    monkeypatch.setattr(np, "array_equal", compare)
    assert locate(frame.copy()) == first
    assert compare.call_count == 1
    assert detector.detect_text.call_count == 1
    changed = frame.copy()
    changed[-1, -1, 2] = 1
    locate(frame, None, changed)
    assert detector.detect_text.call_count == 2
    changed[-1, -1, 2] = 0
    locate(changed)
    assert detector.detect_text.call_count == 3
    assert locate(None) == first
    assert detector.detect_text.call_count == 3
    locate(None, frame, None, frame.copy())
    assert detector.detect_text.call_count == 3


@pytest.mark.parametrize("action", ["clear", "clear_context", "_reset_capture"])
def test_detection_cache_reset_and_late_completion(capture_detector, action):
    obj, detector, _, locate = capture_detector
    locate()
    getattr(obj, action)()
    assert obj._last_detection is None

    def late(*args, **kwargs):
        getattr(obj, action)()
        return []

    detector.detect_text.side_effect = late
    locate()
    assert obj._last_detection is None
    detector.detect_text.side_effect = None
    locate()
    locate()
    assert detector.detect_text.call_count == 3
    obj.close()
    assert obj._last_detection is None and obj._last_capture_frame is None


def test_detection_cache_discovery_resize_and_worker_scope(capture_detector):
    obj, detector, frame, locate = capture_detector
    locate()
    other = frame.copy()
    other[1, 1] = 255
    obj._capture.grab = lambda region: other
    obj._grab_dialogue_frame()  # Concurrent discovery advanced the capture without detection.
    locate(other)
    obj._target.bounds = lambda: (0, 0, 160, 80)
    locate(other[:80])
    obj._detector_size = "small" if obj._detector_size != "small" else "medium"
    locate(other[:80])
    detector.ocr_worker_scope.return_value = object()
    locate(other[:80])
    detector.ocr_worker_scope.return_value = None
    locate(other[:80])
    locate(other[:80])
    assert detector.detect_text.call_count == 7


def test_detection_cache_skips_failed_and_cropped_inputs(capture_detector):
    obj, detector, frame, locate = capture_detector
    locate()
    obj._run_detector(frame[20:40])
    assert detector.detect_text.call_count == 2
    detector.detect_text.side_effect = RuntimeError("lost worker")
    frame[0, 0] = 1
    locate()
    assert obj._last_detection is None
    obj._detector_retry_at = 0
    detector.detect_text.side_effect = None
    locate()
    assert detector.detect_text.call_count == 4


def test_detection_cache_does_not_freeze_selection_or_share_mutable_results(capture_detector):
    obj, detector, frame, _ = capture_detector
    boxes = [(10, 10, 110, 34), (10, 60, 110, 84)]
    detector.detect_text.return_value = [(box, .99) for box in boxes]
    rec = SimpleNamespace(ocr_worker_scope=lambda: None, close=Mock(),
                          recognition_cache_scope=lambda: "worker",
                          recognize_boxes=Mock(return_value=["12 tickets", "13 tickets"]))
    obj._ocr_probe_factory = lambda: rec
    obj._capture = SimpleNamespace(grab=lambda _: frame.copy())
    first = obj._locate_subtitles(("12 tickets", "13 tickets"))
    obj._run_detector(obj._last_capture_frame).clear()
    second = obj._locate_subtitles(("13 tickets", "12 tickets"))
    assert all(first.boxes) and first.boxes[0] != first.boxes[1]
    assert second.boxes == first.boxes[::-1]
    assert detector.detect_text.call_count == rec.recognize_boxes.call_count == 1
    assert not obj._cache and not obj._history


def test_anchor_matcher_preserves_direction_and_bounds():
    matcher = live_text_hook._AnchorMatcher()
    texts = ("", "！", "12", "13", "No.", "I cannot go", "I can go", "行きます",
             "行きません", "行き\nます", "A\ud800", "ABCD", "ABCD12345", "a" * 513)
    for a in texts:
        for b in texts:
            assert matcher.score(a, b) == live_text_hook._anchor_text_similarity(a, b)
    assert matcher.score("?", "?") == 0
    assert matcher.score("Hello!", "hello") == 1
    assert matcher.score("ABCD", "ABCD12345") != matcher.score("ABCD12345", "ABCD")
    before = matcher._score.cache_info()
    matcher.score("z" * 513, "12")
    assert matcher._score.cache_info() == before
    for i in range(300):
        matcher.score(str(i), "13")
    assert matcher._score.cache_info().currsize == 256
    assert matcher._normalize.cache_info().currsize == 128


@pytest.mark.parametrize("reset", ["clear", "clear_context", "_reset_capture", "close"])
def test_anchor_matcher_detached_on_reset(anchor_session, reset):
    obj, rec, _, _, _ = anchor_session
    obj._should_locate = lambda: True
    frame = np.zeros((540, 960, 3), np.uint8)
    obj._grab_dialogue_frame = lambda: (frame, (0, 0, 960, 540))
    obj._run_detector = lambda _: [((100, 100, 760, 160), .99)]
    obj._locate_subtitles(("No",))
    old = obj._anchor_matcher
    hits = old._score.cache_info().hits
    obj._locate_subtitles(("No",))
    assert old._score.cache_info().hits > hits
    getattr(obj, reset)()
    old.score("late", "result")
    assert obj._anchor_matcher is None
    if reset != "close":
        obj._locate_subtitles(("Yes",))
        assert obj._anchor_matcher is not old


def test_widget_redraw_fast_path_keeps_explicit_ids_and_wraps():
    def turn(key, text, turn_id=""):
        source = SimpleNamespace(stream="story", object_id=key)
        return live_text_hook.HookTurn(text, turn_id=turn_id, sources=(source,))

    redraw = live_text_hook.is_widget_redraw
    assert redraw(turn("a", "Yes", "1"), turn("b", "Yes", "1"))
    assert not redraw(turn("a", "Yes"), turn("b", "Yes"), same_burst=True)
    assert redraw(turn("a", "行き\nます"), turn("b", "行きます"), same_burst=True)
    assert not redraw(turn("a", "行き\nます"), turn("b", "行きます"))
    assert not redraw(turn("a", "12 tickets"), turn("b", "13 tickets"), same_burst=True)


def test_hook_widgets_evicts_inactive_lru_past_capacity_without_dropping_new_dialogue_or_active_subtitles(
    monkeypatch, tmp_path,
):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models)
    emit_ui = _widget_sender(send, "hud")
    emit_story = _widget_sender(send, "story")
    name_box = (424, 793, 692, 849)
    dialogue_box = (690, 911, 1202, 1012)
    choice_box = (520, 480, 1400, 540)
    visible_screen = {
        "Cheval Grand": name_box,
        "I'm fine. Just forget about it.\n...Bye.": dialogue_box,
        "Keep training together": choice_box,
    }

    def locate_targets(targets):
        boxes = tuple(visible_screen.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        return live_text_hook._LocateOutcome((1920, 1080), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.02)
    try:
        # Register initial story widgets, then flood >4096 non-cleared widgets across UI/backlog.
        emit_story("w_name", 1, "Satono Crown")
        emit_story("w_main", 1, "...I bombed it.")
        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert set(_sources(first)) == {"Satono Crown", "...I bombed it."}

        for idx in range(4200):
            send(
                "hud",
                f"HUD {idx}",
                source={"object_id": f"hud_{idx}", "seq": 1, "generation": 1, "op": "update"},
                auto_select=False,
            )

        # Now brand-new story widgets (>4096 total entries, including a newly instantiated visible choice widget
        # and newly instantiated hidden backlog widgets) fire alongside persistent w_name and w_main.
        emit_story("log_prev_name", 1, "Satono Crown")
        emit_story("log_prev_body", 1, "...I bombed it.")
        emit_story("w_name", 2, "Cheval Grand")
        emit_story("w_main", 2, "I'm fine. Just forget about it.\n...Bye.")
        emit_story("w_choice_new", 1, "Keep training together")

        published = _wait_for(
            lambda: (sub := session.poll()) and not sub.layout_only and "Cheval Grand" in _sources(sub) and sub
        )
        assert set(_sources(published)) == {
            "Cheval Grand",
            "I'm fine. Just forget about it.\n...Bye.",
            "Keep training together",
        }
        assert all(it.box is not None for it in (published, *published.extra))
        assert session.hook_diagnostics()["counts"].get("ignored_widget", 0) == 0
        assert len(session._widgets._entries) == 4096
        _ = emit_ui
    finally:
        session.close()


def test_separate_hidden_backlog_widget_batch_does_not_stack_fallback_above_located_survivors(
    monkeypatch, tmp_path,
):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models)
    emit = _widget_sender(send)
    name_box = (424, 793, 692, 849)
    dialogue_box = (690, 911, 1202, 1012)
    visible_screen = {
        "Cheval Grand": name_box,
        "I'm fine. Just forget about it.\n...Bye.": dialogue_box,
    }
    relocate_done = Event()

    def locate_targets(targets):
        boxes = tuple(visible_screen.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        if "Satono Crown" in targets and len(targets) == 4:
            relocate_done.set()
        return live_text_hook._LocateOutcome((1920, 1080), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.02)
    try:
        # Batch 1: visible Turn 2 nameplate + dialogue locate on screen.
        emit("w_name", 1, "Cheval Grand")
        emit("w_main", 1, "I'm fine. Just forget about it.\n...Bye.")
        turn2 = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert set(_sources(turn2)) == {"Cheval Grand", "I'm fine. Just forget about it.\n...Bye."}

        # Batch 2 (>45ms later): hidden backlog prefab widgets update with Turn 1's lines.
        emit("log_name", 1, "Satono Crown")
        emit("log_body", 1, "...I bombed it.")
        assert relocate_done.wait(3)
        _wait_for(lambda: not session._slots[0].pending_relocate_items)

        # Drain any published updates; no update may expose unlocated backlog items alongside located survivors.
        while (sub := session.poll()) is not None:
            assert set(_sources(sub)) <= {"Cheval Grand", "I'm fine. Just forget about it.\n...Bye."}
            assert all(it.box is not None for it in (sub, *sub.extra))
        assert {it.source for it in session._slots[0].active_items} == {
            "Cheval Grand",
            "I'm fine. Just forget about it.\n...Bye.",
        }
    finally:
        session.close()


def test_multiline_typewriter_missing_short_trailing_line_schedules_relocate_to_cover_full_box(
    monkeypatch, tmp_path,
):
    from concurrent.futures import Future

    models = Mock(last_token_count=1)
    models.translate.side_effect = lambda texts: [f"Vi: {t}" for t in texts]
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models)
    emit = _widget_sender(send)
    source = "I'm fine. Just forget about it.\n...Bye."
    line1_only_box = (690, 911, 1202, 975)
    full_two_line_box = (690, 911, 1202, 1012)
    calls = [0]

    def locate_targets(targets):
        calls[0] += 1
        if calls[0] == 1:
            # 23 of 26 alnum chars (88.5% >= 0.72): line 1 typed, short line 2 "...Bye." not yet drawn.
            return live_text_hook._LocateOutcome(
                (1920, 1080), (line1_only_box,), ("I'm fine. Just forget about it.",), True, True,
            )
        return live_text_hook._LocateOutcome(
            (1920, 1080), (full_two_line_box,), ("I'm fine. Just forget about it. ...Bye.",), True, True,
        )

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.02)
    try:
        emit("w_main", 1, source)
        initial = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert initial.box == line1_only_box
        refined = _wait_for(session.poll)
        assert refined.box == full_two_line_box
        assert models.translate.call_count == 1
    finally:
        session.close()


def test_reused_widget_hidden_without_clear_reaccepts_same_text_when_inactive(monkeypatch, tmp_path):
    models = Mock(last_token_count=100)
    models.translate_contextual.side_effect = lambda text, **_: f"Vi: {text}"
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models, contextual=True)
    emit_main = _widget_sender(send, "main")
    emit_other = _widget_sender(send, "other")
    story_line = "History is but a collection of countless memories."
    enhance_line = "I got all the equipment ready! I can start training at any time."
    try:
        # 1st visit Story -> 1st visit Enhance (game hides Story via SetActive(false), no op="clear").
        emit_main("w_story", 1, story_line)
        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert first.source == story_line

        emit_main("w_enhance", 1, enhance_line)
        second = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert second.source == enhance_line
        assert models.translate_contextual.call_count == 2

        # 2nd visit Story: same widget ID, same text, newer seq -> must NOT be dropped as ignored_widget!
        emit_main("w_story", 2, story_line)
        revisit_story = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert revisit_story.source == story_line
        assert revisit_story.translation == f"Vi: {story_line}"
        assert session.streams()[0].preview == story_line

        # 2nd visit Enhance: same widget ID, same text -> must also re-display!
        emit_main("w_enhance", 2, enhance_line)
        revisit_enhance = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert revisit_enhance.source == enhance_line
        assert session.streams()[0].preview == enhance_line

        # Identical redraw of the CURRENTLY active widget is still suppressed.
        ignored_before = session.hook_diagnostics()["counts"].get("ignored_widget", 0)
        emit_main("w_enhance", 3, enhance_line)
        _wait_for(lambda: session.hook_diagnostics()["counts"].get("ignored_widget", 0) == ignored_before + 1)
        assert session.poll() is None

        # Switching away to another stream and back clears stale widget text memory on stream switch.
        emit_other("o1", 1, "Other stream line.")
        _wait_for(lambda: len(session.streams()) == 2)
        session.select_stream("other")
        assert _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub).source == "Other stream line."
        session.select_stream("main")
        assert _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub).source == enhance_line
        emit_main("w_story", 3, story_line)
        after_switch = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert after_switch.source == story_line
    finally:
        session.close()


def test_multi_widget_token_count_does_not_sum_and_cache_hit_preserves_token_count(monkeypatch, tmp_path):
    from concurrent.futures import Future

    class MetricsModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 0
            self.last_tokens_per_second = 0.0
            self.last_latency_ms = 0.0
            self.calls = []

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self.calls.append(text)
            self.last_token_count = 850
            self.last_tokens_per_second = 48.0
            self.last_latency_ms = 600.0
            return f"Vi: {text}"

        def close(self):
            pass

    models = MetricsModels()
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models, contextual=True)
    emit = _widget_sender(send)
    boxes_map = {
        "Choice 1": (100, 200, 400, 250),
        "Choice 2": (100, 300, 400, 350),
        "Choice 3": (100, 400, 400, 450),
    }

    def submit_locate():
        targets = session._active_locate_targets
        future = Future()
        boxes = tuple(boxes_map.get(t) for t in targets)
        recs = tuple(t if b else "" for t, b in zip(targets, boxes))
        future.set_result(live_text_hook._LocateOutcome((1000, 900), boxes, recs, True, True))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    try:
        emit("w1", 1, "Choice 1")
        emit("w2", 1, "Choice 2")
        emit("w3", 1, "Choice 3")
        published = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert set(_sources(published)) == {"Choice 1", "Choice 2", "Choice 3"}
        # Token count must reflect context occupancy (~850), NOT 3 * 850 = 2550 (100% red bar)!
        assert session.token_count == 850
        # Batch latency must reflect total model execution time across the 3 visible calls (1800ms), not 600ms.
        assert session.latency_ms == pytest.approx(1800.0)

        # Cache-hit turn must preserve existing token_count (must NOT reset to 0%).
        boxes_map.pop("Choice 2")
        boxes_map.pop("Choice 3")
        emit("w4", 1, "Choice 1")
        cached = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and not sub.is_partial and sub)
        assert _sources(cached) == ["Choice 1"]
        assert len(models.calls) == 3
        assert session.token_count == 850

        # Explicit clear_context resets token_count to 0.
        session.clear_context()
        assert session.token_count == 0
    finally:
        session.close()


@pytest.mark.parametrize("contextual", [True, False])
def test_hidden_offscreen_widgets_skip_model_and_separate_hidden_batch_never_flashes_blank(
    monkeypatch, tmp_path, contextual,
):
    from concurrent.futures import Future

    called_texts = []
    models = Mock(last_token_count=700, last_tokens_per_second=45.0, last_latency_ms=500.0)
    models.supports_streaming = contextual
    models.supports_contextual_batch = contextual

    def fake_contextual(text, *, role, rules, speaker, history, on_partial=None):
        called_texts.append(text)
        if on_partial:
            on_partial(f"Vi: {text}")
        return f"Vi: {text}"

    def fake_translate(texts):
        called_texts.extend(texts)
        return [f"Vi: {t}" for t in texts]

    models.translate_contextual.side_effect = fake_contextual
    models.translate_contextual_batch.side_effect = AssertionError("must not batch hidden siblings")
    models.translate.side_effect = fake_translate

    session, send = _frida_game_session(
        monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models, contextual=contextual,
    )
    emit = _widget_sender(send)
    dialogue_box = (160, 760, 900, 860)
    visible_screen = {"Visible dialogue line.": dialogue_box}
    observed_blank = []
    orig_refresh = session._refresh_widget_layout

    def spy_refresh():
        orig_refresh()
        if session._result is None:
            observed_blank.append(True)

    def locate_targets(targets):
        boxes = tuple(visible_screen.get(t) for t in targets)
        recs = tuple(t if b else "" for t, b in zip(targets, boxes))
        return live_text_hook._LocateOutcome((1920, 1080), boxes, recs, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(session, "_refresh_widget_layout", spy_refresh)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.02)
    try:
        # Burst 1: 4 hidden backlog widgets arrive ahead of the 1 visible dialogue widget.
        emit("log1", 1, "Hidden backlog 1.")
        emit("log2", 1, "Hidden backlog 2.")
        emit("log3", 1, "Hidden backlog 3.")
        emit("log4", 1, "Hidden backlog 4.")
        emit("main", 1, "Visible dialogue line.")

        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and not sub.is_partial and sub)
        assert _sources(first) == ["Visible dialogue line."]
        assert first.box == dialogue_box
        assert called_texts == ["Visible dialogue line."]
        assert session.token_count == 700

        # Wait for relocate to flush Burst 1's hidden siblings.
        _wait_for(lambda: not session._slots[0].pending_relocate_items)
        observed_blank.clear()

        # Burst 2: separate hidden backlog widgets arrive while Visible dialogue line. stays on screen.
        emit("log5", 1, "Late hidden backlog 5.")
        emit("log6", 1, "Late hidden backlog 6.")
        _wait_for(lambda: not session._slots[0].pending_items and not session._slots[0].dirty)
        _wait_for(lambda: not session._slots[0].pending_relocate_items)

        # Hidden widgets must NOT invoke the model AND must NOT flash the visible overlay blank.
        assert called_texts == ["Visible dialogue line."]
        assert not observed_blank
        assert [it.source for it in session._slots[0].active_items] == ["Visible dialogue line."]
        assert session._slots[0].active_items[0].box == dialogue_box
    finally:
        session.close()


def test_active_dialogue_update_cancels_inflight_model_even_when_sibling_stays_current(monkeypatch, tmp_path):
    from concurrent.futures import Future

    started = Event()
    cancelled = Event()

    class CancellableModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 400
            self.last_tokens_per_second = 50.0
            self.last_latency_ms = 300.0
            self._req_id = 0
            self._cancelled_ids = set()
            self.calls = []

        @property
        def current_request_id(self):
            return self._req_id

        def cancel(self, request_id=None):
            self._cancelled_ids.add(request_id)
            cancelled.set()

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self._req_id += 1
            my_id = self._req_id
            self.calls.append(text)
            if text == "Old dialogue line.":
                started.set()
                assert cancelled.wait(3), "in-flight dialogue was not cancelled when widget updated"
                raise live_text_hook.LiveRequestCancelled("cancelled by update")
            return f"Vi: {text}"

        def close(self):
            pass

    models = CancellableModels()
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Umamusume.exe", models, contextual=True)
    emit = _widget_sender(send)
    name_box = (120, 680, 360, 720)
    dialogue_box = (160, 760, 900, 860)
    visible_screen = {
        "Old dialogue line.": dialogue_box,
        "Speaker A": name_box,
    }

    def submit_locate():
        targets = session._active_locate_targets
        future = Future()
        boxes = tuple(visible_screen.get(t) for t in targets)
        recs = tuple(t if b else "" for t, b in zip(targets, boxes))
        future.set_result(live_text_hook._LocateOutcome((1000, 900), boxes, recs, True, True))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    try:
        # Burst with 2 current widgets: main dialogue + sibling nameplate (sibling never gets op="clear").
        emit("main", 1, "Old dialogue line.")
        emit("name", 1, "Speaker A")
        assert started.wait(3)

        # User advances dialogue: w_main updates while w_name remains current.
        visible_screen.pop("Old dialogue line.", None)
        visible_screen["Brand new dialogue line."] = dialogue_box
        emit("main", 2, "Brand new dialogue line.")

        assert cancelled.wait(3)
        published = _wait_for(
            lambda: (sub := session.poll()) and not sub.layout_only and "Brand new dialogue line." in _sources(sub) and sub
        )
        assert "Old dialogue line." not in _sources(published)
        assert all(src != "Old dialogue line." for _, src, _ in session._history)
    finally:
        cancelled.set()
        session.close()


def test_deferred_hidden_choice_fading_in_at_relocate_translates_and_promotes_contextual(monkeypatch, tmp_path):
    from concurrent.futures import Future

    called = []
    models = Mock(last_token_count=300, last_tokens_per_second=50.0, last_latency_ms=200.0)
    models.supports_streaming = True
    models.supports_contextual_batch = False

    def fake_contextual(text, *, role, rules, speaker, history, on_partial=None):
        called.append(text)
        return f"Vi: {text}"

    models.translate_contextual.side_effect = fake_contextual
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)
    box1 = (240, 300, 640, 340)
    box2 = (240, 370, 640, 410)
    box3 = (240, 440, 640, 480)
    pass_count = [0]

    def locate_targets(targets):
        pass_count[0] += 1
        if pass_count[0] == 1:
            visible = {"Choice A": box1}
        else:
            visible = {"Choice A": box1, "Choice B": box2, "Choice C": box3}
        boxes = tuple(visible.get(text) for text in targets)
        recognized = tuple(text if box else "" for text, box in zip(targets, boxes))
        return live_text_hook._LocateOutcome((1000, 900), boxes, recognized, True, True)

    def submit_locate():
        future = Future()
        future.set_result(locate_targets(session._active_locate_targets))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    monkeypatch.setattr(session, "_locate_subtitles", locate_targets)
    monkeypatch.setattr(live_text_hook, "_TYPEWRITER_RELOCATE_DELAY_SECONDS", 0.02)
    try:
        emit("c1", 1, "Choice A")
        emit("c2", 1, "Choice B")
        emit("c3", 1, "Choice C")
        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and not sub.is_partial and sub)
        assert _sources(first) == ["Choice A"]
        assert first.translation == "Vi: Choice A"
        assert first.box == box1
        # Only visible Choice A was translated in Pass 1!
        assert called == ["Choice A"]

        # At 260ms relocate, Choice B and Choice C fade in -> they must be translated and promoted!
        promoted = _wait_for(
            lambda: (sub := session.poll()) and not sub.layout_only and not sub.is_partial and len(_sources(sub)) == 3 and sub
        )
        assert _sources(promoted) == ["Choice A", "Choice B", "Choice C"]
        assert [it.translation for it in (promoted, *promoted.extra)] == [
            "Vi: Choice A",
            "Vi: Choice B",
            "Vi: Choice C",
        ]
        assert [it.box for it in (promoted, *promoted.extra)] == [box1, box2, box3]
    finally:
        session.close()


def test_hook_widgets_unit_active_keys_and_reset_stream_preserve_tombstones():
    from core.live.live_hook_widgets import HookWidgets

    widgets = HookWidgets()
    meta1 = {"object_id": "w1", "generation": 1, "seq": 1, "op": "update"}
    meta2 = {"object_id": "w1", "generation": 1, "seq": 2, "op": "update"}
    meta3 = {"object_id": "w1", "generation": 1, "seq": 3, "op": "update"}
    meta_clear = {"object_id": "w2", "generation": 1, "seq": 2, "op": "clear"}
    meta_after_clear = {"object_id": "w2", "generation": 1, "seq": 3, "op": "update"}

    v1 = widgets.accept("main", {"text": "Hello"}, meta1)
    assert v1 is not None
    # Backward-compatible default (active_keys=None): identical redraw is suppressed.
    assert widgets.accept("main", {"text": "Hello"}, meta2) is None
    # With active_keys containing key: identical redraw is still suppressed.
    assert widgets.accept("main", {"text": "Hello"}, meta3, active_keys={("main", "w1")}) is None
    # With active_keys NOT containing key (widget hidden/inactive): same text is accepted with newer seq!
    v4 = widgets.accept(
        "main", {"text": "Hello"}, {"object_id": "w1", "generation": 1, "seq": 4, "op": "update"},
        active_keys=set(),
    )
    assert v4 is not None and v4.seq == 4

    # Clear tombstone on w2 + sibling stream w9 must survive reset_stream("main").
    assert widgets.accept("main", {"text": "Bye"}, {"object_id": "w2", "generation": 1, "seq": 1, "op": "update"})
    assert widgets.accept("main", {}, meta_clear) is not None
    assert widgets.accept("other", {"text": "Keep"}, {"object_id": "w9", "generation": 1, "seq": 1, "op": "update"})
    widgets.reset_stream("main")
    # Tombstone on w2 in generation 1 still rejects late redraws in generation 1.
    assert widgets.accept("main", {"text": "Bye"}, meta_after_clear) is None
    # Sibling stream "other" is unaffected by reset_stream("main").
    assert widgets.accept(
        "other", {"text": "Keep"}, {"object_id": "w9", "generation": 1, "seq": 2, "op": "update"},
    ) is None
    # Main stream w1 accepts identical text even with active_keys=None after reset_stream("main").
    v5 = widgets.accept("main", {"text": "Hello"}, {"object_id": "w1", "generation": 1, "seq": 5, "op": "update"})
    assert v5 is not None and v5.seq == 5


def test_cancelled_new_group_batch_preserves_display_widgets_and_replaces_old_box_on_retry(monkeypatch, tmp_path):
    from concurrent.futures import Future

    started = Event()
    cancelled = Event()
    old_box = (10, 10, 200, 50)
    new_box = (40, 400, 740, 520)
    ocr_enabled = [True]

    class CancelOnFirstNewModels:
        supports_streaming = True

        def __init__(self):
            self.last_token_count = 200
            self.last_tokens_per_second = 40.0
            self.last_latency_ms = 100.0
            self._req = 0

        @property
        def current_request_id(self):
            return self._req

        def cancel(self, request_id=None):
            cancelled.set()

        def translate_contextual(self, text, *, role, rules, speaker, history, on_partial=None):
            self._req += 1
            if text == "New draft":
                started.set()
                assert cancelled.wait(3)
                raise live_text_hook.LiveRequestCancelled("aborted draft")
            return f"Vi: {text}"

        def close(self):
            pass

    models = CancelOnFirstNewModels()
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)

    def submit_locate():
        targets = session._active_locate_targets
        future = Future()
        if not ocr_enabled[0]:
            future.set_result(live_text_hook._LocateOutcome(None, (None,) * len(targets), ("",) * len(targets), False, False))
            return future
        visible = {"Old screen": old_box, "New draft": new_box, "New final": new_box}
        boxes = tuple(visible.get(t) for t in targets)
        recs = tuple(t if b else "" for t, b in zip(targets, boxes))
        future.set_result(live_text_hook._LocateOutcome((800, 600), boxes, recs, True, True))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    try:
        emit("w_old", 1, "Old screen")
        first = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert first.source == "Old screen" and first.box == old_box

        # New widget group starts, then gets cancelled before commit.
        emit("w_new", 1, "New draft")
        assert started.wait(3)
        # Now OCR fails on retry; display_widgets must NOT have been prematurely overwritten to {w_new}
        # so w_old is still cleanly superseded instead of sticking around!
        ocr_enabled[0] = False
        emit("w_new", 2, "New final")
        assert cancelled.wait(3)
        final = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and sub)
        assert _sources(final) == ["New final"]
        assert [it.source for it in session._slots[0].active_items] == ["New final"]
    finally:
        cancelled.set()
        session.close()


def test_visible_choice_batch_still_uses_contextual_batch_without_hidden_siblings(monkeypatch, tmp_path):
    from concurrent.futures import Future

    batch_calls = []

    class BatchChoiceModels:
        supports_streaming = True
        supports_contextual_batch = True

        def __init__(self):
            self.last_token_count = 420
            self.last_tokens_per_second = 52.0
            self.last_latency_ms = 310.0

        def translate_contextual_batch(self, texts, *, role, rules, speaker, history, on_partial=None):
            batch_calls.append(list(texts))
            return [f"Vi: {t}" for t in texts]

        def translate_contextual(self, *args, **kwargs):
            raise AssertionError("visible choice pair should use translate_contextual_batch")

        def close(self):
            pass

    models = BatchChoiceModels()
    session, send = _frida_game_session(monkeypatch, tmp_path, tmp_path / "Novel.exe", models, contextual=True)
    emit = _widget_sender(send)
    boxes_map = {
        "Go left": (200, 300, 500, 340),
        "Go right": (200, 380, 500, 420),
    }

    def submit_locate():
        targets = session._active_locate_targets
        future = Future()
        boxes = tuple(boxes_map.get(t) for t in targets)
        recs = tuple(t if b else "" for t, b in zip(targets, boxes))
        future.set_result(live_text_hook._LocateOutcome((1000, 900), boxes, recs, True, True))
        return future

    monkeypatch.setattr(session, "_should_locate", lambda: True)
    monkeypatch.setattr(session, "_submit_locate", submit_locate)
    try:
        emit("hidden", 1, "Offscreen label")
        emit("c1", 1, "Go left")
        emit("c2", 1, "Go right")
        published = _wait_for(lambda: (sub := session.poll()) and not sub.layout_only and not sub.is_partial and sub)
        assert _sources(published) == ["Go left", "Go right"]
        assert batch_calls == [["Go left", "Go right"]]
        assert session.token_count == 420
        assert session.latency_ms == pytest.approx(310.0)
    finally:
        session.close()
