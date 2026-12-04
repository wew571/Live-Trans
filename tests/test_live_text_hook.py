import json
from pathlib import Path
from queue import Queue
import sys
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import pytest

from core import live_text_hook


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


def _game_session(monkeypatch, root, game, models, *, contextual=False):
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

    def send(stream, text, *, pid=7, hook="Generic"):
        messages.put({"pid": pid, "hook": hook, "stream": stream, "label": stream.title(), "text": text})

    return session, send


def test_generic_hook_lazily_translates_the_selected_stream_and_restores_it(monkeypatch, tmp_path):
    game = tmp_path / "Novel.exe"
    models = Mock(last_token_count=8)
    models.translate.side_effect = lambda texts: [f"Vi: {texts[0]}"]
    session, send = _game_session(monkeypatch, tmp_path, game, models)
    try:
        send("foreign", "Wrong process", pid=9)
        send("menu", "Start")
        send("dialogue", "  え？\r\n\tこんにちは。 ")
        _wait_for(lambda: len(session.streams()) == 2)
        assert {item.id: (item.label, item.preview) for item in session.streams()} == {
            "menu": ("Menu", "Start"), "dialogue": ("Dialogue", "え？\nこんにちは。"),
        }
        assert session.selected_stream is None
        models.translate.assert_not_called()
        session.select_stream("dialogue")
        assert _wait_for(session.poll).source == "え？\nこんにちは。"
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

    from core import live_text_hook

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
    from core.live_models import RecoverableLiveModelError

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
