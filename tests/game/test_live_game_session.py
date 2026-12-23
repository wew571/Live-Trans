import time
from contextlib import nullcontext
from threading import Event

import numpy as np
import pytest

from core.game.live_game_dictionary import GameDictionary, GameTerm
from core.translation.live_models import LiveWorkerDisconnected
from core.live.live_translation import LiveTranslationSession, WindowCrop


REGION = (50, 60, 80, 40)
SEPARATE_CROPS = (
    (WindowCrop(0, 0, .5, 1), "speaker", "Names"),
    (WindowCrop(.5, 0, 1, 1), "dialogue", "Dialogue"),
)


class Scene:
    def __init__(self):
        self.values = (20, 21)
        self.detections = {
            20: [((2, 2, 25, 11), "アリス")],
            40: [((2, 2, 25, 11), "ボブ")],
            21: [((2, 18, 33, 29), "First line")],
            41: [((2, 18, 33, 29), "Next line")],
            61: [((2, 18, 33, 29), "Final line")],
        }
        self.ocr_calls = []
        self.calls = []
        self.block_name = None
        self.ocr_error = None
        self.started = Event()
        self.release = Event()

    def grab(self, region):
        frame = np.empty((region[3], region[2], 3), dtype=np.uint8)
        name, dialogue = self.values
        frame[:, :40] = name
        frame[:, 40:] = dialogue
        return frame

    def ocr(self, frame):
        if self.ocr_error is not None:
            raise self.ocr_error
        scene = int(frame[0, 0, 0])
        self.ocr_calls.append(scene)
        return self.detections[scene].copy()

    def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
        self.calls.append((role, text, speaker, history, glossary))
        if role == "speaker":
            if text == self.block_name:
                self.started.set()
                assert self.release.wait(3)
            return {"アリス": "Alice", "ボブ": "Bob"}.get(text, f"Name {text}")
        return f"{speaker or '?'} · {text}"

    def close(self):
        pass


def new_session(scene, dictionary, *, crops=SEPARATE_CROPS, history=0, **kwargs):
    return LiveTranslationSession(
        kwargs.pop("model_factory", lambda: scene),
        capture_factory=lambda: nullcontext(scene), group_dialogue=True,
        frame_crops=crops, history_turns=history, game_dictionary=dictionary,
        **kwargs,
    )


def wait_result(session, source=None, request=None, *, error=None):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        update = session.poll()
        if update is not None:
            if error is None:
                assert update.error is None, update.error
            else:
                assert error in update.error
            if (request is None or update.request_id == request) and (
                source is None or any(line.source == source for line in update.lines)
            ):
                return update
        time.sleep(.005)
    pytest.fail(f"Expected subtitle for {source!r} and request {request}")


@pytest.mark.parametrize("history", [0, 2])
def test_automatic_names_and_glossary_without_speaker_crop(history):
    scene = Scene()
    scene.detections = {
        20: [((2, 2, 25, 11), "アリス"), ((2, 13, 60, 22), "アリス、待って！")],
        40: [((2, 13, 60, 22), "アリス、行こう！")],
    }
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("アリス", "Alice"),))
    session = new_session(scene, dictionary, crops=(), history=history)
    try:
        update = wait_result(session, request=session.request_once(REGION))
        assert [(line.source, line.translation, line.role) for line in update.lines] == [
            ("アリス", "Alice", "speaker"), ("アリス、待って！", "Alice · アリス、待って！", "dialogue"),
        ]
        assert scene.calls == [
            ("dialogue", "アリス、待って！", "Alice", (), (("アリス", "Alice"),)),
        ]
        scene.values = (40, 0)
        wait_result(session, "アリス、行こう！", session.request_once(REGION))
        role, source, speaker, turns, glossary = scene.calls[-1]
        assert (role, source, speaker, glossary) == ("dialogue", "アリス、行こう！", "", (("アリス", "Alice"),))
        expected_history = (("Alice", "アリス、待って！", "Alice · アリス、待って！"),) if history else ()
        assert turns == expected_history
    finally:
        session.close()


def test_automatic_names_keep_same_row_fragments_together():
    scene = Scene()
    scene.detections[20] = [((2, 2, 25, 11), "アリス"), ((27, 2, 65, 11), "待って！")]
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("アリス", "Alice"),))
    session = new_session(scene, dictionary, crops=())
    try:
        update = wait_result(session, request=session.request_once(REGION))
        assert [line.source for line in update.lines] == ["アリス\u3000待って！"]
        assert scene.calls == [
            ("dialogue", "アリス\u3000待って！", "", (), (("アリス", "Alice"),)),
        ]
    finally:
        session.close()


def test_single_inline_dictionary_name_supplies_speaker_without_entering_history():
    scene = Scene()
    scene.detections[20] = [
        ((2, 2, 25, 11), "アリス"),
        ((2, 13, 60, 22), "待ってください！"),
    ]
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("アリス", "Alice"),))
    session = new_session(scene, dictionary, crops=(), history=2)
    try:
        update = wait_result(session, request=session.request_once(REGION))
        assert scene.calls == [("dialogue", "待ってください！", "Alice", (), ())]
        assert update.lines[0].role == "speaker"
        assert update.lines[1].translation == "Alice · 待ってください！"
    finally:
        session.close()


def test_multiple_inline_nameplates_do_not_guess_one_speaker():
    scene = Scene()
    scene.detections[20] = [
        ((2, 2, 25, 11), "アリス"),
        ((2, 13, 25, 22), "ボブ"),
        ((2, 24, 60, 33), "待ってください！"),
    ]
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("アリス", "Alice"), GameTerm("ボブ", "Bob")))
    session = new_session(scene, dictionary, crops=(), history=2)
    try:
        wait_result(session, request=session.request_once(REGION))
        assert scene.calls[-1][2] == ""
    finally:
        session.close()


def test_automatic_names_refresh_the_current_frame_after_a_dictionary_edit():
    scene = Scene()
    scene.detections[20] = [((2, 2, 25, 11), "アリヌ"), ((2, 24, 65, 32), "アリヌ、待って！")]
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("アリス", "Alice", variants=("アリヌ",)),))
    session = new_session(scene, dictionary, crops=())
    try:
        request = session.request_once(REGION)
        assert wait_result(session, request=request).lines[0].translation == "Alice"
        dictionary.replace_speaker_list("アリス = Arisu")
        assert session.refresh_game_dictionary() == request
        assert wait_result(session, request=request).lines[0].translation == "Arisu"
        assert [call[-1] for call in scene.calls] == [(("アリヌ", "Alice"),), (("アリヌ", "Arisu"),)]
    finally:
        session.close()


@pytest.mark.parametrize("once", [False, True])
def test_returning_speaker_reuses_name_for_new_dialogue(once):
    scene = Scene()
    session = new_session(scene, GameDictionary())
    try:
        if not once:
            session.start(REGION)
        for values, source in (
            ((20, 21), "First line"), ((40, 41), "Next line"), ((20, 61), "Final line"),
        ):
            scene.values = values
            request = session.request_once(REGION) if once else None
            update = wait_result(session, source, request)

        assert [(line.role, line.translation) for line in update.lines] == [
            ("speaker", "Alice"), ("dialogue", "Alice · Final line"),
        ]
        assert [text for role, text, *_ in scene.calls if role == "speaker"] == ["アリス", "ボブ"]
    finally:
        session.close()


def test_combined_region_ocr_is_single_pass_and_ambiguous_lines_keep_original_text():
    scene = Scene()
    scene.detections = {
        20: [((2, 2, 25, 11), "アリス"), ((2, 18, 60, 30), "First line")],
        40: [((2, 18, 60, 30), "Narration")],
        60: [((2, 2, 70, 11), "アリス… Words joined by OCR")],
    }
    crops = ((WindowCrop(0, 0, 1, 1, speaker_box=WindowCrop(0, 0, .5, .35)), "dialogue", ""),)
    session = new_session(scene, GameDictionary(), crops=crops)
    try:
        for values, source, target, has_name in (
            ((20, 0), "First line", "Alice · First line", True),
            ((40, 0), "Narration", "? · Narration", False),
            ((60, 0), "アリス… Words joined by OCR", "? · アリス… Words joined by OCR", False),
        ):
            scene.values = values
            update = wait_result(session, source, session.request_once(REGION))
            assert update.lines[-1].translation == target
            assert any(line.role == "speaker" for line in update.lines) is has_name
        assert scene.ocr_calls == [20, 40, 60]
        assert [text for role, text, *_ in scene.calls if role == "speaker"] == ["アリス"]
    finally:
        session.close()


def test_speaker_box_still_groups_multiline_narration_and_tolerates_minor_edge_expansion():
    from core.live.live_translation import _split_speaker_box

    region = (50, 60, 100, 60)
    speaker_crop = WindowCrop(0, 0, .5, .35)
    speaker_box_px = speaker_crop.box(100, 60)
    assert speaker_box_px == (0, 0, 50, 21)

    expanded_speaker = ((0, 1, 45, 22), "アリス")
    ambiguous_line = ((2, 2, 70, 11), "アリス… Words joined by OCR")
    assert _split_speaker_box([expanded_speaker, ((10, 26, 80, 38), "Line one")], speaker_box_px) == (
        [expanded_speaker],
        [((10, 26, 80, 38), "Line one")],
    )
    assert _split_speaker_box([ambiguous_line], speaker_box_px) is None

    scene = Scene()
    scene.detections = {
        20: [((10, 26, 80, 38), "Line one"), ((10, 40, 80, 52), "Line two")],
        40: [expanded_speaker, ((10, 26, 80, 38), "Hello"), ((10, 40, 80, 52), "World")],
        60: [ambiguous_line],
        80: [ambiguous_line, ((10, 26, 80, 38), "First"), ((10, 40, 80, 52), "Second")],
    }
    crops = ((WindowCrop(0, 0, 1, 1, speaker_box=speaker_crop), "dialogue", ""),)
    session = new_session(scene, GameDictionary(), crops=crops)
    try:
        scene.values = (20, 0)
        narration = wait_result(session, request=session.request_once(region))
        assert [(line.role, line.source, line.translation) for line in narration.lines] == [
            ("dialogue", "Line one\nLine two", "? · Line one\nLine two"),
        ]

        scene.values = (40, 0)
        with_expanded = wait_result(session, request=session.request_once(region))
        assert [(line.role, line.source, line.translation) for line in with_expanded.lines] == [
            ("speaker", "アリス", "Alice"),
            ("dialogue", "Hello\nWorld", "Alice · Hello\nWorld"),
        ]

        scene.values = (60, 0)
        ambiguous = wait_result(session, request=session.request_once(region))
        assert [(line.role, line.source, line.translation) for line in ambiguous.lines] == [
            ("dialogue", "アリス… Words joined by OCR", "? · アリス… Words joined by OCR"),
        ]

        scene.values = (80, 0)
        fallback = wait_result(session, request=session.request_once(region))
        assert [(line.role, line.source, line.translation) for line in fallback.lines] == [
            ("dialogue", "アリス… Words joined by OCR", "? · アリス… Words joined by OCR"),
            ("dialogue", "First\nSecond", "? · First\nSecond"),
        ]
    finally:
        session.close()


def test_dictionary_edit_replays_last_one_shot_and_refreshes_dialogue_context():
    scene = Scene()
    names = GameDictionary()
    session = new_session(scene, names)
    try:
        request = session.request_once(REGION)
        wait_result(session, "First line", request)
        names.replace((GameTerm("アリス", "Arisu"), GameTerm("First", "Đầu tiên", "dialogue")))
        assert session.refresh_game_dictionary() == request
        update = wait_result(session, "First line", request)
        assert [line.translation for line in update.lines] == ["Arisu", "Arisu · First line"]
        assert scene.calls[-1] == ("dialogue", "First line", "Arisu", (), (("First", "Đầu tiên"),))
        assert [text for role, text, *_ in scene.calls if role == "speaker"] == ["アリス"]
    finally:
        session.close()


def test_late_speaker_response_cannot_override_stationary_live_correction():
    scene = Scene()
    names = GameDictionary()
    scene.block_name = "アリス"
    session = new_session(scene, names)
    try:
        session.start(REGION)
        assert scene.started.wait(3)
        names.confirm_speaker("アリス", "Arisu")
        session.refresh_game_dictionary()
        scene.release.set()
        update = wait_result(session, "First line")
        assert [line.translation for line in update.lines] == ["Arisu", "Arisu · First line"]
        assert scene.calls == [
            ("speaker", "アリス", "", (), ()),
            ("dialogue", "First line", "Arisu", (), ()),
        ]
    finally:
        scene.release.set()
        session.close()


def test_dictionary_refresh_reuses_unaffected_dialogue_and_other_speaker_labels():
    scene = Scene()
    scene.detections[20].append(((4, 22, 25, 31), "ボブ"))
    scene.detections[21] = [
        ((2, 2, 33, 8), "First line"), ((2, 27, 33, 34), "Unrelated sentence"),
    ]
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("First", "Đầu tiên", "dialogue"),))
    session = new_session(scene, dictionary, history=2)
    try:
        request = session.request_once(REGION)
        wait_result(session, request=request)
        dictionary.replace(())
        assert session.refresh_game_dictionary() == request
        update = wait_result(session, request=request)
        assert [line.translation for line in update.lines] == [
            "Alice", "Bob", "Alice Bob · First line", "Alice Bob · Unrelated sentence",
        ]
        assert [call[:2] for call in scene.calls] == [
            ("speaker", "アリス"), ("speaker", "ボブ"), ("dialogue", "First line"),
            ("dialogue", "Unrelated sentence"), ("dialogue", "First line"),
        ]
        assert scene.calls[-1][-1] == ()
    finally:
        session.close()


def test_single_character_dialogue_is_reused_on_visual_change():
    scene = Scene()
    scene.detections[21] = scene.detections[41] = [((2, 18, 33, 29), "啊")]
    session = new_session(scene, GameDictionary())
    try:
        wait_result(session, "啊", session.request_once(REGION))
        scene.values = (20, 41)
        update = wait_result(session, "啊", session.request_once(REGION))
        assert update.lines[-1].translation == "Alice · 啊"
        assert [call[1] for call in scene.calls] == ["アリス", "啊"]
    finally:
        session.close()


def test_context_history_bypasses_automatic_speaker_cache():
    scene = Scene()
    scene.detections.update({
        60: [((2, 2, 25, 11), "???")],
        80: [((2, 2, 25, 11), "？？？")],
        100: [((2, 2, 25, 11), "不明")],
        120: [((2, 2, 25, 11), "少女")],
    })
    names = GameDictionary()
    session = new_session(scene, names, history=2)
    try:
        # Concrete recurring names hit speaker cache even with history=2.
        for values in ((20, 21), (40, 41), (20, 61)):
            scene.values = values
            wait_result(session, request=session.request_once(REGION))
        assert [text for role, text, *_ in scene.calls if role == "speaker"] == [
            "アリス", "ボブ",
        ]

        # Ambiguous placeholders bypass cache when history > 0 so Qwen resolves from context.
        for speaker_scene in (60, 80, 100, 120):
            scene.values = (speaker_scene, 21)
            wait_result(session, request=session.request_once(REGION))
            scene.values = (20, 41)
            wait_result(session, request=session.request_once(REGION))
            scene.values = (speaker_scene, 61)
            wait_result(session, request=session.request_once(REGION))
        speaker_calls = [text for role, text, *_ in scene.calls if role == "speaker"]
        assert speaker_calls.count("アリス") == 1
        assert speaker_calls.count("???") == 2
        assert speaker_calls.count("？？？") == 2
        assert speaker_calls.count("不明") == 2
        assert speaker_calls.count("少女") == 2

        # Confirmed dictionary edits still override and clear cached entries immediately.
        names.confirm_speaker("ボブ", "Robert")
        session.refresh_game_dictionary()
        wait_result(session, "Final line")
        scene.values = (40, 41)
        update = wait_result(session, request=session.request_once(REGION))
        assert update.lines[0].translation == "Robert"
        assert update.lines[0].role == "speaker"
        assert scene.calls[-1][1:3] == ("Next line", "Robert")
    finally:
        session.close()

    # Concrete names also cache when game_dictionary=None, without exposing role="speaker" edit buttons.
    no_dict_scene = Scene()
    no_dict_session = new_session(no_dict_scene, None, history=2)
    try:
        for values in ((20, 21), (40, 41), (20, 61)):
            no_dict_scene.values = values
            update = wait_result(no_dict_session, request=no_dict_session.request_once(REGION))
            assert all(line.role == "dialogue" for line in update.lines)
        assert [text for role, text, *_ in no_dict_scene.calls if role == "speaker"] == [
            "アリス", "ボブ",
        ]
        assert no_dict_scene.calls[-1][2] == "Alice"
    finally:
        no_dict_session.close()


def test_ambiguous_speakers_predicate_excludes_all_placeholders():
    from core.live.live_translation import _AMBIGUOUS_SPEAKERS, _cacheable_speaker

    placeholders = ("???", "？？？", "?", "？", "不明", "誰か", "少女", "少年", "男", "女", "声")
    assert set(placeholders) <= set(_AMBIGUOUS_SPEAKERS)
    for token in (*placeholders, "", "????"):
        assert not _cacheable_speaker(token)
    for concrete in ("アリス", "ボブ", "凛", "curren"):
        assert _cacheable_speaker(concrete)


def test_speaker_cache_survives_pause_but_reset_clears_it_without_deleting_confirmed_names():
    scene = Scene()
    names = GameDictionary()
    names.confirm_speaker("ボブ", "Robert")
    session = new_session(scene, names)
    try:
        session.start(REGION)
        wait_result(session, "First line")
        session.stop(reset_context=False)
        scene.values = (40, 41)
        session.start(REGION, reset_context=False)
        wait_result(session, "Next line")
        scene.values = (20, 61)
        wait_result(session, "Final line")
        assert [text for role, text, *_ in scene.calls if role == "speaker"] == ["アリス"]

        session.stop()
        scene.values = (20, 21)
        session.start(REGION)
        wait_result(session, "First line")
        scene.values = (40, 41)
        update = wait_result(session, "Next line")
        assert update.lines[0].translation == "Robert"
        assert [text for role, text, *_ in scene.calls if role == "speaker"] == ["アリス", "アリス"]
    finally:
        session.close()


def test_speaker_cache_survives_worker_recreation_within_same_session():
    scene = Scene()
    recovered_worker = Scene()
    workers = iter((scene, recovered_worker))
    session = new_session(scene, GameDictionary(), model_factory=lambda: next(workers))
    try:
        session.start(REGION)
        wait_result(session, "First line")
        scene.values = (40, 41)
        wait_result(session, "Next line")

        scene.ocr_error = LiveWorkerDisconnected("worker exited")
        scene.values = (20, 61)
        update = wait_result(session, "Final line")
        assert update.lines[0].translation == "Alice"
        assert recovered_worker.calls == [("dialogue", "Final line", "Alice", (), ())]
    finally:
        session.close()


def test_one_shot_disconnect_reports_error_if_the_replacement_also_disconnects():
    scene = Scene()
    workers = []

    def build_worker():
        worker = Scene()
        worker.ocr_error = LiveWorkerDisconnected("worker exited")
        workers.append(worker)
        return worker

    session = new_session(scene, GameDictionary(), model_factory=build_worker)
    try:
        request = session.request_once(REGION)
        wait_result(session, request=request, error="worker exited")
        assert len(workers) == 2
    finally:
        session.close()


def test_speaker_cache_uses_new_crop_rules_and_discards_results_from_old_rules():
    scene = Scene()
    session = new_session(scene, GameDictionary())
    try:
        wait_result(session, request=session.request_once(REGION))
        updated = ((SEPARATE_CROPS[0][0], "speaker", "New names rule"), SEPARATE_CROPS[1])
        for crops in (updated, SEPARATE_CROPS):
            session.configure_live(
                frame_crop=None, frame_crops=crops, history_turns=0, post_translation_delay_ms=0,
            )
            wait_result(session, request=session.request_once(REGION))
        assert [text for role, text, *_ in scene.calls if role == "speaker"] == ["アリス"] * 3
    finally:
        session.close()


def test_speaker_cache_keeps_the_most_recently_used_128_names():
    scene = Scene()
    scene.detections.update({
        value: [((2, 2, 25, 11), f"Person {value}")] for value in range(80, 209)
    })
    session = new_session(scene, GameDictionary())
    try:
        for value in (*range(80, 208), 80, 208, 80, 81):
            scene.values = (value, 21)
            update = wait_result(session, request=session.request_once(REGION))
            assert update.lines[0].translation == f"Name Person {value}"
        names = [text for role, text, *_ in scene.calls if role == "speaker"]
        assert len(names) == 130
        assert names.count("Person 80") == 1
        assert names.count("Person 81") == 2
    finally:
        session.close()


def test_fuzzy_dictionary_resolves_ocr_typo_speaker_and_dialogue_glossary_end_to_end():
    scene = Scene()
    scene.detections = {
        20: [((2, 2, 25, 11), "デアリノングタクト")],
        21: [((2, 18, 33, 29), "デアリノングタクトさん、待って！")],
    }
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("デアリングタクト", "Daring Tact", "speaker"),))
    session = new_session(scene, dictionary)
    try:
        update = wait_result(session, request=session.request_once(REGION))
        assert [(line.role, line.source, line.translation) for line in update.lines] == [
            ("speaker", "デアリノングタクト", "Daring Tact"),
            ("dialogue", "デアリノングタクトさん、待って！", "Daring Tact · デアリノングタクトさん、待って！"),
        ]
        # Speaker resolved via fuzzy GameDictionary without calling Qwen; dialogue gets the typo in glossary.
        assert scene.calls == [
            (
                "dialogue",
                "デアリノングタクトさん、待って！",
                "Daring Tact",
                (),
                (("デアリノングタクト", "Daring Tact"),),
            ),
        ]
    finally:
        session.close()


def test_fuzzy_dictionary_resolves_ocr_typo_without_speaker_crop():
    scene = Scene()
    scene.detections = {
        20: [
            ((2, 2, 25, 11), "デアリノングタクト"),
            ((2, 13, 60, 22), "デアリノングタクト、待って！"),
        ],
    }
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("デアリングタクト", "Daring Tact", "speaker"),))
    session = new_session(scene, dictionary, crops=())
    try:
        update = wait_result(session, request=session.request_once(REGION))
        assert [(line.source, line.translation, line.role) for line in update.lines] == [
            ("デアリノングタクト", "Daring Tact", "speaker"),
            ("デアリノングタクト、待って！", "Daring Tact · デアリノングタクト、待って！", "dialogue"),
        ]
        assert scene.calls == [
            (
                "dialogue",
                "デアリノングタクト、待って！",
                "Daring Tact",
                (),
                (("デアリノングタクト", "Daring Tact"),),
            ),
        ]
    finally:
        session.close()


def test_wrapped_dialogue_starting_with_character_name_and_particle_groups_and_calls_qwen():
    scene = Scene()
    scene.detections = {
        20: [
            ((2, 2, 42, 11), "ブエナビスタは"),
            ((2, 13, 60, 22), "もう帰ったよ。"),
        ],
    }
    dictionary = GameDictionary()
    dictionary.replace((GameTerm("ブエナビスタ", "Buena Vista", "speaker"),))
    session = new_session(scene, dictionary, crops=())
    try:
        update = wait_result(session, request=session.request_once(REGION))
        assert [(line.source, line.translation, line.role) for line in update.lines] == [
            ("ブエナビスタは\nもう帰ったよ。", "? · ブエナビスタは\nもう帰ったよ。", "dialogue"),
        ]
        assert scene.calls == [
            (
                "dialogue",
                "ブエナビスタは\nもう帰ったよ。",
                "",
                (),
                (("ブエナビスタ", "Buena Vista"),),
            ),
        ]
    finally:
        session.close()


def test_dedicated_speaker_source_does_not_skip_qwen_when_dialogue_equals_confirmed_name():
    scene = Scene()
    scene.detections = {
        20: [((2, 2, 25, 11), "アリス")],
        21: [((2, 18, 33, 29), "ボブ")],
    }
    dictionary = GameDictionary()
    dictionary.replace((
        GameTerm("アリス", "Alice", "speaker"),
        GameTerm("ボブ", "Bob", "speaker"),
    ))
    session = new_session(scene, dictionary, crops=SEPARATE_CROPS)
    try:
        update = wait_result(session, request=session.request_once(REGION))
        assert [(line.role, line.source, line.translation) for line in update.lines] == [
            ("speaker", "アリス", "Alice"),
            ("dialogue", "ボブ", "Alice · ボブ"),
        ]
        assert scene.calls == [
            ("dialogue", "ボブ", "Alice", (), (("ボブ", "Bob"),)),
        ]
    finally:
        session.close()
