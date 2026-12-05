from pathlib import Path

import pytest

from core.game.live_game_dictionary import (
    GameDictionary,
    GameTerm,
    desktop_game_id,
    game_dictionary_path,
    list_game_dictionaries,
    normalize_name,
    window_game_id,
)


def test_saving_speaker_list_preserves_ocr_variants_and_existing_dialogue(tmp_path):
    path = tmp_path / "game.json"
    dictionary = GameDictionary(path)
    dictionary.replace((
        GameTerm("カレンブーケドール", "Old", "both", ("カレンブーケド一ル",)),
        GameTerm("削除", "Removed name", "both"),
        GameTerm("台詞", "Existing dialogue", "dialogue"),
    ))

    assert dictionary.speaker_list_text() == "カレンブーケドール = Old\n削除 = Removed name"
    assert dictionary.replace_speaker_list("カレンブーケドール = Curren Bouquetd'or\n\nブーケ = Bouquet") == 2

    loaded = GameDictionary(path)
    assert loaded.speaker("カレンブーケド一ル") == "Curren Bouquetd'or"
    assert loaded.speaker("ブーケ") == "Bouquet"
    assert loaded.speaker("削除") is None
    assert loaded.dialogue("カレンブーケド一ル・削除・台詞") == (
        ("カレンブーケド一ル", "Old"), ("削除", "Removed name"), ("台詞", "Existing dialogue"),
    )


@pytest.mark.parametrize(("text", "line", "reason"), [
    ("New = New name\n\nmissing", 3, "separator"),
    (" = Empty source", 1, "empty"),
    ("New = ", 1, "empty"),
    ("Ａｎｎ = Ann\nann = Anna", 2, "duplicate"),
    ("Old = Update\nVariant = Conflicting alias", 2, "duplicate"),
])
def test_invalid_speaker_list_reports_row_without_saving(tmp_path, text, line, reason):
    from core.game.live_game_dictionary import SpeakerListError

    path = tmp_path / "game.json"
    dictionary = GameDictionary(path)
    dictionary.replace((GameTerm("Old", "Old name", variants=("Variant",)),))
    revision = dictionary.revision
    previous = path.read_bytes()

    with pytest.raises(SpeakerListError) as error:
        dictionary.replace_speaker_list(text)

    assert (error.value.line, error.value.reason) == (line, reason)
    assert dictionary.revision == revision
    assert path.read_bytes() == previous


def test_speaker_list_round_trips_names_with_equals():
    dictionary = GameDictionary()
    original = GameTerm("A=B", "Name = Title")
    dictionary.replace((original,))
    text = dictionary.speaker_list_text()

    assert dictionary.replace_speaker_list(text) == 1
    assert dictionary.entries == (original,)


def test_speaker_lookup_requires_full_name_or_confirmed_alias():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("ブエナビスタ", "Buena Vista", "both", ("ブエナビス夕",)),
        GameTerm("ブエナ", "Buena", "dialogue"),
        GameTerm("Ａｎｎ  Bell", "Ann Bell"),
    ])

    assert normalize_name("  ＡＮＮ\n Bell  ") == "ann bell"
    assert dictionary.speaker("  ｱＮＮ Bell  ") is None
    assert dictionary.speaker("  ＡＮＮ Bell  ") == "Ann Bell"
    assert dictionary.speaker("ﾌﾞｴﾅﾋﾞｽﾀ") == "Buena Vista"
    assert dictionary.speaker("ブエナビス夕") == "Buena Vista"
    assert dictionary.speaker("ブエナビスタさん") is None
    assert dictionary.speaker("ブエナ") is None


def test_dialogue_uses_longest_match_then_deduplicates_repetitions():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("ブエナ", "Buena", "dialogue"),
        GameTerm("ブエナビスタ", "Buena Vista", "both", ("ブエナビス夕",)),
        GameTerm("Mesa", "Mê-sa", "dialogue"),
        GameTerm("アトリ", "ATRI"),
    ])

    assert dictionary.dialogue("ブエナビスタとブエナビスタ。ブエナ……！ブエナビス夕とアトリ。") == (
        ("ブエナビスタ", "Buena Vista"),
        ("ブエナ", "Buena"),
        ("ブエナビス夕", "Buena Vista"),
    )
    assert dictionary.dialogue("Mesada and MESA.") == (("Mesa", "Mê-sa"),)
    assert dictionary.dialogue("アトリとMesada") == ()


def test_saved_labels_and_terms_round_trip_in_separate_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    first_id = desktop_game_id("First game")
    first_path = game_dictionary_path(first_id)
    first = GameDictionary(first_path, label="First game")
    term = GameTerm("アトリ", "ATRI", "both", ("ア卜リ",))
    first.replace([term])

    assert first_path.parent == tmp_path / "Live Trans" / "speaker-names"
    assert desktop_game_id("  FIRST Game  ") == first_id
    assert GameDictionary(first_path).entries == (term,)
    assert GameDictionary(game_dictionary_path(desktop_game_id("Second game"))).speaker("アトリ") is None
    assert list_game_dictionaries() == ((first_id, "First game"),)


def test_window_identity_uses_executable_path_across_processes(monkeypatch):
    from core import window_capture

    executables = {
        71: Path("D:/GAMES/one/game.exe"),
        81: Path("d:/games/one/GAME.EXE"),
        91: Path("d:/games/two/game.exe"),
    }
    monkeypatch.setattr(window_capture, "window_executable", executables.get)

    assert window_game_id(71) == window_game_id(81)
    assert window_game_id(91) != window_game_id(81)
    assert window_game_id(0) is None


def test_failed_replacement_preserves_disk_entries_and_revision(tmp_path, monkeypatch):
    path = tmp_path / "terms.json"
    dictionary = GameDictionary(path)
    dictionary.replace([GameTerm("アトリ", "ATRI")])
    revision = dictionary.revision

    def fail_replace(self, destination):
        raise PermissionError(destination)

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(PermissionError):
        dictionary.replace([GameTerm("アトリ", "Atri")])

    assert dictionary.revision == revision
    assert dictionary.speaker("アトリ") == "ATRI"
    assert GameDictionary(path).speaker("アトリ") == "ATRI"
    assert list(tmp_path.iterdir()) == [path]


def test_replacement_rejects_ambiguous_matches_without_changing_active_entries():
    dictionary = GameDictionary()
    dictionary.replace([GameTerm("アトリ", "ATRI")])

    with pytest.raises(ValueError):
        dictionary.replace([
            GameTerm("アトリ", "ATRI", "both"),
            GameTerm("別名", "Other", "speaker", ("ｱﾄﾘ",)),
        ])

    assert dictionary.speaker("アトリ") == "ATRI"
    assert dictionary.dialogue("アトリ") == ()


def test_confirming_an_alias_preserves_existing_dialogue_wording_and_other_aliases(tmp_path):
    dictionary = GameDictionary(tmp_path / "terms.json")
    dictionary.replace([GameTerm("アトリ", "Atri", "both", ("ア卜リ", "アトリィ"))])
    revision = dictionary.revision
    dictionary.confirm_speaker("ア卜リ", "ATRI")

    assert dictionary.revision > revision
    assert dictionary.speaker("アトリ") == "ATRI"
    assert dictionary.speaker("アトリィ") == "ATRI"
    assert dictionary.speaker("アトり") is None
    assert dictionary.dialogue("アトリ、ア卜リ") == (("アトリ", "Atri"), ("ア卜リ", "Atri"))
    assert GameDictionary(tmp_path / "terms.json").speaker("ア卜リ") == "ATRI"


def test_confirmation_adds_dialogue_only_when_explicitly_selected():
    dictionary = GameDictionary()
    dictionary.confirm_speaker("アトリ", "ATRI")
    assert dictionary.dialogue("アトリ") == ()

    dictionary.confirm_speaker("アトリ", "ATRI", include_dialogue=True)
    assert dictionary.entries == (GameTerm("アトリ", "ATRI", "both"),)
    assert dictionary.dialogue("アトリ") == (("アトリ", "ATRI"),)


def test_confirmation_preserves_independent_scope_for_an_overlapping_alias():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("アトリ", "ATRI", "speaker", ("ＡＴＲＩ",)),
        GameTerm("別名", "Other", "dialogue", ("ATRI",)),
    ])

    dictionary.confirm_speaker("アトリ", "Atri", include_dialogue=True)

    assert dictionary.speaker("ATRI") == "Atri"
    assert dictionary.dialogue("アトリ、ATRI") == (("アトリ", "Atri"), ("ATRI", "Other"))


def test_explicit_dialogue_correction_reunites_a_previously_split_term():
    dictionary = GameDictionary()
    dictionary.replace([GameTerm("アトリ", "Atri", "both", ("ア卜リ",))])
    dictionary.confirm_speaker("ア卜リ", "ATRI")

    dictionary.confirm_speaker("ア卜リ", "ATRI", include_dialogue=True)

    assert dictionary.entries == (GameTerm("アトリ", "ATRI", "both", ("ア卜リ",)),)


def test_replacement_rejects_variants_entered_as_one_string():
    dictionary = GameDictionary()

    with pytest.raises(ValueError):
        dictionary.replace([GameTerm("アトリ", "ATRI", variants="Atri")])

    assert dictionary.entries == ()
