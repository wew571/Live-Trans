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


def test_cjk_or_kana_term_predicate_and_distance_helpers():
    from core.game.live_game_dictionary import (
        _HONORIFIC_SUFFIXES,
        _char_bag_l1_le,
        _is_cjk_or_kana_term,
        _levenshtein,
    )

    assert "さん" in _HONORIFIC_SUFFIXES
    assert "様" in _HONORIFIC_SUFFIXES
    assert _is_cjk_or_kana_term("デアリングタクト")
    assert _is_cjk_or_kana_term("カレンブ一ケドール")
    assert _is_cjk_or_kana_term("佐々木")
    assert _is_cjk_or_kana_term("ﾌﾞｴﾅﾋﾞｽﾀ")
    assert _is_cjk_or_kana_term("デアリング タクト")
    assert not _is_cjk_or_kana_term("")
    assert not _is_cjk_or_kana_term("   ")
    assert not _is_cjk_or_kana_term("ann bell")
    assert not _is_cjk_or_kana_term("アnn bell")
    assert not _is_cjk_or_kana_term("デアリング!")
    assert not _is_cjk_or_kana_term("デアリング1")

    assert _levenshtein("デアリングタクト", "デアリングタクト", 1) == 0
    assert _levenshtein("デアリングタクト", "デアリングタクト", 0) == 0
    assert _levenshtein("デアリングタクト", "デアリノングタクト", 0) == 1
    assert _levenshtein("", "", 1) == 0
    assert _levenshtein("", "あ", 1) == 1
    assert _levenshtein("", "あい", 1) == 2
    assert _levenshtein("デアリノングタクト", "デアリングタクト", 1) == 1
    assert _levenshtein("デアリリングタクト", "デアリングタクト", 1) == 1
    assert _levenshtein("カレンブ一ケドール", "カレンブーケドール", 1) == 1
    assert _levenshtein("カレンブ一ケド一ル", "カレンブーケドール", 1) == 2
    assert _levenshtein("カレンブ一ケド一ル", "カレンブーケドール", 2) == 2
    assert _levenshtein("テアリングタク卜", "デアリングタクト", 2) == 2
    assert _levenshtein("あいうえお", "あいうえおかき", 1) == 2
    assert _levenshtein("あいうえお", "かきくけこ", 2) == 3
    assert _levenshtein("ab", "ba", 1) == 2
    assert _levenshtein("ab", "ba", 2) == 2

    assert _char_bag_l1_le("デアリングタクト", "デアリノングタクト", 2)
    assert _char_bag_l1_le("カレンブ一ケドール", "カレンブーケドール", 2)
    assert not _char_bag_l1_le("カレンブ一ケド一ル", "カレンブーケドール", 2)
    assert _char_bag_l1_le("カレンブ一ケド一ル", "カレンブーケドール", 4)
    assert not _char_bag_l1_le("あいうえお", "あいうえおかきく", 2)


def test_speaker_fuzzy_matches_cjk_kana_ocr_typos():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("デアリングタクト", "Daring Tact", "speaker"),
        GameTerm("カレンブーケドール", "Curren Bouquetd'or", "both"),
        GameTerm("スペシャル", "Special", "speaker"),
        GameTerm("アトリ", "ATRI", "speaker"),
    ])

    assert dictionary.speaker("デアリノングタクト") == "Daring Tact"
    assert dictionary.speaker("ﾃﾞｱﾘﾉﾝｸﾞﾀｸﾄ") == "Daring Tact"
    assert dictionary.speaker("デアリリングタクト") == "Daring Tact"
    assert dictionary.speaker("デアリグタクト") == "Daring Tact"
    assert dictionary.speaker("カレンブ一ケドール") == "Curren Bouquetd'or"
    assert dictionary.speaker("カレンブ一ケド一ル") == "Curren Bouquetd'or"
    assert dictionary.speaker("スペシヤル") == "Special"
    # Too short (< 5) or too many edits for short/medium name.
    assert dictionary.speaker("アトり") is None
    assert dictionary.speaker("スぺシヤル") is None


def test_speaker_fuzzy_rejects_ascii_honorifics_prefixes_and_ambiguous_ties():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("ブエナビスタ", "Buena Vista", "both"),
        GameTerm("デアリングタクト", "Daring Tact", "speaker"),
        GameTerm("Ａｎｎ  Bell", "Ann Bell", "speaker"),
        GameTerm("アグネスタキオン", "Agnes Tachyon", "speaker"),
        GameTerm("アグネスタキアン", "Agnes Tachian", "speaker"),
        GameTerm("カレンブーケドール", "Curren Bouquetd'or", "speaker", ("カレンブーケド一ル",)),
        GameTerm("佐藤 健太", "Kenta Sato", "speaker"),
    ])

    assert dictionary.speaker("  ｱＮＮ Bell  ") is None
    assert dictionary.speaker("ブエナビスタさん") is None
    assert dictionary.speaker("デアリングタクト様") is None
    assert dictionary.speaker("デアリングタクト殿") is None
    assert dictionary.speaker("デアリングタクト氏") is None
    assert dictionary.speaker("ブエナ") is None
    # 4-kanji name with internal space must not bypass the 5-char threshold.
    assert dictionary.speaker("佐藤 健太") == "Kenta Sato"
    assert dictionary.speaker("佐藤 健大") is None
    assert dictionary.speaker("佐藤 健大大") is None
    # Ambiguous 1-edit tie between two distinct targets must return None.
    assert dictionary.speaker("アグネスタキエン") is None
    # 1-edit tie across variants of the SAME target is unambiguous.
    assert dictionary.speaker("カレンブーケドオル") == "Curren Bouquetd'or"
    # Strictly closer distance wins over a farther target.
    assert dictionary.speaker("アグネスタキオソ") == "Agnes Tachyon"


def test_dialogue_fuzzy_matches_ocr_typos_and_preserves_boundaries():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("デアリングタクト", "Daring Tact", "speaker"),
        GameTerm("カレンブーケドール", "Curren Bouquetd'or", "dialogue"),
        GameTerm("ブエナビスタ", "Buena Vista", "both"),
        GameTerm("スペシャル", "Special", "both"),
        GameTerm("Annabelle", "Annabelle", "dialogue"),
    ])

    # Speaker-only entries require include_speaker_names=True.
    assert dictionary.dialogue("デアリノングタクトさん、待って！") == ()
    assert dictionary.dialogue("デアリノングタクトさん、待って！", include_speaker_names=True) == (
        ("デアリノングタクト", "Daring Tact"),
    )
    assert dictionary.dialogue("デアリノングタクト様とカレンブ一ケドール", include_speaker_names=True) == (
        ("デアリノングタクト", "Daring Tact"),
        ("カレンブ一ケドール", "Curren Bouquetd'or"),
    )
    # Deletion typo before honorific must not swallow the honorific or its prefix.
    assert dictionary.dialogue("デアリングタク様、ありがとう", include_speaker_names=True) == (
        ("デアリングタク", "Daring Tact"),
    )
    assert dictionary.dialogue("デアリングタクさん、ありがとう", include_speaker_names=True) == (
        ("デアリングタク", "Daring Tact"),
    )
    # Real substitution at the last character (not an honorific) keeps full length L.
    assert dictionary.dialogue("ブエナビス夕さんが来た") == (
        ("ブエナビス夕", "Buena Vista"),
    )
    # Candidates shorter than 6 chars and ASCII terms are not fuzzily matched in dialogue.
    assert dictionary.dialogue("スペシヤルが来た") == ()
    assert dictionary.dialogue("Annabe1le arrived") == ()


def test_dialogue_preserves_reading_order_when_fuzzy_precedes_exact():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("デアリングタクト", "Daring Tact", "both"),
        GameTerm("ブエナビスタ", "Buena Vista", "both"),
    ])

    assert dictionary.dialogue("デアリノングタクトとブエナビスタが話している") == (
        ("デアリノングタクト", "Daring Tact"),
        ("ブエナビスタ", "Buena Vista"),
    )
    assert dictionary.dialogue("デアリノングタクトとデアリングタクトが話している") == (
        ("デアリノングタクト", "Daring Tact"),
        ("デアリングタクト", "Daring Tact"),
    )


def test_dialogue_ambiguity_runs_after_span_selection_blocking_truncated_subwindows():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("アグネスタキオン", "Agnes Tachyon", "both"),
        GameTerm("アグネスタキアン", "Agnes Tachian", "both"),
        GameTerm("カレンブーケドール", "Target A", "both"),
        GameTerm("カレンブーケドル", "Target B", "both"),
    ])

    assert dictionary.dialogue("アグネスタキオアンが走った") == ()
    assert dictionary.dialogue("アグネスタキアオンが走った") == ()
    assert dictionary.dialogue("カレンブーケドオルが走った") == ()


def test_dialogue_honorific_guard_does_not_swallow_matching_last_char_prefix():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("みうらあずさ", "Miura Azusa", "both"),
    ])

    assert dictionary.dialogue("みうらあささん、こんにちは") == (
        ("みうらあさ", "Miura Azusa"),
    )


def test_dialogue_fuzzy_respects_exact_spans_deduplication_and_ambiguity_guard():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("デアリングタクト", "Daring Tact", "both"),
        GameTerm("アグネスタキオン", "Agnes Tachyon", "dialogue"),
        GameTerm("アグネスタキアン", "Agnes Tachian", "speaker"),
        GameTerm("カレンブーケドール", "Curren Bouquetd'or", "dialogue", ("カレンブーケド一ル",)),
    ])

    # Exact match and separate fuzzy typo in the same line both appear, deduplicated.
    assert dictionary.dialogue("デアリングタクト！デアリノングタクトとデアリノングタクト！") == (
        ("デアリングタクト", "Daring Tact"),
        ("デアリノングタクト", "Daring Tact"),
    )
    # Ambiguity guard checks only the active pool.
    assert dictionary.dialogue("アグネスタキエンが走った", include_speaker_names=False) == (
        ("アグネスタキエン", "Agnes Tachyon"),
    )
    assert dictionary.dialogue("アグネスタキエンが走った", include_speaker_names=True) == ()
    # Same-target variants are not ambiguous.
    assert dictionary.dialogue("カレンブーケドオルが走った") == (
        ("カレンブーケドオル", "Curren Bouquetd'or"),
    )
    # Halfwidth katakana OCR typo normalizes before fuzzy dialogue matching.
    assert dictionary.dialogue("ﾃﾞｱﾘﾉﾝｸﾞﾀｸﾄさん、待って！") == (
        ("デアリノングタクト", "Daring Tact"),
    )


def test_compiled_state_precompiles_fuzzy_tuples_longest_first():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("ブエナビスタ", "Buena Vista", "both"),
        GameTerm("カレンブーケドール", "Curren Bouquetd'or", "dialogue"),
        GameTerm("デアリングタクト", "Daring Tact", "speaker"),
        GameTerm("スペシャル", "Special", "both"),
        GameTerm("アトリ", "ATRI", "both"),
        GameTerm("Annabelle", "Annabelle", "both"),
    ])

    state = dictionary._state
    assert {key for key, _ in state.fuzzy_speakers} == {
        "ブエナビスタ", "デアリングタクト", "スペシャル",
    }
    assert [key for key, _, _ in state.fuzzy_dialogue] == [
        "カレンブーケドール", "ブエナビスタ",
    ]
    assert [key for key, _, _ in state.fuzzy_glossary] == [
        "カレンブーケドール", "デアリングタクト", "ブエナビスタ",
    ]


def test_large_dictionary_matches_small_scan_across_scopes_and_edits():
    small, large = GameDictionary(), GameDictionary()
    padding = [GameTerm("東京都" + chr(0x5000+i) + "大学", str(i), "both") for i in range(80)]
    entries = [
        GameTerm("ブエナビスタ", "Buena", "both"),
        GameTerm("アグネスタキオン", "Agnes", "dialogue"),
        GameTerm("アグネスタキアン", "Other", "speaker"),
        GameTerm("デアリングタクト", "Tact", "speaker"),
        GameTerm("カレンブーケドール", "Curren", "dialogue", ("カレンブーケド一ル",)),
        GameTerm("カナカナカナ", "Kana", "both"),
    ]
    small.replace(entries)
    large.replace(padding + entries)
    samples = ["アグネスタキエンが走った", "ﾃﾞｱﾘﾉﾝｸﾞﾀｸﾄさんとブエナビス夕",
               "カレンブーケドオルとブエナビスタ", "デアリングタク様", "カナカナキナ"]
    for term in entries:
        for i in range(len(term.source)):
            for skip, extra in [(1, ""), (0, "ノ"), (1, "ア")]:
                samples.append(term.source[:i] + extra + term.source[i+skip:] + "さん")
    for names in (False, True):
        for text in samples:
            assert large.dialogue(text, include_speaker_names=names) == small.dialogue(
                text, include_speaker_names=names)
    assert large.dialogue("ブエナビス夕さん") == (("ブエナビス夕", "Buena"),)
    large.replace(padding + [GameTerm("ブエナビスタ", "Changed", "both")])
    assert large.dialogue("ブエナビス夕さん") == (("ブエナビス夕", "Changed"),)
    large.delete()
    assert large.dialogue("ブエナビス夕さん") == ()


def test_fuzzy_lookup_rejects_trailing_particles_symmetric_honorifics_and_kanji_swaps():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("ブエナビスタ", "Buena Vista", "both"),
        GameTerm("おにいちゃん", "Anh trai", "both"),
        GameTerm("マルグリット様", "Tiểu thư Marguerite", "speaker"),
        GameTerm("近衛騎士団長", "Đội trưởng Đội Cận vệ", "both"),
        GameTerm("第一近衛騎士団", "Đội Cận vệ Số 1", "both"),
        GameTerm("学園生徒会長", "Hội trưởng Hội học sinh", "both"),
    ])

    for particle_form in ("ブエナビスタは", "ブエナビスタが", "ブエナビスタか", "おにいちゃんも", "おにいちゃんは"):
        assert dictionary.speaker(particle_form) is None
    assert dictionary.dialogue("マルグリットは今日来ない", include_speaker_names=True) == ()
    assert dictionary.dialogue("マルグリットさんが来た", include_speaker_names=True) == ()
    assert dictionary.dialogue("ブエナビスタサンが来た") == (("ブエナビスタ", "Buena Vista"),)
    assert dictionary.speaker("ブエナビスタサン") is None
    assert dictionary.speaker("マルグリット殿") is None

    assert dictionary.speaker("近衛騎士団員") is None
    assert dictionary.dialogue("近衛騎士団員が来た") == ()
    assert dictionary.speaker("第二近衛騎士団") is None
    assert dictionary.dialogue("第二近衛騎士団が到着した") == ()
    assert dictionary.dialogue("明日は学園生徒会室に来てください") == ()


def test_multiline_speaker_confirmation_round_trips_through_speaker_list_text():
    dictionary = GameDictionary()
    dictionary.confirm_speaker("カレン\nブーケドール", "Curren\nBouquetd'or")
    reloaded = GameDictionary()
    assert reloaded.replace_speaker_list(dictionary.speaker_list_text()) == 1
    assert reloaded.speaker("カレン ブーケドール") == "Curren Bouquetd'or"


def test_fuzzy_lookup_rejects_cross_kana_honorific_swaps():
    dictionary = GameDictionary()
    dictionary.replace([
        GameTerm("マルグリットさま", "Lady Marguerite", "both"),
        GameTerm("あさぎりさん", "Ms. Asagiri", "both"),
        GameTerm("マルグリットサマ", "Lady M", "both"),
    ])

    assert dictionary.speaker("マルグリットさん") is None
    assert dictionary.dialogue("マルグリットさんが来た") == ()
    assert dictionary.speaker("あさぎりくん") is None
    assert dictionary.dialogue("あさぎりくんが来た") == ()
    assert dictionary.speaker("マルグリットサン") is None
    assert dictionary.dialogue("マルグリットサンが来た") == ()


