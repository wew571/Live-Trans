from pathlib import Path
from dataclasses import replace
import json
import time

import pytest

from core.game.live_game_dictionary import (
    GameDictionary,
    GameTerm,
    desktop_game_id,
    game_dictionary_path,
    window_game_id,
)
from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings, PRESETS, QWEN_2B
from frontend.live.live_game_layout import (
    load_desktop_script_selection,
    load_desktop_selection,
    save_desktop_script_selection,
    save_desktop_selection,
)


def test_normalize_script_text_unifies_cjk_wraps_and_preserves_latin_word_spaces():
    from core.game.live_game_script import normalize_script_text

    wrapped = normalize_script_text("もっと近くで\n見てみたい")
    wrapped_crlf_fullwidth = normalize_script_text("  もっと近くで\r\n　 見てみたい  ")
    spaced_cjk = normalize_script_text("もっと近くで 見てみたい")
    unwrapped = normalize_script_text("もっと近くで見てみたい")
    assert wrapped == wrapped_crlf_fullwidth == spaced_cjk == unwrapped == "もっと近くで見てみたい"

    assert normalize_script_text("Hello\nworld") == "hello world"
    assert normalize_script_text("Hello   world") == "hello world"
    assert normalize_script_text("Hello world") != normalize_script_text("Helloworld")
    assert normalize_script_text("  ＡＴＲＩ：My Dear  ") == "atri:my dear"
    assert normalize_script_text("Hello, world!") == "hello,world!"
    assert normalize_script_text("日本語 abc") == "日本語abc"
    assert normalize_script_text("abc 日本語") == "abc日本語"
    assert normalize_script_text("item_1\n2  café\tcrème") == "item_1 2 café crème"
    assert normalize_script_text("  \n　\t ") == ""


def test_game_script_parse_escape_multiline_target_and_lookup(tmp_path):
    from core.game.live_game_script import GameScript, ScriptEntry

    path = tmp_path / "script.json"
    script = GameScript(path, label="Test Script")
    entries = (
        ScriptEntry("A=B", "Name = Title"),
        ScriptEntry("Path\\Key", "Line 1\nLine 2"),
        ScriptEntry("Literal\\N", r"Keep\nLiteral"),
        ScriptEntry("Mixed", "First\\n\nSecond"),
        ScriptEntry("もっと近くで\n見てみたい", "Tôi muốn\nnhìn gần hơn"),
    )
    script.replace(entries)

    serialized = script.entries_text()
    assert serialized == "\n".join([
        r"A\=B = Name = Title",
        r"Path\\Key = Line 1\nLine 2",
        r"Literal\\N = Keep\\nLiteral",
        r"Mixed = First\\n\nSecond",
        r"もっと近くで" + "\n" + r"見てみたい = Tôi muốn\nnhìn gần hơn",
    ])

    # Single-line source entries round-trip cleanly through entries_text -> replace_entries_text.
    single_line_entries = (
        ScriptEntry("A=B", "Name = Title"),
        ScriptEntry("Path\\Key", "Line 1\nLine 2"),
        ScriptEntry("Literal\\N", r"Keep\nLiteral"),
        ScriptEntry("Mixed", "First\\n\nSecond"),
        ScriptEntry("もっと近くで 見てみたい", "Tôi muốn\nnhìn gần hơn"),
    )
    script.replace(single_line_entries)
    round_trip_text = script.entries_text()
    reloaded = GameScript(path)
    assert reloaded.replace_entries_text(round_trip_text) == len(single_line_entries)
    assert reloaded.entries == single_line_entries

    assert reloaded.lookup("A=B") == "Name = Title"
    assert reloaded.lookup("Path\\Key") == "Line 1\nLine 2"
    assert reloaded.lookup("Literal\\N") == r"Keep\nLiteral"
    assert reloaded.lookup("Mixed") == "First\\n\nSecond"
    assert reloaded.lookup("もっと近くで\n見てみたい") == "Tôi muốn\nnhìn gần hơn"
    assert reloaded.lookup("もっと近くで見てみたい") == "Tôi muốn\nnhìn gần hơn"
    assert reloaded.lookup("not in script") is None
    assert reloaded.lookup("") is None


@pytest.mark.parametrize(("text", "line", "reason"), [
    ("Valid = Ok\n\nmissing separator", 3, "separator"),
    (r"Escaped\=Only", 1, "separator"),
    (" = Empty source", 1, "empty"),
    ("Empty target = ", 1, "empty"),
    ("Whitespace target =   \t  ", 1, "empty"),
    ("Ａｔｒｉ = Atri\natri = ATRI", 2, "duplicate"),
    ("もっと近くで 見てみたい = First\nもっと近くで見てみたい = Second", 2, "duplicate"),
])
def test_game_script_parse_errors_report_exact_line_and_reason(tmp_path, text, line, reason):
    from core.game.live_game_script import GameScript, ScriptEntry, ScriptListError

    path = tmp_path / "script.json"
    script = GameScript(path)
    script.replace((ScriptEntry("Old", "Old target"),))
    revision = script.revision
    previous = path.read_bytes()

    with pytest.raises(ScriptListError) as error:
        script.replace_entries_text(text)

    assert (error.value.line, error.value.reason) == (line, reason)
    assert script.revision == revision
    assert path.read_bytes() == previous


def test_game_script_persistence_isolation_and_path_game_id_parity(tmp_path, monkeypatch):
    from core import window_capture
    from core.game.live_game_script import (
        GameScript,
        ScriptEntry,
        list_game_scripts,
        path_game_id,
        script_path,
    )

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    # Window executable path parity across path_game_id and window_game_id
    executables = {
        71: Path("D:/GAMES/one/game.exe"),
        81: Path("d:/games/one/GAME.EXE"),
        91: Path("d:/games/two/game.exe"),
    }
    monkeypatch.setattr(window_capture, "window_executable", executables.get)
    win_id = window_game_id(71)
    assert win_id is not None
    assert path_game_id(Path("D:/GAMES/one/game.exe")) == win_id
    assert path_game_id(Path("d:/games/one/GAME.EXE")) == win_id
    assert path_game_id(Path("d:/games/two/game.exe")) == window_game_id(91)
    assert path_game_id(Path("d:/games/two/game.exe")) != win_id

    # Storage isolation from speaker-names/
    dict_id = desktop_game_id("Shared Name")
    dictionary = GameDictionary(game_dictionary_path(dict_id), label="Shared Name")
    dictionary.replace([GameTerm("アトリ", "ATRI")])

    scr_id = desktop_game_id("Beta Script")
    scr_path = script_path(scr_id)
    assert scr_path.parent == tmp_path / "Live Trans" / "scripts"
    assert game_dictionary_path(dict_id).parent == tmp_path / "Live Trans" / "speaker-names"

    script = GameScript(scr_path, label="Beta Script")
    assert not script.is_saved
    assert script.revision == 0
    script.replace([ScriptEntry("おはよう", "Chào buổi sáng")])
    assert script.is_saved
    assert script.revision == 1

    other_id = desktop_game_id("Alpha Script")
    GameScript(script_path(other_id), label="Alpha Script").replace([ScriptEntry("はい", "Vâng")])
    # Corrupt json should be skipped by list_game_scripts
    (tmp_path / "Live Trans" / "scripts" / "broken.json").write_text("{bad json", encoding="utf-8")

    assert list_game_scripts() == ((other_id, "Alpha Script"), (scr_id, "Beta Script"))

    # Invalid IDs rejected
    for invalid in ("", "CON", "nul", "COM1", "../escape", "bad/id"):
        with pytest.raises(ValueError):
            script_path(invalid)

    # Atomic replace failure preserves disk and revision
    saved_revision = script.revision
    saved_bytes = scr_path.read_bytes()

    def fail_replace(self, destination):
        raise PermissionError(destination)

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(PermissionError):
        script.replace([ScriptEntry("おはよう", "Changed")])
    assert script.revision == saved_revision
    assert scr_path.read_bytes() == saved_bytes
    assert list(scr_path.parent.glob("tmp*")) == []
    monkeypatch.undo()

    # Delete clears state, increments revision, removes file
    script.delete()
    assert not script.is_saved
    assert not scr_path.exists()
    assert script.entries == ()
    assert script.lookup("おはよう") is None
    assert script.revision == saved_revision + 1


def test_game_script_handles_10000_entries_fast(tmp_path):
    from core.game.live_game_script import GameScript

    path = tmp_path / "large_script.json"
    lines = [f"セリフ番号{i}テスト = Dòng thoại số {i}" for i in range(10000)]
    raw_text = "\n".join(lines)

    script = GameScript(path, label="Large")
    assert script.replace_entries_text(raw_text) == 10000

    reloaded = GameScript(path)
    assert len(reloaded.entries) == 10000

    start = time.perf_counter()
    for i in range(0, 10000, 10):
        assert reloaded.lookup(f"セリフ番号{i}\nテスト") == f"Dòng thoại số {i}"
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0


def test_desktop_script_selection_isolated_from_dictionary_selection(tmp_path):
    assert load_desktop_selection(tmp_path) is None
    assert load_desktop_script_selection(tmp_path) is None

    save_desktop_selection(tmp_path, "dict-profile-1")
    save_desktop_script_selection(tmp_path, "script-profile-1")

    assert load_desktop_selection(tmp_path) == "dict-profile-1"
    assert load_desktop_script_selection(tmp_path) == "script-profile-1"

    save_desktop_script_selection(tmp_path, None)
    assert load_desktop_selection(tmp_path) == "dict-profile-1"
    assert load_desktop_script_selection(tmp_path) is None


def test_ocr_settings_game_script_mutual_exclusion_and_corrupted_load_recovery(tmp_path):
    default_settings = OCRSettings()
    assert default_settings.game_script_enabled is False
    assert default_settings.uses_game_script is False

    with pytest.raises(ValueError, match="Game dictionary and script cannot both be enabled"):
        OCRSettings(game_dictionary_enabled=True, game_script_enabled=True)

    with pytest.raises(ValueError):
        OCRSettings(game_script_enabled="yes")  # type: ignore[arg-type]

    # Corrupted JSON with both flags true resolves to game_script_enabled=True, game_dictionary_enabled=False
    # while preserving all other saved fields.
    settings_path = tmp_path / "models" / "live-ocr" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(json.dumps({
        "det": "medium",
        "rec": "medium",
        "flow": "direct",
        "qwen_model": "2b",
        "overlay_font_scale": 130,
        "game_dictionary_enabled": True,
        "game_script_enabled": True,
    }), encoding="utf-8")

    loaded = OCRSettings.load(tmp_path)
    assert loaded.det == "medium"
    assert loaded.overlay_font_scale == 130
    assert loaded.game_script_enabled is True
    assert loaded.game_dictionary_enabled is False
    assert loaded.uses_game_script is True
    assert loaded.uses_game_dictionary is False

    # uses_game_script works across Flash, Medium, Qwen, and Vision
    flash_script = replace(PRESETS["Flash"], game_script_enabled=True)
    medium_script = replace(PRESETS["Medium"], game_script_enabled=True)
    qwen_script = OCRSettings(flow=FLOW_DIRECT, game_script_enabled=True)
    vision_script = OCRSettings(flow=FLOW_DIRECT, qwen_model=QWEN_2B, qwen_vision=True, game_script_enabled=True)
    assert flash_script.uses_game_script is True
    assert medium_script.uses_game_script is True
    assert qwen_script.uses_game_script is True
    assert vision_script.uses_game_script is True

    # same_pipeline_as treats game_script_enabled as non-pipeline (session-reconfigurable)
    assert flash_script.same_pipeline_as(PRESETS["Flash"])
    assert qwen_script.same_pipeline_as(OCRSettings(flow=FLOW_DIRECT))


def test_game_script_replace_entries_text_strips_target_edge_newlines_without_spurious_rewrite(tmp_path):
    from core.game.live_game_script import GameScript, ScriptEntry

    path = tmp_path / "edge_nl.json"
    script = GameScript(path, label="Edge")
    assert script.replace_entries_text(r"A = \nHello\n") == 1
    assert script.entries == (ScriptEntry("A", "Hello"),)
    rev1 = script.revision

    # Re-saving identical text with escaped edge newlines must not see updated != self.entries.
    assert script.replace_entries_text(r"A = \nHello\n") == 1
    assert script.revision == rev1
