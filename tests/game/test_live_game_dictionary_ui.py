from types import SimpleNamespace
from unittest.mock import Mock


def test_saved_speaker_layout_restores_parent_relative_geometry(tmp_path):
    from core.live.live_translation import WindowCrop
    from frontend.live import live_game_layout

    crop = WindowCrop(.1, .4, .9, .8, speaker_box=WindowCrop(0, .1, .3, .6))
    live_game_layout.save_layout(tmp_path, 'game-a', 'desktop', {0: crop})

    assert live_game_layout.load_layout(tmp_path, 'game-a', 'desktop') == {0: crop}
    assert live_game_layout.load_layout(tmp_path, 'game-a', 'window') == {}
    assert live_game_layout.load_layout(tmp_path, 'game-b', 'desktop') == {}
    live_game_layout.save_layout(tmp_path, 'game-a', 'desktop', {})
    assert live_game_layout.load_layout(tmp_path, 'game-a', 'desktop') == {}


def test_edit_subtitle_preserves_exact_ocr_and_only_patches_selected_label():
    from core.live.live_translation import TranslatedLine
    from frontend.ui import ControlPanel

    speaker = TranslatedLine((0, 0, 20, 12), ' ブエナ ', 'Bue Na', role='speaker')
    other = TranslatedLine((0, 30, 20, 42), ' ブエナ ', 'Bue Na', role='speaker')
    dictionary, session, overlay = Mock(), Mock(), Mock()
    region = (15, 25, 100, 80)
    panel = SimpleNamespace(
        _active_dictionary=dictionary, _live_session=session, _live_overlay=overlay,
        _rendered_lines=(speaker, other), _live_region=region, _once_region=None,
        _refresh_game_dictionary=Mock(),
    )

    ControlPanel._save_speaker_label(panel, dictionary, speaker, 'Buena', False)

    dictionary.confirm_speaker.assert_called_once_with(' ブエナ ', 'Buena', include_dialogue=False)
    assert tuple(line.translation for line in panel._rendered_lines) == ('Buena', 'Bue Na')
    overlay.render.assert_called_once_with(region, panel._rendered_lines)
    panel._refresh_game_dictionary.assert_called_once_with(dictionary)
