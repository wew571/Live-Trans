from types import SimpleNamespace
from unittest.mock import Mock

from core.ocr_settings import OCRSettings, PRESETS
from core.qwen_rules import QwenRule


def _draft(settings):
    return {key: getattr(settings, key) for key in
            ("det", "rec", "ja_model", "flow", "qwen_model", "qwen_context", "animation_enabled",
             "settings_interface", "crop_count", "history_turns", "translation_color", "post_translation_delay_ms",
             "qwen_quant", "qwen_thinking", "qwen_vision", "game_dictionary_enabled",
             "overlay_font_scale", "overlay_bg_opacity", "overlay_text_outline")}


def _request(session, method, draft=None):
    reply = Mock()
    session.request(method, draft, reply)
    return reply.call_args.args[0]


def test_advanced_web_settings_open_speaker_boxes_editor(tmp_path):
    from frontend.web_settings import WebSettingsSession

    window = Mock()
    open_boxes = Mock(return_value=window)
    session = WebSettingsSession(Mock(), tmp_path, OCRSettings(), "VI", Mock(), on_speaker_boxes=open_boxes)
    assert _request(session, "bootstrap")["speaker_boxes"] is True
    reply = Mock()
    session.request("manage_speaker_boxes", {}, reply)
    open_boxes.assert_called_once_with()
    reply.assert_not_called()
    window.bind.call_args.args[1](SimpleNamespace(widget=window))
    reply.assert_called_once_with({})


def test_animation_defaults_off_for_existing_settings_and_persists(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    path = tmp_path / "models" / "live-ocr" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"flow": "direct", "qwen_model": "4b"}', encoding="utf-8")
    original = OCRSettings.load(tmp_path)
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    applied = Mock()
    session = WebSettingsSession(Mock(), tmp_path, original, "VI", applied)
    initial = _request(session, "bootstrap")["settings"]
    assert initial["animation_enabled"] is False
    assert initial["game_dictionary_enabled"] is False
    assert initial["settings_interface"] == "minimal"
    draft = _draft(original) | {"animation_enabled": True, "settings_interface": "advanced"}
    assert _request(session, "validate", draft)["ok"]
    assert OCRSettings.load(tmp_path).animation_enabled is False
    assert _request(session, "save", draft)["ok"]
    saved = OCRSettings.load(tmp_path)
    assert saved.animation_enabled is True
    assert saved.settings_interface == "advanced"
    assert applied.call_count == 1
    reopened = WebSettingsSession(Mock(), tmp_path, saved, "VI", applied)
    assert _request(reopened, "bootstrap")["settings"]["animation_enabled"] is True
    assert _request(reopened, "save", draft | {"settings_interface": "minimal"})["ok"]
    saved = OCRSettings.load(tmp_path)
    assert saved.animation_enabled is True
    assert saved.settings_interface == "minimal"


def test_bootstrap_and_save_use_real_presets_and_rule_snapshot(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    rule = QwenRule("a" * 32, "A rule", "The saved rule text")
    original = OCRSettings(flow="direct", det="small", qwen_model="9b", qwen_rule=rule)
    applied = Mock()
    session = WebSettingsSession(Mock(), tmp_path, original, "EN", applied)

    boot = _request(session, "bootstrap")
    assert [preset["name"] for preset in boot["presets"]] == list(PRESETS)
    assert boot["settings"] == {**_draft(original), "rule_name": rule.name}
    assert boot["language"] == "EN"
    assert rule.text not in str(boot)

    draft = _draft(PRESETS["Ultimate"]) | {"qwen_context": "5200", "rule_name": "Ignored"}
    assert _request(session, "validate", draft) == {"ok": True, "message": "", "preset": "Ultimate"}
    assert OCRSettings.load(tmp_path) == OCRSettings()
    assert _request(session, "save", draft)["ok"]
    expected = OCRSettings(det="medium", rec="medium", flow="direct",
                           qwen_model="27b", qwen_context=5200, qwen_rule=rule)
    assert OCRSettings.load(tmp_path) == expected
    applied.assert_called_once_with(expected)


def test_missing_model_or_invalid_context_blocks_web_save(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    item = SimpleNamespace(label="Missing GGUF", is_ready=lambda: False)
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [item])
    applied = Mock()
    session = WebSettingsSession(Mock(), tmp_path, OCRSettings(), "VI", applied)
    blocked = _request(session, "save", _draft(PRESETS["Ultra"]))
    assert not blocked["ok"] and "Missing GGUF" in blocked["message"]
    assert blocked["preset"] == "Ultra"
    invalid = _request(session, "save", _draft(PRESETS["High"]) | {"qwen_context": "NaN"})
    assert not invalid["ok"] and "context Qwen" in invalid["message"]
    assert OCRSettings.load(tmp_path) == OCRSettings()
    applied.assert_not_called()


def test_web_settings_keep_crop_choices_across_presets(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    original = OCRSettings(crop_count=2, history_turns=3,
                           crop_rule_slots=("a" * 32, "", ""))
    session = WebSettingsSession(Mock(), tmp_path, original, "EN", Mock())
    assert _request(session, "bootstrap")["settings"]["crop_count"] == 2
    assert _request(session, "bootstrap")["settings"]["history_turns"] == 3

    draft = _draft(PRESETS["Ultra"]) | {"crop_count": 3, "history_turns": 50}
    for valid in (0, 1, 2, 3, 20, 49, 50):
        assert _request(session, "validate", draft | {"history_turns": valid})["ok"]
    for invalid in (None, -1, 51, 2.5, True):
        result = _request(session, "save", draft | {"history_turns": invalid})
        assert not result["ok"]
        assert "0 to 50" in result["message"]
    assert _request(session, "save", draft)["ok"]
    saved = OCRSettings.load(tmp_path)
    assert (saved.crop_count, saved.history_turns) == (3, 50)
    assert saved.crop_rule_slots == original.crop_rule_slots


def test_web_translation_color_round_trips_without_a_pipeline_change(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    original = OCRSettings()
    inventory = Mock(return_value=[])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    session = WebSettingsSession(Mock(), tmp_path, original, "EN", Mock())
    assert _request(session, "bootstrap")["settings"]["translation_color"] is None
    draft = _draft(original)
    assert not _request(session, "save", draft | {"translation_color": "blue"})["ok"]
    assert _request(session, "save", draft | {"translation_color": "#66ccff"})["ok"]
    saved = OCRSettings.load(tmp_path)
    assert saved.translation_color == "#66ccff"
    assert saved.same_pipeline_as(original)
    inventory.assert_not_called()
    assert _request(session, "save", draft | {"translation_color": None})["ok"]
    assert OCRSettings.load(tmp_path).translation_color is None


def test_web_overlay_appearance_settings_round_trip_without_pipeline_change(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    original = OCRSettings()
    inventory = Mock(return_value=[])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    applied = Mock()
    session = WebSettingsSession(Mock(), tmp_path, original, "VI", applied)

    boot = _request(session, "bootstrap")
    assert boot["settings"]["overlay_font_scale"] == 100
    assert boot["settings"]["overlay_bg_opacity"] == 75
    assert boot["settings"]["overlay_text_outline"] is True
    assert boot["overlay_font_scale_min"] == 80
    assert boot["overlay_font_scale_max"] == 160
    assert boot["overlay_bg_opacity_min"] == 0
    assert boot["overlay_bg_opacity_max"] == 100
    assert set(boot["overlay_appearance_labels"]) == {"font_scale", "bg_opacity", "text_outline"}

    draft = _draft(original)
    for bad in (
        {"overlay_font_scale": 79},
        {"overlay_font_scale": 161},
        {"overlay_font_scale": True},
        {"overlay_font_scale": "130"},
        {"overlay_bg_opacity": -1},
        {"overlay_bg_opacity": 101},
        {"overlay_bg_opacity": False},
        {"overlay_bg_opacity": "40"},
        {"overlay_text_outline": "false"},
        {"overlay_text_outline": 0},
    ):
        assert not _request(session, "validate", draft | bad)["ok"]
        assert not _request(session, "save", draft | bad)["ok"]

    updated_draft = draft | {
        "overlay_font_scale": 130,
        "overlay_bg_opacity": 40,
        "overlay_text_outline": False,
    }
    assert _request(session, "save", updated_draft)["ok"]
    inventory.assert_not_called()
    saved = OCRSettings.load(tmp_path)
    assert saved.overlay_font_scale == 130
    assert saved.overlay_bg_opacity == 40
    assert saved.overlay_text_outline is False
    assert saved.same_pipeline_as(original)
    applied.assert_called_once_with(saved)

    reopened = WebSettingsSession(Mock(), tmp_path, saved, "EN", applied)
    reopened_boot = _request(reopened, "bootstrap")
    assert reopened_boot["settings"]["overlay_font_scale"] == 130
    assert reopened_boot["settings"]["overlay_bg_opacity"] == 40
    assert reopened_boot["settings"]["overlay_text_outline"] is False
    assert reopened_boot["overlay_appearance_labels"]["font_scale"] != boot["overlay_appearance_labels"]["font_scale"]
    assert _request(reopened, "save", _draft(saved) | {
        "overlay_font_scale": 160, "overlay_bg_opacity": 0, "overlay_text_outline": True,
    })["ok"]
    boundary_saved = OCRSettings.load(tmp_path)
    assert (boundary_saved.overlay_font_scale, boundary_saved.overlay_bg_opacity, boundary_saved.overlay_text_outline) == (160, 0, True)


def test_post_translation_delay_round_trip_and_validation(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    original = OCRSettings.load(tmp_path)
    assert original.post_translation_delay_ms == 0
    session = WebSettingsSession(Mock(), tmp_path, original, "EN", Mock())
    assert _request(session, "bootstrap")["settings"]["post_translation_delay_ms"] == 0
    draft = _draft(original)
    for invalid in (-1, 5001, 1.5, True, "", "1.5"):
        assert not _request(session, "save", draft | {"post_translation_delay_ms": invalid})["ok"]
    assert _request(session, "save", draft | {"post_translation_delay_ms": "5000"})["ok"]
    saved = OCRSettings.load(tmp_path)
    assert saved.post_translation_delay_ms == 5000
    assert saved.same_pipeline_as(original)
    assert saved.preset == original.preset


def test_invalid_saved_delay_defaults_without_discarding_other_settings(tmp_path):
    path = OCRSettings._path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{"det": "medium", "post_translation_delay_ms": true}', encoding="utf-8")
    loaded = OCRSettings.load(tmp_path)
    assert loaded.det == "medium"
    assert loaded.post_translation_delay_ms == 0


def test_web_hot_settings_and_restart_context_save_without_rechecking_models(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    original = OCRSettings(flow="direct")
    inventory = Mock()
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    session = WebSettingsSession(Mock(), tmp_path, original, "EN", Mock())
    assert _request(session, "bootstrap")["settings"]["game_dictionary_enabled"] is False
    draft = _draft(original) | {
        "qwen_context": "8000", "history_turns": 4, "crop_count": 2, "game_dictionary_enabled": True,
    }

    assert _request(session, "save", draft)["ok"]
    inventory.assert_not_called()
    saved = OCRSettings.load(tmp_path)
    assert (saved.qwen_context, saved.history_turns, saved.crop_count) == (8000, 4, 2)
    assert saved.game_dictionary_enabled is True
    reopened = WebSettingsSession(Mock(), tmp_path, saved, "EN", Mock())
    assert _request(reopened, "bootstrap")["settings"]["game_dictionary_enabled"] is True
    assert _request(reopened, "save", draft | {"game_dictionary_enabled": False})["ok"]
    assert OCRSettings.load(tmp_path).game_dictionary_enabled is False
    assert not _request(session, "validate", draft | {"game_dictionary_enabled": "false"})["ok"]


def test_web_qwen_options_preview_required_assets_and_save(tmp_path, monkeypatch):
    from frontend import ocr_settings_window
    from frontend.web_settings import WebSettingsSession

    original = PRESETS["High"]
    inventory = Mock(return_value=[])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    session = WebSettingsSession(Mock(), tmp_path, original, "VI", Mock())
    boot = _request(session, "bootstrap")
    assert boot["qwen_default_quant"] == "Q4_K_M"
    assert set(boot["qwen_vision_models"]) == {"2b", "4b", "9b", "27b"}
    assert boot["settings"]["qwen_thinking"] is False
    assert boot["settings"]["qwen_vision"] is False

    alternate_quant = next(quant for quant in boot["qwen_quants"]["2b"] if quant != "Q4_K_M")
    draft = _draft(original) | {"qwen_quant": alternate_quant, "qwen_thinking": True, "qwen_vision": True}
    inventory.return_value = [SimpleNamespace(label="Qwen 2B mmproj", is_ready=lambda: False)]
    assert "Qwen 2B mmproj" in _request(session, "validate", draft)["message"]
    assert inventory.call_args.args[1].qwen_quant == alternate_quant
    assert inventory.call_args.args[1].qwen_vision is True
    assert OCRSettings.load(tmp_path) == OCRSettings()

    inventory.return_value = []
    assert _request(session, "save", draft)["ok"]
    saved = OCRSettings.load(tmp_path)
    assert (saved.qwen_quant, saved.qwen_thinking, saved.qwen_vision) == (alternate_quant, True, True)
    assert _request(session, "validate", draft | {"qwen_model": "4b"})["ok"]
    assert not _request(session, "validate", draft | {"flow": "pivot"})["ok"]
    assert not _request(session, "validate", draft | {"qwen_quant": "invalid"})["ok"]
    assert not _request(session, "validate", draft | {"qwen_thinking": "false"})["ok"]


def test_update_controls_delegate_without_saving_ocr_settings(tmp_path):
    from frontend.web_settings import WebSettingsSession
    from core.ocr_settings import OCRSettings

    calls = []
    replies = []
    session = WebSettingsSession(
        None, tmp_path, OCRSettings(), "VI", lambda _: pytest.fail("Unexpected OCR settings save"),
        on_update=lambda action: calls.append(action) or {"enabled": True},
    )
    session.request("updates", "check", replies.append)
    assert calls == ["check"]
    assert replies == [{"enabled": True}]


def test_web_settings_html_syncs_opacity_label_from_snapped_slider_value():
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "frontend" / "web_settings.html").read_text(encoding="utf-8")
    assert "overlayBgOpacity.value = s.overlay_bg_opacity;" in html
    assert "overlayBgOpacityValue.textContent = `${overlayBgOpacity.value}%`;" in html
    assert "overlayBgOpacityValue.textContent = `${s.overlay_bg_opacity}%`;" not in html
