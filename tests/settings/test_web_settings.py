from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.settings.ocr_settings import OCRSettings, PRESETS
from core.settings.qwen_rules import QwenRule


def _draft(settings):
    return {key: getattr(settings, key) for key in
            ("det", "rec", "ja_model", "flow", "qwen_model", "qwen_context", "qwen_temperature", "animation_enabled",
             "settings_interface", "crop_count", "history_turns", "translation_color", "post_translation_delay_ms",
             "qwen_quant", "qwen_thinking", "qwen_vision", "qwen_vision_fast", "qwen_backend", "qwen_speculative",
             "game_dictionary_enabled", "game_script_enabled",
             "overlay_font_scale", "overlay_bg_opacity", "overlay_text_outline", "overlay_idle_timeout_ms",
             "text_hook_dual_streams")}


def _request(session, method, draft=None):
    reply = Mock()
    session.request(method, draft, reply)
    return reply.call_args.args[0]


def _load_web_settings_scripts():
    import re
    from frontend.settings.web_settings_host import load_web_settings_html

    inlined = load_web_settings_html()
    blocks = re.findall(r"<script>([\s\S]*?)</script>", inlined)
    assert len(blocks) >= 2, f"Expected singularity_vfx.js + main inline script, got {len(blocks)}"
    return "\n;\n".join(blocks)


def test_advanced_web_settings_open_speaker_boxes_editor(tmp_path):
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    original = OCRSettings()
    inventory = Mock(return_value=[])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    applied = Mock()
    session = WebSettingsSession(Mock(), tmp_path, original, "VI", applied)

    boot = _request(session, "bootstrap")
    assert boot["settings"]["overlay_font_scale"] == 100
    assert boot["settings"]["overlay_bg_opacity"] == 75
    assert boot["settings"]["overlay_text_outline"] is True
    assert boot["settings"]["overlay_idle_timeout_ms"] == 5000
    assert boot["overlay_font_scale_min"] == 80
    assert boot["overlay_font_scale_max"] == 160
    assert boot["overlay_bg_opacity_min"] == 0
    assert boot["overlay_bg_opacity_max"] == 100
    assert boot["overlay_idle_timeout_max"] == 30000
    assert set(boot["overlay_appearance_labels"]) == {
        "font_scale", "bg_opacity", "text_outline", "idle_timeout", "idle_timeout_hint",
    }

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
        {"overlay_idle_timeout_ms": -1},
        {"overlay_idle_timeout_ms": 30001},
        {"overlay_idle_timeout_ms": True},
        {"overlay_idle_timeout_ms": 2.5},
        {"overlay_idle_timeout_ms": "abc"},
    ):
        assert not _request(session, "validate", draft | bad)["ok"]
        assert not _request(session, "save", draft | bad)["ok"]

    updated_draft = draft | {
        "overlay_font_scale": 130,
        "overlay_bg_opacity": 40,
        "overlay_text_outline": False,
        "overlay_idle_timeout_ms": "8000",
    }
    assert _request(session, "save", updated_draft)["ok"]
    inventory.assert_not_called()
    saved = OCRSettings.load(tmp_path)
    assert saved.overlay_font_scale == 130
    assert saved.overlay_bg_opacity == 40
    assert saved.overlay_text_outline is False
    assert saved.overlay_idle_timeout_ms == 8000
    assert saved.same_pipeline_as(original)
    applied.assert_called_once_with(saved)

    reopened = WebSettingsSession(Mock(), tmp_path, saved, "EN", applied)
    reopened_boot = _request(reopened, "bootstrap")
    assert reopened_boot["settings"]["overlay_font_scale"] == 130
    assert reopened_boot["settings"]["overlay_bg_opacity"] == 40
    assert reopened_boot["settings"]["overlay_text_outline"] is False
    assert reopened_boot["settings"]["overlay_idle_timeout_ms"] == 8000
    assert reopened_boot["overlay_appearance_labels"]["font_scale"] != boot["overlay_appearance_labels"]["font_scale"]
    assert _request(reopened, "save", _draft(saved) | {
        "overlay_font_scale": 160, "overlay_bg_opacity": 0, "overlay_text_outline": True,
        "overlay_idle_timeout_ms": 0,
    })["ok"]
    boundary_saved = OCRSettings.load(tmp_path)
    assert (
        boundary_saved.overlay_font_scale,
        boundary_saved.overlay_bg_opacity,
        boundary_saved.overlay_text_outline,
        boundary_saved.overlay_idle_timeout_ms,
    ) == (160, 0, True, 0)


def test_post_translation_delay_round_trip_and_validation(tmp_path, monkeypatch):
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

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

    # Backend, 4-way speculative decoding modes, and fast Vision option round-trip and enforce invariants.
    fast_draft = _draft(saved) | {
        "qwen_backend": "cuda",
        "qwen_speculative": True,
        "qwen_vision_fast": True,
    }
    assert _request(session, "save", fast_draft)["ok"]
    reloaded = OCRSettings.load(tmp_path)
    assert reloaded.qwen_backend == "cuda"
    assert reloaded.qwen_speculative == "eagle3_v3"
    assert reloaded.qwen_vision_fast is True
    for mode in ("none", "dflash", "eagle3_v1", "eagle3_v2", "eagle3_v3"):
        assert _request(session, "save", fast_draft | {"qwen_speculative": mode})["ok"]
        assert OCRSettings.load(tmp_path).qwen_speculative == mode
    assert not _request(session, "validate", fast_draft | {"qwen_backend": "metal"})["ok"]
    assert not _request(session, "validate", fast_draft | {"qwen_speculative": "yes"})["ok"]
    # Enabling game_script automatically disables qwen_vision_fast.
    assert _request(session, "save", fast_draft | {"game_script_enabled": True})["ok"]
    assert OCRSettings.load(tmp_path).qwen_vision_fast is False

    # Missing Qwen 4B speculative draft joins the yellow validation warning and blocks saving.
    from core.setup.setup_models import qwen_eagle3_v3_path

    ultra_draft = _draft(saved) | {
        "qwen_model": "4b",
        "qwen_quant": "Q4_K_M",
        "qwen_thinking": False,
        "qwen_vision": False,
        "qwen_vision_fast": False,
        "qwen_speculative": "eagle3_v3",
    }
    missing_spec = _request(session, "validate", ultra_draft)
    assert not missing_spec["ok"]
    assert missing_spec["color"] == "#f9e2af"
    assert "Live EAGLE 3 v3 (Qwen 4B)" in missing_spec["message"]
    draft_file = qwen_eagle3_v3_path(tmp_path, "4b")
    draft_file.parent.mkdir(parents=True, exist_ok=True)
    draft_file.write_bytes(b"gguf")
    assert _request(session, "validate", ultra_draft)["ok"]


def test_update_controls_delegate_without_saving_ocr_settings(tmp_path):
    from frontend.settings.web_settings import WebSettingsSession
    from core.settings.ocr_settings import OCRSettings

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

    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    assert "overlayBgOpacity.value = s.overlay_bg_opacity;" in html
    assert "overlayBgOpacityValue.textContent = `${overlayBgOpacity.value}%`;" in html
    assert "overlayBgOpacityValue.textContent = `${s.overlay_bg_opacity}%`;" not in html


def test_web_settings_script_and_dictionary_mutual_exclusion_and_manage_script(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import shutil
    import subprocess
    from frontend.settings import ocr_settings_window
    from frontend.live.game_dictionary_window import SCRIPT_LABELS
    from frontend.settings.web_settings import WebSettingsSession
    from frontend.settings.web_settings_host import WebSettingsWindow, _ChildBridge, _METHODS

    # 1. Host bridge exposes manage_script on _METHODS, WebSettingsWindow._dispatch, and _ChildBridge
    assert "manage_script" in _METHODS
    sent = []

    class DummyPipe:
        def write(self, text):
            sent.append(json.loads(text))

        def flush(self):
            pass

        def close(self):
            pass

    with monkeypatch.context() as patch:
        patch.setattr("frontend.settings.web_settings_host.subprocess.Popen", lambda *a, **k: SimpleNamespace(
            stdin=DummyPipe(), stdout=iter(()), pid=1, poll=lambda: None,
        ))
        patch.setattr("frontend.settings.web_settings_host.threading.Thread.start", lambda self: None)
        dispatched = []
        host = WebSettingsWindow(
            SimpleNamespace(after=lambda _d, cb: cb, after_cancel=lambda _cb: None),
            lambda method, draft, cb: dispatched.append((method, draft)) or cb({}),
            lambda: None,
            lambda: None,
        )
        host._dispatch({"id": 7, "method": "manage_script", "draft": {}})
        assert dispatched == [("manage_script", {})]
        assert sent[-1] == {"id": 7, "result": {}}

    bridge = _ChildBridge(DummyPipe())
    bridge._window = Mock()
    bridge._window.native.Handle.ToInt64.return_value = 456
    bridge._request = Mock(return_value={})
    assert bridge.manage_script() == {}
    bridge._request.assert_called_once_with("manage_script", {"settings_hwnd": 456})
    bridge._request.reset_mock()
    assert bridge.manage_script("Ultra") == {}
    bridge._request.assert_called_once_with("manage_script", {"settings_hwnd": 456, "theme_preset": "Ultra"})

    # 2. WebSettingsSession bootstrap (VI & EN), manage_script RPC, and validation/saving
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    editor_window = Mock()
    open_script = Mock(return_value=editor_window)
    open_dict = Mock(return_value=Mock())
    open_boxes = Mock(return_value=Mock())
    applied = Mock()
    for lang in ("VI", "EN"):
        lang_session = WebSettingsSession(
            Mock(), tmp_path, OCRSettings(), lang, applied,
            on_dictionary=open_dict, on_speaker_boxes=open_boxes, on_script=open_script,
        )
        lang_boot = _request(lang_session, "bootstrap")
        assert lang_boot["speaker_boxes"] is True
        assert lang_boot["game_script"] is True
        assert lang_boot["game_script_labels"] == {
            "enabled": SCRIPT_LABELS[lang]["enabled"],
            "title": SCRIPT_LABELS[lang]["title"],
        }
        assert lang_boot["settings"]["game_script_enabled"] is False
        if lang == "VI":
            boot = lang_boot

    session = WebSettingsSession(
        Mock(), tmp_path, OCRSettings(), "VI", applied,
        on_dictionary=open_dict, on_script=open_script,
    )
    reply = Mock()
    session.request("manage_script", {}, reply)
    open_script.assert_called_once_with()
    reply.assert_not_called()
    editor_window.bind.call_args.args[1](SimpleNamespace(widget=editor_window))
    reply.assert_called_once_with({})

    draft = _draft(OCRSettings())
    both_on = draft | {"game_dictionary_enabled": True, "game_script_enabled": True}
    assert not _request(session, "validate", both_on)["ok"]
    assert not _request(session, "save", both_on)["ok"]
    assert not _request(session, "validate", draft | {"game_script_enabled": "yes"})["ok"]

    script_on = _request(session, "save", draft | {"game_dictionary_enabled": False, "game_script_enabled": True})
    assert script_on["ok"]
    saved = OCRSettings.load(tmp_path)
    assert saved.game_script_enabled is True
    assert saved.game_dictionary_enabled is False
    assert saved.uses_game_script is True
    applied.assert_called_once_with(saved)

    # Switching from Dictionary to Script when draft omits game_dictionary_enabled clears dictionary cleanly
    dict_original = OCRSettings(game_dictionary_enabled=True)
    switch_session = WebSettingsSession(Mock(), tmp_path, dict_original, "EN", Mock(), on_script=open_script)
    partial_draft = {k: v for k, v in _draft(dict_original).items() if k != "game_dictionary_enabled"}
    assert _request(switch_session, "validate", partial_draft | {"game_script_enabled": True})["ok"]
    assert _request(switch_session, "save", partial_draft | {"game_script_enabled": True})["ok"]
    assert OCRSettings.load(tmp_path).game_script_enabled is True
    assert OCRSettings.load(tmp_path).game_dictionary_enabled is False

    # 3. HTML structure + real JS execution check in Node
    from core.config import APP_VERSION
    assert boot["app_version"] == APP_VERSION
    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    for needle in ('id="app-version"', 'id="script-row"', 'id="game-script-enabled"', 'id="manage-script"', 'manage_script'):
        assert needle in html

    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)
    harness = f"""
const assert = require('assert');
const elements = new Map();
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '', innerHTML: '',
    options: [{{}}, {{}}, {{}}], selectedOptions: [{{ textContent: 'PP-OCRv6 Small' }}],
    classList: {{ toggle() {{}} }},
    setAttribute() {{}},
    animate() {{ return {{ onfinish: null }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, width: 374 }}; }},
    clientWidth: 374,
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll() {{ return []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, key: '', preventDefault() {{}} }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, fill(){{}}, stroke(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) elements.set(key, makeEl(key));
  return elements.get(key);
}}
const calls = {{ validate: [], save: [], manage_script: 0 }};
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: true,
  createElement: (tag) => makeEl('created-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate(d) {{ calls.validate.push(d); return {{ ok: true, message: '' }}; }},
  async save(d) {{ calls.save.push(d); return {{ ok: true }}; }},
  async manage_script() {{ calls.manage_script += 1; return {{}}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const dictToggle = getEl('#game-dictionary-enabled');
  const scriptToggle = getEl('#game-script-enabled');
  const manageDict = getEl('#manage-dictionary');
  const manageBoxes = getEl('#manage-speaker-boxes');
  const manageScript = getEl('#manage-script');
  const saveBtn = getEl('#save');

  assert.strictEqual(getEl('#app-version').textContent, 'v{APP_VERSION}');
  assert.strictEqual(getEl('#app-version').hidden, false);
  assert.strictEqual(getEl('#script-row').hidden, false);
  assert.strictEqual(scriptToggle.checked, false);
  assert.strictEqual(manageScript.hidden, true);

  scriptToggle.checked = true;
  scriptToggle.dispatch('change');
  assert.strictEqual(dictToggle.checked, false);
  assert.strictEqual(manageDict.hidden, true);
  assert.strictEqual(manageBoxes.hidden, true);
  assert.strictEqual(manageScript.hidden, false);

  dictToggle.checked = true;
  dictToggle.dispatch('change');
  assert.strictEqual(scriptToggle.checked, false);
  assert.strictEqual(manageScript.hidden, true);
  assert.strictEqual(manageDict.hidden, false);
  assert.strictEqual(manageBoxes.hidden, false);

  scriptToggle.checked = true;
  scriptToggle.dispatch('change');
  manageScript.dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(calls.manage_script, 1);

  let busyStatesDuringSave = null;
  const origSave = api.save;
  api.save = async d => {{
    busyStatesDuringSave = {{
      dictToggle: dictToggle.disabled,
      scriptToggle: scriptToggle.disabled,
      manageDict: manageDict.disabled,
      manageBoxes: manageBoxes.disabled,
      manageScript: manageScript.disabled,
    }};
    return origSave(d);
  }};
  saveBtn.dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.deepStrictEqual(busyStatesDuringSave, {{
    dictToggle: true,
    scriptToggle: true,
    manageDict: true,
    manageBoxes: true,
    manageScript: true,
  }});
  assert.strictEqual(dictToggle.disabled, false);
  assert.strictEqual(scriptToggle.disabled, false);
  assert.strictEqual(manageDict.disabled, false);
  assert.strictEqual(manageBoxes.disabled, false);
  assert.strictEqual(manageScript.disabled, false);
  assert.strictEqual(calls.save.length, 1);
  assert.strictEqual(calls.save[0].game_script_enabled, true);
  assert.strictEqual(calls.save[0].game_dictionary_enabled, false);
  assert.strictEqual(Number(calls.save[0].overlay_idle_timeout_ms), 5000);
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    script_file = tmp_path / "web_settings_check.js"
    script_file.write_text(harness, encoding="utf-8")
    completed = subprocess.run([node_bin, str(script_file)], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, f"Node JS check failed:\n{completed.stderr}"


def test_web_settings_html_syncs_tier_colors_in_static_and_animated_modes():
    from pathlib import Path

    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    assert "background:var(--switch-on); border-color:var(--switch-edge);" in html
    assert "background:#216699;" not in html
    assert "win.dataset.tier = tierFor(st.index);" in html
    assert '.xm-win[data-animation="off"] .tier-text { transition:none; animation:none; background:none; color:var(--ink-soft); }' in html
    for label_id in (
        'id="interface-label"',
        'id="translation-color-label"',
        'id="overlay-font-scale-label"',
        'id="overlay-bg-opacity-label"',
        'id="overlay-text-outline-label"',
        'id="crop-count-label"',
        'id="qwen-temperature-label"',
        'id="game-dictionary-label"',
        'id="game-script-label"',
        'id="text-hook-dual-streams-label"',
    ):
        line = html.split(label_id)[0].splitlines()[-1]
        assert "tier-text" in line, f"Missing tier-text on {label_id}"


def test_web_settings_hides_dictionary_and_ocr_fields_under_vision(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    original = OCRSettings(det="medium", rec="medium", flow="direct", qwen_model="4b", game_dictionary_enabled=True)
    session = WebSettingsSession(
        Mock(), tmp_path, original, "VI", Mock(),
        on_dictionary=Mock(return_value=Mock()),
        on_script=Mock(return_value=Mock()),
    )
    boot = _request(session, "bootstrap")
    saved_draft = _draft(original) | {"qwen_vision": True, "game_dictionary_enabled": True, "game_script_enabled": True}
    assert _request(session, "save", saved_draft)["ok"]
    saved = OCRSettings.load(tmp_path)
    assert saved.qwen_vision is True
    assert saved.game_dictionary_enabled is False
    assert saved.game_script_enabled is True

    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    assert 'id="det-field"' in html
    assert 'id="rec-field"' in html
    assert "$('#game-dictionary-settings').hidden = usingVision || !boot?.game_dictionary;" in html

    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)
    harness = f"""
const assert = require('assert');
const elements = new Map();
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '', innerHTML: '',
    options: [{{}}, {{}}, {{}}], selectedOptions: [{{ textContent: 'PP-OCRv6 Medium' }}],
    classList: {{ toggle() {{}} }},
    setAttribute() {{}},
    animate() {{ return {{ onfinish: null }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, width: 374 }}; }},
    clientWidth: 374,
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll() {{ return []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, key: '', preventDefault() {{}} }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, fill(){{}}, stroke(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) elements.set(key, makeEl(key));
  return elements.get(key);
}}
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: true, message: '' }}; }},
  async save() {{ return {{ ok: true }}; }},
  async close() {{}},
}};
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: true,
  createElement: (tag) => makeEl('created-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const vision = getEl('#qwen-vision');
  const dictSettings = getEl('#game-dictionary-settings');
  const dictToggle = getEl('#game-dictionary-enabled');
  const scriptToggle = getEl('#game-script-enabled');
  const detField = getEl('#det-field');
  const recField = getEl('#rec-field');
  const ocrEl = getEl('.xm-ocr');

  assert.strictEqual(detField.hidden, false);
  assert.strictEqual(recField.hidden, false);
  assert.strictEqual(dictSettings.hidden, false);
  assert.strictEqual(dictToggle.checked, true);

  vision.checked = true;
  vision.dispatch('change');
  assert.strictEqual(detField.hidden, true);
  assert.strictEqual(recField.hidden, true);
  assert.strictEqual(dictSettings.hidden, true);
  assert.strictEqual(dictToggle.checked, false);
  assert.ok(ocrEl.innerHTML.includes('Tiny det'));
  assert.ok(ocrEl.innerHTML.includes('Vision'));
  assert.ok(!ocrEl.innerHTML.includes('Small rec'));

  scriptToggle.checked = true;
  scriptToggle.dispatch('change');
  assert.ok(ocrEl.innerHTML.includes('Tiny det'));
  assert.ok(ocrEl.innerHTML.includes('Small rec'));
  assert.ok(ocrEl.innerHTML.includes('Vision'));

  vision.checked = false;
  vision.dispatch('change');
  assert.strictEqual(detField.hidden, false);
  assert.strictEqual(recField.hidden, false);
  assert.strictEqual(dictSettings.hidden, false);
  assert.ok(!ocrEl.innerHTML.includes('Vision'));
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    script_file = tmp_path / "web_settings_vision_check.js"
    script_file.write_text(harness, encoding="utf-8")
    completed = subprocess.run([node_bin, str(script_file)], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, f"Node Vision JS check failed:\n{completed.stderr}"


def test_web_settings_manage_rules_syncs_updated_active_rule(tmp_path, monkeypatch):
    from dataclasses import replace

    from frontend.settings import web_settings
    from frontend.settings.web_settings import WebSettingsSession

    rule = QwenRule("a" * 32, "Game A", "Old text")
    edited = QwenRule("a" * 32, "Game A v2", "New text")
    other = QwenRule("b" * 32, "Game B", "Other text")
    original = OCRSettings(flow="direct", qwen_rule=rule)
    applied = Mock()
    session = WebSettingsSession(Mock(), tmp_path, original, "EN", applied)

    fake_window = Mock()
    captured = {}

    def fake_rules_window(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return fake_window

    monkeypatch.setattr(web_settings, "QwenRulesWindow", fake_rules_window)
    reply = Mock()
    session.request("manage_rules", {}, reply)
    assert captured["kwargs"]["on_delete"] == session._rule_deleted
    assert captured["kwargs"]["on_update"] == session._rule_updated

    # Updating a different slot leaves _selected_rule and _original untouched and does not invoke on_save.
    captured["kwargs"]["on_update"](other)
    assert session._selected_rule == rule
    assert session._original == original
    applied.assert_not_called()

    # Updating the active global rule refreshes _selected_rule, syncs _original, and notifies on_save.
    captured["kwargs"]["on_update"](edited)
    expected = replace(original, qwen_rule=edited)
    assert session._selected_rule == edited
    assert session._original == expected
    applied.assert_called_once_with(expected)

    # Re-applying the exact same rule is a no-op.
    captured["kwargs"]["on_update"](edited)
    assert applied.call_count == 1

    # Closing the window returns the refreshed rule_name even without an extra _select_rule call.
    destroy_cb = fake_window.bind.call_args.args[1]
    destroy_cb(SimpleNamespace(widget=fake_window))
    reply.assert_called_once_with({"rule_name": edited.name})

    # When no global rule is active, on_update leaves _original.qwen_rule as None but refreshes matching _selected_rule.
    applied_none = Mock()
    none_session = WebSettingsSession(Mock(), tmp_path, OCRSettings(flow="direct"), "EN", applied_none)
    none_session._select_rule(rule)
    none_session._rule_updated(edited)
    assert none_session._original.qwen_rule is None
    assert none_session._selected_rule == edited
    applied_none.assert_not_called()


def test_web_settings_notifies_on_rules_changed_and_excludes_rules_dialog(tmp_path, monkeypatch):
    from frontend.settings import web_settings
    from frontend.settings.web_settings import WebSettingsSession

    other = QwenRule("b" * 32, "Crop Speaker", "Role: Speaker\nKeep titles")
    applied = Mock()
    rules_changed = Mock()
    exclude_aux = Mock()
    session = WebSettingsSession(
        Mock(), tmp_path, OCRSettings(flow="direct", qwen_rule=None), "EN", applied,
        on_rules_changed=rules_changed, on_auxiliary_window=exclude_aux,
    )

    fake_window = Mock()
    captured = {}

    def fake_rules_window(*args, **kwargs):
        captured["kwargs"] = kwargs
        return fake_window

    monkeypatch.setattr(web_settings, "QwenRulesWindow", fake_rules_window)
    session.request("manage_rules", {}, Mock())
    exclude_aux.assert_called_once_with(fake_window)

    captured["kwargs"]["on_update"](other)
    applied.assert_not_called()
    assert rules_changed.call_count == 1

    captured["kwargs"]["on_delete"](other.id)
    applied.assert_not_called()
    assert rules_changed.call_count == 2


def test_web_qwen_temperature_round_trips_validates_and_renders_slider(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    inventory = Mock(return_value=[])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    original = PRESETS["High"]
    applied = Mock()
    session = WebSettingsSession(Mock(), tmp_path, original, "VI", applied)

    boot = _request(session, "bootstrap")
    assert boot["settings"]["qwen_temperature"] == 0.0
    assert boot["qwen_temperature_min"] == 0.0
    assert boot["qwen_temperature_max"] == 1.5
    assert boot["qwen_temperature_step"] == 0.1
    assert "Temperature" in boot["qwen_option_labels"]["temperature"]
    assert "0.0" in boot["qwen_option_labels"]["temperature_hint"]

    en_boot = _request(WebSettingsSession(Mock(), tmp_path, original, "EN", Mock()), "bootstrap")
    assert en_boot["qwen_option_labels"]["temperature"] != boot["qwen_option_labels"]["temperature"]
    assert en_boot["qwen_option_labels"]["temperature_hint"] != boot["qwen_option_labels"]["temperature_hint"]

    draft = _draft(original)
    for bad in (-0.1, 1.6, True, False, "0.5", None):
        assert not _request(session, "validate", draft | {"qwen_temperature": bad})["ok"]
        assert not _request(session, "save", draft | {"qwen_temperature": bad})["ok"]

    assert _request(session, "save", draft | {"qwen_temperature": 0.1 + 0.5}) == {
        "ok": True, "message": "", "preset": "High",
    }
    inventory.assert_not_called()
    saved = OCRSettings.load(tmp_path)
    assert saved.qwen_temperature == 0.6
    assert saved.preset == "High"
    assert saved.same_pipeline_as(original)
    applied.assert_called_once_with(saved)

    reopened = WebSettingsSession(Mock(), tmp_path, saved, "EN", applied)
    assert _request(reopened, "bootstrap")["settings"]["qwen_temperature"] == 0.6
    assert _request(reopened, "save", _draft(saved) | {"qwen_temperature": 1.5})["ok"]
    assert OCRSettings.load(tmp_path).qwen_temperature == 1.5

    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)
    harness = f"""
const assert = require('assert');
const elements = new Map();
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '', innerHTML: '',
    options: [{{}}, {{}}, {{}}], selectedOptions: [{{ textContent: 'PP-OCRv6 Medium' }}],
    classList: {{ toggle() {{}} }},
    setAttribute() {{}},
    animate() {{ return {{ onfinish: null }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, width: 374 }}; }},
    clientWidth: 374,
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll() {{ return []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, key: '', preventDefault() {{}} }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, fill(){{}}, stroke(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) elements.set(key, makeEl(key));
  return elements.get(key);
}}
const calls = {{ validate: [], save: [] }};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate(d) {{ calls.validate.push(d); return {{ ok: true, message: '' }}; }},
  async save(d) {{ calls.save.push(d); return {{ ok: true }}; }},
  async close() {{}},
}};
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: true,
  createElement: (tag) => makeEl('created-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const tempSlider = getEl('#qwen-temperature');
  const tempVal = getEl('#qwen-temperature-value');
  const flowEl = getEl('#flow');
  const qwenFields = getEl('#qwen-fields');
  const saveBtn = getEl('#save');

  assert.strictEqual(qwenFields.hidden, false);
  assert.strictEqual(tempSlider.value, '0.0');
  assert.strictEqual(tempVal.textContent, '0.0');

  tempSlider.value = '0.6';
  tempSlider.dispatch('input');
  assert.strictEqual(tempVal.textContent, '0.6');

  flowEl.value = 'pivot';
  flowEl.dispatch('change');
  assert.strictEqual(qwenFields.hidden, true);

  flowEl.value = 'direct';
  flowEl.dispatch('change');
  assert.strictEqual(qwenFields.hidden, false);

  let disabledDuringSave = null;
  const origSave = api.save;
  api.save = async d => {{
    disabledDuringSave = tempSlider.disabled;
    return origSave(d);
  }};
  saveBtn.dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(disabledDuringSave, true);
  assert.strictEqual(tempSlider.disabled, false);
  assert.strictEqual(calls.save.length, 1);
  assert.strictEqual(calls.save[0].qwen_temperature, 0.6);
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    script_file = tmp_path / "web_settings_temp_check.js"
    script_file.write_text(harness, encoding="utf-8")
    completed = subprocess.run([node_bin, str(script_file)], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, f"Node Temperature JS check failed:\n{completed.stderr}"


def test_text_hook_dual_streams_round_trips_in_ocr_settings_and_web_settings(tmp_path, monkeypatch):
    import json
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    assert OCRSettings().text_hook_dual_streams is False
    for bad in ("true", "yes", 1, 0, None):
        with pytest.raises(ValueError, match="Dual Text Hook streams"):
            OCRSettings(text_hook_dual_streams=bad)

    enabled = OCRSettings(text_hook_dual_streams=True)
    assert enabled.text_hook_dual_streams is True
    assert enabled.same_pipeline_as(OCRSettings(text_hook_dual_streams=False))
    assert OCRSettings(text_hook_dual_streams=False).same_pipeline_as(enabled)
    assert enabled.preset == "Flash"

    path = OCRSettings._path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"det": "medium"}', encoding="utf-8")
    missing_loaded = OCRSettings.load(tmp_path)
    assert missing_loaded.det == "medium"
    assert missing_loaded.text_hook_dual_streams is False

    for bad_raw in ("true", 1, None):
        path.write_text(json.dumps({"det": "medium", "text_hook_dual_streams": bad_raw}), encoding="utf-8")
        bad_loaded = OCRSettings.load(tmp_path)
        assert bad_loaded.det == "medium"
        assert bad_loaded.text_hook_dual_streams is False

    path.write_text('{"det": "medium", "text_hook_dual_streams": true}', encoding="utf-8")
    true_loaded = OCRSettings.load(tmp_path)
    assert true_loaded.det == "medium"
    assert true_loaded.text_hook_dual_streams is True

    original = OCRSettings()
    original.save(tmp_path)
    inventory = Mock(return_value=[])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    applied = Mock()

    vi_session = WebSettingsSession(Mock(), tmp_path, original, "VI", applied)
    vi_boot = _request(vi_session, "bootstrap")
    assert vi_boot["settings"]["text_hook_dual_streams"] is False
    assert vi_boot["text_hook_dual_streams_label"] == "Đa luồng Text Hook (2 luồng chữ song song)"

    en_session = WebSettingsSession(Mock(), tmp_path, original, "EN", applied)
    en_boot = _request(en_session, "bootstrap")
    assert en_boot["settings"]["text_hook_dual_streams"] is False
    assert en_boot["text_hook_dual_streams_label"] == "Dual Text Hook streams (2 parallel streams)"

    draft = _draft(original)
    for bad in ("true", "yes", 1, 0, None):
        assert not _request(vi_session, "validate", draft | {"text_hook_dual_streams": bad})["ok"]
        assert not _request(vi_session, "save", draft | {"text_hook_dual_streams": bad})["ok"]

    assert _request(vi_session, "validate", draft | {"text_hook_dual_streams": True}) == {
        "ok": True, "message": "", "preset": "Flash",
    }
    assert _request(vi_session, "save", draft | {"text_hook_dual_streams": True})["ok"]
    inventory.assert_not_called()
    saved = OCRSettings.load(tmp_path)
    assert saved.text_hook_dual_streams is True
    assert saved.same_pipeline_as(original)
    applied.assert_called_once_with(saved)

    reopened = WebSettingsSession(Mock(), tmp_path, saved, "EN", applied)
    assert _request(reopened, "bootstrap")["settings"]["text_hook_dual_streams"] is True
    assert _request(reopened, "save", _draft(saved) | {"text_hook_dual_streams": False})["ok"]
    inventory.assert_not_called()
    assert OCRSettings.load(tmp_path).text_hook_dual_streams is False


def test_web_settings_html_wires_text_hook_dual_streams_in_advanced_section(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(Mock(), tmp_path, OCRSettings(), "EN", Mock())
    boot = _request(session, "bootstrap")

    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    advanced_html = html.split('<details class="advanced">', 1)[1].split("</details>", 1)[0]
    assert 'id="text-hook-dual-row"' in advanced_html
    assert 'id="text-hook-dual-streams-label"' in advanced_html
    assert 'id="text-hook-dual-streams"' in advanced_html

    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)
    harness = f"""
const assert = require('assert');
const elements = new Map();
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '', innerHTML: '',
    options: [{{}}, {{}}, {{}}], selectedOptions: [{{ textContent: 'PP-OCRv6 Small' }}],
    classList: {{ toggle() {{}} }},
    setAttribute() {{}},
    animate() {{ return {{ onfinish: null }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, width: 374 }}; }},
    clientWidth: 374,
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll() {{ return []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, key: '', preventDefault() {{}} }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, fill(){{}}, stroke(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) elements.set(key, makeEl(key));
  return elements.get(key);
}}
const calls = {{ validate: [], save: [] }};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate(d) {{ calls.validate.push(d); return {{ ok: true, message: '' }}; }},
  async save(d) {{ calls.save.push(d); return {{ ok: true }}; }},
  async close() {{}},
}};
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: true,
  createElement: (tag) => makeEl('created-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const dualToggle = getEl('#text-hook-dual-streams');
  const dualLabel = getEl('#text-hook-dual-streams-label');
  const saveBtn = getEl('#save');

  assert.strictEqual(dualLabel.textContent, 'Dual Text Hook streams (2 parallel streams)');
  assert.strictEqual(dualToggle.checked, false);

  calls.validate.length = 0;
  dualToggle.checked = true;
  dualToggle.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(calls.validate.length, 1);
  assert.strictEqual(calls.validate[0].text_hook_dual_streams, true);

  let disabledDuringSave = null;
  const origSave = api.save;
  api.save = async d => {{
    disabledDuringSave = dualToggle.disabled;
    return origSave(d);
  }};
  saveBtn.dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(disabledDuringSave, true);
  assert.strictEqual(dualToggle.disabled, false);
  assert.strictEqual(calls.save.length, 1);
  assert.strictEqual(calls.save[0].text_hook_dual_streams, true);
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    script_file = tmp_path / "web_settings_dual_hook_check.js"
    script_file.write_text(harness, encoding="utf-8")
    completed = subprocess.run([node_bin, str(script_file)], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, f"Node Dual Text Hook JS check failed:\n{completed.stderr}"


def test_singularity_preview_exposes_quants_disables_vision_blocks_save_and_recovers_on_flow_switch(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from core.setup.setup_models import qwen_eagle3_v4_path, qwen_eagle3_v5_path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    applied = Mock()
    session_vi = WebSettingsSession(Mock(), tmp_path, OCRSettings(), "VI", applied)
    session_en = WebSettingsSession(Mock(), tmp_path, OCRSettings(), "EN", applied)

    boot = _request(session_vi, "bootstrap")
    boot_en = _request(session_en, "bootstrap")
    assert [p["name"] for p in boot["presets"]] == list(PRESETS)
    singularity_preset = boot["presets"][-1]
    assert singularity_preset["qwen_model"] == "4b-live-v1"
    assert singularity_preset["qwen_quant"] == "Q4_K_M"
    assert singularity_preset["qwen_speculative"] == "eagle3_v5"
    assert singularity_preset["flow"] == "direct"
    assert boot["qwen_models"]["4b-live-v1"] == "Singularity · Live Medium"
    assert boot["qwen_quants"]["4b-live-v1"] == ["IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
    assert "4b-live-v1" not in boot["qwen_vision_models"]
    assert boot["singularity_models"] == [{
        "id": "4b-live-v1",
        "label": "Singularity · Live Medium",
        "quants": ["IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"],
        "default_quant": "Q4_K_M",
        "speculatives": ["none", "eagle3_v4", "eagle3_v5"],
        "speculatives_by_quant": {
            "IQ4_XS": ["none", "eagle3_v4", "eagle3_v5"],
            "Q4_K_M": ["none", "eagle3_v4", "eagle3_v5"],
            "Q5_K_M": ["none", "eagle3_v4"],
            "Q6_K": ["none", "eagle3_v4"],
            "Q8_0": ["none", "eagle3_v4"],
        },
        "default_speculative": "eagle3_v5",
        "supports_vision": False,
        "supports_thinking": False,
    }]
    assert boot["qwen_speculative_ready"]["eagle3_v4"] == {
        "IQ4_XS": False, "Q4_K_M": False, "Q5_K_M": False, "Q6_K": False, "Q8_0": False,
    }
    assert boot["qwen_speculative_ready"]["eagle3_v5"] == {"IQ4_XS": False, "Q4_K_M": False}
    assert boot["singularity_labels"] == {"model": "Phiên bản"}
    assert boot_en["singularity_labels"] == {"model": "Model version"}
    assert boot["qwen_option_labels"]["spec_eagle3_v4"] == "Live EAGLE 3 v4"
    assert boot["qwen_option_labels"]["spec_eagle3_v5"] == "Live EAGLE 3 v5"

    base_draft = _draft(OCRSettings()) | {
        "det": "medium", "rec": "medium", "flow": "direct",
        "qwen_model": "4b-live-v1", "qwen_quant": "Q4_K_M", "qwen_speculative": "eagle3_v5",
    }

    # Missing draft blocks save with the exact Model Manager label; installing the matching quant unlocks save
    for method in ("validate", "save"):
        res_vi = _request(session_vi, method, base_draft)
        assert res_vi["ok"] is False and res_vi["preset"] == "Singularity" and res_vi["color"] == "#f9e2af"
        assert "Live EAGLE 3 v5 · Q4_K_M (Singularity · Live Medium)" in res_vi["message"]
        res_en = _request(session_en, method, base_draft)
        assert res_en["ok"] is False and res_en["preset"] == "Singularity"
        assert "Live EAGLE 3 v5 · Q4_K_M (Singularity · Live Medium)" in res_en["message"]

    assert not (tmp_path / "config" / "settings.json").exists()
    applied.assert_not_called()

    # Speculative = none needs no draft file and validates across all 5 quants
    for q in ("IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        assert _request(session_vi, "validate", base_draft | {"qwen_quant": q, "qwen_speculative": "none"}) == {
            "ok": True, "message": "", "preset": "Singularity",
        }

    # v5 is rejected on Q5_K_M / Q6_K / Q8_0 (only IQ4_XS and Q4_K_M exist on HF)
    for no_v5_quant in ("Q5_K_M", "Q6_K", "Q8_0"):
        rej = _request(session_vi, "validate", base_draft | {"qwen_quant": no_v5_quant, "qwen_speculative": "eagle3_v5"})
        assert rej["ok"] is False and rej["message"] == "Chưa lưu được cài đặt."

    # Unknown quant, Thinking=True, Vision=True, or non-Singularity speculative on 4b-live-v1 is rejected cleanly
    assert _request(session_vi, "validate", base_draft | {"qwen_quant": "UD-Q5_K_XL"})["ok"] is False
    assert _request(session_vi, "validate", base_draft | {"qwen_thinking": True})["ok"] is False
    assert _request(session_vi, "validate", base_draft | {"qwen_vision": True})["ok"] is False
    for bad_spec in ("dflash", "eagle3_v1", "eagle3_v2", "eagle3_v3"):
        bad_spec_res = _request(session_vi, "validate", base_draft | {"qwen_speculative": bad_spec})
        assert bad_spec_res["ok"] is False and bad_spec_res["message"] == "Chưa lưu được cài đặt."
    # Standard Qwen (<= Ultimate) rejects eagle3_v4 and eagle3_v5
    for bad_std_spec in ("eagle3_v4", "eagle3_v5"):
        std_rej = _request(session_vi, "validate", base_draft | {"qwen_model": "4b", "qwen_speculative": bad_std_spec})
        assert std_rej["ok"] is False and std_rej["message"] == "Chưa lưu được cài đặt."

    # Installing matching Q4_K_M v5 & Q5_K_M v4 drafts unlocks validation and saving
    v5_q4 = qwen_eagle3_v5_path(tmp_path, "4b-live-v1", "Q4_K_M")
    v4_q5 = qwen_eagle3_v4_path(tmp_path, "4b-live-v1", "Q5_K_M")
    v5_q4.parent.mkdir(parents=True, exist_ok=True)
    v5_q4.write_bytes(b"GGUF")
    v4_q5.write_bytes(b"GGUF")

    assert _request(session_vi, "save", base_draft) == {"ok": True, "message": "", "preset": "Singularity"}
    saved_sing = OCRSettings.load(tmp_path)
    assert saved_sing.preset == "Singularity"
    assert (saved_sing.qwen_model, saved_sing.qwen_quant, saved_sing.qwen_speculative) == ("4b-live-v1", "Q4_K_M", "eagle3_v5")
    assert applied.call_count == 1

    # Editing OCR det away from medium/medium switches preset to None (Custom) and saves cleanly
    assert _request(session_vi, "validate", base_draft | {"det": "small"}) == {"ok": True, "message": "", "preset": None}
    assert _request(session_vi, "save", base_draft | {"qwen_quant": "Q5_K_M", "qwen_speculative": "eagle3_v4"}) == {
        "ok": True, "message": "", "preset": "Singularity",
    }
    saved_v4 = OCRSettings.load(tmp_path)
    assert (saved_v4.qwen_quant, saved_v4.qwen_speculative) == ("Q5_K_M", "eagle3_v4")

    # Re-opening WebSettingsSession on saved Singularity reports ready drafts and boots cleanly
    reopened = WebSettingsSession(Mock(), tmp_path, saved_v4, "VI", applied)
    reopened_boot = _request(reopened, "bootstrap")
    assert reopened_boot["qwen_speculative_ready"]["eagle3_v5"]["Q4_K_M"] is True
    assert reopened_boot["qwen_speculative_ready"]["eagle3_v4"]["Q5_K_M"] is True

    # Switching flow away from direct normalizes Singularity eagle3_v5 back to standard none and saves
    pivot_session = WebSettingsSession(Mock(), tmp_path, OCRSettings(), "VI", applied)
    pivot_draft = base_draft | {"flow": "pivot", "det": "medium", "rec": "small", "qwen_speculative": "eagle3_v5"}
    assert _request(pivot_session, "validate", pivot_draft)["ok"] is True
    assert _request(pivot_session, "save", pivot_draft)["ok"] is True
    saved_pivot = OCRSettings.load(tmp_path)
    assert saved_pivot.flow == "pivot" and saved_pivot.det == "medium"
    assert saved_pivot.qwen_speculative == "none"

    # Also verify HTML JS wiring for 7th stop Singularity (Vision off, Q5_K_M hides v5, re-open preserves v4 without leaking to Ultra)
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)
    reopened_boot_json = json.dumps(reopened_boot)
    expected_missing = "Live EAGLE 3 v5"
    js_harness = f"""
const assert = require('assert');
const elements = new Map();
let labelButtons = [];
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 422, height: 42 }}; }},
    clientWidth: 422, clientHeight: 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}}, ellipse(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, clip(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
const validated = [];
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: true, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate(d) {{
    validated.push(d);
    if (d.flow === 'direct' && d.qwen_model === '4b-live-v1' && d.qwen_speculative === 'eagle3_v5') {{
      return {{ ok: false, message: '{expected_missing}', color: '#f9e2af', preset: d.det === 'medium' && d.rec === 'medium' ? 'Singularity' : null }};
    }}
    return {{ ok: true, message: '', preset: d.det === 'medium' && d.rec === 'medium' && d.flow === 'direct' && d.qwen_model === '4b-live-v1' ? 'Singularity' : null }};
  }},
  async save() {{ return {{ ok: true }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  assert.strictEqual(labelButtons.length, 7);
  assert.strictEqual(labelButtons[6].textContent, 'Singularity');

  // Enable vision on 4b first, then click Singularity -> vision must auto-uncheck and disable
  labelButtons[3].dispatch('click'); // Ultra (4b)
  await new Promise(r => setTimeout(r, 10));
  const vision = getEl('#qwen-vision');
  vision.checked = true;
  vision.dispatch('change');

  labelButtons[6].dispatch('click'); // Singularity
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(getEl('.xm-win').dataset.tier, 'singularity');
  assert.strictEqual(vision.checked, false);
  assert.strictEqual(vision.disabled, true);
  assert.strictEqual(getEl('#qwen-vision-hint').hidden, false);
  assert.strictEqual(getEl('#save').disabled, true);
  assert.ok(getEl('.xm-name').innerHTML.includes('Singularity'));
  assert.ok(getEl('.xm-model').innerHTML.includes('Singularity · Live Medium'));

  // On Q4_K_M: v5 is offered; switching to Q5_K_M removes v5 and clamps to eagle3_v4!
  const singSpec = getEl('#sing-speculative');
  const singQuant = getEl('#sing-quant');
  assert.deepStrictEqual(singSpec.options.map(o => o.value), ['none', 'eagle3_v4', 'eagle3_v5']);
  assert.strictEqual(singSpec.value, 'eagle3_v5');

  singQuant.value = 'Q5_K_M';
  singQuant.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.deepStrictEqual(singSpec.options.map(o => o.value), ['none', 'eagle3_v4']);
  assert.strictEqual(singSpec.value, 'eagle3_v4');
  assert.strictEqual(validated.at(-1).qwen_speculative, 'eagle3_v4');
  assert.strictEqual(getEl('#qwen-speculative-hint').hidden, true);
  assert.strictEqual(getEl('.xm-win').dataset.tier, 'singularity');
  assert.ok(getEl('.xm-name').innerHTML.includes('Singularity'));
  assert.ok(getEl('.xm-model').innerHTML.includes('Singularity · Live Medium · Q5_K_M · Live EAGLE 3 v4'));
  assert.strictEqual(getEl('#save').disabled, false);

  // Changing det marks Custom while keeping Singularity tier
  const detEl = getEl('#det');
  detEl.value = 'small';
  detEl.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(getEl('.xm-win').dataset.tier, 'singularity');
  assert.ok(getEl('.xm-name').innerHTML.includes('Tùy chỉnh'));

  // Switching flow to pivot jumps to stop 0 (base tier) and keeps Save enabled
  const flow = getEl('#flow');
  flow.value = 'pivot';
  flow.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(getEl('.xm-win').dataset.tier, 'base');
  assert.strictEqual(getEl('#save').disabled, false);
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_task1.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity Task 1 JS check failed:\n{res.stderr}"

    # Verify re-opening WebSettings on saved Singularity (Q5_K_M + eagle3_v4) keeps v4 and never leaks into standardSpeculative
    reopen_harness = js_harness.replace(
        f"async bootstrap() {{ return {boot_json}; }},",
        f"async bootstrap() {{ return {reopened_boot_json}; }},",
    ).split("(async () => {")[0] + """(async () => {
  await new Promise(r => setTimeout(r, 20));
  assert.strictEqual(getEl('.xm-win').dataset.tier, 'singularity');
  assert.strictEqual(getEl('#sing-quant').value, 'Q5_K_M');
  assert.deepStrictEqual(getEl('#sing-speculative').options.map(o => o.value), ['none', 'eagle3_v4']);
  assert.strictEqual(getEl('#sing-speculative').value, 'eagle3_v4');
  assert.strictEqual(getEl('#qwen-speculative').value, 'none', 'standard speculative must stay none, not eagle3_v4');
  labelButtons[3].dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(getEl('#qwen-speculative').value, 'none');
  assert.strictEqual(validated.at(-1).qwen_speculative, 'none');
})().catch(err => { console.error(err); process.exit(1); });
"""
    reopen_file = tmp_path / "web_settings_singularity_reopen.js"
    reopen_file.write_text(reopen_harness, encoding="utf-8")
    res_reopen = subprocess.run([node_bin, str(reopen_file)], capture_output=True, text=True, check=False)
    assert res_reopen.returncode == 0, f"Node Singularity reopen check failed:\n{res_reopen.stderr}"


def test_web_settings_singularity_three_phase_transition_and_abort_cleanup(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
const elements = new Map();
let labelButtons = [];
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(),
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ this[k] = v; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: 700 }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    clientWidth: id === '.xm-win' ? 482 : 422,
    clientHeight: id === '.xm-win' ? 700 : 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}}, arc(){{}}, ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, clip(){{}}, drawImage(){{}},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 25));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{
      rafCb = null;
      cb(nowMs);
    }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ rafCb = null; }};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: 'Singularity' }}; }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const dialogHtml = getEl('.xm-dialog').innerHTML;
  assert.ok(dialogHtml.includes('xm-cosmos-wrap'), 'missing .xm-cosmos-wrap');
  assert.ok(dialogHtml.includes('xm-bh'), 'missing .xm-bh');
  assert.ok(dialogHtml.includes('xm-shockwave'), 'missing .xm-shockwave');
  assert.strictEqual(labelButtons.length, 7);

  const win = getEl('.xm-win');
  const track = getEl('.xm-track');
  const cosmosWrap = getEl('.xm-cosmos-wrap');
  assert.strictEqual(win.dataset.animation, 'on');

  // Enter Singularity -> Phase 1 implode -> Hit-stop -> Phase 2 supernova -> Phase 3 divine
  labelButtons[6].dispatch('click');
  stepMs(120);
  assert.strictEqual(win.dataset.tier, 'singularity');
  assert.strictEqual(win.dataset.singularityPhase, 'implode');
  assert.ok(track.style.transform.includes('scaleY'), 'track should compress vertically in Phase 1: ' + track.style.transform);

  stepMs(170); // t = 290ms -> hitstop (260..320ms)
  assert.strictEqual(win.dataset.singularityPhase, 'hitstop');

  stepMs(160); // t = 450ms -> supernova (320..720ms)
  assert.strictEqual(win.dataset.singularityPhase, 'supernova');
  assert.ok(cosmosWrap.style.clipPath.startsWith('circle('), 'supernova should tear background with circle clip-path: ' + cosmosWrap.style.clipPath);

  stepMs(360); // t = 810ms -> divine steady state (>= 720ms)
  assert.strictEqual(win.dataset.singularityPhase, 'divine');
  assert.strictEqual(win.style.transform, '');
  assert.ok(cosmosWrap.style.clipPath === '' || cosmosWrap.style.clipPath === 'none');
  assert.strictEqual(String(cosmosWrap.style.opacity), '1');

  // Rapid mid-transition cancellation check: jump to 0, enter 6 for 150ms, then abort to 5 (Ultimate)
  labelButtons[0].dispatch('click');
  stepMs(300);
  assert.strictEqual(win.dataset.singularityPhase, 'off');

  labelButtons[6].dispatch('click');
  stepMs(150);
  assert.strictEqual(win.dataset.singularityPhase, 'implode');

  labelButtons[5].dispatch('click'); // Abort mid-implosion to Ultimate!
  stepMs(40);
  assert.strictEqual(win.dataset.tier, 'max');
  assert.ok(win.dataset.singularityPhase === 'off' || win.dataset.singularityPhase === 'fadeout');
  assert.strictEqual(win.style.transform, '');
  assert.ok(!track.style.transform.includes('scaleY(0.1'), 'track compression must be cleared on abort');
  assert.strictEqual(cosmosWrap.style.clipPath, '');
  stepMs(250);
  assert.strictEqual(win.dataset.singularityPhase, 'off');

  // Static mode (Animation off) check
  const animToggle = getEl('#animation-enabled');
  animToggle.checked = false;
  animToggle.dispatch('change');
  labelButtons[6].dispatch('click');
  assert.strictEqual(win.dataset.animation, 'off');
  assert.strictEqual(win.dataset.tier, 'singularity');
  assert.strictEqual(win.dataset.singularityPhase, 'off');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_task2.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity Task 2 JS check failed:\n{res.stderr}"


def test_web_settings_singularity_cosmic_destruction_cursor_pull_and_raf_cleanup(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
let cancelCount = 0;
const docListeners = new Map();
const elements = new Map();
let labelButtons = [];
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ this[k] = v; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: 720 }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    clientWidth: id === '.xm-win' ? 482 : 422,
    clientHeight: id === '.xm-win' ? 720 : 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, pointerId: 1, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}}, arc(){{}}, ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, clip(){{}}, drawImage(){{}},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#context' || key === '#history-turns' || key === '#post-translation-delay' || key === '#overlay-idle-timeout') {{
      el.tagName = 'INPUT';
      el.type = 'number';
    }} else if (key === '#qwen-temperature' || key === '#overlay-bg-opacity') {{
      el.tagName = 'INPUT';
      el.type = 'range';
    }} else if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 25));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{
      rafCb = null;
      cb(nowMs);
    }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ cancelCount += 1; rafCb = null; }};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener(type, fn) {{
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  }},
  dispatch(type) {{
    for (const fn of docListeners.get(type) || []) fn();
  }},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: 'Singularity' }}; }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const win = getEl('.xm-win');
  const slider = getEl('.xm-slider');
  const contextInput = getEl('#context');
  const tempRange = getEl('#qwen-temperature');

  // 1. Enter Singularity and reach divine steady state
  labelButtons[6].dispatch('click');
  stepMs(820);
  assert.strictEqual(win.dataset.singularityPhase, 'divine');
  assert.strictEqual(typeof win._singularityDiag, 'function', 'missing win._singularityDiag');

  let diag = win._singularityDiag();
  assert.ok(diag.bodies.length >= 3, 'expected >= 3 floating celestial bodies');
  assert.strictEqual(diag.stardustCount, 56);
  assert.ok(diag.bodies.every(b => b.state === 'idle'));

  // 2. Gravity Cursor trail check near slider black hole
  win.dispatch('pointermove', {{ clientX: diag.bhX - 90, clientY: diag.bhY + 40 }});
  stepMs(40);
  diag = win._singularityDiag();
  assert.ok(diag.cursorParticles > 0, 'expected Gravity Cursor stardust motes when moving near Black Hole');

  // 3a. Suppression check while typing in number input (#context focused)
  const targetBody = diag.bodies[0];
  document.activeElement = contextInput;
  win.dispatch('pointermove', {{ clientX: targetBody.x, clientY: targetBody.y }});
  stepMs(50);
  assert.strictEqual(win._singularityDiag().bodies[0].state, 'idle', 'must not detonate planet while typing in input');
  document.activeElement = null;

  // 3b. Suppression check while dragging range input or main slider
  win.dispatch('pointerdown', {{ target: tempRange, clientX: 200, clientY: 400 }});
  win.dispatch('pointermove', {{ target: tempRange, clientX: targetBody.x, clientY: targetBody.y }});
  stepMs(50);
  assert.strictEqual(win._singularityDiag().bodies[0].state, 'idle', 'must not detonate planet while dragging range slider');
  win.dispatch('pointerup', {{ target: tempRange }});

  slider.dispatch('pointerdown', {{ clientX: 438, clientY: 90 }});
  win.dispatch('pointermove', {{ clientX: targetBody.x, clientY: targetBody.y }});
  stepMs(50);
  assert.strictEqual(win.dataset.tier, 'singularity');
  assert.strictEqual(win._singularityDiag().bodies[0].state, 'idle', 'must not detonate planet while dragging preset slider');
  slider.dispatch('pointerup', {{}});

  // 4. Touch of Destruction 4-stage chain: crack (0..100ms) -> shatter & local shockwave (100..400ms) -> absorb into BH -> 6-8s cooldown
  const bodyNow = win._singularityDiag().bodies[0];
  win.dispatch('pointermove', {{ clientX: bodyNow.x, clientY: bodyNow.y }});
  stepMs(50);
  diag = win._singularityDiag();
  assert.strictEqual(diag.bodies[0].state, 'crack', 'expected Step 1 tidal magma cracking at 50ms');

  stepMs(170); // 220ms total -> shattered into meteor fragments + local shockwave
  diag = win._singularityDiag();
  assert.ok(diag.bodies[0].state === 'shatter' || diag.bodies[0].state === 'absorb', 'expected shatter/absorb at 220ms, got ' + diag.bodies[0].state);
  assert.ok(diag.activeShockwaves >= 1, 'expected local shockwave ripple');
  assert.ok(diag.activeFragments > 0, 'expected fiery meteor fragments');

  stepMs(2100); // > 2.3s total -> fragments sucked into Black Hole & body enters calm 6-8s cooldown
  diag = win._singularityDiag();
  assert.strictEqual(diag.activeFragments, 0, 'all fragments should be swallowed by Black Hole');
  assert.strictEqual(diag.bodies[0].state, 'cooldown', 'expected calm respawn cooldown');
  assert.ok(diag.bodies[0].respawnMs >= 5000, 'expected >= 5s remaining cooldown before respawn, got ' + diag.bodies[0].respawnMs);

  // 5. Zero-GPU shutdown check when Animation toggled off and when document hidden
  const prevCancels = cancelCount;
  const animToggle = getEl('#animation-enabled');
  animToggle.checked = false;
  animToggle.dispatch('change');
  assert.ok(cancelCount > prevCancels, 'expected cancelAnimationFrame on animation disable');
  assert.strictEqual(rafCb, null, 'must have zero scheduled RAF when animation is off');

  animToggle.checked = true;
  animToggle.dispatch('change');
  assert.ok(rafCb !== null, 'RAF resumes when animation re-enabled');
  document.hidden = true;
  document.dispatch('visibilitychange');
  assert.strictEqual(rafCb, null, 'must have zero scheduled RAF when window/tab hidden');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_task3.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity Task 3 JS check failed:\n{res.stderr}"


def test_web_settings_singularity_review_fixes_crystals_nebula_pad_lanes_range_abort_and_standalone(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    # Assert CSS unclips .xm-bh horizontally & vertically for wide spiral vortex + diagonal plasma jets
    assert "left: -84px;" in html and "calc(100% + 168px)" in html and "height: 228px;" in html

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
const winListeners = new Map();
const elements = new Map();
let labelButtons = [];
const drawImageCalls = [];
const bhArcXs = [];
let winHeight = 1280; // Tall expanded Advanced window (> 760px)
const resizeCallbacks = [];

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const props = {{}};
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ props[k] = v; this[k] = v; }},
      getPropertyValue(k) {{ return props[k] ?? ''; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: winHeight }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    get clientWidth() {{ return id === '.xm-win' ? 482 : 422; }},
    get clientHeight() {{ return id === '.xm-win' ? winHeight : 42; }},
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, pointerId: 1, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}},
        arc(x, y, r) {{ if (id === '.xm-bh' && Math.abs(r - 9.2) < 0.1) bhArcXs.push(x); }},
        ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, clip(){{}},
        drawImage(_img, dx, dy, dw, dh) {{ if (id === '.xm-cosmos') drawImageCalls.push({{ dx, dy, dw, dh }}); }},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#qwen-temperature') {{ el.tagName = 'INPUT'; el.type = 'range'; }}
    else if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 20));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{ rafCb = null; cb(nowMs); }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ rafCb = null; }};
global.ResizeObserver = class {{
  constructor(cb) {{ resizeCallbacks.push(cb); }}
  observe() {{}}
}};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate(d) {{
    if (d.flow === 'direct' && d.qwen_model === '4b-live-v1') return {{ ok: false, message: 'Preview', color: '#f9e2af' }};
    return {{ ok: true, message: '' }};
  }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{
  pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}),
  addEventListener(type, fn) {{
    if (!winListeners.has(type)) winListeners.set(type, []);
    winListeners.get(type).push(fn);
  }},
  dispatch(type) {{
    for (const fn of winListeners.get(type) || []) fn({{}});
  }},
}};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const win = getEl('.xm-win');
  const box = getEl('.xm-box');
  const cosmosWrap = getEl('.xm-cosmos-wrap');
  const bhCanvas = getEl('.xm-bh');

  // Fix 1: Extreme crystals restore after visiting Singularity (6 -> 4 and 6 -> 5 -> 4)
  labelButtons[6].dispatch('click');
  stepMs(820);
  assert.strictEqual(Number(box.style['--crys']), 0);
  labelButtons[4].dispatch('click'); // 6 -> 4 (Extreme)
  stepMs(320);
  assert.ok(Number(box.style['--crys']) > 0.95, 'Extreme crystals must restore after leaving Singularity (6->4), got ' + box.style['--crys']);

  labelButtons[6].dispatch('click');
  stepMs(820);
  labelButtons[5].dispatch('click'); // 6 -> 5 (Ultimate)
  stepMs(200);
  labelButtons[4].dispatch('click'); // 5 -> 4 (Extreme)
  stepMs(320);
  assert.ok(Number(box.style['--crys']) > 0.95, 'Extreme crystals must restore on 6->5->4, got ' + box.style['--crys']);

  // Fix 2 & 3: Deep Nebula covers full tall window (1280px > 760px) & .xm-bh has BH_PAD=84 so stop 6 spiral vortex has >= 90px right margin
  drawImageCalls.length = 0;
  bhArcXs.length = 0;
  labelButtons[6].dispatch('click');
  stepMs(820);
  const maxDrawnY = Math.max(...drawImageCalls.map(c => c.dy + c.dh));
  assert.ok(maxDrawnY >= 1280, 'Deep Nebula must cover tall 1280px expanded Advanced window, maxDrawnY=' + maxDrawnY);
  const lastBhX = bhArcXs.at(-1);
  assert.ok(bhCanvas.width - lastBhX >= 90, 'Black hole center needs >= 90px right buffer for unclipped spiral vortex, got ' + (bhCanvas.width - lastBhX));

  // Fix 4: Resizing down to min_size height (410px) must not flip lower body vy every frame
  winHeight = 410;
  resizeCallbacks.forEach(cb => cb());
  const ys = [];
  for (let i = 0; i < 6; i++) {{
    stepMs(20);
    ys.push(win._singularityDiag().bodies[2].y);
  }}
  const deltas = ys.slice(1).map((y, i) => y - ys[i]);
  const signFlips = deltas.slice(1).filter((d, i) => d * deltas[i] < -1e-6).length;
  assert.ok(signFlips <= 1, 'Lower celestial body must not jitter/flip velocity every frame at 410px height: ' + JSON.stringify(ys));
  winHeight = 720;
  resizeCallbacks.forEach(cb => cb());

  // Fix 5: Releasing a range slider outside .xm-win (on global window) clears rangeDragging so planet hover works
  const tempRange = getEl('#qwen-temperature');
  win.dispatch('pointerdown', {{ target: tempRange, clientX: 100, clientY: 300 }});
  window.dispatch('pointerup'); // Released outside .xm-win!
  const b0 = win._singularityDiag().bodies[0];
  win.dispatch('pointermove', {{ clientX: b0.x, clientY: b0.y }});
  stepMs(40);
  assert.strictEqual(win._singularityDiag().bodies[0].state, 'crack', 'window pointerup must clear rangeDragging latch');

  // Fix 6a: Abort mid-hitstop (290ms) AND mid-supernova (450ms when circle clip-path & shake are active)
  labelButtons[0].dispatch('click');
  stepMs(280);
  labelButtons[6].dispatch('click');
  stepMs(290);
  assert.strictEqual(win.dataset.singularityPhase, 'hitstop');
  labelButtons[2].dispatch('click');
  assert.strictEqual(win.style.transform, '');
  assert.strictEqual(cosmosWrap.style.clipPath, '');

  stepMs(280);
  labelButtons[6].dispatch('click');
  stepMs(450);
  assert.strictEqual(win.dataset.singularityPhase, 'supernova');
  assert.ok(cosmosWrap.style.clipPath.startsWith('circle('));
  labelButtons[5].dispatch('click'); // Abort mid-supernova!
  assert.strictEqual(win.style.transform, '');
  assert.strictEqual(cosmosWrap.style.clipPath, '');

  // Fix 6b: Editing det on Singularity keeps tier 'singularity' + Custom, switching flow to 'nllb-vinai' jumps to Medium (index 1)
  stepMs(280);
  labelButtons[6].dispatch('click');
  stepMs(820);
  const det = getEl('#det');
  det.value = 'small';
  det.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(win.dataset.tier, 'singularity');
  assert.ok(getEl('.xm-name').innerHTML.includes('Tùy chỉnh'));

  const flow = getEl('#flow');
  flow.value = 'nllb-vinai';
  flow.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(win.dataset.tier, 'base');
  assert.strictEqual(getEl('#xm-slider-idx') ? 1 : Number(getEl('.xm-slider')['attr_aria-valuenow']), 1);

  // Fix 6c: Switching #settings-interface to 'minimal' stops RAF
  const iface = getEl('#settings-interface');
  iface.value = 'minimal';
  iface.dispatch('change');
  assert.strictEqual(rafCb, null, 'minimal interface must stop RAF scheduling');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_review_fixes.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity review fixes check failed:\n{res.stderr}"

    # Fix 7: Standalone file:// open without window.pywebview un-inerts dialog and activates 7-stop preview
    standalone_js = f"""
const assert = require('assert');
const elements = new Map();
let labelButtons = [];
function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), type: '', inert: true,
    style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ value: 'medium', textContent: 'PP-OCRv6 Medium' }}, {{ value: 'direct', textContent: 'Direct' }}, {{ value: 'nllb-vinai', textContent: 'NLLB' }}],
    selectedOptions: [{{ textContent: 'PP-OCRv6 Medium' }}],
    classList: {{ toggle() {{}} }}, setAttribute() {{}}, removeAttribute(k) {{ if (k === 'inert') el.inert = false; }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }}, getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 422, height: 42 }}; }},
    clientWidth: 422, clientHeight: 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }}, add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{ if (!listeners.has(type)) listeners.set(type, []); listeners.get(type).push(fn); }},
    dispatch(type, extra={{}}) {{ for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, preventDefault() {{}}, ...extra }}); }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}}, ellipse(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(s) {{ const k = s.replace(/ span$/, '').replace(/ i$/, ''); if (!elements.has(k)) elements.set(k, makeEl(k)); return elements.get(k); }}
global.location = {{ protocol: 'file:' }};
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
global.window = {{ devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
assert.strictEqual(getEl('.xm-win').inert, false, 'file:// standalone open must un-inert .xm-win');
labelButtons[6].dispatch('click');
assert.strictEqual(getEl('.xm-win').dataset.tier, 'singularity');
assert.strictEqual(getEl('#singularity-deck').hidden, false, 'standalone Singularity must show #singularity-deck');
assert.ok(getEl('.xm-model').innerHTML.includes('Singularity · Live Medium'));
"""
    standalone_file = tmp_path / "web_settings_standalone_file.js"
    standalone_file.write_text(standalone_js, encoding="utf-8")
    res2 = subprocess.run([node_bin, str(standalone_file)], capture_output=True, text=True, check=False)
    assert res2.returncode == 0, f"Node standalone file:// check failed:\n{res2.stderr}"


def test_web_settings_singularity_v2_random_nebula_vortex_and_five_energy_modes(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
const elements = new Map();
let labelButtons = [];
const bhStrokeCounts = {{ total: 0 }};

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ this[k] = v; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: 760 }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    clientWidth: id === '.xm-win' ? 482 : 422,
    clientHeight: id === '.xm-win' ? 760 : 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, pointerId: 1, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}}, arc(){{}}, ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}},
        stroke() {{ if (id === '.xm-bh') bhStrokeCounts.total += 1; }},
        clip(){{}}, drawImage(){{}}, setLineDash(){{}},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 25));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{ rafCb = null; cb(nowMs); }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ rafCb = null; }};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: 'Singularity' }}; }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const win = getEl('.xm-win');
  const VALID_MODES = ['dark_lightning', 'magma_collision', 'glass_rain', 'quasar_surge', 'dimensional_rift', 'vacuum_decay'];
  const VALID_PALETTES = ['carina_crimson', 'celestial_rift', 'cosmic_cliffs', 'amethyst_gold'];

  // 1. Enter Singularity repeatedly -> verify randomized nebula clusters (positions & palettes) and non-repeating 1-of-5 mode roll
  const seenModes = [];
  const clusterSnapshots = [];
  for (let round = 0; round < 4; round++) {{
    labelButtons[5].dispatch('click');
    stepMs(260);
    labelButtons[6].dispatch('click');
    stepMs(820);
    const d = win._singularityDiag();
    assert.ok(VALID_MODES.includes(d.energyMode), 'invalid energyMode: ' + d.energyMode);
    if (seenModes.length > 0) {{
      assert.notStrictEqual(d.energyMode, seenModes.at(-1), 'consecutive Singularity entries must not repeat the exact same energy mode');
    }}
    seenModes.push(d.energyMode);
    assert.ok(Array.isArray(d.nebulaClusters) && d.nebulaClusters.length >= 4, 'expected >= 4 randomized nebula clusters');
    for (const cl of d.nebulaClusters) {{
      assert.ok(VALID_PALETTES.includes(cl.palette), 'unexpected nebula palette: ' + cl.palette);
    }}
    clusterSnapshots.push(JSON.stringify(d.nebulaClusters.map(c => [Math.round(c.x), Math.round(c.y), c.palette])));
  }}
  assert.ok(new Set(clusterSnapshots).size >= 3, 'nebula cluster positions/palettes must randomize across appearances');
  assert.ok(bhStrokeCounts.total > 40, 'spiral vortex black hole + helical jets must draw rich spiral & plasma strokes');

  // 2. Deterministically verify ALL 5 high-impact energy modes via win._setSingularityMode
  assert.strictEqual(typeof win._setSingularityMode, 'function', 'missing win._setSingularityMode');

  // Mode 1: dark_lightning
  win._setSingularityMode('dark_lightning');
  stepMs(350);
  let m = win._singularityDiag().modeMetrics;
  assert.ok(m.lightningBolts > 0, 'dark_lightning must spawn branching void lightning bolts, got ' + JSON.stringify(m));

  // Mode 2: magma_collision
  win._setSingularityMode('magma_collision');
  stepMs(900);
  m = win._singularityDiag().modeMetrics;
  assert.ok(m.magmaNodes > 0, 'magma_collision must trigger planetary collision and TDE magma stream, got ' + JSON.stringify(m));

  // Mode 3: glass_rain
  win._setSingularityMode('glass_rain');
  stepMs(400);
  m = win._singularityDiag().modeMetrics;
  assert.ok(m.glassShards >= 36, 'glass_rain must run >= 36 polygonal glass shards, got ' + JSON.stringify(m));

  // Mode 4: quasar_surge
  win._setSingularityMode('quasar_surge');
  stepMs(1100);
  m = win._singularityDiag().modeMetrics;
  assert.ok(m.jetProjectiles > 0 && m.surgeEvents >= 1, 'quasar_surge must erupt magnetar pulse and fire jet projectiles, got ' + JSON.stringify(m));

  // Mode 5: dimensional_rift
  win._setSingularityMode('dimensional_rift');
  stepMs(450);
  m = win._singularityDiag().modeMetrics;
  assert.ok(m.activeRifts >= 1, 'dimensional_rift must tear open jagged spacetime rifts, got ' + JSON.stringify(m));

  // 3. Turning Animation off cleanly shuts down RAF
  const animToggle = getEl('#animation-enabled');
  animToggle.checked = false;
  animToggle.dispatch('change');
  assert.strictEqual(rafCb, null, 'Animation off must stop RAF');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_v2.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity v2 check failed:\n{res.stderr}"


def test_web_settings_singularity_v3_intros_and_vacuum_decay(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
const elements = new Map();
let labelButtons = [];

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const props = {{}};
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ props[k] = v; this[k] = v; }},
      getPropertyValue(k) {{ return props[k] ?? ''; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: 760 }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    clientWidth: id === '.xm-win' ? 482 : 422,
    clientHeight: id === '.xm-win' ? 760 : 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, pointerId: 1, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}}, arc(){{}}, ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}},
        clip(){{}}, drawImage(){{}}, setLineDash(){{}},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 20));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{ rafCb = null; cb(nowMs); }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ rafCb = null; }};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: 'Singularity' }}; }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const win = getEl('.xm-win');
  const cosmosWrap = getEl('.xm-cosmos-wrap');
  const VALID_INTROS = ['supernova', 'binary_merger', 'false_vacuum'];
  const VALID_PALETTES = ['carina_crimson', 'celestial_rift', 'cosmic_cliffs', 'amethyst_gold'];

  // 1. Consecutive Singularity entries roll across 3 intros without immediate repeat
  const seenIntros = [];
  for (let i = 0; i < 4; i++) {{
    labelButtons[5].dispatch('click');
    stepMs(260);
    labelButtons[6].dispatch('click');
    stepMs(820);
    const d = win._singularityDiag();
    assert.ok(VALID_INTROS.includes(d.introStyle), 'unexpected introStyle: ' + d.introStyle);
    assert.strictEqual(win.dataset.singularityIntro, d.introStyle);
    if (seenIntros.length > 0) {{
      assert.notStrictEqual(d.introStyle, seenIntros.at(-1), 'consecutive entries must not repeat exact intro style');
    }}
    seenIntros.push(d.introStyle);
  }}

  // 2. Binary Black Hole Merger intro (#3)
  assert.strictEqual(typeof win._setSingularityIntro, 'function', 'missing win._setSingularityIntro');
  labelButtons[5].dispatch('click');
  stepMs(260);
  win._setSingularityIntro('binary_merger');
  labelButtons[6].dispatch('click');
  stepMs(100);
  const sepEarly = win._singularityDiag().introMetrics.binarySep;
  assert.ok(sepEarly > 30, 'binary merger must start with two separated black holes, got ' + sepEarly);
  stepMs(130); // 230ms (still in implode)
  const sepLate = win._singularityDiag().introMetrics.binarySep;
  assert.ok(sepLate < sepEarly, 'binary black holes must spiral closer together: ' + sepEarly + ' -> ' + sepLate);
  stepMs(210); // 440ms (supernova / merger wave)
  let dBin = win._singularityDiag();
  assert.strictEqual(win.dataset.singularityPhase, 'supernova');
  assert.ok(dBin.introMetrics.gravWaves >= 1, 'merger must emit gravitational wave rings, got ' + JSON.stringify(dBin.introMetrics));
  assert.ok(cosmosWrap.style.clipPath.startsWith('circle('), 'binary_merger must preserve circle clipPath expansion');
  assert.notStrictEqual(win.style['--gv-wave'], '0px', 'merger gravitational waves must pulse --gv-wave');
  stepMs(420); // divine
  assert.strictEqual(win.dataset.singularityPhase, 'divine');
  assert.strictEqual(win.style.transform, '');
  assert.strictEqual(win.style['--gv-wave'], '0px');

  // Mid-binary-merger abort clears transform, clipPath, and --gv-wave
  labelButtons[5].dispatch('click');
  stepMs(260);
  win._setSingularityIntro('binary_merger');
  labelButtons[6].dispatch('click');
  stepMs(440);
  labelButtons[0].dispatch('click');
  assert.strictEqual(win.style.transform, '');
  assert.strictEqual(cosmosWrap.style.clipPath, '');
  assert.strictEqual(win.style['--gv-wave'], '0px');

  // 3. False Vacuum Parallel Universe intro (#5)
  stepMs(260);
  labelButtons[6].dispatch('click');
  stepMs(820);
  const prevPalette = win._singularityDiag().nebulaClusters[0].palette;
  labelButtons[5].dispatch('click');
  stepMs(260);
  win._setSingularityIntro('false_vacuum');
  labelButtons[6].dispatch('click');
  stepMs(460); // supernova rift open
  const dFv = win._singularityDiag();
  assert.strictEqual(win.dataset.singularityPhase, 'supernova');
  assert.ok(dFv.introMetrics.riftOpen > 0.2, 'false_vacuum must pry open a giant diagonal rift, got ' + JSON.stringify(dFv.introMetrics));
  assert.ok(VALID_PALETTES.includes(dFv.introMetrics.parallelPalette), 'invalid parallelPalette: ' + dFv.introMetrics.parallelPalette);
  assert.notStrictEqual(dFv.introMetrics.parallelPalette, prevPalette, 'parallel universe must use a distinct dominant palette');
  assert.ok(cosmosWrap.style.clipPath.startsWith('circle('));
  stepMs(400); // divine -> adopts new parallel universe
  assert.strictEqual(win.dataset.singularityPhase, 'divine');
  assert.strictEqual(win._singularityDiag().nebulaClusters[0].palette, dFv.introMetrics.parallelPalette);

  // 4. Vacuum Decay mode (#2, 6th energy mode)
  win._setSingularityMode('vacuum_decay');
  stepMs(1050);
  let dm = win._singularityDiag().modeMetrics;
  assert.ok(dm.decayBubbles >= 1, 'vacuum_decay must expand a phase-transition bubble, got ' + JSON.stringify(dm));
  assert.strictEqual(win.dataset.vacuumPhase, 'shifted', 'vacuum_decay must temporarily shift universe palette');
  assert.ok(dm.decayDisintegrated >= 1, 'expanding vacuum bubble must disintegrate crossed celestial bodies, got ' + JSON.stringify(dm));

  stepMs(2400); // reforms cosmos after temporary shift
  assert.strictEqual(win.dataset.vacuumPhase, 'idle', 'vacuum_decay must smoothly reform cosmos after hold');

  // Mid-decay abort clears vacuumPhase and --decay-tint cleanly
  win._setSingularityMode('vacuum_decay');
  stepMs(1050);
  assert.strictEqual(win.dataset.vacuumPhase, 'shifted');
  labelButtons[5].dispatch('click');
  assert.strictEqual(win.dataset.vacuumPhase, 'idle', 'leaving Singularity mid-decay must clear vacuumPhase');
  assert.strictEqual(win.style['--decay-tint'], '', 'leaving Singularity mid-decay must clear --decay-tint');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_v3_intros_decay.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity v3 intros/decay check failed:\n{res.stderr}"


def test_web_settings_singularity_v3_horizon_hypernova_and_time_reversal(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
const elements = new Map();
let labelButtons = [];
let reducedMotionFlag = false;

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const props = {{}};
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ props[k] = v; this[k] = v; }},
      getPropertyValue(k) {{ return props[k] ?? ''; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: 760 }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    clientWidth: id === '.xm-win' ? 482 : 422,
    clientHeight: id === '.xm-win' ? 760 : 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, pointerId: 1, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}}, arc(){{}}, ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}},
        clip(){{}}, drawImage(){{}}, setLineDash(){{}},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#context') {{ el.tagName = 'INPUT'; el.type = 'number'; }}
    else if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 20));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{ rafCb = null; cb(nowMs); }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ rafCb = null; }};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: 'Singularity' }}; }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{
  pywebview: {{ api }}, devicePixelRatio: 1,
  matchMedia: () => ({{ matches: reducedMotionFlag }}),
  addEventListener() {{}},
}};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const win = getEl('.xm-win');
  const contextInput = getEl('#context');

  // Enter Singularity & lock mode to dark_lightning so vacuum_decay does not clear planets mid-test
  labelButtons[6].dispatch('click');
  stepMs(820);
  win._setSingularityMode('dark_lightning');
  assert.strictEqual(win.dataset.singularityPhase, 'divine');
  assert.strictEqual(typeof win._triggerSingularityEvent, 'function', 'missing win._triggerSingularityEvent');

  // 1. Event Horizon Gravitational Lensing (#1)
  let d = win._singularityDiag();
  win.dispatch('pointermove', {{ clientX: d.bhX - 20, clientY: d.bhY + 6 }});
  stepMs(220);
  d = win._singularityDiag();
  assert.ok(d.eventHorizon && d.eventHorizon.factor > 0.5, 'cursor near BH must raise eventHorizon.factor, got ' + JSON.stringify(d.eventHorizon));
  assert.ok(d.eventHorizon.lensedArcs > 0, 'stars behind BH must curve into Einstein arcs');
  assert.ok(d.eventHorizon.warpedLabels >= 1, 'nearby slider labels must subtly bend toward horizon');
  assert.ok(labelButtons[6].style.transform && labelButtons[6].style.transform.length > 0, 'Singularity label should curve subtly near cursor');

  // Reduced motion disables label transform cleanly
  reducedMotionFlag = true;
  stepMs(120);
  assert.strictEqual(labelButtons[6].style.transform, '', 'prefers-reduced-motion must clear label bending');
  reducedMotionFlag = false;
  stepMs(120);

  // Moving cursor far away returns everything smoothly to normal
  win.dispatch('pointermove', {{ clientX: 40, clientY: 640 }});
  stepMs(500);
  d = win._singularityDiag();
  assert.ok(d.eventHorizon.factor < 0.05, 'moving far away must relax lensing factor, got ' + d.eventHorizon.factor);
  assert.strictEqual(labelButtons[6].style.transform, '', 'labels must restore cleanly when cursor leaves horizon');

  // 2. Hypernova Easter Egg (#6) on red_dwarf
  const redDwarf = win._singularityDiag().bodies.find(b => b.type === 'red_dwarf');
  assert.ok(redDwarf, 'expected a red_dwarf celestial body');
  // Typing suppresses natural hover detonation
  document.activeElement = contextInput;
  win.dispatch('pointermove', {{ clientX: redDwarf.x, clientY: redDwarf.y }});
  stepMs(60);
  assert.strictEqual(win._singularityDiag().bodies[redDwarf.idx].state, 'idle', 'typing must suppress hover detonation');
  document.activeElement = null;

  // Deterministic trigger for Hypernova full 3-stage lifecycle
  win._triggerSingularityEvent('hypernova', redDwarf.idx);
  stepMs(120);
  assert.strictEqual(win._singularityDiag().bodies[redDwarf.idx].state, 'hyper_collapse', 'expected hyper_collapse stage');
  stepMs(240); // 360ms -> hyper_burst with twin beams & permanent nebula remnant stamp
  d = win._singularityDiag();
  assert.strictEqual(d.bodies[redDwarf.idx].state, 'hyper_burst', 'expected hyper_burst stage, got ' + d.bodies[redDwarf.idx].state);
  assert.ok(d.hypernova.activeBeams >= 1, 'hypernova burst must fire symmetrical twin beams');
  assert.ok(d.hypernova.remnantStamps >= 1, 'hypernova must stamp a new nebula remnant onto background');
  stepMs(550); // 910ms -> temporary mini black hole active
  d = win._singularityDiag();
  assert.ok(d.hypernova.miniBlackHoles >= 1, 'hypernova must spawn a temporary mini black hole, got ' + JSON.stringify(d.hypernova));
  stepMs(3600); // mini black hole evaporates cleanly
  d = win._singularityDiag();
  assert.strictEqual(d.hypernova.miniBlackHoles, 0, 'temporary mini black hole must evaporate cleanly');

  // 3. Time Reversal (#4) after destroying 4 celestial bodies
  // Ensure all 4 bodies are idle first by re-entering Singularity cleanly
  labelButtons[5].dispatch('click');
  stepMs(260);
  labelButtons[6].dispatch('click');
  stepMs(820);
  win._setSingularityMode('dark_lightning');
  for (let i = 0; i < 4; i++) {{
    const bi = win._singularityDiag().bodies[i];
    if (bi.state === 'idle') {{
      win.dispatch('pointermove', {{ clientX: bi.x, clientY: bi.y }});
      stepMs(130); // transitions crack (100ms) -> shatter -> increments destructionCount
    }}
  }}
  d = win._singularityDiag();
  assert.strictEqual(d.timeReversal.phase, 'freeze', 'destroying 4 bodies must trigger Time Reversal freeze, got ' + JSON.stringify(d.timeReversal));
  assert.strictEqual(win.dataset.timeReversal, 'active', 'Time Reversal must enable monochrome dataset state');

  // Verify stardust/particles stay frozen during freeze phase
  stepMs(380); // now inside rewind phase (240..1480ms)
  d = win._singularityDiag();
  assert.strictEqual(d.timeReversal.phase, 'rewind', 'expected rewind phase, got ' + d.timeReversal.phase);
  assert.ok(d.timeReversal.rewindFragments > 0, 'rewind must eject fragments backwards out of Black Hole');
  assert.ok(d.timeReversal.reverseWaves >= 1, 'rewind must contract reverse shockwaves back to blast origins');

  stepMs(1500); // past 1750ms -> color restored & planets reassembled into idle
  d = win._singularityDiag();
  assert.strictEqual(d.timeReversal.phase, 'off', 'Time Reversal must complete cleanly');
  assert.strictEqual(win.dataset.timeReversal, 'off', 'monochrome state must clear after Time Reversal');
  assert.strictEqual(d.timeReversal.destructionCount, 0, 'destructionCount must reset after rewind');
  assert.ok(d.bodies.every(b => b.state === 'idle'), 'all destroyed planets must reassemble to idle');

  // 4. Mid-Time-Reversal & Event Horizon abort clears everything cleanly
  win._triggerSingularityEvent('time_reversal');
  win.dispatch('pointermove', {{ clientX: d.bhX - 18, clientY: d.bhY + 4 }});
  stepMs(100);
  assert.strictEqual(win.dataset.timeReversal, 'active');
  labelButtons[0].dispatch('click');
  assert.strictEqual(win.dataset.timeReversal, 'off', 'leaving Singularity mid-Time-Reversal must clear monochrome state');
  assert.strictEqual(labelButtons[6].style.transform, '', 'leaving Singularity must clear Event Horizon label transforms');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_v3_interactive.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity v3 interactive check failed:\n{res.stderr}"


def test_web_settings_singularity_v3_cosmic_evolution_and_bh_growth(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
const elements = new Map();
let labelButtons = [];

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const props = {{}};
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ props[k] = v; this[k] = v; }},
      getPropertyValue(k) {{ return props[k] ?? ''; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: 760 }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    clientWidth: id === '.xm-win' ? 482 : 422,
    clientHeight: id === '.xm-win' ? 760 : 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, pointerId: 1, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}}, arc(){{}}, ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}},
        clip(){{}}, drawImage(){{}}, setLineDash(){{}},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 50));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{ rafCb = null; cb(nowMs); }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ rafCb = null; }};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: 'Singularity' }}; }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const win = getEl('.xm-win');

  // 1. Enter Singularity & simulate ~14s of live cosmic evolution in Settings
  labelButtons[6].dispatch('click');
  stepMs(820);
  win._setSingularityMode('dark_lightning');
  assert.strictEqual(win.dataset.singularityPhase, 'divine');

  for (let s = 0; s < 70; s++) stepMs(200); // 14s simulated time
  let d = win._singularityDiag();
  assert.ok(d.evolution, 'missing diag.evolution metrics');
  assert.ok(d.evolution.stagesSeen.includes('nebula_knot'), 'evolution must pass through nebula_knot dust accretion');
  assert.ok(d.evolution.stagesSeen.includes('young_star'), 'evolution must ignite young_star with orbiting protoplanets');
  assert.ok(d.evolution.stagesSeen.includes('aging_star'), 'evolution must age star toward crimson giant before nebula birth');
  assert.ok(d.evolution.protoplanetsSeen >= 1, 'young_star must condense orbiting protoplanets');
  assert.ok(d.evolution.nebulaeBorn >= 1, 'aging star must burst and birth a new nebula on background, got ' + JSON.stringify(d.evolution));

  // 2. Feeding the Black Hole with shattered fragments raises bhMass & scales vortex
  const b0 = d.bodies[0];
  win.dispatch('pointermove', {{ clientX: b0.x, clientY: b0.y }});
  stepMs(1600);
  d = win._singularityDiag();
  assert.ok(d.evolution.bhMass > 0.05, 'absorbing matter must grow Black Hole bhMass, got ' + d.evolution.bhMass);
  assert.ok(d.evolution.vortexScale > 1.0, 'growing bhMass must amplify Black Hole vortexScale, got ' + d.evolution.vortexScale);

  // 3. Turning Animation off cleanly shuts down RAF
  const animToggle = getEl('#animation-enabled');
  animToggle.checked = false;
  animToggle.dispatch('change');
  assert.strictEqual(rafCb, null, 'Animation off must stop RAF');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_v3_evolution.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity v3 evolution check failed:\n{res.stderr}"


def test_web_settings_singularity_v3_review_fixes(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(settings_interface="advanced", animation_enabled=True),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    node_bin = shutil.which("node")
    assert node_bin is not None
    raw_html = (Path(__file__).resolve().parents[2] / "frontend" / "settings" / "web_settings.html").read_text(encoding="utf-8")
    # Important #5: :not(:last-child) must not strip transform transition from Extreme/Ultimate labels
    assert "transition: opacity 180ms ease, color 180ms ease;" not in raw_html

    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
let nowMs = 0;
let rafCb = null;
let rafId = 1;
const elements = new Map();
let labelButtons = [];
const stampArcYs = [];

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const props = {{}};
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{
      transform: '', transformOrigin: '', clipPath: '', opacity: '', width: '', background: '', borderColor: '',
      setProperty(k, v) {{ props[k] = v; this[k] = v; }},
      getPropertyValue(k) {{ return props[k] ?? ''; }},
    }},
    dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ textContent: 'A' }}, {{ textContent: 'B' }}, {{ textContent: 'C' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{
      if (id === '.xm-win') return {{ left: 0, top: 0, width: 482, height: 1280 }};
      return {{ left: 30, top: 72, width: 422, height: 42 }};
    }},
    clientWidth: id === '.xm-win' ? 482 : 422,
    clientHeight: id === '.xm-win' ? 1280 : 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, pointerId: 1, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{
        scale(){{}}, clearRect(){{}}, fillRect(){{}}, strokeRect(){{}},
        createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}},
        beginPath(){{}},
        arc(x, y, r) {{ if (id === 'created-canvas' && r === 68) stampArcYs.push(y); }},
        ellipse(){{}}, moveTo(){{}}, lineTo(){{}},
        quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}},
        clip(){{}}, drawImage(){{}}, setLineDash(){{}},
      }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
function stepMs(delta) {{
  const steps = Math.max(1, Math.ceil(delta / 20));
  const slice = delta / steps;
  for (let i = 0; i < steps; i++) {{
    nowMs += slice;
    const cb = rafCb;
    if (cb) {{ rafCb = null; cb(nowMs); }}
  }}
}}
global.performance = {{ now: () => nowMs }};
global.requestAnimationFrame = cb => {{ rafCb = cb; return ++rafId; }};
global.cancelAnimationFrame = () => {{ rafCb = null; }};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: false, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate() {{ return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: 'Singularity' }}; }},
  async save() {{ return {{ ok: false }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const win = getEl('.xm-win');

  // Important #4a: triggerEvent off-Singularity is rejected and must not leak dataset.timeReversal
  assert.strictEqual(win._triggerSingularityEvent('time_reversal'), false, 'time_reversal off-Singularity must return false');
  assert.notStrictEqual(win.dataset.timeReversal, 'active', 'off-Singularity trigger must not leak timeReversal');

  // Enter Singularity & lock dark_lightning
  labelButtons[6].dispatch('click');
  stepMs(820);
  win._setSingularityMode('dark_lightning');

  // Important #1a: Leaving Singularity while 4th body is mid-crack must NOT shatter during fadeout or leak timeReversal
  for (let i = 0; i < 3; i++) {{
    const bi = win._singularityDiag().bodies[i];
    win.dispatch('pointermove', {{ clientX: bi.x, clientY: bi.y }});
    stepMs(130);
  }}
  const b3 = win._singularityDiag().bodies[3];
  win.dispatch('pointermove', {{ clientX: b3.x, clientY: b3.y }});
  stepMs(40); // b3 is now mid-crack
  labelButtons[0].dispatch('click'); // Exit Singularity into fadeout!
  stepMs(260); // Full fadeout completes
  assert.strictEqual(win.dataset.timeReversal, 'off', 'fadeout must not detonate mid-crack body and leak timeReversal=active');

  // Important #1b: Mid-false_vacuum abort resets riftOpen to 0; rapid re-enter clears leftover pools
  win._setSingularityIntro('false_vacuum');
  labelButtons[6].dispatch('click');
  stepMs(450);
  assert.ok(win._singularityDiag().introMetrics.riftOpen > 0.2);
  labelButtons[5].dispatch('click');
  assert.strictEqual(win._singularityDiag().introMetrics.riftOpen, 0, 'aborting false_vacuum must reset riftOpen to 0');
  // Re-enter quickly and verify pools are clean
  labelButtons[6].dispatch('click');
  stepMs(20);
  const dRe = win._singularityDiag();
  assert.strictEqual(dRe.activeFragments, 0, 'fresh enter must clear leftover fragments');
  assert.strictEqual(dRe.activeShockwaves, 0, 'fresh enter must clear leftover shockwaves');
  assert.strictEqual(dRe.cursorParticles, 0, 'fresh enter must clear leftover cursor particles');
  stepMs(820);

  // Important #2: vacuum_decay reforming cross-fades cleanly (only swaps/releases decayCanvas at end of reforming)
  win._setSingularityMode('vacuum_decay');
  stepMs(2650); // past expand (460+500=960) + hold (1650 -> 2610), now inside reforming (2610..2990)
  const dRef = win._singularityDiag();
  assert.strictEqual(dRef.modeMetrics.decayPhase, 'reforming', 'expected reforming phase, got ' + JSON.stringify(dRef.modeMetrics));
  assert.strictEqual(dRef.modeMetrics.decayCrossfading, true, 'reforming must crossfade distinct old and decay canvases rather than double-drawing same canvas');
  stepMs(450); // complete reforming so all bodies respawn to idle cleanly
  assert.strictEqual(win._singularityDiag().modeMetrics.decayPhase, 'idle');

  // Important #3: Hypernova remnant stamp executes cleanly on idle body (and wraps X/Y seams)
  win._setSingularityMode('dark_lightning');
  stampArcYs.length = 0;
  assert.strictEqual(win._triggerSingularityEvent('hypernova', 2), true, 'hypernova on idle body[2] must succeed');
  stepMs(300);
  assert.ok(stampArcYs.length >= 1, 'hypernova must stamp nebula remnant onto deepCosmosCanvas: ' + JSON.stringify(stampArcYs));

  // Important #4b: Time Reversal freezes diskAngle during freeze, rewinds diskAngle during rewind,
  // and cleanly cancels an active vacuum_decay expansion so reassembled bodies stay idle
  win._setSingularityMode('vacuum_decay');
  stepMs(600); // vacuum_decay now in expanding phase
  assert.strictEqual(win._triggerSingularityEvent('time_reversal'), true);
  const angFreeze0 = win._singularityDiag().diskAngle;
  stepMs(140);
  const angFreeze1 = win._singularityDiag().diskAngle;
  assert.strictEqual(angFreeze1, angFreeze0, 'diskAngle must stay frozen during Time Reversal freeze');
  stepMs(400); // now inside rewind
  const angRew = win._singularityDiag().diskAngle;
  assert.notStrictEqual(angRew, angFreeze1, 'diskAngle should animate smoothly in reverse during rewind');
  stepMs(1400); // Time Reversal completes
  const dPost = win._singularityDiag();
  assert.strictEqual(dPost.timeReversal.phase, 'off');
  assert.notStrictEqual(dPost.modeMetrics.decayPhase, 'expanding', 'completing Time Reversal must reset paused vacuum_decay expansion');
  assert.ok(dPost.bodies.every(b => b.state === 'idle'), 'reassembled bodies must not be immediately re-disintegrated');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_v3_review_fixes.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity v3 review fixes check failed:\n{res.stderr}"


def test_web_settings_singularity_model_deck_controls_and_dedup(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(
            flow="direct", qwen_model="4b", qwen_quant="UD-Q5_K_XL",
            qwen_speculative="eagle3_v2", settings_interface="advanced", animation_enabled=True,
        ),
        "VI", Mock(),
    )
    boot = _request(session, "bootstrap")
    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot)

    js_harness = f"""
const assert = require('assert');
const elements = new Map();
let labelButtons = [];
const validated = [];
const manageRuleCalls = [];

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ value: 'auto', textContent: 'Auto' }}, {{ value: 'vulkan', textContent: 'Vulkan' }}, {{ value: 'cuda', textContent: 'CUDA' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 422, height: 42 }}; }},
    clientWidth: 422, clientHeight: 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}}, ellipse(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, clip(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: true, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate(d) {{
    validated.push(d);
    if (d.flow === 'direct' && d.qwen_model === '4b-live-v1') {{
      return {{ ok: false, message: 'Preview', color: '#f9e2af', preset: d.det === 'medium' && d.rec === 'medium' ? 'Singularity' : null }};
    }}
    return {{ ok: true, message: '', preset: null }};
  }},
  async manage_rules(preset) {{
    manageRuleCalls.push(preset);
    return {{ rule_name: 'VN Honorifics' }};
  }},
  async save() {{ return {{ ok: true }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const deck = getEl('#singularity-deck');
  const advDupIds = ['#qwen-quant-field', '#qwen-backend-field', '#qwen-speculative-field', '#qwen-temperature-block', '#qwen-rule-block'];

  // 1. Starts on Ultra (4b, eagle3_v2): deck hidden, all 5 Advanced controls visible
  assert.strictEqual(deck.hidden, true, 'Singularity deck must be hidden on Ultra');
  for (const id of advDupIds) assert.strictEqual(getEl(id).hidden, false, id + ' must be visible on Ultra');

  // 2. Click Singularity: deck appears, 5 duplicate rows inside Advanced hide, non-promoted controls stay visible
  labelButtons[6].dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(deck.hidden, false, 'Singularity deck must show on Singularity');
  for (const id of advDupIds) assert.strictEqual(getEl(id).hidden, true, id + ' must hide inside Advanced on Singularity');
  assert.strictEqual(getEl('#det-field').hidden, false);
  assert.strictEqual(getEl('#rec-field').hidden, false);

  const singModel = getEl('#sing-model');
  const singQuant = getEl('#sing-quant');
  const singSpec = getEl('#sing-speculative');
  const singBackend = getEl('#sing-backend');
  const singTemp = getEl('#sing-temperature');
  const singTempVal = getEl('#sing-temperature-value');
  const singRulesBtn = getEl('#sing-manage-rules');

  assert.deepStrictEqual(singModel.options.map(o => o.value), ['4b-live-v1']);
  assert.deepStrictEqual(singQuant.options.map(o => o.value), ['IQ4_XS', 'Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0']);
  assert.deepStrictEqual(singSpec.options.map(o => o.value), ['none', 'eagle3_v4', 'eagle3_v5']);
  assert.strictEqual(singModel.value, '4b-live-v1');
  assert.strictEqual(singQuant.value, 'Q4_K_M');
  assert.strictEqual(singSpec.value, 'eagle3_v5');
  assert.ok(getEl('.xm-model').innerHTML.includes('Singularity · Live Medium · Q4_K_M · Live EAGLE 3 v5'));

  // 3. Change Quant (IQ4_XS) & Speculative (eagle3_v4) -> stays Singularity, updates summary & draft
  singQuant.value = 'IQ4_XS';
  singQuant.dispatch('change');
  singSpec.value = 'eagle3_v4';
  singSpec.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.ok(getEl('.xm-name').innerHTML.includes('Singularity'));
  assert.ok(getEl('.xm-model').innerHTML.includes('Singularity · Live Medium · IQ4_XS · Live EAGLE 3 v4'));
  assert.strictEqual(validated.at(-1).qwen_quant, 'IQ4_XS');
  assert.strictEqual(validated.at(-1).qwen_speculative, 'eagle3_v4');

  // Setting Speculative to 'none' omits accelerator tag cleanly
  singSpec.value = 'none';
  singSpec.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(getEl('.xm-model').innerHTML.includes('EAGLE'), false);
  assert.ok(getEl('.xm-model').innerHTML.includes('Singularity · Live Medium · IQ4_XS'));

  // Restore eagle3_v5 and edit shared GPU backend, Temperature, and Shared Rule from the deck
  singSpec.value = 'eagle3_v5';
  singSpec.dispatch('change');
  singBackend.value = 'cuda';
  singBackend.dispatch('change');
  singTemp.value = '0.4';
  singTemp.dispatch('input');
  assert.strictEqual(singTempVal.textContent, '0.4');
  assert.strictEqual(getEl('#qwen-temperature-value').textContent, '0.4');
  singRulesBtn.dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.deepStrictEqual(manageRuleCalls, ['Singularity']);
  assert.strictEqual(getEl('#sing-active-rule').textContent, 'VN Honorifics');
  assert.strictEqual(getEl('#active-rule').textContent, 'VN Honorifics');

  // 4. Turning Animation off keeps deck visible & usable
  const animToggle = getEl('#animation-enabled');
  animToggle.checked = false;
  animToggle.dispatch('change');
  assert.strictEqual(deck.hidden, false, 'Singularity deck must stay visible when Animation is off');

  // 5. Leaving Singularity back to Ultra hides deck, restores 5 Advanced rows, preserves backend/temp/rule,
  //    AND restores prior standard qwen_speculative ('eagle3_v2') without leaking 'eagle3_v5'!
  labelButtons[3].dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(deck.hidden, true, 'Singularity deck must hide on Ultra');
  for (const id of advDupIds) assert.strictEqual(getEl(id).hidden, false, id + ' must restore on Ultra');
  assert.strictEqual(getEl('#qwen-backend').value, 'cuda');
  assert.strictEqual(getEl('#qwen-temperature').value, '0.4');
  assert.strictEqual(getEl('#active-rule').textContent, 'VN Honorifics');
  assert.strictEqual(getEl('#qwen-speculative').value, 'eagle3_v2', 'standard Qwen speculative must restore without leaking eagle3_v5');
  assert.strictEqual(validated.at(-1).qwen_speculative, 'eagle3_v2');

  // Re-entering Singularity remembers the user's Singularity EAGLE 3 choice ('eagle3_v5')
  labelButtons[6].dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(singSpec.value, 'eagle3_v5');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_model_deck.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity model deck check failed:\n{res.stderr}"


def test_web_settings_singularity_model_deck_review_fixes(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    from frontend.settings import ocr_settings_window
    from frontend.settings.web_settings import WebSettingsSession

    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    applied = Mock()
    session = WebSettingsSession(
        Mock(), tmp_path,
        OCRSettings(
            flow="direct", qwen_model="4b", qwen_quant="UD-Q5_K_XL",
            qwen_speculative="dflash", settings_interface="advanced", animation_enabled=True,
        ),
        "VI", applied,
    )
    boot = _request(session, "bootstrap")
    # Inject a 2nd hypothetical future Singularity model with Vision+Thinking, non-Q4_K_M default quant, and eagle3_v6
    boot_multi = json.loads(json.dumps(boot))
    boot_multi["qwen_models"]["4b-live-v2-vision"] = "Singularity Live v2 Vision"
    boot_multi["qwen_quants"]["4b-live-v2-vision"] = ["Q5_K_M", "Q8_0"]
    boot_multi["qwen_vision_models"].append("4b-live-v2-vision")
    boot_multi["singularity_models"].append({
        "id": "4b-live-v2-vision",
        "label": "Singularity Live v2 Vision",
        "quants": ["Q5_K_M", "Q8_0"],
        "default_quant": "Q5_K_M",
        "speculatives": ["none", "eagle3_v6"],
        "default_speculative": "eagle3_v6",
        "supports_vision": True,
        "supports_thinking": True,
    })

    node_bin = shutil.which("node")
    assert node_bin is not None
    script_src = _load_web_settings_scripts()
    boot_json = json.dumps(boot_multi)

    js_harness = f"""
const assert = require('assert');
const elements = new Map();
let labelButtons = [];
const validated = [];
let resolveRules = null;

function makeEl(id, tag='div') {{
  const listeners = new Map();
  const el = {{
    id, tagName: tag.toUpperCase(), type: '',
    style: {{ setProperty() {{}} }}, dataset: {{}},
    hidden: false, disabled: false, checked: false, value: '', textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = v;
      if (id === '.xm-dialog') {{
        const matches = [...v.matchAll(/<button type="button">([^<]+)<\\/button>/g)];
        labelButtons = matches.map((m, idx) => {{
          const btn = makeEl('preset-btn-' + idx, 'button');
          btn.textContent = m[1];
          return btn;
        }});
      }}
    }},
    options: [{{ value: 'auto', textContent: 'Auto' }}, {{ value: 'vulkan', textContent: 'Vulkan' }}, {{ value: 'cuda', textContent: 'CUDA' }}],
    get selectedOptions() {{
      const found = this.options.find(o => o.value === this.value);
      return [found || {{ textContent: 'PP-OCRv6 Medium' }}];
    }},
    classList: {{ toggle(cls, force) {{ el['_' + cls] = force; }} }},
    setAttribute(k, v) {{ el['attr_' + k] = String(v); }},
    animate() {{ return {{ onfinish: null, cancel() {{}} }}; }},
    getAnimations() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 422, height: 42 }}; }},
    clientWidth: 422, clientHeight: 42,
    append() {{}}, remove() {{}}, cloneNode() {{ return makeEl(id + '-clone', tag); }},
    focus() {{}}, setPointerCapture() {{}},
    querySelector(s) {{ return getEl(s); }},
    querySelectorAll(s) {{ return s === '.xm-labels button' ? labelButtons : []; }},
    replaceChildren(...items) {{ el.options = items; }},
    add(opt) {{ el.options.push(opt); }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatch(type, extra={{}}) {{
      for (const fn of listeners.get(type) || []) fn({{ target: el, button: 0, key: '', preventDefault() {{}}, ...extra }});
    }},
    getContext() {{
      const g = {{ addColorStop() {{}} }};
      return {{ scale(){{}}, clearRect(){{}}, fillRect(){{}}, createLinearGradient:()=>g, createRadialGradient:()=>g,
        save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}}, transform(){{}}, beginPath(){{}}, arc(){{}}, ellipse(){{}},
        moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, bezierCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, clip(){{}}, drawImage(){{}} }};
    }},
  }};
  return el;
}}
function getEl(selector) {{
  const key = selector.replace(/ span$/, '').replace(/ i$/, '');
  if (!elements.has(key)) {{
    const el = makeEl(key);
    if (key === '#det' || key === '#rec') {{
      el.options = [
        {{ value: 'tiny', textContent: 'PP-OCRv6 Tiny' }},
        {{ value: 'small', textContent: 'PP-OCRv6 Small' }},
        {{ value: 'medium', textContent: 'PP-OCRv6 Medium' }},
      ];
    }} else if (key === '#flow') {{
      el.options = [
        {{ value: 'pivot', textContent: 'Pivot' }},
        {{ value: 'direct', textContent: 'Direct' }},
        {{ value: 'nllb-vinai', textContent: 'NLLB' }},
      ];
    }} else if (key === '#ja-model') {{
      el.options = [
        {{ value: 'mitsua', textContent: 'Mitsua ElanMT' }},
        {{ value: 'nllb', textContent: 'NLLB-200 Distilled 600M' }},
      ];
    }}
    elements.set(key, el);
  }}
  return elements.get(key);
}}
global.performance = {{ now: () => 0 }};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {{}};
global.ResizeObserver = class {{ observe() {{}} }};
global.Image = class {{}};
global.Option = class {{ constructor(text, value) {{ this.textContent = text; this.value = value; }} }};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }}, lang: '' }},
  title: '', hidden: true, activeElement: null,
  createElement: (tag) => makeEl('created-' + tag, tag),
  createElementNS: (_ns, tag) => makeEl('ns-' + tag, tag),
  querySelectorAll: (s) => s === '.xm-dialog' ? [getEl('.xm-dialog')] : [],
  addEventListener() {{}},
}};
const api = {{
  async bootstrap() {{ return {boot_json}; }},
  async validate(d) {{ validated.push(d); return {{ ok: d.flow !== 'direct' || !d.qwen_model.startsWith('4b-live-'), message: '' }}; }},
  manage_rules() {{ return new Promise(res => {{ resolveRules = res; }}); }},
  async save() {{ return {{ ok: true }}; }},
  async close() {{}},
}};
global.window = {{ pywebview: {{ api }}, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}), addEventListener() {{}} }};
{script_src}
(async () => {{
  await new Promise(r => setTimeout(r, 20));
  const thinking = getEl('#qwen-thinking');
  const vision = getEl('#qwen-vision');
  const singModel = getEl('#sing-model');
  const singQuant = getEl('#sing-quant');
  const singSpec = getEl('#sing-speculative');
  const singBackend = getEl('#sing-backend');
  const singTemp = getEl('#sing-temperature');
  const singRules = getEl('#sing-manage-rules');

  // Enable thinking on Ultra first, then enter Singularity (4b-live-v1 has supports_thinking=false, supports_vision=false)
  thinking.checked = true;
  thinking.dispatch('change');
  labelButtons[6].dispatch('click');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(thinking.checked, false, 'supports_thinking=false must uncheck Thinking on 4b-live-v1');
  assert.strictEqual(thinking.disabled, true, 'supports_thinking=false must disable Thinking on 4b-live-v1');
  assert.strictEqual(vision.disabled, true, 'supports_vision=false must disable Vision on 4b-live-v1');

  // Switch to 2nd Singularity model (supports_vision=true, supports_thinking=true, quants=[Q5_K_M, Q8_0] omitting Q4_K_M, speculatives=[none, eagle3_v6])
  singModel.value = '4b-live-v2-vision';
  singModel.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(singQuant.value, 'Q5_K_M', 'must fall back to spec.default_quant (Q5_K_M), not Q4_K_M');
  assert.strictEqual(getEl('#qwen-quant').value, 'Q5_K_M');
  assert.strictEqual(vision.disabled, false, 'supports_vision=true must enable Vision');
  assert.strictEqual(thinking.disabled, false, 'supports_thinking=true must enable Thinking');
  assert.deepStrictEqual(singSpec.options.map(o => o.value), ['none', 'eagle3_v6']);
  assert.strictEqual(singSpec.value, 'eagle3_v6');

  // Busy state during openRulesManager disables all 6 #sing-* controls
  singRules.dispatch('click');
  for (const ctrl of [singModel, singQuant, singSpec, singBackend, singTemp, singRules]) {{
    assert.strictEqual(ctrl.disabled, true, ctrl.id + ' must be disabled while manage_rules is pending');
  }}
  resolveRules({{ rule_name: 'Draft Rule' }});
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(singModel.disabled, false);

  // Minimal interface still shows #singularity-deck
  const iface = getEl('#settings-interface');
  iface.value = 'minimal';
  iface.dispatch('change');
  assert.strictEqual(getEl('#singularity-deck').hidden, false, 'Minimal interface must keep Singularity deck visible');

  // Switching flow away from direct while on Singularity restores original dflash speculative (no eagle3_v6 leak)
  const flow = getEl('#flow');
  flow.value = 'pivot';
  flow.dispatch('change');
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(getEl('#singularity-deck').hidden, true);
  assert.strictEqual(validated.at(-1).qwen_speculative, 'dflash', 'switching flow out of Singularity must restore dflash');
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    js_file = tmp_path / "web_settings_singularity_deck_review.js"
    js_file.write_text(js_harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node Singularity deck review check failed:\n{res.stderr}"









