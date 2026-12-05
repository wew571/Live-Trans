from dataclasses import replace
from uuid import UUID

import pytest


def test_named_rules_can_be_created_renamed_and_reopened(tmp_path, monkeypatch):
    from core.settings import qwen_rules
    from core.settings.qwen_rules import load_rule_slots, save_rule_slot

    monkeypatch.setattr(qwen_rules, "time_ns", lambda: 1234)
    ids = iter(("f" * 32, "0" * 32))
    monkeypatch.setattr(qwen_rules, "uuid4", lambda: UUID(next(ids)))
    assert load_rule_slots(tmp_path) == []
    first = save_rule_slot(tmp_path, name="First game", text="Keep character names.\nUse short sentences.")
    second = save_rule_slot(tmp_path, name="Second game", text="")
    renamed = save_rule_slot(tmp_path, slot_id=first.id, name="Renamed", text=first.text)
    assert renamed.id == first.id
    assert load_rule_slots(tmp_path) == [renamed, second]
    with pytest.raises(ValueError):
        save_rule_slot(tmp_path, name="  ", text="")
    with pytest.raises(ValueError):
        save_rule_slot(tmp_path, slot_id="../settings", name="Invalid ID", text="")


def test_applied_snapshot_stays_the_same_until_settings_are_saved(tmp_path):
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from core.settings.qwen_rules import save_rule_slot
    from core.setup.setup_models import available_model_settings

    assert OCRSettings.load(tmp_path).qwen_rule is None
    slot = save_rule_slot(tmp_path, name="One game", text="Use em.")
    applied = replace(PRESETS["Ultra"], qwen_rule=slot)
    applied.save(tmp_path)
    edited = save_rule_slot(tmp_path, slot_id=slot.id, name="One game", text="Use tôi.")
    assert OCRSettings.load(tmp_path) == applied
    assert available_model_settings(tmp_path).qwen_rule == slot
    replace(applied, qwen_rule=edited).save(tmp_path)
    assert OCRSettings.load(tmp_path).qwen_rule == edited
    replace(OCRSettings(det="medium"), qwen_rule=edited).save(tmp_path)
    assert available_model_settings(tmp_path).qwen_rule == edited


def test_with_synced_qwen_rule_and_sync_saved_qwen_rule(tmp_path, monkeypatch):
    from core.settings import ocr_settings
    from core.settings.ocr_settings import OCRSettings, PRESETS, save_saved_qwen_rule, sync_saved_qwen_rule
    from core.settings.qwen_rules import load_rule_slots, save_rule_slot

    slot = save_rule_slot(tmp_path, name="Game A", text="Use em.")
    other = save_rule_slot(tmp_path, name="Game B", text="Use tôi.")
    edited = save_rule_slot(tmp_path, slot_id=slot.id, name="Game A v2", text="Use cậu.")

    # Pure helper on OCRSettings
    none_settings = OCRSettings(flow="direct")
    assert none_settings.with_synced_qwen_rule(edited) is none_settings

    other_settings = replace(PRESETS["Ultra"], qwen_rule=other)
    assert other_settings.with_synced_qwen_rule(edited) is other_settings

    same_settings = replace(PRESETS["Ultra"], qwen_rule=edited)
    assert same_settings.with_synced_qwen_rule(edited) is same_settings

    active_settings = replace(PRESETS["Ultra"], qwen_rule=slot)
    synced = active_settings.with_synced_qwen_rule(edited)
    assert synced == replace(active_settings, qwen_rule=edited)

    # sync_saved_qwen_rule leaves settings.json untouched when qwen_rule is None
    assert sync_saved_qwen_rule(tmp_path, edited) == OCRSettings()
    assert not OCRSettings._path(tmp_path).exists()

    # sync_saved_qwen_rule leaves settings.json untouched when a different rule is active
    other_settings.save(tmp_path)
    assert sync_saved_qwen_rule(tmp_path, edited) == other_settings
    assert OCRSettings.load(tmp_path) == other_settings

    # sync_saved_qwen_rule updates settings.json when the active global rule matches by ID
    active_settings.save(tmp_path)
    assert sync_saved_qwen_rule(tmp_path, edited) == synced
    assert OCRSettings.load(tmp_path) == synced

    # save_saved_qwen_rule rolls back / prevents split-brain on disk failures
    fresh_root = tmp_path / "transactional"
    created = save_saved_qwen_rule(fresh_root, name="Initial", text="Old text")
    assert not OCRSettings._path(fresh_root).exists()
    active = replace(PRESETS["Ultra"], qwen_rule=created)
    active.save(fresh_root)

    # Case A: invalid name fails before touching either file
    with pytest.raises(ValueError):
        save_saved_qwen_rule(fresh_root, name="   ", text="Broken", slot_id=created.id)
    assert load_rule_slots(fresh_root) == [created]
    assert OCRSettings.load(fresh_root) == active

    # Case B: settings.json write fails -> slot file is NOT updated
    real_save = OCRSettings.save

    def fail_settings_save(self, root):
        raise OSError("settings unwritable")

    monkeypatch.setattr(OCRSettings, "save", fail_settings_save)
    with pytest.raises(OSError, match="settings unwritable"):
        save_saved_qwen_rule(fresh_root, name="Renamed", text="New text", slot_id=created.id)
    monkeypatch.setattr(OCRSettings, "save", real_save)
    assert load_rule_slots(fresh_root) == [created]
    assert OCRSettings.load(fresh_root) == active

    # Case C: slot file write fails after settings.json write -> settings.json is rolled back
    monkeypatch.setattr(
        ocr_settings, "save_rule_slot",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("slot unwritable")),
    )
    with pytest.raises(OSError, match="slot unwritable"):
        save_saved_qwen_rule(fresh_root, name="Renamed", text="New text", slot_id=created.id)
    assert load_rule_slots(fresh_root) == [created]
    assert OCRSettings.load(fresh_root) == active


def test_qwen_rules_window_save_syncs_active_rule_and_notifies_callbacks(tmp_path, monkeypatch):
    import inspect
    from unittest.mock import Mock

    from core.settings import ocr_settings
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from core.settings.qwen_rules import load_rule_slots, save_rule_slot
    from frontend.settings import ocr_settings_window, qwen_rules_window
    from frontend.settings.ocr_settings_window import OCRSettingsWindow
    from frontend.settings.qwen_rules_window import QwenRulesWindow

    def make_fake_window(*, slot_id, name, text, on_select, on_update):
        window = object.__new__(QwenRulesWindow)
        window._root_path = tmp_path
        window._texts = qwen_rules_window._LABELS["EN"]
        window._current_id = slot_id
        window._slots = []
        window._on_select = on_select
        window._on_update = on_update
        window.name_text = Mock(get=Mock(return_value=name))
        window.rule_text = Mock(get=Mock(return_value=text))
        window.status = Mock()
        window._reload = lambda: setattr(window, "_slots", load_rule_slots(tmp_path))
        window._display_snapshot = Mock()
        return window

    # 1. Saving a brand-new rule when settings.json has qwen_rule=None leaves settings.json untouched.
    on_select = Mock()
    on_update = Mock()
    win_new = make_fake_window(
        slot_id=None, name="New slot", text="Concise.", on_select=on_select, on_update=on_update,
    )
    win_new._save()
    saved_slot = load_rule_slots(tmp_path)[0]
    assert OCRSettings.load(tmp_path).qwen_rule is None
    on_update.assert_called_once_with(saved_slot)
    on_select.assert_called_once_with(saved_slot)

    # 2. Saving edits to the active global rule syncs settings.json and notifies on_update.
    applied = replace(PRESETS["Ultra"], qwen_rule=saved_slot)
    applied.save(tmp_path)
    call_order = []
    win_edit = make_fake_window(
        slot_id=saved_slot.id, name="New slot v2", text="Updated text.",
        on_select=lambda rule: call_order.append(("select", rule)),
        on_update=lambda rule: call_order.append(("update", rule)),
    )
    win_edit._save()
    edited_slot = load_rule_slots(tmp_path)[0]
    assert edited_slot.name == "New slot v2"
    assert edited_slot.text == "Updated text."
    assert OCRSettings.load(tmp_path).qwen_rule == edited_slot
    assert call_order == [("update", edited_slot), ("select", edited_slot)]

    # 3. OCRSettingsWindow._rule_updated refreshes _selected_rule, label, _original, and _manage_rules passes on_update.
    other_slot = save_rule_slot(tmp_path, name="Other", text="Other text.")
    on_save = Mock()
    dialog = object.__new__(OCRSettingsWindow)
    dialog._root_path = tmp_path
    dialog._language = "EN"
    dialog._texts = ocr_settings_window._LABELS["EN"]
    dialog._original = applied
    dialog._selected_rule = saved_slot
    dialog.active_rule_label = Mock()
    dialog._on_save = on_save
    dialog._rules_window = None
    dialog._child_appearance = lambda: None

    captured = {}

    def fake_rules_window(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return Mock()

    monkeypatch.setattr(ocr_settings_window, "QwenRulesWindow", fake_rules_window)
    dialog._manage_rules()
    assert captured["kwargs"]["on_update"] == dialog._rule_updated
    assert captured["kwargs"]["on_delete"] == dialog._rule_deleted

    # Unrelated slot update does not touch _selected_rule, _original, or call _on_save
    dialog._rule_updated(other_slot)
    assert dialog._selected_rule == saved_slot
    assert dialog._original == applied
    on_save.assert_not_called()

    # Matching slot update refreshes _selected_rule, active_rule_label, _original, and calls _on_save
    dialog._rule_updated(edited_slot)
    expected = replace(applied, qwen_rule=edited_slot)
    assert dialog._selected_rule == edited_slot
    assert dialog._original == expected
    dialog.active_rule_label.configure.assert_called_once_with(text="Shared rule · New slot v2")
    on_save.assert_called_once_with(expected)

    # Identical update is a no-op for _on_save
    dialog._rule_updated(edited_slot)
    assert on_save.call_count == 1

    # 4. QwenRulesWindow.__init__ keeps on_update optional (default None) and _save handles None / OSError consistently.
    sig = inspect.signature(QwenRulesWindow.__init__)
    assert sig.parameters["on_update"].default is None

    on_select_no_cb = Mock()
    win_no_cb = make_fake_window(
        slot_id=edited_slot.id, name="New slot v3", text="Third text.",
        on_select=on_select_no_cb, on_update=None,
    )
    win_no_cb._save()
    third_slot = next(slot for slot in load_rule_slots(tmp_path) if slot.id == edited_slot.id)
    assert third_slot.text == "Third text."
    assert OCRSettings.load(tmp_path).qwen_rule == third_slot
    on_select_no_cb.assert_called_once_with(third_slot)

    # If slot write fails with OSError, BOTH load_rule_slots and OCRSettings.load stay at third_slot!
    on_select_err = Mock()
    on_update_err = Mock()
    win_err = make_fake_window(
        slot_id=edited_slot.id, name="New slot v4", text="Fourth text.",
        on_select=on_select_err, on_update=on_update_err,
    )
    monkeypatch.setattr(
        ocr_settings, "save_rule_slot",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")),
    )
    win_err._save()
    on_update_err.assert_not_called()
    on_select_err.assert_not_called()
    assert "disk full" in win_err.status.configure.call_args.kwargs["text"]
    assert next(slot for slot in load_rule_slots(tmp_path) if slot.id == edited_slot.id) == third_slot
    assert OCRSettings.load(tmp_path).qwen_rule == third_slot
