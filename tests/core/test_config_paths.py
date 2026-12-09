import hashlib
import io
import json
from pathlib import Path
from unittest.mock import Mock

from core import app_update
from core.live import live_text_hook
from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings
from core.settings.qwen_rules import QwenRule, delete_rule_slot, load_rule_slots, save_rule_slot


def test_ocr_settings_saves_under_config_and_falls_back_to_legacy_models(tmp_path):
    legacy = tmp_path / "models" / "live-ocr" / "settings.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"det": "medium", "rec": "tiny", "flow": FLOW_DIRECT}), encoding="utf-8")

    loaded = OCRSettings.load(tmp_path)
    assert loaded.det == "medium"
    assert loaded.rec == "tiny"
    assert loaded.flow == FLOW_DIRECT

    updated = OCRSettings(det="small", rec="medium", flow=FLOW_DIRECT)
    updated.save(tmp_path)
    primary = tmp_path / "config" / "settings.json"
    assert primary.is_file()
    assert OCRSettings.load(tmp_path) == updated


def test_qwen_rules_merge_edit_and_delete_legacy_slots_cleanly(tmp_path):
    legacy_dir = tmp_path / "models" / "live-ocr" / "qwen-rules"
    legacy_dir.mkdir(parents=True)
    legacy_a = QwenRule("0000000000000001" + "a" * 16, "Legacy A", "Rule A")
    legacy_b = QwenRule("0000000000000002" + "b" * 16, "Legacy B", "Rule B")
    for slot in (legacy_a, legacy_b):
        (legacy_dir / f"{slot.id}.json").write_text(
            json.dumps({"id": slot.id, "name": slot.name, "text": slot.text}),
            encoding="utf-8",
        )

    # Creating a new slot in config/ must not hide legacy slots.
    created = save_rule_slot(tmp_path, name="New Slot", text="New Rule")
    assert (tmp_path / "config" / "qwen-rules" / f"{created.id}.json").is_file()
    assert [s.id for s in load_rule_slots(tmp_path)] == [legacy_a.id, legacy_b.id, created.id]

    # Editing a legacy slot writes to config/ and removes the stale legacy copy.
    edited = save_rule_slot(tmp_path, slot_id=legacy_a.id, name="Legacy A Edited", text="Updated A")
    assert (tmp_path / "config" / "qwen-rules" / f"{legacy_a.id}.json").is_file()
    assert not (legacy_dir / f"{legacy_a.id}.json").exists()
    assert [s.name for s in load_rule_slots(tmp_path)] == ["Legacy A Edited", "Legacy B", "New Slot"]
    assert edited.name == "Legacy A Edited"

    # Deleting a legacy slot removes it from legacy storage so it never resurrects.
    delete_rule_slot(tmp_path, legacy_b.id)
    assert not (legacy_dir / f"{legacy_b.id}.json").exists()
    assert [s.id for s in load_rule_slots(tmp_path)] == [legacy_a.id, created.id]


def test_text_hook_game_path_and_stream_use_config_with_legacy_fallback(tmp_path, monkeypatch):
    game = tmp_path / "Novel.exe"
    game.write_bytes(b"MZ")

    legacy_game_file = tmp_path / "models" / "text-hook" / "game.txt"
    legacy_game_file.parent.mkdir(parents=True)
    legacy_game_file.write_text(str(game), encoding="utf-8")
    assert live_text_hook.load_game_path(tmp_path) == game

    game2 = tmp_path / "Novel2.exe"
    game2.write_bytes(b"MZ")
    live_text_hook.save_game_path(tmp_path, game2)
    assert (tmp_path / "config" / "text-hook" / "game.txt").is_file()
    assert live_text_hook.load_game_path(tmp_path) == game2

    # Legacy saved stream is honored when config/text-hook/streams has no entry yet.
    resolved_game = game.resolve()
    legacy_stream_file = live_text_hook._legacy_stream_setting(tmp_path, resolved_game)
    legacy_stream_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_stream_file.write_text(json.dumps("HS0@1"), encoding="utf-8")
    assert live_text_hook._stream_setting(tmp_path, resolved_game).parent == tmp_path / "config" / "text-hook" / "streams"

    import threading

    started = threading.Event()

    class FakeHelper:
        def __init__(self):
            self.stdout = io.StringIO("")
            self.stdin = io.StringIO()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    def fake_popen(*args, **kwargs):
        started.set()
        return FakeHelper()

    monkeypatch.setattr(live_text_hook, "_window_executable", lambda pid: resolved_game)
    monkeypatch.setattr(live_text_hook.subprocess, "Popen", fake_popen)
    session = live_text_hook.LiveTextHookSession(tmp_path, Mock(pid=7), lambda: Mock(), game_path=resolved_game)
    session.start()
    try:
        assert started.wait(timeout=2)
        assert session._saved_stream == "HS0@1"
        assert session._stream_path == live_text_hook._stream_setting(tmp_path, resolved_game)
    finally:
        session.close()


def test_app_update_uses_config_and_falls_back_to_legacy_models(tmp_path, monkeypatch):
    legacy_dir = tmp_path / "models" / "app-update"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "automatic.txt").write_text("off", encoding="utf-8")
    (legacy_dir / "last-check.txt").write_text("100000", encoding="utf-8")

    monkeypatch.setattr(app_update.time, "time", lambda: 100_100)
    assert app_update.automatic_enabled(tmp_path) is False
    assert app_update.automatic_check_due(tmp_path) is False

    # Re-enabling writes to config/app-update and overrides legacy opt-out, while legacy last-check still applies.
    app_update.set_automatic_enabled(tmp_path, True)
    assert (tmp_path / "config" / "app-update" / "automatic.txt").is_file()
    assert app_update.automatic_enabled(tmp_path) is True
    assert app_update.automatic_check_due(tmp_path) is False

    # Cached installer in legacy directory is found until cleared by fetch_update.
    payload = b"legacy-setup"
    digest = hashlib.sha256(payload).hexdigest()
    installer = legacy_dir / "Live-Trans-Setup-v0.1.6-win-x64.exe"
    installer.write_bytes(payload)
    (legacy_dir / "ready.txt").write_text(f"0.1.6 {digest}", encoding="utf-8")
    cached = app_update.cached_update(tmp_path, "0.1.5")
    assert cached is not None
    assert cached.version == "0.1.6"
    assert cached.path == installer

    # When release is no longer newer, fetch_update clears BOTH primary and legacy ready.txt.
    metadata = {"tag_name": "v0.1.5", "draft": False, "prerelease": False, "assets": []}
    monkeypatch.setattr(app_update, "_open_url", lambda url: io.BytesIO(json.dumps(metadata).encode()))
    assert app_update.fetch_update(tmp_path, "0.1.5") is None
    assert app_update.cached_update(tmp_path, "0.1.5") is None
    assert not (legacy_dir / "ready.txt").exists()


def test_app_version_is_bumped_to_0_1_8(tmp_path):
    from core.app_update import display_version
    from core.config import APP_VERSION

    assert APP_VERSION == "0.1.8"
    assert display_version(tmp_path) == "0.1.8"

