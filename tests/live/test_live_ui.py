import gc
from types import SimpleNamespace
from unittest.mock import Mock
from time import monotonic, sleep

import keyboard
import pytest

from frontend.ui import ControlPanel


@pytest.fixture(scope="module")
def gui():
    # Keep one Tcl/Tk root per test process for these dashboard cases.
    with pytest.MonkeyPatch.context() as patch:
        from core.settings.ocr_settings import OCRSettings
        from frontend import ui

        def webview_unavailable(*_args):
            raise OSError("WebView2 unavailable")

        patch.setattr(ui, "WebSettingsWindow", webview_unavailable)
        patch.setattr(ui, "available_model_settings", lambda _root: OCRSettings())
        register_hotkey = Mock(return_value=None)
        patch.setattr(keyboard, "add_hotkey", register_hotkey)
        session = Mock()
        overlay = Mock()
        dashboard = ControlPanel(
            live_session_factory=lambda: session,
            live_overlay_factory=lambda parent: overlay,
        )
        try:
            dashboard.update()
            yield dashboard, session, overlay, register_hotkey
        finally:
            dashboard.quit_all()
            del dashboard
            gc.collect()


@pytest.fixture
def panel(gui):
    dashboard, session, overlay, _ = gui
    active_context = dashboard._active_qwen_context
    dashboard._stop_live()
    dashboard._set_live_capture_mode("desktop")
    dashboard._set_area(None)
    session.reset_mock()
    session.poll.return_value = None
    session.inference_phase = None
    overlay.reset_mock()
    yield dashboard, session, overlay
    dashboard._active_qwen_context = active_context


def test_live_capture_fps_uses_the_environment_setting(monkeypatch):
    from core.live import live_translation
    from core.settings.ocr_settings import OCRSettings

    create_session = Mock()
    monkeypatch.setattr(live_translation, "LiveTranslationSession", create_session)
    monkeypatch.setenv("LIVE_CAPTURE_FPS", "60")
    dashboard = SimpleNamespace(
        _ocr_settings=OCRSettings(qwen_context=8000, post_translation_delay_ms=300),
        _active_qwen_context=3000, _live_session_crops=None, _session_crops=lambda: (),
    )

    ControlPanel._create_live_session(dashboard)

    assert create_session.call_args.kwargs["capture_fps"] == 60
    assert create_session.call_args.kwargs["post_translation_delay_ms"] == 300
    assert create_session.call_args.args[0].keywords["ocr_settings"].qwen_context == 3000


@pytest.mark.parametrize(("preset", "ocr_size", "qwen_pending"), [
    ("Flash", None, False), ("Medium", None, False), ("High", None, True),
    ("Ultra", None, True), ("Extreme", None, True), ("Ultimate", None, True),
    ("High", "small", True), ("Flash", "medium", False), ("Medium", "small", False),
])
def test_live_model_preparation_depends_on_translation_flow(monkeypatch, preset, ocr_size, qwen_pending):
    from dataclasses import replace

    from core.live import live_translation
    from core.settings.ocr_settings import PRESETS

    create_session = Mock()
    monkeypatch.setattr(live_translation, "LiveTranslationSession", create_session)
    settings = PRESETS[preset]
    if ocr_size is not None:
        settings = replace(settings, det=ocr_size, rec=ocr_size)
    dashboard = SimpleNamespace(
        _ocr_settings=settings, _active_qwen_context=3000,
        _live_session_crops=(),
    )
    ControlPanel._create_live_session(dashboard)
    assert create_session.call_args.kwargs.get("prepare_models", False) is True
    client = create_session.call_args.args[0]()
    try:
        assert client.qwen_startup_pending is qwen_pending
    finally:
        client.close()


@pytest.mark.parametrize("resize", [False, True])
def test_cancel_releases_qwen_even_after_the_prepare_request_returns(panel, monkeypatch, resize):
    dashboard, session, _ = panel
    session.request_once.return_value = 42
    monkeypatch.setattr(session, "model_startup_pending", True)
    if resize:
        target = Mock(title="Test window")
        target.bounds.return_value = (10, 20, 200, 300)
        target.is_foreground.return_value = True
        monkeypatch.setattr(dashboard, "_live_window", target)
        monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))
        dashboard._set_live_capture_mode("window")
    dashboard._set_live_capture_mode("once")
    dashboard.btn_scan.invoke()
    assert dashboard._once_request_id == 42

    if resize:
        target.bounds.return_value = (10, 20, 220, 300)
        dashboard._poll_live()
    else:
        dashboard._cancel_live()

    assert dashboard._once_request_id is None
    session.close.assert_called_once_with()


def test_dashboard_uses_live_trans_name_and_transparent_assets(panel):
    from core.config import APP_VERSION
    from core.live.live_translation import LiveUpdate, TranslatedLine
    from core.live.system_monitor import SystemSnapshot
    from core.settings.ocr_settings import PRESETS

    dashboard, _, overlay = panel
    assert dashboard.title() == f"Live Trans v{APP_VERSION}"
    assert dashboard.system_title.cget("text") == "HỆ THỐNG"
    dashboard._change_language("EN")
    assert dashboard.system_title.cget("text") == "SYSTEM"
    dashboard._change_language("VI")
    assert dashboard.system_title.cget("text") == "HỆ THỐNG"
    for widget in (dashboard.btn_pick_window, dashboard.btn_settings,
                   dashboard.btn_setup, dashboard.btn_guide):
        im = widget.cget("image").cget("light_image")
        assert im.mode == "RGBA"
        assert im.getchannel("A").getextrema() == (0, 255)

    # System monitor card renders CPU/GPU/VRAM/RAM + Token/s and toggles floating HUD overlay cleanly.
    snap = SystemSnapshot(
        cpu_percent=42.0, ram_used_gb=12.4, ram_total_gb=20.0, ram_percent=62.0,
        gpu_percent=75.0, vram_used_gb=5.2, vram_total_gb=6.0, vram_percent=86.7,
    )
    dashboard._apply_system_snapshot(snap)
    assert dashboard._sys_values["cpu"].cget("text") == "42%"
    assert dashboard._sys_values["gpu"].cget("text") == "75%"
    assert dashboard._sys_values["vram"].cget("text") == "5.2G"
    assert dashboard._sys_values["ram"].cget("text") == "12.4G"

    # Both Flash (2 top cards) and Ultra (3 top cards) keep the same compact sidebar with zero clipped values.
    previous_settings = dashboard._ocr_settings
    try:
        sidebar_widths = []
        for preset in ("Flash", "Ultra"):
            dashboard._apply_ocr_settings(PRESETS[preset])
            dashboard.update_idletasks()
            dashboard.update()
            sidebar_widths.append(dashboard.sidebar_frame.winfo_width())
            card_right = dashboard.system_card.winfo_rootx() + dashboard.system_card.winfo_width()
            for key in ("cpu", "gpu", "vram", "ram"):
                bar = dashboard._sys_bars[key]
                val = dashboard._sys_values[key]
                assert bar.winfo_width() >= 50
                assert val.winfo_width() >= val._label.winfo_reqwidth()
                assert val.winfo_rootx() + val.winfo_width() <= card_right - 1
        assert sidebar_widths[0] == sidebar_widths[1] <= 205
    finally:
        dashboard._apply_ocr_settings(previous_settings)

    update = LiveUpdate(
        (0, 0, 100, 50), (TranslatedLine((0, 0, 50, 20), "Hi", "Chào"),),
        tokens_per_second=49.1, latency_ms=731.0,
    )
    previous_overlay = dashboard._live_overlay
    dashboard._live_overlay = overlay
    try:
        # System overlay is enabled by default on startup and receives live speed + latency updates immediately.
        assert dashboard._system_overlay is not None and dashboard._system_overlay.winfo_exists()
        dashboard._render_live_update(update, (0, 0, 100, 50), record_history=False)
        assert dashboard.system_speed_value.cget("text") == "49.1 t/s"
        assert "49.1 tok/s (731 ms)" in dashboard._format_system_tooltip()
        assert dashboard._system_overlay._labels["speed"].cget("text") == "49.1 t/s"
        assert dashboard._system_overlay._labels["latency"].cget("text") == "731ms"

        # Latency >= 1s formats compactly in seconds; Pivot latency updates even without tokens/s.
        slow_update = LiveUpdate(
            (0, 0, 100, 50), (TranslatedLine((0, 0, 50, 20), "Hi", "Chào"),),
            tokens_per_second=21.5, latency_ms=1450.0,
        )
        dashboard._render_live_update(slow_update, (0, 0, 100, 50), record_history=False)
        assert dashboard._system_overlay._labels["latency"].cget("text") == "1.45s"

        pivot_update = LiveUpdate(
            (0, 0, 100, 50), (TranslatedLine((0, 0, 50, 20), "Hi", "Chào"),),
            tokens_per_second=None, latency_ms=145.0,
        )
        dashboard._render_live_update(pivot_update, (0, 0, 100, 50), record_history=False)
        assert dashboard._system_overlay._labels["speed"].cget("text") == "— t/s"
        assert dashboard._system_overlay._labels["latency"].cget("text") == "145ms"
        assert dashboard.system_speed_value.cget("text") == "145ms"

        dashboard._render_live_update(update, (0, 0, 100, 50), record_history=False)
        dashboard.toggle_system_overlay()
        assert dashboard._system_overlay is None
        dashboard.toggle_system_overlay()
        assert dashboard._system_overlay is not None and dashboard._system_overlay.winfo_exists()
        assert dashboard._system_overlay._labels["speed"].cget("text") == "49.1 t/s"
        assert dashboard._system_overlay._labels["latency"].cget("text") == "731ms"
    finally:
        dashboard._live_overlay = previous_overlay


def test_system_overlay_remains_capturable_outside_desktop_ocr(panel, monkeypatch):
    from frontend import ui

    dashboard, session, _ = panel
    calls = []
    monkeypatch.setattr(ui, "set_capture_exclusion", lambda win, enabled=True: calls.append((win, enabled)))
    try:
        # 1. Idle: re-opening system overlay must NOT hide it from screenshots / screen recorders.
        if dashboard._system_overlay is not None and dashboard._system_overlay.winfo_exists():
            dashboard.toggle_system_overlay()
        dashboard.toggle_system_overlay()
        hud = dashboard._system_overlay
        assert hud is not None and hud.winfo_exists()
        assert calls == []

        # 2. Window capture mode ("Dịch cửa sổ để quay"): still capturable by PrtSc / NVIDIA App / OBS.
        target = Mock(title="Game Window")
        target.bounds.return_value = (10, 20, 640, 480)
        target.is_foreground.return_value = True
        monkeypatch.setattr(dashboard, "_live_window", target)
        monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))
        dashboard._set_live_capture_mode("window")
        dashboard._start_live()
        assert calls == []
        dashboard._stop_live()

        # 3. Desktop OCR mode: temporarily excluded while capturing desktop, restored when stopped.
        dashboard._set_live_capture_mode("desktop")
        dashboard._start_live()
        assert (hud, True) in calls
        calls.clear()
        dashboard._stop_live()
        assert (hud, False) in calls
    finally:
        dashboard._stop_live()
        dashboard._set_live_capture_mode("desktop")
        if dashboard._system_overlay is None or not dashboard._system_overlay.winfo_exists():
            dashboard.toggle_system_overlay()


def test_floating_controls_are_tool_windows_not_taskbar_entries(panel):
    import win32con
    import win32gui
    from frontend.ui import FloatingWidget

    dashboard, _, _ = panel
    floating = FloatingWidget(dashboard)
    try:
        sleep(0.3)
        dashboard.update()
        for window in (dashboard._system_overlay, floating):
            assert window is not None and window.winfo_exists()
            hwnd = win32gui.GetAncestor(window.winfo_id(), win32con.GA_ROOT)
            style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            assert style & win32con.WS_EX_TOOLWINDOW
            assert not style & win32con.WS_EX_APPWINDOW
            assert window.title().startswith("Live Trans · ")
    finally:
        floating.destroy()


def test_minimized_floating_widget_docks_under_system_overlay_and_reverts_when_closed(panel):
    dashboard, _, _ = panel
    previous_pos = dashboard._system_overlay_pos
    try:
        # 1. With system overlay OFF: minimizing uses normal standalone FloatingWidget.
        if dashboard._system_overlay is not None and dashboard._system_overlay.winfo_exists():
            dashboard.toggle_system_overlay()
        dashboard.iconify()
        dashboard.update()
        floating = dashboard.floating_widget
        assert floating is not None and floating.winfo_viewable()
        assert floating.is_docked is False
        assert floating._shell.cget("border_width") == 0

        dashboard.restore_dashboard()
        dashboard.update()

        # 2. With system overlay ON: minimizing docks FloatingWidget flush under SystemOverlayWindow.
        dashboard._system_overlay_pos = (120, 80)
        dashboard.toggle_system_overlay()
        hud = dashboard._system_overlay
        assert hud is not None and hud.winfo_exists()

        dashboard.iconify()
        dashboard.update()
        assert floating.winfo_viewable()
        assert floating.is_docked is True
        assert floating._shell.cget("border_width") == 1
        assert floating._pos[0] == 120
        assert floating._pos[1] > 80

        # 3. Dragging top tier moves docked bottom tier along with it.
        dashboard._set_system_overlay_position((260, 140))
        assert floating._pos[0] == 260
        assert floating._pos[1] == 140 + dashboard._floating_dock_offset_y

        # 4. Dragging bottom tier moves top tier along with it.
        dashboard._move_docked_overlay(310, 210)
        assert dashboard._system_overlay_pos == (310, 210 - dashboard._floating_dock_offset_y)
        assert floating._pos == (310, 210)

        # 5. Closing system overlay while minimized keeps FloatingWidget visible in normal style at current spot.
        dashboard.toggle_system_overlay()
        assert dashboard._system_overlay is None
        assert floating.winfo_viewable()
        assert floating.is_docked is False
        assert floating._shell.cget("border_width") == 0
        assert floating._pos == (310, 210)

        # 6. Near bottom screen edge: docked bottom tier flips above overlay so it stays visible.
        screen_h = dashboard.winfo_screenheight()
        dashboard._system_overlay_pos = (100, screen_h - 45)
        dashboard.toggle_system_overlay()
        assert floating.is_docked is True
        assert floating._pos[1] < dashboard._system_overlay_pos[1]
    finally:
        dashboard._system_overlay_pos = previous_pos
        if dashboard._system_overlay is None or not dashboard._system_overlay.winfo_exists():
            dashboard.toggle_system_overlay()
        else:
            dashboard._set_system_overlay_position(previous_pos)
            dashboard._system_overlay.move_to(*previous_pos)
        dashboard.restore_dashboard()
        dashboard.update()


def test_settings_qwen_section_has_no_empty_gap_when_vision_disabled(panel, monkeypatch):
    from core.settings.ocr_settings import PRESETS
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    previous = dashboard._ocr_settings
    monkeypatch.setattr(dashboard, "_ocr_settings", PRESETS["Ultra"])
    try:
        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        dialog.advanced_button.invoke()
        dialog.update_idletasks()
        dialog.update()
        toggles = dialog.thinking_checkbox.master
        gap_off = dialog.active_rule_label.winfo_y() - (toggles.winfo_y() + toggles.winfo_height())
        assert 0 <= gap_off <= 24
        assert not dialog.vision_fast_checkbox.winfo_manager()

        dialog.vision_checkbox.select()
        dialog._update_selection()
        dialog.update_idletasks()
        dialog.update()
        assert dialog.vision_fast_checkbox.winfo_manager()
        gap_on = dialog.active_rule_label.winfo_y() - (
            dialog.vision_fast_checkbox.winfo_y() + dialog.vision_fast_checkbox.winfo_height()
        )
        assert 0 <= gap_on <= 24
        dialog.destroy()
    finally:
        dashboard._ocr_settings = previous


def test_dashboard_opens_localized_guide_with_one_chapter_expanded(panel):
    dashboard, _, _ = panel
    sidebar = dashboard.sidebar_frame.pack_slaves()
    assert sidebar[sidebar.index(dashboard.btn_setup) + 1] is dashboard.btn_guide
    assert dashboard.btn_setup.cget("text") == "Quản lý mô hình"

    try:
        dashboard.btn_guide.invoke()
        guide = dashboard._guide_window
        dashboard.update()
        assert guide.title() == "Hướng dẫn Live Trans"
        assert len(guide.chapter_bodies) == 12
        assert [index for index, body in enumerate(guide.chapter_bodies) if body.winfo_manager()] == [0]
        assert "Text Hook" in guide.chapter_buttons[2].cget("text")
        guide.chapter_buttons[3].invoke()
        dashboard.update()
        assert guide.chapter_bodies[3].winfo_ismapped()
        assert not any(widget.grid_slaves() for widget in guide.chapter_bodies[3].winfo_children())
        assert "Cấu hình tham khảo" in guide.chapter_buttons[4].cget("text")
        guide.chapter_buttons[4].invoke()
        dashboard.update()
        assert [index for index, body in enumerate(guide.chapter_bodies) if body.winfo_manager()] == [4]
        assert any(len(widget.grid_slaves()) == 32 for widget in guide.chapter_bodies[4].winfo_children())
        assert "Lượng tử Qwen" in guide.chapter_buttons[5].cget("text")
        guide.chapter_buttons[5].invoke()
        dashboard.update()
        assert [index for index, body in enumerate(guide.chapter_bodies) if body.winfo_manager()] == [5]
        quantization = [widget.cget("text") for widget in guide.chapter_bodies[5].winfo_children()]
        assert any("Q4_K_M" in text and "IQ3_XS" in text and "Q8_0" in text for text in quantization)
        assert "Độ sáng tạo (Temperature)" in guide.chapter_buttons[6].cget("text")
        assert "Tăng tốc giải mã" in guide.chapter_buttons[7].cget("text")
        guide.chapter_buttons[7].invoke()
        dashboard.update()
        spec_texts = [widget.cget("text") for widget in guide.chapter_bodies[7].winfo_children()]
        assert any("Live EAGLE 3 v5" in text for text in spec_texts)
        assert any("Live EAGLE 3 v4" in text for text in spec_texts)
        assert any("Live EAGLE 3 v3" in text for text in spec_texts)
        assert any("Live EAGLE 3 v2" in text for text in spec_texts)
        assert any("DFlash" in text for text in spec_texts)
        advanced = [widget.cget("text") for widget in guide.chapter_bodies[8].winfo_children()]
        assert not any("Q4_K_M" in text for text in advanced)
        assert "Từ điển game" in guide.chapter_buttons[9].cget("text")
        guide.chapter_buttons[9].invoke()
        dashboard.update()
        assert [index for index, body in enumerate(guide.chapter_bodies) if body.winfo_manager()] == [9]
        dictionary = [widget.cget("text") for widget in guide.chapter_bodies[9].winfo_children()]
        assert any("Cài đặt → Nâng cao" in text and "gạt Bật từ điển game" in text for text in dictionary)
        assert any("Cài đặt → Nâng cao → Ô tên người nói" in text and "Đánh dấu ô tên" in text for text in dictionary)
        assert any("Lượt thoại trong ngữ cảnh lớn hơn 0" in text for text in dictionary)
        assert guide.grab_current() is guide
        dashboard.btn_guide.invoke()
        assert dashboard._guide_window is guide
        guide.close_button.invoke()
        assert not guide.winfo_exists()
        assert dashboard.grab_current() is None

        dashboard._change_language("EN")
        assert dashboard.btn_setup.cget("text") == "Model Manager"
        assert dashboard.btn_guide.cget("text") == "Guide"
        dashboard.btn_guide.invoke()
        guide = dashboard._guide_window
        dashboard.update()
        assert guide.title() == "Live Trans Guide"
        assert "Quick start" in guide.chapter_buttons[0].cget("text")
        assert "Text Hook" in guide.chapter_buttons[2].cget("text")
        assert "Hardware estimates" in guide.chapter_buttons[4].cget("text")
        assert "Qwen quantization" in guide.chapter_buttons[5].cget("text")
        assert "Temperature (Qwen)" in guide.chapter_buttons[6].cget("text")
        assert "Speculative decoding" in guide.chapter_buttons[7].cget("text")
        assert guide.chapter_bodies[0].winfo_ismapped()
        assert "Game dictionary" in guide.chapter_buttons[9].cget("text")
        guide.chapter_buttons[9].invoke()
        dashboard.update()
        assert guide.chapter_bodies[9].winfo_ismapped()
        dictionary = [widget.cget("text") for widget in guide.chapter_bodies[9].winfo_children()]
        assert any("Settings → Advanced" in text and "turn on Enable game dictionary" in text for text in dictionary)
        assert any("Settings → Advanced → Speaker-name boxes" in text for text in dictionary)
        assert any("Dialogue turns in context is above 0" in text for text in dictionary)
    finally:
        guide = getattr(dashboard, "_guide_window", None)
        if guide is not None and guide.winfo_exists():
            guide.destroy()
        dashboard._change_language("VI")


def test_text_hook_switch_replaces_the_ocr_controls_without_losing_regions(panel):
    dashboard, session, _ = panel
    dashboard._set_area((10, 20, 100, 80))
    controls = (dashboard.live_capture_picker, dashboard.btn_area, dashboard.area_card, dashboard.crop_panel)
    assert all(control.winfo_manager() for control in controls)
    assert not dashboard.btn_pick_game.winfo_manager()

    try:
        dashboard.hook_switch.toggle()
        assert dashboard.hook_title.cget("text") == "Text Hook"
        assert dashboard.btn_pick_game.winfo_manager() == "pack"
        sidebar = dashboard.sidebar_frame.pack_slaves()
        assert sidebar[sidebar.index(dashboard.btn_scan) + 1] is dashboard.btn_pick_game
        assert not any(control.winfo_manager() for control in controls)
        assert dashboard.hook_stream_card.winfo_manager() == "pack"
        assert dashboard.hook_stream_card.master is dashboard.main_frame
        cards = dashboard.main_frame.pack_slaves()
        assert cards.index(dashboard.top_row) < cards.index(dashboard.hook_stream_card) < cards.index(dashboard.history_card)
        assert dashboard.hook_stream_picker.cget("state") == "disabled"
        session.start.assert_not_called()
    finally:
        dashboard.hook_switch.toggle()

    assert not dashboard.btn_pick_game.winfo_manager()
    assert not dashboard.hook_stream_card.winfo_manager()
    assert all(control.winfo_manager() for control in controls)
    assert dashboard.btn_preview_regions.cget("state") == "normal"
    assert dashboard._desktop_area == (10, 20, 100, 80)


def test_text_hook_starts_from_saved_exe_and_renders_subtitle_without_ocr(panel, monkeypatch, tmp_path):
    from core.live import live_text_hook
    from frontend import ui

    dashboard, ocr_session, overlay = panel
    game = tmp_path / "other_game.exe"
    picker = Mock(return_value=str(game))
    save = Mock()
    target = Mock()
    target.bounds.return_value = (50, 60, 800, 600)
    target.is_foreground.return_value = True
    find_window = Mock(return_value=target)
    hook = Mock()
    hook.streams.return_value = ()
    hook.selected_stream = "dialogue"
    hook.poll.return_value = live_text_hook.HookSubtitle("ありがとう", "Cảm ơn")
    hook.token_count = 25
    hook.source_revision = 1
    make_session = Mock(return_value=hook)

    monkeypatch.setattr(ui.filedialog, "askopenfilename", picker)
    monkeypatch.setattr(live_text_hook, "save_game_path", save)
    monkeypatch.setattr(live_text_hook, "find_game_window", find_window)
    monkeypatch.setattr(live_text_hook, "LiveTextHookSession", make_session)
    monkeypatch.setattr(dashboard, "_hook_game_path", None)
    monkeypatch.setattr(ui, "model_items", Mock(side_effect=AssertionError("Requested OCR setup")))
    ready = False
    monkeypatch.setattr(ui, "ocr_model_ready", lambda _root, role, size: ready and (role, size) == ("det", "tiny"))
    dashboard.hook_switch.toggle()
    try:
        dashboard.btn_scan.invoke()
        assert dashboard._status[0] == "status_pick_game"
        dashboard.btn_pick_game.invoke()
        assert "tệp .exe" in picker.call_args.kwargs["title"]
        save.assert_called_once_with(ui._ROOT, game)
        assert dashboard.btn_pick_game.cget("text") == game.name

        find_window.side_effect = live_text_hook.HookError("not_running", "Game has not started")
        dashboard.btn_scan.invoke()
        assert dashboard._status[0] == "status_hook_not_running"
        ocr_session.start.assert_not_called()

        find_window.side_effect = None
        dashboard.btn_scan.invoke()
        assert dashboard._status[0] == "status_missing_models"
        assert "Tiny Det" in dashboard.status_label.cget("text")
        make_session.assert_not_called()
        overlay.prepare.assert_not_called()

        ready = True
        find_window.reset_mock()
        dashboard.btn_scan.invoke()
        find_window.assert_called_once_with(game)
        assert make_session.call_args.args[:2] == (ui._ROOT, target)
        assert make_session.call_args.kwargs["game_path"] == game
        assert make_session.call_args.kwargs["detector_size"] == "tiny"
        hook.start.assert_called_once()
        ocr_session.start.assert_not_called()
        assert dashboard._status[0] == "status_hook_waiting"
        overlay.prepare.assert_called_with(target.bounds.return_value, exclude_from_capture=False)

        dashboard._poll_live()
        region, (line,) = overlay.render.call_args.args
        assert region == (50, 60, 800, 600)
        assert line.box == (50, 480, 750, 540)
        assert (line.source, line.translation) == ("ありがとう", "Cảm ơn")
        assert not line.cover_source
        hook.poll.return_value = live_text_hook.HookSubtitle(
            "ありがとう", "Cảm ơn", (800, 600), (120, 420, 550, 452),
        )
        dashboard._poll_live()
        _, (line,) = overlay.render.call_args.args
        assert line.box == (120, 420, 550, 452) and line.cover_source
        hook.source_revision = 2
        hook.poll.return_value = None
        overlay.clear.reset_mock()
        dashboard._poll_live()
        overlay.clear.assert_called_once()
        assert dashboard._hook_pair is None
        dashboard.clear_screen()
        hook.clear.assert_called_once()
        dashboard.btn_scan.invoke()
        hook.close.assert_called_once()
        assert dashboard.hook_switch.get()
    finally:
        dashboard.hook_switch.toggle()


def test_text_hook_reports_a_missing_executable(panel, monkeypatch, tmp_path):
    dashboard, ocr_session, _ = panel
    game = tmp_path / "missing_game.exe"
    monkeypatch.setattr(dashboard, "_hook_game_path", game)
    dashboard.hook_switch.toggle()
    try:
        dashboard.btn_scan.invoke()
        assert dashboard._status[0] == "status_hook_unsupported"
        assert game.name in dashboard.status_label.cget("text")
        assert "ATRI" not in dashboard.status_label.cget("text")
        assert dashboard.hook_stream_picker.cget("state") == "disabled"
        ocr_session.start.assert_not_called()
    finally:
        dashboard.hook_switch.toggle()


def test_text_hook_previews_and_selects_a_candidate_stream(panel, monkeypatch):
    dashboard, _, overlay = panel
    selected = SimpleNamespace(id="menu", label="Engine", preview="スタート")
    dialogue = SimpleNamespace(id="dialogue", label="Engine", preview="Hello from the game")
    hook = Mock(selected_stream=None)
    hook.streams.return_value = (selected, dialogue)
    hook.select_stream.side_effect = lambda stream_id: setattr(hook, "selected_stream", stream_id)
    dashboard.hook_switch.toggle()
    monkeypatch.setattr(dashboard, "_hook_session", hook)
    dashboard._live_overlay = overlay
    try:
        dashboard._sync_hook_stream_controls()
        menu_label, dialogue_label = dashboard.hook_stream_picker.cget("values")
        assert menu_label != dialogue_label
        assert dashboard.hook_stream_picker.cget("state") == "normal"
        assert dashboard.btn_use_hook_stream.cget("state") == "disabled"

        dashboard._preview_hook_stream(dialogue_label)
        assert dashboard.hook_stream_preview.cget("text") == dialogue.preview
        hook.select_stream.assert_not_called()
        dashboard.btn_use_hook_stream.invoke()
        hook.select_stream.assert_called_once_with(dialogue.id)
        assert dashboard.hook_stream_picker.get() == dialogue_label
        assert dashboard.btn_use_hook_stream.cget("state") == "disabled"
        overlay.clear.assert_called_once()
        dashboard._hook_stream_choice = None
        dashboard._sync_hook_stream_controls()
        assert dashboard.hook_stream_picker.get() == dialogue_label
        assert dashboard.hook_stream_preview.cget("text") == dialogue.preview
    finally:
        dashboard.hook_switch.toggle()


def test_text_hook_uses_the_selected_running_window_and_context_settings(panel, monkeypatch, tmp_path):
    from core.live import live_text_hook
    from core.settings.ocr_settings import OCRSettings
    from core.settings.qwen_rules import QwenRule
    from frontend import ui

    dashboard, _, _ = panel
    game = tmp_path / "novel.exe"
    target = Mock(pid=720)
    target.bounds.return_value = (50, 60, 800, 600)
    hook = Mock(selected_stream=None)
    hook.streams.return_value = ()
    make_session = Mock(return_value=hook)
    save = Mock()
    executable = Mock(return_value=game)
    find = Mock(side_effect=AssertionError("Expected the chosen window to take priority"))
    monkeypatch.setattr(live_text_hook, "_window_executable", executable)
    monkeypatch.setattr(live_text_hook, "find_game_window", find)
    monkeypatch.setattr(live_text_hook, "LiveTextHookSession", make_session)
    monkeypatch.setattr(live_text_hook, "save_game_path", save)
    monkeypatch.setattr(dashboard, "_hook_game_path", None)
    monkeypatch.setattr(dashboard, "_hook_game_window", None)
    speaker = QwenRule("a" * 32, "Name", "Role: speaker\nKeep the original name")
    dialogue = QwenRule("b" * 32, "Dialogue", "Role: dialogue\nUse natural dialogue")
    monkeypatch.setattr(ui, "load_rule_slots", lambda _: [speaker, dialogue])
    monkeypatch.setattr(ui, "ocr_model_ready", lambda _root, role, size: (role, size) == ("det", "tiny"))
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(
        flow="direct", history_turns=4, crop_count=2, crop_rule_slots=(speaker.id, dialogue.id, ""),
    ))
    dashboard.hook_switch.toggle()
    try:
        dashboard._select_hook_game_window(target)
        assert save.call_args.args[1] == game
        dashboard.btn_scan.invoke()
        assert make_session.call_args.args[1] is target
        assert make_session.call_args.kwargs["contextual"] is True
        assert make_session.call_args.kwargs["history_turns"] == 4
        assert make_session.call_args.kwargs["rules"] == "Use natural dialogue"
        dashboard.btn_clear_context.invoke()
        hook.clear_context.assert_called_once()
    finally:
        dashboard.hook_switch.toggle()


def test_active_text_hook_updates_dialogue_settings_without_reconnecting(panel, monkeypatch):
    from dataclasses import replace
    from core.settings.ocr_settings import OCRSettings
    from core.settings.qwen_rules import QwenRule
    from frontend import ui

    dashboard, _, _ = panel
    hook = Mock(selected_stream="dialogue")
    hook.streams.return_value = ()
    rule = QwenRule("a" * 32, "Dialogue", "Role: dialogue\nKeep honorifics")
    previous = OCRSettings(flow="direct", history_turns=4)
    monkeypatch.setattr(ui, "load_rule_slots", lambda _: [rule])
    monkeypatch.setattr(dashboard, "_ocr_settings", previous)
    dashboard.hook_switch.toggle()
    monkeypatch.setattr(dashboard, "_hook_session", hook)
    try:
        dashboard._apply_ocr_settings(replace(previous, history_turns=2, crop_rule_slots=(rule.id, "", "")))
        assert dashboard._hook_session is hook
        hook.configure_context.assert_called_once_with(history_turns=2, rules="Keep honorifics")
        hook.close.assert_not_called()
    finally:
        dashboard.hook_switch.toggle()


def test_token_card_shows_latest_qwen_usage_to_the_right_of_text_hook(panel):
    from core.live.live_translation import LiveUpdate
    from core.settings.ocr_settings import OCRSettings

    dashboard, session, overlay = panel
    previous_settings = dashboard._ocr_settings
    try:
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", qwen_context=3000))
        dashboard.update_idletasks()
        assert dashboard.token_card.master is dashboard.hook_card.master
        assert dashboard.token_card.winfo_x() >= dashboard.hook_card.winfo_x() + dashboard.hook_card.winfo_width()
        assert dashboard.token_percent.cget("text") == "0%"
        dashboard._live_session = session
        dashboard._live_overlay = overlay
        dashboard._live_region = region = (0, 0, 100, 100)
        for count, text, color in [(2255, "75%", "#a6e3a1"), (2400, "80%", "#f38ba8")]:
            session.poll.return_value = LiveUpdate(region, (), token_count=count)
            dashboard._poll_live()
            assert dashboard.token_percent.cget("text") == text
            assert dashboard.token_bar.cget("progress_color") == color
            assert dashboard.token_bar.get() == pytest.approx(count / 3000)
        dashboard._show_token_tooltip()
        assert dashboard.token_tooltip.cget("text") == "2400/3000 token"
        assert dashboard.token_tooltip.winfo_manager() == "place"
        from types import SimpleNamespace
        session._models = SimpleNamespace(last_qwen_engine="cpp-eagle3")
        dashboard._show_token_tooltip()
        assert dashboard.token_tooltip.cget("text").endswith(" · C++ EAGLE 3")
        session._models.last_qwen_engine = "http"
        dashboard._show_token_tooltip()
        assert dashboard.token_tooltip.cget("text").endswith(" · HTTP")
        session._models = None
        dashboard._hide_token_tooltip()
        assert not dashboard.token_tooltip.winfo_manager()
        dashboard._stop_live()
        assert dashboard.token_percent.cget("text") == "0%"
    finally:
        dashboard._apply_ocr_settings(previous_settings)


def test_dashboard_groups_region_and_context_actions_in_their_cards(panel):
    from core.settings.ocr_settings import OCRSettings

    dashboard, _, _ = panel
    previous_settings = dashboard._ocr_settings
    try:
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", history_turns=2))
        dashboard.update_idletasks()
        area_buttons = {
            button.cget("text"): button
            for button in dashboard.area_card.winfo_children()
            if button is not dashboard.area_info
        }
        preview = next(
            (area_buttons[label] for label in ("Xem vùng", "View regions") if label in area_buttons),
            None,
        )
        assert preview is not None
        assert preview.winfo_y() == dashboard.btn_fullscreen.winfo_y()
        assert preview.winfo_x() + preview.winfo_width() <= dashboard.btn_fullscreen.winfo_x()
        assert preview.cget("state") == "disabled"
        dashboard._set_area((10, 20, 100, 80))
        assert preview.cget("state") == "normal"

        context = next(
            child for child in dashboard.token_card.winfo_children()
            if isinstance(child, type(dashboard.btn_fullscreen))
        )
        assert context.winfo_ismapped()
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", history_turns=0))
        dashboard.update_idletasks()
        assert not context.winfo_ismapped()
        dashboard._apply_ocr_settings(OCRSettings())
        dashboard.update_idletasks()
        assert preview.winfo_ismapped()
        assert not context.winfo_ismapped()
    finally:
        dashboard._apply_ocr_settings(previous_settings)


def test_token_card_only_uses_dashboard_space_with_qwen_presets(panel):
    from core.settings.ocr_settings import PRESETS

    dashboard, _, _ = panel
    previous_settings = dashboard._ocr_settings
    try:
        for qwen_preset, pivot_preset in [("High", "Flash"), ("Ultra", "Medium")]:
            dashboard._apply_ocr_settings(PRESETS[qwen_preset])
            dashboard.update_idletasks()
            assert dashboard.token_card.winfo_manager() == "grid"
            qwen_hook_width = dashboard.hook_card.winfo_width()
            dashboard._show_token_tooltip()

            dashboard._apply_ocr_settings(PRESETS[pivot_preset])
            dashboard.update_idletasks()
            assert not dashboard.token_card.winfo_manager()
            assert not dashboard.token_tooltip.winfo_manager()
            assert dashboard.hook_card.winfo_width() > qwen_hook_width
    finally:
        dashboard._apply_ocr_settings(previous_settings)


@pytest.mark.parametrize("ready", [True, False])
def test_settings_ultra_saves_only_when_required_items_are_ready(panel, tmp_path, monkeypatch, ready):
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, session, _ = panel
    item = SimpleNamespace(label="Qwen GGUF", is_ready=lambda: ready)
    inventory = Mock(side_effect=lambda _root, settings: [item] if settings.flow == "direct" else [])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())

    dashboard.trigger_scan()
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    dialog._choose_preset(3)
    assert dialog.preset_name.cget("text") == "Ultra"
    assert dialog.det_menu.get() == dialog.rec_menu.get() == "PP-OCRv6 Small"
    dialog.save_button.invoke()

    if not ready:
        assert "Qwen GGUF" in dialog.status.cget("text")
        assert "Quản lý mô hình" in dialog.status.cget("text")
        assert dialog.winfo_exists()
        assert OCRSettings.load(tmp_path) == dashboard._ocr_settings == OCRSettings()
        session.close.assert_not_called()
        dialog.destroy()
        return

    deadline = monotonic() + 3
    while dialog.winfo_exists() and monotonic() < deadline:
        dashboard.update()
        sleep(0.01)
    assert not dialog.winfo_exists()
    inventory.assert_called_with(tmp_path, PRESETS["Ultra"])
    assert OCRSettings.load(tmp_path) == dashboard._ocr_settings == PRESETS["Ultra"]
    session.close.assert_called_once()
    assert dashboard._live_session is None


def test_native_advanced_settings_expose_tiny_det_and_rec(panel, monkeypatch):
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        assert not dialog.advanced_frame.winfo_manager()
        for menu in (dialog.det_menu, dialog.rec_menu):
            assert menu in dialog.advanced_scroll.pack_slaves()
            assert "PP-OCRv6 Tiny" in menu.cget("values")
        dialog._toggle_advanced()
        assert dialog.advanced_frame.winfo_manager() == "pack"
    finally:
        dialog.destroy()


def test_native_translation_color_updates_overlay_and_history(panel, tmp_path, monkeypatch):
    import numpy as np

    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui
    from frontend.live.live_overlay import LiveOverlay

    dashboard, session, _ = panel
    saved_settings = OCRSettings()
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", saved_settings)
    pick_color = Mock(return_value=((255, 0, 255), "#ff00ff"))
    monkeypatch.setattr(ocr_settings_window, "askcolor", pick_color)
    overlay = LiveOverlay(dashboard)
    monkeypatch.setattr(dashboard, "_live_overlay", overlay)
    dashboard._live_session = session
    overlay.region = region = (0, 0, 320, 150)
    lines = (SimpleNamespace(box=(10, 15, 170, 37), translation="Bản dịch"),)
    overlay.render(region, lines)
    dashboard.add_history_log("Source", "Bản dịch đã có")

    def rgb_present(frame, rgb):
        pixels = np.asarray(frame)
        return bool(np.any((pixels[:, :, 3] == 255) & np.all(pixels[:, :, :3] == rgb, axis=-1)))

    def assert_history_color(color):
        history = dashboard.history_box
        assert history.tag_cget("translation", "foreground") == color
        assert history.get(*history.tag_ranges("translation")[-2:]) == "Bản dịch đã có"

    try:
        assert overlay.last_frame is not None
        assert rgb_present(overlay.last_frame, (248, 250, 252))

        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        dialog.translation_color_button.invoke()
        pick_color.assert_called_once()
        dialog.save_button.invoke()
        assert OCRSettings.load(tmp_path).translation_color == "#ff00ff"
        assert overlay.last_frame is not None
        assert rgb_present(overlay.last_frame, (255, 0, 255))
        assert not rgb_present(overlay.last_frame, (0, 255, 0))
        assert_history_color("#ff00ff")
        session.close.assert_not_called()

        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        dialog.translation_color_reset.invoke()
        dialog.save_button.invoke()
        assert OCRSettings.load(tmp_path).translation_color is None
        assert overlay.last_frame is not None
        assert rgb_present(overlay.last_frame, (248, 250, 252))
        assert not rgb_present(overlay.last_frame, (255, 0, 255))
        assert_history_color("")
    finally:
        if dashboard._settings_window is not None and dashboard._settings_window.winfo_exists():
            dashboard._settings_window.destroy()
        overlay.close()


def test_native_overlay_appearance_controls_hot_apply_without_restarting_session(panel, tmp_path, monkeypatch):
    import numpy as np

    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui
    from frontend.live.live_overlay import LiveOverlay

    dashboard, session, _ = panel
    saved_settings = OCRSettings()
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", saved_settings)
    overlay = LiveOverlay(dashboard)
    monkeypatch.setattr(dashboard, "_live_overlay", overlay)
    dashboard._live_session = session
    region = (0, 0, 420, 180)
    lines = (SimpleNamespace(box=(10, 20, 320, 46), translation="Phụ đề kiểm tra giao diện"),)

    try:
        overlay.prepare(region)
        overlay.render(region, lines)
        before_box = overlay.rendered_boxes[0]
        before_pixels = np.asarray(overlay.last_frame)
        assert np.any((before_pixels[:, :, 3] == 255) & np.all(before_pixels[:, :, :3] == (11, 13, 20), axis=-1))

        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        assert dialog.font_scale_menu.get() == "100%"
        assert round(dialog.bg_opacity_slider.get()) == 75
        assert dialog.bg_opacity_value.cget("text") == "75%"
        assert bool(dialog.text_outline_switch.get()) is True
        assert dialog.idle_timeout_entry.get() == "5000"

        dialog.font_scale_menu.set("130%")
        dialog.bg_opacity_slider.set(40)
        dialog._on_bg_opacity_change(40)
        assert dialog.bg_opacity_value.cget("text") == "40%"
        dialog.text_outline_switch.toggle()
        assert bool(dialog.text_outline_switch.get()) is False
        dialog.idle_timeout_entry.delete(0, "end")
        dialog.idle_timeout_entry.insert(0, "8000")

        dialog.save_button.invoke()
        assert not dialog.winfo_exists()

        saved = OCRSettings.load(tmp_path)
        assert saved.overlay_font_scale == 130
        assert saved.overlay_bg_opacity == 40
        assert saved.overlay_text_outline is False
        assert saved.overlay_idle_timeout_ms == 8000
        assert overlay._idle_timeout_ms == 8000
        assert dashboard._ocr_settings == saved
        session.close.assert_not_called()

        after_box = overlay.rendered_boxes[0]
        after_pixels = np.asarray(overlay.last_frame)
        assert (after_box[3] - after_box[1]) > (before_box[3] - before_box[1])
        assert not np.any(np.all(after_pixels[:, :, :3] == (11, 13, 20), axis=-1))
        assert np.any((after_pixels[:, :, 3] == round(255 * 0.40)) & np.all(after_pixels[:, :, :3] == (22, 25, 37), axis=-1))

        dashboard.btn_settings.invoke()
        reopened = dashboard._settings_window
        assert reopened.font_scale_menu.get() == "130%"
        assert round(reopened.bg_opacity_slider.get()) == 40
        assert reopened.bg_opacity_value.cget("text") == "40%"
        assert bool(reopened.text_outline_switch.get()) is False
        assert reopened.idle_timeout_entry.get() == "8000"
    finally:
        if dashboard._settings_window is not None and dashboard._settings_window.winfo_exists():
            dashboard._settings_window.destroy()
        overlay.close()


def test_native_settings_clamps_height_and_keeps_save_visible_on_1366x768(panel, tmp_path, monkeypatch):
    import win32con
    import win32gui

    from core.settings.ocr_settings import PRESETS
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [
        SimpleNamespace(label="Qwen3.5-4B GGUF", is_ready=lambda: False),
        SimpleNamespace(label="PP-OCRv6 Medium Det", is_ready=lambda: False),
    ])
    monkeypatch.setattr(
        ocr_settings_window.OCRSettingsWindow,
        "_work_area",
        lambda self, anchor=None: (0, 0, 1366, 720),
    )
    dashboard.geometry("+400+260")
    dashboard.update_idletasks()
    dialog = ocr_settings_window.OCRSettingsWindow(
        dashboard,
        tmp_path,
        PRESETS["High"],
        "VI",
        Mock(),
        on_update=lambda _action: {
            "enabled": True,
            "busy": False,
            "ready": True,
            "status": "Update ready",
            "labels": {"automatic": "Auto update", "check": "Check", "install": "Install"},
        },
    )
    try:
        deadline = monotonic() + 2
        while not dialog.save_button.winfo_ismapped() and monotonic() < deadline:
            dialog.update()
            sleep(0.01)
        hwnd = win32gui.GetAncestor(dialog.winfo_id(), win32con.GA_ROOT)
        assert dialog.save_button.winfo_ismapped()
        assert dialog.winfo_rooty() >= 0
        assert dialog.save_button.winfo_rooty() + dialog.save_button.winfo_height() <= 720
        assert win32gui.GetWindowRect(hwnd)[3] <= 720

        dialog._toggle_advanced()
        dialog.update()
        assert dialog.save_button.winfo_ismapped()
        assert dialog.save_button.winfo_rooty() + dialog.save_button.winfo_height() <= 720
        assert win32gui.GetWindowRect(hwnd)[3] <= 720
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_native_settings_accept_typed_history_turns(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(flow="direct", history_turns=3))
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        assert dialog.history_entry.get() == "3"
        for invalid in ("", "51", "-1", "2.5"):
            dialog.history_entry.delete(0, "end")
            dialog.history_entry.insert(0, invalid)
            dialog.save_button.invoke()
            assert dialog.winfo_exists()
            assert "0" in dialog.status.cget("text") and "50" in dialog.status.cget("text")
        dialog.history_entry.delete(0, "end")
        dialog.history_entry.insert(0, "50")
        dialog.save_button.invoke()
        assert not dialog.winfo_exists()
        assert OCRSettings.load(tmp_path).history_turns == dashboard._ocr_settings.history_turns == 50
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_native_advanced_qwen_options_follow_preset(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import PRESETS, OCRSettings
    from core.setup.setup_models import qwen_quant_options
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    dialog = ocr_settings_window.OCRSettingsWindow(dashboard, tmp_path, PRESETS["High"], "VI", Mock())
    try:
        dialog._toggle_advanced()
        dialog.update_idletasks()
        assert dialog.advanced_frame.winfo_reqheight() < dialog.advanced_scroll.winfo_reqheight()
        assert dialog.quant_menu.get() == "Q4_K_M"
        assert dialog.thinking_checkbox.get() == dialog.vision_checkbox.get() == 0
        assert dialog.vision_checkbox.cget("state") == "normal"
        unavailable_in_ultimate = next(quant for quant in qwen_quant_options("2b") if quant not in qwen_quant_options("27b"))
        dialog.quant_menu.set(unavailable_in_ultimate)
        dialog.thinking_checkbox.toggle()
        dialog.vision_checkbox.toggle()
        assert dialog._selection().qwen_vision is True
        assert f"Qwen3.5-2B {unavailable_in_ultimate}" in dialog.summary.cget("text")

        dialog._choose_preset(5)
        assert dialog.quant_menu.get() == "Q4_K_M"
        assert dialog.vision_checkbox.cget("state") == "normal"
        assert dialog.vision_checkbox.get() == 1
        dialog.save_button.invoke()
        saved = OCRSettings.load(tmp_path)
        assert saved.preset == "Ultimate"
        assert saved.qwen_thinking is True and saved.qwen_vision is True
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_settings_interface_defaults_to_native_and_can_switch_to_web(panel, tmp_path, monkeypatch):
    from frontend.settings import ocr_settings_window
    from frontend import ui
    from core.settings.ocr_settings import OCRSettings

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    stop_live = Mock()
    monkeypatch.setattr(dashboard, "_stop_live", stop_live)
    host = Mock()
    monkeypatch.setattr(ui, "WebSettingsWindow", host)
    dashboard.btn_settings.invoke()
    native = dashboard._settings_window
    host.assert_not_called()
    assert native.interface_menu.get() == "Tối giản"
    native.interface_menu.set("Nâng cao")
    native.save_button.invoke()
    assert OCRSettings.load(tmp_path).settings_interface == "advanced"
    stop_live.assert_not_called()
    dashboard.btn_settings.invoke()
    host.assert_called_once()
    host.call_args.args[3]()


def test_dashboard_uses_one_web_settings_window_and_falls_back_on_startup_failure(panel, tmp_path, monkeypatch):
    from frontend import ui
    from frontend.settings.ocr_settings_window import OCRSettingsWindow
    from core.settings.ocr_settings import OCRSettings

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(settings_interface="advanced"))
    window = Mock()
    constructor = Mock(return_value=window)
    monkeypatch.setattr(ui, "WebSettingsWindow", constructor)
    dashboard.btn_settings.invoke()
    dashboard.btn_settings.invoke()
    constructor.assert_called_once()
    window.focus_set.assert_called_once()

    _, request, fallback, closed = constructor.call_args.args
    reply = Mock()
    request("bootstrap", None, reply)
    assert len(reply.call_args.args[0]["presets"]) == 7
    fallback()
    closed()
    assert isinstance(dashboard._settings_window, OCRSettingsWindow)
    assert not dashboard.attributes("-disabled")
    dashboard._settings_window.destroy()


def test_web_rules_quick_close_replies_and_cancels_window_timers(panel, tmp_path):
    from frontend.settings.web_settings import WebSettingsSession

    dashboard, _, _ = panel
    session = WebSettingsSession(dashboard, tmp_path, dashboard._ocr_settings, "VI", Mock())
    reply = Mock()
    session.request("manage_rules", None, reply)
    editor = session._rules_window
    timers = {
        job for job in dashboard.tk.call("after", "info")
        if dashboard.tk.call("after", "info", job)[0] in editor._tclCommands
    }
    editor.destroy()
    reply.assert_called_once()
    assert session._rules_window is None
    assert dashboard.grab_current() is None
    assert not timers.intersection(dashboard.tk.call("after", "info"))


def test_web_rule_deletion_updates_the_settings_bridge(panel, tmp_path, monkeypatch):
    from dataclasses import replace
    from tkinter import messagebox

    from core.settings.ocr_settings import OCRSettings
    from core.settings.qwen_rules import load_rule_slots, save_rule_slot
    from frontend.settings import web_settings

    dashboard, _, _ = panel
    rule = save_rule_slot(tmp_path, name="Shared rule", text="Old text")
    original = OCRSettings(flow="direct", qwen_rule=rule, crop_rule_slots=(rule.id, "", ""))
    original.save(tmp_path)
    monkeypatch.setattr(messagebox, "askyesno", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(web_settings, "selection_status", lambda *_args, **_kwargs: ("", ""))
    applied = Mock()
    session = web_settings.WebSettingsSession(dashboard, tmp_path, original, "EN", applied)
    reply = Mock()
    session.request("manage_rules", None, reply)
    try:
        session._rules_window.delete_button.invoke()
    finally:
        session.close()

    reply.assert_called_once_with({"rule_name": None})
    applied.assert_called_once_with(OCRSettings(flow="direct"))
    assert not load_rule_slots(tmp_path)
    bootstrap = Mock()
    session.request("bootstrap", None, bootstrap)
    draft = bootstrap.call_args.args[0]["settings"] | {"history_turns": 3}
    session.request("save", draft, Mock())
    assert OCRSettings.load(tmp_path) == replace(OCRSettings(flow="direct"), history_turns=3)


@pytest.mark.parametrize("preset", [None, "Ultra", "Extreme", "Ultimate"])
def test_web_rule_editor_uses_the_draft_preset_colors(panel, tmp_path, preset):
    from frontend.settings.ocr_settings_window import _PRESET_APPEARANCES
    from frontend.settings.web_settings import WebSettingsSession

    dashboard, _, _ = panel
    session = WebSettingsSession(dashboard, tmp_path, dashboard._ocr_settings, "VI", Mock())
    session.request("manage_rules", {"theme_preset": preset}, Mock())
    try:
        editor = session._rules_window
        if preset:
            theme = _PRESET_APPEARANCES[preset]
            assert editor.heading.cget("text_color") == theme.ink
            assert editor.slot_menu.cget("fg_color") == theme.control
            assert editor.name_entry.cget("border_color") == theme.border
            assert editor.save_button.cget("fg_color") == theme.control
        else:
            assert editor.save_button.cget("fg_color") == editor.slot_menu.cget("fg_color")
    finally:
        session.close()


def test_dashboard_stays_blocked_after_closing_web_rules(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(settings_interface="advanced"))
    mock_window = Mock()
    host = Mock(return_value=mock_window)
    monkeypatch.setattr(ui, "WebSettingsWindow", host)
    start_live = Mock()
    monkeypatch.setattr(dashboard, "_start_live", start_live)
    dashboard.btn_settings.invoke()
    _, request, _, closed = host.call_args.args
    try:
        reply = Mock()
        request("manage_rules", None, reply)
        rule_editor = dashboard.grab_current()
        rule_editor.tk.call(rule_editor.protocol("WM_DELETE_WINDOW"))
        reply.assert_called_once()
        assert dashboard._settings_window is mock_window
        assert dashboard.attributes("-disabled")
        dashboard.trigger_scan()
        start_live.assert_not_called()
    finally:
        closed()
    assert not dashboard.attributes("-disabled")
    dashboard.trigger_scan()
    start_live.assert_called_once()


def test_advanced_direct_flow_retains_context_and_marks_a_custom_preset(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    dialog.advanced_button.invoke()
    dialog._choose_preset(3)
    dialog.det_menu.set("PP-OCRv6 Medium")
    dialog._update_selection()
    assert dialog.preset_name.cget("text") == "Tùy chỉnh"
    assert dialog.context_entry.winfo_manager()
    dialog.context_text.set("25001")
    dialog.save_button.invoke()
    assert dialog.winfo_exists()
    assert OCRSettings.load(tmp_path).flow == "pivot"
    dialog.context_text.set("5200")
    dialog.save_button.invoke()
    assert not dialog.winfo_exists()
    assert OCRSettings.load(tmp_path) == OCRSettings(
        det="medium", rec="small", flow="direct", qwen_context=5200, qwen_quant="UD-Q5_K_XL",
    )


def test_preset_slider_has_six_stops_and_thumb_reaches_both_ends(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        slider = dialog.slider
        canvas = slider.canvas
        deadline = monotonic() + 2
        while not canvas.winfo_ismapped() and monotonic() < deadline:
            dashboard.update()
            sleep(0.01)
        assert canvas.winfo_ismapped()
        assert [button.cget("text") for button in dialog.preset_buttons] == [
            "Flash", "Medium", "High", "Ultra", "Extreme", "Ultimate", "Singularity",
        ]
        assert len(canvas.find_withtag("preset-marker")) == 7

        def track_bounds():
            track_x = [
                x for item in canvas.find_withtag("preset-track") for x in canvas.coords(item)[::2]
            ]
            return min(track_x), max(track_x)

        def thumb_bounds():
            left, _, right, _ = canvas.coords("preset-thumb")
            return left, right

        left, right = track_bounds()
        assert thumb_bounds()[0] == pytest.approx(left, abs=1)

        y = canvas.winfo_height() // 2
        dialog.interface_menu.set("Nâng cao")
        dialog.animation_switch.toggle()
        _, _, start, travel = slider._geometry()

        def drag_to(position):
            canvas.event_generate("<B1-Motion>", x=round(start + travel * position / 6), y=y)

        canvas.event_generate("<Button-1>", x=int(left), y=y)
        drag_to(2.6)
        assert slider.get() == 2
        canvas.event_generate("<ButtonRelease-1>", x=round(start + travel * 2.6 / 6), y=y)
        assert slider.get() == 2
        canvas.event_generate("<Button-1>", x=round(start + travel * 2 / 6), y=y)
        drag_to(2.8)
        assert slider.get() == 3
        drag_to(3.6)
        assert slider.get() == 3
        drag_to(3.8)
        assert slider.get() == 4
        drag_to(4.8)
        assert slider.get() == 4
        drag_to(5.0)
        assert slider.get() == 5
        assert dialog.preset_name.cget("text") == "Ultimate"
        assert "Qwen3.8-27B" in dialog.summary.cget("text")
        drag_to(5.8)
        assert slider.get() == 5
        canvas.event_generate("<ButtonRelease-1>", x=round(start + travel * 5.8 / 6), y=y)

        canvas.event_generate("<Button-1>", x=int(left), y=y)
        canvas.event_generate("<B1-Motion>", x=int(right), y=y)
        canvas.event_generate("<ButtonRelease-1>", x=int(right), y=y)
        assert slider.get() == 6
        assert dialog.preset_name.cget("text") == "Singularity"
        assert "Singularity · Live Medium · Q4_K_M · Live EAGLE 3 v5" in dialog.summary.cget("text")
        assert "Nhật → Việt · Anh → Việt" in dialog.summary.cget("text")
        assert dialog.save_button.cget("state") == "disabled"
        assert "Live EAGLE 3 v5 · Q4_K_M (Singularity · Live Medium)" in dialog.status.cget("text")
        dialog._save()
        assert dialog.winfo_exists()
        assert not (tmp_path / "config" / "settings.json").exists()

        deadline = monotonic() + 1
        while thumb_bounds()[1] < right - 1 and monotonic() < deadline:
            dashboard.update()
            sleep(0.01)
        assert thumb_bounds()[1] == pytest.approx(right, abs=1)

        dialog.preset_buttons[4].invoke()
        assert slider.get() == 4
        assert dialog.preset_name.cget("text") == "Extreme"
        assert dialog.save_button.cget("state") == "normal"

        # Native OCRSettingsWindow Singularity interactions: Vision disabled, Q5_K_M narrows spec to v4, custom edits, flow switch
        dialog.vision_checkbox.select()
        dialog._update_selection()
        assert bool(dialog.vision_checkbox.get()) is True
        dialog.preset_buttons[6].invoke()
        assert slider.get() == 6
        assert bool(dialog.vision_checkbox.get()) is False
        assert dialog.vision_checkbox.cget("state") == "disabled"
        assert dialog.vision_hint.winfo_manager()
        assert dialog.singularity_deck.winfo_manager()
        dialog.sing_quant_menu.set("Q5_K_M")
        dialog._on_singularity_quant_change("Q5_K_M")
        assert dialog.preset_name.cget("text") == "Singularity"
        assert list(dialog.sing_spec_menu.cget("values")) == ["Không", "Live EAGLE 3 v4"]
        assert dialog.sing_spec_menu.get() == "Live EAGLE 3 v4"
        assert "Live EAGLE 3 v4 · Q5_K_M (Singularity · Live Medium)" in dialog.status.cget("text")
        dialog.det_menu.set("PP-OCRv6 Medium")
        dialog._update_selection()
        assert slider.get() == 6
        assert dialog.preset_name.cget("text") == "Tùy chỉnh"
        assert dialog.save_button.cget("state") == "disabled"
        assert "Live EAGLE 3 v4 · Q5_K_M" in dialog.status.cget("text")
        dialog.flow_menu.set("Nhật → Việt · Anh → Việt (NLLB + VinAI)")
        dialog._update_selection()
        assert slider.get() == 1
        assert dialog.save_button.cget("state") == "normal"
    finally:
        dialog.destroy()


def test_tkinter_singularity_model_deck_controls_dedup_and_speculative_isolation(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(
        dashboard, "_ocr_settings",
        OCRSettings(
            flow="direct", qwen_model="4b", qwen_quant="UD-Q5_K_XL",
            qwen_speculative="eagle3_v2", settings_interface="advanced", animation_enabled=True,
        ),
    )
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        # 1. On Ultra: Singularity deck hidden, all 5 Advanced Qwen controls packed inside context_frame
        assert not dialog.singularity_deck.winfo_manager()
        for widget in (
            dialog._quant_row, dialog._backend_row, dialog._speculative_row,
            dialog._temperature_row, dialog.temperature_hint,
            dialog.active_rule_label, dialog._shared_rule_hint, dialog.manage_rules_button,
        ):
            assert widget.winfo_manager(), f"Expected {widget} to be packed on Ultra"

        # 2. Switch to Singularity: deck appears in self.levels, 5 duplicate blocks hide in context_frame
        dialog.preset_buttons[6].invoke()
        assert dialog.singularity_deck.winfo_manager()
        for widget in (
            dialog._quant_row, dialog._backend_row, dialog._speculative_row, dialog.speculative_hint,
            dialog._temperature_row, dialog.temperature_hint,
            dialog.active_rule_label, dialog._shared_rule_hint, dialog.manage_rules_button,
        ):
            assert not widget.winfo_manager(), f"Expected {widget} to hide inside Advanced on Singularity"

        assert list(dialog.sing_model_menu.cget("values")) == ["Singularity · Live Medium"]
        assert list(dialog.sing_quant_menu.cget("values")) == ["IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
        assert list(dialog.sing_spec_menu.cget("values")) == ["Không", "Live EAGLE 3 v4", "Live EAGLE 3 v5"]
        assert dialog.sing_spec_menu.get() == "Live EAGLE 3 v5"
        assert "Singularity · Live Medium · Q4_K_M · Live EAGLE 3 v5" in dialog.summary.cget("text")

        # 3. Switch Quant & EAGLE 3 v4 across quants -> keeps Singularity badge and updates summary
        dialog.sing_quant_menu.set("IQ4_XS")
        dialog._on_singularity_quant_change("IQ4_XS")
        assert list(dialog.sing_spec_menu.cget("values")) == ["Không", "Live EAGLE 3 v4", "Live EAGLE 3 v5"]
        dialog.sing_spec_menu.set("Live EAGLE 3 v4")
        dialog._on_singularity_spec_change("Live EAGLE 3 v4")
        assert dialog.preset_name.cget("text") == "Singularity"
        assert "Singularity · Live Medium · IQ4_XS · Live EAGLE 3 v4" in dialog.summary.cget("text")

        dialog.sing_spec_menu.set("Không")
        dialog._on_singularity_spec_change("Không")
        assert "EAGLE" not in dialog.summary.cget("text")
        assert "Singularity · Live Medium · IQ4_XS" in dialog.summary.cget("text")
        assert dialog.save_button.cget("state") == "normal"

        # 4. Edit GPU backend and Temperature from Singularity deck -> syncs with standard Qwen controls
        dialog.sing_spec_menu.set("Live EAGLE 3 v5")
        dialog._on_singularity_spec_change("Live EAGLE 3 v5")
        dialog.sing_backend_menu.set("CUDA 12 (NVIDIA)")
        dialog._on_singularity_backend_change("CUDA 12 (NVIDIA)")
        dialog.sing_temp_slider.set(0.4)
        dialog._on_singularity_temp_change(0.4)
        assert dialog.sing_temp_value.cget("text") == "0.4"
        assert dialog.temperature_value.cget("text") == "0.4"
        assert dialog.backend_menu.get() == "CUDA 12 (NVIDIA)"

        # 4b. Installing IQ4_XS v5 draft unlocks Save, persists Singularity, and re-opening restores without StopIteration
        from core.setup.setup_models import qwen_eagle3_v5_path
        draft_file = qwen_eagle3_v5_path(tmp_path, "4b-live-v1", "IQ4_XS")
        draft_file.parent.mkdir(parents=True, exist_ok=True)
        draft_file.write_bytes(b"GGUF")
        dialog._update_selection()
        assert dialog.save_button.cget("state") == "normal"
        sel_sing = dialog._selection()
        assert sel_sing is not None
        assert (sel_sing.qwen_model, sel_sing.qwen_quant, sel_sing.qwen_speculative) == ("4b-live-v1", "IQ4_XS", "eagle3_v5")

        # 5. Leave Singularity back to Ultra: deck hides, 5 Advanced blocks restore,
        #    backend/temp carry over, standard speculative restores to Live EAGLE 3 v2 (no v5 leak!), and Save works
        dialog.preset_buttons[3].invoke()
        assert not dialog.singularity_deck.winfo_manager()
        for widget in (
            dialog._quant_row, dialog._backend_row, dialog._speculative_row,
            dialog._temperature_row, dialog.temperature_hint,
            dialog.active_rule_label, dialog._shared_rule_hint, dialog.manage_rules_button,
        ):
            assert widget.winfo_manager(), f"Expected {widget} to restore on Ultra"
        assert dialog.backend_menu.get() == "CUDA 12 (NVIDIA)"
        assert dialog.temperature_value.cget("text") == "0.4"
        assert dialog.speculative_menu.get() == "Live EAGLE 3 v2"
        sel = dialog._selection()
        assert sel is not None
        assert sel.qwen_backend == "cuda"
        assert sel.qwen_temperature == 0.4
        assert sel.qwen_speculative == "eagle3_v2"
    finally:
        dialog.destroy()

    # 6. Re-open Tkinter Settings when saved settings are Singularity (IQ4_XS + eagle3_v5) -> no StopIteration crash
    monkeypatch.setattr(
        dashboard, "_ocr_settings",
        OCRSettings(
            det="small", rec="small", flow="direct",
            qwen_model="4b-live-v1", qwen_quant="IQ4_XS", qwen_speculative="eagle3_v5",
        ),
    )
    dashboard.btn_settings.invoke()
    reopened = dashboard._settings_window
    try:
        assert reopened.preset_name.cget("text") == "Singularity"
        assert reopened.singularity_deck.winfo_manager()
        assert reopened.sing_quant_menu.get() == "IQ4_XS"
        assert reopened.sing_spec_menu.get() == "Live EAGLE 3 v5"
        assert reopened.speculative_menu.get() == "Không"
        assert reopened.save_button.cget("state") == "normal"
    finally:
        reopened.destroy()


def test_tkinter_singularity_deck_review_fixes_multi_model_order_and_save(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    v2_spec = ocr_settings_window._SingularityModel(
        id="4b-live-v2-vision",
        label="Singularity Live v2 Vision",
        quants=("Q5_K_M", "Q8_0"),
        default_quant="Q5_K_M",
        speculatives=("none", "eagle3_v6"),
        default_speculative="eagle3_v6",
        supports_vision=True,
        supports_thinking=True,
    )
    models = (*ocr_settings_window.SINGULARITY_MODELS, v2_spec)
    monkeypatch.setattr(ocr_settings_window, "SINGULARITY_MODELS", models)
    monkeypatch.setattr(ocr_settings_window, "_SINGULARITY_MODELS_BY_ID", {m.id: m for m in models})
    monkeypatch.setattr(
        ocr_settings_window, "_QWEN_MODEL_NAMES",
        {**ocr_settings_window._QWEN_MODEL_NAMES, v2_spec.id: v2_spec.label},
    )
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(
        panel[0], "_ocr_settings",
        OCRSettings(
            flow="direct", qwen_model="4b", qwen_quant="UD-Q5_K_XL",
            qwen_speculative="eagle3_v3", qwen_thinking=True,
            settings_interface="advanced", animation_enabled=True,
        ),
    )
    dashboard = panel[0]
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        # 1. Record baseline Ultra context_frame pack order
        ultra_order = list(dialog.context_frame.pack_slaves())

        # 2. Switch Ultimate -> Singularity -> verify _ultimate_sky hides & Thinking disabled on 4b-live-v1
        dialog.preset_buttons[5].invoke()
        assert dialog._ultimate_sky is not None and dialog._ultimate_sky.winfo_manager()
        dialog.preset_buttons[6].invoke()
        assert not dialog._ultimate_sky.winfo_manager()
        assert bool(dialog.thinking_checkbox.get()) is False
        assert dialog.thinking_checkbox.cget("state") == "disabled"
        assert dialog.vision_checkbox.cget("state") == "disabled"

        # 3. Switch to 2nd Singularity model (v2-vision): default_quant=Q5_K_M, Vision+Thinking enabled, eagle3_v6 works!
        dialog.sing_model_menu.set("Singularity Live v2 Vision")
        dialog._on_singularity_model_change("Singularity Live v2 Vision")
        assert dialog.sing_quant_menu.get() == "Q5_K_M"
        assert dialog.quant_menu.get() == "Q5_K_M"
        assert dialog.vision_checkbox.cget("state") == "normal"
        assert dialog.thinking_checkbox.cget("state") == "normal"
        assert list(dialog.sing_spec_menu.cget("values")) == ["Không", "eagle3_v6"]
        assert dialog.sing_spec_menu.get() == "eagle3_v6"
        dialog.sing_spec_menu.set("Không")
        dialog._on_singularity_spec_change("Không")
        assert dialog._singularity_speculative == "none"
        dialog.sing_spec_menu.set("eagle3_v6")
        dialog._on_singularity_spec_change("eagle3_v6")
        assert dialog._singularity_speculative == "eagle3_v6"

        # 4. Repeated preset hops preserve exact context_frame pack_slaves() order when back on Ultra
        for idx in (3, 6, 4, 0, 2, 3):
            dialog.preset_buttons[idx].invoke()
        assert dialog.thinking_checkbox.cget("state") == "normal"
        dialog.thinking_checkbox.select()
        dialog._update_selection()
        assert list(dialog.context_frame.pack_slaves()) == ultra_order
        assert dialog.speculative_menu.get() == "Live EAGLE 3 v3"

        # 5. Re-enter Singularity, switch flow_menu to NLLB + VinAI, and _save() cleanly (no eagle3_v5/v6 leak)
        dialog.preset_buttons[6].invoke()
        dialog.flow_menu.set("Nhật → Việt · Anh → Việt (NLLB + VinAI)")
        dialog._update_selection()
        assert not dialog.singularity_deck.winfo_manager()
        assert dialog.save_button.cget("state") == "normal"
        dialog._save()
        assert not dialog.winfo_exists()
        saved = OCRSettings.load(tmp_path)
        assert saved.flow == "nllb-vinai"
        assert saved.qwen_speculative == "eagle3_v3"
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_settings_tier_text_colors_follow_preset_and_reset(panel, tmp_path, monkeypatch):
    from colorsys import rgb_to_hsv
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        def text_hsv(widget):
            color = widget.cget("text_color")
            if isinstance(color, (tuple, list)):
                color = color[1]  # Settings uses dark appearance.
            rgb = tuple(component / 65535 for component in widget.winfo_rgb(color))
            return rgb_to_hsv(*rgb)

        def colors():
            labels = (dialog.title_label, dialog.preset_name, dialog.summary,
                      *dialog._field_labels.values(), dialog.context_label, dialog.active_rule_label)
            return tuple(text_hsv(label) for label in labels)

        dialog.interface_menu.set("Nâng cao")
        dialog.animation_switch.toggle()
        neutral = None
        for index, family in [(0, None), (1, None), (2, None), (3, (0.70, 0.88)),
                              (4, (0.24, 0.48)), (5, (0.04, 0.16)), (6, (0.08, 0.16)), (0, None)]:
            dialog.preset_buttons[index].invoke()
            assert dialog.preset_name.winfo_manager()
            current = colors()
            assert all(value >= 0.55 for _, _, value in current)
            if family is None:
                if neutral is None:
                    neutral = current
                assert current == neutral
            else:
                assert all(family[0] <= hue <= family[1] and saturation >= 0.1
                           for hue, saturation, _ in current)

        dialog.preset_buttons[3].invoke()
        ultra = colors()
        dialog.det_menu.set("PP-OCRv6 Medium")
        dialog._update_selection()
        assert dialog.preset_name.cget("text") == "Tùy chỉnh"
        assert colors() == ultra
        dialog.flow_menu.set("Nhật → Anh → Việt")
        dialog._update_selection()
        assert colors() == neutral
    finally:
        dialog.destroy()


def test_settings_cancels_tier_animation_when_closed(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        dialog.preset_buttons[3].invoke()
        dialog.interface_menu.set("Nâng cao")
        dialog.animation_switch.toggle()
        deadline = monotonic() + 2
        while not dialog._appearance_job and monotonic() < deadline:
            dashboard.update()
            sleep(0.01)
        job = dialog._appearance_job
        assert job
        assert job in dashboard.tk.call("after", "info")
        dialog.destroy()
        assert job not in dashboard.tk.call("after", "info")
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


@pytest.mark.parametrize("index, flow", [(0, "pivot"), (1, "nllb-vinai")])
def test_flash_and_medium_lock_their_flow_while_allowing_ocr_edits(panel, tmp_path, monkeypatch, index, flow):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    dialog._choose_preset(index)
    assert dialog.flow_menu.cget("state") == "disabled"
    dialog.det_menu.set("PP-OCRv6 Medium" if index == 0 else "PP-OCRv6 Small")
    if index == 0:
        dialog.ja_menu.set("NLLB-200 Distilled 600M")
    dialog._update_selection()
    assert dialog.flow_menu.cget("state") == "disabled"
    assert dialog._selection().flow == flow
    dialog.save_button.invoke()
    saved = OCRSettings.load(tmp_path)
    assert saved.flow == flow
    assert saved.det == ("medium" if index == 0 else "small")
    assert saved.ja_model == ("nllb" if index == 0 else "mitsua")


@pytest.mark.parametrize("index, model, label", [
    (2, "2b", "Qwen3.5-2B Q4_K_M"),
    (3, "4b", "Qwen3.5-4B UD-Q5_K_XL"),
    (4, "9b", "Qwen3.5-9B Q4_K_M"),
    (5, "27b", "Qwen3.8-27B Q4_K_M"),
])
def test_qwen_preset_preserves_variant_through_advanced_and_rule_changes(panel, tmp_path, monkeypatch, index, model, label):
    from core.settings.ocr_settings import OCRSettings
    from core.settings.qwen_rules import QwenRule
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    dialog._choose_preset(index)
    assert label in dialog.summary.cget("text")
    assert label in dialog.context_label.cget("text")
    assert dialog.flow_menu.cget("state") == "normal"
    dialog.flow_menu.set("Nhật → Anh → Việt")
    dialog._update_selection()
    dialog.flow_menu.set("Nhật → Việt · Anh → Việt")
    dialog.det_menu.set("PP-OCRv6 Small")
    dialog._select_rule(QwenRule("a" * 32, "Rule", "Text"))
    dialog.context_text.set("5200")
    dialog._update_selection()
    dialog.save_button.invoke()
    saved = OCRSettings.load(tmp_path)
    assert saved.qwen_model == model
    assert saved.qwen_context == 5200
    assert saved.qwen_rule == QwenRule("a" * 32, "Rule", "Text")


def test_matching_medium_by_advanced_edits_locks_the_flow(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import PRESETS
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", PRESETS["High"])
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        dialog.flow_menu.set("Nhật → Việt · Anh → Việt (NLLB + VinAI)")
        dialog.det_menu.set("PP-OCRv6 Medium")
        dialog._update_selection()
        assert dialog.preset_name.cget("text") == "Medium"
        assert dialog.flow_menu.cget("state") == "disabled"
        assert "NLLB Custom ONNX · VinAI v2\nNhật → Việt · Anh → Việt" in dialog.summary.cget("text")
        assert not dialog.pivot_frame.winfo_manager()
        assert not dialog.context_frame.winfo_manager()
    finally:
        dialog.destroy()


def test_high_missing_model_blocks_save_with_warning(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings())
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda _root, settings: [
        SimpleNamespace(label="Qwen 2B", is_ready=lambda: False)
    ] if settings.qwen_model == "2b" and settings.flow == "direct" else [])
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    dialog._choose_preset(2)
    assert dialog.save_button.cget("state") == "disabled"
    dialog.save_button.invoke()
    assert dialog.winfo_exists()
    assert "Qwen 2B" in dialog.status.cget("text")
    assert OCRSettings.load(tmp_path) == OCRSettings()
    dialog.destroy()


def test_missing_qwen_speculative_joins_yellow_warning_and_disables_save(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import PRESETS
    from core.setup.setup_models import qwen_eagle3_v3_path
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", PRESETS["Ultra"])
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        dialog.advanced_button.invoke()
        assert dialog.save_button.cget("state") == "normal"

        dialog.speculative_menu.set("Live EAGLE 3 v3")
        dialog._update_selection()
        assert not dialog.speculative_hint.winfo_manager()
        assert "Live EAGLE 3 v3 (Qwen 4B)" in dialog.status.cget("text")
        assert dialog.status.cget("text_color") == "#f9e2af"
        assert dialog.save_button.cget("state") == "disabled"

        # Switching back to "Không" clears the yellow warning and unlocks Save.
        dialog.speculative_menu.set("Không")
        dialog._update_selection()
        assert dialog.status.cget("text") == ""
        assert dialog.save_button.cget("state") == "normal"

        # Installing the draft GGUF allows selecting and saving Live EAGLE 3 v3.
        draft_file = qwen_eagle3_v3_path(tmp_path, "4b")
        draft_file.parent.mkdir(parents=True, exist_ok=True)
        draft_file.write_bytes(b"gguf")
        dialog.speculative_menu.set("Live EAGLE 3 v3")
        dialog._update_selection()
        assert dialog.status.cget("text") == ""
        assert dialog.save_button.cget("state") == "normal"
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_sidebar_setup_offers_missing_nllb_after_medium_save_is_blocked(panel, tmp_path, monkeypatch):
    from core.setup import setup_models
    from core.settings.ocr_settings import PRESETS
    from frontend.setup import model_manager
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", PRESETS["Flash"])
    for manifest in ("requirements.txt", "requirements-nodeps.txt", "requirements-live.txt"):
        (tmp_path / manifest).touch()
    monkeypatch.setattr(setup_models, "_ready_path", lambda root, env, model: (
        None if model.key == "translate-ja-vi-nllb-custom" else tmp_path
    ))

    dashboard.btn_settings.invoke()
    settings = dashboard._settings_window
    try:
        settings._choose_preset(1)
        settings.save_button.invoke()
        assert "NLLB" in settings.status.cget("text")
        assert dashboard._ocr_settings == PRESETS["Flash"]
    finally:
        settings.destroy()

    open_manager = Mock()
    monkeypatch.setattr(model_manager, "run_model_manager", open_manager)
    dashboard.btn_setup.invoke()
    open_manager.assert_called_once()
    call = open_manager.call_args
    resource = next(resource for resource in call.args[0].resources
                    if resource.item.key == setup_models.NLLB_CUSTOM_MODEL_KEY)
    assert resource.section == "models" and not resource.item.is_ready()
    assert call.kwargs["parent"] is dashboard
    assert call.kwargs["lang"] == dashboard.current_lang


def test_setup_changes_protect_active_capture_then_release_idle_worker(panel, monkeypatch):
    from frontend.setup import model_manager

    dashboard, session, _ = panel
    close_worker = Mock()
    monkeypatch.setattr(dashboard, "_close_live_session", close_worker)
    monkeypatch.setattr(dashboard, "_live_region", (0, 0, 100, 100))

    def open_manager(_catalog, *, parent, lang, prepare_change):
        assert parent is dashboard and lang == parent.current_lang
        assert prepare_change() is False
        close_worker.assert_not_called()
        parent._live_region = None
        parent._once_request_id = 1
        assert prepare_change() is False
        parent._once_request_id = None
        parent._start_live()
        session.start.assert_not_called()
        assert prepare_change() is True
        close_worker.assert_called_once()

    monkeypatch.setattr(model_manager, "run_model_manager", open_manager)
    dashboard._open_model_setup()
    assert not dashboard._setup_open


def test_setup_changes_wait_for_retired_worker(panel, monkeypatch):
    dashboard, _, _ = panel
    worker = Mock(model_shutdown_complete=False)
    monkeypatch.setattr(dashboard, "_live_session", worker)

    assert dashboard._prepare_setup_change() is not True
    worker.close.assert_called_once_with()
    assert dashboard._live_session is None
    worker.model_shutdown_complete = True
    assert dashboard._prepare_setup_change() is True


def test_dashboard_uses_live_trans_native_window_icons(panel):
    import win32con
    import win32gui
    import win32ui

    from core.config import APP_ICON_PATH

    def bitmap_data(icon):
        _, _, _, mask, color = win32gui.GetIconInfo(icon)
        try:
            bitmap = win32ui.CreateBitmapFromHandle(color)
            return bitmap.GetInfo()["bmWidth"], bitmap.GetBitmapBits(True)
        finally:
            win32gui.DeleteObject(mask)
            win32gui.DeleteObject(color)

    dashboard, _, _ = panel
    hwnd = win32gui.GetAncestor(dashboard.winfo_id(), win32con.GA_ROOT)
    for kind in (0, 1):
        icon = win32gui.SendMessage(hwnd, win32con.WM_GETICON, kind, 0)
        assert icon
        size, pixels = bitmap_data(icon)
        expected = win32gui.LoadImage(
            0, str(APP_ICON_PATH), win32con.IMAGE_ICON, size, size, win32con.LR_LOADFROMFILE
        )
        try:
            assert (size, pixels) == bitmap_data(expected)
        finally:
            win32gui.DestroyIcon(expected)


def test_taskbar_uses_live_trans_name_and_custom_icon(panel):
    import ctypes
    import subprocess
    import sys
    from pathlib import Path

    import win32con
    import win32gui
    from win32com.propsys import propsys, pscon

    from core.config import APP_ICON_PATH

    dashboard, _, _ = panel
    hwnd = win32gui.GetAncestor(dashboard.winfo_id(), win32con.GA_ROOT)
    store = propsys.SHGetPropertyStoreForWindow(hwnd, propsys.IID_IPropertyStore)
    app_id = store.GetValue(pscon.PKEY_AppUserModel_ID).GetValue()
    assert app_id == "LiveTrans.Desktop"
    assert store.GetValue(pscon.PKEY_AppUserModel_RelaunchIconResource).GetValue() == f"{APP_ICON_PATH},0"
    assert store.GetValue(pscon.PKEY_AppUserModel_RelaunchDisplayNameResource).GetValue() == "Live Trans"
    launcher = Path(__file__).resolve().parents[2] / "main.py"
    assert store.GetValue(pscon.PKEY_AppUserModel_RelaunchCommand).GetValue() == subprocess.list2cmdline([
        sys.executable, str(launcher)
    ])

    current = ctypes.c_wchar_p()
    assert ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(current)) == 0
    try:
        assert current.value == app_id
    finally:
        ctypes.windll.ole32.CoTaskMemFree(current)


def test_minimizing_keeps_window_on_taskbar_and_restoring_hides_floating_controls(panel):
    import win32con
    import win32gui

    dashboard, _, _ = panel
    hwnd = win32gui.GetAncestor(dashboard.winfo_id(), win32con.GA_ROOT)
    try:
        dashboard.iconify()
        dashboard.update()
        assert win32gui.IsIconic(hwnd)
        assert win32gui.IsWindowVisible(hwnd)
        assert dashboard.floating_widget.winfo_viewable()

        dashboard.deiconify()
        dashboard.update()
        assert dashboard.state() == "normal"
        assert not dashboard.floating_widget.winfo_viewable()
    finally:
        dashboard.restore_dashboard()
        dashboard.update()


def test_only_translation_hotkey_is_registered(gui, panel):
    dashboard, session, _ = panel
    _, _, _, register_hotkey = gui

    register_hotkey.assert_called_once()
    key, callback = register_hotkey.call_args.args
    assert key == "`"

    callback()
    dashboard._ui_actions.get_nowait()()
    session.start.assert_called_once_with(dashboard.fullscreen_region())

    callback()
    dashboard._ui_actions.get_nowait()()
    session.stop.assert_called_once()


def test_region_picker_can_be_cancelled_with_a_button(gui):
    from frontend.live.live_overlay import RegionPicker

    dashboard, _, _, _ = gui
    finished = Mock()
    picker = RegionPicker(dashboard, finished, "Select a region", "Cancel", region=(40, 40, 320, 200))
    try:
        picker.window.nametowidget("cancel").invoke()
        finished.assert_called_once_with(None)
        assert not picker.window.winfo_exists()
    finally:
        if picker.window.winfo_exists():
            picker.close()


@pytest.mark.parametrize("preview", [None, []])
def test_region_picker_escape_cancels_selection_and_preview(gui, preview):
    from frontend.live.live_overlay import RegionPicker

    dashboard, _, _, _ = gui
    results = []
    picker = RegionPicker(dashboard, results.append, "Select a region", "Cancel",
                          region=(40, 40, 320, 200), preview=preview)
    try:
        picker.window.update()
        picker.window.event_generate("<Escape>")
        assert results == [None]
        assert not picker.window.winfo_exists()
    finally:
        if picker.window.winfo_exists():
            picker.close()


def test_scan_button_starts_and_stops_ocr_while_text_hook_is_off(panel):
    dashboard, session, overlay = panel
    assert not hasattr(dashboard, "mode_picker")

    dashboard.btn_scan.invoke()

    session.start.assert_called_once_with(dashboard.fullscreen_region())
    assert dashboard.btn_scan.cget("text").strip().startswith("Dừng")
    dashboard.btn_scan.invoke()

    session.stop.assert_called_once()
    overlay.hide.assert_called()
    assert dashboard.btn_scan.cget("text").strip().startswith("Bắt đầu")


def test_translate_once_is_a_mode_and_scan_ignores_unrelated_updates(panel, monkeypatch):
    from core.live.live_translation import LiveUpdate, TranslatedLine
    from core.settings.ocr_settings import OCRSettings

    dashboard, session, overlay = panel
    previous_settings = dashboard._ocr_settings
    monkeypatch.setattr("frontend.ui.model_items", lambda *_args: ())
    dashboard._apply_ocr_settings(OCRSettings(flow="direct", qwen_context=3000))
    session.close.reset_mock()
    session.request_once.side_effect = (11, 12)
    try:
        picker = dashboard.live_capture_picker
        desktop, _, once = picker.cget("values")
        picker.cget("command")(once)
        assert picker.get() == once
        assert dashboard._picker is None
        session.start.assert_not_called()
        session.request_once.assert_not_called()

        dashboard.btn_scan.invoke()
        region = dashboard.fullscreen_region()
        session.request_once.assert_called_once_with(region)
        assert dashboard._status[0] == "status_once_busy"
        assert dashboard.btn_scan.cget("text").strip().startswith("Dừng")
        dashboard._start_live()
        session.request_once.assert_called_once()
        line = TranslatedLine((0, 0, 30, 10), "First", "VI First")

        for unrelated_id in (None, 10):
            session.poll.return_value = LiveUpdate(region, (line,), request_id=unrelated_id)
            dashboard._poll_live()
        overlay.render.assert_not_called()

        session.poll.return_value = LiveUpdate(region, (line,), token_count=2255, request_id=11)
        dashboard._poll_live()
        overlay.render.assert_called_once_with(region, (line,))
        assert dashboard.btn_scan.cget("state") == "normal"
        assert dashboard.btn_scan.cget("text").strip().startswith("Bắt đầu")
        assert dashboard.token_percent.cget("text") == "75%"
        assert dashboard.token_tooltip.cget("text") == "2255/3000 token"
        assert "VI First" in dashboard.history_box.get("1.0", "end")

        dashboard.btn_scan.invoke()
        assert session.request_once.call_count == 2
        session.poll.return_value = LiveUpdate(region, (), request_id=12)
        dashboard._poll_live()
        overlay.render.assert_called_with(region, ())
        session.close.assert_not_called()
        assert dashboard._status[0] == "status_once_empty"
        assert dashboard.btn_scan.cget("state") == "normal"
        assert picker.get() == once
        picker.cget("command")(desktop)
        dashboard.btn_scan.invoke()
        session.start.assert_called_once_with(region)
    finally:
        session.request_once.side_effect = None
        dashboard._apply_ocr_settings(previous_settings)


def test_desktop_translate_once_makes_subtitles_capturable_after_capture(panel, monkeypatch):
    import ctypes

    import win32con
    import win32gui

    from core.live.live_translation import LiveUpdate, TranslatedLine
    from frontend.live.live_overlay import LiveOverlay

    dashboard, session, _ = panel
    overlay = LiveOverlay(dashboard)
    monkeypatch.setattr(dashboard, "_live_overlay", overlay)
    get_affinity = ctypes.WinDLL("user32", use_last_error=True).GetWindowDisplayAffinity
    get_affinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]

    def overlay_affinity():
        hwnd = win32gui.GetAncestor(overlay.window.winfo_id(), win32con.GA_ROOT)
        affinity = ctypes.c_uint()
        assert get_affinity(hwnd, ctypes.byref(affinity))
        return affinity.value

    try:
        region = (20, 20, 320, 150)
        dashboard._set_area(region)
        dashboard._set_live_capture_mode("once")
        session.request_once.return_value = 41
        dashboard.btn_scan.invoke()
        assert overlay_affinity() == 0x11
        assert overlay.last_frame is None

        line = TranslatedLine((10, 20, 140, 40), "Test text", "Chữ đã dịch")
        session.poll.return_value = LiveUpdate(region, (line,), request_id=41)
        dashboard._poll_live()
        assert overlay_affinity() == 0
        assert overlay.last_frame is not None and overlay.last_frame.size == (320, 150)

        session.poll.return_value = None
        session.request_once.return_value = 42
        dashboard.btn_scan.invoke()
        assert overlay_affinity() == 0x11
        assert overlay.last_frame is None
    finally:
        dashboard._stop_live()
        overlay.close()


def test_translate_once_window_picker_and_retained_overlay(panel, monkeypatch):
    from core.live.live_translation import LiveUpdate, TranslatedLine

    dashboard, session, overlay = panel
    target = Mock(title="Once Game", pid=123)
    target.bounds.return_value = region = (10, 20, 200, 300)
    target.is_foreground.return_value = True
    monkeypatch.setattr(dashboard, "_live_window", None)
    monkeypatch.setattr("frontend.ui.list_windows", lambda _pid: [target])
    monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))
    dashboard._set_live_capture_mode("window")
    session.request_once.return_value = 42

    capture_picker = dashboard.live_capture_picker
    capture_picker.cget("command")(capture_picker.cget("values")[2])
    assert dashboard._picker is None
    dashboard.btn_scan.invoke()
    assert dashboard._status[0] == "status_pick_window"
    assert dashboard._picker is None
    dashboard.btn_pick_window.invoke()
    picker = dashboard._picker
    assert picker is not None
    session.request_once.assert_not_called()
    picker.tk.call(picker.protocol("WM_DELETE_WINDOW"))
    assert dashboard._picker is None
    dashboard.btn_pick_window.invoke()
    picker = dashboard._picker

    def descendants(widget):
        for child in widget.winfo_children():
            yield child
            yield from descendants(child)

    next(widget for widget in descendants(picker) if isinstance(widget, type(dashboard.btn_scan))
         and widget.cget("text") == "Once Game  [123]").invoke()
    session.request_once.assert_not_called()
    dashboard.btn_scan.invoke()
    session.request_once.assert_called_once_with(region)
    line = TranslatedLine((0, 0, 20, 10), "Game text", "VI Game text")
    session.poll.return_value = LiveUpdate(region, (line,), request_id=42)
    dashboard._poll_live()
    overlay.render.assert_called_once_with(region, (line,))

    target.is_foreground.return_value = False
    target.bounds.return_value = (30, 40, 200, 300)
    dashboard._poll_live()
    overlay.move.assert_called_once_with((30, 40, 200, 300))
    overlay.set_visible.assert_called_with(False)
    target.is_foreground.return_value = True
    dashboard._poll_live()
    overlay.set_visible.assert_called_with(True)
    session.start.assert_not_called()
    session.request_once.assert_called_once()

    target.bounds.return_value = (30, 40, 300, 300)
    dashboard._poll_live()
    overlay.hide.assert_called()
    assert dashboard._once_region is None


def test_translate_once_waits_for_regions_and_drops_result_after_settings_change(panel, monkeypatch):
    from core.live.live_translation import LiveUpdate, TranslatedLine
    from core.settings.ocr_settings import OCRSettings

    dashboard, session, overlay = panel
    previous = dashboard._ocr_settings
    picker = Mock()
    monkeypatch.setattr("frontend.ui.RegionPicker", picker)
    monkeypatch.setattr(dashboard, "_extra_crops", {"window": {}, "desktop": {}})
    session.request_once.return_value = 21
    try:
        dashboard._apply_ocr_settings(OCRSettings(crop_count=2))
        capture_picker = dashboard.live_capture_picker
        capture_picker.cget("command")(capture_picker.cget("values")[2])
        dashboard.btn_scan.invoke()
        assert dashboard._picker is None
        assert dashboard._status[0] == "status_live_error"
        dashboard.btn_area.invoke()
        picker.call_args.args[1](None)
        session.request_once.assert_not_called()
        dashboard.btn_area.invoke()
        picker.call_args.args[1]((10, 20, 100, 100))
        session.request_once.assert_not_called()
        picker.call_args.args[1]((120, 20, 100, 100))
        assert len(dashboard._crop_regions()) == 2
        session.request_once.assert_not_called()
        dashboard.btn_scan.invoke()
        region = (10, 20, 210, 100)
        session.request_once.assert_called_once_with(region)
        assert len(dashboard._live_session_crops) == 2
        dashboard._apply_ocr_settings(OCRSettings())
        session.close.assert_not_called()
        session.stop.assert_called_once()
        line = TranslatedLine((0, 0, 25, 10), "Late text", "VI Late text")
        session.poll.return_value = LiveUpdate(region, (line,), request_id=21)
        dashboard._poll_live()
        overlay.render.assert_not_called()
        assert dashboard.btn_scan.cget("state") == "normal"
    finally:
        dashboard._apply_ocr_settings(previous)


def test_recording_translates_selected_window_and_tracks_its_bounds(panel, monkeypatch):
    dashboard, session, overlay = panel
    target = Mock(title="Test Game")
    target.bounds.return_value = (10, 20, 200, 300)
    target.is_foreground.return_value = True
    monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))
    dashboard.live_capture_picker.cget("command")(dashboard.live_capture_picker.cget("values")[1])
    dashboard._select_live_window(target)

    dashboard.btn_scan.invoke()

    dashboard._create_window_live_session.assert_called_once_with(target)
    overlay.prepare.assert_called_once_with((10, 20, 200, 300), exclude_from_capture=False)
    session.start.assert_called_once_with((10, 20, 200, 300))
    assert dashboard.btn_pick_window.cget("state") == "disabled"
    assert dashboard.btn_area.cget("state") == "normal"

    target.bounds.return_value = (-100, 20, 300, 400)
    dashboard._poll_live()
    session.start.assert_called_with((-100, 20, 300, 400))
    overlay.prepare.assert_called_with((-100, 20, 300, 400), exclude_from_capture=False)

    target.is_foreground.return_value = False
    dashboard._poll_live()
    overlay.set_visible.assert_called_with(False)
    target.bounds.return_value = None
    dashboard._poll_live()
    session.stop.assert_called_once()

    target.bounds.return_value = (-100, 20, 300, 400)
    target.is_foreground.return_value = True
    dashboard._poll_live()
    assert session.start.call_count == 3
    overlay.set_visible.assert_called_with(True)

    dashboard.btn_scan.invoke()
    dashboard._set_live_capture_mode("desktop")
    dashboard.btn_scan.invoke()
    session.start.assert_called_with(dashboard.fullscreen_region())
    overlay.prepare.assert_called_with(dashboard.fullscreen_region())


def test_fullscreen_reset_restarts_the_active_crop(panel):
    dashboard, session, overlay = panel
    crop = (105, 210, 325, 240)
    dashboard._set_area(crop)
    dashboard.btn_scan.invoke()
    session.start.assert_called_once_with(crop)

    dashboard.btn_fullscreen.invoke()

    assert session.start.call_args.args == (dashboard.fullscreen_region(),)
    assert overlay.prepare.call_args.args == (dashboard.fullscreen_region(),)
    assert dashboard.btn_scan.cget("text").strip().startswith("Dừng")


def test_recording_can_select_or_clear_a_region_inside_the_window(panel, monkeypatch):
    dashboard, session, _ = panel
    dashboard._set_live_capture_mode("window")
    target = Mock(title="Crop Game")
    target.bounds.return_value = (-300, 100, 200, 100)
    target.is_foreground.return_value = True
    dashboard._select_live_window(target)
    picker = Mock()
    monkeypatch.setattr("frontend.ui.RegionPicker", picker)
    monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))

    dashboard.btn_scan.invoke()
    dashboard.btn_area.invoke()

    assert picker.call_args.kwargs["region"] == target.bounds.return_value
    picker.call_args.args[1]((-250, 125, 100, 50))
    assert dashboard._live_window_crop.box(400, 200) == (100, 50, 300, 150)
    assert dashboard.btn_scan.cget("text").strip().startswith("Dừng")
    assert dashboard.btn_fullscreen.cget("state") == "normal"

    dashboard.btn_fullscreen.invoke()
    assert dashboard._live_window_crop is None
    assert dashboard.btn_scan.cget("text").strip().startswith("Dừng")


def test_dictionary_settings_and_one_shot_speaker_edit(panel, monkeypatch, tmp_path):
    from core.game.live_game_dictionary import GameDictionary, game_dictionary_path
    from core.live.live_translation import LiveUpdate, TranslatedLine, WindowCrop
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend.live.live_overlay import LiveOverlay

    dashboard, session, _ = panel
    overlay = LiveOverlay(dashboard)
    previous_settings = dashboard._ocr_settings
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(dashboard, "_layout_root", tmp_path / "layouts")
    monkeypatch.setattr(dashboard, "_desktop_dictionary_id", None)
    monkeypatch.setattr(dashboard, "_extra_crops", {"desktop": {}, "window": {}})
    monkeypatch.setattr(dashboard, "_live_overlay", overlay)
    monkeypatch.setattr("frontend.ui.model_items", lambda *_: [])
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    monkeypatch.setattr("frontend.live.game_dictionary_window.messagebox.askyesno", lambda *_a, **_kw: True)

    try:
        dashboard._apply_ocr_settings(OCRSettings(flow="direct"))
        dashboard.btn_settings.invoke()
        settings_window = dashboard._settings_window
        assert settings_window.game_dictionary_button.master is settings_window.advanced_scroll
        assert not settings_window.advanced_frame.winfo_manager()
        settings_window.advanced_button.invoke()
        assert settings_window.advanced_frame.winfo_manager() == "pack"
        assert not settings_window.game_dictionary_switch.get()
        assert not settings_window.game_dictionary_button.winfo_manager()
        settings_window.game_dictionary_switch.toggle()
        assert settings_window.game_dictionary_button.winfo_manager() == "pack"
        settings_window.game_dictionary_switch.toggle()
        assert settings_window._selection().game_dictionary_enabled is False
        assert not settings_window.game_dictionary_button.winfo_manager()
        settings_window.game_dictionary_switch.toggle()
        settings_window.game_dictionary_button.invoke()
        editor = dashboard._dictionary_window
        editor._create_profile("Test game")
        editor._use_for_desktop()
        game_id = dashboard._desktop_dictionary_id
        editor.entries_box.insert("1.0", "ブエナ = Buena\nビスタ = Vista")
        editor.save_button.invoke()
        dictionary = GameDictionary(game_dictionary_path(game_id))
        assert [(term.source, term.target, term.scope, term.variants) for term in dictionary.entries] == [
            ("ブエナ", "Buena", "speaker", ()),
            ("ビスタ", "Vista", "speaker", ()),
        ]
        editor.entries_box.delete("1.0", "end")
        editor.entries_box.insert("1.0", "ブエナ = Buena Vista")
        editor.save_button.invoke()
        assert GameDictionary(game_dictionary_path(game_id)).entries[0].target == "Buena Vista"
        editor.entries_box.delete("1.0", "end")
        editor.save_button.invoke()
        dictionary = GameDictionary(game_dictionary_path(game_id))
        assert dictionary.entries == ()
        editor.destroy()
        dashboard._settings_window.destroy()
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", game_dictionary_enabled=True))

        region = (20, 20, 320, 150)
        dashboard._set_area(region)
        dashboard.btn_settings.invoke()
        settings_window = dashboard._settings_window
        settings_window.advanced_button.invoke()
        assert settings_window.speaker_boxes_button.master is settings_window.advanced_scroll
        settings_window.speaker_boxes_button.invoke()
        boxes = dashboard._speaker_boxes_window
        with monkeypatch.context() as patch:
            picker = Mock()
            patch.setattr("frontend.ui.RegionPicker", picker)
            boxes.mark_buttons[0].invoke()
            assert picker.call_args.kwargs["region"] == region
            assert boxes.state() == settings_window.state() == "withdrawn"
            picker.call_args.args[1](None)
            assert boxes.state() == settings_window.state() == "normal"
            assert boxes.clear_buttons[0].cget("state") == "disabled"
            boxes.mark_buttons[0].invoke()
            picker.call_args.args[1]((20, 35, 80, 30))
            assert boxes.state() == settings_window.state() == "normal"
        assert boxes.clear_buttons[0].cget("state") == "normal"
        boxes.destroy()
        settings_window.destroy()
        (crop, role, _rules), = dashboard._session_crops()
        assert crop == WindowCrop(0, 0, 1, 1, speaker_box=WindowCrop(0, .1, .25, .3))
        assert role == "dialogue"
        dashboard._set_live_capture_mode("once")
        session.request_once.return_value = 91
        dashboard.btn_scan.invoke()
        monkeypatch.setattr(dashboard, "_active_dictionary", dictionary)
        monkeypatch.setattr(dashboard, "_active_dictionary_id", game_id)
        label = TranslatedLine((10, 25, 110, 46), " ブエナ ", "Bue Na", role="speaker")
        session.poll.return_value = LiveUpdate(region, (label,), request_id=91)
        dashboard._poll_live()
        window, action, _position = overlay._edit_buttons[0]
        assert window.state() != "withdrawn"
        action.invoke()
        speaker = dashboard._speaker_editor
        assert speaker.winfo_exists()
        assert speaker.target.get() == "Bue Na"
        assert not speaker.include_dialogue.get()
        speaker.target.delete(0, "end")
        speaker.target.insert(0, "Buena")
        session.refresh_game_dictionary.return_value = 91
        speaker.save_button.invoke()
        assert dashboard._rendered_lines[0].translation == "Buena"
        assert dashboard._once_request_id is None
        assert dashboard._completed_once_id == 91
        assert GameDictionary(game_dictionary_path(game_id)).entries[0].scope == "speaker"
        session.poll.return_value = LiveUpdate(region, dashboard._rendered_lines, request_id=91)
        dashboard._poll_live()
        assert dashboard._completed_once_id is None
        assert dashboard._rendered_lines[0].translation == "Buena"

        dashboard._apply_ocr_settings(OCRSettings(flow="direct", game_dictionary_enabled=False))
        assert not dashboard._session_crops()
        assert dashboard._once_region is None
        assert GameDictionary(game_dictionary_path(game_id)).speaker("ブエナ") == "Buena"
        with monkeypatch.context() as patch:
            factory = Mock()
            patch.setattr("core.live.live_translation.LiveTranslationSession", factory)
            dashboard._create_live_session()
            assert factory.call_args.kwargs["game_dictionary"] is None
            dashboard._apply_ocr_settings(OCRSettings(flow="direct", game_dictionary_enabled=True))
            dashboard._create_live_session()
            assert factory.call_args.kwargs["game_dictionary"].speaker("ブエナ") == "Buena"
    finally:
        for window in (dashboard._speaker_editor, dashboard._dictionary_window, dashboard._settings_window):
            if window is not None and window.winfo_exists():
                window.destroy()
        dashboard._stop_live()
        dashboard._close_live_session()
        dashboard._apply_ocr_settings(previous_settings)
        overlay.close()


def test_three_crops_are_selected_in_order_and_previewed_without_editing(panel, monkeypatch, tmp_path):
    from dataclasses import replace

    from core.settings.qwen_rules import save_rule_slot

    dashboard, _, _ = panel
    previous = dashboard._ocr_settings
    monkeypatch.setattr(dashboard, "_ocr_settings", previous)
    monkeypatch.setattr(dashboard, "_extra_crops", {"desktop": {}, "window": {}})
    monkeypatch.setattr(dashboard, "_desktop_area", None)
    monkeypatch.setattr("frontend.ui._ROOT", tmp_path)
    monkeypatch.setattr("frontend.ui.virtual_screen_region", lambda: (0, 0, 1000, 800))
    monkeypatch.setattr("frontend.live.live_overlay.virtual_screen_region", lambda: (0, 0, 1000, 800))
    try:
        rule = save_rule_slot(tmp_path, name="Character names", text="Vai trò: Tên người nói\nKeep official names.")
        dashboard._apply_ocr_settings(replace(
            dashboard._ocr_settings, crop_count=3, flow="direct", game_dictionary_enabled=True,
            crop_rule_slots=(rule.id, "", ""),
        ))
        heading, note, *rows = dashboard.crop_panel.winfo_children()
        assert heading.cget("text") == "Quy tắc riêng từng vùng"
        assert "ưu tiên" in note.cget("text")
        assert len(rows) == 3
        for row in rows:
            assert len(row.winfo_children()) == 2
        rule_menu = rows[1].winfo_children()[1]
        assert rule_menu.get() == "Chỉ dùng quy tắc chung"
        picker = Mock()
        monkeypatch.setattr("frontend.ui.RegionPicker", picker)
        regions = ((10, 20, 140, 35), (30, 100, 300, 60), (40, 200, 320, 50))

        dashboard.start_area_selection()
        for index, region in enumerate(regions, 1):
            assert picker.call_args.args[2].startswith(f"Crop {index}")
            picker.call_args.args[1](region)
        capture_region = dashboard._desktop_capture_region()
        assert capture_region == (10, 20, 350, 230)
        crops = dashboard._session_crops()
        assert [crop.box(350, 230) for crop, _, _ in crops] == [
            (x - 10, y - 20, x + width - 10, y + height - 20) for x, y, width, height in regions
        ]
        assert crops[0][1:] == ("speaker", "Keep official names.")
        assert crops[1][1:] == ("dialogue", "")
        dashboard.start_area_selection(preview=True)
        assert picker.call_args.kwargs["preview"] == tuple(
            (index + 1, crop) for index, crop in dashboard._crop_regions()
        )
        assert picker.call_args.kwargs["preview"][0][1].box(1000, 800) == (10, 20, 150, 55)
        picker.call_args.args[1](None)
        assert dashboard._session_crops() == crops
    finally:
        dashboard._picker = None
        dashboard._apply_ocr_settings(previous)


@pytest.mark.parametrize("focus_allowed", [True, False])
def test_recording_shows_cropped_subtitles_after_restarting_from_dashboard(panel, monkeypatch, focus_allowed):
    dashboard, session, overlay = panel
    dashboard._set_live_capture_mode("window")
    region = (10, 20, 200, 300)
    target = Mock(title="Test Game")
    target.bounds.return_value = region
    target.is_foreground.return_value = True
    if focus_allowed:
        target.activate.side_effect = lambda: setattr(target.is_foreground, "return_value", True)
    else:
        target.activate.side_effect = OSError("Windows blocked foreground activation")
    monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))
    dashboard._select_live_window(target)
    picker = Mock()
    monkeypatch.setattr("frontend.ui.RegionPicker", picker)
    dashboard.btn_area.invoke()
    picker.call_args.args[1]((30, 40, 100, 80))

    dashboard.btn_scan.invoke()
    dashboard.btn_scan.invoke()
    target.is_foreground.return_value = False  # Dashboard is foreground for the next Start click.
    dashboard.btn_scan.invoke()
    lines = (SimpleNamespace(source="source", translation="bản dịch"),)
    session.poll.return_value = SimpleNamespace(region=region, lines=lines, error=None)
    dashboard._poll_live()

    assert dashboard._live_window_crop.box(*region[2:]) == (20, 20, 120, 100)
    overlay.render.assert_called_once_with(region, lines)
    dashboard._create_window_live_session.assert_called_once_with(target)
    session.close.assert_not_called()
    target.activate.assert_called_once()
    if not focus_allowed:
        assert dashboard._status[0] == "status_live_focus_window"
        overlay.set_visible.assert_called_with(False)
        target.is_foreground.return_value = True
        session.poll.return_value = None
        dashboard._poll_live()
    overlay.set_visible.assert_called_with(True)
    assert dashboard._status[0] == "status_live_running"


def test_stop_hides_live_and_ignores_late_update(panel):
    dashboard, session, overlay = panel
    dashboard.btn_scan.invoke()
    session.poll.return_value = SimpleNamespace(
        region=dashboard.fullscreen_region(), lines=(object(),), error=None
    )

    dashboard.btn_scan.invoke()
    dashboard._poll_live()

    session.stop.assert_called_once()
    overlay.hide.assert_called()
    overlay.render.assert_not_called()
    assert dashboard.btn_scan.cget("text").strip().startswith("Bắt đầu")


def test_overlay_coordinates_are_crop_local_and_scaled_to_canvas():
    from frontend.live.live_overlay import canvas_box

    assert canvas_box((10, 30, 60, 110), (450, 300, 200, 300), (100, 150)) == (
        5, 15, 30, 55
    )


def test_dense_subtitles_keep_opaque_text_above_translucent_backgrounds(panel):
    import numpy as np
    import win32con
    import win32gui

    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (25, 60, 320, 150)
    lines = (
        SimpleNamespace(box=(10, 15, 170, 37), translation="Dòng dịch dài cần xuống hàng để đọc hết."),
        SimpleNamespace(box=(10, 36, 170, 58), translation="Dòng kế tiếp"),
    )
    try:
        overlay.prepare(region)
        overlay.render(region, lines)

        frame = overlay.last_frame
        assert frame is not None and frame.mode == "RGBA" and frame.size == (320, 150)
        assert len(overlay.rendered_boxes) == 2
        first_box, second_box = overlay.rendered_boxes
        assert first_box[1] > 0 and second_box[1] >= first_box[3]

        pixels = np.asarray(frame)
        # Translucent rounded-rect background pixels (~191 alpha at default 75%) and opaque text pixels (255).
        assert np.any((pixels[:, :, 3] > 0) & (pixels[:, :, 3] < 255))
        assert np.any(pixels[:, :, 3] == 255)
        assert not np.any(np.all(pixels[:, :, :3] == (255, 0, 255), axis=-1))
        assert not np.any(np.all(pixels[:, :, :3] == (0, 255, 0), axis=-1))

        overlay.set_translation_color("#ff00ff")
        magenta_pixels = np.asarray(overlay.last_frame)
        assert np.any((magenta_pixels[:, :, 3] == 255) & np.all(magenta_pixels[:, :, :3] == (255, 0, 255), axis=-1))
        assert not np.any(np.all(magenta_pixels[:, :, :3] == (0, 255, 0), axis=-1))

        hwnd = win32gui.GetAncestor(overlay.window.winfo_id(), win32con.GA_ROOT)
        exstyle = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        assert exstyle & win32con.WS_EX_LAYERED
        assert exstyle & win32con.WS_EX_TRANSPARENT
        assert exstyle & win32con.WS_EX_NOACTIVATE
        assert win32gui.GetWindowRect(hwnd) == (25, 60, 345, 210)

        overlay.hide()
        assert overlay.window.state() == "withdrawn"
        assert overlay.last_frame is None
        assert overlay.rendered_boxes == ()
    finally:
        overlay.close()


def test_live_does_not_start_if_visible_controls_cannot_be_excluded(panel, monkeypatch):
    dashboard, session, overlay = panel
    dashboard.update()

    def cannot_exclude(window, enabled=True):
        if enabled:
            raise OSError("capture exclusion unavailable")

    monkeypatch.setattr("frontend.ui.set_capture_exclusion", cannot_exclude)
    dashboard.trigger_scan()

    session.start.assert_not_called()
    overlay.hide.assert_called()
    assert dashboard.btn_scan.cget("text").strip().startswith("Bắt đầu")
    assert "capture exclusion unavailable" in dashboard.status_label.cget("text")

def test_qwen_rule_manager_saves_slots_and_applies_selected_snapshot(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from core.settings.qwen_rules import load_rule_slots
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, session, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(flow="direct"))
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    dialog.advanced_button.invoke()
    dialog.manage_rules_button.invoke()
    manager = dialog._rules_window
    manager.name_text.set("My rule")
    manager.rule_text.insert("1.0", "Use concise wording")
    manager.save_button.invoke()
    assert load_rule_slots(tmp_path)[0].text == "Use concise wording"
    assert OCRSettings.load(tmp_path).qwen_rule is None
    manager.name_text.set("Renamed")
    manager.save_button.invoke()
    assert load_rule_slots(tmp_path)[0].name == "Renamed"
    assert "Renamed" in manager.heading.cget("text")
    assert "Đã lưu" in manager.status.cget("text")
    manager._select_slot(manager.no_rule_label)
    assert dialog._selection().qwen_rule is None
    manager._select_slot(manager.slot_labels[0])
    manager.destroy()
    assert dialog.grab_current() == dialog
    dialog.save_button.invoke()
    assert OCRSettings.load(tmp_path).qwen_rule == load_rule_slots(tmp_path)[0]
    assert dashboard._ocr_settings.qwen_rule == load_rule_slots(tmp_path)[0]



def test_deleting_rule_clears_shared_and_crop_references(panel, tmp_path, monkeypatch):
    from dataclasses import replace
    from core.settings.ocr_settings import PRESETS, OCRSettings
    from core.settings.qwen_rules import load_rule_slots, save_rule_slot
    from tkinter import messagebox
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, _ = panel
    rule = save_rule_slot(tmp_path, name="Delete me", text="Old text")
    other = save_rule_slot(tmp_path, name="Keep me", text="New text")
    settings = replace(PRESETS["High"], qwen_rule=rule, crop_rule_slots=(rule.id, other.id, ""))
    settings.save(tmp_path)
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", settings)
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    confirm = Mock(side_effect=(False, True))
    monkeypatch.setattr(messagebox, "askyesno", confirm)

    dashboard._open_ocr_settings()
    dialog = dashboard._settings_window
    dialog._manage_rules()
    manager = dialog._rules_window
    try:
        manager.delete_button.invoke()
        assert load_rule_slots(tmp_path) == [rule, other]
        assert OCRSettings.load(tmp_path) == settings
        manager.delete_button.invoke()
        assert load_rule_slots(tmp_path) == [other]
        expected = replace(settings, qwen_rule=None, crop_rule_slots=("", other.id, ""))
        assert OCRSettings.load(tmp_path) == dashboard._ocr_settings == dialog._selection() == expected
        assert manager.delete_button.cget("state") == "disabled"
    finally:
        manager.destroy()
        dialog.destroy()


def test_dictionary_editor_keeps_save_visible_and_guides_first_use(panel, tmp_path, monkeypatch):
    from frontend.live.game_dictionary_window import GameDictionaryWindow

    dashboard, _, _ = panel
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    editor = GameDictionaryWindow(
        dashboard, "VI", {}, None, None, dashboard._load_game_dictionary,
        dashboard._create_game_dictionary, Mock(), Mock(), delete_profile=Mock(),
    )
    try:
        editor.geometry("540x500")
        editor.show()
        editor.update()
        assert editor.save_button.winfo_ismapped()
        assert editor.save_button.winfo_rooty() + editor.save_button.winfo_height() <= (
            editor.winfo_rooty() + editor.winfo_height()
        )
        editor.entries_box.insert("1.0", "ignored")
        assert editor.entries_box.get("1.0", "end-1c") == ""
        assert editor.profile_status.cget("text") == editor.texts["no_profile"]
        assert not editor.desktop_button.winfo_manager()
        editor.create_button.invoke()
        editor._create_dialog.name_entry.insert(0, "Test game")
        editor._create_dialog.create_button.invoke()
        editor.update()
        assert editor.save_button.cget("state") == "normal"
        assert editor.entries_box.get("1.0", "end-1c") == ""
        assert not editor.status.winfo_manager()
        editor.entries_box.insert("1.0", "ブーケ = Bouquet\ninvalid")
        editor.save_button.invoke()
        assert "Dòng 2" in editor.status.cget("text")
        assert editor.entries_box.get("1.0", "end-1c") == "ブーケ = Bouquet\ninvalid"
        assert dashboard._load_game_dictionary(editor._game_id).entries == ()
        editor.entries_box.delete("2.0", "end")
        editor.save_button.invoke()
        editor._choose_profile(editor.texts["none"])
        editor._choose_profile("Test game")
        assert editor.entries_box.get("1.0", "end-1c") == "ブーケ = Bouquet"
    finally:
        editor.destroy()


def test_deleting_active_dictionary_keeps_the_current_capture_area(panel, tmp_path, monkeypatch):
    from core.game.live_game_dictionary import GameDictionary, GameTerm, game_dictionary_path, list_game_dictionaries
    from frontend.live import game_dictionary_window
    from frontend.live.live_game_layout import load_desktop_selection, save_desktop_selection

    dashboard, session, _ = panel
    game_id, other_id = "delete-test", "keep-test"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(dashboard, "_layout_root", tmp_path / "layouts")
    dictionary = GameDictionary(game_dictionary_path(game_id), label="Delete me")
    term = GameTerm("Old", "New")
    dictionary.replace((term,))
    GameDictionary(game_dictionary_path(other_id), label="Keep me").replace(())
    save_desktop_selection(dashboard._layout_root, game_id)
    monkeypatch.setattr(dashboard, "_desktop_dictionary_id", game_id)
    monkeypatch.setattr(dashboard, "_active_dictionary_id", game_id)
    monkeypatch.setattr(dashboard, "_active_dictionary", dictionary)
    monkeypatch.setattr(dashboard, "_live_session", session)
    area = (20, 30, 200, 100)
    dashboard._desktop_area = area
    confirm = Mock(side_effect=(False, True))
    monkeypatch.setattr(game_dictionary_window.messagebox, "askyesno", confirm)
    window = dashboard._open_game_dictionary()
    try:
        window.delete_profile_button.invoke()
        assert dictionary.entries == (term,)
        assert load_desktop_selection(dashboard._layout_root) == game_id
        window.delete_profile_button.invoke()
        assert list_game_dictionaries() == ((other_id, "Keep me"),)
        assert dictionary.entries == ()
        assert dashboard._desktop_dictionary_id is dashboard._active_dictionary_id is None
        assert load_desktop_selection(dashboard._layout_root) is None
        assert dashboard._desktop_area == area
        assert window.delete_profile_button.cget("state") == "disabled"
        session.refresh_game_dictionary.assert_called_once()
    finally:
        window.destroy()


def test_window_move_repositions_subtitles_without_restarting(panel, monkeypatch):
    dashboard, session, overlay = panel
    dashboard._set_live_capture_mode("window")
    target = Mock(title="Test Game")
    target.bounds.return_value = (10, 20, 200, 300)
    target.is_foreground.return_value = True
    monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))
    dashboard._select_live_window(target)
    dashboard._start_live()

    target.bounds.return_value = (-100, 20, 200, 300)
    dashboard._poll_live()

    session.start.assert_called_once_with((10, 20, 200, 300))
    session.move.assert_called_once_with((-100, 20, 200, 300))
    overlay.move.assert_called_once_with((-100, 20, 200, 300))


def test_restarting_with_an_edited_crop_rule_recreates_session(panel, tmp_path, monkeypatch):
    from dataclasses import replace

    from core.settings.ocr_settings import PRESETS
    from core.settings.qwen_rules import save_rule_slot

    dashboard, original_session, _ = panel
    monkeypatch.setattr("frontend.ui._ROOT", tmp_path)
    monkeypatch.setattr("frontend.ui.model_items", lambda *_: [])
    monkeypatch.setattr(dashboard, "_ocr_settings", dashboard._ocr_settings)
    slot = save_rule_slot(tmp_path, name="Crop rule", text="Role: Dialogue")
    dashboard._apply_ocr_settings(replace(PRESETS["High"], crop_rule_slots=(slot.id, "", "")))
    sessions = iter((original_session, Mock()))
    original_session.poll.return_value = None

    def create_session():
        session = next(sessions)
        session.poll.return_value = None
        session.role = dashboard._session_crops()[0][1]
        return session

    monkeypatch.setattr(dashboard, "_live_session_factory", Mock(side_effect=create_session))
    try:
        dashboard._start_live()
        assert dashboard._live_session.role == "dialogue"
        dashboard._stop_live()
        dashboard._start_live()
        assert dashboard._live_session is original_session
        dashboard._stop_live()

        save_rule_slot(tmp_path, name=slot.name, text="Role: Speaker", slot_id=slot.id)
        dashboard._start_live()

        assert dashboard._live_session.role == "speaker"
        original_session.close.assert_called_once()
    finally:
        dashboard._stop_live()
        dashboard._close_live_session()


def test_context_limit_stays_fixed_while_history_applies_to_active_worker(panel, monkeypatch):
    from dataclasses import replace

    from core.settings.ocr_settings import OCRSettings

    dashboard, session, _ = panel
    previous = dashboard._ocr_settings
    monkeypatch.setattr("frontend.ui.model_items", lambda *_: [])
    try:
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", qwen_context=3000))
        dashboard._start_live()
        session.reset_mock()
        dashboard._update_token_meter(1500)

        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, qwen_context=8000, history_turns=4))

        assert dashboard._ocr_settings.qwen_context == 8000
        assert dashboard.token_tooltip.cget("text") == "1500/3000 token"
        assert dashboard._live_session is session
        assert dashboard._live_region is not None
        assert session.configure_live.call_args.kwargs["history_turns"] == 4
        session.close.assert_not_called()
        session.stop.assert_not_called()
    finally:
        dashboard._stop_live()
        dashboard._apply_ocr_settings(previous)


@pytest.mark.parametrize("change_model", [False, True], ids=["context-only", "ultra-to-high"])
def test_qwen_context_after_saving_settings_with_worker_stopped(panel, tmp_path, monkeypatch, change_model):
    from dataclasses import replace

    from core.live import live_translation
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, session, _ = panel
    previous = dashboard._ocr_settings
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ui, "model_items", lambda *_: [])
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    monkeypatch.setattr(dashboard, "_active_qwen_context", 1500)
    try:
        dashboard._apply_ocr_settings(replace(PRESETS["Ultra"], qwen_context=1500))
        dashboard._start_live()
        assert dashboard._live_session is session
        dashboard._update_token_meter(240)
        dashboard._stop_live()
        assert dashboard.token_tooltip.cget("text") == "0/1500 token"
        session.close.reset_mock()

        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        dialog.context_text.set("1000")
        if change_model:
            dialog.preset_buttons[tuple(PRESETS).index("High")].invoke()
        dialog.save_button.invoke()

        saved = OCRSettings.load(tmp_path)
        assert saved.qwen_context == 1000
        assert saved.qwen_model == PRESETS["High" if change_model else "Ultra"].qwen_model
        assert dashboard.token_tooltip.cget("text") == f"0/{1000 if change_model else 1500} token"

        new_session = Mock(poll=Mock(return_value=None), inference_phase=None)
        create_session = Mock(return_value=new_session)
        monkeypatch.setattr(live_translation, "LiveTranslationSession", create_session)
        monkeypatch.setattr(dashboard, "_live_session_factory", dashboard._create_live_session)
        dashboard._start_live()

        if change_model:
            session.close.assert_called_once()
            assert dashboard._live_session is new_session
            worker_settings = create_session.call_args.args[0].keywords["ocr_settings"]
            assert (worker_settings.qwen_model, worker_settings.qwen_context) == (saved.qwen_model, 1000)
        else:
            session.close.assert_not_called()
            create_session.assert_not_called()
            assert dashboard._live_session is session
    finally:
        dashboard._stop_live()
        dashboard._close_live_session()
        dashboard._apply_ocr_settings(previous)


def test_clear_overlay_after_once_keeps_dialogue_context(panel):
    from core.live.live_translation import LiveUpdate, TranslatedLine

    dashboard, session, overlay = panel
    dashboard._set_live_capture_mode("once")
    session.request_once.return_value = 42
    try:
        dashboard._start_live()
        region = dashboard._once_region
        line = TranslatedLine((0, 0, 20, 10), "First line", "VI First line")
        session.poll.return_value = LiveUpdate(region, (line,), request_id=42)
        dashboard._poll_live()

        dashboard.btn_clear.invoke()

        session.stop.assert_not_called()
        session.clear_context.assert_not_called()
        overlay.clear.assert_called()
        assert dashboard._once_region is None
    finally:
        dashboard._stop_live()
        dashboard._set_live_capture_mode("desktop")


def test_crop_cancel_keeps_old_regions_and_committed_crop_reuses_session(panel, monkeypatch):
    from core.settings.ocr_settings import OCRSettings

    dashboard, session, _ = panel
    picker = Mock()
    monkeypatch.setattr("frontend.ui.RegionPicker", picker)
    monkeypatch.setattr(dashboard, "_extra_crops", {"window": {}, "desktop": {}})
    previous = dashboard._ocr_settings
    try:
        old = (20, 40, 100, 100)
        new = (60, 90, 100, 100)
        dashboard._set_area(old)
        dashboard._apply_ocr_settings(OCRSettings(crop_count=2))
        dashboard._start_live()
        session.reset_mock()

        dashboard.start_area_selection()
        picker.call_args.args[1](new)
        picker.call_args.args[1](None)

        assert dashboard._desktop_area == old
        assert dashboard._live_session is session
        session.close.assert_not_called()

        dashboard.start_area_selection()
        picker.call_args.args[1](new)
        picker.call_args.args[1]((200, 200, 100, 100))

        assert dashboard._desktop_area == new
        assert dashboard._live_session is session
        assert len(session.configure_live.call_args.kwargs["frame_crops"]) == 2
        session.close.assert_not_called()
    finally:
        dashboard._stop_live()
        dashboard._apply_ocr_settings(previous)


def test_live_acknowledges_delay_after_overlay_render(panel):
    from core.live.live_translation import LiveUpdate, TranslatedLine

    dashboard, session, overlay = panel
    dashboard._start_live()
    region = dashboard._live_region
    line = TranslatedLine((0, 0, 20, 10), "Test line", "VI Test line")
    session.poll.return_value = LiveUpdate(region, (line,), render_id=5)

    session.acknowledge_render.side_effect = lambda _: overlay.render.assert_called_once_with(region, (line,))
    try:
        dashboard._poll_live()

        session.acknowledge_render.assert_called_once_with(5)
    finally:
        session.acknowledge_render.side_effect = None
        dashboard._stop_live()


def test_native_settings_save_delay_without_restarting_live(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, session, _ = panel
    previous = dashboard._ocr_settings
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    try:
        dashboard._apply_ocr_settings(OCRSettings())
        dashboard._start_live()
        session.reset_mock()
        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        assert dialog.delay_entry.get() == "0"

        dialog.delay_entry.delete(0, "end")
        dialog.delay_entry.insert(0, "5001")
        dialog.save_button.invoke()
        assert dialog.winfo_exists()
        assert dialog.status.cget("text") == dialog._texts["invalid_delay"]

        dialog.delay_entry.delete(0, "end")
        dialog.delay_entry.insert(0, "300")
        dialog.save_button.invoke()

        assert not dialog.winfo_exists()
        assert OCRSettings.load(tmp_path).post_translation_delay_ms == 300
        assert session.configure_live.call_args.kwargs["post_translation_delay_ms"] == 300
        session.close.assert_not_called()
        session.stop.assert_not_called()
    finally:
        if dashboard._settings_window is not None and dashboard._settings_window.winfo_exists():
            dashboard._settings_window.destroy()
        dashboard._stop_live()
        dashboard._apply_ocr_settings(previous)


def test_live_start_applies_configured_overlay_idle_timeout(panel, monkeypatch):
    from core.settings.ocr_settings import OCRSettings

    dashboard, _, overlay = panel
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(overlay_idle_timeout_ms=0))
    try:
        dashboard.trigger_scan()
        overlay.set_idle_timeout.assert_any_call(0)
    finally:
        dashboard._stop_live()


def test_native_settings_validate_and_hot_apply_overlay_idle_timeout(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui

    dashboard, _, overlay = panel
    previous = dashboard._ocr_settings
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    monkeypatch.setattr(dashboard, "_live_overlay", overlay)
    try:
        dashboard._apply_ocr_settings(OCRSettings())
        overlay.reset_mock()
        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        assert dialog.idle_timeout_entry.get() == "5000"

        dialog.idle_timeout_entry.delete(0, "end")
        dialog.idle_timeout_entry.insert(0, "30001")
        dialog.save_button.invoke()
        assert dialog.winfo_exists()
        assert dialog.status.cget("text") == dialog._texts["invalid_overlay_idle_timeout"]
        overlay.set_idle_timeout.assert_not_called()

        dialog.idle_timeout_entry.delete(0, "end")
        dialog.idle_timeout_entry.insert(0, "0")
        dialog.save_button.invoke()
        assert not dialog.winfo_exists()
        assert OCRSettings.load(tmp_path).overlay_idle_timeout_ms == 0
        overlay.set_idle_timeout.assert_called_once_with(0)
    finally:
        if dashboard._settings_window is not None and dashboard._settings_window.winfo_exists():
            dashboard._settings_window.destroy()
        dashboard._apply_ocr_settings(previous)


def test_resetting_window_crop_discards_retained_once_overlay_and_keeps_models(panel, monkeypatch):
    from core.live.live_translation import LiveUpdate, TranslatedLine, WindowCrop

    dashboard, session, overlay = panel
    target = Mock(title="Crop target")
    target.bounds.return_value = region = (10, 20, 200, 300)
    target.is_foreground.return_value = True
    monkeypatch.setattr(dashboard, "_create_window_live_session", Mock(return_value=session))
    dashboard._set_live_capture_mode("window")
    dashboard._select_live_window(target)
    dashboard._live_window_crop = WindowCrop(0, .5, 1, 1)
    dashboard._set_live_capture_mode("once")
    session.request_once.return_value = 42
    try:
        dashboard._start_live()
        line = TranslatedLine((0, 200, 20, 210), "First line", "VI First line")
        session.poll.return_value = LiveUpdate(region, (line,), request_id=42)
        dashboard._poll_live()

        session.reset_mock()
        overlay.reset_mock()
        dashboard._reset_area()

        assert dashboard._once_region is None
        overlay.hide.assert_called()
        assert session.configure_live.call_args.kwargs["frame_crop"] is None
        session.close.assert_not_called()
    finally:
        dashboard._stop_live()
        dashboard._set_live_capture_mode("desktop")


def test_live_start_displays_worker_progress_until_stopped(panel):
    dashboard, session, _ = panel
    session.poll.return_value = None
    session.inference_phase = None
    dashboard.trigger_scan()
    assert dashboard._status[0] == 'status_live_starting'
    assert dashboard.btn_scan.cget("text").strip().startswith("Dừng")

    for phase in ('loading_ocr', 'recognizing', 'loading_qwen', 'translating'):
        session.inference_phase = phase
        dashboard._poll_live()
        assert dashboard._status[0] == f'status_live_{phase}'

    dashboard.trigger_scan()
    dashboard._poll_live()
    assert dashboard._status[0] == 'status_ready'
    assert not dashboard.hook_switch.get()


def test_stop_during_cold_start_releases_worker_before_restart(panel):
    dashboard, session, _ = panel
    dashboard.trigger_scan()
    session.inference_phase = 'loading_qwen'
    dashboard.btn_scan.invoke()
    session.close.assert_called_once()
    assert dashboard._live_session is None
    assert dashboard._status[0] == 'status_ready'
    session.inference_phase = None
    dashboard.btn_scan.invoke()
    assert session.start.call_count == 2


def test_translate_once_can_be_stopped_during_startup(panel):
    dashboard, session, _ = panel
    session.request_once.return_value = 12
    picker = dashboard.live_capture_picker
    picker.cget("command")(picker.cget("values")[2])
    dashboard.btn_scan.invoke()
    session.inference_phase = 'loading_ocr'
    dashboard._poll_live()
    assert dashboard._status[0] == 'status_live_loading_ocr'
    dashboard.btn_scan.invoke()
    session.close.assert_called_once()
    assert dashboard._once_request_id is None
    assert dashboard._status[0] == 'status_ready'


def test_overlay_zero_opacity_draws_outlined_text_without_background_and_cover_source_stays_opaque(panel):
    import numpy as np

    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 360, 180)
    lines = (
        SimpleNamespace(box=(10, 15, 220, 40), translation="Phụ đề không nền", cover_source=False),
        SimpleNamespace(box=(10, 80, 220, 110), translation="Che chữ gốc", cover_source=True),
    )
    try:
        overlay.prepare(region)
        overlay.set_appearance(bg_opacity=0, text_outline=True)
        overlay.render(region, lines)

        pixels = np.asarray(overlay.last_frame)
        box0, box1 = overlay.rendered_boxes
        top_region = pixels[box0[1]:box0[3], box0[0]:box0[2]]
        # No translucent #161925 fill when bg_opacity=0 and cover_source=False; transparent pixels remain alpha=0.
        assert np.any(top_region[:, :, 3] == 0)
        assert not np.any(np.all(top_region[:, :, :3] == (22, 25, 37), axis=-1))
        # Dark outline (#0b0d14) + opaque text present.
        assert np.any((top_region[:, :, 3] == 255) & np.all(top_region[:, :, :3] == (11, 13, 20), axis=-1))
        assert np.any((top_region[:, :, 3] == 255) & np.all(top_region[:, :, :3] == (248, 250, 252), axis=-1))

        # cover_source=True keeps an opaque #161925 background even when bg_opacity=0.
        bottom_region = pixels[box1[1] + 4:box1[3] - 4, box1[0] + 4:box1[2] - 4]
        assert np.all(bottom_region[:, :, 3] == 255)
        assert np.any(np.all(bottom_region[:, :, :3] == (22, 25, 37), axis=-1))

        # Toggling outline OFF removes dark outline pixels.
        overlay.set_appearance(text_outline=False)
        no_outline_top = np.asarray(overlay.last_frame)[box0[1]:box0[3], box0[0]:box0[2]]
        assert not np.any(np.all(no_outline_top[:, :, :3] == (11, 13, 20), axis=-1))
    finally:
        overlay.close()


def test_overlay_idle_timeout_fades_then_repeated_dialogue_restores_opacity(panel):
    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 320, 160)
    lines = (SimpleNamespace(box=(10, 20, 250, 45), translation="Phụ đề mờ dần", role="speaker"),)
    try:
        overlay.prepare(region)
        overlay.set_idle_timeout(60)
        overlay.set_speaker_editor(lambda _line: None, "Sửa")
        overlay.render(region, lines)
        dashboard.update()
        assert overlay._surface is not None
        edit_window, _button, position = overlay._edit_buttons[0]
        assert position is not None
        assert edit_window.state() != "withdrawn"
        assert int(overlay._surface.dib_view[:, :, 3].max()) == 255

        deadline = monotonic() + 3
        while monotonic() < deadline and overlay._fade_alpha > 0:
            dashboard.update()
            sleep(0.01)
        assert overlay._fade_alpha == 0
        assert int(overlay._surface.dib_view[:, :, 3].max()) == 0
        assert edit_window.state() == "withdrawn"

        overlay.render(region, lines)
        dashboard.update()
        assert overlay._fade_alpha == 1.0
        assert int(overlay._surface.dib_view[:, :, 3].max()) == 255
        assert edit_window.state() != "withdrawn"

        overlay.set_idle_timeout(0)
        overlay.render(region, (SimpleNamespace(box=(10, 20, 250, 45), translation="Phụ đề luôn hiển thị"),))
        for _ in range(10):
            dashboard.update()
            sleep(0.01)
        assert overlay._fade_alpha == 1.0
        assert int(overlay._surface.dib_view[:, :, 3].max()) == 255
    finally:
        overlay.close()


def test_overlay_font_scale_increases_rendered_text_height(panel):
    import numpy as np

    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 420, 200)
    lines = (SimpleNamespace(box=(10, 20, 320, 44), translation="Dòng phụ đề kiểm tra cỡ chữ"),)
    try:
        overlay.prepare(region)
        heights = []
        pixel_heights = []
        for scale in (80, 100, 160):
            overlay.set_appearance(font_scale=scale)
            overlay.render(region, lines)
            box = overlay.rendered_boxes[0]
            heights.append(box[3] - box[1])
            opaque_rows = np.where(np.any(np.asarray(overlay.last_frame)[:, :, 3] == 255, axis=1))[0]
            pixel_heights.append(int(opaque_rows[-1] - opaque_rows[0] + 1))
        assert heights[0] < heights[1] < heights[2]
        assert pixel_heights[0] < pixel_heights[1] < pixel_heights[2]
    finally:
        overlay.close()


def test_multimonitor_negative_coordinates_selection_and_bounding_capture_region(panel, monkeypatch, tmp_path):
    from dataclasses import replace

    import win32con
    import win32gui

    from core.settings.ocr_settings import OCRSettings
    from frontend.live import live_overlay
    from frontend.live.live_overlay import RegionPicker

    dashboard, _, _ = panel
    virtual = (-1920, 0, 3840, 1080)
    primary = (0, 0, 1920, 1080)
    monkeypatch.setattr(live_overlay, "virtual_screen_region", lambda: virtual)
    monkeypatch.setattr("frontend.ui.virtual_screen_region", lambda: virtual)
    monkeypatch.setattr(live_overlay, "primary_screen_region", lambda: primary)
    monkeypatch.setattr("frontend.ui.primary_screen_region", lambda: primary)
    monkeypatch.setattr(dashboard, "_extra_crops", {"desktop": {}, "window": {}})
    monkeypatch.setattr(dashboard, "_desktop_area", None)
    monkeypatch.setattr(dashboard, "_layout_root", tmp_path / "layouts")
    previous = dashboard._ocr_settings

    results = []
    picker = RegionPicker(dashboard, results.append, "Pick", "Cancel")
    try:
        assert picker.region == virtual
        hwnd = win32gui.GetAncestor(picker.window.winfo_id(), win32con.GA_ROOT)
        assert win32gui.GetWindowRect(hwnd) == (-1920, 0, 1920, 1080)
        picker.window.update()
        # Minimum drag filter rejects 3x3 accidental click/drag.
        picker._press(SimpleNamespace(x=120, y=50))
        picker._release(SimpleNamespace(x=123, y=53))
        assert results == [None]
    finally:
        if picker.window.winfo_exists():
            picker.close()

    try:
        # Default full screen stays on primary monitor.
        assert dashboard._desktop_capture_region() == primary

        # Multi-crop selection on left negative-X monitor computes tight bounding box.
        dashboard._apply_ocr_settings(replace(previous, crop_count=2))
        mock_picker = Mock()
        monkeypatch.setattr("frontend.ui.RegionPicker", mock_picker)
        dashboard.start_area_selection()
        assert mock_picker.call_args.kwargs["region"] == virtual
        mock_picker.call_args.args[1]((-1800, 100, 300, 80))
        mock_picker.call_args.args[1]((-1600, 220, 400, 120))

        assert dashboard._desktop_capture_region() == (-1800, 100, 600, 240)
        crops = dashboard._session_crops()
        assert crops[0][0].box(600, 240) == (0, 0, 300, 80)
        assert crops[1][0].box(600, 240) == (200, 120, 600, 240)

        # Saved negative-coordinate desktop layout round-trips cleanly.
        dashboard._desktop_dictionary_id = "left-monitor-game"
        dashboard._persist_game_layout()
        dashboard._desktop_area = None
        dashboard._extra_crops["desktop"] = {}
        assert dashboard._restore_game_layout("desktop", "left-monitor-game")
        assert dashboard._desktop_area == (-1800, 100, 300, 80)
        assert dashboard._desktop_capture_region() == (-1800, 100, 600, 240)
    finally:
        dashboard._picker = None
        dashboard._desktop_dictionary_id = None
        dashboard._extra_crops["desktop"] = {}
        dashboard._set_area(None)
        dashboard._apply_ocr_settings(previous)


def test_ocr_settings_load_recovers_from_invalid_det_or_rec_without_wiping_other_fields(tmp_path):
    import json

    from core.settings.ocr_settings import OCRSettings

    path = OCRSettings._path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "det": "invalid",
        "rec": 999,
        "flow": "direct",
        "qwen_model": "2b",
        "qwen_context": 8000,
        "translation_color": "#66ccff",
        "overlay_font_scale": 130,
        "overlay_bg_opacity": 40,
        "overlay_text_outline": False,
        "overlay_idle_timeout_ms": 8000,
    }), encoding="utf-8")

    loaded = OCRSettings.load(tmp_path)
    assert loaded.det == "small"
    assert loaded.rec == "small"
    assert loaded.flow == "direct"
    assert loaded.qwen_model == "2b"
    assert loaded.qwen_context == 8000
    assert loaded.translation_color == "#66ccff"
    assert loaded.overlay_font_scale == 130
    assert loaded.overlay_bg_opacity == 40
    assert loaded.overlay_text_outline is False
    assert loaded.overlay_idle_timeout_ms == 8000
    assert loaded.same_pipeline_as(OCRSettings(
        flow="direct", qwen_model="2b", qwen_context=8000, translation_color="#66ccff",
    ))

    path.write_text(json.dumps({
        "det": "medium",
        "overlay_font_scale": True,
        "overlay_bg_opacity": 101,
        "overlay_text_outline": "false",
        "overlay_idle_timeout_ms": 30001,
    }), encoding="utf-8")
    recovered = OCRSettings.load(tmp_path)
    assert recovered.det == "medium"
    assert recovered.overlay_font_scale == 100
    assert recovered.overlay_bg_opacity == 75
    assert recovered.overlay_text_outline is True
    assert recovered.overlay_idle_timeout_ms == 5000

    for kwargs in (
        {"overlay_font_scale": 79},
        {"overlay_font_scale": 161},
        {"overlay_font_scale": True},
        {"overlay_bg_opacity": -1},
        {"overlay_bg_opacity": 101},
        {"overlay_bg_opacity": False},
        {"overlay_text_outline": "true"},
        {"overlay_idle_timeout_ms": -1},
        {"overlay_idle_timeout_ms": 30001},
        {"overlay_idle_timeout_ms": True},
    ):
        with pytest.raises(ValueError):
            OCRSettings(**kwargs)


def test_overlay_move_cache_wrapping_and_dynamic_edit_button(panel):
    import win32con
    import win32gui

    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (-400, 50, 260, 140)
    token_line = SimpleNamespace(
        box=(10, 10, 140, 32),
        translation="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        role="speaker",
    )
    try:
        overlay.set_speaker_editor(Mock(), "Sửa tên")
        overlay.prepare(region)
        overlay.render(region, (token_line,))
        first_frame = overlay.last_frame
        assert first_frame is not None
        assert overlay.rendered_boxes[0][2] <= 260
        short_width = overlay._edit_buttons[0][0].winfo_width()

        # Identical render skips redraw via cache.
        overlay.render(region, (token_line,))
        assert overlay.last_frame is first_frame

        # In-place move to another negative X coordinate updates HWND without withdrawing.
        moved = (-300, 80, 260, 140)
        overlay.move(moved)
        hwnd = win32gui.GetAncestor(overlay.window.winfo_id(), win32con.GA_ROOT)
        assert overlay.window.state() != "withdrawn"
        assert win32gui.GetWindowRect(hwnd) == (-300, 80, -40, 220)
        overlay.render(moved, (token_line,))
        assert overlay.last_frame is first_frame

        # Longer edit label expands edit button width dynamically.
        overlay.set_speaker_editor(Mock(), "Edit character speaker name")
        overlay.render(moved, (token_line,))
        long_width = overlay._edit_buttons[0][0].winfo_width()
        assert long_width > short_width
    finally:
        overlay.close()


def test_overlay_reuses_layered_surface_reallocates_on_resize_and_cleans_on_close(panel, monkeypatch):
    import numpy as np

    from frontend.live import live_overlay
    from frontend.live.live_overlay import LiveOverlay, _premultiply_bgra

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    allocations = []
    original_create_dib = live_overlay._GDI32.CreateDIBSection

    def counting_create_dib(*args, **kwargs):
        allocations.append(True)
        return original_create_dib(*args, **kwargs)

    monkeypatch.setattr(live_overlay._GDI32, "CreateDIBSection", counting_create_dib)
    region = (0, 0, 320, 180)
    try:
        overlay.prepare(region)
        surface1 = overlay._surface
        assert surface1 is not None
        assert len(allocations) == 1

        # Top subtitle then bottom subtitle reuse the same DIB surface and zero stale pixels.
        overlay.render(region, (SimpleNamespace(box=(10, 10, 180, 34), translation="Dòng trên"),))
        assert overlay._surface is surface1
        assert len(allocations) == 1
        assert np.array_equal(surface1.dib_view, _premultiply_bgra(overlay.last_frame))

        overlay.render(region, (SimpleNamespace(box=(10, 130, 180, 154), translation="Dòng dưới"),))
        assert overlay._surface is surface1
        assert len(allocations) == 1
        assert np.all(surface1.dib_view[:100, :, :] == 0)
        assert np.array_equal(surface1.dib_view, _premultiply_bgra(overlay.last_frame))

        overlay.clear()
        assert overlay._surface is surface1
        assert surface1.dirty_bbox is None
        assert np.all(surface1.dib_view == 0)

        # Resize reallocates a new surface and releases the old one.
        resized = (0, 0, 400, 220)
        overlay.move(resized)
        overlay.render(resized, (SimpleNamespace(box=(10, 20, 220, 44), translation="Sau đổi cỡ"),))
        surface2 = overlay._surface
        assert surface2 is not None and surface2 is not surface1
        assert surface2.size == (400, 220)
        assert surface1.mem_dc is None and surface1.hbmp is None
        assert len(allocations) == 2
    finally:
        overlay.close()
    assert overlay._surface is None
    assert surface2.mem_dc is None and surface2.hbmp is None


def test_overlay_withdrawn_move_invalidates_size_and_empty_render_updates_rendered_pos(panel, monkeypatch):
    from frontend.live import live_overlay
    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    move_calls = []
    original_move = live_overlay._move_layered
    monkeypatch.setattr(live_overlay, "_move_layered", lambda *args: move_calls.append(args) or original_move(*args))

    try:
        overlay.prepare((0, 0, 300, 140))
        overlay.render((0, 0, 300, 140), (SimpleNamespace(box=(10, 10, 200, 40), translation="Xin chào"),))
        assert overlay.last_frame is not None

        overlay.set_visible(False)
        overlay.move((20, 30, 420, 200))
        assert overlay._render_key is None
        assert overlay.last_frame is None

        overlay.set_visible(True)
        assert overlay.last_frame is not None and overlay.last_frame.size == (420, 200)
        assert overlay._surface is not None and overlay._surface.size == (420, 200)

        move_calls.clear()
        empty_region = (20, 30, 420, 200)
        overlay.render(empty_region, (SimpleNamespace(box=(10, 10, 100, 30), translation="   "),))
        assert overlay._rendered_pos == (20, 30)
        overlay.render(empty_region, (SimpleNamespace(box=(10, 10, 100, 30), translation=""),))
        assert move_calls == []
    finally:
        overlay.close()


def test_overlay_default_vn_two_line_subtitle_fits_without_wrapping_or_double_padding(panel):
    from frontend.live.live_overlay import LiveOverlay, _PAD_X, _PAD_Y

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    subtitle = (
        "Mong muốn được nhìn kỹ hơn từ gần đấy một chút......!\n"
        "Thì có vẻ như nó sẽ rơi xuống từ trên cao, mềm mại như bông vậy phải không?"
    )
    try:
        region = (0, 0, 1198, 672)
        overlay.prepare(region)
        overlay.render(region, (SimpleNamespace(box=(220, 425, 1020, 490), translation=subtitle),))
        box = overlay.rendered_boxes[0]
        assert box[2] - box[0] <= 800 + 2 * _PAD_X
        assert box[3] - box[1] <= 75

        # Tight single-line height must not shrink due to double-subtracted _PAD_Y.
        tight_region = (0, 0, 300, 30)
        overlay.prepare(tight_region)
        overlay.render(tight_region, (SimpleNamespace(box=(10, 0, 290, 30), translation="Hello world"),))
        tight_box = overlay.rendered_boxes[0]
        assert tight_box[3] - tight_box[1] == 30

        overlay.render(
            tight_region,
            (SimpleNamespace(box=(10, 0, 290, 30), translation="Hello world", box_policy="fit_text"),),
        )
        fit_box = overlay.rendered_boxes[0]
        assert fit_box[3] - fit_box[1] == 21 + 2 * _PAD_Y
    finally:
        overlay.close()


def test_overlay_cover_box_policy_spans_full_source_dialogue_bounds_with_translucent_opacity(panel):
    import numpy as np

    from core.live.live_translation import TranslatedLine
    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 1200, 680)
    subtitle = "Giữa những người đang xem bài thi,\ntiếng xì xào đã lan rộng."
    line = TranslatedLine(
        (180, 520, 980, 590),
        "試験を見守る者たちの間に、\nざわめきが広がっていた。",
        subtitle,
        cover_source=False,
    )
    try:
        overlay.prepare(region)
        overlay.set_appearance(bg_opacity=75)
        overlay.render(region, (line,))

        assert len(overlay.rendered_boxes) == 1
        box = overlay.rendered_boxes[0]
        assert box[0] <= 180
        assert box[2] >= 980
        assert box[3] - box[1] >= 70

        pixels = np.asarray(overlay.last_frame)
        right_half_pixel = tuple(int(c) for c in pixels[555, 900])
        assert right_half_pixel[:3] == (22, 25, 37)
        assert right_half_pixel[3] == round(255 * 0.75) == 191
        assert line.box_policy == "cover_box"

        fit_line = TranslatedLine(
            (180, 520, 980, 590),
            line.source,
            subtitle,
            cover_source=False,
            box_policy="fit_text",
        )
        overlay.render(region, (fit_line,))
        assert overlay.rendered_boxes[0][2] < 900
        assert int(np.asarray(overlay.last_frame)[555, 900, 3]) == 0

        compact_line = TranslatedLine(
            (180, 520, 980, 590),
            line.source,
            subtitle,
            compact_background=True,
            cover_source=False,
        )
        overlay.render(region, (compact_line,))
        assert overlay.rendered_boxes[0][2] < 900
        assert overlay.rendered_boxes[0][3] <= 590

        explicit_compact_policy_line = TranslatedLine(
            (180, 520, 980, 590),
            line.source,
            subtitle,
            compact_background=False,
            cover_source=False,
            box_policy="compact_bottom",
        )
        overlay.render(region, (explicit_compact_policy_line,))
        assert overlay.rendered_boxes[0][2] < 900
        assert overlay.rendered_boxes[0][3] <= 590

        for fallback_policy in (None, "unrecognized_policy"):
            fallback_line = TranslatedLine(
                (180, 520, 980, 590),
                line.source,
                subtitle,
                compact_background=False,
                cover_source=False,
                box_policy=fallback_policy,
            )
            overlay.render(region, (fallback_line,))
            assert overlay.rendered_boxes[0][0] <= 180
            assert overlay.rendered_boxes[0][2] >= 980
    finally:
        overlay.close()


def test_native_settings_mousewheel_handles_precision_touchpad_deltas(panel, monkeypatch):
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    scrolls = []
    try:
        monkeypatch.setattr(dialog._body_scrollbar, "winfo_manager", lambda: "pack")
        monkeypatch.setattr(dialog._body_canvas, "yview_scroll", lambda units, what: scrolls.append((units, what)))
        monkeypatch.setattr(dialog, "winfo_containing", lambda _x, _y: None)

        # Precision touchpad deltas (< 120) must scroll by +1 / -1 rather than truncating to 0.
        for delta in (-30, 30, -120, 120):
            dialog._on_mousewheel(SimpleNamespace(delta=delta, x_root=0, y_root=0, widget=dialog.advanced_scroll))
        assert scrolls == [(1, "units"), (-1, "units"), (1, "units"), (-1, "units")]

        # Once advanced_frame is expanded, wheel events targeting advanced_scroll delegate to it instead.
        scrolls.clear()
        dialog._toggle_advanced()
        dialog._on_mousewheel(SimpleNamespace(delta=-30, x_root=0, y_root=0, widget=dialog.det_menu))
        assert scrolls == []

        monkeypatch.setattr(dialog, "winfo_containing", lambda _x, _y: dialog._body)
        dialog._on_mousewheel(SimpleNamespace(delta=-30, x_root=0, y_root=0, widget=dialog.det_menu))
        assert scrolls == [(1, "units")]
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_game_script_window_inherits_dictionary_ui_with_script_labels_and_saves(panel, tmp_path, monkeypatch):
    import customtkinter as ctk
    from core.game.live_game_dictionary import GameDictionary, GameTerm, game_dictionary_path
    from core.game.live_game_script import GameScript, list_game_scripts, script_path
    from frontend.live import game_dictionary_window
    from frontend.live.game_dictionary_window import GameDictionaryWindow, GameScriptWindow, SCRIPT_LABELS

    dashboard, _, _ = panel
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(dashboard, "_layout_root", tmp_path / "layouts")
    monkeypatch.setattr(dashboard, "_desktop_script_id", None)
    monkeypatch.setattr(game_dictionary_window.messagebox, "askyesno", lambda *_a, **_kw: True)
    assert issubclass(GameScriptWindow, GameDictionaryWindow)

    dict_profile = GameDictionary(game_dictionary_path("dict-keep"), label="Keep Dict")
    dict_profile.replace((GameTerm("アトリ", "ATRI"),))

    changed = Mock()
    editor = GameScriptWindow(
        dashboard, "VI", {}, None, None,
        dashboard._load_game_script, dashboard._create_game_script,
        dashboard._select_desktop_script, changed,
        delete_profile=dashboard._delete_game_script,
    )
    try:
        assert isinstance(editor, GameDictionaryWindow)
        assert editor.title() == SCRIPT_LABELS["VI"]["title"]
        assert editor.save_button.cget("text") == SCRIPT_LABELS["VI"]["save_list"]
        assert editor.create_button.cget("text") == SCRIPT_LABELS["VI"]["new"]
        assert editor.delete_profile_button.cget("text") == SCRIPT_LABELS["VI"]["delete_profile"]
        format_label = next(
            child for child in editor._content.winfo_children()
            if isinstance(child, ctk.CTkLabel) and child.cget("text") == SCRIPT_LABELS["VI"]["format"]
        )
        assert format_label.cget("wraplength") == 400
        assert format_label.cget("justify") == "left"

        editor.create_button.invoke()
        editor._create_dialog.name_entry.insert(0, "VN Script")
        editor._create_dialog.create_button.invoke()
        game_id = editor._game_id
        assert game_id is not None

        editor.entries_box.insert("1.0", "おはよう = Chào buổi sáng\nbad line")
        editor.save_button.invoke()
        assert editor.status.cget("text") == SCRIPT_LABELS["VI"]["separator"].format(line=2)

        editor.entries_box.delete("1.0", "end")
        editor.entries_box.insert("1.0", "おはよう = Chào buổi sáng\n" + r"もっと近くで 見てみたい = Tôi muốn\nnhìn gần hơn")
        editor.save_button.invoke()
        changed.assert_called_once()
        saved_script = changed.call_args.args[0]
        assert isinstance(saved_script, GameScript)
        assert saved_script.lookup("もっと近くで\n見てみたい") == "Tôi muốn\nnhìn gần hơn"
        assert script_path(game_id).is_file()
        assert not (tmp_path / "Live Trans" / "speaker-names" / f"{game_id}.json").exists()
        assert GameScript(script_path(game_id)).lookup("おはよう") == "Chào buổi sáng"
        assert list_game_scripts() == ((game_id, "VN Script"),)

        editor.delete_profile_button.invoke()
        assert list_game_scripts() == ()
        assert GameDictionary(game_dictionary_path("dict-keep")).entries == (GameTerm("アトリ", "ATRI"),)
    finally:
        if editor.winfo_exists():
            editor.destroy()

    en_editor = GameScriptWindow(
        dashboard, "EN", {}, None, None,
        dashboard._load_game_script, dashboard._create_game_script,
        Mock(), Mock(), delete_profile=Mock(),
    )
    try:
        assert en_editor.title() == SCRIPT_LABELS["EN"]["title"]
        assert en_editor.save_button.cget("text") == SCRIPT_LABELS["EN"]["save_list"]
    finally:
        en_editor.destroy()


def test_native_settings_script_and_dictionary_switches_are_mutually_exclusive(panel, tmp_path, monkeypatch):
    import win32con
    import win32gui

    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window
    from frontend import ui
    from frontend.live.game_dictionary_window import SCRIPT_LABELS

    dashboard, _, _ = panel
    previous = dashboard._ocr_settings
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    monkeypatch.setattr(
        ocr_settings_window.OCRSettingsWindow,
        "_work_area",
        lambda self, anchor=None: (0, 0, 1366, 720),
    )
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(flow="direct"))
    try:
        dashboard.btn_settings.invoke()
        dialog = dashboard._settings_window
        dialog.advanced_button.invoke()
        slaves = dialog.advanced_scroll.pack_slaves()
        assert dialog.game_script_switch.master is dialog.advanced_scroll
        assert slaves.index(dialog.game_script_switch) > slaves.index(dialog.game_dictionary_switch)
        assert dialog.game_script_switch.cget("text") == SCRIPT_LABELS["VI"]["enabled"]
        assert dialog.game_script_button.cget("text") == SCRIPT_LABELS["VI"]["title"]
        assert not dialog.game_script_switch.get()
        assert not dialog.game_script_button.winfo_manager()

        # Enable Dictionary -> buttons visible, Script stays OFF.
        dialog.game_dictionary_switch.toggle()
        assert dialog.game_dictionary_switch.get()
        assert dialog.game_dictionary_button.winfo_manager() == "pack"
        assert dialog.speaker_boxes_button.winfo_manager() == "pack"
        assert not dialog.game_script_switch.get()
        assert not dialog.game_script_button.winfo_manager()
        assert dialog._selection().game_dictionary_enabled is True
        assert dialog._selection().game_script_enabled is False

        # Enable Script -> immediately turns Dictionary OFF and hides dictionary & speaker-box buttons.
        dialog.game_script_switch.toggle()
        assert dialog.game_script_switch.get()
        assert dialog.game_script_button.winfo_manager() == "pack"
        assert not dialog.game_dictionary_switch.get()
        assert not dialog.game_dictionary_button.winfo_manager()
        assert not dialog.speaker_boxes_button.winfo_manager()
        assert dialog._selection().game_script_enabled is True
        assert dialog._selection().game_dictionary_enabled is False

        # Enable Dictionary again -> immediately turns Script OFF and hides script button.
        dialog.game_dictionary_switch.toggle()
        assert dialog.game_dictionary_switch.get()
        assert dialog.game_dictionary_button.winfo_manager() == "pack"
        assert not dialog.game_script_switch.get()
        assert not dialog.game_script_button.winfo_manager()

        # Switch back to Script, open Script editor from Settings, then verify 1366x768 fit & save.
        dialog.game_script_switch.toggle()
        deadline = monotonic() + 2
        while not dialog.save_button.winfo_ismapped() and monotonic() < deadline:
            dialog.update()
            sleep(0.01)
        hwnd = win32gui.GetAncestor(dialog.winfo_id(), win32con.GA_ROOT)
        assert dialog.save_button.winfo_ismapped()
        assert dialog.save_button.winfo_rooty() + dialog.save_button.winfo_height() <= 720
        assert win32gui.GetWindowRect(hwnd)[3] <= 720

        dialog.game_script_button.invoke()
        assert dashboard._script_window is not None and dashboard._script_window.winfo_exists()
        dashboard._script_window.destroy()

        dialog.save_button.invoke()
        saved = OCRSettings.load(tmp_path)
        assert saved.game_script_enabled is True
        assert saved.game_dictionary_enabled is False
    finally:
        for win in (dashboard._script_window, dashboard._settings_window):
            if win is not None and win.winfo_exists():
                win.destroy()
        dashboard._apply_ocr_settings(previous)


def test_control_panel_wires_script_across_desktop_window_and_text_hook_and_hot_swaps(panel, tmp_path, monkeypatch):
    from dataclasses import replace

    from core.live import live_text_hook, live_translation
    from core.game.live_game_dictionary import window_game_id
    from core.game.live_game_script import GameScript, path_game_id, script_path
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from frontend.live import live_game_layout
    from frontend import ui

    dashboard, session, _ = panel
    previous = dashboard._ocr_settings
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ui, "model_items", lambda *_: [])
    monkeypatch.setattr(dashboard, "_layout_root", tmp_path / "layouts")
    monkeypatch.setattr(dashboard, "_desktop_dictionary_id", None)
    monkeypatch.setattr(dashboard, "_desktop_script_id", None)
    monkeypatch.setattr(dashboard, "_window_dictionary_id", None)
    monkeypatch.setattr(dashboard, "_extra_crops", {"desktop": {}, "window": {}})
    monkeypatch.setattr("frontend.live.game_dictionary_window.messagebox.askyesno", lambda *_a, **_kw: True)

    try:
        # 1. Desktop Script profile selection, layout persistence, and trigger_scan guard.
        dashboard._apply_ocr_settings(replace(PRESETS["Flash"], game_script_enabled=True))
        script_win = dashboard._open_game_script()
        assert not script_win._window_capture
        script_win._create_profile("Desktop VN")
        script_win._use_for_desktop()
        desktop_id = dashboard._desktop_script_id
        assert desktop_id is not None
        assert live_game_layout.load_desktop_script_selection(dashboard._layout_root) == desktop_id
        assert live_game_layout.load_desktop_selection(dashboard._layout_root) is None

        script_win.entries_box.insert("1.0", "おはよう = Chào buổi sáng")
        script_win.save_button.invoke()

        # Pressing ` / trigger_scan while _script_window is open must not start live capture.
        session.start.reset_mock()
        dashboard.trigger_scan()
        session.start.assert_not_called()
        script_win.destroy()

        area = (15, 25, 220, 120)
        dashboard._set_area(area)
        dashboard._persist_game_layout()
        dashboard._desktop_area = None
        assert dashboard._restore_game_layout("desktop", dashboard._active_layout_profile_id())
        assert dashboard._desktop_area == area

        with monkeypatch.context() as patch:
            make_live = Mock()
            patch.setattr(live_translation, "LiveTranslationSession", make_live)
            dashboard._create_live_session()
            assert make_live.call_args.kwargs["game_script"].lookup("おはよう") == "Chào buổi sáng"

        # Editing active script refreshes running _live_session.
        dashboard._live_session = session
        dashboard._active_script = GameScript(script_path(desktop_id))
        dashboard._active_script_id = desktop_id
        script_win = dashboard._open_game_script()
        script_win.entries_box.insert("end", "\nはい = Vâng")
        script_win.save_button.invoke()
        session.refresh_game_script.assert_called_once()
        script_win.destroy()

        # 2. Window mode shares window_game_id and populates catalog title.
        dashboard._set_live_capture_mode("window")
        target = Mock(title="Window VN", pid=4242)
        target.bounds.return_value = (0, 0, 800, 600)
        monkeypatch.setattr("core.window_capture.window_executable", lambda pid: (
            tmp_path / "window_vn.exe" if pid == 4242 else None
        ))
        dashboard._select_live_window(target)
        win_id = window_game_id(4242)
        assert dashboard._current_script_id() == win_id
        GameScript(script_path(win_id), label="Window VN").replace_entries_text("開始 = Bắt đầu")
        script_win = dashboard._open_game_script()
        assert script_win._window_capture is True
        assert script_win._game_id == win_id
        assert script_win._catalog[win_id] == "Window VN"
        script_win.destroy()
        with monkeypatch.context() as patch:
            make_live = Mock()
            patch.setattr(live_translation, "LiveTranslationSession", make_live)
            dashboard._create_live_session()
            assert make_live.call_args.kwargs["game_script"].lookup("開始") == "Bắt đầu"
        dashboard._set_live_capture_mode("desktop")

        # 3. Review Focus #5: Active Text Hook hot-swaps via configure_script WITHOUT closing LunaHook.
        game_exe = tmp_path / "novel_hook.exe"
        game_exe.touch()
        hook_id = path_game_id(game_exe)
        GameScript(script_path(hook_id), label="Novel Hook").replace_entries_text("セリフ = Lời thoại kịch bản")

        hook_target = Mock(pid=5150, title="Novel Hook Window")
        hook_target.bounds.return_value = (10, 20, 800, 600)
        hook_target.is_foreground.return_value = True
        hook_session = Mock(selected_stream="dialogue", source_revision=1, token_count=0)
        hook_session.streams.return_value = ()
        hook_session.poll.return_value = None
        make_hook = Mock(return_value=hook_session)

        monkeypatch.setattr(live_text_hook, "find_game_window", lambda _p: hook_target)
        monkeypatch.setattr(live_text_hook, "LiveTextHookSession", make_hook)
        monkeypatch.setattr(ui, "ocr_model_ready", lambda *_a: True)
        monkeypatch.setattr(dashboard, "_hook_game_path", game_exe)
        monkeypatch.setattr(dashboard, "_hook_game_window", hook_target)

        dashboard._apply_ocr_settings(OCRSettings(flow="direct", game_script_enabled=False))
        dashboard.hook_switch.toggle()
        dashboard.btn_scan.invoke()
        assert dashboard._hook_session is hook_session
        assert make_hook.call_args.kwargs["game_script"] is None

        # Enable Script while Text Hook is active -> configure_script called, close NOT called.
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", game_script_enabled=True))
        assert dashboard._hook_session is hook_session
        hook_session.close.assert_not_called()
        hook_session.configure_script.assert_called_once()
        configured = hook_session.configure_script.call_args.args[0]
        assert configured.lookup("セリフ") == "Lời thoại kịch bản"

        # Opening Script editor under Text Hook binds to path_game_id and refreshes hook_session on save.
        script_win = dashboard._open_game_script()
        assert script_win._window_capture is True
        assert script_win._game_id == hook_id
        assert script_win.profile_status.cget("text") == script_win.texts["window_active"]
        script_win.entries_box.insert("end", "\n次 = Tiếp theo")
        script_win.save_button.invoke()
        hook_session.refresh_game_script.assert_called_once()
        script_win.destroy()

        # Disable Script while Text Hook is active -> configure_script(None), still no close.
        hook_session.configure_script.reset_mock()
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", game_script_enabled=False))
        hook_session.configure_script.assert_called_once_with(None)
        hook_session.close.assert_not_called()

        # Starting Text Hook fresh with Script enabled passes GameScript directly.
        dashboard._stop_live()
        make_hook.reset_mock()
        dashboard._apply_ocr_settings(OCRSettings(flow="direct", game_script_enabled=True))
        dashboard.btn_scan.invoke()
        assert make_hook.call_args.kwargs["game_script"].lookup("次") == "Tiếp theo"
    finally:
        for win in (dashboard._script_window, dashboard._settings_window):
            if win is not None and win.winfo_exists():
                win.destroy()
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()
        dashboard._stop_live()
        dashboard._close_live_session()
        dashboard._apply_ocr_settings(previous)


def test_control_panel_streams_partial_updates_to_overlay_without_polluting_history_box(panel, monkeypatch):
    from core.live import live_text_hook
    from core.live.live_translation import LiveUpdate, TranslatedLine

    dashboard, session, overlay = panel
    before_history = dashboard.history_box.get("1.0", "end")

    # 1. Live OCR continuous mode: partials render on overlay, never log to history_box or ack render_id.
    dashboard._start_live()
    region = dashboard._live_region
    partial_1 = TranslatedLine((10, 10, 200, 40), "原文パート", "Đang ")
    partial_2 = TranslatedLine((10, 10, 200, 40), "原文パート", "Đang dịch ")
    final_line = TranslatedLine((10, 10, 200, 40), "原文パート", "Đang dịch xong")

    try:
        session.poll.return_value = LiveUpdate(region, (partial_1,), render_id=7, is_partial=True)
        dashboard._poll_live()
        overlay.render.assert_called_with(region, (partial_1,))
        assert dashboard.history_box.get("1.0", "end") == before_history
        assert dashboard._last_live_pairs == set()
        session.acknowledge_render.assert_not_called()

        session.poll.return_value = LiveUpdate(region, (partial_2,), render_id=8, is_partial=True)
        dashboard._poll_live()
        overlay.render.assert_called_with(region, (partial_2,))
        assert dashboard.history_box.get("1.0", "end") == before_history
        session.acknowledge_render.assert_not_called()

        session.poll.return_value = LiveUpdate(region, (final_line,), render_id=9, is_partial=False)
        dashboard._poll_live()
        overlay.render.assert_called_with(region, (final_line,))
        session.acknowledge_render.assert_called_once_with(9)
        history_after_live = dashboard.history_box.get("1.0", "end")
        assert "Đang dịch xong" in history_after_live
        assert history_after_live.count("原文パート") == before_history.count("原文パート") + 1
    finally:
        dashboard._stop_live()

    # 2. Translate-once mode: partial keeps _once_request_id active and doesn't touch history_box.
    dashboard._set_live_capture_mode("once")
    session.request_once.return_value = 42
    try:
        dashboard._start_live()
        once_region = dashboard._once_region
        once_partial = TranslatedLine((10, 10, 200, 40), "一度だけ原文", "Một phần ")
        once_final = TranslatedLine((10, 10, 200, 40), "一度だけ原文", "Một lần hoàn chỉnh")

        session.poll.return_value = LiveUpdate(once_region, (once_partial,), request_id=42, is_partial=True)
        dashboard._poll_live()
        overlay.render.assert_called_with(once_region, (once_partial,))
        assert dashboard._once_request_id == 42
        assert dashboard.history_box.get("1.0", "end") == history_after_live

        session.poll.return_value = LiveUpdate(once_region, (once_final,), request_id=42, is_partial=False)
        dashboard._poll_live()
        overlay.render.assert_called_with(once_region, (once_final,))
        assert dashboard._once_request_id is None
        history_after_once = dashboard.history_box.get("1.0", "end")
        assert "Một lần hoàn chỉnh" in history_after_once
        assert "Một phần \n" not in history_after_once
    finally:
        dashboard._stop_live()
        dashboard._set_live_capture_mode("desktop")

    # 3. Text Hook mode: partial HookSubtitle renders on overlay, doesn't pollute history_box or _hook_pair.
    hook = Mock(selected_stream="dialogue", source_revision=1, token_count=12)
    hook.streams.return_value = ()
    hook_target = Mock()
    hook_target.bounds.return_value = (50, 60, 800, 600)
    hook_target.is_foreground.return_value = True
    dashboard._hook_session = hook
    dashboard._hook_target = hook_target
    dashboard._hook_region = (50, 60, 800, 600)
    dashboard._hook_revision = 1
    dashboard._hook_pair = None
    dashboard._live_overlay = overlay
    try:
        hook.poll.return_value = live_text_hook.HookSubtitle("フック原文", "Bản hook ", is_partial=True)
        dashboard._poll_live()
        rendered = overlay.render.call_args.args[1][0]
        assert rendered.translation == "Bản hook "
        assert dashboard._hook_pair is None
        assert dashboard.history_box.get("1.0", "end") == history_after_once

        final_sub = live_text_hook.HookSubtitle("フック原文", "Bản hook đầy đủ", is_partial=False)
        hook.poll.return_value = final_sub
        dashboard._poll_live()
        rendered = overlay.render.call_args.args[1][0]
        assert rendered.translation == "Bản hook đầy đủ"
        assert dashboard._hook_pair == final_sub
        history_after_hook = dashboard.history_box.get("1.0", "end")
        assert "Bản hook đầy đủ" in history_after_hook
        assert history_after_hook.count("フック原文") == history_after_once.count("フック原文") + 1
    finally:
        dashboard._hook_session = None
        dashboard._hook_target = None
        dashboard._hook_region = None
        dashboard._hook_pair = None
        dashboard._last_live_pairs.clear()


def test_guide_content_includes_concise_script_chapter_in_vi_and_en(panel):
    from frontend.guide.guide_content import GUIDE_TEXT

    dashboard, _, _ = panel
    vi_titles = [title for title, _ in GUIDE_TEXT["VI"]["chapters"]]
    en_titles = [title for title, _ in GUIDE_TEXT["EN"]["chapters"]]
    assert vi_titles.index("Kịch bản") == vi_titles.index("Từ điển game") + 1
    assert en_titles.index("Script") == en_titles.index("Game dictionary") + 1

    vi_blocks = dict(GUIDE_TEXT["VI"]["chapters"])["Kịch bản"]
    en_blocks = dict(GUIDE_TEXT["EN"]["chapters"])["Script"]
    assert len(vi_blocks) == 4
    assert len(en_blocks) == 4
    vi_text = "\n".join(f"{h}: {p}" for h, p in vi_blocks)
    en_text = "\n".join(f"{h}: {p}" for h, p in en_blocks)
    for token in ("Cài đặt → Nâng cao", "Bật kịch bản", "Flash", "Singularity", "Text Hook", "=", "\\n"):
        assert token in vi_text
    for token in ("Settings → Advanced", "Enable script", "Flash", "Singularity", "Text Hook", "=", "\\n"):
        assert token in en_text

    try:
        dashboard._change_language("VI")
        dashboard.btn_guide.invoke()
        guide = dashboard._guide_window
        dashboard.update()
        idx = vi_titles.index("Kịch bản")
        assert "Kịch bản" in guide.chapter_buttons[idx].cget("text")
        guide.chapter_buttons[idx].invoke()
        dashboard.update()
        assert guide.chapter_bodies[idx].winfo_ismapped()
        guide.destroy()

        dashboard._change_language("EN")
        dashboard.btn_guide.invoke()
        guide = dashboard._guide_window
        dashboard.update()
        idx_en = en_titles.index("Script")
        assert "Script" in guide.chapter_buttons[idx_en].cget("text")
        guide.chapter_buttons[idx_en].invoke()
        dashboard.update()
        assert guide.chapter_bodies[idx_en].winfo_ismapped()
    finally:
        guide = getattr(dashboard, "_guide_window", None)
        if guide is not None and guide.winfo_exists():
            guide.destroy()
        dashboard._change_language("VI")


def test_settings_window_displays_current_version_badge(panel, tmp_path, monkeypatch):
    from core.config import APP_VERSION
    from core.settings.ocr_settings import OCRSettings
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    dialog = ocr_settings_window.OCRSettingsWindow(dashboard, tmp_path, OCRSettings(), "VI", lambda _s: None)
    try:
        assert dialog.version_label.cget("text") == f"v{APP_VERSION}"
    finally:
        dialog.destroy()

    (tmp_path / "app-version.txt").write_text("0.1.9", encoding="ascii")
    installed_dialog = ocr_settings_window.OCRSettingsWindow(dashboard, tmp_path, OCRSettings(), "EN", lambda _s: None)
    try:
        assert installed_dialog.version_label.cget("text") == "v0.1.9"
    finally:
        installed_dialog.destroy()


def test_minimal_settings_syncs_slider_controls_and_tiered_text_colors(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import INTERFACE_MINIMAL, OCRSettings
    from frontend import ui
    from frontend.settings import ocr_settings_window
    from frontend.settings.ocr_settings_window import _PRESET_APPEARANCES, _STANDARD, _mix_colors

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(settings_interface=INTERFACE_MINIMAL))
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        dashboard.update()
        canvas = dialog.slider.canvas
        expected_slider_fills = {3: "#514b91", 4: "#236c3b", 5: "#a9542e", 6: "#261742"}
        expected_mixes = {"Ultra": 0.60, "Extreme": 0.80, "Ultimate": 0.95, "Singularity": 0.95}
        for index, name in ((3, "Ultra"), (4, "Extreme"), (5, "Ultimate"), (6, "Singularity")):
            dialog.preset_buttons[index].invoke()
            dashboard.update()
            theme = _PRESET_APPEARANCES[name]
            expected_text = _mix_colors(_STANDARD.ink, theme.ink, expected_mixes[name])
            assert dialog._appearance_job is None
            assert canvas.itemcget("preset-fill", "fill") == expected_slider_fills[index]
            assert dialog.levels.cget("fg_color") == theme.surface
            assert dialog.levels.cget("border_color") == theme.border
            assert dialog.interface_menu.cget("fg_color") == theme.control
            assert dialog.font_scale_menu.cget("fg_color") == theme.control
            assert dialog.crop_count_menu.cget("fg_color") == theme.control
            assert dialog.translation_color_button.cget("fg_color") == theme.control
            assert dialog.save_button.cget("fg_color") == ("#313244" if name == "Singularity" else theme.control)
            assert dialog.text_outline_switch.cget("progress_color") == theme.selected
            assert dialog.bg_opacity_slider.cget("progress_color") == theme.selected
            assert dialog.delay_entry.cget("border_color") == theme.border
            assert dialog.title_label.cget("text_color") == expected_text
            assert dialog._primary_labels[0].cget("text_color") == expected_text
            assert dialog.bg_opacity_value.cget("text_color") == expected_text
            assert dialog.save_button.cget("text_color") == expected_text

        dialog.preset_buttons[0].invoke()
        dashboard.update()
        assert dialog.levels.cget("fg_color") == _STANDARD.surface
        assert dialog.interface_menu.cget("fg_color") == _STANDARD.control
        assert dialog.text_outline_switch.cget("progress_color") == _STANDARD.control
        assert dialog.title_label.cget("text_color") == _STANDARD.ink
        assert dialog._primary_labels[0].cget("text_color") == _STANDARD.ink
    finally:
        dialog.destroy()


@pytest.mark.parametrize("preset", ["Ultra", "Extreme", "Ultimate", "Singularity"])
def test_game_script_and_dictionary_editors_inherit_preset_theme(panel, tmp_path, monkeypatch, preset):
    from frontend.settings.ocr_settings_window import _PRESET_APPEARANCES
    from frontend.settings.web_settings import WebSettingsSession

    dashboard, _, _ = panel
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    theme = _PRESET_APPEARANCES[preset]
    session = WebSettingsSession(
        dashboard, tmp_path, dashboard._ocr_settings, "VI", lambda _s: None,
        on_dictionary=dashboard._open_game_dictionary,
        on_script=dashboard._open_game_script,
    )
    try:
        session.request("manage_script", {"theme_preset": preset}, lambda _r: None)
        script_win = session._game_editor
        assert script_win.profile_menu.cget("fg_color") == theme.control
        assert script_win.save_button.cget("fg_color") == theme.control
        assert script_win.entries_box.cget("border_color") == theme.border
        assert script_win._profile_heading.cget("text_color") == theme.ink
        script_win.destroy()

        session.request("manage_dictionary", {"theme_preset": preset}, lambda _r: None)
        dict_win = session._game_editor
        assert dict_win.profile_menu.cget("fg_color") == theme.control
        assert dict_win.save_button.cget("fg_color") == theme.control
        assert dict_win.entries_box.cget("border_color") == theme.border
        dict_win.destroy()
    finally:
        session.close()


def test_native_settings_hides_dictionary_and_ocr_selectors_when_vision_enabled(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings
    from frontend import ui
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_args: [])
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(
        dashboard,
        "_ocr_settings",
        OCRSettings(det="medium", rec="medium", flow=FLOW_DIRECT, game_dictionary_enabled=True),
    )
    dashboard.btn_settings.invoke()
    dialog = dashboard._settings_window
    try:
        assert dialog.det_menu.winfo_manager() == "pack"
        assert dialog.rec_menu.winfo_manager() == "pack"
        assert dialog.game_dictionary_switch.winfo_manager() == "pack"
        assert dialog.game_dictionary_switch.get() == 1
        assert dialog.game_dictionary_button.winfo_manager() == "pack"

        dialog.vision_checkbox.select()
        dialog._update_selection()
        assert not dialog._field_labels["det"].winfo_manager()
        assert not dialog.det_menu.winfo_manager()
        assert not dialog._field_labels["rec"].winfo_manager()
        assert not dialog.rec_menu.winfo_manager()
        assert not dialog.game_dictionary_switch.winfo_manager()
        assert not dialog.game_dictionary_button.winfo_manager()
        assert dialog.game_dictionary_switch.get() == 0
        assert "Tiny det · Vision" in dialog.summary.cget("text")
        assert dialog._selection().qwen_vision is True
        assert dialog._selection().game_dictionary_enabled is False

        dialog.game_script_switch.select()
        dialog._sync_game_script_button()
        assert "Tiny det · Small rec · Vision" in dialog.summary.cget("text")
        assert dialog._selection().game_script_enabled is True
        assert dialog._selection().game_dictionary_enabled is False

        dialog.vision_checkbox.deselect()
        dialog._update_selection()
        slaves = dialog.advanced_scroll.pack_slaves()
        assert dialog.det_menu in slaves
        assert dialog.rec_menu in slaves
        assert slaves.index(dialog.det_menu) < slaves.index(dialog.rec_menu) < slaves.index(dialog.flow_menu)
        assert slaves.index(dialog.game_dictionary_switch) < slaves.index(dialog.game_script_switch)
        assert "Medium det · Medium rec" in dialog.summary.cget("text")
    finally:
        dialog.destroy()


def test_history_log_suppresses_punctuation_jitter_but_logs_updated_translation(panel):
    from core.live.live_translation import LiveUpdate, TranslatedLine

    dashboard, session, overlay = panel
    steady_translation = "Em đã hiểu được vẻ đẹp tuyệt vời của quê hương mình..."
    interspersed_translation = "Hãy tiến tới điểm đến tiếp theo."
    updated_translation = "Em đã thấu hiểu vẻ đẹp quê hương..."

    jitter_sources = (
        "愛する故郷の素晴らしさを、わかってくれた….。",
        "愛する故郷の素晴らしさを、わかってくれた……….。",
        "愛する故郷の素晴らしさを、わかってくれた…….。",
        "愛する故郷の素晴らしさを、わかってくれた……。▼",
        "愛する故郷の素晴らしさを、わかってくれた…..…。",
    )

    assert steady_translation not in dashboard.history_box.get("1.0", "end")

    dashboard._start_live()
    region = dashboard._live_region
    try:
        sequence = (
            (jitter_sources[0], steady_translation),
            (jitter_sources[1], steady_translation),
            ("次の目的地へ向かおう。", interspersed_translation),
            (jitter_sources[2], steady_translation),
            (jitter_sources[3], steady_translation),
            (jitter_sources[4], steady_translation),
        )
        for src, trans in sequence:
            line = TranslatedLine((10, 10, 300, 44), src, trans)
            session.poll.return_value = LiveUpdate(region, (line,))
            dashboard._poll_live()
            overlay.render.assert_called_with(region, (line,))

        logged = dashboard.history_box.get("1.0", "end")
        assert logged.count(steady_translation) == 1
        assert logged.count(interspersed_translation) == 1
        assert bool(dashboard._last_live_pairs) is True

        # Updated translation for the same canonical source (e.g., after dictionary/script edit) IS logged.
        updated_line = TranslatedLine(
            (10, 10, 300, 44),
            "愛する故郷の素晴らしさを、わかってくれた……。",
            updated_translation,
        )
        session.poll.return_value = LiveUpdate(region, (updated_line,))
        dashboard._poll_live()

        logged_after_update = dashboard.history_box.get("1.0", "end")
        assert logged_after_update.count(steady_translation) == 1
        assert logged_after_update.count(updated_translation) == 1

        # _clear_crop_context() resets _recent_live_history so polling the same line logs it again.
        dashboard._clear_crop_context()
        assert not dashboard._recent_live_history
        session.poll.return_value = LiveUpdate(region, (updated_line,))
        dashboard._poll_live()
        assert dashboard.history_box.get("1.0", "end").count(updated_translation) == 2

        # clear_screen() also resets _recent_live_history so polling the same line logs it again.
        dashboard.clear_screen()
        assert not dashboard._recent_live_history
        session.poll.return_value = LiveUpdate(region, (updated_line,))
        dashboard._poll_live()
        assert dashboard.history_box.get("1.0", "end").count(updated_translation) == 3
    finally:
        dashboard._stop_live()

    # _close_live_session() also clears _recent_live_history.
    dashboard._recent_live_history.append(("stale", "stale"))
    dashboard._close_live_session()
    assert not dashboard._recent_live_history


def test_overlay_renders_japanese_brackets_and_symbols_via_fallback_font_without_tofu(panel, tmp_path):
    from pathlib import Path

    import numpy as np

    from frontend.live.live_overlay import (
        LiveOverlay,
        _FONT_PATH,
        _get_font,
        _read_font_codepoints,
        _split_font_runs,
    )

    # Corrupt or missing font files must safely return an empty codepoint set.
    missing = tmp_path / "does_not_exist.ttf"
    corrupt = tmp_path / "corrupt.ttf"
    corrupt.write_bytes(b"not-a-valid-font")
    assert _read_font_codepoints(missing) == frozenset()
    assert _read_font_codepoints(corrupt) == frozenset()

    sample = '("『Nếu cứ thế này thì khó lắm』… ♪")'
    primary_font = _get_font(16)
    primary_cps = _read_font_codepoints(_FONT_PATH)
    assert ord("『") not in primary_cps
    assert ord("』") not in primary_cps
    assert ord("♪") not in primary_cps

    # Pure Vietnamese/Latin fast path stays on the single primary font.
    plain_runs = _split_font_runs("Nếu cứ thế này thì khó lắm…", 16)
    assert len(plain_runs) == 1 and plain_runs[0][1] is primary_font

    runs = _split_font_runs(sample, 16)
    assert "".join(seg for seg, _font in runs) == sample
    char_fonts = {ch: font for seg, font in runs for ch in seg}
    for special in ("『", "』", "♪"):
        assigned = char_fonts[special]
        assert assigned is not primary_font
        assigned_cps = _read_font_codepoints(Path(assigned.path))
        assert ord(special) in assigned_cps
    for latin_vn in ("N", "ế", "ứ", "ắ"):
        assert char_fonts[latin_vn] is primary_font

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 520, 180)
    try:
        overlay.prepare(region)
        overlay.render(region, (SimpleNamespace(box=(20, 40, 480, 90), translation=sample),))
        assert overlay.last_frame is not None
        assert len(overlay.rendered_boxes) == 1
        rendered_box = overlay.rendered_boxes[0]
        assert rendered_box[2] <= 520 and rendered_box[3] <= 180
        assert np.any(np.asarray(overlay.last_frame)[:, :, 3] == 255)

        # Narrow target box wraps mixed Vietnamese + Japanese brackets cleanly within bounds.
        overlay.render(region, (SimpleNamespace(box=(20, 20, 180, 70), translation=sample),))
        wrapped_box = overlay.rendered_boxes[0]
        assert wrapped_box[2] - wrapped_box[0] <= 172
        arr = np.asarray(overlay.last_frame)
        ys, xs = np.where(arr[:, :, 3] == 255)
        assert int(xs.min()) >= wrapped_box[0] and int(xs.max()) < wrapped_box[2]
        assert int(ys.min()) >= wrapped_box[1] and int(ys.max()) < wrapped_box[3]

        overlay.render(region, (SimpleNamespace(box=(20, 40, 180, 84), translation="『』"),))
        brackets_frame = np.asarray(overlay.last_frame).copy()

        overlay.render(region, (SimpleNamespace(box=(20, 40, 180, 84), translation="\ufffe\ufffe"),))
        tofu_frame = np.asarray(overlay.last_frame).copy()

        assert not np.array_equal(brackets_frame, tofu_frame)
    finally:
        overlay.close()


def test_overlay_lazy_loads_only_selected_fallback_font_face(panel, monkeypatch):
    from pathlib import Path

    from frontend.live import live_overlay
    from frontend.live.live_overlay import LiveOverlay

    assert live_overlay._read_font_codepoints.cache_info().maxsize == 64

    opened: list[tuple[str, int]] = []
    real_truetype = live_overlay.ImageFont.truetype

    def spy_truetype(font, size, *args, **kwargs):
        opened.append((Path(str(font)).name.lower(), int(size)))
        return real_truetype(font, size, *args, **kwargs)

    monkeypatch.setattr(live_overlay, "_FONT_CACHE", {})
    monkeypatch.setattr(live_overlay, "_FALLBACK_FACE_CACHE", {})
    monkeypatch.setattr(live_overlay.ImageFont, "truetype", spy_truetype)

    # Resolving the fallback catalog must never eagerly open FreeType faces.
    catalog = live_overlay._get_fallback_catalog()
    assert catalog
    assert opened == []

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 420, 120)
    try:
        overlay.prepare(region)
        overlay.render(region, (SimpleNamespace(box=(20, 30, 320, 74), translation="『Xin chào』"),))
        assert overlay.last_frame is not None
        opened_names = {name for name, _size in opened}
        assert "segoeui.ttf" in opened_names
        assert any(name in opened_names for name in ("yugothm.ttc", "yugothr.ttc", "meiryo.ttc", "msgothic.ttc"))
        assert "malgun.ttf" not in opened_names
        assert "seguisym.ttf" not in opened_names

        # Repeated run splitting at an already-cached size opens zero additional FreeType faces.
        count_before = len(opened)
        cached_size = next(size for name, size in opened if name != "segoeui.ttf")
        live_overlay._split_font_runs("『Xin chào』", cached_size)
        assert len(opened) == count_before
    finally:
        overlay.close()


def test_overlay_2d_collision_keeps_horizontally_separate_boxes_unshifted(panel):
    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 1000, 700)
    try:
        overlay.prepare(region)

        # 1) Tall right-side box must not push unrelated left speaker/dialogue boxes down.
        lines = (
            SimpleNamespace(box=(580, 480, 920, 640), translation="JN"),
            SimpleNamespace(box=(220, 500, 460, 530), translation="Daring Tact"),
            SimpleNamespace(box=(220, 560, 550, 600), translation="Câu thoại chính"),
        )
        overlay.render(region, lines)
        assert len(overlay.rendered_boxes) == 3
        box_right, box_speaker, box_dialogue = overlay.rendered_boxes
        assert box_right[1] <= 482
        assert box_speaker[1] <= 510
        assert box_dialogue[1] >= box_speaker[3]
        assert box_dialogue[1] <= 570
        assert (box_dialogue[3] - box_dialogue[1]) >= 24

        # 2) Two side-by-side fragments on the same row must stay aligned without stair-stepping,
        # while a full-width box overlapping both horizontally stacks below them.
        row_lines = (
            SimpleNamespace(box=(200, 600, 380, 630), translation="Em và chị"),
            SimpleNamespace(box=(400, 600, 580, 630), translation="cảm nhận cơn gió"),
            SimpleNamespace(box=(200, 620, 580, 650), translation="Dòng phía dưới"),
        )
        overlay.render(region, row_lines)
        assert len(overlay.rendered_boxes) == 3
        b1, b2, b3 = overlay.rendered_boxes
        assert abs(b1[1] - b2[1]) <= 2
        assert b3[1] >= max(b1[3], b2[3])
    finally:
        overlay.close()


def test_history_dedup_allows_alternating_speakers_short_lines_and_text_hook_repeats(panel):
    from core.live import live_text_hook
    from core.live.live_translation import LiveUpdate, TranslatedLine

    dashboard, session, overlay = panel
    dashboard._start_live()
    region = dashboard._live_region
    try:
        # 1. Alternating speakers A -> A (consecutive) -> B -> A:
        # Consecutive duplicate stays suppressed, but A returning after B is logged again.
        spk_a = TranslatedLine((10, 10, 160, 36), "シェリルトーマス", "Cheryl Thomas", role="speaker")
        spk_b = TranslatedLine((10, 10, 160, 36), "カレンチャン", "Curren Chan", role="speaker")
        for line in (spk_a, spk_a, spk_b, spk_a):
            session.poll.return_value = LiveUpdate(region, (line,))
            dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Cheryl Thomas") == 2
        assert history.count("Curren Chan") == 1

        # 2. Short repeated dialogue ("はい。", "うん") suppresses consecutive duplicates
        # but logs again on non-adjacent turns.
        short_yes = TranslatedLine((10, 50, 200, 80), "はい。", "Vâng ngắn.")
        short_yes_jitter = TranslatedLine((10, 50, 200, 80), "はい...", "Vâng ngắn.")
        short_un = TranslatedLine((10, 50, 200, 80), "うん", "Ừm ngắn.")
        for line in (short_yes, short_yes_jitter, short_un, short_yes, short_un):
            session.poll.return_value = LiveUpdate(region, (line,))
            dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Vâng ngắn.") == 2
        assert history.count("Ừm ngắn.") == 2

        # 2b. Punctuation-only beats ("………………", "......") with >= 6 raw chars still have empty
        # canonical_live_key, so consecutive frames stay deduplicated while non-adjacent turns log again.
        beat = TranslatedLine((10, 50, 200, 80), "………………", "…… im lặng")
        beat_dots = TranslatedLine((10, 50, 200, 80), "......", "...... lặng thinh")
        beat_sep = TranslatedLine((10, 50, 200, 80), "どうしたの？", "Có chuyện gì vậy?")
        for line in (beat, beat, beat_dots, beat_sep, beat, beat_dots):
            session.poll.return_value = LiveUpdate(region, (line,))
            dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("…… im lặng") == 2
        assert history.count("...... lặng thinh") == 2
        assert history.count("Có chuyện gì vậy?") == 1

        # 3. Long dialogue (>= 6 canonical chars) with OCR punctuation jitter within 32 turns
        # is still deduplicated across interspersed lines.
        long_1 = TranslatedLine((10, 50, 300, 84), "これは長いテストのセリフです。", "Câu thoại dài kiểm tra.")
        mid_line = TranslatedLine((10, 50, 300, 84), "別のセリフを挟みますね。", "Câu thoại xen giữa.")
        long_2 = TranslatedLine((10, 50, 300, 84), "これは長いテストのセリフです……。", "Câu thoại dài kiểm tra.")
        for line in (long_1, mid_line, long_2):
            session.poll.return_value = LiveUpdate(region, (line,))
            dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Câu thoại dài kiểm tra.") == 1
        assert history.count("Câu thoại xen giữa.") == 1

        # _reset_live_history_dedup() clears _last_canon_pairs as well.
        assert dashboard._last_canon_pairs
        dashboard._reset_live_history_dedup()
        assert not dashboard._last_canon_pairs
    finally:
        dashboard._stop_live()

    # 4. Text Hook logs repeated lines (short & long), while window-resize re-render does NOT double-log.
    hook = Mock(selected_stream="dialogue", source_revision=1, token_count=10)
    hook.streams.return_value = ()
    hook_target = Mock()
    hook_target.bounds.return_value = (50, 60, 800, 600)
    hook_target.is_foreground.return_value = True
    dashboard._hook_session = hook
    dashboard._hook_target = hook_target
    dashboard._hook_region = (50, 60, 800, 600)
    dashboard._hook_revision = 1
    dashboard._hook_pair = None
    dashboard._live_overlay = overlay
    try:
        sub_short = live_text_hook.HookSubtitle("はい。", "Hook vâng.")
        hook.poll.return_value = sub_short
        dashboard._poll_live()
        dashboard._poll_live()
        assert dashboard.history_box.get("1.0", "end").count("Hook vâng.") == 2

        sub_long = live_text_hook.HookSubtitle("これは長いフックのセリフです。", "Hook thoại dài.")
        hook.poll.return_value = sub_long
        dashboard._poll_live()
        dashboard._poll_live()
        assert dashboard.history_box.get("1.0", "end").count("Hook thoại dài.") == 2

        # Window resize triggers overlay re-render of _hook_pair with subtitle=None -> no extra history log.
        hook.poll.return_value = None
        hook_target.bounds.return_value = (50, 60, 900, 650)
        overlay.render.reset_mock()
        dashboard._poll_live()
        overlay.render.assert_called_once()
        assert dashboard.history_box.get("1.0", "end").count("Hook thoại dài.") == 2
    finally:
        dashboard._hook_session = None
        dashboard._hook_target = None
        dashboard._hook_region = None
        dashboard._hook_pair = None
        dashboard._reset_live_history_dedup()


def test_overlay_stacked_cover_boxes_near_bottom_do_not_overlap(panel):
    from frontend.live.live_overlay import LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 800, 140)
    lines = (
        SimpleNamespace(box=(20, 10, 780, 60), translation="Dòng đầu tiên ở phía trên cùng."),
        SimpleNamespace(box=(20, 50, 780, 100), translation="Dòng thứ hai ngay bên dưới."),
        SimpleNamespace(box=(20, 88, 780, 138), translation="Dòng thứ ba sát mép dưới cùng."),
    )
    try:
        overlay.prepare(region)
        overlay.render(region, lines)
        assert len(overlay.rendered_boxes) == 3
        b1, b2, b3 = overlay.rendered_boxes
        assert b2[1] >= b1[3]
        assert b3[1] >= b2[3]
        assert b3[3] <= 140

        # Case A (exact_min_top < local_min_top): side-by-side boxes where est_right overlaps Box 1,
        # but actual tile_right does not -> Box 2 must still cover its full source height y=20..140.
        region_a = (0, 0, 800, 300)
        overlay.prepare(region_a)
        overlay.render(region_a, (
            SimpleNamespace(box=(220, 10, 420, 120), translation="Hộp bên phải"),
            SimpleNamespace(box=(10, 20, 210, 140), translation="Hi"),
        ))
        assert len(overlay.rendered_boxes) == 2
        box_right, box_left = overlay.rendered_boxes
        assert box_left[1] <= 20
        assert box_left[3] >= 140

        # Case B (exact_min_top > local_min_top): Box 2 shifts left into Box 1's X-range so it stacks
        # below Box 1, and its height must shrink to uncovered_h so it does not extend past bottom=140.
        region_b = (0, 0, 400, 220)
        overlay.prepare(region_b)
        overlay.render(region_b, (
            SimpleNamespace(box=(0, 10, 330, 90), translation="Dòng trên bên trái"),
            SimpleNamespace(box=(340, 40, 390, 140), translation="Chào!"),
        ))
        assert len(overlay.rendered_boxes) == 2
        box_top, box_shifted = overlay.rendered_boxes
        assert box_shifted[1] >= box_top[3]
        assert box_shifted[3] <= 140
    finally:
        overlay.close()


def test_overlay_strips_invisible_render_chars_and_includes_msyh_fallback(panel):
    import numpy as np

    from frontend.live import live_overlay
    from frontend.live.live_overlay import (
        LiveOverlay,
        _FALLBACK_FONT_CANDIDATES,
        _FONTS_DIR,
        _get_font,
        _split_font_runs,
    )

    # msyh.ttc is listed right after msgothic.ttc and before malgun.ttf.
    msgothic = _FONTS_DIR / "msgothic.ttc"
    msyh = _FONTS_DIR / "msyh.ttc"
    malgun = _FONTS_DIR / "malgun.ttf"
    assert msyh in _FALLBACK_FONT_CANDIDATES
    assert (
        _FALLBACK_FONT_CANDIDATES.index(msgothic)
        < _FALLBACK_FONT_CANDIDATES.index(msyh)
        < _FALLBACK_FONT_CANDIDATES.index(malgun)
    )
    assert hasattr(live_overlay, "_INVISIBLE_RENDER_CHARS")

    # Direct callers of _split_font_runs get invisible variation selectors & BOM stripped.
    primary_font = _get_font(16)
    bom_runs = _split_font_runs("\ufeffXin\ufe0f chào\ufe0e", 16)
    assert bom_runs == [("Xin chào", primary_font)]

    sym_runs = _split_font_runs("♥\ufe0f★\ufe0e\ufeff", 16)
    joined = "".join(seg for seg, _font in sym_runs)
    assert joined == "♥★"
    assert all(ch not in joined for ch in ("\ufe0e", "\ufe0f", "\ufeff"))

    if msyh.is_file():
        sc_runs = _split_font_runs("这简", 16)
        assert all(live_overlay.Path(font.path).name.lower() == "msyh.ttc" for _seg, font in sc_runs)

    # Direct callers of _wrap_text and _draw_multiline also strip invisible render chars.
    from PIL import Image, ImageDraw
    probe_img_dirty = Image.new("RGBA", (240, 60), (0, 0, 0, 0))
    probe_draw_dirty = ImageDraw.Draw(probe_img_dirty)
    probe_img_clean = Image.new("RGBA", (240, 60), (0, 0, 0, 0))
    probe_draw_clean = ImageDraw.Draw(probe_img_clean)
    assert live_overlay._wrap_text(probe_draw_dirty, "\ufeffXin\ufe0f chào\ufe0e", primary_font, 200, 0, size=16) == "Xin chào"
    dirty_layout = live_overlay._measure_multiline(probe_draw_dirty, "\ufeffXin\ufe0f chào\ufe0e", 16, 2, 0)
    clean_layout = live_overlay._measure_multiline(probe_draw_clean, "Xin chào", 16, 2, 0)
    live_overlay._draw_multiline(
        probe_draw_dirty, "\ufeffXin\ufe0f chào\ufe0e", dirty_layout, 4, 4,
        text_rgba=(248, 250, 252, 255), spacing=2, stroke_width=0, stroke_fill=None,
    )
    live_overlay._draw_multiline(
        probe_draw_clean, "Xin chào", clean_layout, 4, 4,
        text_rgba=(248, 250, 252, 255), spacing=2, stroke_width=0, stroke_fill=None,
    )
    assert np.array_equal(np.asarray(probe_img_dirty), np.asarray(probe_img_clean))

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 360, 120)
    try:
        overlay.prepare(region)
        overlay.render(region, (SimpleNamespace(box=(20, 20, 320, 70), translation="♥\ufe0f \ufeffXin chào\ufe0e"),))
        dirty_frame = np.asarray(overlay.last_frame).copy()
        dirty_boxes = overlay.rendered_boxes

        overlay.render(region, (SimpleNamespace(box=(20, 20, 320, 70), translation="♥ Xin chào"),))
        clean_frame = np.asarray(overlay.last_frame).copy()
        clean_boxes = overlay.rendered_boxes

        assert dirty_boxes == clean_boxes
        assert np.array_equal(dirty_frame, clean_frame)

        # Pure invisible chars render as empty rather than a blank box / tofu.
        overlay.render(region, (SimpleNamespace(box=(20, 20, 320, 70), translation="\ufeff\ufe0f\ufe0e"),))
        assert overlay.last_frame is None
        assert overlay.rendered_boxes == ()
    finally:
        overlay.close()


def test_overlay_font_fit_uses_binary_search_matching_linear_scan(panel, monkeypatch):
    from PIL import Image, ImageDraw

    from frontend.live import live_overlay
    from frontend.live.live_overlay import (
        LiveOverlay,
        _MIN_FONT_SIZE,
        _PAD_X,
        _PAD_Y,
        _STROKE_WIDTH,
        _get_font,
        _wrap_text,
    )

    real_measure = live_overlay._measure_multiline
    recorded_sizes: list[int] = []

    def spy_measure(draw, wrapped, size, spacing, stroke_width):
        recorded_sizes.append(size)
        return real_measure(draw, wrapped, size, spacing, stroke_width)

    def linear_expected_size(text: str, box, canvas_size, font_scale: int) -> int:
        left, top, right, bottom = box
        canvas_w, canvas_h = canvas_size
        base_size = max(11, min(22, round((bottom - top) * 0.72)))
        font_size = max(_MIN_FONT_SIZE, min(48, round(base_size * font_scale / 100)))
        target_w = max(1, min(canvas_w - 2 * _PAD_X, max(60, round(right - left))))
        max_region_h = max(1, canvas_h - _PAD_Y - _PAD_Y)
        img = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        chosen = _MIN_FONT_SIZE
        for candidate in range(font_size, _MIN_FONT_SIZE - 1, -1):
            wrapped = _wrap_text(draw, text, _get_font(candidate), target_w, _STROKE_WIDTH, size=candidate)
            measured = real_measure(draw, wrapped, candidate, 2, _STROKE_WIDTH)
            chosen = candidate
            if measured.text_h <= max_region_h:
                break
        return chosen

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    monkeypatch.setattr(live_overlay, "_measure_multiline", spy_measure)
    try:
        # Use font_scale=220 so starting font_size hits the ceiling (48) on tall boxes.
        overlay._font_scale = 220

        # 1. Fast path: short text fits at initial font_size=48 in 1 measurement.
        region_tall = (0, 0, 400, 120)
        overlay.prepare(region_tall)
        recorded_sizes.clear()
        overlay.render(region_tall, (SimpleNamespace(box=(10, 10, 380, 50), translation="Hi"),))
        assert recorded_sizes == [48]

        # 2. Mid-range shrink: long text in a 220x60 box shrinks from 48 to the exact linear-scan size in <= 7 tries.
        region_mid = (0, 0, 220, 60)
        long_text = "Đây là một câu thoại dài cần thu nhỏ cỡ chữ vừa khung."
        box_mid = (10, 0, 210, 40)
        expected_mid = linear_expected_size(long_text, box_mid, (220, 60), 220)
        assert _MIN_FONT_SIZE < expected_mid < 48
        overlay.prepare(region_mid)
        recorded_sizes.clear()
        overlay.render(region_mid, (SimpleNamespace(box=box_mid, translation=long_text),))
        assert len(recorded_sizes) <= 7
        assert expected_mid in recorded_sizes

        # Verify rendered box height matches exact linear-scan size.
        img = Image.new("RGBA", (220, 60), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        w_exp = _wrap_text(d, long_text, _get_font(expected_mid), 200, _STROKE_WIDTH, size=expected_mid)
        m_exp = real_measure(d, w_exp, expected_mid, 2, _STROKE_WIDTH)
        rendered_h = overlay.rendered_boxes[0][3] - overlay.rendered_boxes[0][1]
        assert rendered_h == max(40, m_exp.text_h + 2 * _PAD_Y)

        # 3. Extreme overflow (even _MIN_FONT_SIZE overflows): finishes in <= 7 tries instead of 41, falls back to 8.
        region_tiny = (0, 0, 100, 20)
        huge_text = " ".join(["Siêu dài"] * 20)
        box_tiny = (5, 0, 95, 40)
        overlay.prepare(region_tiny)
        recorded_sizes.clear()
        overlay.render(region_tiny, (SimpleNamespace(box=box_tiny, translation=huge_text),))
        assert len(recorded_sizes) <= 7
        assert _MIN_FONT_SIZE in recorded_sizes
    finally:
        overlay.close()


def test_region_picker_preview_draws_localized_speaker_label(panel, monkeypatch):
    from core.live.live_translation import WindowCrop
    from frontend.live.live_overlay import RegionPicker

    def bboxes_overlap(a, b):
        return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]

    dashboard, _, _ = panel
    crop_without_speaker = WindowCrop(0.1, 0.1, 0.9, 0.9)
    speaker_layouts = (
        ("top-left-flush", WindowCrop(0.0, 0.0, 0.35, 0.25)),
        ("top-left-offset", WindowCrop(0.05, 0.05, 0.35, 0.25)),
        ("top-full-width", WindowCrop(0.0, 0.0, 1.0, 0.25)),
        ("thin-strip", WindowCrop(0.0, 0.0, 0.35, 0.08)),
        ("bottom-right", WindowCrop(0.55, 0.55, 0.95, 0.85)),
    )

    for label in (None, "Ô tên"):
        expected_label = "Speaker" if label is None else label
        first_crop = WindowCrop(0.1, 0.1, 0.9, 0.9, speaker_box=speaker_layouts[0][1])
        kwargs = {"region": (40, 40, 400, 300), "preview": ((1, first_crop),)}
        if label is not None:
            kwargs["speaker_label"] = label
        picker = RegionPicker(dashboard, Mock(), "Preview", "Close", **kwargs)
        try:
            for layout_name, speaker_box in speaker_layouts:
                crop_with_speaker = WindowCrop(0.1, 0.1, 0.9, 0.9, speaker_box=speaker_box)
                picker._draw_preview(SimpleNamespace(width=400, height=300), ((1, crop_with_speaker),))
                text_items = {
                    picker.canvas.itemcget(item, "text"): item
                    for item in picker.canvas.find_withtag("crop-preview")
                    if picker.canvas.type(item) == "text"
                }
                assert "Crop 1" in text_items and expected_label in text_items, layout_name
                crop_item = text_items["Crop 1"]
                speaker_item = text_items[expected_label]
                assert picker.canvas.itemcget(speaker_item, "fill") == "#f9e2af"
                crop_bbox = picker.canvas.bbox(crop_item)
                speaker_bbox = picker.canvas.bbox(speaker_item)
                assert crop_bbox and speaker_bbox
                assert not bboxes_overlap(crop_bbox, speaker_bbox), (
                    f"{layout_name}: crop {crop_bbox} overlapped speaker {speaker_bbox}"
                )
                if layout_name == "bottom-right":
                    left, top, right, bottom = crop_with_speaker.box(400, 300)
                    name_left, name_top, _, _ = speaker_box.box(right - left, bottom - top)
                    assert picker.canvas.itemcget(speaker_item, "anchor") == "nw"
                    assert picker.canvas.coords(speaker_item) == [left + name_left + 6, top + name_top + 4]

            # Crop without speaker_box draws only the crop label.
            picker._draw_preview(SimpleNamespace(width=400, height=300), ((1, crop_without_speaker),))
            only_crop_texts = [
                picker.canvas.itemcget(item, "text")
                for item in picker.canvas.find_withtag("crop-preview")
                if picker.canvas.type(item) == "text"
            ]
            assert only_crop_texts == ["Crop 1"]
        finally:
            if picker.window.winfo_exists():
                picker.close()

    # Verify ControlPanel passes localized speaker_label when opening preview.
    mock_picker = Mock()
    monkeypatch.setattr("frontend.ui.RegionPicker", mock_picker)
    dashboard._set_area((10, 20, 200, 120))
    try:
        dashboard._change_language("VI")
        dashboard.start_area_selection(preview=True)
        assert mock_picker.call_args.kwargs["speaker_label"] == "Ô tên"
        mock_picker.call_args.args[1](None)

        dashboard._change_language("EN")
        dashboard.start_area_selection(preview=True)
        assert mock_picker.call_args.kwargs["speaker_label"] == "Speaker"
        mock_picker.call_args.args[1](None)
    finally:
        dashboard._picker = None
        dashboard._change_language("VI")


@pytest.mark.parametrize("hotkey_error", [
    ValueError("Key ` is not mapped to any known key."),
    OSError("Global hook registration failed"),
    KeyError("`"),
])
def test_control_panel_tolerates_unmapped_translation_hotkey_and_quits_cleanly(monkeypatch, caplog, hotkey_error):
    import logging
    from core.settings.ocr_settings import OCRSettings
    from frontend import ui

    class StubPanel(ControlPanel):
        def title(self, *_a, **_kw): pass
        def geometry(self, *_a, **_kw): pass
        def resizable(self, *_a, **_kw): pass
        def attributes(self, *_a, **_kw): pass
        def configure(self, *_a, **_kw): pass
        def iconbitmap(self, *_a, **_kw): pass
        def bind(self, *_a, **_kw): pass
        def protocol(self, *_a, **_kw): pass
        def after(self, *_a, **_kw): return "poll-job"
        def after_idle(self, *_a, **_kw): return "idle-job"
        def after_cancel(self, *_a, **_kw): pass
        def destroy(self): self._destroyed = True
        def _build_ui(self): pass
        def _show_update_notice(self): pass
        def _sync_capture_widgets(self): pass
        def _update_area_label(self): pass
        def _restore_game_layout(self, *_a, **_kw): return False

    monkeypatch.setattr(ui.ctk.CTk, "__init__", lambda self: None)
    monkeypatch.setattr(ui, "configure_runtime", lambda: None)
    monkeypatch.setattr(ui, "set_process_app_id", lambda: None)
    monkeypatch.setattr(ui, "set_taskbar_window", lambda _w: None)
    monkeypatch.setattr(ui, "available_model_settings", lambda _root: OCRSettings())
    monkeypatch.setattr(keyboard, "add_hotkey", Mock(side_effect=hotkey_error))
    remove_hotkey = Mock()
    monkeypatch.setattr(keyboard, "remove_hotkey", remove_hotkey)

    with caplog.at_level(logging.WARNING, logger="frontend.ui"):
        stub = StubPanel(live_session_factory=Mock, live_overlay_factory=lambda _p: Mock())

    assert stub._translation_hotkey is None
    assert any("hotkey" in record.getMessage().lower() for record in caplog.records)
    stub.quit_all()
    assert stub._destroyed is True
    remove_hotkey.assert_not_called()


def test_trigger_scan_returns_early_when_settings_rules_or_guide_window_is_open(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend import ui
    from frontend.settings import ocr_settings_window

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    monkeypatch.setattr(dashboard, "_ocr_settings", OCRSettings(flow="direct"))
    start_live = Mock()
    monkeypatch.setattr(dashboard, "_start_live", start_live)

    try:
        # 1. Native OCRSettingsWindow open blocks trigger_scan (even without -disabled).
        dashboard.btn_settings.invoke()
        settings = dashboard._settings_window
        assert settings is not None and settings.winfo_exists()
        assert not dashboard.attributes("-disabled")
        dashboard.trigger_scan()
        start_live.assert_not_called()

        # 2. Rules sub-window on _settings_window also blocks trigger_scan.
        settings.advanced_button.invoke()
        settings.manage_rules_button.invoke()
        rules_win = settings._rules_window
        assert rules_win is not None and rules_win.winfo_exists()
        dashboard.trigger_scan()
        start_live.assert_not_called()
        rules_win.destroy()
        settings.destroy()

        # 3. WebSettingsWindow-like settings window blocks trigger_scan via winfo_exists() even if not disabled.
        web_stub = SimpleNamespace(winfo_exists=lambda: True)
        dashboard._settings_window = web_stub
        dashboard.trigger_scan()
        start_live.assert_not_called()
        dashboard._settings_window = None

        # 4. Standalone _rules_window attached to a closed settings stub still blocks trigger_scan.
        rules_stub = SimpleNamespace(winfo_exists=lambda: True)
        dashboard._settings_window = SimpleNamespace(winfo_exists=lambda: False, _rules_window=rules_stub)
        dashboard.trigger_scan()
        start_live.assert_not_called()
        dashboard._settings_window = None

        # 5. GuideWindow open blocks trigger_scan.
        dashboard.btn_guide.invoke()
        guide = dashboard._guide_window
        assert guide is not None and guide.winfo_exists()
        dashboard.trigger_scan()
        start_live.assert_not_called()
        guide.destroy()

        # 6. Once all modal/auxiliary windows are closed, trigger_scan proceeds.
        dashboard.trigger_scan()
        start_live.assert_called_once()
    finally:
        for attr in ("_settings_window", "_guide_window"):
            win = getattr(dashboard, attr, None)
            if win is not None and hasattr(win, "destroy") and win.winfo_exists():
                win.destroy()
            setattr(dashboard, attr, None)


def test_exclude_control_excludes_new_ctk_toplevel_and_skips_intentionally_hidden_windows(panel):
    import ctypes
    import customtkinter as ctk
    import win32con
    import win32gui

    from frontend.ui import FloatingWidget

    dashboard, _, _ = panel
    get_affinity = ctypes.WinDLL("user32", use_last_error=True).GetWindowDisplayAffinity
    get_affinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]

    def window_affinity(win):
        hwnd = win32gui.GetAncestor(win.winfo_id(), win32con.GA_ROOT)
        affinity = ctypes.c_uint()
        assert get_affinity(hwnd, ctypes.byref(affinity))
        return affinity.value

    created = []
    try:
        # 1. Newly created CTkToplevel (FloatingWidget) starts in CTk's transient ~5ms withdrawn state,
        #    but MUST still be excluded immediately and keep WDA_EXCLUDEFROMCAPTURE after deiconify.
        floating = FloatingWidget(dashboard)
        created.append(floating)
        assert floating.state() == "withdrawn"
        dashboard._exclude_control(floating)
        assert floating in dashboard._excluded_controls
        assert window_affinity(floating) == 0x11

        deadline = monotonic() + 0.5
        while floating.state() != "normal" and monotonic() < deadline:
            dashboard.update()
            sleep(0.005)
        assert floating.state() == "normal"
        assert window_affinity(floating) == 0x11

        # 2. Explicitly withdrawn CTkToplevel (both within 5ms and after settling) MUST be skipped.
        hidden_immediate = ctk.CTkToplevel(dashboard)
        created.append(hidden_immediate)
        hidden_immediate.withdraw()
        dashboard._exclude_control(hidden_immediate)
        assert hidden_immediate not in dashboard._excluded_controls
        assert window_affinity(hidden_immediate) == 0

        dashboard._restore_capture_controls()
        assert window_affinity(floating) == 0

        floating.withdraw()
        dashboard.update()
        assert floating.state() == "withdrawn"
        dashboard._exclude_control(floating)
        assert floating not in dashboard._excluded_controls
        assert window_affinity(floating) == 0

        # 3. Withdrawn or iconified main ControlPanel (self) MUST still be skipped.
        dashboard.iconify()
        dashboard.update()
        assert dashboard.state() == "iconic"
        dashboard._exclude_control(dashboard)
        assert dashboard not in dashboard._excluded_controls
    finally:
        dashboard._restore_capture_controls()
        for win in created:
            if win.winfo_exists():
                win.destroy()
        dashboard.restore_dashboard()
        dashboard.update()


def test_creating_and_editing_crop_only_qwen_rule_refreshes_dashboard_and_active_session(panel, tmp_path, monkeypatch):
    import customtkinter as ctk
    from dataclasses import replace

    from core.settings.ocr_settings import PRESETS
    from core.settings.qwen_rules import save_rule_slot
    from frontend import ui

    dashboard, session, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ui, "model_items", lambda *_: [])
    monkeypatch.setattr("frontend.settings.ocr_settings_window.model_items", lambda *_: [])
    base_settings = replace(PRESETS["High"], crop_count=2, qwen_rule=None)
    dashboard._apply_ocr_settings(base_settings)
    dashboard._desktop_area = (10, 10, 200, 60)
    dashboard._extra_crops["desktop"] = {1: ui.WindowCrop(0.1, 0.5, 0.9, 0.9)}
    dashboard._update_area_label()

    def crop_menu_values():
        menus = [
            child
            for row in dashboard.crop_panel.winfo_children()
            for child in row.winfo_children()
            if isinstance(child, ctk.CTkOptionMenu)
        ]
        assert len(menus) == 2
        return menus[0].cget("values")

    try:
        dashboard._open_native_ocr_settings()
        slot = save_rule_slot(tmp_path, name="Speaker Slot", text="Role: Speaker\nKeep honorifics")
        dashboard._settings_window._rule_updated(slot)
        assert "Speaker Slot" in crop_menu_values()

        # Assign slot to Crop 1 while global qwen_rule stays None, start live capture, then edit slot text/name.
        assigned = replace(base_settings, crop_rule_slots=(slot.id, "", ""))
        dashboard._apply_ocr_settings(assigned)
        dashboard._start_live()
        assert dashboard._live_session_crops[0][1:] == ("speaker", "Keep honorifics")
        session.configure_live.reset_mock()

        edited = save_rule_slot(
            tmp_path, name="Speaker Slot v2", text="Role: Speaker\nUpdated speaker rules", slot_id=slot.id,
        )
        dashboard._settings_window._rule_updated(edited)
        assert "Speaker Slot v2" in crop_menu_values()
        assert dashboard._live_session_crops[0][1:] == ("speaker", "Updated speaker rules")
        assert session.configure_live.call_count == 1
    finally:
        dashboard._stop_live()
        if dashboard._settings_window is not None and dashboard._settings_window.winfo_exists():
            dashboard._settings_window.destroy()
            dashboard._settings_window = None


def test_trigger_scan_ignores_hotkey_while_model_setup_is_open(panel, monkeypatch):
    dashboard, _, _ = panel
    cancel_live = Mock()
    start_live = Mock()
    monkeypatch.setattr(dashboard, "_cancel_live", cancel_live)
    monkeypatch.setattr(dashboard, "_start_live", start_live)
    monkeypatch.setattr(dashboard, "_setup_open", True)

    dashboard.trigger_scan()
    start_live.assert_not_called()
    cancel_live.assert_not_called()

    monkeypatch.setattr(dashboard, "_live_region", (0, 0, 100, 100))
    dashboard.trigger_scan()
    cancel_live.assert_not_called()


def test_desktop_live_excludes_native_settings_rules_and_guide_windows_and_handles_exclusion_failure(
    panel, tmp_path, monkeypatch,
):
    from core.settings.ocr_settings import PRESETS
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ui, "model_items", lambda *_: [])
    monkeypatch.setattr("frontend.settings.ocr_settings_window.model_items", lambda *_: [])
    dashboard._apply_ocr_settings(PRESETS["High"])
    dashboard._start_live()
    assert dashboard._live_region is not None

    try:
        dashboard._open_native_ocr_settings()
        assert dashboard._settings_window in dashboard._excluded_controls

        dashboard._settings_window._manage_rules()
        rules_win = dashboard._settings_window._rules_window
        assert rules_win in dashboard._excluded_controls
        rules_win.destroy()
        dashboard._settings_window.destroy()
        dashboard._settings_window = None

        dashboard._open_guide()
        assert dashboard._guide_window in dashboard._excluded_controls
        dashboard._guide_window.destroy()
        dashboard._guide_window = None

        def fail_exclude(_win):
            raise RuntimeError("Display affinity rejected")

        monkeypatch.setattr(dashboard, "_exclude_control", fail_exclude)
        created = dashboard._open_game_dictionary()
        assert created is None or not created.winfo_exists()
        assert dashboard._live_region is None
    finally:
        dashboard._stop_live()
        for attr in ("_settings_window", "_guide_window", "_dictionary_window"):
            win = getattr(dashboard, attr, None)
            if win is not None and hasattr(win, "destroy") and win.winfo_exists():
                win.destroy()
            setattr(dashboard, attr, None)


def test_overlay_strips_cjk_ivs_and_zero_width_format_chars_without_tofu_or_empty_boxes(gui):
    from core.live.live_translation import TranslatedLine
    from frontend.live import live_overlay
    from frontend.live.live_overlay import LiveOverlay, _split_font_runs

    runs_with_ivs = _split_font_runs("禰\U000e0100豆子", 20)
    runs_clean = _split_font_runs("禰豆子", 20)
    assert len(runs_with_ivs) == len(runs_clean) == 1
    assert runs_with_ivs[0][0] == "禰豆子"
    assert live_overlay._strip_invisible_render_chars("A\u200b\u2060\ufe00\U000e01efB") == "AB"

    dashboard, *_ = gui
    overlay = LiveOverlay(dashboard)
    try:
        overlay.prepare((0, 0, 200, 80))
        overlay.render((0, 0, 200, 80), (TranslatedLine((10, 10, 120, 40), "src", "\u200b\u2060\ufe0f"),))
        assert overlay.rendered_boxes == ()
        assert overlay.last_frame is None
    finally:
        overlay.close()


def test_speaker_box_selection_restores_capture_exclusion_for_settings_and_speaker_boxes_dialogs(
    panel, tmp_path, monkeypatch,
):
    from dataclasses import replace
    from core.settings.ocr_settings import PRESETS
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "_ROOT", tmp_path)
    monkeypatch.setattr(ui, "model_items", lambda *_: [])
    monkeypatch.setattr("frontend.settings.ocr_settings_window.model_items", lambda *_: [])

    picker_callbacks = []

    class FakePicker:
        def __init__(self, _parent, callback, *_args, **_kwargs):
            picker_callbacks.append(callback)

    monkeypatch.setattr(ui, "RegionPicker", FakePicker)
    dashboard._apply_ocr_settings(replace(PRESETS["High"], game_dictionary_enabled=True))
    dashboard._desktop_area = (10, 10, 300, 120)
    dashboard._start_live()

    try:
        dashboard._open_native_ocr_settings()
        boxes_win = dashboard._open_speaker_boxes(settings_parent=dashboard._settings_window)
        assert dashboard._settings_window in dashboard._excluded_controls
        assert boxes_win in dashboard._excluded_controls

        dashboard.start_area_selection(0, speaker=True, on_picker_state=boxes_win._on_picker_state)
        assert len(picker_callbacks) == 1
        picker_callbacks[0]((20, 20, 80, 25))

        assert dashboard._live_region is not None
        assert dashboard._settings_window in dashboard._excluded_controls
        assert boxes_win in dashboard._excluded_controls
    finally:
        dashboard._stop_live()
        for attr in ("_speaker_boxes_window", "_settings_window"):
            win = getattr(dashboard, attr, None)
            if win is not None and hasattr(win, "destroy") and win.winfo_exists():
                win.destroy()
            setattr(dashboard, attr, None)


def test_apply_ocr_settings_hot_updates_qwen_temperature_without_closing_sessions(panel, monkeypatch):
    from dataclasses import replace
    from core.settings.ocr_settings import PRESETS
    from frontend import ui

    dashboard, _, _ = panel
    monkeypatch.setattr(ui, "model_items", lambda *_: [])

    dashboard._apply_ocr_settings(PRESETS["High"])
    live_session = Mock()
    live_session.model_startup_pending = False
    dashboard._live_session = live_session
    dashboard._live_region = (0, 0, 200, 80)

    try:
        dashboard._apply_ocr_settings(replace(PRESETS["High"], qwen_temperature=0.6))
        live_session.configure_temperature.assert_called_once_with(0.6)
        live_session.close.assert_not_called()
        assert dashboard._live_session is live_session

        # Also verify Text Hook session hot-update and no duplicate requeue when history_turns also changes.
        dashboard._live_region = None
        dashboard._live_session = None
        hook = Mock()
        dashboard._hook_session = hook
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, qwen_temperature=0.9))
        hook.configure_temperature.assert_called_once_with(0.9, requeue=True)
        hook.close.assert_not_called()

        hook.configure_temperature.reset_mock()
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, qwen_temperature=1.1, history_turns=5))
        hook.configure_temperature.assert_called_once_with(1.1, requeue=False)
        hook.configure_context.assert_called_once()
    finally:
        dashboard._hook_session = None
        dashboard._live_session = None
        dashboard._live_region = None


def test_native_settings_window_qwen_temperature_slider_saves_for_high_and_hides_on_flash(
    panel, tmp_path, monkeypatch,
):
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from frontend.settings import ocr_settings_window
    from frontend.settings.ocr_settings_window import OCRSettingsWindow

    dashboard, _, _ = panel
    monkeypatch.setattr(ocr_settings_window, "model_items", lambda *_: [])
    saved = []

    win = OCRSettingsWindow(dashboard, tmp_path, PRESETS["Flash"], "VI", saved.append)
    try:
        win._toggle_advanced()
        dashboard.update()
        assert not win.context_frame.winfo_manager()

        win._choose_preset(2)  # High
        dashboard.update()
        assert bool(win.context_frame.winfo_manager())
        assert win.temperature_value.cget("text") == "0.0"
        assert "0.0" in win.temperature_hint.cget("text")

        win.temperature_slider.set(0.1 + 0.6)
        win._on_temperature_change(0.1 + 0.6)
        assert win.temperature_value.cget("text") == "0.7"
        assert win._selection().preset == "High"
        assert win._selection().qwen_temperature == 0.7

        win._save()
        assert len(saved) == 1
        assert saved[0].qwen_temperature == 0.7
        assert OCRSettings.load(tmp_path).qwen_temperature == 0.7
    finally:
        if win.winfo_exists():
            win.destroy()


def test_guide_content_includes_beginner_temperature_chapter_in_vi_and_en(panel):
    from pathlib import Path
    from frontend.guide.guide_content import GUIDE_TEXT

    dashboard, _, _ = panel
    vi_titles = [title for title, _ in GUIDE_TEXT["VI"]["chapters"]]
    en_titles = [title for title, _ in GUIDE_TEXT["EN"]["chapters"]]
    assert vi_titles.index("Độ sáng tạo (Temperature)") == vi_titles.index("Lượng tử Qwen") + 1
    assert en_titles.index("Temperature (Qwen)") == en_titles.index("Qwen quantization") + 1
    assert vi_titles.index("Kịch bản") == vi_titles.index("Từ điển game") + 1
    assert en_titles.index("Script") == en_titles.index("Game dictionary") + 1

    vi_blocks = dict(GUIDE_TEXT["VI"]["chapters"])["Độ sáng tạo (Temperature)"]
    en_blocks = dict(GUIDE_TEXT["EN"]["chapters"])["Temperature (Qwen)"]
    assert len(vi_blocks) == 5
    assert len(en_blocks) == 5
    vi_text = "\n".join(f"{h}: {p}" for h, p in vi_blocks)
    en_text = "\n".join(f"{h}: {p}" for h, p in en_blocks)
    for token in ("0.0", "0.2", "0.5", "0.6", "0.8", "1.5", "High", "Thinking", "Cài đặt → Nâng cao"):
        assert token in vi_text
    for token in ("0.0", "0.2", "0.5", "0.6", "0.8", "1.5", "High", "Thinking", "Settings → Advanced"):
        assert token in en_text

    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    assert "### Dùng kịch bản cho lời thoại có sẵn" in readme
    assert "Bật kịch bản" in readme
    assert "Độ sáng tạo (Temperature)" in readme

    try:
        dashboard._change_language("VI")
        dashboard.btn_guide.invoke()
        guide = dashboard._guide_window
        dashboard.update()
        idx_vi = vi_titles.index("Độ sáng tạo (Temperature)")
        assert "Độ sáng tạo (Temperature)" in guide.chapter_buttons[idx_vi].cget("text")
        guide.chapter_buttons[idx_vi].invoke()
        dashboard.update()
        assert guide.chapter_bodies[idx_vi].winfo_ismapped()
        guide.destroy()

        dashboard._change_language("EN")
        dashboard.btn_guide.invoke()
        guide = dashboard._guide_window
        dashboard.update()
        idx_en = en_titles.index("Temperature (Qwen)")
        assert "Temperature (Qwen)" in guide.chapter_buttons[idx_en].cget("text")
        guide.chapter_buttons[idx_en].invoke()
        dashboard.update()
        assert guide.chapter_bodies[idx_en].winfo_ismapped()
    finally:
        if dashboard._guide_window is not None and dashboard._guide_window.winfo_exists():
            dashboard._guide_window.destroy()
        dashboard._guide_window = None
        dashboard._change_language("VI")


def test_text_hook_speaker_picker_excludes_active_dialogue_stream_and_switches_modes(panel, monkeypatch):
    dashboard, _, overlay = panel
    nameplate = SimpleNamespace(id="unity:tmp|0x100", label="TMP_Text", preview="アトリ")
    dialogue = SimpleNamespace(id="unity:tmp|0x200", label="TMP_Text", preview="「おはよう！」")
    hud = SimpleNamespace(id="unity:ui|0x300", label="UI.Text", preview="DAY 12")

    hook = Mock(selected_stream=dialogue.id, selected_speaker_stream=None)
    hook.streams.return_value = (nameplate, dialogue, hud)

    def select_dialogue(stream_id):
        hook.selected_stream = stream_id
        if hook.selected_speaker_stream == stream_id:
            hook.selected_speaker_stream = None

    hook.select_stream.side_effect = select_dialogue
    hook.select_speaker_stream.side_effect = lambda stream_id: setattr(hook, "selected_speaker_stream", stream_id)

    dashboard.hook_switch.toggle()
    dashboard._live_overlay = overlay
    try:
        card_rows = dashboard.hook_stream_card.pack_slaves()
        assert len(card_rows) == 3
        assert dashboard.hook_stream_picker.master is card_rows[0]
        assert dashboard.hook_speaker_picker.master is card_rows[1]
        assert dashboard.btn_discover_hook.master is card_rows[1]
        assert card_rows[2] is dashboard.hook_stream_preview
        assert dashboard.hook_speaker_picker.cget("state") == "disabled"
        assert dashboard.btn_discover_hook.cget("state") == "disabled"
        assert dashboard.hook_speaker_picker.get() == "Tên: Tự động"
        assert dashboard.btn_discover_hook.cget("text") == "Tự dò bằng OCR"

        monkeypatch.setattr(dashboard, "_hook_session", hook)
        dashboard._sync_hook_stream_controls()
        assert dashboard.hook_speaker_picker.cget("state") == "normal"
        assert dashboard.btn_discover_hook.cget("state") == "normal"
        assert dashboard.hook_speaker_picker.cget("values") == [
            "Tên: Tự động",
            "Tên: Không dùng",
            "Tên: 1. TMP_Text",
            "Tên: 3. UI.Text",
        ]
        assert dashboard.hook_speaker_picker.get() == "Tên: Tự động"

        overlay.clear.reset_mock()
        dashboard._select_hook_speaker_stream("Tên: Không dùng")
        hook.select_speaker_stream.assert_called_once_with("")
        assert dashboard.hook_speaker_picker.get() == "Tên: Không dùng"
        overlay.clear.assert_called_once()
        assert dashboard._status[0] == "status_hook_waiting"

        dashboard._select_hook_speaker_stream("Tên: 1. TMP_Text")
        assert hook.select_speaker_stream.call_args.args == (nameplate.id,)
        assert dashboard.hook_speaker_picker.get() == "Tên: 1. TMP_Text"

        dashboard._change_language("EN")
        assert dashboard.btn_discover_hook.cget("text") == "Auto-find (OCR)"
        assert dashboard.hook_speaker_picker.cget("values") == [
            "Name: Auto",
            "Name: Off",
            "Name: 1. TMP_Text",
            "Name: 3. UI.Text",
        ]
        assert dashboard.hook_speaker_picker.get() == "Name: 1. TMP_Text"

        dashboard._change_language("VI")
        assert dashboard.btn_discover_hook.cget("text") == "Tự dò bằng OCR"
        assert dashboard.hook_speaker_picker.get() == "Tên: 1. TMP_Text"

        # Switching active dialogue stream onto stream #1 excludes #1 from speaker options and resets speaker to Auto.
        first_dialogue_label = dashboard.hook_stream_picker.cget("values")[0]
        dashboard._preview_hook_stream(first_dialogue_label)
        dashboard.btn_use_hook_stream.invoke()
        hook.select_stream.assert_called_once_with(nameplate.id)
        assert dashboard.hook_speaker_picker.cget("values") == [
            "Tên: Tự động",
            "Tên: Không dùng",
            "Tên: 2. TMP_Text",
            "Tên: 3. UI.Text",
        ]
        assert dashboard.hook_speaker_picker.get() == "Tên: Tự động"

        dashboard._select_hook_speaker_stream("Tên: 3. UI.Text")
        assert hook.select_speaker_stream.call_args.args == (hud.id,)
        dashboard._select_hook_speaker_stream("Tên: Tự động")
        assert hook.select_speaker_stream.call_args.args == (None,)
        assert dashboard.hook_speaker_picker.get() == "Tên: Tự động"

        dashboard._stop_live()
        hook.close.assert_called_once()
        assert dashboard.hook_speaker_picker.cget("state") == "disabled"
        assert dashboard.btn_discover_hook.cget("state") == "disabled"
    finally:
        dashboard._change_language("VI")
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()


def test_text_hook_ocr_discover_button_triggers_discovery_and_renders_hook_notices(panel, monkeypatch, tmp_path):
    from collections import deque
    from core.live import live_text_hook
    from core.settings.ocr_settings import OCRSettings
    from frontend import ui

    dashboard, _, _ = panel
    game = tmp_path / "custom_engine.exe"
    game.write_bytes(b"MZ")
    target = Mock(pid=4242)
    target.bounds.return_value = (40, 50, 800, 600)
    target.is_foreground.return_value = True

    notices = deque()
    hook = Mock(selected_stream=None, selected_speaker_stream=None, source_revision=0, token_count=0)
    hook.streams.return_value = ()
    hook.poll.return_value = None
    hook.poll_hook_notice.side_effect = lambda: notices.popleft() if notices else None
    make_session = Mock(return_value=hook)

    ready_models = {("det", "tiny")}
    monkeypatch.setattr(ui, "ocr_model_ready", lambda _root, role, size: (role, size) in ready_models)
    monkeypatch.setattr(live_text_hook, "find_game_window", Mock(return_value=target))
    monkeypatch.setattr(live_text_hook, "_window_executable", Mock(return_value=game))
    monkeypatch.setattr(live_text_hook, "LiveTextHookSession", make_session)
    monkeypatch.setattr(dashboard, "_hook_game_path", game)
    monkeypatch.setattr(dashboard, "_hook_game_window", target)
    monkeypatch.setattr(
        dashboard,
        "_ocr_settings",
        OCRSettings(flow="direct", qwen_vision=True, det="medium", rec="medium"),
    )

    dashboard.hook_switch.toggle()
    try:
        # 1. Qwen Vision setup with only Tiny Det installed (no Rec model) still starts Text Hook cleanly.
        dashboard.btn_scan.invoke()
        assert dashboard._hook_session is hook
        assert make_session.call_args.kwargs["ocr_probe_factory"] is None
        assert dashboard.btn_discover_hook.cget("state") == "normal"

        # Clicking Auto-find when probe factory is missing drains immediate non-fatal missing-Rec notice.
        missing_msg = "Cần cài thêm PP-OCRv6 Small Rec trong Quản lý mô hình để dùng Tự dò bằng OCR."

        def fail_missing_rec():
            notices.append(("discover_missing_ocr", missing_msg))
            return False

        hook.discover_hooks_via_ocr.side_effect = fail_missing_rec
        dashboard.btn_discover_hook.invoke()
        hook.discover_hooks_via_ocr.assert_called_once_with()
        assert dashboard.status_label.cget("text") == missing_msg
        assert "Lỗi" not in dashboard.status_label.cget("text")
        assert dashboard.status_label.cget("text_color") == "#f9e2af"
        assert dashboard._hook_session is hook

        # 2. Restart with Small Rec installed -> ocr_probe_factory is built with ready (det="tiny", rec="small").
        dashboard.btn_scan.invoke()
        assert dashboard._hook_session is None
        ready_models.add(("rec", "small"))
        make_session.reset_mock()
        hook.close.reset_mock()
        dashboard.btn_scan.invoke()
        probe_factory = make_session.call_args.kwargs["ocr_probe_factory"]
        assert callable(probe_factory)
        probe_settings = probe_factory.keywords["ocr_settings"]
        assert (probe_settings.det, probe_settings.rec, probe_settings.qwen_vision) == ("tiny", "small", False)
        assert probe_factory.keywords["request_timeout"] == 8

        # Clicking Auto-find when discovery starts sets status_hook_discovering.
        hook.discover_hooks_via_ocr.reset_mock()
        hook.discover_hooks_via_ocr.side_effect = None
        hook.discover_hooks_via_ocr.return_value = True
        dashboard.btn_discover_hook.invoke()
        hook.discover_hooks_via_ocr.assert_called_once_with()
        assert dashboard._status[0] == "status_hook_discovering"
        assert dashboard.status_label.cget("text") == "Đang chụp câu thoại mẫu để tự dò hàm Hook..."
        assert dashboard.status_label.cget("text_color") == "#f9e2af"

        # 3. _poll_text_hook renders non-fatal worker notices with right colors and never stops the session.
        for code, msg, expected_color in [
            ("discovering", "Đang quét RAM tìm hàm thoại bằng OCR...", "#f9e2af"),
            ("watchdog_no_stream", "Chưa thấy luồng chữ tự động — hãy bấm Tự dò bằng OCR.", "#f9e2af"),
            ("discover_empty", "Chưa bắt được hàm thoại trong cửa sổ 5 giây.", "#f9e2af"),
            ("discovered", "Đã khóa thành công hàm thoại mới trong RAM!", "#a6e3a1"),
        ]:
            notices.append((code, msg))
            dashboard._poll_live()
            assert dashboard.status_label.cget("text") == msg
            assert dashboard.status_label.cget("text_color") == expected_color
            assert dashboard._hook_session is hook
            # Subsequent empty poll tick keeps the notice visible instead of resetting to waiting.
            dashboard._poll_live()
            assert dashboard.status_label.cget("text") == msg
        hook.close.assert_not_called()

        # 4. Fixed-signature monkeypatched LiveTextHookSession without ocr_probe_factory still starts without TypeError.
        dashboard.btn_scan.invoke()
        called_fixed = []

        def legacy_factory(
            root, win, models_factory, *, detector_factory=None, detector_size="small",
            game_path=None, contextual=False, history_turns=2, rules="", game_script=None,
        ):
            called_fixed.append((root, win, game_path))
            return hook

        monkeypatch.setattr(live_text_hook, "LiveTextHookSession", legacy_factory)
        dashboard.btn_scan.invoke()
        assert len(called_fixed) == 1
        assert dashboard._hook_session is hook
    finally:
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()


def test_hook_ocr_probe_factory_enforces_minimum_small_rec_and_tiny_det(monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from frontend import ui
    from frontend.ui import ControlPanel

    ready_models: set[tuple[str, str]] = set()
    monkeypatch.setattr(ui, "ocr_model_ready", lambda _root, role, size: (role, size) in ready_models)

    # 1. Even when user settings select Tiny Rec, probe factory upgrades Rec to Small when Small is installed.
    ready_models.update({("det", "tiny"), ("det", "medium"), ("rec", "tiny"), ("rec", "small")})
    probe = ControlPanel._build_hook_ocr_probe_factory(
        OCRSettings(det="medium", rec="tiny", flow="direct", qwen_vision=True),
    )
    assert callable(probe)
    probe_settings = probe.keywords["ocr_settings"]
    assert (probe_settings.det, probe_settings.rec, probe_settings.qwen_vision) == ("tiny", "small", False)
    assert probe.keywords["request_timeout"] == 8

    # 2. If Small Rec is absent and Medium Rec is installed alongside Tiny Rec, Medium Rec beats Tiny Rec.
    ready_models.clear()
    ready_models.update({("det", "tiny"), ("rec", "tiny"), ("rec", "medium")})
    probe = ControlPanel._build_hook_ocr_probe_factory(OCRSettings(det="small", rec="tiny"))
    assert callable(probe)
    probe_settings = probe.keywords["ocr_settings"]
    assert (probe_settings.det, probe_settings.rec) == ("tiny", "medium")

    # 3. Explicit Medium Rec in user settings stays Medium when installed, while Det still prefers Tiny.
    ready_models.clear()
    ready_models.update({("det", "tiny"), ("det", "medium"), ("rec", "small"), ("rec", "medium")})
    probe = ControlPanel._build_hook_ocr_probe_factory(OCRSettings(det="medium", rec="medium"))
    assert callable(probe)
    probe_settings = probe.keywords["ocr_settings"]
    assert (probe_settings.det, probe_settings.rec) == ("tiny", "medium")

    # 4. Graceful fallback to Tiny Rec only when neither Small nor Medium Rec is installed on disk.
    ready_models.clear()
    ready_models.update({("det", "tiny"), ("rec", "tiny")})
    probe = ControlPanel._build_hook_ocr_probe_factory(OCRSettings(det="tiny", rec="tiny"))
    assert callable(probe)
    assert probe.keywords["ocr_settings"].rec == "tiny"

    # 5. Returns None when no Rec model is installed.
    ready_models.clear()
    ready_models.add(("det", "tiny"))
    assert ControlPanel._build_hook_ocr_probe_factory(OCRSettings(det="tiny", rec="small")) is None


def test_text_hook_secondary_stream_picker_visibility_hot_toggle_and_mutual_exclusion(
    panel, monkeypatch, tmp_path,
):
    from dataclasses import replace
    from core.live import live_text_hook
    from core.settings.ocr_settings import OCRSettings
    from frontend import ui

    dashboard, _, overlay = panel
    game = tmp_path / "umamusume.exe"
    game.write_bytes(b"MZ")
    target = Mock(pid=7777)
    target.bounds.return_value = (20, 30, 1024, 808)
    target.is_foreground.return_value = True

    s_main = SimpleNamespace(id="unity:tmp|0x101", label="TMP_Dialogue", preview="All of those options...")
    s_choice = SimpleNamespace(id="unity:tmp|0x202", label="TMP_Choice", preview="The Realm of Magic!")
    s_speaker = SimpleNamespace(id="unity:tmp|0x303", label="TMP_Speaker", preview="Silence Suzuka")
    s_hud = SimpleNamespace(id="unity:ui|0x404", label="UI_TurnCounter", preview="13 turn(s) left")

    hook = Mock(
        selected_stream=s_main.id,
        selected_secondary_stream=None,
        selected_speaker_stream=None,
        source_revision=1,
        token_count=0,
    )
    hook.streams.return_value = (s_main, s_choice, s_speaker, s_hud)
    hook.poll.return_value = None
    hook.poll_hook_notice.return_value = None

    def select_primary(stream_id):
        hook.selected_stream = stream_id
        if hook.selected_secondary_stream == stream_id:
            hook.selected_secondary_stream = None
        if hook.selected_speaker_stream == stream_id:
            hook.selected_speaker_stream = None

    def select_secondary(stream_id):
        hook.selected_secondary_stream = stream_id or None
        if hook.selected_secondary_stream and hook.selected_speaker_stream == hook.selected_secondary_stream:
            hook.selected_speaker_stream = None

    def select_speaker(stream_id):
        hook.selected_speaker_stream = stream_id

    def configure_dual(enabled):
        if not enabled:
            hook.selected_secondary_stream = None

    hook.select_stream.side_effect = select_primary
    hook.select_secondary_stream.side_effect = select_secondary
    hook.select_speaker_stream.side_effect = select_speaker
    hook.configure_dual_streams.side_effect = configure_dual
    make_session = Mock(return_value=hook)

    monkeypatch.setattr(ui, "ocr_model_ready", lambda _root, role, size: (role, size) == ("det", "tiny"))
    monkeypatch.setattr(live_text_hook, "find_game_window", Mock(return_value=target))
    monkeypatch.setattr(live_text_hook, "_window_executable", Mock(return_value=game))
    monkeypatch.setattr(live_text_hook, "LiveTextHookSession", make_session)
    monkeypatch.setattr(dashboard, "_hook_game_path", game)
    monkeypatch.setattr(dashboard, "_hook_game_window", target)
    dashboard._apply_ocr_settings(OCRSettings(flow="direct", text_hook_dual_streams=False))

    dashboard.hook_switch.toggle()
    try:
        # Hidden when text_hook_dual_streams is False.
        assert not dashboard._hook_secondary_row.winfo_manager()
        assert len(dashboard.hook_stream_card.pack_slaves()) == 3

        dashboard.btn_scan.invoke()
        assert dashboard._hook_session is hook
        assert make_session.call_args.kwargs["dual_streams"] is False
        assert not dashboard._hook_secondary_row.winfo_manager()

        # Hot-toggle text_hook_dual_streams -> True while Text Hook session is live.
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, text_hook_dual_streams=True))
        assert dashboard._hook_session is hook
        hook.close.assert_not_called()
        hook.configure_dual_streams.assert_called_once_with(True)

        card_rows = dashboard.hook_stream_card.pack_slaves()
        assert len(card_rows) == 4
        assert dashboard.hook_stream_picker.master is card_rows[0]
        assert dashboard.hook_secondary_stream_picker.master is card_rows[1]
        assert dashboard.hook_speaker_picker.master is card_rows[2]
        assert card_rows[3] is dashboard.hook_stream_preview
        assert dashboard.hook_secondary_stream_picker.cget("state") == "normal"
        assert dashboard.hook_secondary_stream_picker.get() == "Luồng 2: Không dùng"
        assert dashboard.hook_secondary_stream_picker.cget("values") == [
            "Luồng 2: Không dùng",
            "Luồng 2: 2. TMP_Choice",
            "Luồng 2: 3. TMP_Speaker",
            "Luồng 2: 4. UI_TurnCounter",
        ]

        # Selecting Stream 2 calls select_secondary_stream and excludes Stream 2 from Speaker options.
        overlay.clear.reset_mock()
        dashboard._select_hook_secondary_stream("Luồng 2: 2. TMP_Choice")
        hook.select_secondary_stream.assert_called_once_with(s_choice.id)
        overlay.clear.assert_called_once()
        assert dashboard._status[0] == "status_hook_waiting"
        assert dashboard.hook_secondary_stream_picker.get() == "Luồng 2: 2. TMP_Choice"
        assert dashboard.hook_speaker_picker.cget("values") == [
            "Tên: Tự động",
            "Tên: Không dùng",
            "Tên: 3. TMP_Speaker",
            "Tên: 4. UI_TurnCounter",
        ]

        # Selecting Speaker stream excludes Speaker stream from Stream 2 options while keeping Stream 2 choice.
        dashboard._select_hook_speaker_stream("Tên: 3. TMP_Speaker")
        assert dashboard.hook_secondary_stream_picker.cget("values") == [
            "Luồng 2: Không dùng",
            "Luồng 2: 2. TMP_Choice",
            "Luồng 2: 4. UI_TurnCounter",
        ]
        assert dashboard.hook_secondary_stream_picker.get() == "Luồng 2: 2. TMP_Choice"

        # Language switch VI <-> EN updates Stream 2 picker labels cleanly.
        dashboard._change_language("EN")
        assert dashboard.hook_secondary_stream_picker.cget("values") == [
            "Stream 2: Off",
            "Stream 2: 2. TMP_Choice",
            "Stream 2: 4. UI_TurnCounter",
        ]
        assert dashboard.hook_secondary_stream_picker.get() == "Stream 2: 2. TMP_Choice"

        dashboard._change_language("VI")
        assert dashboard.hook_secondary_stream_picker.get() == "Luồng 2: 2. TMP_Choice"

        # Error from select_secondary_stream surfaces status_hook_error without crashing.
        hook.select_secondary_stream.side_effect = ValueError("Stream unavailable")
        dashboard._select_hook_secondary_stream("Luồng 2: 4. UI_TurnCounter")
        assert dashboard._status[0] == "status_hook_error"
        assert dashboard.hook_secondary_stream_picker.get() == "Luồng 2: 2. TMP_Choice"
        hook.select_secondary_stream.side_effect = select_secondary

        # Hot-toggling text_hook_dual_streams -> False hides row, clears stale 2nd-stream overlay, and restores speaker list.
        dashboard._hook_pair = SimpleNamespace(source="a", translation="b")
        overlay.clear.reset_mock()
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, text_hook_dual_streams=False))
        hook.configure_dual_streams.assert_called_with(False)
        assert dashboard._hook_pair is None
        overlay.clear.assert_called_once()
        assert not dashboard._hook_secondary_row.winfo_manager()
        assert len(dashboard.hook_stream_card.pack_slaves()) == 3
        assert "Tên: 2. TMP_Choice" in dashboard.hook_speaker_picker.cget("values")
    finally:
        dashboard._change_language("VI")
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, text_hook_dual_streams=False))
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()


def test_poll_text_hook_multi_box_rendering_stacked_fallbacks_and_history_dedup(panel):
    import inspect
    from dataclasses import replace
    from core.live import live_text_hook

    def make_sub(source, translation, size=None, box=None, *, is_partial=False, extra=()):
        if "extra" in inspect.signature(live_text_hook.HookSubtitle).parameters:
            return live_text_hook.HookSubtitle(
                source, translation, size, box, is_partial=is_partial, extra=extra,
            )
        return SimpleNamespace(
            source=source, translation=translation, size=size, box=box,
            is_partial=is_partial, extra=extra,
        )

    dashboard, _, overlay = panel
    hook = Mock(
        selected_stream="s_main",
        selected_secondary_stream="s_choice",
        selected_speaker_stream=None,
        source_revision=1,
        token_count=42,
    )
    hook.streams.return_value = ()
    hook.poll_hook_notice.return_value = None
    hook_target = Mock()
    hook_target.bounds.return_value = (40, 50, 1024, 808)
    hook_target.is_foreground.return_value = True

    dashboard._hook_session = hook
    dashboard._hook_target = hook_target
    dashboard._hook_region = (40, 50, 1024, 808)
    dashboard._hook_revision = 1
    dashboard._hook_pair = None
    dashboard._live_overlay = overlay

    try:
        # 1. Single-stream same-revision typewriter box refinement (partial/missing box -> full box) does NOT double-log.
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, text_hook_dual_streams=False))
        hook.poll.return_value = make_sub(
            "The triathlon is starting soon.",
            "Cuộc thi ba môn phối hợp sắp bắt đầu.",
            size=(1024, 808),
            box=(160, 700, 310, 728),
        )
        dashboard._poll_live()
        _, (line0,) = overlay.render.call_args.args
        assert line0.box == (160, 700, 310, 728)
        assert line0.cover_source is True and line0.compact_background is False
        assert dashboard.history_box.get("1.0", "end").count("Cuộc thi ba môn phối hợp sắp bắt đầu.") == 1

        # 260 ms later at the SAME source_revision=1, refined 2-line bounding box arrives.
        hook.poll.return_value = make_sub(
            "The triathlon is starting soon.",
            "Cuộc thi ba môn phối hợp sắp bắt đầu.",
            size=(1024, 808),
            box=(160, 700, 573, 760),
        )
        dashboard._poll_live()
        _, (line0_refined,) = overlay.render.call_args.args
        assert line0_refined.box == (160, 700, 573, 760)
        assert line0_refined.cover_source is True
        assert dashboard.history_box.get("1.0", "end").count("Cuộc thi ba môn phối hợp sắp bắt đầu.") == 1

        # 2. Multi-box rendering (main dialogue + 2 choices in extra) with 1-to-1 cover_source boxes.
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, text_hook_dual_streams=True))
        hook.source_revision = 2
        c1 = make_sub("The Realm of Magic!", "Vương quốc Phép thuật!", (1024, 808), (167, 519, 356, 545))
        c2 = make_sub("The Wild Savanna!", "Thảo nguyên Hoang dã!", (1024, 808), (164, 630, 338, 656))
        hook.poll.return_value = make_sub(
            "All of those options sound unique.",
            "Tất cả lựa chọn đó đều thật độc đáo.",
            (1024, 808),
            (160, 720, 573, 775),
            extra=(c1, c2),
        )
        dashboard._poll_live()
        region, lines = overlay.render.call_args.args
        assert region == (40, 50, 1024, 808)
        assert len(lines) == 3
        assert [(ln.box, ln.translation, ln.cover_source, ln.compact_background) for ln in lines] == [
            ((160, 720, 573, 775), "Tất cả lựa chọn đó đều thật độc đáo.", True, False),
            ((167, 519, 356, 545), "Vương quốc Phép thuật!", True, False),
            ((164, 630, 338, 656), "Thảo nguyên Hoang dã!", True, False),
        ]
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Tất cả lựa chọn đó đều thật độc đáo.") == 1
        assert history.count("Vương quốc Phép thuật!") == 1
        assert history.count("Thảo nguyên Hoang dã!") == 1

        # 3. Next revision updates Slot 0 while Slot 1 choices stay active -> only new Slot 0 line is logged.
        hook.source_revision = 3
        hook.poll.return_value = make_sub(
            "Which one will you pick?",
            "Bạn sẽ chọn hướng nào?",
            (1024, 808),
            (160, 720, 520, 755),
            extra=(c1, c2),
        )
        dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Bạn sẽ chọn hướng nào?") == 1
        assert history.count("Vương quốc Phép thuật!") == 1
        assert history.count("Thảo nguyên Hoang dã!") == 1

        # 4. Choices clear on Turn 4, then Choice 1 re-appears on Turn 5 -> Choice 1 IS logged fresh on Turn 5.
        hook.source_revision = 4
        hook.poll.return_value = make_sub("Let's depart!", "Xuất phát thôi!", (1024, 808), (160, 720, 400, 752))
        dashboard._poll_live()
        hook.source_revision = 5
        hook.poll.return_value = c1
        dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Xuất phát thôi!") == 1
        assert history.count("Vương quốc Phép thuật!") == 2

        # 5. Multiple unlocated items (box=None) receive stacked non-overlapping fallback bars.
        hook_target.bounds.return_value = (50, 60, 800, 600)
        hook.source_revision = 6
        hook.poll.return_value = make_sub(
            "Fallback line 1",
            "Dòng dự phòng 1",
            box=None,
            extra=(
                make_sub("Fallback line 2", "Dòng dự phòng 2", box=None),
                make_sub("Fallback line 3", "Dòng dự phòng 3", box=None),
            ),
        )
        dashboard._poll_live()
        _, fb_lines = overlay.render.call_args.args
        assert len(fb_lines) == 3
        assert fb_lines[0].box == (50, 480, 750, 540)
        assert all(not ln.cover_source and ln.compact_background for ln in fb_lines)
        assert fb_lines[1].box[3] <= fb_lines[0].box[1]
        assert fb_lines[2].box[3] <= fb_lines[1].box[1]
        assert fb_lines[2].box[1] >= 0
    finally:
        dashboard._stop_live()
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, text_hook_dual_streams=False))


def test_text_hook_secondary_stream_and_speaker_picker_reselecting_same_option_is_noop(panel):
    from dataclasses import replace

    dashboard, _, overlay = panel
    previous_settings = dashboard._ocr_settings
    s_main = SimpleNamespace(id="unity:tmp|0x101", label="TMP_Dialogue", preview="Main")
    s_choice = SimpleNamespace(id="unity:tmp|0x202", label="TMP_Choice", preview="Choice")
    s_speaker = SimpleNamespace(id="unity:tmp|0x303", label="TMP_Speaker", preview="Speaker")

    hook = Mock(
        selected_stream=s_main.id,
        selected_secondary_stream=None,
        selected_speaker_stream=None,
        source_revision=1,
        token_count=0,
    )
    hook.streams.return_value = (s_main, s_choice, s_speaker)
    hook.select_secondary_stream.side_effect = lambda sid: setattr(hook, "selected_secondary_stream", sid or None)
    hook.select_speaker_stream.side_effect = lambda sid: setattr(hook, "selected_speaker_stream", sid)

    dashboard._apply_ocr_settings(replace(previous_settings, text_hook_dual_streams=True))
    dashboard.hook_switch.toggle()
    dashboard._hook_session = hook
    dashboard._live_overlay = overlay
    try:
        dashboard._sync_hook_stream_controls()
        active_pair = SimpleNamespace(source="テスト再選択", translation="Thử chọn lại")
        dashboard._hook_pair = active_pair
        dashboard._set_status("status_live_running", "#a6e3a1")
        overlay.clear.reset_mock()

        # Re-selecting "Luồng 2: Không dùng" when selected_secondary_stream is None or "" is a no-op.
        for empty_val in (None, ""):
            hook.selected_secondary_stream = empty_val
            dashboard._select_hook_secondary_stream("Luồng 2: Không dùng")
            hook.select_secondary_stream.assert_not_called()
            overlay.clear.assert_not_called()
            assert dashboard._hook_pair is active_pair
            assert dashboard._status[0] == "status_live_running"

        # Selecting Stream 2 changes state; re-selecting that same Stream 2 option is a no-op.
        dashboard._select_hook_secondary_stream("Luồng 2: 2. TMP_Choice")
        hook.select_secondary_stream.assert_called_once_with(s_choice.id)
        hook.select_secondary_stream.reset_mock()
        dashboard._hook_pair = active_pair
        dashboard._set_status("status_live_running", "#a6e3a1")
        overlay.clear.reset_mock()

        dashboard._select_hook_secondary_stream("Luồng 2: 2. TMP_Choice")
        hook.select_secondary_stream.assert_not_called()
        overlay.clear.assert_not_called()
        assert dashboard._hook_pair is active_pair
        assert dashboard._status[0] == "status_live_running"

        # Re-selecting "Tên: Tự động" (None), "Tên: Không dùng" (""), and an active speaker stream are all no-ops.
        dashboard._select_hook_speaker_stream("Tên: Tự động")
        hook.select_speaker_stream.assert_not_called()
        overlay.clear.assert_not_called()
        assert dashboard._hook_pair is active_pair
        assert dashboard._status[0] == "status_live_running"

        for speaker_label, expected_id in [
            ("Tên: Không dùng", ""),
            ("Tên: 3. TMP_Speaker", s_speaker.id),
        ]:
            dashboard._select_hook_speaker_stream(speaker_label)
            hook.select_speaker_stream.assert_called_once_with(expected_id)
            hook.select_speaker_stream.reset_mock()
            dashboard._hook_pair = active_pair
            dashboard._set_status("status_live_running", "#a6e3a1")
            overlay.clear.reset_mock()

            dashboard._select_hook_speaker_stream(speaker_label)
            hook.select_speaker_stream.assert_not_called()
            overlay.clear.assert_not_called()
            assert dashboard._hook_pair is active_pair
            assert dashboard._status[0] == "status_live_running"
    finally:
        dashboard._hook_session = None
        dashboard._stop_live()
        dashboard._apply_ocr_settings(previous_settings)
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()


def test_text_hook_secondary_stream_switch_preserves_retained_slot0_history_dedup(panel):
    from dataclasses import replace
    from core.live import live_text_hook

    dashboard, _, overlay = panel
    previous_settings = dashboard._ocr_settings
    s_main = SimpleNamespace(id="unity:tmp|0x101", label="TMP_Dialogue", preview="Main")
    s_choice_b = SimpleNamespace(id="unity:tmp|0x202", label="TMP_ChoiceB", preview="Choice B")
    s_choice_c = SimpleNamespace(id="unity:tmp|0x303", label="TMP_ChoiceC", preview="Choice C")

    hook = Mock(
        selected_stream=s_main.id,
        selected_secondary_stream=s_choice_b.id,
        selected_speaker_stream=None,
        source_revision=1,
        token_count=10,
    )
    hook.streams.return_value = (s_main, s_choice_b, s_choice_c)
    hook.poll_hook_notice.return_value = None
    hook.select_secondary_stream.side_effect = lambda sid: setattr(hook, "selected_secondary_stream", sid or None)

    hook_target = Mock()
    hook_target.bounds.return_value = (40, 50, 1024, 808)
    hook_target.is_foreground.return_value = True

    dashboard._apply_ocr_settings(replace(previous_settings, text_hook_dual_streams=True))
    dashboard.hook_switch.toggle()
    dashboard._hook_session = hook
    dashboard._hook_target = hook_target
    dashboard._hook_region = (40, 50, 1024, 808)
    dashboard._hook_revision = 1
    dashboard._hook_pair = None
    dashboard._live_overlay = overlay
    try:
        dashboard._sync_hook_stream_controls()
        choice_b1 = live_text_hook.HookSubtitle(
            "Choice B1 unique", "Lựa chọn B1 duy nhất", (1024, 808), (160, 520, 360, 548),
        )
        choice_c1 = live_text_hook.HookSubtitle(
            "Choice C1 unique", "Lựa chọn C1 duy nhất", (1024, 808), (160, 560, 360, 588),
        )
        hook.poll.return_value = live_text_hook.HookSubtitle(
            "Retained main line alpha",
            "Câu chính giữ lại alpha",
            (1024, 808),
            (160, 720, 580, 760),
            extra=(choice_b1,),
        )
        dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Câu chính giữ lại alpha") == 1
        assert history.count("Lựa chọn B1 duy nhất") == 1
        assert dashboard._status[0] == "status_live_running"

        # Switch Stream 2 from Stream B to Stream C -> Slot 0 stays retained and re-emits at revision 2.
        dashboard._select_hook_secondary_stream("Luồng 2: 3. TMP_ChoiceC")
        status_after_switch = dashboard._status[0]
        hook.source_revision = 2
        hook.poll.return_value = live_text_hook.HookSubtitle(
            "Retained main line alpha",
            "Câu chính giữ lại alpha",
            (1024, 808),
            (160, 720, 580, 760),
            extra=(choice_c1,),
        )
        dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Câu chính giữ lại alpha") == 1
        assert history.count("Lựa chọn C1 duy nhất") == 1
        assert status_after_switch == "status_live_running"

        # Turn Stream 2 Off -> Slot 0 stays retained and re-emits alone at revision 3 without duplicating history.
        dashboard._select_hook_secondary_stream("Luồng 2: Không dùng")
        hook.source_revision = 3
        hook.poll.return_value = live_text_hook.HookSubtitle(
            "Retained main line alpha",
            "Câu chính giữ lại alpha",
            (1024, 808),
            (160, 720, 580, 760),
        )
        dashboard._poll_live()
        history = dashboard.history_box.get("1.0", "end")
        assert history.count("Câu chính giữ lại alpha") == 1
    finally:
        dashboard._hook_session = None
        dashboard._stop_live()
        dashboard._apply_ocr_settings(previous_settings)
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()


def test_text_hook_secondary_stream_hot_disable_with_single_active_line_does_not_double_log(panel):
    from dataclasses import replace
    from core.live import live_text_hook

    dashboard, _, overlay = panel
    previous_settings = dashboard._ocr_settings

    hook = Mock(
        selected_stream="s_main",
        selected_secondary_stream="s_choice",
        selected_speaker_stream=None,
        source_revision=1,
        token_count=12,
    )
    hook.streams.return_value = ()
    hook.poll_hook_notice.return_value = None
    hook_target = Mock()
    hook_target.bounds.return_value = (40, 50, 1024, 808)
    hook_target.is_foreground.return_value = True

    def configure_dual(enabled):
        if not enabled:
            hook.selected_secondary_stream = None
            hook.source_revision += 1

    hook.configure_dual_streams.side_effect = configure_dual

    dashboard._apply_ocr_settings(replace(previous_settings, text_hook_dual_streams=True))
    dashboard.hook_switch.toggle()
    dashboard._hook_session = hook
    dashboard._hook_target = hook_target
    dashboard._hook_region = (40, 50, 1024, 808)
    dashboard._hook_revision = 1
    dashboard._hook_pair = None
    dashboard._live_overlay = overlay
    try:
        solo_sub = live_text_hook.HookSubtitle(
            "Solo line before dual disable",
            "Câu đơn trước khi tắt luồng kép",
            (1024, 808),
            (160, 720, 560, 756),
        )
        hook.poll.return_value = solo_sub
        dashboard._poll_live()
        assert dashboard.history_box.get("1.0", "end").count("Câu đơn trước khi tắt luồng kép") == 1

        # Hot-toggling text_hook_dual_streams True -> False increments source_revision to drop an in-flight
        # Slot 1 turn and re-publishes Slot 0's 1 surviving line: must NOT double-log Slot 0!
        dashboard._apply_ocr_settings(replace(dashboard._ocr_settings, text_hook_dual_streams=False))
        assert hook.source_revision == 2
        hook.poll.return_value = solo_sub
        dashboard._poll_live()
        assert dashboard.history_box.get("1.0", "end").count("Câu đơn trước khi tắt luồng kép") == 1

        # Subsequent genuine single-stream repeat on revision 3 still logs normally once dual state has settled.
        hook.source_revision = 3
        hook.poll.return_value = solo_sub
        dashboard._poll_live()
        assert dashboard.history_box.get("1.0", "end").count("Câu đơn trước khi tắt luồng kép") == 2
    finally:
        dashboard._hook_session = None
        dashboard._stop_live()
        dashboard._apply_ocr_settings(previous_settings)
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()


def test_native_ocr_settings_window_text_hook_dual_streams_switch_theme_and_save(panel, tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from frontend.settings import ocr_settings_window
    from frontend.settings.ocr_settings_window import (
        OCRSettingsWindow, _PRESET_APPEARANCES, _static_text_color,
    )

    dashboard, _, _ = panel
    inventory = Mock(return_value=[])
    monkeypatch.setattr(ocr_settings_window, "model_items", inventory)
    saved = []
    win = None
    win_reopened = None
    try:
        win = OCRSettingsWindow(dashboard, tmp_path, PRESETS["Flash"], "EN", saved.append)
        assert hasattr(win, "text_hook_dual_streams_switch")
        assert OCRSettingsWindow._widget_within(win.text_hook_dual_streams_switch, win.advanced_scroll)
        assert win.text_hook_dual_streams_switch.cget("text") == "Dual Text Hook streams (2 parallel streams)"
        assert bool(win.text_hook_dual_streams_switch.get()) is False

        # Toggling text_hook_dual_streams alone is pipeline-invariant (no model_items recheck on toggle or save)
        inventory.reset_mock()
        win.text_hook_dual_streams_switch.toggle()
        assert win._selection().text_hook_dual_streams is True
        win._save()

        inventory.assert_not_called()
        assert len(saved) == 1
        assert saved[0].text_hook_dual_streams is True
        assert OCRSettings.load(tmp_path).text_hook_dual_streams is True

        # Reopen with saved True state and verify VI localization + preset theme color sync
        win_reopened = OCRSettingsWindow(dashboard, tmp_path, saved[0], "VI", Mock())
        assert win_reopened.text_hook_dual_streams_switch.cget("text") == "Đa luồng Text Hook (2 luồng chữ song song)"
        assert bool(win_reopened.text_hook_dual_streams_switch.get()) is True

        win_reopened._choose_preset(3)  # Ultra
        ultra_theme = _PRESET_APPEARANCES["Ultra"]
        assert win_reopened.text_hook_dual_streams_switch.cget("progress_color") == ultra_theme.selected
        assert win_reopened.text_hook_dual_streams_switch.cget("text_color") == _static_text_color(ultra_theme)
    finally:
        for dialog in (win_reopened, win):
            if dialog is not None and dialog.winfo_exists():
                dialog.destroy()


def test_dual_hook_ui_handles_single_hook_game_and_disabling_either_hook_independently(panel):
    from dataclasses import replace
    from core.live import live_text_hook

    dashboard, _, overlay = panel
    previous_settings = dashboard._ocr_settings
    s_main = SimpleNamespace(id="unity:tmp|0x101", label="TMP_Dialogue", preview="Main line")
    s_choice = SimpleNamespace(id="unity:tmp|0x202", label="TMP_Choice", preview="Choice line")

    hook = Mock(
        selected_stream=s_main.id,
        selected_secondary_stream=None,
        selected_speaker_stream=None,
        source_revision=1,
        token_count=4,
    )
    hook.streams.return_value = (s_main,)
    hook.poll_hook_notice.return_value = None
    hook.select_stream.side_effect = lambda sid: setattr(hook, "selected_stream", sid or None)
    hook.select_secondary_stream.side_effect = lambda sid: setattr(hook, "selected_secondary_stream", sid or None)
    hook_target = Mock()
    hook_target.bounds.return_value = (40, 50, 1024, 808)
    hook_target.is_foreground.return_value = True

    dashboard._apply_ocr_settings(replace(previous_settings, text_hook_dual_streams=True))
    dashboard.hook_switch.toggle()
    dashboard._hook_session = hook
    dashboard._hook_target = hook_target
    dashboard._hook_region = (40, 50, 1024, 808)
    dashboard._hook_revision = 1
    dashboard._hook_pair = None
    dashboard._live_overlay = overlay
    try:
        # 1. Game only supports/emits 1 hook while dual_streams=True:
        #    Stream 2 picker stays "Luồng 2: Không dùng" and disabled, while Hook 1 runs & logs as single-stream!
        dashboard._sync_hook_stream_controls()
        assert dashboard.hook_secondary_stream_picker.get() == "Luồng 2: Không dùng"
        assert dashboard.hook_secondary_stream_picker.cget("state") == "disabled"

        repeat_sub = live_text_hook.HookSubtitle(
            "Single hook game line", "Dòng game 1 hook", (1024, 808), (160, 720, 560, 756),
        )
        hook.poll.return_value = repeat_sub
        dashboard._poll_live()
        hook.source_revision = 2
        hook.poll.return_value = repeat_sub
        dashboard._poll_live()
        # Because only 1 stream is active, consecutive revisions log normally just like single-stream mode!
        assert dashboard.history_box.get("1.0", "end").count("Dòng game 1 hook") == 2

        # 2. Game emits a 2nd hook stream -> Stream 2 picker unlocks, still defaulting to "Luồng 2: Không dùng".
        hook.streams.return_value = (s_main, s_choice)
        dashboard._sync_hook_stream_controls()
        assert dashboard.hook_secondary_stream_picker.cget("state") == "normal"
        assert dashboard.hook_secondary_stream_picker.get() == "Luồng 2: Không dùng"
        assert "Không dùng" in dashboard.hook_stream_picker.cget("values")

        # 3. User enables Stream 2 (s_choice) and sets Primary Hook 1 to "Không dùng" -> only Stream 2 runs!
        dashboard._select_hook_secondary_stream("Luồng 2: 2. TMP_Choice")
        assert hook.selected_secondary_stream == s_choice.id
        dashboard._preview_hook_stream("Không dùng")
        assert dashboard.btn_use_hook_stream.cget("state") == "normal"
        dashboard._use_hook_stream()
        hook.select_stream.assert_called_once_with(None)
        assert hook.selected_stream is None
        assert dashboard.hook_stream_picker.get() == "Không dùng"

        # Polling while waiting for next line must stay "status_hook_waiting" (NOT "status_hook_pick_stream"!)
        hook.poll.return_value = None
        dashboard._set_status("status_hook_waiting", "#f9e2af")
        dashboard._poll_live()
        assert dashboard._status[0] == "status_hook_waiting"
    finally:
        dashboard._hook_session = None
        dashboard._stop_live()
        dashboard._apply_ocr_settings(previous_settings)
        if dashboard.hook_switch.get():
            dashboard.hook_switch.toggle()













def test_widget_layout_snapshot_clears_final_box_without_relogging(panel):
    from core.live.live_text_hook import HookSubtitle

    dashboard, _, overlay = panel

    class Session:
        selected_stream = "main"
        selected_secondary_stream = selected_speaker_stream = None
        token_count = 0
        streams = Mock(return_value=())
        poll_hook_notice = Mock(return_value=None)
        close = Mock()

        def poll_snapshot(self):
            return self.snapshot

    hook = Session()
    dashboard._hook_session = hook
    dashboard._hook_target = Mock()
    dashboard._hook_region = (0, 0, 800, 600)
    dashboard._hook_target.bounds.return_value = dashboard._hook_region
    dashboard._hook_target.is_foreground.return_value = True
    dashboard._live_overlay = overlay
    try:
        hook.snapshot = 1, HookSubtitle("A", "Một", extra=(HookSubtitle("B", "Hai"),))
        dashboard._poll_text_hook()
        assert len(overlay.render.call_args.args[1]) == 2
        history = dashboard.history_box.get("1.0", "end")
        hook.snapshot = 2, HookSubtitle("B", "Hai", layout_only=True)
        dashboard._poll_text_hook()
        assert [line.source for line in overlay.render.call_args.args[1]] == ["B"]
        assert dashboard.history_box.get("1.0", "end") == history
        overlay.reset_mock()
        hook.snapshot = 3, None
        dashboard._poll_text_hook()
        overlay.clear.assert_called_once()
        overlay.render.assert_not_called()
        assert dashboard._hook_pair is None
    finally:
        dashboard._hook_session = None
        dashboard._hook_target = None



def test_performance_window_charts_completed_translations_at_dashboard_size(panel, monkeypatch):
    from core.live.live_translation import LiveUpdate, TranslatedLine
    from frontend import ui
    from frontend.performance_window import PerformanceHistory

    dashboard, _session, overlay = panel
    calls = []
    monkeypatch.setattr(ui, "set_capture_exclusion", lambda win, enabled=True: calls.append((win, enabled)))
    monkeypatch.setattr(dashboard, "_performance_history", PerformanceHistory())
    monkeypatch.setattr(dashboard, "_last_performance_event", None)
    previous_overlay = dashboard._live_overlay
    dashboard._live_overlay = overlay
    window = None
    try:
        window = dashboard.open_performance_window()
        dashboard.update()
        assert window is not None and window.winfo_exists()
        assert dashboard.open_performance_window() is window
        assert window.geometry().startswith("700x520")
        assert str(window.transient()) == str(dashboard)
        assert calls == []

        line = (TranslatedLine((0, 0, 50, 20), "Hi", "Chào"),)
        partial = LiveUpdate((0, 0, 100, 50), line, is_partial=True, tokens_per_second=12.0, latency_ms=90.0)
        dashboard._render_live_update(partial, (0, 0, 100, 50), record_history=False)
        assert dashboard._performance_history.latest_translation() is None

        final = LiveUpdate((0, 0, 100, 50), line, tokens_per_second=49.1, latency_ms=731.0)
        dashboard._render_live_update(final, (0, 0, 100, 50), record_history=False)
        dashboard._render_live_update(final, (0, 0, 100, 50), record_history=False)
        pivot = LiveUpdate((0, 0, 100, 50), line, tokens_per_second=None, latency_ms=145.0)
        dashboard._render_live_update(pivot, (0, 0, 100, 50), record_history=False)

        items = dashboard._performance_history.translations_since(60)
        assert [(s.tokens_per_second, s.latency_ms, s.source) for s in items] == [
            (49.1, 731.0, "OCR"), (None, 145.0, "OCR"),
        ]
        assert window.metric_values["tps"].cget("text") == "—"
        assert window.metric_values["latency"].cget("text") == "145ms"
        assert window.recent_cells[1][2].cget("text") == "49.1"
        assert window.recent_cells[1][3].cget("text") == "731ms"

        dashboard._apply_system_snapshot(ui.SystemSnapshot(cpu_percent=91.0, ram_used_gb=12.0, ram_total_gb=32.0, ram_percent=37.5))
        assert window.metric_values["cpu"].cget("text") == "91%"
        assert window.metric_values["cpu"].cget("text_color") == "#f38ba8"
        assert window.metric_values["ram"].cget("text") == "12.0/32G"
        assert window.metric_values["gpu"].cget("text") == "—"

        window.toggle_pause()
        dashboard._apply_system_snapshot(ui.SystemSnapshot(cpu_percent=10.0))
        assert window.metric_values["cpu"].cget("text") == "91%"
        window.toggle_pause()
        assert window.metric_values["cpu"].cget("text") == "10%"

        dashboard._change_language("EN")
        assert dashboard.btn_performance.cget("text") == "Charts"
        assert window.title_label.cget("text") == "Performance"
        assert window.title() == "Live Trans · Performance"
        dashboard._change_language("VI")
        assert dashboard.btn_performance.cget("text") == "Biểu đồ"
        assert window.title() == "Live Trans · Hiệu năng"

        dashboard._set_live_capture_mode("desktop")
        dashboard._set_area((0, 0, 200, 100))
        dashboard._start_live()
        assert (window, True) in calls
        dashboard._stop_live()

        window.close()
        assert dashboard._performance_window is None
        assert window not in dashboard._excluded_controls
    finally:
        dashboard._stop_live()
        dashboard._set_area(None)
        dashboard._live_overlay = previous_overlay
        if window is not None and window.winfo_exists():
            window.destroy()
        dashboard._performance_window = None


def test_hook_fallback_overflow_stays_in_lower_half_and_preserves_history(panel):
    from core.live.live_text_hook import HookSubtitle

    dashboard, _, overlay = panel
    hook = Mock(selected_stream="main", selected_secondary_stream=None, selected_speaker_stream=None,
                token_count=0, source_revision=1)
    hook.streams.return_value = ()
    hook.poll_hook_notice.return_value = None
    hook.poll.return_value = HookSubtitle(
        "Main", "Bản dịch chính",
        extra=(HookSubtitle("Anchored", "Vị trí gốc", (480, 320), (10, 201, 470, 235)),
               *(HookSubtitle(f"Option {i}", f"Lựa chọn số {i}.") for i in range(1, 33))),
    )
    dashboard._live_overlay = overlay
    dashboard._hook_session = hook
    dashboard._hook_region = (0, 0, 480, 320)
    dashboard._hook_target = Mock()
    dashboard._hook_target.bounds.return_value = dashboard._hook_region
    dashboard._hook_target.is_foreground.return_value = True
    try:
        dashboard._poll_text_hook()
        _, lines = overlay.render.call_args.args
        assert lines[0].source == "Main"
        assert lines[1].box == (10, 201, 470, 235) and lines[1].cover_source
        fallback = sorted((line.box for line in lines if not line.cover_source), key=lambda box: box[1])
        assert 1 < len(fallback) < 33
        assert all(160 <= top < bottom <= 288 and (bottom <= 201 or top >= 235)
                   for _, top, _, bottom in fallback)
        assert all(a[3] <= b[1] for a, b in zip(fallback, fallback[1:]))
        history = dashboard.history_box.get("1.0", "end")
        assert "Lựa chọn số 32." in history

        # Resize between hook events; the cached snapshot is laid out again.
        hook.poll.return_value = None
        dashboard._hook_target.bounds.return_value = (0, 0, 1920, 1080)
        dashboard._poll_text_hook()
        _, resized_lines = overlay.render.call_args.args
        assert len(resized_lines) > len(lines)
        assert not any(line.cover_source for line in resized_lines)
        assert all(540 <= line.box[1] < line.box[3] <= 972 for line in resized_lines)
        assert dashboard.history_box.get("1.0", "end") == history
    finally:
        dashboard._hook_session = None


def test_hook_long_fallback_draws_inside_its_band(panel):
    import numpy as np
    from core.live.live_translation import TranslatedLine
    from frontend.live.live_overlay import HOOK_FALLBACK_POLICY, LiveOverlay

    dashboard, _, _ = panel
    overlay = LiveOverlay(dashboard)
    region = (0, 0, 320, 240)
    boxes = ((20, 180, 300, 208), (20, 140, 300, 168))
    try:
        overlay.prepare(region)
        overlay._font_scale = 200
        overlay.render(region, tuple(
            TranslatedLine(box, f"Source {i}", "Một lựa chọn hội thoại rất dài. " * 100,
                           compact_background=True, box_policy=HOOK_FALLBACK_POLICY)
            for i, box in enumerate(boxes)
        ))
        drawn = overlay.rendered_boxes
        assert len(drawn) == 2
        for box, band in zip(drawn, reversed(boxes)):
            assert band[1] <= box[1] < box[3] <= band[3]
        _, tile, bounds = overlay._last_tile
        alpha = np.asarray(tile)[:, :, 3]
        painted = set(np.where(alpha.any(axis=1))[0] + bounds[1])
        assert painted and painted <= {y for _, top, _, bottom in boxes for y in range(top, bottom)}
    finally:
        overlay.close()


def test_seasonal_surfaces_preserve_chart_cache_and_localized_steps(panel):
    from frontend.guide.guide_window import Steps
    from frontend.seasonal import METRICS

    dashboard, _, _ = panel
    window = dashboard.open_performance_window()
    try:
        dashboard.update()
        charts = (window.system_chart, window.translation_chart)
        deadline = monotonic() + 3
        while not all(hasattr(chart, "wallpaper") for chart in charts) and monotonic() < deadline:
            sleep(0.01)
            dashboard.update()
        images = [chart.wallpaper for chart in charts]
        for _ in range(3):
            window.refresh(force=True)
        for chart, image in zip(charts, images):
            assert chart.wallpaper is image
            assert len(chart.find_withtag("wallpaper")) == 1
            assert chart.find_all()[0] == chart.find_withtag("wallpaper")[0]
        for name, color in METRICS.items():
            assert window.metric_titles[name].cget("text_color") == color
    finally:
        window.close()

    old = dashboard.current_lang
    try:
        for lang in ("VI", "EN"):
            dashboard._change_language(lang)
            dashboard.btn_guide.invoke()
            guide = dashboard._guide_window
            guide.geometry("490x480")
            for index, count in enumerate((3, 4, 3)):
                if index:
                    guide.chapter_buttons[index].invoke()
                dashboard.update()
                steps = guide.chapter_bodies[index].winfo_children()[0]
                assert isinstance(steps, Steps)
                assert len(steps.rows) == count
                assert steps.bbox("step")[2] <= steps.winfo_width()
                assert steps.bbox("step")[3] <= steps.winfo_height() + 1
            guide.close_button.invoke()
    finally:
        if dashboard._guide_window is not None and dashboard._guide_window.winfo_exists():
            dashboard._guide_window.destroy()
        dashboard._change_language(old)



def test_assets_and_continuous_cached_background(gui):
    import tkinter as tk
    from frontend.seasonal import Backdrop, FIREWORKS, SAKURA, scene

    assert scene(SAKURA, (275, 36)).size == (275, 36)
    root = tk.Toplevel(gui[0])
    try:
        root.geometry("400x180")
        background = Backdrop(root, FIREWORKS)
        left, right = tk.Canvas(root), tk.Canvas(root)
        for i, panel in enumerate((left, right)):
            panel.place(x=i * 200, y=0, width=200, height=180)
            background.add(panel)
        root.update()

        def flush():
            if background.pending:
                root.after_cancel(background.pending)
            background.paint()

        flush()
        assert background.layers[left][2] == (0, 0, 200, 180)
        assert background.layers[right][2] == (200, 0, 400, 180)
        old = right.wallpaper
        flush()
        assert right.wallpaper is old
        right.place_configure(x=190)
        root.update()
        flush()
        assert right.wallpaper is not old
        assert len(right.find_withtag("wallpaper")) == 1
    finally:
        root.destroy()


def test_dashboard_and_floating_controls_share_the_background_without_hiding_text(panel):
    from frontend.seasonal import GlassLabel

    dashboard, _, _ = panel
    dashboard.restore_dashboard()

    def check_caption(label):
        deadline = monotonic() + 3
        while not hasattr(label, "_caption") and monotonic() < deadline:
            dashboard.update()
            sleep(0.01)
        assert isinstance(label, GlassLabel)
        canvas = label._canvas
        assert canvas.find_all()[-2:] == (canvas.find_withtag("wallpaper")[0], label._caption)
        assert canvas.itemcget(label._caption, "text") == label.cget("text")
        _, top, _, bottom = canvas.bbox(label._caption)
        assert top <= label.winfo_height() / 2 <= bottom

    check_caption(dashboard.history_title)
    check_caption(dashboard.status_label)
    button = dashboard.btn_scan._canvas
    assert button.find_all()[0] == button.find_withtag("wallpaper")[0]
    assert dashboard.lang_switch in dashboard._theme.layers
    assert dashboard._theme.layers[dashboard.lang_switch][1] == dashboard._theme.layers[dashboard.sidebar_frame][1]
    assert dashboard.sidebar_frame.winfo_width() == 196
    old_lang = dashboard.current_lang
    try:
        for code, lang_button in dashboard._lang_buttons.items():
            canvas = lang_button._canvas
            assert canvas.find_withtag("background_parts") == ()
            assert canvas.find_all()[0] == canvas.find_withtag("wallpaper")[0]
        dashboard._lang_buttons["EN"].invoke()
        dashboard.update()
        assert dashboard.current_lang == "EN"
        assert dashboard._lang_buttons["EN"].cget("fg_color") == "#89b4fa"
        assert dashboard._lang_buttons["VI"].cget("fg_color") == "#313244"
        for lang_button in dashboard._lang_buttons.values():
            canvas = lang_button._canvas
            assert canvas.find_all()[0] == canvas.find_withtag("wallpaper")[0]

        dashboard.iconify()
        dashboard.update()
        floating = dashboard.floating_widget
        check_caption(floating.status_text)
        old = floating.status_text._canvas.wallpaper
        floating.update_status("Demo", "#fab387")
        check_caption(floating.status_text)
        assert floating.status_text._canvas.wallpaper is old
        assert floating.status_dot._canvas.itemcget(floating.status_dot._caption, "fill") == "#fab387"
    finally:
        if dashboard.current_lang != old_lang:
            dashboard._change_language(old_lang)
        dashboard.restore_dashboard()
        dashboard.update()
