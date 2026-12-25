import json
import queue

from frontend.settings.web_settings_host import WebSettingsWindow


class Root:
    def __init__(self):
        self.tasks = []
    def after(self, delay, callback):
        self.tasks.append(callback)
        return callback
    def after_cancel(self, callback):
        self.tasks.remove(callback)
    def tick(self):
        self.tasks.pop(0)()


class Pipe:
    def __init__(self):
        self.lines = []
    def write(self, text):
        self.lines.append(json.loads(text))
    def flush(self):
        pass
    def close(self):
        pass


class Process:
    def __init__(self):
        self.stdin = Pipe()
        self.returncode = None
    def poll(self):
        return self.returncode
    def terminate(self):
        self.returncode = 1
    def wait(self, timeout=None):
        return self.returncode


def make_host(monkeypatch):
    root, process, requests, events = Root(), Process(), [], []
    monkeypatch.setattr('frontend.settings.web_settings_host.subprocess.Popen', lambda *a, **k: process)
    monkeypatch.setattr('frontend.settings.web_settings_host.threading.Thread.start', lambda self: None)
    host = WebSettingsWindow(root, lambda *args: requests.append(args), lambda: events.append('fallback'), lambda: events.append('closed'))
    return root, process, requests, events, host


def test_bootstrap_and_async_response_are_dispatched_on_tick(monkeypatch):
    root, process, requests, events, host = make_host(monkeypatch)
    host._messages.put({'id': 3, 'method': 'bootstrap', 'draft': None})
    root.tick()
    assert requests[0][:2] == ('bootstrap', None)
    requests[0][2]({'ok': True})
    assert process.stdin.lines == [{'id': 3, 'result': {'ok': True}}]
    assert events == []


def test_exit_before_bootstrap_falls_back_but_explicit_destroy_does_not(monkeypatch):
    root, process, requests, events, host = make_host(monkeypatch)
    process.returncode = 1
    host._reader_done.set()
    root.tick()
    assert events == ['fallback', 'closed']
    root, process, requests, events, host = make_host(monkeypatch)
    host.destroy()
    assert events == ['closed']
    assert not host.winfo_exists()
    assert root.tasks == []


def test_focus_targets_existing_child_and_unknown_requests_are_rejected(monkeypatch):
    root, process, requests, events, host = make_host(monkeypatch)
    host.focus_set()
    host._messages.put({'id': 4, 'method': 'arbitrary', 'draft': {}})
    root.tick()
    assert process.stdin.lines[0] == {'command': 'focus'}
    assert requests == []
    assert process.stdin.lines[1]['id'] == 4
    assert 'error' in process.stdin.lines[1]


def test_child_rejects_bootstrap_when_renderer_fell_back(monkeypatch):
    import sys
    from types import SimpleNamespace
    from frontend.settings.web_settings_host import _ChildBridge
    import pytest
    monkeypatch.setitem(sys.modules, 'webview', SimpleNamespace(renderer='mshtml'))
    with pytest.raises(RuntimeError):
        _ChildBridge(Pipe()).bootstrap()


def test_manage_rules_keeps_web_settings_visible_and_passes_its_window_handle():
    from unittest.mock import Mock
    from frontend.settings.web_settings_host import _ChildBridge

    bridge = _ChildBridge(Pipe())
    bridge._window = Mock()
    bridge._window.native.Handle.ToInt64.return_value = 123
    bridge._request = Mock(return_value={"rule_name": "Qwen"})

    assert bridge.manage_rules("Extreme") == {"rule_name": "Qwen"}
    bridge._window.hide.assert_not_called()
    bridge._request.assert_called_once_with("manage_rules", {"settings_hwnd": 123, "theme_preset": "Extreme"})
    assert not bridge._rules_open.is_set()


def test_malformed_method_is_rejected_without_breaking_poll(monkeypatch):
    root, process, requests, events, host = make_host(monkeypatch)
    host._messages.put({'id': 8, 'method': [], 'draft': {}})
    root.tick()
    assert process.stdin.lines == [{'id': 8, 'error': 'Invalid request'}]
    assert host.winfo_exists()


def test_initial_validation_completes_readiness_and_cooperative_close_skips_fallback(monkeypatch):
    root, process, requests, events, host = make_host(monkeypatch)
    host._messages.put({'id': 1, 'method': 'bootstrap', 'draft': None})
    root.tick()
    assert not host._ready
    host._messages.put({'id': 2, 'method': 'validate', 'draft': {}})
    root.tick()
    assert host._ready
    root, process, requests, events, host = make_host(monkeypatch)
    host._messages.put({'event': 'closing'})
    process.returncode = 0
    host._reader_done.set()
    root.tick()
    assert events == ['closed']



def test_closing_settings_releases_dashboard_before_child_exits(monkeypatch):
    root, process, _, events, host = make_host(monkeypatch)
    host._messages.put({'event': 'closing'})
    root.tick()
    assert process.poll() is None
    assert events == ['closed']
    assert not host.winfo_exists()
    assert root.tasks == []


def test_web_settings_window_spawns_isolated_python_subprocess(monkeypatch):
    import sys
    from pathlib import Path

    captured = {}
    root, process = Root(), Process()

    def fake_popen(cmd, **kwargs):
        captured['cmd'] = cmd
        captured['kwargs'] = kwargs
        return process

    monkeypatch.setattr('frontend.settings.web_settings_host.subprocess.Popen', fake_popen)
    monkeypatch.setattr('frontend.settings.web_settings_host.threading.Thread.start', lambda self: None)
    host = WebSettingsWindow(root, lambda *args: None, lambda: None, lambda: None)
    try:
        assert captured['cmd'] == [
            sys.executable, '-E', '-s', '-u', '-m', 'frontend.settings.web_settings_host',
        ]
        assert Path(captured['kwargs']['cwd']) == Path(__file__).resolve().parents[2]
    finally:
        host.destroy()


def test_child_bridge_drains_pending_requests_before_destroying_window_and_rejects_late_calls(monkeypatch):
    import io
    import threading
    import pytest
    from frontend.settings.web_settings_host import _ChildBridge

    bridge = _ChildBridge(Pipe())
    events = []

    class Window:
        native = None

        def show(self):
            events.append('show')

        def hide(self):
            events.append('hide')

        def destroy(self):
            events.append(('destroy', len(bridge._pending)))

    bridge._window = Window()
    started = threading.Event()
    errors = []

    orig_write = bridge._output.write

    def signal_write(text):
        orig_write(text)
        started.set()

    bridge._output.write = signal_write

    def run_request():
        try:
            bridge.manage_rules('Extreme')
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=run_request, daemon=True)
    worker.start()
    assert started.wait(timeout=2)

    # Simulate parent closing stdin (EOF) while manage_rules is awaiting reply.
    monkeypatch.setattr('frontend.settings.web_settings_host.sys.stdin', io.StringIO(''))
    bridge._read_parent()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert errors == ['Settings window closed']
    assert ('destroy', 0) in events
    assert 'show' not in events

    # Any subsequent request after close fails immediately without writing or blocking.
    written_before = len(bridge._output.lines)
    with pytest.raises(RuntimeError, match='Settings window closed'):
        bridge._request('validate', {})
    assert len(bridge._output.lines) == written_before


def test_child_bridge_closing_event_drains_pending_and_open_editor_tolerates_teardown_show_race():
    import io
    import pytest
    from frontend.settings.web_settings_host import _ChildBridge

    # 1. _closing() immediately writes {'event': 'closing'}, sets _closed = True, and drains pending requests.
    pipe = Pipe()
    bridge = _ChildBridge(pipe)
    pending = queue.Queue(maxsize=1)
    bridge._pending[1] = pending
    bridge._closing()

    assert pipe.lines == [{'event': 'closing'}]
    assert bridge._closed is True
    assert bridge._pending == {}
    assert pending.get_nowait() == {'error': 'Settings window closed'}

    # 2. _open_editor() tolerates a show() exception when _closed becomes True concurrently during teardown.
    bridge2 = _ChildBridge(Pipe())

    class RacingWindow:
        native = None

        def show(self):
            # Simulate concurrent teardown setting _closed=True while WinForms form is disposed.
            bridge2._closed = True
            raise RuntimeError('Cannot access a disposed object')

        def destroy(self):
            raise RuntimeError('Already disposed')

    bridge2._window = RacingWindow()
    bridge2._request = lambda method, draft=None: {'rule_name': 'Qwen'}
    assert bridge2.manage_rules('Extreme') == {'rule_name': 'Qwen'}
    assert not bridge2._rules_open.is_set()

    # 3. _read_parent() suppresses destroy() exceptions from an already-disposed window.
    import sys
    orig_stdin = sys.stdin
    try:
        sys.stdin = io.StringIO('')
        bridge2._read_parent()
    finally:
        sys.stdin = orig_stdin
    assert bridge2._closed is True

    # 4. If _closed is still False, an unexpected show() exception is NOT swallowed.
    bridge3 = _ChildBridge(Pipe())

    class BrokenWindow:
        native = None

        def show(self):
            raise RuntimeError('Unexpected show failure')

    bridge3._window = BrokenWindow()
    bridge3._request = lambda method, draft=None: {'rule_name': 'Qwen'}
    with pytest.raises(RuntimeError, match='Unexpected show failure'):
        bridge3.manage_rules('Extreme')


def test_load_web_settings_html_inlines_singularity_vfx_script(tmp_path):
    from pathlib import Path
    from frontend.settings.web_settings_host import load_web_settings_html

    # 1. Production settings dir: raw web_settings.html keeps external <script src="singularity_vfx.js">
    #    for standalone file:// opens, while load_web_settings_html() inlines it for WebView2.
    settings_dir = Path(__file__).resolve().parents[2] / "frontend" / "settings"
    raw_html = (settings_dir / "web_settings.html").read_text(encoding="utf-8")
    assert '<script src="singularity_vfx.js"></script>' in raw_html
    assert (settings_dir / "singularity_vfx.js").is_file()

    inlined = load_web_settings_html()
    assert '<script src="singularity_vfx.js"></script>' not in inlined
    assert "createSingularityVfx" in inlined

    # 2. Custom directory without the external script tag passes through unchanged.
    (tmp_path / "web_settings.html").write_text("<html><body>plain</body></html>", encoding="utf-8")
    assert load_web_settings_html(tmp_path) == "<html><body>plain</body></html>"



